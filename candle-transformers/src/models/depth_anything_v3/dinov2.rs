use candle::{DType, Module, Result, Tensor};
use candle_nn::VarBuilder;

use crate::models::depth_anything_v3::reference_view_selector::{
    select_reference_view, ReferenceViewSelectionStrategy,
};

mod layers;

#[derive(Debug, Clone, Copy)]
pub struct DinoVisionTransformerConfig {
    patch_embed: layers::patch_embed::PatchEmbedConfig,
    block: layers::block::BlockConfig,
    rope: layers::rope::RopeConfig,

    embed_dim: usize,
    pos_embed_dim: usize,
    patch_size: usize,
    depth: usize,
    rope_start: usize,
    alt_start: usize,
    interpolate_offset: f64,
}

impl DinoVisionTransformerConfig {
    pub fn large() -> Self {
        Self {
            patch_embed: layers::patch_embed::PatchEmbedConfig::large(),
            block: layers::block::BlockConfig::large(),
            rope: layers::rope::RopeConfig::large(),
            embed_dim: 1024,
            // 1370 = (37 * 37) + 1.
            // 37 is the number of patches along row/column, calculated from image size and patch size.
            // In any case, what matters for us is that this matches the weights dimension.
            pos_embed_dim: 1370,
            patch_size: 14,
            depth: 24,
            rope_start: 8,
            alt_start: 8,
            interpolate_offset: 0.1,
        }
    }

    pub fn patch_embed(&self) -> &layers::patch_embed::PatchEmbedConfig {
        &self.patch_embed
    }
}

pub struct DinoVisionTransformer {
    config: DinoVisionTransformerConfig,
    cls_token: Tensor,
    pos_embed: Tensor,
    layers: Layers,
}

struct Layers {
    patch_embed: layers::patch_embed::PatchEmbed,
    blocks: Vec<layers::block::Block>,
}

impl DinoVisionTransformer {
    pub fn new(config: DinoVisionTransformerConfig, vb: VarBuilder) -> Result<Self> {
        let vb = vb.pp("pretrained");
        let patch_embed =
            layers::patch_embed::PatchEmbed::new(config.patch_embed, vb.pp("patch_embed"))?;
        let blocks = (0..config.depth)
            .map(|i| layers::block::Block::new(config.block, vb.pp("blocks").pp(&format!("{}", i))))
            .collect::<Result<Vec<layers::block::Block>>>()?;
        // let rope = layers::rope::Rope::new(config.rope)?;
        Ok(Self {
            config,
            cls_token: vb.get((1, 1, config.embed_dim), "cls_token")?,
            pos_embed: vb.get((1, config.pos_embed_dim, config.embed_dim), "pos_embed")?,
            layers: Layers {
                patch_embed,
                blocks,
            },
        })
    }
}

impl Module for DinoVisionTransformer {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        self.get_intermediate_layers(xs)
    }
}

// TODO(prprabhu): This should be 3.
const THRESH_FOR_REF_SELECTION: usize = 2;

impl DinoVisionTransformer {
    fn get_intermediate_layers(&self, xs: &Tensor) -> Result<Tensor> {
        let xs = self.get_intermediate_layers_not_chunked(xs)?;
        Ok(xs)
    }

    fn get_intermediate_layers_not_chunked(&self, xs: &Tensor) -> Result<Tensor> {
        let xs = self.prepare_tokens_with_masks(xs)?;

        for i in 0..self.config.depth {
            if i == self.config.alt_start - 1 && xs.shape().dims()[1] >= THRESH_FOR_REF_SELECTION {
                let b_idx =
                    select_reference_view(&xs, ReferenceViewSelectionStrategy::SaddleBalanced)?;
            }
        }

        Ok(xs)
    }

    fn prepare_tokens_with_masks(&self, xs: &Tensor) -> Result<Tensor> {
        let (b, s, c, h, w) = xs.shape().dims5()?;
        let xs = xs.reshape((b * s, c, h, w))?;
        let xs = self.layers.patch_embed.forward(&xs)?;
        let cls_token = self.prepare_cls_token(b, s)?;
        let xs = Tensor::cat(&[cls_token, xs], 1)?;
        let xs = xs.broadcast_add(&self.interpolate_pos_encoding(&xs, w, h)?)?;
        // (b s) n c -> b s n c
        let xs = xs.reshape((b, s, xs.shape().dims()[1], xs.shape().dims()[2]))?;
        Ok(xs)
    }

    fn prepare_cls_token(&self, b: usize, s: usize) -> Result<Tensor> {
        let (_ignore_1, _ignore_2, c) = self.cls_token.shape().dims3()?;
        let cls_token = self.cls_token.broadcast_as((b, s, c))?;
        let cls_token = cls_token.reshape((b * s, (), c))?;
        Ok(cls_token)
    }

    fn interpolate_pos_encoding(&self, xs: &Tensor, w: usize, h: usize) -> Result<Tensor> {
        let previous_dtype = xs.dtype();
        let npatch = xs.shape().dims()[1] - 1;
        let n = self.pos_embed.shape().dims()[1] - 1;
        if npatch == n && w == h {
            return Ok(self.pos_embed.clone());
        }

        let pos_embed = self.pos_embed.to_dtype(DType::F32)?;
        let class_pos_embed = pos_embed.narrow(1, 0, 1)?.squeeze(1)?;
        let patch_pos_embed = pos_embed.narrow(1, 1, n)?;
        let dim = xs.shape().dims()[xs.rank() - 1];

        let m = (n as f64).sqrt() as usize;
        assert!(n == m * m);

        let w0 = w / self.config.patch_size;
        let h0 = h / self.config.patch_size;
        // Historical kludge: add a small number to avoid floating point error in the
        // interpolation, see https://github.com/facebookresearch/dino/issues/8
        // Note: still needed for backward-compatibility, the underlying operators are using
        // both output size and scale factors
        // let sx = (w0 as f64 + self.config.interpolate_offset) / m as f64;
        // let sy = (h0 as f64 + self.config.interpolate_offset) / m as f64;
        // let scale_factor = (sx, sy);

        let patch_pos_embed = patch_pos_embed
            // 1. Reshape: (1, N, dim) -> (1, M, M, dim)
            .reshape((1, m, m, dim))?
            // 2. Permute: (1, M, M, dim) -> (1, dim, M, M)
            .permute((0, 3, 1, 2))?
            // 3. Upsample: Replace bicubic with upsample_bilinear2d (closest built-in)
            // NB: The original pytorch implementation uses bicubic interpolation
            //     with anti-aliasing. We don't have that built-in in candle, so we
            //     use bilinear interpolation instead.
            .upsample_bilinear2d(w0, h0, false)?;

        let patch_pos_embed = patch_pos_embed.permute((0, 2, 3, 1))?;
        let patch_pos_embed = patch_pos_embed.reshape((1, (), dim))?;
        let pos_embed = Tensor::cat(&[class_pos_embed.unsqueeze(0)?, patch_pos_embed], 1)?
            .to_dtype(previous_dtype)?;
        Ok(pos_embed)
    }
}
