use candle::{Module, Result, Tensor};
use candle_nn::VarBuilder;

mod layers;

#[derive(Debug, Clone, Copy)]
pub struct DinoVisionTransformerConfig {
    patch_embed: layers::patch_embed::PatchEmbedConfig,
}

impl DinoVisionTransformerConfig {
    pub fn large() -> Self {
        Self {
            patch_embed: layers::patch_embed::PatchEmbedConfig::large(),
        }
    }

    pub fn patch_embed(&self) -> &layers::patch_embed::PatchEmbedConfig {
        &self.patch_embed
    }
}

pub struct DinoVisionTransformer {
    config: DinoVisionTransformerConfig,
    layers: Layers,
}

struct Layers {
    patch_embed: layers::patch_embed::PatchEmbed,
}

impl DinoVisionTransformer {
    pub fn new(config: DinoVisionTransformerConfig, vb: VarBuilder) -> Result<Self> {
        let vb = vb.pp("pretrained");
        let patch_embed =
            layers::patch_embed::PatchEmbed::new(config.patch_embed, vb.pp("patch_embed"))?;
        Ok(Self {
            config,
            layers: Layers { patch_embed },
        })
    }
}

impl Module for DinoVisionTransformer {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        self.get_intermediate_layers(xs)
    }
}

impl DinoVisionTransformer {
    fn get_intermediate_layers(&self, xs: &Tensor) -> Result<Tensor> {
        let xs = self.get_intermediate_layers_not_chunked(xs)?;
        Ok(xs)
    }

    fn get_intermediate_layers_not_chunked(&self, xs: &Tensor) -> Result<Tensor> {
        let xs = self.prepare_tokens_with_masks(xs)?;
        Ok(xs)
    }

    fn prepare_tokens_with_masks(&self, xs: &Tensor) -> Result<Tensor> {
        let (b, s, c, h, w) = xs.shape().dims5()?;
        let xs = xs.reshape((b * s, c, h, w))?;
        let xs = self.layers.patch_embed.forward(&xs)?;
        dbg!(&xs.shape());
        Ok(xs)
    }
}
