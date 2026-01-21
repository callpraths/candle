use candle::{Module, Result, Tensor};
use candle_nn::VarBuilder;

pub struct PatchEmbed {
    config: PatchEmbedConfig,
    proj: candle_nn::Conv2d,
}

#[derive(Debug, Clone, Copy)]
pub struct PatchEmbedConfig {
    img_size: usize,
    patch_size: usize,
    in_chans: usize,
    embed_dim: usize,
}

impl PatchEmbedConfig {
    pub fn large() -> Self {
        Self {
            img_size: 518,
            patch_size: 14,
            in_chans: 3,
            embed_dim: 1024,
        }
    }

    pub fn patch_size(&self) -> usize {
        self.patch_size
    }
}

impl PatchEmbed {
    pub fn new(config: PatchEmbedConfig, vb: VarBuilder) -> Result<Self> {
        let proj = candle_nn::conv2d(
            config.in_chans,
            config.embed_dim,
            config.patch_size,
            candle_nn::Conv2dConfig {
                stride: config.patch_size,
                ..Default::default()
            },
            vb.pp("proj"),
        )?;
        Ok(Self { config, proj })
    }
}

impl Module for PatchEmbed {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        self.ensure_input_is_correct_shape(xs)?;
        let xs = self.proj.forward(xs)?;
        let (bs, c, h, w) = xs.shape().dims4()?;
        let xs = xs.reshape((bs, c, h * w))?;
        let xs = xs.transpose(1, 2)?;
        Ok(xs)
    }
}

impl PatchEmbed {
    fn ensure_input_is_correct_shape(&self, xs: &Tensor) -> Result<()> {
        let (_b, _c, h, w) = xs.shape().dims4()?;
        if h % self.config.patch_size != 0 {
            candle::bail!("height is not a multiple of patch size");
        }
        if w % self.config.patch_size != 0 {
            candle::bail!("width is not a multiple of patch size");
        }
        Ok(())
    }
}
