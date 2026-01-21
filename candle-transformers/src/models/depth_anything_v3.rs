use candle::{Error, Module, Result, Tensor};
use candle_nn::{VarBuilder, VarMap};

mod dinov2;
mod reference_view_selector;

#[derive(Debug, Clone, Copy)]
pub struct DepthAnythingV3Config {
    // Called `backbone` to match the pytorch implementation.
    backbone: dinov2::DinoVisionTransformerConfig,
}

impl DepthAnythingV3Config {
    pub fn large() -> Self {
        Self {
            backbone: dinov2::DinoVisionTransformerConfig::large(),
        }
    }

    pub fn backbone(&self) -> &dinov2::DinoVisionTransformerConfig {
        &self.backbone
    }
}

pub struct DepthAnythingV3 {
    backbone: dinov2::DinoVisionTransformer,
}

impl DepthAnythingV3 {
    pub fn new(config: DepthAnythingV3Config, mut vb: VarBuilder) -> Result<Self> {
        let vb = vb.pp("model");

        let backbone = dinov2::DinoVisionTransformer::new(config.backbone, vb.pp("backbone"))?;
        Ok(Self { backbone })
    }
}

impl Module for DepthAnythingV3 {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        self.backbone.forward(xs)
    }
}
