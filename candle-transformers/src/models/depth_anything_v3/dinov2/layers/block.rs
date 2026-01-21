use candle::{Module, Result, Tensor};
use candle_nn::VarBuilder;

#[derive(Debug, Clone, Copy)]
pub struct BlockConfig {}

impl BlockConfig {
    pub fn large() -> Self {
        Self {}
    }
}

pub struct Block {
    config: BlockConfig,
}

impl Block {
    pub fn new(config: BlockConfig, vb: VarBuilder) -> Result<Self> {
        Ok(Self { config })
    }
}

impl Module for Block {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        todo!()
    }
}
