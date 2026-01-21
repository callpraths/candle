use std::collections::HashMap;

use candle::{Device, Module, Result, Tensor};

#[derive(Debug, Clone, Copy)]
pub struct RopeConfig {
    rope_freq: usize,
}

impl RopeConfig {
    pub fn large() -> Self {
        Self { rope_freq: 100 }
    }
}

pub struct Rope {
    config: RopeConfig,
}

impl Rope {
    pub fn new(config: RopeConfig) -> Result<Self> {
        Ok(Self { config })
    }
}

impl Module for Rope {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        todo!()
    }
}

/// Generates and caches 2D spatial positions for patches in a grid.
///
/// This struct efficiently manages the generation of spatial coordinates for patches
/// in a 2D grid, caching results to avoid redundant computations.
pub struct PositionGetter {
    position_cache: HashMap<(usize, usize), Tensor>,
}

impl PositionGetter {
    pub fn new() -> Self {
        Self {
            position_cache: HashMap::new(),
        }
    }

    pub fn get(
        &mut self,
        device: &Device,
        batch_size: usize,
        height: usize,
        width: usize,
    ) -> Result<Tensor> {
        todo!();
        //  if (height, width) not in self.position_cache:
        // if !self.position_cache.contains_key(&(height, width)) {
        //     let y_coords = Tensor::arange(0, height as i64, device)?;
        //     let x_coords = Tensor::arange(0, width as i64, device)?;
        //     let positions = Tensor::cartesian_prod(&y_coords, &x_coords)?;
        //     self.position_cache.insert((height, width), positions);
        // }
        //     y_coords = torch.arange(height, device=device)
        //     x_coords = torch.arange(width, device=device)
        //     positions = torch.cartesian_prod(y_coords, x_coords)
        //     self.position_cache[height, width] = positions

        // cached_positions = self.position_cache[height, width]
        // return cached_positions.view(1, height * width, 2).expand(batch_size, -1, -1).clone()
    }
}
