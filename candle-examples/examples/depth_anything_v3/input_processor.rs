use candle::{DType, Device, Tensor};
use candle_examples::load_image;
use std::path::PathBuf;

// The default resolution input images are sampled into by the python
// implementation.
const MAGIC_INPUT_IMAGE_TARGET_SIZE: usize = 504;

/// Load a preprocess input images.
/// As in src/depth_anything_3/utils/io/input_processor.py
///
/// TODO(prprabhu)
/// - Process images in parallel.
/// - Downsample resolution to resize.
/// - Crop all images to be the same size (via center cropping).
pub fn process_input_images(
    device: &Device,
    image_paths: Vec<PathBuf>,
    patch_size: usize,
) -> candle::Result<Tensor> {
    let images = image_paths
        .into_iter()
        .map(|path| {
            // This will resize via cropping. The default in the python
            // implementation is by downsampling.
            let (image, _original_height, _original_width) =
                load_image(&path, Some(MAGIC_INPUT_IMAGE_TARGET_SIZE))?;
            let image = resize_to_multiple_of_patch_size(image, patch_size)?;
            let image = image.to_dtype(DType::F32)?.to_device(device)?;
            normalize_image(image)
        })
        .collect::<candle::Result<Vec<_>>>()?;
    // Unsqueeze the batch dimension.
    Tensor::stack(&images, 0)?.unsqueeze(0)
}

// Taken from src/depth_anything_3/utils/io/input_processor.py
const MAGIC_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const MAGIC_STD: [f32; 3] = [0.229, 0.224, 0.225];

fn resize_to_multiple_of_patch_size(image: Tensor, patch_size: usize) -> candle::Result<Tensor> {
    dbg!(&image.shape());
    let (_c, h, w) = image.shape().dims3()?;
    let new_h = (h / patch_size) * patch_size;
    let new_w = (w / patch_size) * patch_size;
    if new_h == h && new_w == w {
        return Ok(image);
    }

    let left = (w - new_w) / 2;
    let top = (h - new_h) / 2;
    image.narrow(1, top, new_h)?.narrow(2, left, new_w)
}

fn normalize_image(image: Tensor) -> candle::Result<Tensor> {
    let mean_tensor = Tensor::from_vec(MAGIC_MEAN.to_vec(), (3, 1, 1), &image.device())?
        .broadcast_as(image.shape())?;
    let std_tensor = Tensor::from_vec(MAGIC_STD.to_vec(), (3, 1, 1), &image.device())?
        .broadcast_as(image.shape())?;
    image.sub(&mean_tensor)?.div(&std_tensor)
}
