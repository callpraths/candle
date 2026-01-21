use candle::{DType, Module};
use candle_nn::VarBuilder;
use candle_transformers::models::depth_anything_v3::{DepthAnythingV3, DepthAnythingV3Config};
use clap::Parser;
use std::{fs, path::PathBuf};

mod input_processor;

#[derive(Parser)]
struct Args {
    #[arg(long)]
    input_dir: PathBuf,

    #[arg(long)]
    cpu: bool,
}

pub fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    let device = candle_examples::device(args.cpu)?;

    let model_file = {
        let api = hf_hub::api::sync::Api::new()?;
        let api = api.model("depth-anything/da3-large".into());
        api.get("model.safetensors")?
    };
    println!("Model file: {}", model_file.display());

    let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[model_file], DType::F32, &device)? };

    let image_paths: Vec<_> = fs::read_dir(&args.input_dir)?
        .into_iter()
        .filter_map(|entry| {
            entry
                .ok()
                .and_then(|entry| entry.path().is_file().then(|| entry.path()))
        })
        .collect();
    print!("Found {} images to process", image_paths.len());

    let config = DepthAnythingV3Config::large();

    let images = input_processor::process_input_images(
        &device,
        image_paths,
        config.backbone().patch_embed().patch_size(),
    )?;
    println!("Processed images: {:?}", images.shape());

    let model = DepthAnythingV3::new(DepthAnythingV3Config::large(), vb)?;

    match model.forward(&images) {
        Ok(features) => println!("Features: {:?}", features.shape()),
        Err(err) => println!("Error: {:?}", err),
    }

    Ok(())
}
