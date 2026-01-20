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
    let image_paths: Vec<_> = fs::read_dir(&args.input_dir)?
        .into_iter()
        .filter_map(|entry| {
            entry
                .ok()
                .and_then(|entry| entry.path().is_file().then(|| entry.path()))
        })
        .collect();
    print!("Found {} images to process", image_paths.len());

    let device = candle_examples::device(args.cpu)?;
    let images = input_processor::process_input_images(&device, image_paths)?;
    println!("Processed images: {:?}", images.shape());

    Ok(())
}
