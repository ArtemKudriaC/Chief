use anyhow::{bail, Context, Result};
use base64::{engine::general_purpose::STANDARD, Engine};
use image::{codecs::jpeg::JpegEncoder, ImageReader, Limits};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

use super::Output;

const MAX_BATCH: usize = 12;
const MAX_INPUT_BYTES: u64 = 24 * 1024 * 1024;

pub fn paths(value: &Value) -> Result<Vec<PathBuf>> {
    let list = value
        .as_array()
        .filter(|list| !list.is_empty() && list.len() <= MAX_BATCH)
        .context("Provide between 1 and 12 image paths")?;
    list.iter()
        .map(|value| {
            let path = value
                .as_str()
                .filter(|path| !path.is_empty() && path.len() <= 4096)
                .context("Invalid image path")?;
            if let Some(rest) = path.strip_prefix("~/") {
                return Ok(dirs::home_dir().context("No home directory")?.join(rest));
            }
            let path = PathBuf::from(path);
            if !path.is_absolute() {
                bail!("Use an absolute image path or a path starting with ~/");
            }
            Ok(path)
        })
        .collect()
}

pub async fn inspect(paths: Vec<PathBuf>) -> Result<Output> {
    tokio::task::spawn_blocking(move || {
        let mut content = Vec::new();
        for path in paths {
            let caption = match shrink(&path) {
                Ok(data) => {
                    content.push(json!({"type":"text","text":format!("Image: {}", path.display())}));
                    content.push(json!({"type":"image","source":{"type":"base64","media_type":"image/jpeg","data":data}}));
                    continue;
                }
                Err(error) => format!("Could not inspect {}: {error:#}", path.display()),
            };
            content.push(json!({"type":"text","text":caption}));
        }
        Ok(Output { content, card: None })
    }).await?
}

fn shrink(path: &Path) -> Result<String> {
    let meta = std::fs::metadata(path)?;
    if !meta.is_file() || meta.len() > MAX_INPUT_BYTES {
        bail!("Expected an image file under 24 MiB");
    }
    let mut reader = ImageReader::open(path)?.with_guessed_format()?;
    let mut limits = Limits::default();
    limits.max_image_width = Some(16_384);
    limits.max_image_height = Some(16_384);
    limits.max_alloc = Some(128 * 1024 * 1024);
    reader.limits(limits);
    let image = reader.decode()?.thumbnail(512, 512).to_rgb8();
    let mut jpeg = Vec::new();
    JpegEncoder::new_with_quality(&mut jpeg, 78).encode_image(&image)?;
    Ok(STANDARD.encode(jpeg))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn caps_batch_and_dimensions() {
        assert!(paths(&json!(vec!["/tmp/test.png"; 13])).is_err());
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("photo.png");
        image::RgbImage::new(900, 600).save(&file).unwrap();
        let raw = STANDARD.decode(shrink(&file).unwrap()).unwrap();
        let image = image::load_from_memory(&raw).unwrap();
        assert_eq!((image.width(), image.height()), (512, 341));
    }
}
