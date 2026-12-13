use anyhow::{bail, Context, Result};
use base64::{engine::general_purpose::STANDARD, Engine};
use image::{codecs::jpeg::JpegEncoder, imageops::FilterType, ImageReader, Limits};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    Arc, Mutex,
};

const MAX_INPUT_BYTES: u64 = 32 * 1024 * 1024;
const MAX_VISION_EDGE: u32 = 1280;
const THUMB_MAX_W: u32 = 240;
const THUMB_MAX_H: u32 = 160;

/// Owns a temporary screen-region PNG and deletes it automatically on drop.
#[derive(Debug)]
pub struct RegionCapture {
    pub id: String,
    pub path: PathBuf,
}

impl RegionCapture {
    pub fn new(id: String, path: PathBuf) -> Self {
        Self { id, path }
    }
}

impl Drop for RegionCapture {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// Holds an attached screen region between capture and turn submission/cancellation.
#[derive(Default)]
pub struct RegionStore {
    pending: Mutex<Option<RegionCapture>>,
    capturing: Arc<AtomicBool>,
}

pub struct CaptureLock(Arc<AtomicBool>);

impl Drop for CaptureLock {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

impl RegionStore {
    pub fn try_begin_capture(&self) -> Option<CaptureLock> {
        self.capturing
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .ok()
            .map(|_| CaptureLock(self.capturing.clone()))
    }

    pub fn replace(&self, capture: RegionCapture) {
        let previous = {
            let mut slot = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            slot.replace(capture)
        };
        drop(previous);
    }

    pub fn take(&self) -> Option<RegionCapture> {
        self.pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
    }

    pub fn clear(&self) {
        let previous = self.take();
        drop(previous);
    }
}

pub async fn capture_interactive() -> Result<Option<RegionCapture>> {
    #[cfg(not(target_os = "macos"))]
    bail!("Interactive screen-region capture is available on macOS");

    #[cfg(target_os = "macos")]
    {
        let id = new_uuid();
        let path = PathBuf::from(format!("/tmp/chief-region-{id}.png"));
        let status = tokio::process::Command::new("/usr/sbin/screencapture")
            .args(["-i", "-x"])
            .arg(&path)
            .kill_on_drop(true)
            .status()
            .await
            .context("Could not run macOS screencapture")?;
        Ok(validate_captured_file(status.success(), id, path))
    }
}

/// Validates a screencapture output file; deletes empty/canceled artifacts and returns `None`.
pub fn validate_captured_file(
    success: bool,
    id: String,
    path: PathBuf,
) -> Option<RegionCapture> {
    if !success {
        let _ = fs::remove_file(&path);
        return None;
    }
    match fs::symlink_metadata(&path) {
        Ok(meta) if meta.is_file() && meta.len() > 0 => Some(RegionCapture::new(id, path)),
        Ok(_) => {
            let _ = fs::remove_file(&path);
            None
        }
        Err(_) => None,
    }
}

pub fn encode_thumbnail(path: &Path) -> Result<(String, u32, u32)> {
    let img = decode_bounded(path)?;
    let (width, height) = (img.width(), img.height());
    let thumb = img.thumbnail(THUMB_MAX_W, THUMB_MAX_H).to_rgb8();
    let mut jpeg = Vec::new();
    JpegEncoder::new_with_quality(&mut jpeg, 78).encode_image(&thumb)?;
    Ok((
        format!("data:image/jpeg;base64,{}", STANDARD.encode(jpeg)),
        width,
        height,
    ))
}

pub fn encode_for_vision(path: &Path) -> Result<String> {
    let img = decode_bounded(path)?;
    let resized = if img.width() > MAX_VISION_EDGE || img.height() > MAX_VISION_EDGE {
        img.resize(MAX_VISION_EDGE, MAX_VISION_EDGE, FilterType::Lanczos3)
    } else {
        img
    };
    let rgb = resized.to_rgb8();
    let mut jpeg = Vec::new();
    JpegEncoder::new_with_quality(&mut jpeg, 86).encode_image(&rgb)?;
    Ok(STANDARD.encode(jpeg))
}

fn decode_bounded(path: &Path) -> Result<image::DynamicImage> {
    let meta = fs::metadata(path)?;
    if !meta.is_file() || meta.len() == 0 || meta.len() > MAX_INPUT_BYTES {
        bail!("Expected a non-empty captured region under 32 MiB");
    }
    let mut reader = ImageReader::open(path)?.with_guessed_format()?;
    let mut limits = Limits::default();
    limits.max_image_width = Some(16_384);
    limits.max_image_height = Some(16_384);
    limits.max_alloc = Some(128 * 1024 * 1024);
    reader.limits(limits);
    reader.decode().context("Could not decode captured region")
}

#[cfg(target_os = "macos")]
fn new_uuid() -> String {
    use std::io::Read;
    let mut bytes = [0u8; 16];
    if let Ok(mut f) = fs::File::open("/dev/urandom") {
        if f.read_exact(&mut bytes).is_ok() {
            bytes[6] = (bytes[6] & 0x0f) | 0x40;
            bytes[8] = (bytes[8] & 0x3f) | 0x80;
            return format!(
                "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
                bytes[0], bytes[1], bytes[2], bytes[3],
                bytes[4], bytes[5], bytes[6], bytes[7],
                bytes[8], bytes[9], bytes[10], bytes[11],
                bytes[12], bytes[13], bytes[14], bytes[15]
            );
        }
    }
    static SEQ: AtomicU64 = AtomicU64::new(1);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or_default();
    format!("{}-{}-{}", std::process::id(), nanos, SEQ.fetch_add(1, Ordering::Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abort_on_missing_or_empty_file_cleans_up_silently() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("missing.png");
        assert!(validate_captured_file(true, "id1".into(), missing).is_none());

        let empty = dir.path().join("empty.png");
        fs::write(&empty, b"").unwrap();
        assert!(validate_captured_file(true, "id2".into(), empty.clone()).is_none());
        assert!(!empty.exists(), "empty file must be removed");

        let canceled = dir.path().join("canceled.png");
        fs::write(&canceled, b"partial").unwrap();
        assert!(validate_captured_file(false, "id3".into(), canceled.clone()).is_none());
        assert!(!canceled.exists(), "canceled file must be removed");
    }

    #[test]
    fn region_store_deletes_temp_png_on_cancel_replace_and_drop() {
        let dir = tempfile::tempdir().unwrap();
        let p1 = dir.path().join("r1.png");
        let p2 = dir.path().join("r2.png");
        fs::write(&p1, b"png1").unwrap();
        fs::write(&p2, b"png2").unwrap();

        let store = RegionStore::default();
        store.replace(RegionCapture::new("1".into(), p1.clone()));
        assert!(p1.exists());

        // Replacing removes the old file automatically
        store.replace(RegionCapture::new("2".into(), p2.clone()));
        assert!(!p1.exists());
        assert!(p2.exists());

        // Clearing removes the current file
        store.clear();
        assert!(!p2.exists());

        // Taking transfers ownership; dropping deletes the file when turn finishes
        let p3 = dir.path().join("r3.png");
        fs::write(&p3, b"png3").unwrap();
        store.replace(RegionCapture::new("3".into(), p3.clone()));
        let owned = store.take().expect("capture taken");
        assert!(p3.exists());
        drop(owned);
        assert!(!p3.exists());
    }

    #[test]
    fn encode_for_vision_caps_at_1280px_and_keeps_small_crops_crisp() {
        let dir = tempfile::tempdir().unwrap();

        let large = dir.path().join("large.png");
        image::RgbImage::new(2560, 1440).save(&large).unwrap();
        let b64 = encode_for_vision(&large).unwrap();
        let decoded = image::load_from_memory(&STANDARD.decode(b64).unwrap()).unwrap();
        assert_eq!((decoded.width(), decoded.height()), (1280, 720));

        let small = dir.path().join("small.png");
        image::RgbImage::new(640, 400).save(&small).unwrap();
        let b64_small = encode_for_vision(&small).unwrap();
        let decoded_small = image::load_from_memory(&STANDARD.decode(b64_small).unwrap()).unwrap();
        assert_eq!((decoded_small.width(), decoded_small.height()), (640, 400));

        let (thumb, w, h) = encode_thumbnail(&large).unwrap();
        assert!(thumb.starts_with("data:image/jpeg;base64,"));
        assert_eq!((w, h), (2560, 1440));
    }
}
