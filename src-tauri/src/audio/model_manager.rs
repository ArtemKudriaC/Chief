//! Whisper `large-v3-turbo` model lifecycle for Settings: status detection, cancellable
//! streaming download to `.part`, byte-size verification before atomic rename, and config sync.

use anyhow::{bail, Context, Result};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    Arc, Mutex,
};
use std::time::Duration;
use tauri::{AppHandle, Emitter};
use tokio::io::AsyncWriteExt;

use crate::config::LiveConfig;

pub const WHISPER_SIZE_BYTES: u64 = 574_041_195;
pub const WHISPER_SHA256: &str =
    "394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2";
pub const WHISPER_URL: &str = "https://huggingface.co/ggerganov/whisper.cpp/resolve/98aa99a0a9db05ae2342309f5096248665f7cba3/ggml-large-v3-turbo-q5_0.bin?download=true";

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum WhisperModelState {
    Installed { bytes: u64 },
    Downloading {
        bytes_downloaded: u64,
        total_bytes: u64,
        percent: u8,
    },
    NotInstalled,
    SizeMismatch { bytes: u64, expected_bytes: u64 },
    Corrupted { detail: String },
}

impl WhisperModelState {
    pub fn status(&self) -> &'static str {
        match self {
            Self::Installed { .. } => "installed",
            Self::Downloading { .. } => "downloading",
            Self::NotInstalled => "not_installed",
            Self::SizeMismatch { .. } => "size_mismatch",
            Self::Corrupted { .. } => "corrupted",
        }
    }

    pub fn bytes(&self) -> Option<u64> {
        match self {
            Self::Installed { bytes } | Self::SizeMismatch { bytes, .. } => Some(*bytes),
            Self::Downloading { bytes_downloaded, .. } => Some(*bytes_downloaded),
            Self::NotInstalled | Self::Corrupted { .. } => None,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct WhisperModelStatus {
    pub state: WhisperModelState,
    pub status: String,
    pub path: String,
    pub bytes: Option<u64>,
    pub expected_bytes: u64,
    pub bytes_downloaded: u64,
    pub total_bytes: u64,
    pub percent: u8,
}

impl WhisperModelStatus {
    fn from_state(path: &Path, state: WhisperModelState) -> Self {
        let (bytes_downloaded, total_bytes, percent) = match &state {
            WhisperModelState::Downloading {
                bytes_downloaded,
                total_bytes,
                percent,
            } => (*bytes_downloaded, *total_bytes, *percent),
            _ => (state.bytes().unwrap_or(0), WHISPER_SIZE_BYTES, 0),
        };
        Self {
            status: state.status().to_owned(),
            bytes: state.bytes(),
            state,
            path: path.display().to_string(),
            expected_bytes: WHISPER_SIZE_BYTES,
            bytes_downloaded,
            total_bytes,
            percent,
        }
    }
}

#[derive(Serialize, Clone)]
pub struct WhisperProgress {
    pub bytes_downloaded: u64,
    pub total_bytes: u64,
    pub percent: u8,
}

#[derive(Default)]
struct ActiveDownload {
    cancel: Arc<AtomicBool>,
    bytes_downloaded: Arc<AtomicU64>,
}

/// Tracks at most one active Whisper model download across Settings window lifetimes.
#[derive(Default, Clone)]
pub struct WhisperModelManager {
    active: Arc<Mutex<Option<ActiveDownload>>>,
}

impl WhisperModelManager {
    pub fn status(&self, path: &Path) -> WhisperModelStatus {
        if let Some(active) = self
            .active
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
        {
            let bytes = active.bytes_downloaded.load(Ordering::Relaxed).min(WHISPER_SIZE_BYTES);
            let percent = ((bytes as u128 * 100 / u128::from(WHISPER_SIZE_BYTES)) as u8).min(100);
            return WhisperModelStatus::from_state(
                path,
                WhisperModelState::Downloading {
                    bytes_downloaded: bytes,
                    total_bytes: WHISPER_SIZE_BYTES,
                    percent,
                },
            );
        }
        WhisperModelStatus::from_state(path, detect_state(path, WHISPER_SIZE_BYTES))
    }

    pub fn is_downloading(&self) -> bool {
        self.active
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }

    fn begin_download(&self) -> Result<(Arc<AtomicBool>, Arc<AtomicU64>)> {
        let mut active = self.active.lock().unwrap_or_else(|e| e.into_inner());
        if active.is_some() {
            bail!("Whisper model download is already in progress");
        }
        let cancel = Arc::new(AtomicBool::new(false));
        let bytes = Arc::new(AtomicU64::new(0));
        *active = Some(ActiveDownload {
            cancel: cancel.clone(),
            bytes_downloaded: bytes.clone(),
        });
        Ok((cancel, bytes))
    }

    pub fn cancel(&self) -> bool {
        if let Some(active) = self
            .active
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
        {
            active.cancel.store(true, Ordering::Release);
            true
        } else {
            false
        }
    }

    fn clear(&self) {
        *self.active.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

pub fn detect_state(path: &Path, expected_bytes: u64) -> WhisperModelState {
    match std::fs::symlink_metadata(path) {
        Err(_) => WhisperModelState::NotInstalled,
        Ok(meta) if !meta.is_file() => WhisperModelState::Corrupted {
            detail: "model path is not a regular file".into(),
        },
        Ok(meta) if meta.len() != expected_bytes => WhisperModelState::SizeMismatch {
            bytes: meta.len(),
            expected_bytes,
        },
        Ok(meta) => WhisperModelState::Installed { bytes: meta.len() },
    }
}

/// Verifies the completed `.part` file size, then atomically renames it into place.
pub fn finalize_part(part: &Path, dest: &Path, expected_bytes: u64) -> Result<u64> {
    let bytes = std::fs::metadata(part)
        .with_context(|| format!("Incomplete model file missing at {}", part.display()))?
        .len();
    if bytes != expected_bytes {
        bail!(
            "Downloaded model size mismatch: got {bytes} bytes, expected {expected_bytes}"
        );
    }
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::rename(part, dest)
        .with_context(|| format!("Could not move model into {}", dest.display()))?;
    if let Some(parent) = dest.parent() {
        if let Ok(dir) = std::fs::File::open(parent) {
            let _ = dir.sync_all();
        }
    }
    Ok(bytes)
}

struct PartCleanup<'a> {
    part: &'a Path,
    armed: bool,
}

impl Drop for PartCleanup<'_> {
    fn drop(&mut self) {
        if self.armed {
            let _ = std::fs::remove_file(self.part);
        }
    }
}

/// Streams the Whisper model into `<dest>.part`, emits progress events to Settings, verifies
/// size + SHA-256 before atomic rename, and records the installed path in `config.toml`.
pub async fn download_whisper(
    app: &AppHandle,
    manager: &WhisperModelManager,
    dest: &Path,
    live: &LiveConfig,
) -> Result<u64> {
    let (cancel, bytes_counter) = manager.begin_download()?;
    struct Clear<'a>(&'a WhisperModelManager);
    impl Drop for Clear<'_> {
        fn drop(&mut self) {
            self.0.clear();
        }
    }
    let _clear = Clear(manager);
    if let Ok(meta) = std::fs::symlink_metadata(dest) {
        if meta.is_file() && meta.len() == WHISPER_SIZE_BYTES {
            live.edit(|config| {
                config.audio.whisper_model_path = Some(dest.display().to_string());
            })?;
            return Ok(WHISPER_SIZE_BYTES);
        }
    }
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let part = PathBuf::from(format!("{}.part", dest.display()));
    if std::fs::symlink_metadata(&part).is_ok() {
        std::fs::remove_file(&part).ok();
    }
    let mut cleanup = PartCleanup {
        part: &part,
        armed: true,
    };
    let file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&part)
        .with_context(|| format!("Could not create {}", part.display()))?;
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(15))
        .read_timeout(Duration::from_secs(30))
        .timeout(Duration::from_secs(3600))
        .build()?;
    let response = tokio::select! {
        response = client.get(WHISPER_URL).send() => response?.error_for_status()?,
        _ = wait_cancelled(&cancel) => bail!("Whisper model download cancelled"),
    };
    let mut chunks = response.bytes_stream();
    let mut file = tokio::fs::File::from_std(file);
    let mut hash = Sha256::new();
    let mut bytes = 0u64;
    let mut last_percent = u8::MAX;
    let total = WHISPER_SIZE_BYTES;
    loop {
        let chunk = tokio::select! {
            chunk = chunks.next() => chunk,
            _ = wait_cancelled(&cancel) => bail!("Whisper model download cancelled"),
        };
        let Some(chunk) = chunk else { break };
        let chunk = chunk?;
        if cancel.load(Ordering::Acquire) {
            bail!("Whisper model download cancelled");
        }
        bytes += chunk.len() as u64;
        if bytes > total {
            bail!("Whisper model download exceeded the expected size");
        }
        hash.update(&chunk);
        file.write_all(&chunk).await?;
        bytes_counter.store(bytes, Ordering::Relaxed);
        let percent = ((bytes as u128 * 100 / u128::from(total)) as u8).min(100);
        if percent != last_percent {
            let _ = app.emit_to(
                crate::settings::LABEL,
                "chief:whisper-progress",
                WhisperProgress {
                    bytes_downloaded: bytes,
                    total_bytes: total,
                    percent,
                },
            );
            last_percent = percent;
        }
    }
    if cancel.load(Ordering::Acquire) {
        bail!("Whisper model download cancelled");
    }
    if bytes != total {
        bail!("Incomplete Whisper model download: got {bytes} of {total} bytes");
    }
    if format!("{:x}", hash.finalize()) != WHISPER_SHA256 {
        bail!("Downloaded Whisper model failed SHA-256 verification");
    }
    file.sync_all().await?;
    drop(file);
    if cancel.load(Ordering::Acquire) {
        bail!("Whisper model download cancelled");
    }
    let installed = finalize_part(&part, dest, total)?;
    cleanup.armed = false;
    live.edit(|config| {
        config.audio.whisper_model_path = Some(dest.display().to_string());
    })
    .context("Whisper model installed, but config.toml could not be updated")?;
    let _ = app.emit_to(
        crate::settings::LABEL,
        "chief:whisper-progress",
        WhisperProgress {
            bytes_downloaded: total,
            total_bytes: total,
            percent: 100,
        },
    );
    Ok(installed)
}

async fn wait_cancelled(cancel: &Arc<AtomicBool>) {
    loop {
        if cancel.load(Ordering::Acquire) {
            return;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_status_detects_installed_not_installed_and_size_mismatch() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("ggml-test.bin");
        assert_eq!(detect_state(&path, 10), WhisperModelState::NotInstalled);
        assert_eq!(detect_state(&path, 10).status(), "not_installed");

        std::fs::write(&path, b"short").unwrap();
        assert_eq!(
            detect_state(&path, 10),
            WhisperModelState::SizeMismatch {
                bytes: 5,
                expected_bytes: 10
            }
        );
        assert_eq!(detect_state(&path, 10).status(), "size_mismatch");

        std::fs::write(&path, b"0123456789").unwrap();
        assert_eq!(
            detect_state(&path, 10),
            WhisperModelState::Installed { bytes: 10 }
        );
        assert_eq!(detect_state(&path, 10).status(), "installed");
    }

    #[test]
    fn part_finalization_verifies_size_and_renames_atomically() {
        let dir = tempfile::tempdir().unwrap();
        let part = dir.path().join("model.bin.part");
        let dest = dir.path().join("model.bin");
        std::fs::write(&part, b"12345").unwrap();
        assert!(finalize_part(&part, &dest, 10).is_err());
        assert!(!dest.exists(), "size mismatch must not replace destination");
        assert!(part.exists(), "failed finalize keeps the partial file for cleanup");

        std::fs::write(&part, b"0123456789").unwrap();
        assert_eq!(finalize_part(&part, &dest, 10).unwrap(), 10);
        assert!(!part.exists());
        assert_eq!(std::fs::read(&dest).unwrap(), b"0123456789");
    }

    #[test]
    fn manager_reports_downloading_state_and_cancels() {
        let manager = WhisperModelManager::default();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.bin");
        let (cancel, bytes) = manager.begin_download().unwrap();
        bytes.store(WHISPER_SIZE_BYTES / 2, Ordering::Relaxed);
        let status = manager.status(&path);
        assert_eq!(status.status, "downloading");
        assert!(status.percent >= 49);
        assert!(manager.is_downloading());
        assert!(manager.begin_download().is_err());
        assert!(manager.cancel());
        assert!(cancel.load(Ordering::Acquire));
        manager.clear();
        assert_eq!(manager.status(&path).status, "not_installed");
    }
}
