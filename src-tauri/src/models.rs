//! Runtime paths and defaults for the Phase 3 models.

use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};

use crate::config::Config;

pub const WHISPER: &str = "ggml-large-v3-turbo-q5_0.bin";
pub const KWS: &str = "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01";
pub const VAD: &str = "silero_vad.onnx";
pub const ENGLISH_VOICE: &str = "vits-piper-en_US-lessac-medium";
pub const RUSSIAN_VOICE: &str = "vits-piper-ru_RU-irina-medium";

#[derive(Clone)]
pub struct Models(PathBuf);

impl Models {
    pub fn from_config() -> Self {
        Self(Config::chief_dir().join("models"))
    }

    pub fn file(&self, relative: impl AsRef<Path>) -> Result<PathBuf> {
        let path = self.0.join(relative);
        if !path.is_file() {
            bail!(
                "Model file is missing at {}. Run scripts/fetch-models.sh.",
                path.display()
            );
        }
        Ok(path)
    }

    pub fn piper(&self, id: &str) -> Result<(String, String, String)> {
        if !id.starts_with("vits-piper-")
            || !id
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-'))
        {
            bail!("Use a Piper model directory name such as {ENGLISH_VOICE}");
        }
        let root = self.0.join(id);
        let voice = id.strip_prefix("vits-piper-").unwrap_or(id);
        let model = model_path(self.file(Path::new(id).join(format!("{voice}.onnx")))?)?;
        let tokens = model_path(self.file(Path::new(id).join("tokens.txt"))?)?;
        let data = root.join("espeak-ng-data");
        if !data.is_dir() {
            bail!("Piper phonemizer files are missing at {}", data.display());
        }
        Ok((model, tokens, model_path(data)?))
    }
}

/// Resolves the Whisper model path from `[audio] whisper_model_path` when configured, else the
/// default `~/.chief/models/<WHISPER>` file. Missing configured files error so callers can
/// fall back cleanly to sherpa-onnx.
pub fn whisper_model_path(models: &Models, configured: Option<&str>) -> Result<PathBuf> {
    let Some(path) = configured.map(str::trim).filter(|path| !path.is_empty()) else {
        return models.file(WHISPER);
    };
    let path = PathBuf::from(path);
    if !path.is_file() {
        bail!(
            "Configured Whisper model file is missing at {}",
            path.display()
        );
    }
    Ok(path)
}

pub fn model_path(path: PathBuf) -> Result<String> {
    path.into_os_string()
        .into_string()
        .ok()
        .context("Model paths must be UTF-8")
}

use bzip2::read::BzDecoder;
use futures_util::StreamExt;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::sync::Mutex;
use std::time::Duration;
use tauri::{AppHandle, Emitter};
use tokio::{io::AsyncWriteExt, sync::watch};

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    Stt,
    WakeWord,
    Vad,
    EnglishTts,
    RussianTts,
}

#[derive(Clone, Copy, Serialize)]
pub struct ModelSpec {
    pub id: &'static str,
    pub role: Role,
    pub display_name: &'static str,
    url: &'static str,
    pub size_bytes: u64,
    sha256: Option<&'static str>,
    pub ram_estimate: &'static str,
    #[serde(skip)]
    archive: bool,
}

pub fn catalog_specs() -> &'static [ModelSpec] {
    &CATALOG
}

pub fn all_installed() -> bool {
    let models = Models::from_config();
    CATALOG.iter().all(|spec| spec.installed(&models))
}

/// Returns true when the local speech-input pipeline (Whisper, KWS, VAD) is installed.
pub fn core_input_installed() -> bool {
    let models = Models::from_config();
    CATALOG
        .iter()
        .filter(|spec| matches!(spec.role, Role::Stt | Role::WakeWord | Role::Vad))
        .all(|spec| spec.installed(&models))
}

const CATALOG: [ModelSpec; 5] = [
    ModelSpec {
        id: WHISPER, role: Role::Stt, display_name: "Whisper large-v3-turbo Q5_0",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/98aa99a0a9db05ae2342309f5096248665f7cba3/ggml-large-v3-turbo-q5_0.bin?download=true",
        size_bytes: 574041195, sha256: Some("394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2"),
        ram_estimate: "About 1 GB during recognition", archive: false,
    },
    ModelSpec {
        id: KWS, role: Role::WakeWord, display_name: "Zipformer English wake word",
        url: "https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01.tar.bz2",
        size_bytes: 17626723, sha256: Some("f170013b4716e41b62b9bfd809687c207cef798ef9bc6534d524e17af9b6561a"),
        ram_estimate: "Tens of MB while listening", archive: true,
    },
    ModelSpec {
        id: VAD, role: Role::Vad, display_name: "Silero speech detection",
        url: "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx",
        size_bytes: 643854, sha256: Some("9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6"),
        ram_estimate: "A few MB", archive: false,
    },
    ModelSpec {
        id: ENGLISH_VOICE, role: Role::EnglishTts, display_name: "Lessac",
        url: "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-en_US-lessac-medium.tar.bz2",
        size_bytes: 67230653, sha256: Some("9e3febfacf0abf4270172d2958bcec246032b7e88efc2720840cc80c93de334e"),
        ram_estimate: "About 100 MB when loaded", archive: true,
    },
    ModelSpec {
        id: RUSSIAN_VOICE, role: Role::RussianTts, display_name: "Irina",
        url: "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-ru_RU-irina-medium.tar.bz2",
        size_bytes: 67153308, sha256: Some("1fc0f54e5e084fe287c07909f2f6e0ba6d857864cf800e3ab80286a4e8233008"),
        ram_estimate: "About 100 MB when loaded", archive: true,
    },
];

#[derive(Serialize)]
pub struct ModelView {
    #[serde(flatten)]
    model: ModelSpec,
    status: &'static str,
    downloading: bool,
}

#[derive(Serialize, Clone)]
struct Progress {
    id: &'static str,
    bytes: u64,
    total: u64,
    percent: u8,
}

#[derive(Default)]
pub struct ModelManager {
    tasks: Mutex<BTreeMap<String, watch::Sender<bool>>>,
}

pub struct ModelJob<'a> {
    tasks: &'a ModelManager,
    spec: ModelSpec,
    cancel: watch::Receiver<bool>,
}

impl Drop for ModelJob<'_> {
    fn drop(&mut self) {
        self.tasks
            .tasks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(self.spec.id);
    }
}

impl ModelManager {
    pub fn catalog(&self, audio: &crate::config::AudioConfig) -> Vec<ModelView> {
        let models = Models::from_config();
        let tasks = self.tasks.lock().unwrap_or_else(|e| e.into_inner());
        CATALOG
            .iter()
            .map(|model| ModelView {
                model: *model,
                status: if !model.installed(&models) {
                    "not_installed"
                } else if model.selected(audio) {
                    "active"
                } else {
                    "downloaded"
                },
                downloading: tasks.contains_key(model.id),
            })
            .collect()
    }

    pub fn hold(&self, id: &str) -> Result<ModelJob<'_>> {
        let spec = CATALOG
            .iter()
            .copied()
            .find(|spec| spec.id == id)
            .context("Unknown speech model")?;
        let mut tasks = self.tasks.lock().unwrap_or_else(|e| e.into_inner());
        if tasks.contains_key(id) {
            bail!("This model already has an operation in progress");
        }
        let (sender, cancel) = watch::channel(false);
        tasks.insert(id.into(), sender);
        Ok(ModelJob {
            tasks: self,
            spec,
            cancel,
        })
    }

    pub fn cancel(&self, id: &str) {
        if let Some(task) = self.tasks.lock().unwrap_or_else(|e| e.into_inner()).get(id) {
            let _ = task.send(true);
        }
    }

    pub fn is_downloading(&self, id: &str) -> bool {
        self.tasks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains_key(id)
    }
}

impl ModelSpec {
    pub fn is_installed(self) -> bool {
        self.installed(&Models::from_config())
    }

    fn installed(self, models: &Models) -> bool {
        if !self.archive {
            return fs::symlink_metadata(models.0.join(self.id))
                .is_ok_and(|meta| meta.is_file() && meta.len() == self.size_bytes);
        }
        let path = models.0.join(self.id);
        let marker = fs::read_to_string(path.join(".chief-archive-sha256")).ok();
        fs::symlink_metadata(&path).is_ok_and(|meta| meta.is_dir())
            && self
                .sha256
                .is_none_or(|expected| marker.as_deref().is_some_and(|sha| sha.trim() == expected))
            && match self.role {
                Role::EnglishTts | Role::RussianTts => models.piper(self.id).is_ok(),
                Role::WakeWord => [
                    "tokens.txt",
                    "encoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx",
                    "decoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx",
                    "joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx",
                ]
                .iter()
                .all(|file| path.join(file).is_file()),
                _ => false,
            }
    }

    fn selected(self, audio: &crate::config::AudioConfig) -> bool {
        audio.enabled
            && !audio.inactive_models.iter().any(|id| id == self.id)
            && match self.role {
                Role::EnglishTts => audio.english_voice == self.id,
                Role::RussianTts => audio.russian_voice == self.id,
                _ => true,
            }
    }
}

impl ModelJob<'_> {
    pub fn activate(&self, config: &crate::config::LiveConfig) -> Result<()> {
        if !self.spec.installed(&Models::from_config()) {
            bail!("Download this model first");
        }
        config.edit(|config| {
            let audio = &mut config.audio;
            audio.inactive_models.retain(|id| id != self.spec.id);
            match self.spec.role {
                Role::EnglishTts => audio.english_voice = self.spec.id.into(),
                Role::RussianTts => audio.russian_voice = self.spec.id.into(),
                _ => {}
            }
        })
    }

    pub fn retire(&self, config: &crate::config::LiveConfig) -> Result<tempfile::TempDir> {
        let models = Models::from_config();
        let path = models.0.join(self.spec.id);
        let tombstone = tempfile::tempdir_in(&models.0)?;
        fs::rename(&path, tombstone.path().join(self.spec.id))
            .context("Could not move the model out of the catalog")?;
        if let Err(error) = config.edit(|config| {
            if !config
                .audio
                .inactive_models
                .iter()
                .any(|id| id == self.spec.id)
            {
                config.audio.inactive_models.push(self.spec.id.into());
            }
        }) {
            if let Err(restore) = fs::rename(tombstone.path().join(self.spec.id), &path) {
                let kept = tombstone.keep();
                bail!(
                    "Could not restore the model from {}: {restore}",
                    kept.display()
                );
            }
            return Err(error);
        }
        Ok(tombstone)
    }

    pub fn test_voice(
        &self,
        config: &crate::config::LiveConfig,
    ) -> Result<(crate::config::AudioConfig, &'static str)> {
        if !self.spec.installed(&Models::from_config()) {
            bail!("Download this voice first");
        }
        let mut audio = config.get().audio;
        let text = match self.spec.role {
            Role::EnglishTts => {
                audio.english_voice = self.spec.id.into();
                "Hello, this is Chief."
            }
            Role::RussianTts => {
                audio.russian_voice = self.spec.id.into();
                "Привет, я Chief."
            }
            _ => bail!("This model is not a voice"),
        };
        audio.inactive_models.retain(|id| id != self.spec.id);
        Ok((audio, text))
    }

    pub async fn download(&mut self, app: &AppHandle) -> Result<()> {
        let models = Models::from_config();
        if self.spec.installed(&models) {
            return Ok(());
        }
        let dest = models.0.join(self.spec.id);
        if fs::symlink_metadata(&dest).is_ok() {
            bail!("Remove the incomplete model before downloading it again");
        }
        fs::create_dir_all(&models.0)?;
        let part = models.0.join(format!("{}.part", self.spec.id));
        if fs::symlink_metadata(&part).is_ok() {
            fs::remove_file(&part)?;
        }
        let file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&part)?;
        let cleanup = PartialFile(part.clone());
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(12))
            .read_timeout(Duration::from_secs(30))
            .timeout(Duration::from_secs(1800))
            .build()?;
        let response = tokio::select! {
            response = client.get(self.spec.url).send() => response?.error_for_status()?,
            _ = self.cancel.changed() => bail!("Download cancelled"),
        };
        let mut chunks = response.bytes_stream();
        let mut file = tokio::fs::File::from_std(file);
        let mut hash = Sha256::new();
        let mut bytes = 0u64;
        let mut last_percent = None;
        loop {
            let chunk = tokio::select! {
                chunk = chunks.next() => chunk,
                _ = self.cancel.changed() => bail!("Download cancelled"),
            };
            let Some(chunk) = chunk else { break };
            let chunk = chunk?;
            bytes += chunk.len() as u64;
            if bytes > self.spec.size_bytes {
                bail!("Model exceeds the catalog size");
            }
            hash.update(&chunk);
            file.write_all(&chunk).await?;
            let percent = (bytes * 100 / self.spec.size_bytes) as u8;
            if last_percent != Some(percent) {
                let _ = app.emit_to(
                    crate::settings::LABEL,
                    "chief:model-progress",
                    Progress {
                        id: self.spec.id,
                        bytes,
                        total: self.spec.size_bytes,
                        percent,
                    },
                );
                crate::onboarding::record_model_progress(
                    app,
                    self.spec.id,
                    bytes,
                    self.spec.size_bytes,
                    "downloading",
                    None,
                );
                last_percent = Some(percent);
            }
        }
        if bytes != self.spec.size_bytes {
            bail!("Incomplete model download");
        }
        if self
            .spec
            .sha256
            .is_some_and(|expected| format!("{:x}", hash.finalize()) != expected)
        {
            bail!("The downloaded model did not match its catalog SHA-256");
        }
        file.sync_all().await?;
        drop(file);
        if *self.cancel.borrow() {
            bail!("Download cancelled");
        }
        let spec = self.spec;
        let cancelled = self.cancel.clone();
        if spec.archive {
            crate::onboarding::record_model_progress(
                app,
                spec.id,
                spec.size_bytes,
                spec.size_bytes,
                "extracting",
                None,
            );
        }
        let result = tokio::task::spawn_blocking(move || {
            // Keep the staging guard alive even if the corresponding UI closes.
            let _cleanup = cleanup;
            if spec.archive {
                let stage = tempfile::tempdir_in(&models.0)?;
                let mut archive = tar::Archive::new(BzDecoder::new(fs::File::open(&part)?));
                for entry in archive.entries()? {
                    if *cancelled.borrow() {
                        bail!("Download cancelled");
                    }
                    let mut entry = entry?;
                    let path = entry.path()?;
                    if path
                        .components()
                        .next()
                        .and_then(|part| part.as_os_str().to_str())
                        != Some(spec.id)
                        || !(entry.header().entry_type().is_file()
                            || entry.header().entry_type().is_dir())
                        || !entry.unpack_in(stage.path())?
                    {
                        bail!("Unexpected entry in the model archive");
                    }
                }
                let staged = stage.path().join(spec.id);
                if let Some(digest) = spec.sha256 {
                    fs::write(staged.join(".chief-archive-sha256"), digest)?;
                }
                if !spec.installed(&Models(stage.path().into())) {
                    bail!("Model archive is missing required files");
                }
                if *cancelled.borrow() {
                    bail!("Download cancelled");
                }
                fs::rename(staged, dest)?;
            } else {
                if *cancelled.borrow() {
                    bail!("Download cancelled");
                }
                fs::rename(part, dest)?;
            }
            Ok(())
        })
        .await?;
        if result.is_ok() {
            crate::onboarding::record_model_progress(
                app,
                spec.id,
                spec.size_bytes,
                spec.size_bytes,
                "ready",
                None,
            );
        }
        result
    }
}

struct PartialFile(PathBuf);

impl Drop for PartialFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whisper_model_path_uses_configured_file_and_falls_back_to_default_location() {
        let dir = tempfile::tempdir().unwrap();
        let models = Models(dir.path().to_path_buf());
        let default_file = dir.path().join(WHISPER);
        std::fs::write(&default_file, b"model").unwrap();
        assert_eq!(
            whisper_model_path(&models, None).unwrap(),
            default_file,
            "empty config uses ~/.chief/models/<WHISPER>"
        );
        assert_eq!(
            whisper_model_path(&models, Some("   ")).unwrap(),
            default_file
        );

        let custom = dir.path().join("custom-whisper.bin");
        std::fs::write(&custom, b"model").unwrap();
        assert_eq!(
            whisper_model_path(&models, Some(custom.to_str().unwrap())).unwrap(),
            custom
        );
        assert!(whisper_model_path(&models, Some("/missing/whisper.bin")).is_err());
    }
}
