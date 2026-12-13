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

pub fn model_path(path: PathBuf) -> Result<String> {
    path.into_os_string()
        .into_string()
        .ok()
        .context("Model paths must be UTF-8")
}
