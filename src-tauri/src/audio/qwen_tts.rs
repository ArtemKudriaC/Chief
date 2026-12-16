//! Local Qwen3-TTS 0.6B speech synthesis via `nyosegawa/speech.cpp` (`speech worker`).
//!
//! Runs `speech worker qwen3-tts-0.6b --no-warmup` as an on-demand local child process
//! owned by Chief, streaming 24 kHz mono PCM chunks over JSON Lines (protocol 4):
//! - Cold spawn to first audio: ~350 ms on Apple Silicon Metal (warm TTFA: ~30–50 ms).
//! - Native mid-sentence cancellation (`{"type":"cancel","id":...}`) keeps the worker warm.
//! - Automatic idle teardown after `tts_idle_unload_secs` (default 180 s) and clean
//!   shutdown on Chief exit (`Drop` + `shutdown_all`) with zero orphan processes.

use anyhow::{anyhow, bail, Context, Result};
use base64::Engine as _;
use serde::{Deserialize, Serialize};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::process::Stdio;
use std::sync::{
    atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering},
    Arc, Mutex, OnceLock, Weak,
};
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::Mutex as AsyncMutex;

use super::tts::{Language, PcmAudio, TtsProvider};
use crate::config::{AudioConfig, Config};
use crate::state::CancellationToken;

pub const QWEN_MODEL_ID: &str = "qwen3-tts-0.6b";
pub const QWEN_SAMPLE_RATE: u32 = 24_000;
/// Default adult male speaker (matches active `~/.chief/config.toml` preference).
pub const DEFAULT_QWEN_VOICE: &str = "uncle_fu";
pub const DEFAULT_TEMPERATURE: f32 = 0.3;
pub const DEFAULT_TOP_P: f32 = 0.75;
pub const DEFAULT_REPETITION_PENALTY: f32 = 1.12;
pub const DEFAULT_NEUTRAL_INSTRUCT: &str =
    "Speak calmly, evenly, and neutrally in a clear matter-of-fact tone without sighs, gasps, breathiness, or dramatic emotion.";
pub const DEFAULT_IDLE_UNLOAD_SECS: u64 = 180;
const BREATH_DBFS: f32 = -38.0;
const TAIL_HOLD_MS: u32 = 80;
pub const QWEN_DOWNLOAD_SIZE_LABEL: &str = "~1.2 GB";

pub const SPEECH_CPP_FALLBACK_TAG: &str = "v0.18.1";
pub const SPEECH_CPP_MACOS_ARM64_ASSET: &str = "speech-0.18.1-macos-arm64-metal.zip";

pub const QWEN_SPEAKERS: &[&str] = &[
    "ryan", "aiden", "serena", "vivian", "uncle_fu", "dylan", "eric", "ono_anna", "sohee",
];

const WORKER_READY_TIMEOUT: Duration = Duration::from_secs(20);
const WORKER_CHUNK_TIMEOUT: Duration = Duration::from_secs(12);
const WORKER_CANCEL_DRAIN_TIMEOUT: Duration = Duration::from_millis(600);
const WORKER_GRACEFUL_EXIT_TIMEOUT: Duration = Duration::from_millis(500);

static ACTIVE_SIDECARS: OnceLock<Mutex<Vec<Weak<QwenSidecarInner>>>> = OnceLock::new();

fn sidecar_registry() -> &'static Mutex<Vec<Weak<QwenSidecarInner>>> {
    ACTIVE_SIDECARS.get_or_init(|| Mutex::new(Vec::new()))
}

fn register_sidecar(inner: &Arc<QwenSidecarInner>) {
    let mut list = sidecar_registry()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    list.retain(|w| w.strong_count() > 0);
    list.push(Arc::downgrade(inner));
}

/// Gracefully shuts down all live `speech worker` sidecars (called on Chief exit).
pub fn shutdown_all_sync() {
    let items: Vec<Arc<QwenSidecarInner>> = {
        let mut list = sidecar_registry()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        list.retain(|w| w.strong_count() > 0);
        list.iter().filter_map(Weak::upgrade).collect()
    };
    for inner in items {
        inner.kill_pid_sync();
    }
}

/// Returns `true` if any managed `speech worker` process is currently running.
pub fn any_running() -> bool {
    let list = sidecar_registry()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    list.iter()
        .filter_map(Weak::upgrade)
        .any(|inner| inner.running.load(Ordering::Acquire))
}

/// Normalizes a configured Qwen speaker name to a valid CustomVoice ID.
pub fn normalize_speaker(speaker: &str) -> &'static str {
    let trimmed = speaker.trim();
    QWEN_SPEAKERS
        .iter()
        .copied()
        .find(|s| s.eq_ignore_ascii_case(trimmed))
        .unwrap_or(DEFAULT_QWEN_VOICE)
}

/// Resolves the `speech` executable from `$CHIEF_SPEECH_BIN`, `~/.chief/bin/speech`,
/// `~/.local/bin/speech`, or `PATH`.
pub fn resolve_speech_binary() -> Option<PathBuf> {
    if let Some(override_path) = std::env::var_os("CHIEF_SPEECH_BIN").filter(|v| !v.is_empty()) {
        let p = PathBuf::from(override_path);
        if is_executable_file(&p) {
            return Some(p);
        }
    }
    let chief_bin = Config::chief_dir().join("bin").join("speech");
    if is_executable_file(&chief_bin) {
        return Some(chief_bin);
    }
    if let Some(home) = dirs::home_dir() {
        let local_bin = home.join(".local").join("bin").join("speech");
        if is_executable_file(&local_bin) {
            return Some(local_bin);
        }
    }
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let candidate = dir.join("speech");
            if is_executable_file(&candidate) {
                return Some(candidate);
            }
        }
    }
    None
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

/// Directory where `speech.cpp` caches downloaded GGUF models.
pub fn model_cache_dir() -> PathBuf {
    if let Some(override_dir) = std::env::var_os("CHIEF_SPEECH_CACHE").filter(|v| !v.is_empty()) {
        return PathBuf::from(override_dir);
    }
    #[cfg(target_os = "macos")]
    {
        if let Some(home) = dirs::home_dir() {
            return home
                .join("Library")
                .join("Caches")
                .join("speech.cpp")
                .join("models");
        }
    }
    dirs::cache_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("speech.cpp")
        .join("models")
}

/// Fast pure-FS check for whether `qwen3-tts-0.6b` GGUF weights exist in the speech.cpp cache.
pub fn is_model_installed() -> bool {
    find_gguf_in(&model_cache_dir(), 3)
}

fn find_gguf_in(dir: &Path, depth: u8) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_file() {
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            let lower = name.to_ascii_lowercase();
            if lower.contains("qwen3-tts")
                && lower.contains("0.6b")
                && lower.ends_with(".gguf")
                && entry.metadata().map(|m| m.len() > 100_000_000).unwrap_or(false)
            {
                return true;
            }
        } else if depth > 0 && path.is_dir() && find_gguf_in(&path, depth - 1) {
            return true;
        }
    }
    false
}

#[derive(Debug, Clone, Serialize)]
pub struct QwenStatus {
    pub binary_installed: bool,
    pub binary_path: Option<String>,
    pub model_installed: bool,
    pub ready: bool,
    pub running: bool,
    pub download_size_label: &'static str,
}

pub fn status() -> QwenStatus {
    let bin = resolve_speech_binary();
    let binary_installed = bin.is_some();
    let model_installed = is_model_installed();
    QwenStatus {
        binary_installed,
        binary_path: bin.map(|p| p.display().to_string()),
        model_installed,
        ready: binary_installed && model_installed,
        running: any_running(),
        download_size_label: QWEN_DOWNLOAD_SIZE_LABEL,
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct QwenInstallProgress {
    pub stage: String,
    pub percent: Option<u8>,
    pub detail: String,
}

/// Installs the `speech.cpp` Apple Silicon Metal binary (if absent) into `~/.chief/bin/speech`
/// and pulls `qwen3-tts-0.6b` via `speech pull qwen3-tts-0.6b` (with SHA-256 verification).
pub async fn install_qwen_runtime<F>(mut on_progress: F) -> Result<QwenStatus>
where
    F: FnMut(QwenInstallProgress) + Send,
{
    let speech_bin = match resolve_speech_binary() {
        Some(path) => path,
        None => {
            on_progress(QwenInstallProgress {
                stage: "binary".into(),
                percent: Some(5),
                detail: "Downloading speech.cpp (Metal)…".into(),
            });
            download_speech_binary().await?
        }
    };

    if !is_model_installed() {
        on_progress(QwenInstallProgress {
            stage: "model".into(),
            percent: Some(0),
            detail: "Pulling qwen3-tts-0.6b (~1.2 GB)…".into(),
        });
        let mut child = Command::new(&speech_bin)
            .args(["pull", QWEN_MODEL_ID])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .with_context(|| format!("Could not launch {} pull", speech_bin.display()))?;

        let stderr = child.stderr.take();
        let stdout = child.stdout.take();

        // `speech pull` writes progress lines like "  256 MB of 1214 MB, 21%, 62.1 MB/s" to stderr.
        if let Some(err_pipe) = stderr {
            let mut lines = BufReader::new(err_pipe).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let pct = parse_pull_percent(trimmed);
                on_progress(QwenInstallProgress {
                    stage: "model".into(),
                    percent: pct,
                    detail: trimmed.to_owned(),
                });
            }
        }
        if let Some(out_pipe) = stdout {
            let mut lines = BufReader::new(out_pipe).lines();
            while let Ok(Some(_)) = lines.next_line().await {}
        }
        let exit = child.wait().await?;
        if !exit.success() {
            bail!("speech pull {QWEN_MODEL_ID} failed with exit status {exit}");
        }
    }

    let st = status();
    if !st.ready {
        bail!("Qwen3-TTS 0.6B install finished but model files were not detected in cache");
    }
    on_progress(QwenInstallProgress {
        stage: "ready".into(),
        percent: Some(100),
        detail: "Qwen3-TTS 0.6B ready".into(),
    });
    Ok(st)
}

fn parse_pull_percent(line: &str) -> Option<u8> {
    for token in line.split(|c: char| c.is_whitespace() || c == ',') {
        if let Some(num) = token.strip_suffix('%') {
            if let Ok(v) = num.parse::<u8>() {
                return Some(v.min(100));
            }
        }
    }
    None
}

async fn download_speech_binary() -> Result<PathBuf> {
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    {
        bail!(
            "Automatic speech.cpp Metal install is only supported on Apple Silicon macOS. Install `speech` on PATH manually."
        );
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        let bin_dir = Config::chief_dir().join("bin");
        tokio::fs::create_dir_all(&bin_dir).await?;

        let client = reqwest::Client::builder()
            .user_agent("chief-voice-assistant/0.1")
            .timeout(Duration::from_secs(120))
            .build()?;

        let asset_url = resolve_latest_macos_asset_url(&client)
            .await
            .unwrap_or_else(|| {
                format!(
                    "https://github.com/nyosegawa/speech.cpp/releases/download/{SPEECH_CPP_FALLBACK_TAG}/{SPEECH_CPP_MACOS_ARM64_ASSET}"
                )
            });

        let resp = client
            .get(&asset_url)
            .send()
            .await
            .with_context(|| format!("Could not download {asset_url}"))?;
        if !resp.status().is_success() {
            bail!("GitHub release download failed with HTTP {}", resp.status());
        }
        let bytes = resp.bytes().await?;
        if bytes.len() < 100_000 {
            bail!("Downloaded speech.cpp archive is unexpectedly small");
        }

        let tmp_dir = tempfile::tempdir_in(&bin_dir)?;
        let zip_path = tmp_dir.path().join("speech.zip");
        tokio::fs::write(&zip_path, &bytes).await?;

        let extract_dir = tmp_dir.path().join("out");
        tokio::fs::create_dir_all(&extract_dir).await?;
        let unzip_status = Command::new("/usr/bin/unzip")
            .args([
                "-o",
                zip_path.to_str().unwrap_or(""),
                "-d",
                extract_dir.to_str().unwrap_or(""),
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .await
            .context("Could not run /usr/bin/unzip")?;
        if !unzip_status.success() {
            bail!("Could not extract speech.cpp release archive");
        }

        let src_bin = extract_dir.join("speech");
        if !src_bin.is_file() {
            bail!("speech binary missing inside release archive");
        }
        let dst_bin = bin_dir.join("speech");
        tokio::fs::copy(&src_bin, &dst_bin).await?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mut perms = std::fs::metadata(&dst_bin)?.permissions();
            perms.set_mode(0o755);
            std::fs::set_permissions(&dst_bin, perms)?;
        }
        // Copy optional companion dylib if present in the archive.
        if let Ok(mut rd) = tokio::fs::read_dir(&extract_dir).await {
            while let Ok(Some(entry)) = rd.next_line_or_entry().await {
                let name = entry.file_name().to_string_lossy().to_string();
                if name.ends_with(".dylib") {
                    let _ = tokio::fs::copy(entry.path(), bin_dir.join(name)).await;
                }
            }
        }
        Ok(dst_bin)
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
trait ReadDirNextExt {
    async fn next_line_or_entry(&mut self) -> std::io::Result<Option<tokio::fs::DirEntry>>;
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
impl ReadDirNextExt for tokio::fs::ReadDir {
    async fn next_line_or_entry(&mut self) -> std::io::Result<Option<tokio::fs::DirEntry>> {
        self.next_entry().await
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
async fn resolve_latest_macos_asset_url(client: &reqwest::Client) -> Option<String> {
    let resp = client
        .get("https://api.github.com/repos/nyosegawa/speech.cpp/releases/latest")
        .timeout(Duration::from_secs(6))
        .send()
        .await
        .ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let json: serde_json::Value = resp.json().await.ok()?;
    let assets = json.get("assets")?.as_array()?;
    for asset in assets {
        let name = asset.get("name")?.as_str()?;
        if name.contains("macos-arm64-metal") && name.ends_with(".zip") {
            return asset.get("browser_download_url")?.as_str().map(str::to_owned);
        }
    }
    None
}

// ---------------------------------------------------------------- worker protocol 4

#[derive(Debug, Deserialize)]
struct WorkerOut {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    pcm: Option<String>,
    #[serde(default)]
    error: Option<WorkerError>,
    #[serde(default)]
    model: Option<WorkerModel>,
}

#[derive(Debug, Deserialize)]
struct WorkerModel {
    #[serde(default)]
    options: Vec<WorkerOption>,
}

#[derive(Debug, Deserialize)]
struct WorkerOption {
    #[serde(default)]
    name: String,
}

#[derive(Debug, Deserialize)]
struct WorkerError {
    #[serde(default)]
    code: String,
    #[serde(default)]
    message: String,
}

struct WorkerSession {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    pid: u32,
    supports_instructions: bool,
}

impl WorkerSession {
    async fn spawn(binary: &Path, args: &[String]) -> Result<Self> {
        let mut cmd = Command::new(binary);
        cmd.args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true);
        let mut child = cmd
            .spawn()
            .with_context(|| format!("Could not spawn {}", binary.display()))?;
        let pid = child.id().unwrap_or(0);
        let stdin = child.stdin.take().context("speech worker missing stdin")?;
        let stdout_raw = child.stdout.take().context("speech worker missing stdout")?;
        let mut stdout = BufReader::new(stdout_raw);

        let mut ready_line = String::new();
        let read_res = tokio::time::timeout(WORKER_READY_TIMEOUT, stdout.read_line(&mut ready_line))
            .await
            .context("Timed out waiting for speech worker ready banner")??;
        if read_res == 0 {
            let _ = child.kill().await;
            bail!("speech worker exited before sending ready banner");
        }
        let msg: WorkerOut = serde_json::from_str(ready_line.trim()).with_context(|| {
            format!(
                "Invalid JSON from speech worker on startup: {}",
                ready_line.trim()
            )
        })?;
        let supports_instructions = msg
            .model
            .as_ref()
            .is_some_and(|model| model.options.iter().any(|option| option.name == "instructions"));
        match msg.kind.as_str() {
            "ready" => Ok(Self {
                child,
                stdin,
                stdout,
                pid,
                supports_instructions,
            }),
            "fatal" => {
                let detail = msg
                    .error
                    .map(|e| format!("{}: {}", e.code, e.message))
                    .unwrap_or_else(|| "unknown fatal startup error".into());
                let _ = child.kill().await;
                bail!("speech worker failed to start: {detail}");
            }
            other => {
                let _ = child.kill().await;
                bail!("Unexpected startup message from speech worker: {other}");
            }
        }
    }

    async fn send_json(&mut self, value: &serde_json::Value) -> Result<()> {
        let mut line = serde_json::to_string(value)?;
        line.push('\n');
        self.stdin.write_all(line.as_bytes()).await?;
        self.stdin.flush().await?;
        Ok(())
    }

    async fn read_msg(&mut self, timeout: Duration) -> Result<Option<WorkerOut>> {
        let mut line = String::new();
        let n = tokio::time::timeout(timeout, self.stdout.read_line(&mut line))
            .await
            .context("Timed out waiting for speech worker output")??;
        if n == 0 {
            return Ok(None);
        }
        let msg: WorkerOut = serde_json::from_str(line.trim()).with_context(|| {
            format!("Invalid JSON line from speech worker: {}", line.trim())
        })?;
        Ok(Some(msg))
    }

    async fn shutdown(mut self) {
        // Closing stdin signals `speech worker` to exit cleanly with status 0.
        drop(self.stdin);
        if tokio::time::timeout(WORKER_GRACEFUL_EXIT_TIMEOUT, self.child.wait())
            .await
            .is_err()
        {
            let _ = self.child.kill().await;
            let _ = self.child.wait().await;
        }
    }
}

struct QwenSidecarInner {
    binary_override: Option<PathBuf>,
    spawn_args: Vec<String>,
    temperature: f32,
    top_p: f32,
    repetition_penalty: f32,
    instruct: String,
    session: AsyncMutex<Option<WorkerSession>>,
    epoch: Instant,
    last_used_ms: AtomicU64,
    idle_unload_ms: AtomicU64,
    next_req_id: AtomicU64,
    running: AtomicBool,
    shutdown_flag: AtomicBool,
    active_pid: AtomicU32,
    idle_task: Mutex<Option<tokio::task::JoinHandle<()>>>,
}

impl QwenSidecarInner {
    fn touch(&self) {
        let now_ms = self.epoch.elapsed().as_millis().min(u64::MAX as u128) as u64;
        self.last_used_ms.store(now_ms, Ordering::Release);
    }

    fn kill_pid_sync(&self) {
        self.shutdown_flag.store(true, Ordering::Release);
        if let Some(handle) = self
            .idle_task
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            handle.abort();
        }
        let pid = self.active_pid.swap(0, Ordering::AcqRel);
        self.running.store(false, Ordering::Release);
        if pid != 0 {
            #[cfg(unix)]
            {
                let _ = nix::sys::signal::kill(
                    nix::unistd::Pid::from_raw(pid as i32),
                    nix::sys::signal::Signal::SIGKILL,
                );
            }
        }
    }

    fn resolve_binary(&self) -> Result<PathBuf> {
        if let Some(path) = &self.binary_override {
            return Ok(path.clone());
        }
        let bin = resolve_speech_binary().ok_or_else(|| {
            anyhow!("speech.cpp binary not found (~/.chief/bin/speech or PATH)")
        })?;
        if !is_model_installed() {
            bail!(
                "Qwen3-TTS 0.6B model is not installed (run `speech pull {QWEN_MODEL_ID}` or download in Settings)"
            );
        }
        Ok(bin)
    }

    async fn ensure_worker<'a>(
        self: &Arc<Self>,
        guard: &'a mut Option<WorkerSession>,
    ) -> Result<&'a mut WorkerSession> {
        if self.shutdown_flag.load(Ordering::Acquire) {
            bail!("Qwen TTS sidecar has been shut down");
        }
        // Check if existing child exited unexpectedly.
        if let Some(worker) = guard.as_mut() {
            if matches!(worker.child.try_wait(), Ok(Some(_))) {
                self.active_pid.store(0, Ordering::Release);
                self.running.store(false, Ordering::Release);
                *guard = None;
            }
        }
        if guard.is_none() {
            let bin = self.resolve_binary()?;
            let started = Instant::now();
            let worker = WorkerSession::spawn(&bin, &self.spawn_args).await?;
            let pid = worker.pid;
            self.active_pid.store(pid, Ordering::Release);
            self.running.store(true, Ordering::Release);
            self.touch();
            tracing::info!(
                pid,
                ready_ms = started.elapsed().as_millis(),
                binary = %bin.display(),
                "Qwen3-TTS speech worker ready"
            );
            *guard = Some(worker);
            self.arm_idle_watcher();
        }
        self.touch();
        Ok(guard.as_mut().expect("worker initialized"))
    }

    fn arm_idle_watcher(self: &Arc<Self>) {
        let idle_ms = self.idle_unload_ms.load(Ordering::Acquire);
        if idle_ms == 0 {
            return;
        }
        let mut slot = self.idle_task.lock().unwrap_or_else(|e| e.into_inner());
        if slot.as_ref().is_some_and(|h| !h.is_finished()) {
            return;
        }
        let weak = Arc::downgrade(self);
        let handle = tokio::spawn(async move {
            loop {
                let Some(inner) = weak.upgrade() else {
                    break;
                };
                if !inner.running.load(Ordering::Acquire)
                    || inner.shutdown_flag.load(Ordering::Acquire)
                {
                    break;
                }
                let limit_ms = inner.idle_unload_ms.load(Ordering::Acquire);
                if limit_ms == 0 {
                    break;
                }
                let now_ms = inner.epoch.elapsed().as_millis().min(u64::MAX as u128) as u64;
                let last_ms = inner.last_used_ms.load(Ordering::Acquire);
                let elapsed_ms = now_ms.saturating_sub(last_ms);
                if elapsed_ms < limit_ms {
                    let wait = Duration::from_millis((limit_ms - elapsed_ms).max(50));
                    drop(inner);
                    tokio::time::sleep(wait).await;
                    continue;
                }
                // Try to acquire session without interfering with an active synthesis.
                let unload_worker = {
                    match inner.session.try_lock() {
                        Ok(mut guard) => {
                            let now2 = inner.epoch.elapsed().as_millis().min(u64::MAX as u128) as u64;
                            let last2 = inner.last_used_ms.load(Ordering::Acquire);
                            if now2.saturating_sub(last2) < limit_ms {
                                Ok(None)
                            } else if let Some(worker) = guard.take() {
                                inner.active_pid.store(0, Ordering::Release);
                                inner.running.store(false, Ordering::Release);
                                Ok(Some(worker))
                            } else {
                                Ok(None)
                            }
                        }
                        Err(_) => Err(()),
                    }
                };
                match unload_worker {
                    Ok(Some(worker)) => {
                        let pid = worker.pid;
                        drop(inner);
                        worker.shutdown().await;
                        tracing::info!(
                            pid,
                            idle_secs = limit_ms / 1000,
                            "Qwen3-TTS speech worker auto-unloaded after idle timeout"
                        );
                        break;
                    }
                    Ok(None) => {
                        if !inner.running.load(Ordering::Acquire) {
                            break;
                        }
                        drop(inner);
                    }
                    Err(()) => {
                        // Actively synthesizing; re-check shortly.
                        drop(inner);
                        tokio::time::sleep(Duration::from_millis(250)).await;
                    }
                }
            }
        });
        *slot = Some(handle);
    }
}

impl Drop for QwenSidecarInner {
    fn drop(&mut self) {
        self.kill_pid_sync();
    }
}

#[allow(clippy::too_many_arguments)]
fn synthesize_request(
    req_id: &str,
    text: &str,
    voice: &str,
    lang_code: &str,
    temperature: f32,
    top_p: f32,
    repetition_penalty: f32,
    instruct: &str,
    supports_instructions: bool,
) -> serde_json::Value {
    let mut req = serde_json::json!({
        "type": "synthesize",
        "id": req_id,
        "text": text,
        "voice": voice,
        "language": lang_code,
        "temperature": temperature,
        "top_p": top_p,
        "repetition_penalty": repetition_penalty,
    });
    let instruct = instruct.trim();
    if supports_instructions && !instruct.is_empty() {
        req["instructions"] = serde_json::Value::String(instruct.to_owned());
    }
    req
}

fn dbfs_amplitude(db: f32) -> f32 {
    10f32.powf(db / 20.0)
}

fn frame_rms(frame: &[f32]) -> f32 {
    if frame.is_empty() {
        return 0.0;
    }
    let power: f32 = frame.iter().map(|s| s * s).sum();
    (power / frame.len() as f32).sqrt()
}

fn clamp_trailing_spike(samples: &mut [f32], sample_rate: u32) {
    let frame = (sample_rate / 50).max(1) as usize;
    if samples.len() < frame * 4 {
        return;
    }
    let body_end = (samples.len() * 85 / 100).max(frame);
    let mut sum = 0f64;
    let mut count = 0usize;
    for chunk in samples[..body_end].chunks(frame) {
        sum += f64::from(frame_rms(chunk));
        count += 1;
    }
    let body_rms = (sum / count.max(1) as f64) as f32;
    let ceiling = (body_rms * 4.0).clamp(0.2, 0.9);
    let tail = frame * 20;
    for sample in samples.iter_mut().rev().take(tail) {
        *sample = sample.clamp(-ceiling, ceiling);
    }
}

fn trim_trailing_tail(samples: &mut Vec<f32>, sample_rate: u32) {
    let frame = (sample_rate / 50).max(1) as usize;
    let threshold = dbfs_amplitude(BREATH_DBFS);
    if samples.len() < frame {
        if samples.iter().all(|s| s.abs() < threshold) {
            samples.clear();
        }
        return;
    }
    let frames = samples.len() / frame;
    let last = (0..frames)
        .rev()
        .find(|&index| frame_rms(&samples[index * frame..(index + 1) * frame]) >= threshold);
    let Some(last) = last else {
        samples.clear();
        return;
    };
    samples.truncate(((last + 1) * frame).min(samples.len()));
    clamp_trailing_spike(samples, sample_rate);
}

pub(crate) fn trim_pcm_artifacts(samples: &mut Vec<f32>, sample_rate: u32) {
    let frame = (sample_rate / 50).max(1) as usize;
    let threshold = dbfs_amplitude(BREATH_DBFS);
    if samples.len() < frame {
        if samples.iter().all(|s| s.abs() < threshold) {
            samples.clear();
        }
        return;
    }
    let frames = samples.len() / frame;
    let first = (0..frames)
        .find(|&index| frame_rms(&samples[index * frame..(index + 1) * frame]) >= threshold);
    let Some(first) = first else {
        samples.clear();
        return;
    };
    let start = first * frame;
    samples.drain(..start);
    trim_trailing_tail(samples, sample_rate);
}

struct PcmStreamFilter {
    sample_rate: u32,
    frame_len: usize,
    threshold: f32,
    lead: Vec<f32>,
    started: bool,
    pending: Vec<f32>,
    tail_hold: usize,
}

impl PcmStreamFilter {
    fn new(sample_rate: u32) -> Self {
        Self {
            sample_rate,
            frame_len: (sample_rate / 50).max(1) as usize,
            threshold: dbfs_amplitude(BREATH_DBFS),
            lead: Vec::new(),
            started: false,
            pending: Vec::new(),
            tail_hold: (sample_rate as usize * TAIL_HOLD_MS as usize / 1000).max(1),
        }
    }

    fn flush_ready(&mut self, emit: &mut impl FnMut(&[f32]) -> bool) -> bool {
        if !self.started || self.pending.len() <= self.tail_hold {
            return true;
        }
        let count = self.pending.len() - self.tail_hold;
        let out: Vec<f32> = self.pending.drain(..count).collect();
        emit(&out)
    }

    fn push(&mut self, chunk: &[f32], emit: &mut impl FnMut(&[f32]) -> bool) -> bool {
        if chunk.is_empty() {
            return true;
        }
        if !self.started {
            self.lead.extend_from_slice(chunk);
            let frames = self.lead.len() / self.frame_len;
            for index in 0..frames {
                let frame =
                    &self.lead[index * self.frame_len..(index + 1) * self.frame_len];
                if frame_rms(frame) >= self.threshold {
                    let cut = index * self.frame_len;
                    self.pending.extend_from_slice(&self.lead[cut..]);
                    self.lead.clear();
                    self.started = true;
                    break;
                }
            }
            if !self.started {
                if frames >= 4 {
                    let keep_from = (frames - 1) * self.frame_len;
                    self.lead.drain(..keep_from);
                }
                return true;
            }
        } else {
            self.pending.extend_from_slice(chunk);
        }
        self.flush_ready(emit)
    }

    fn finish(&mut self, emit: &mut impl FnMut(&[f32]) -> bool) -> bool {
        if !self.started {
            self.lead.clear();
            self.pending.clear();
            return true;
        }
        let mut tail = std::mem::take(&mut self.pending);
        trim_trailing_tail(&mut tail, self.sample_rate);
        if tail.is_empty() {
            true
        } else {
            emit(&tail)
        }
    }
}

#[derive(Clone)]
pub struct QwenTtsProvider {
    inner: Arc<QwenSidecarInner>,
    voice: String,
}

impl QwenTtsProvider {
    pub fn from_config(config: &AudioConfig) -> Self {
        let inner = Arc::new(QwenSidecarInner {
            binary_override: None,
            spawn_args: vec![
                "worker".into(),
                QWEN_MODEL_ID.into(),
                "--no-warmup".into(),
            ],
            temperature: config.tts_temperature.clamp(0.05, 2.0),
            top_p: config.tts_top_p.clamp(0.1, 1.0),
            repetition_penalty: config.tts_repetition_penalty.clamp(1.0, 2.0),
            instruct: config.tts_instruct.clone(),
            session: AsyncMutex::new(None),
            epoch: Instant::now(),
            last_used_ms: AtomicU64::new(0),
            idle_unload_ms: AtomicU64::new(config.tts_idle_unload_secs.saturating_mul(1000)),
            next_req_id: AtomicU64::new(1),
            running: AtomicBool::new(false),
            shutdown_flag: AtomicBool::new(false),
            active_pid: AtomicU32::new(0),
            idle_task: Mutex::new(None),
        });
        register_sidecar(&inner);
        Self {
            inner,
            voice: normalize_speaker(&config.qwen_voice).to_owned(),
        }
    }

    #[cfg(test)]
    pub(crate) fn for_test_command(
        binary: PathBuf,
        spawn_args: Vec<String>,
        voice: &str,
        idle_unload: Duration,
    ) -> Self {
        let inner = Arc::new(QwenSidecarInner {
            binary_override: Some(binary),
            spawn_args,
            temperature: DEFAULT_TEMPERATURE,
            top_p: DEFAULT_TOP_P,
            repetition_penalty: DEFAULT_REPETITION_PENALTY,
            instruct: DEFAULT_NEUTRAL_INSTRUCT.into(),
            session: AsyncMutex::new(None),
            epoch: Instant::now(),
            last_used_ms: AtomicU64::new(0),
            idle_unload_ms: AtomicU64::new(idle_unload.as_millis() as u64),
            next_req_id: AtomicU64::new(1),
            running: AtomicBool::new(false),
            shutdown_flag: AtomicBool::new(false),
            active_pid: AtomicU32::new(0),
            idle_task: Mutex::new(None),
        });
        register_sidecar(&inner);
        Self {
            inner,
            voice: voice.to_owned(),
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn is_running(&self) -> bool {
        self.inner.running.load(Ordering::Acquire)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn active_pid(&self) -> u32 {
        self.inner.active_pid.load(Ordering::Acquire)
    }

    /// Asynchronously pre-spawns `speech worker` in the background (e.g., when `⌥ Space`
    /// enters `Listening`) so model load overlaps with speaking + Whisper + Claude thinking.
    /// Safe to invoke from any thread (Tokio worker or OS capture thread).
    pub fn prewarm(&self) {
        if self.inner.running.load(Ordering::Acquire)
            || self.inner.shutdown_flag.load(Ordering::Acquire)
        {
            self.inner.touch();
            return;
        }
        let inner = self.inner.clone();
        let fut = async move {
            let mut guard = inner.session.lock().await;
            if let Err(error) = inner.ensure_worker(&mut guard).await {
                tracing::debug!(error = %format!("{error:#}"), "Qwen3-TTS prewarm skipped");
            }
        };
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            handle.spawn(fut);
        } else {
            tauri::async_runtime::spawn(fut);
        }
    }

    /// Gracefully terminates the sidecar process (called on reload / app exit / tests).
    pub async fn shutdown(&self) {
        self.inner.shutdown_flag.store(true, Ordering::Release);
        if let Some(handle) = self
            .inner
            .idle_task
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            handle.abort();
        }
        let mut guard = self.inner.session.lock().await;
        if let Some(worker) = guard.take() {
            self.inner.active_pid.store(0, Ordering::Release);
            self.inner.running.store(false, Ordering::Release);
            drop(guard);
            worker.shutdown().await;
        }
    }

    /// Streams decoded 24 kHz mono f32 PCM chunks directly from the warm `speech worker`.
    /// On `cancel`, immediately stops emitting chunks, sends `{"type":"cancel","id":...}`
    /// to keep the worker warm for the next turn, and returns `Ok(())`.
    #[allow(clippy::too_many_arguments)]
    pub async fn stream_pcm_with_hooks<R, F, C>(
        &self,
        text: &str,
        voice_override: Option<&str>,
        lang: Language,
        cancel: CancellationToken,
        mut on_ready: R,
        mut on_first_chunk: F,
        mut on_chunk: C,
    ) -> Result<()>
    where
        R: FnMut(),
        F: FnMut(),
        C: FnMut(&[f32]) -> bool,
    {
        if cancel.is_cancelled() || text.trim().is_empty() {
            return Ok(());
        }
        let voice = voice_override
            .map(normalize_speaker)
            .unwrap_or(&self.voice);
        let lang_code = match lang {
            Language::Russian => "ru",
            Language::English => "en",
        };

        let mut guard = tokio::select! {
            biased;
            _ = cancel.cancelled() => return Ok(()),
            g = self.inner.session.lock() => g,
        };
        if cancel.is_cancelled() {
            return Ok(());
        }

        let worker = tokio::select! {
            biased;
            _ = cancel.cancelled() => return Ok(()),
            res = self.inner.ensure_worker(&mut guard) => res?,
        };
        if cancel.is_cancelled() {
            return Ok(());
        }

        let spoken_text = super::text_norm::normalize_for_speech(text, lang_code);
        let req_id = format!("q-{}", self.inner.next_req_id.fetch_add(1, Ordering::Relaxed));
        let req = synthesize_request(
            &req_id,
            &spoken_text,
            voice,
            lang_code,
            self.inner.temperature,
            self.inner.top_p,
            self.inner.repetition_penalty,
            &self.inner.instruct,
            worker.supports_instructions,
        );
        if let Err(err) = worker.send_json(&req).await {
            self.drop_broken_worker(&mut guard).await;
            return Err(err).context("Failed writing synthesize request to speech worker");
        }
        on_ready();

        let mut first_emitted = false;
        let mut received_samples = 0usize;
        let mut pcm_f32: Vec<f32> = Vec::new();
        let mut filter = PcmStreamFilter::new(QWEN_SAMPLE_RATE);
        let mut emit_chunk = |chunk: &[f32]| -> bool {
            if chunk.is_empty() {
                return true;
            }
            if !first_emitted {
                first_emitted = true;
                on_first_chunk();
            }
            on_chunk(chunk)
        };

        loop {
            let next_msg = tokio::select! {
                biased;
                _ = cancel.cancelled() => {
                    self.cancel_in_flight(&mut guard, &req_id).await;
                    return Ok(());
                }
                res = worker.read_msg(WORKER_CHUNK_TIMEOUT) => res,
            };

            match next_msg {
                Ok(Some(msg)) => {
                    if msg.id.as_deref().is_some_and(|id| id != req_id) {
                        continue;
                    }
                    match msg.kind.as_str() {
                        "chunk" => {
                            if cancel.is_cancelled() {
                                self.cancel_in_flight(&mut guard, &req_id).await;
                                return Ok(());
                            }
                            let Some(b64) = msg.pcm.as_deref() else {
                                continue;
                            };
                            let raw = base64::engine::general_purpose::STANDARD
                                .decode(b64)
                                .context("Invalid base64 PCM from speech worker")?;
                            pcm_f32.clear();
                            pcm_f32.reserve(raw.len() / 2);
                            for pair in raw.chunks_exact(2) {
                                let sample = i16::from_le_bytes([pair[0], pair[1]]);
                                pcm_f32.push(f32::from(sample) / 32768.0);
                            }
                            if !pcm_f32.is_empty() {
                                received_samples += pcm_f32.len();
                                if !filter.push(&pcm_f32, &mut emit_chunk) {
                                    self.cancel_in_flight(&mut guard, &req_id).await;
                                    return Ok(());
                                }
                            }
                        }
                        "progress" => {}
                        "end" => {
                            self.inner.touch();
                            if !filter.finish(&mut emit_chunk) {
                                self.cancel_in_flight(&mut guard, &req_id).await;
                                return Ok(());
                            }
                            if received_samples == 0 && !cancel.is_cancelled() {
                                bail!("Qwen3-TTS returned empty audio");
                            }
                            return Ok(());
                        }
                        "cancelled" => {
                            self.inner.touch();
                            return Ok(());
                        }
                        "error" => {
                            let detail = msg
                                .error
                                .map(|e| format!("{}: {}", e.code, e.message))
                                .unwrap_or_else(|| "unknown speech worker error".into());
                            self.inner.touch();
                            bail!("Qwen3-TTS synthesis error: {detail}");
                        }
                        _ => {}
                    }
                }
                Ok(None) => {
                    self.drop_broken_worker(&mut guard).await;
                    bail!("speech worker exited unexpectedly during synthesis");
                }
                Err(err) => {
                    self.drop_broken_worker(&mut guard).await;
                    return Err(err);
                }
            }
        }
    }

    async fn cancel_in_flight(&self, guard: &mut Option<WorkerSession>, req_id: &str) {
        let Some(worker) = guard.as_mut() else {
            return;
        };
        let cancel_msg = serde_json::json!({
            "type": "cancel",
            "id": req_id,
        });
        if worker.send_json(&cancel_msg).await.is_err() {
            self.drop_broken_worker(guard).await;
            return;
        }
        // Drain until the worker sends its terminal `cancelled`/`end`/`error` for `req_id`
        // so the stdout stream stays synchronized for the next turn.
        let deadline = Instant::now() + WORKER_CANCEL_DRAIN_TIMEOUT;
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                tracing::warn!(req_id, "speech worker cancel drain timed out; restarting sidecar");
                self.drop_broken_worker(guard).await;
                return;
            }
            match worker.read_msg(remaining).await {
                Ok(Some(msg)) => {
                    if msg.id.as_deref() == Some(req_id)
                        && matches!(msg.kind.as_str(), "cancelled" | "end" | "error")
                    {
                        self.inner.touch();
                        return;
                    }
                }
                _ => {
                    self.drop_broken_worker(guard).await;
                    return;
                }
            }
        }
    }

    async fn drop_broken_worker(&self, guard: &mut Option<WorkerSession>) {
        if let Some(worker) = guard.take() {
            self.inner.active_pid.store(0, Ordering::Release);
            self.inner.running.store(false, Ordering::Release);
            worker.shutdown().await;
        }
    }
}

impl TtsProvider for QwenTtsProvider {
    fn synthesize<'a>(
        &'a self,
        text: &'a str,
        lang: Language,
        _rate: f32,
        cancel: CancellationToken,
    ) -> Pin<Box<dyn Future<Output = Result<PcmAudio>> + Send + 'a>> {
        let text = text.to_owned();
        Box::pin(async move {
            let mut samples = Vec::new();
            self.stream_pcm_with_hooks(
                &text,
                None,
                lang,
                cancel.clone(),
                || {},
                || {},
                |chunk| {
                    if cancel.is_cancelled() {
                        return false;
                    }
                    samples.extend_from_slice(chunk);
                    true
                },
            )
            .await?;
            trim_pcm_artifacts(&mut samples, QWEN_SAMPLE_RATE);
            Ok(PcmAudio {
                samples,
                sample_rate: QWEN_SAMPLE_RATE,
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_mock_worker_script(dir: &Path) -> PathBuf {
        let path = dir.join("mock_speech_worker.py");
        let script = r#"#!/usr/bin/env python3
import sys, json, time, base64, struct, select

print(json.dumps({"type": "ready", "protocol": 4, "version": "0.18.1", "model": {"sample_rate": 24000}}), flush=True)

def pcm_b64(n_samples=480, val=8000):
    raw = struct.pack(f"<{n_samples}h", *([val] * n_samples))
    return base64.b64encode(raw).decode("ascii")

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    t = req.get("type")
    rid = req.get("id", "0")
    if t == "synthesize":
        text = req.get("text", "")
        chunks = 20 if "SLOW" in text else 3
        cancelled = False
        for seq in range(chunks):
            # Check if a cancel arrived on stdin
            if select.select([sys.stdin], [], [], 0.025)[0]:
                cline = sys.stdin.readline().strip()
                if cline:
                    cmsg = json.loads(cline)
                    if cmsg.get("type") == "cancel" and cmsg.get("id") == rid:
                        print(json.dumps({"type": "cancelled", "id": rid}), flush=True)
                        cancelled = True
                        break
            print(json.dumps({"type": "chunk", "id": rid, "seq": seq, "pcm": pcm_b64()}), flush=True)
        if not cancelled:
            print(json.dumps({"type": "end", "id": rid, "samples": chunks * 480, "stop": "complete"}), flush=True)
    elif t == "cancel":
        pass
"#;
        std::fs::write(&path, script).expect("write mock worker");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mut perms = std::fs::metadata(&path).unwrap().permissions();
            perms.set_mode(0o755);
            std::fs::set_permissions(&path, perms).unwrap();
        }
        path
    }

    #[test]
    fn normalizes_qwen_speakers_cleanly() {
        assert_eq!(normalize_speaker("ryan"), "ryan");
        assert_eq!(normalize_speaker("SERENA"), "serena");
        assert_eq!(normalize_speaker("  Aiden "), "aiden");
        assert_eq!(normalize_speaker("unknown_voice"), DEFAULT_QWEN_VOICE);
        assert_eq!(normalize_speaker(""), DEFAULT_QWEN_VOICE);
    }

    #[test]
    fn parses_speech_pull_percentage() {
        assert_eq!(parse_pull_percent("  256 MB of 1214 MB, 21%, 62.1 MB/s"), Some(21));
        assert_eq!(parse_pull_percent("  1214 MB of 1214 MB, 100%, 60.2 MB/s"), Some(100));
        assert_eq!(parse_pull_percent("Fetching qwen3-tts-0.6b"), None);
    }

    #[tokio::test]
    async fn sidecar_streams_cancels_and_stays_warm_for_next_turn() {
        let dir = tempfile::tempdir().unwrap();
        let script = write_mock_worker_script(dir.path());
        let provider = QwenTtsProvider::for_test_command(
            PathBuf::from("python3"),
            vec![script.display().to_string()],
            "ryan",
            Duration::from_secs(60),
        );

        // Turn 1: normal streaming
        let cancel1 = CancellationToken::new();
        let pcm1 = provider
            .synthesize("Hello", Language::English, 1.0, cancel1)
            .await
            .expect("turn 1 synth");
        assert_eq!(pcm1.sample_rate, QWEN_SAMPLE_RATE);
        assert_eq!(pcm1.samples.len(), 3 * 480);
        let pid_after_t1 = provider.active_pid();
        assert_ne!(pid_after_t1, 0);
        assert!(provider.is_running());

        // Turn 2: cancel mid-stream and confirm worker stays warm with same PID!
        let cancel2 = CancellationToken::new();
        let cancel2_trigger = cancel2.clone();
        let mut chunks_seen = 0usize;
        let t_cancel = Arc::new(Mutex::new(None::<Instant>));
        let t_cancel_cb = t_cancel.clone();
        provider
            .stream_pcm_with_hooks(
                "SLOW sentence that gets cancelled",
                None,
                Language::English,
                cancel2,
                || {},
                || {},
                |_| {
                    chunks_seen += 1;
                    if chunks_seen == 2 {
                        *t_cancel_cb.lock().unwrap() = Some(Instant::now());
                        cancel2_trigger.cancel();
                    }
                    true
                },
            )
            .await
            .expect("cancelled stream returns Ok");
        let cancel_elapsed = t_cancel.lock().unwrap().unwrap().elapsed();
        assert!(
            cancel_elapsed < Duration::from_millis(250),
            "cancel should complete quickly, took {cancel_elapsed:?}"
        );
        assert_eq!(
            provider.active_pid(),
            pid_after_t1,
            "worker must stay warm after mid-stream cancel"
        );

        // Turn 3: immediately serves next turn on the SAME warm worker
        let pcm3 = provider
            .synthesize("After cancel", Language::English, 1.0, CancellationToken::new())
            .await
            .expect("turn 3 synth");
        assert_eq!(pcm3.samples.len(), 3 * 480);
        assert_eq!(provider.active_pid(), pid_after_t1);

        provider.shutdown().await;
        assert!(!provider.is_running());
        assert_eq!(provider.active_pid(), 0);
    }

    #[tokio::test]
    async fn sidecar_auto_unloads_after_idle_timeout_with_zero_orphans() {
        let dir = tempfile::tempdir().unwrap();
        let script = write_mock_worker_script(dir.path());
        let provider = QwenTtsProvider::for_test_command(
            PathBuf::from("python3"),
            vec![script.display().to_string()],
            "ryan",
            Duration::from_millis(300),
        );

        let pcm = provider
            .synthesize("Idle check", Language::English, 1.0, CancellationToken::new())
            .await
            .expect("synth");
        assert!(!pcm.samples.is_empty());
        let pid = provider.active_pid();
        assert_ne!(pid, 0);
        assert!(provider.is_running());

        // Wait for idle auto-unload to fire.
        let deadline = Instant::now() + Duration::from_secs(3);
        while provider.is_running() && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(
            !provider.is_running(),
            "worker must auto-unload after idle timeout"
        );
        assert_eq!(provider.active_pid(), 0);

        // Verify the OS process is actually gone (no orphan!).
        #[cfg(unix)]
        {
            tokio::time::sleep(Duration::from_millis(100)).await;
            let alive = nix::sys::signal::kill(nix::unistd::Pid::from_raw(pid as i32), None).is_ok();
            assert!(!alive, "auto-unloaded speech worker pid {pid} must not linger");
        }
    }

    #[test]
    fn prewarm_from_os_thread_never_panics() {
        let dir = tempfile::tempdir().unwrap();
        let script = write_mock_worker_script(dir.path());
        let provider = QwenTtsProvider::for_test_command(
            PathBuf::from("python3"),
            vec![script.display().to_string()],
            "serena",
            Duration::from_secs(60),
        );
        let p = provider.clone();
        // Calling prewarm() from a non-Tokio OS thread (like chief-capture) must never panic.
        std::thread::spawn(move || {
            p.prewarm();
        })
        .join()
        .expect("prewarm from OS thread must not panic");
        // Wait briefly for the spawned worker to come up on Tauri's runtime, then shut down cleanly.
        let deadline = Instant::now() + Duration::from_secs(3);
        while !provider.is_running() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(30));
        }
        assert!(provider.is_running(), "worker should prewarm cleanly on Tauri runtime");
        tauri::async_runtime::block_on(provider.shutdown());
        assert!(!provider.is_running());
    }

    #[test]
    #[ignore = "empirical Russian voice intelligibility check via sherpa-onnx Whisper"]
    fn qwen_russian_voice_roundtrip_check() {
        use crate::audio::stt::Whisper;
        use crate::models::{Models, WHISPER};

        fn read_wav_16k(path: &str) -> Vec<f32> {
            let bytes = std::fs::read(path).expect("read wav");
            let mut pos = 12usize;
            while pos + 8 <= bytes.len() {
                let id = &bytes[pos..pos + 4];
                let len = u32::from_le_bytes([
                    bytes[pos + 4],
                    bytes[pos + 5],
                    bytes[pos + 6],
                    bytes[pos + 7],
                ]) as usize;
                pos += 8;
                if id == b"data" {
                    let end = (pos + len).min(bytes.len());
                    return bytes[pos..end]
                        .chunks_exact(2)
                        .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
                        .collect();
                }
                pos += len + (len % 2);
            }
            panic!("missing data chunk in {path}");
        }

        fn word_error_rate(reference: &str, hypothesis: &str) -> f32 {
            let norm = |s: &str| -> Vec<String> {
                s.to_lowercase()
                    .replace('ё', "е")
                    .split(|c: char| !c.is_alphanumeric())
                    .filter(|w| !w.is_empty())
                    .map(str::to_owned)
                    .collect()
            };
            let r = norm(reference);
            let h = norm(hypothesis);
            let (m, n) = (r.len(), h.len());
            let mut dp = vec![vec![0usize; n + 1]; m + 1];
            for (i, row) in dp.iter_mut().enumerate() {
                row[0] = i;
            }
            for (j, cell) in dp[0].iter_mut().enumerate().take(n + 1) {
                *cell = j;
            }
            for i in 1..=m {
                for j in 1..=n {
                    let cost = usize::from(r[i - 1] != h[j - 1]);
                    dp[i][j] = (dp[i - 1][j] + 1)
                        .min(dp[i][j - 1] + 1)
                        .min(dp[i - 1][j - 1] + cost);
                }
            }
            dp[m][n] as f32 / m.max(1) as f32
        }

        let models = Models::from_config();
        let whisper = Whisper::open(&models.file(WHISPER).expect("whisper"), "auto").expect("open");
        let prompt = AudioConfig::default().initial_prompt;
        let reference = "Сейчас во Вроцлаве минус 0,7 градусов, пасмурно. Сообщение в Telegram отправлено.";

        for tag in [
            "ryan_auto",
            "ryan_ru",
            "aiden_auto",
            "aiden_ru",
            "serena_auto",
            "serena_ru",
            "vivian_auto",
            "vivian_ru",
        ] {
            let path = format!("/tmp/qwen-voice-{tag}-16k.wav");
            let samples = read_wav_16k(&path);
            let text = whisper
                .transcribe(&samples, &prompt, Arc::new(AtomicBool::new(false)))
                .expect("transcribe");
            let wer = word_error_rate(reference, &text);
            eprintln!("  {tag:12} | wer={wer:.2} | text={text:?}");
        }
    }

    #[tokio::test]
    #[ignore = "requires local speech worker and Qwen3-TTS model"]
    async fn qwen_live_three_short_clips_are_compact_and_clean() {
        let provider = QwenTtsProvider::from_config(&Config::load().audio);
        for (name, text) in [
            ("gotovo", "Готово."),
            ("otkryl-dia", "Открыл Dia."),
            ("podsvetil", "Подсветил кнопку поиска."),
        ] {
            let pcm = provider
                .synthesize(text, Language::Russian, 1.0, CancellationToken::new())
                .await
                .expect("synthesize");
            let rate = pcm.sample_rate as usize;
            let frame = rate / 50;
            let duration = pcm.samples.len() as f32 / pcm.sample_rate as f32;
            let peak = pcm.samples.iter().fold(0f32, |acc, &s| acc.max(s.abs()));
            let head_rms = frame_rms(&pcm.samples[..frame.min(pcm.samples.len())]);
            let tail_start = pcm.samples.len().saturating_sub(frame);
            let tail_rms = frame_rms(&pcm.samples[tail_start..]);
            eprintln!(
                "clip {name}: {text} duration={duration:.2}s samples={} peak={peak:.3} head_rms={head_rms:.3} tail_rms={tail_rms:.3}",
                pcm.samples.len()
            );
            assert!(!pcm.samples.is_empty());
            assert!((0.45..=2.2).contains(&duration), "{name} duration {duration}");
            assert!(head_rms >= dbfs_amplitude(BREATH_DBFS), "{name} leading breath not trimmed");
            assert!(tail_rms >= dbfs_amplitude(BREATH_DBFS), "{name} trailing tail not trimmed");
            assert!(peak <= 0.9, "{name} peak too high: {peak}");
        }
        provider.shutdown().await;
    }

    #[test]
    fn synthesize_request_uses_neutral_sampling_and_conditional_instruct() {
        let req = synthesize_request(
            "q-1",
            "Готово.",
            "uncle_fu",
            "ru",
            DEFAULT_TEMPERATURE,
            DEFAULT_TOP_P,
            DEFAULT_REPETITION_PENALTY,
            DEFAULT_NEUTRAL_INSTRUCT,
            false,
        );
        assert_eq!(req["temperature"], DEFAULT_TEMPERATURE);
        assert_eq!(req["top_p"], DEFAULT_TOP_P);
        assert_eq!(req["repetition_penalty"], DEFAULT_REPETITION_PENALTY);
        assert_eq!(req["voice"], "uncle_fu");
        assert!(req.get("instructions").is_none());
        assert!((DEFAULT_TEMPERATURE - 0.3).abs() < 1e-6);
        assert!((DEFAULT_TOP_P - 0.75).abs() < 1e-6);
        assert!((DEFAULT_REPETITION_PENALTY - 1.12).abs() < 1e-6);

        let with_instruct = synthesize_request(
            "q-2",
            "Готово.",
            "uncle_fu",
            "ru",
            DEFAULT_TEMPERATURE,
            DEFAULT_TOP_P,
            DEFAULT_REPETITION_PENALTY,
            DEFAULT_NEUTRAL_INSTRUCT,
            true,
        );
        assert_eq!(with_instruct["instructions"], DEFAULT_NEUTRAL_INSTRUCT);
    }

    #[test]
    fn trims_leading_breath_and_clamps_abnormal_trailing_spike() {
        let rate = QWEN_SAMPLE_RATE as usize;
        let mut samples = vec![0.003_f32; rate * 240 / 1000];
        let body_len = rate * 500 / 1000;
        for i in 0..body_len {
            let t = i as f32 / QWEN_SAMPLE_RATE as f32;
            samples.push(0.2 * (2.0 * std::f32::consts::PI * 180.0 * t).sin());
        }
        samples.extend(std::iter::repeat_n(0.98_f32, rate * 40 / 1000));
        let original_len = samples.len();
        trim_pcm_artifacts(&mut samples, QWEN_SAMPLE_RATE);
        assert!(samples.len() < original_len - rate * 200 / 1000);
        let peak = samples.iter().fold(0f32, |acc, &s| acc.max(s.abs()));
        assert!(peak < 0.95, "trailing spike must be clamped, got {peak}");
        let expected_min = rate * 500 / 1000;
        assert!(samples.len() >= expected_min / 2);
    }

    #[test]
    fn streaming_filter_drops_breath_and_flushes_tail_without_spikes() {
        let rate = QWEN_SAMPLE_RATE as usize;
        let frame = rate / 50;
        let mut filter = PcmStreamFilter::new(QWEN_SAMPLE_RATE);
        let emitted = std::cell::RefCell::new(Vec::new());
        let mut emit = |chunk: &[f32]| {
            emitted.borrow_mut().extend_from_slice(chunk);
            true
        };
        for _ in 0..8 {
            assert!(filter.push(&vec![0.002_f32; frame], &mut emit));
        }
        assert!(emitted.borrow().is_empty(), "leading breath must be held then dropped");
        for i in 0..40 {
            let frame_samples: Vec<f32> = (0..frame)
                .map(|j| {
                    let t = (i * frame + j) as f32 / QWEN_SAMPLE_RATE as f32;
                    0.18 * (2.0 * std::f32::consts::PI * 200.0 * t).sin()
                })
                .collect();
            assert!(filter.push(&frame_samples, &mut emit));
        }
        let spike_frame = vec![0.97_f32; frame];
        assert!(filter.push(&spike_frame, &mut emit));
        assert!(filter.finish(&mut emit));
        assert!(!emitted.borrow().is_empty());
        let peak = emitted.borrow().iter().fold(0f32, |acc, &s| acc.max(s.abs()));
        assert!(peak < 0.95, "stream tail spike must be clamped, got {peak}");
    }
}
