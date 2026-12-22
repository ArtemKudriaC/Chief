use anyhow::{bail, Context, Result};
#[cfg(unix)]
use serde::{Deserialize, Serialize};
#[cfg(unix)]
use std::path::PathBuf;

pub const MAX_PROMPT_BYTES: usize = 12 * 1024;

#[cfg(unix)]
#[derive(Serialize, Deserialize)]
struct Request {
    prompt: String,
}

#[cfg(unix)]
#[derive(Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
enum Reply {
    Ok { response: String },
    Error { message: String },
}

#[cfg(unix)]
fn path() -> PathBuf {
    crate::config::Config::chief_dir().join("chief.sock")
}

pub fn cli() -> Option<Result<()>> {
    let mut args = std::env::args_os().skip(1);
    let verb = args.next()?;
    Some(match verb.to_str() {
        Some("--help" | "-h") => {
            println!("chief              Start the HUD\nchief send PROMPT  Send a text turn to the running HUD\nchief doctor       Show ASR backend, model paths, and mic health\nchief eval         Verify the running app with live macOS oracles");
            Ok(())
        }
        Some("doctor") if args.next().is_none() => doctor(),
        Some("doctor") => Err(anyhow::anyhow!("Usage: chief doctor")),
        Some("eval") if args.next().is_none() => eval(),
        Some("eval") => Err(anyhow::anyhow!("Usage: chief eval")),
        Some("send") => match (args.next(), args.next()) {
            (Some(prompt), None) => prompt
                .to_str()
                .context("Prompt must be UTF-8")
                .and_then(send),
            _ => Err(anyhow::anyhow!("Usage: chief send \"<prompt>\"")),
        },
        _ => Err(anyhow::anyhow!("Unknown command. Run chief --help.")),
    })
}

fn doctor() -> Result<()> {
    let cfg = crate::config::Config::load();
    let models = crate::models::Models::from_config();
    let model_dir = crate::config::Config::chief_dir().join("models");
    let whisper_path = cfg
        .audio
        .whisper_model_path
        .clone()
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| model_dir.join(crate::models::WHISPER));
    let whisper_present = whisper_path.is_file();
    let kws_present = models.file(crate::models::KWS).is_ok();
    let vad_present = models.file(crate::models::VAD).is_ok();
    println!("Chief doctor");
    println!(
        "ASR backend: {} (final pass: {}, partial: whisper-rs large-v3-turbo)",
        if whisper_present { "whisper-rs Metal large-v3-turbo" } else { "sherpa-onnx fallback" },
        if whisper_present { "Whisper" } else { "sherpa-onnx transducer fallback" }
    );
    println!(
        "Whisper model: {} ({})",
        whisper_path.display(),
        if whisper_present {
            format!("{} bytes", std::fs::metadata(&whisper_path).map(|m| m.len()).unwrap_or(0))
        } else {
            "missing".into()
        }
    );
    println!(
        "sherpa-onnx models: KWS={} VAD={}",
        if kws_present { "found" } else { "missing" },
        if vad_present { "found" } else { "missing" }
    );
    println!(
        "Mic: enabled={} preferred_input={:?} pre_roll_ms=300 hangover_ms={} voice_processing={}",
        cfg.audio.enabled,
        cfg.audio.preferred_input,
        cfg.audio.min_silence_duration_ms,
        cfg.audio.voice_processing
    );
    println!(
        "TTS: provider={:?} voice={} fallback={} ({}) voice_replies={}",
        cfg.audio.tts_provider,
        cfg.audio.qwen_voice,
        cfg.audio.tts_fallback_provider,
        cfg.audio.tts_fallback_voice,
        cfg.tts.voice_replies
    );
    let timing = crate::config::Config::chief_dir().join("voice-timing.log");
    let last_capture = std::fs::read_to_string(&timing).ok().and_then(|text| {
        text.lines()
            .rev()
            .find(|line| line.contains("phase=stt_capture"))
            .map(str::to_owned)
    });
    match last_capture {
        Some(line) => println!("Mic RMS health (last capture): {}", line.trim()),
        None => println!("Mic RMS health (last capture): no capture logged yet"),
    }
    Ok(())
}

#[cfg(target_os = "macos")]
fn eval() -> Result<()> {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let mut runner = Command::new("/usr/bin/swift")
        .args(["-", "eval"])
        .arg(crate::config::Config::chief_dir())
        .stdin(Stdio::piped())
        .spawn()
        .context("Start the Chief eval runner (requires macOS Swift command-line tools)")?;
    let input = runner.stdin.take().context("Open Chief eval runner input");
    let written = input.and_then(|mut input| {
        input.write_all(include_bytes!("../../scripts/eval/runner.swift"))?;
        Ok(())
    });
    let status = runner.wait()?;
    written?;
    if !status.success() {
        bail!("Chief eval failed ({status})");
    }
    Ok(())
}

#[cfg(not(target_os = "macos"))]
fn eval() -> Result<()> {
    bail!("chief eval requires macOS Accessibility")
}

#[cfg(unix)]
fn send(prompt: &str) -> Result<()> {
    use std::io::{BufRead, BufReader, Read, Write};
    use std::os::unix::net::UnixStream;
    use std::time::Duration;

    if prompt.trim().is_empty() || prompt.len() > MAX_PROMPT_BYTES {
        bail!("Prompt must contain between 1 and {MAX_PROMPT_BYTES} bytes of text");
    }
    let socket = path();
    let mut stream = UnixStream::connect(&socket)
        .with_context(|| format!("Cannot connect to {}. Start Chief first.", socket.display()))?;
    stream.set_write_timeout(Some(Duration::from_secs(5)))?;
    stream.set_read_timeout(Some(crate::brain::long_turn::LONG_TURN_TIMEOUT + Duration::from_secs(20)))?;
    serde_json::to_writer(
        &mut stream,
        &Request {
            prompt: prompt.into(),
        },
    )?;
    stream.write_all(b"\n")?;
    let mut line = Vec::new();
    BufReader::new(stream)
        .take(256 * 1024)
        .read_until(b'\n', &mut line)?;
    match serde_json::from_slice(&line).context("Chief did not return a valid response")? {
        Reply::Ok { response } => {
            println!("{response}");
            Ok(())
        }
        Reply::Error { message } => bail!("{message}"),
    }
}

#[cfg(not(unix))]
fn send(_prompt: &str) -> Result<()> {
    bail!("chief send requires the Unix socket transport")
}

#[cfg(unix)]
mod unix {
    use super::*;
    use fs2::FileExt;
    use std::fs::{self, DirBuilder, File, OpenOptions, Permissions};
    use std::io::ErrorKind;
    use std::os::unix::fs::{
        DirBuilderExt, FileTypeExt, MetadataExt, OpenOptionsExt, PermissionsExt,
    };
    use std::os::unix::net::UnixListener as StdListener;
    use std::sync::Arc;
    use std::time::Duration;
    use tauri::{AppHandle, Manager};
    use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
    use tokio::net::{UnixListener, UnixStream};
    use tokio::sync::Semaphore;

    struct SocketGuard {
        path: PathBuf,
        _lock: File,
    }

    impl Drop for SocketGuard {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.path);
        }
    }

    pub struct Server {
        listener: StdListener,
        guard: SocketGuard,
        uid: u32,
    }

    impl Server {
        pub fn start(self, app: AppHandle) {
            tauri::async_runtime::spawn(async move {
                let Self {
                    listener,
                    guard,
                    uid,
                } = self;
                let _guard = guard;
                if let Err(error) = accept(listener, app, uid).await {
                    tracing::error!(%error, "Chief socket stopped");
                }
            });
        }
    }

    pub fn bind() -> Result<Server> {
        let path = path();
        let directory = path.parent().context("Missing Chief directory")?;
        match DirBuilder::new().mode(0o700).create(directory) {
            Ok(()) => {}
            Err(error) if error.kind() == ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error).context("Cannot create Chief directory"),
        }
        let uid = rustix::process::geteuid().as_raw();
        let meta = fs::symlink_metadata(directory)?;
        if !meta.is_dir() || meta.uid() != uid {
            bail!("The Chief directory must be a real directory owned by the current user");
        }
        fs::set_permissions(directory, Permissions::from_mode(0o700))?;
        let lock = OpenOptions::new()
            .create(true)
            .truncate(false)
            .mode(0o600)
            .read(true)
            .write(true)
            .open(directory.join("chief.lock"))?;
        FileExt::try_lock_exclusive(&lock)
            .context("Another Chief instance holds the socket lock")?;
        match fs::symlink_metadata(&path) {
            Ok(meta) if meta.file_type().is_socket() && meta.uid() == uid => {
                if std::os::unix::net::UnixStream::connect(&path).is_ok() {
                    bail!("Another server is listening on {}", path.display());
                }
                fs::remove_file(&path)?;
            }
            Ok(_) => bail!("Refusing to replace {}", path.display()),
            Err(error) if error.kind() == ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
        let listener = StdListener::bind(&path)?;
        let guard = SocketGuard { path, _lock: lock };
        fs::set_permissions(&guard.path, Permissions::from_mode(0o600))?;
        listener.set_nonblocking(true)?;
        Ok(Server {
            listener,
            guard,
            uid,
        })
    }

    async fn accept(listener: StdListener, app: AppHandle, uid: u32) -> Result<()> {
        let listener = UnixListener::from_std(listener)?;
        let slots = Arc::new(Semaphore::new(8));
        loop {
            let (stream, _) = listener.accept().await?;
            if !stream
                .peer_cred()
                .is_ok_and(|credentials| credentials.uid() == uid)
            {
                continue;
            }
            if let Ok(slot) = slots.clone().try_acquire_owned() {
                let app = app.clone();
                tokio::spawn(async move {
                    let _slot = slot;
                    if let Err(error) = serve(stream, &app).await {
                        tracing::debug!(%error, "Chief socket client disconnected");
                    }
                });
            }
        }
    }

    async fn serve(mut stream: UnixStream, app: &AppHandle) -> Result<()> {
        let mut line = Vec::new();
        tokio::time::timeout(
            Duration::from_secs(5),
            BufReader::new(&mut stream)
                .take((MAX_PROMPT_BYTES * 6 + 64) as u64)
                .read_until(b'\n', &mut line),
        )
        .await??;
        let reply = match serde_json::from_slice::<Request>(&line) {
            Ok(request) => match app
                .state::<crate::brain::Brain>()
                .submit(app, request.prompt)
                .await
            {
                Ok(response) => Reply::Ok { response },
                Err(error) => Reply::Error {
                    message: format!("{error:#}"),
                },
            },
            Err(_) => Reply::Error {
                message: "Invalid Chief request".into(),
            },
        };
        let mut payload = serde_json::to_vec(&reply)?;
        payload.push(b'\n');
        tokio::time::timeout(Duration::from_secs(5), stream.write_all(&payload)).await??;
        Ok(())
    }
}

#[cfg(unix)]
pub use unix::bind;
