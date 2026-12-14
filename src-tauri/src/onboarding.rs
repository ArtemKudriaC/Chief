//! First-run onboarding wizard window, parallel speech model downloader,
//! live macOS permission IPC, and clean WebView destruction on completion.

use anyhow::{bail, Result};
use serde::Serialize;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tauri::{AppHandle, Emitter, Manager, WebviewUrl, WebviewWindow, WebviewWindowBuilder};
use tokio::sync::Semaphore;

use crate::{
    audio::RuntimeAudio,
    config::{Config, LiveConfig, ShortcutConfig},
    models::{self, ModelManager, Role},
    os::permissions::{self, MicStatus, PermissionsSnapshot},
    settings::ui_error,
};

pub const LABEL: &str = "onboarding";
pub const MODEL_EVENT: &str = "chief:onboarding-model";

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct OnboardingModelProgress {
    pub model_id: String,
    pub role: Role,
    pub display_name: String,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    /// `ready | pending | downloading | extracting | error`
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

pub struct OnboardingDownloads {
    live: Mutex<BTreeMap<String, OnboardingModelProgress>>,
    initial_step: Mutex<u8>,
}

impl Default for OnboardingDownloads {
    fn default() -> Self {
        Self {
            live: Mutex::default(),
            initial_step: Mutex::new(1),
        }
    }
}

impl OnboardingDownloads {
    pub fn set_initial_step(&self, step: u8) {
        *self.initial_step.lock().unwrap_or_else(|e| e.into_inner()) = step.clamp(1, 4);
    }

    pub fn initial_step(&self) -> u8 {
        *self.initial_step.lock().unwrap_or_else(|e| e.into_inner())
    }
    pub fn snapshot(&self, manager: &ModelManager) -> Vec<OnboardingModelProgress> {
        let live = self.live.lock().unwrap_or_else(|e| e.into_inner());
        models::catalog_specs()
            .iter()
            .map(|spec| {
                if spec.is_installed() {
                    return OnboardingModelProgress {
                        model_id: spec.id.into(),
                        role: spec.role,
                        display_name: spec.display_name.into(),
                        downloaded_bytes: spec.size_bytes,
                        total_bytes: spec.size_bytes,
                        status: "ready".into(),
                        error: None,
                    };
                }
                if let Some(entry) = live.get(spec.id) {
                    return entry.clone();
                }
                OnboardingModelProgress {
                    model_id: spec.id.into(),
                    role: spec.role,
                    display_name: spec.display_name.into(),
                    downloaded_bytes: 0,
                    total_bytes: spec.size_bytes,
                    status: if manager.is_downloading(spec.id) {
                        "downloading".into()
                    } else {
                        "pending".into()
                    },
                    error: None,
                }
            })
            .collect()
    }

    pub fn update(
        &self,
        model_id: &str,
        downloaded_bytes: u64,
        total_bytes: u64,
        status: &str,
        error: Option<String>,
    ) -> Option<OnboardingModelProgress> {
        let spec = models::catalog_specs()
            .iter()
            .find(|s| s.id == model_id)?;
        let entry = OnboardingModelProgress {
            model_id: spec.id.into(),
            role: spec.role,
            display_name: spec.display_name.into(),
            downloaded_bytes,
            total_bytes,
            status: status.into(),
            error,
        };
        let mut live = self.live.lock().unwrap_or_else(|e| e.into_inner());
        if status == "ready" {
            live.remove(model_id);
        } else {
            live.insert(model_id.into(), entry.clone());
        }
        Some(entry)
    }
}

pub fn record_model_progress(
    app: &AppHandle,
    model_id: &str,
    downloaded_bytes: u64,
    total_bytes: u64,
    status: &str,
    error: Option<String>,
) {
    let Some(store) = app.try_state::<OnboardingDownloads>() else {
        return;
    };
    if let Some(payload) = store.update(model_id, downloaded_bytes, total_bytes, status, error) {
        let _ = app.emit_to(LABEL, MODEL_EVENT, &payload);
    }
}

/// Pure startup decision helper:
/// - `Open(step)` when onboarding should appear (either resuming after relaunch, or incomplete with missing prerequisites).
/// - `MarkComplete` when `!onboarding_completed` but every core prerequisite is already configured on an existing install.
/// - `Skip` when onboarding is already completed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StartupDecision {
    Skip,
    MarkComplete,
    Open(u8),
}

pub fn evaluate_startup(
    cfg: &Config,
    has_api_key: bool,
    models_ready: bool,
    perms: PermissionsSnapshot,
) -> StartupDecision {
    if let Some(step) = cfg.general.onboarding_step.filter(|s| (1..=4).contains(s)) {
        return StartupDecision::Open(step);
    }
    if cfg.general.onboarding_completed {
        return StartupDecision::Skip;
    }
    let mic_ok = perms.microphone == MicStatus::Granted;
    let prereqs_met = has_api_key && models_ready && mic_ok && perms.accessibility;
    if prereqs_met {
        StartupDecision::MarkComplete
    } else {
        StartupDecision::Open(1)
    }
}

/// Called during app setup. Silently marks existing complete installs done, or opens the wizard.
pub fn maybe_auto_open(app: &AppHandle) {
    let live_cfg = app.state::<LiveConfig>();
    let cfg = live_cfg.get();
    let has_key = !matches!(
        crate::secrets::status(),
        "Missing" | "Keychain unavailable"
    );
    let models_ready = if cfg.audio.tts_provider == crate::config::TtsProvider::Piper {
        models::all_installed()
    } else {
        models::core_input_installed()
    };
    let perms = permissions::check_permissions();
    match evaluate_startup(&cfg, has_key, models_ready, perms) {
        StartupDecision::Skip => {}
        StartupDecision::MarkComplete => {
            if let Err(error) = live_cfg.edit(|c| {
                c.general.onboarding_completed = true;
                c.general.onboarding_step = None;
            }) {
                tracing::warn!(%error, "Could not persist onboarding_completed for existing install");
            }
        }
        StartupDecision::Open(step) => {
            if cfg.general.onboarding_step.is_some() {
                let _ = live_cfg.edit(|c| c.general.onboarding_step = None);
            }
            if let Err(error) = open(app, Some(step)) {
                tracing::warn!(%error, "Could not open onboarding window");
            }
        }
    }
}

pub fn open(app: &AppHandle, initial_step: Option<u8>) -> Result<WebviewWindow> {
    app.state::<OnboardingDownloads>()
        .set_initial_step(initial_step.unwrap_or(1));
    if let Some(window) = app.get_webview_window(LABEL) {
        window.show()?;
        window.set_focus()?;
        return Ok(window);
    }
    let window = WebviewWindowBuilder::new(app, LABEL, WebviewUrl::App("onboarding.html".into()))
        .title("Welcome to Chief")
        .inner_size(560.0, 480.0)
        .resizable(false)
        .center()
        .focusable(true)
        .build()?;
    window.set_focus()?;
    Ok(window)
}

fn require_onboarding(window: &WebviewWindow) -> Result<()> {
    if window.label() != LABEL {
        bail!("This action belongs to the Onboarding window");
    }
    Ok(())
}

#[derive(Serialize)]
pub struct OnboardingView {
    pub step: u8,
    pub key_status: &'static str,
    pub permissions: PermissionsSnapshot,
    pub models: Vec<OnboardingModelProgress>,
    pub shortcuts: ShortcutConfig,
}

#[tauri::command]
pub async fn onboarding_state(window: WebviewWindow) -> Result<OnboardingView, String> {
    require_onboarding(&window).map_err(ui_error)?;
    let cfg = window.state::<LiveConfig>().get();
    let step = window.state::<OnboardingDownloads>().initial_step();
    let key_status = tokio::task::spawn_blocking(crate::secrets::status)
        .await
        .map_err(ui_error)?;
    let perms = tokio::task::spawn_blocking(permissions::check_permissions)
        .await
        .map_err(ui_error)?;
    let models = window
        .state::<OnboardingDownloads>()
        .snapshot(&window.state::<ModelManager>());
    Ok(OnboardingView {
        step,
        key_status,
        permissions: perms,
        models,
        shortcuts: cfg.shortcuts,
    })
}

#[tauri::command]
pub async fn onboarding_verify_key(window: WebviewWindow, key: String) -> Result<(), String> {
    require_onboarding(&window).map_err(ui_error)?;
    let trimmed = key.trim().to_owned();
    if trimmed.is_empty()
        || trimmed.len() > 4096
        || reqwest::header::HeaderValue::from_str(&trimmed).is_err()
    {
        return Err("Enter a valid Anthropic API key.".into());
    }
    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .no_proxy()
        .connect_timeout(Duration::from_secs(8))
        .timeout(Duration::from_secs(15))
        .build()
        .map_err(ui_error)?;

    let response = client
        .get("https://api.anthropic.com/v1/models?limit=1")
        .header("x-api-key", &trimmed)
        .header("anthropic-version", "2023-06-01")
        .send()
        .await
        .map_err(|_| "Could not reach Anthropic API. Check your internet connection.".to_owned())?;

    let status = response.status();
    if status == reqwest::StatusCode::UNAUTHORIZED || status == reqwest::StatusCode::FORBIDDEN {
        return Err(format!(
            "Anthropic rejected this API key (HTTP {}). Double-check it and try again.",
            status.as_u16()
        ));
    }
    if !status.is_success() {
        return Err(format!(
            "Anthropic API returned HTTP {}. Please try again.",
            status.as_u16()
        ));
    }

    tokio::task::spawn_blocking(move || crate::secrets::store(trimmed))
        .await
        .map_err(ui_error)?
        .map_err(ui_error)
}

#[tauri::command]
pub async fn check_permissions(window: WebviewWindow) -> Result<PermissionsSnapshot, String> {
    require_onboarding(&window).map_err(ui_error)?;
    tokio::task::spawn_blocking(permissions::check_permissions)
        .await
        .map_err(ui_error)
}

#[tauri::command]
pub async fn request_permission(
    window: WebviewWindow,
    kind: String,
) -> Result<PermissionsSnapshot, String> {
    require_onboarding(&window).map_err(ui_error)?;
    tokio::task::spawn_blocking(move || permissions::request_permission(&kind))
        .await
        .map_err(ui_error)?
        .map_err(ui_error)
}

#[tauri::command]
pub fn check_speech_models(window: WebviewWindow) -> Result<Vec<OnboardingModelProgress>, String> {
    require_onboarding(&window).map_err(ui_error)?;
    Ok(window
        .state::<OnboardingDownloads>()
        .snapshot(&window.state::<ModelManager>()))
}

#[tauri::command]
pub fn download_speech_models(
    window: WebviewWindow,
    model_id: Option<String>,
) -> Result<Vec<OnboardingModelProgress>, String> {
    require_onboarding(&window).map_err(ui_error)?;
    let app = window.app_handle().clone();

    let targets: Vec<&'static str> = match model_id {
        Some(ref id) => models::catalog_specs()
            .iter()
            .filter(|s| s.id == id && !s.is_installed())
            .map(|s| s.id)
            .collect(),
        None => {
            // Queue smallest models first (VAD, KWS, Piper voices, then Whisper) so progress
            // ticks quickly while downloading up to 3 in parallel.
            let mut specs: Vec<_> = models::catalog_specs()
                .iter()
                .filter(|s| !s.is_installed())
                .collect();
            specs.sort_by_key(|s| s.size_bytes);
            specs.into_iter().map(|s| s.id).collect()
        }
    };

    if !targets.is_empty() {
        let sem = Arc::new(Semaphore::new(3));
        for id in targets {
            let app_handle = app.clone();
            let sem = sem.clone();
            tauri::async_runtime::spawn(async move {
                let Ok(_permit) = sem.acquire_owned().await else {
                    return;
                };
                let manager = app_handle.state::<ModelManager>();
                let Ok(mut job) = manager.hold(id) else {
                    // Already downloading in parallel.
                    return;
                };
                let size = models::catalog_specs()
                    .iter()
                    .find(|s| s.id == id)
                    .map(|s| s.size_bytes)
                    .unwrap_or(0);
                record_model_progress(&app_handle, id, 0, size, "downloading", None);
                match job.download(&app_handle).await {
                    Ok(()) => {
                        let live_cfg = app_handle.state::<LiveConfig>();
                        let _ = job.activate(&live_cfg);
                        drop(job);
                        // Reload local audio pipeline once core speech models are installed.
                        if models::all_installed() {
                            let audio_cfg = live_cfg.get().audio;
                            if let Err(error) = app_handle
                                .state::<RuntimeAudio>()
                                .reload(&app_handle, audio_cfg)
                            {
                                tracing::warn!(%error, "Could not reload audio after model download");
                            }
                        }
                    }
                    Err(error) => {
                        record_model_progress(
                            &app_handle,
                            id,
                            0,
                            size,
                            "error",
                            Some(format!("{error:#}")),
                        );
                    }
                }
            });
        }
    }

    Ok(app
        .state::<OnboardingDownloads>()
        .snapshot(&app.state::<ModelManager>()))
}

#[tauri::command]
pub fn onboarding_open_url(window: WebviewWindow, url: String) -> Result<(), String> {
    require_onboarding(&window).map_err(ui_error)?;
    let parsed = crate::tools::shell::web_url(&url).map_err(ui_error)?;
    open::that_detached(parsed.as_str()).map_err(ui_error)
}

#[tauri::command]
pub fn relaunch_app(window: WebviewWindow, step: u8) -> Result<(), String> {
    require_onboarding(&window).map_err(ui_error)?;
    let app = window.app_handle().clone();
    let clamped = step.clamp(1, 4);
    app.state::<LiveConfig>()
        .edit(|c| {
            c.general.onboarding_completed = false;
            c.general.onboarding_step = Some(clamped);
        })
        .map_err(ui_error)?;

    let exe = std::env::current_exe().map_err(ui_error)?;
    // Resolve the enclosing .app bundle if launched from inside Chief.app/Contents/MacOS/chief.
    #[cfg(target_os = "macos")]
    {
        let bundle = exe
            .parent()
            .and_then(|p| p.parent())
            .and_then(|p| p.parent())
            .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("app"))
            .map(|p| p.to_path_buf());
        if let Some(app_path) = bundle {
            let _ = std::process::Command::new("/bin/sh")
                .args([
                    "-c",
                    "sleep 0.45; open -n \"$1\"",
                    "_",
                    &app_path.display().to_string(),
                ])
                .spawn();
        } else {
            let _ = std::process::Command::new("/bin/sh")
                .args([
                    "-c",
                    "sleep 0.45; \"$1\" &",
                    "_",
                    &exe.display().to_string(),
                ])
                .spawn();
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = std::process::Command::new(&exe).spawn();
    }
    app.exit(0);
    Ok(())
}

#[tauri::command]
pub fn onboarding_try_voice(window: WebviewWindow) -> Result<(), String> {
    require_onboarding(&window).map_err(ui_error)?;
    let app = window.app_handle();
    let cfg = app.state::<LiveConfig>().get();
    if let Some(audio) = app.try_state::<RuntimeAudio>() {
        if !app.state::<crate::state::AppState>().mic_enabled() {
            let _ = audio.reload(app, cfg.audio);
        }
        crate::show_hud(app);
        audio.follow_up();
    }
    Ok(())
}

#[tauri::command]
pub fn onboarding_finish(window: WebviewWindow) -> Result<(), String> {
    require_onboarding(&window).map_err(ui_error)?;
    let app = window.app_handle().clone();
    app.state::<LiveConfig>()
        .edit(|c| {
            c.general.onboarding_completed = true;
            c.general.onboarding_step = None;
        })
        .map_err(ui_error)?;
    let audio_cfg = app.state::<LiveConfig>().get().audio;
    if let Some(audio) = app.try_state::<RuntimeAudio>() {
        let _ = audio.reload(&app, audio_cfg);
    }
    crate::show_hud(&app);
    // Destroy the WebView completely so idle RAM/CPU stays untouched.
    let _ = window.destroy();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn granted_perms() -> PermissionsSnapshot {
        PermissionsSnapshot {
            microphone: MicStatus::Granted,
            accessibility: true,
            screen_recording: false,
        }
    }

    #[test]
    fn startup_silently_completes_existing_configured_install() {
        let cfg = Config::default();
        assert_eq!(
            evaluate_startup(&cfg, true, true, granted_perms()),
            StartupDecision::MarkComplete
        );
    }

    #[test]
    fn startup_opens_wizard_when_any_core_prereq_is_missing() {
        let cfg = Config::default();
        assert_eq!(
            evaluate_startup(&cfg, false, true, granted_perms()),
            StartupDecision::Open(1)
        );
        assert_eq!(
            evaluate_startup(&cfg, true, false, granted_perms()),
            StartupDecision::Open(1)
        );
        assert_eq!(
            evaluate_startup(
                &cfg,
                true,
                true,
                PermissionsSnapshot {
                    microphone: MicStatus::NotDetermined,
                    accessibility: true,
                    screen_recording: false,
                }
            ),
            StartupDecision::Open(1)
        );
        assert_eq!(
            evaluate_startup(
                &cfg,
                true,
                true,
                PermissionsSnapshot {
                    microphone: MicStatus::Granted,
                    accessibility: false,
                    screen_recording: false,
                }
            ),
            StartupDecision::Open(1)
        );
    }

    #[test]
    fn startup_skips_when_completed_and_resumes_saved_step_after_relaunch() {
        let mut cfg = Config::default();
        cfg.general.onboarding_completed = true;
        assert_eq!(
            evaluate_startup(&cfg, false, false, granted_perms()),
            StartupDecision::Skip
        );

        cfg.general.onboarding_completed = false;
        cfg.general.onboarding_step = Some(2);
        assert_eq!(
            evaluate_startup(&cfg, true, true, granted_perms()),
            StartupDecision::Open(2)
        );
    }
}
