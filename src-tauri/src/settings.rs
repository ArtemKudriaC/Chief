use anyhow::{bail, Context, Result};
use serde::Serialize;
use tauri::{AppHandle, Emitter, Manager, WebviewUrl, WebviewWindow, WebviewWindowBuilder};
use tauri_plugin_autostart::ManagerExt as _;
use tauri_plugin_global_shortcut::{GlobalShortcutExt, Shortcut, ShortcutState};

use crate::{
    audio::{
        self, model_manager::WhisperModelManager, model_manager::WhisperModelStatus, RuntimeAudio,
    },
    brain::Brain,
    config::{BrainConfig, BudgetConfig, Config, LiveConfig, TtsProvider},
    memory::{self, PlaybookEntry},
    models::{ModelManager, ModelView, ENGLISH_VOICE, RUSSIAN_VOICE},
    tools::custom::{self, SavedToolSummary},
};

pub const LABEL: &str = "settings";

pub fn open(app: &AppHandle) -> Result<WebviewWindow> {
    if let Some(window) = app.get_webview_window(LABEL) {
        window.show()?;
        window.set_focus()?;
        return Ok(window);
    }
    let window = WebviewWindowBuilder::new(app, LABEL, WebviewUrl::App("settings.html".into()))
        .title("Chief Settings")
        .inner_size(760.0, 560.0)
        .min_inner_size(660.0, 460.0)
        .center()
        .focusable(true)
        .build()?;
    window.set_focus()?;
    Ok(window)
}

pub fn require_settings(window: &WebviewWindow) -> Result<()> {
    if window.label() != LABEL {
        bail!("This action belongs to the Settings window");
    }
    Ok(())
}

pub fn register_ptt(app: &AppHandle, shortcut: &str) -> Result<()> {
    if shortcut.trim().is_empty() {
        return Ok(());
    }
    let shortcut: Shortcut = shortcut.parse().context("Invalid push-to-talk shortcut")?;
    app.global_shortcut()
        .on_shortcut(shortcut, |app, _, event| {
            if let Some(audio) = app.try_state::<RuntimeAudio>() {
                audio.push_to_talk(event.state() == ShortcutState::Pressed);
            }
        })?;
    Ok(())
}

pub fn register_text_input(app: &AppHandle, shortcut: &str) -> Result<()> {
    if shortcut.trim().is_empty() {
        return Ok(());
    }
    let shortcut: Shortcut = shortcut.parse().context("Invalid text-input shortcut")?;
    app.global_shortcut()
        .on_shortcut(shortcut, |app, _, event| {
            if event.state() == ShortcutState::Pressed {
                crate::toggle_text_input(app);
            }
        })?;
    Ok(())
}

pub fn register_screen_region(app: &AppHandle, shortcut: &str) -> Result<()> {
    if shortcut.trim().is_empty() {
        return Ok(());
    }
    let shortcut: Shortcut = shortcut.parse().context("Invalid screen-region shortcut")?;
    app.global_shortcut()
        .on_shortcut(shortcut, |app, _, event| {
            if event.state() == ShortcutState::Pressed {
                crate::trigger_screen_region(app);
            }
        })?;
    Ok(())
}

#[derive(Serialize)]
pub struct SettingsView {
    config: Config,
    models: Vec<ModelView>,
    key_status: &'static str,
    launch_at_login: bool,
    qwen_status: audio::qwen_tts::QwenStatus,
    whisper: WhisperModelStatus,
    input_devices: Vec<String>,
    metal_whisper_active: bool,
}

#[tauri::command]
pub async fn settings_view(window: WebviewWindow) -> Result<SettingsView, String> {
    require_settings(&window).map_err(ui_error)?;
    let config = window.state::<LiveConfig>().get();
    let models = window.state::<ModelManager>().catalog(&config.audio);
    let launch_at_login = window
        .autolaunch()
        .is_enabled()
        .unwrap_or(config.general.launch_at_login);
    let key_status = tokio::task::spawn_blocking(crate::secrets::status)
        .await
        .map_err(ui_error)?;
    let qwen_status = tokio::task::spawn_blocking(audio::qwen_tts::status)
        .await
        .map_err(ui_error)?;
    let whisper_manager = window.state::<WhisperModelManager>();
    let whisper = whisper_manager.status(&config.whisper_model_path());
    let metal_whisper_active = config.audio.asr_backend != "sherpa-onnx"
        && whisper.status == "installed";
    let input_devices = tokio::task::spawn_blocking(audio::capture::input_device_names)
        .await
        .unwrap_or_default();
    Ok(SettingsView {
        config,
        models,
        key_status,
        launch_at_login,
        qwen_status,
        whisper,
        input_devices,
        metal_whisper_active,
    })
}

fn reload_audio(window: &WebviewWindow) -> Result<(), String> {
    let config = window.state::<LiveConfig>().get();
    window
        .state::<RuntimeAudio>()
        .reload(window.app_handle(), config.audio)
        .map_err(ui_error)
}

#[tauri::command]
pub fn settings_save_asr(
    window: WebviewWindow,
    backend: String,
    whisper_model_path: Option<String>,
    language: Option<String>,
) -> Result<(), String> {
    require_settings(&window).map_err(ui_error)?;
    let backend = match backend.trim().to_ascii_lowercase().as_str() {
        "sherpa" | "sherpa-onnx" | "sherpa_onnx" => "sherpa-onnx".to_owned(),
        "whisper" | "whisper-rs" | "" => "whisper".to_owned(),
        other => return Err(format!("Unknown ASR backend: {other}")),
    };
    window
        .state::<LiveConfig>()
        .edit(|config| {
            config.audio.asr_backend = backend;
            if let Some(language) = language.as_deref() {
                config.audio.language = if language.trim().eq_ignore_ascii_case("auto") {
                    "auto".into()
                } else {
                    "ru".into()
                };
            }
            if let Some(path) = whisper_model_path
                .as_deref()
                .map(str::trim)
                .filter(|path| !path.is_empty())
            {
                config.audio.whisper_model_path = Some(path.to_owned());
            }
        })
        .map_err(ui_error)?;
    reload_audio(&window)
}

#[tauri::command]
pub fn settings_save_microphone(
    window: WebviewWindow,
    preferred_input: String,
    voice_processing: bool,
    min_silence_duration_ms: u32,
) -> Result<(), String> {
    require_settings(&window).map_err(ui_error)?;
    window
        .state::<LiveConfig>()
        .edit(|config| {
            config.audio.preferred_input = preferred_input.trim().chars().take(120).collect();
            config.audio.voice_processing = voice_processing;
            config.audio.min_silence_duration_ms = min_silence_duration_ms.clamp(400, 1500);
        })
        .map_err(ui_error)?;
    reload_audio(&window)
}

fn parse_tts_provider(provider: &str) -> Result<TtsProvider, String> {
    match provider.trim().to_ascii_lowercase().as_str() {
        "qwen" => Ok(TtsProvider::Qwen),
        "macos" | "system" | "say" => Ok(TtsProvider::Macos),
        "edge" => Ok(TtsProvider::Edge),
        "piper" => Ok(TtsProvider::Piper),
        "off" => Ok(TtsProvider::Off),
        other => Err(format!("Unknown TTS provider: {other}")),
    }
}

#[tauri::command]
pub fn settings_save_tts(
    window: WebviewWindow,
    voice_replies: bool,
    provider: String,
) -> Result<(), String> {
    require_settings(&window).map_err(ui_error)?;
    let provider = parse_tts_provider(&provider)?;
    window
        .state::<LiveConfig>()
        .edit(|config| {
            let enable = voice_replies && provider != TtsProvider::Off;
            config.tts.voice_replies = voice_replies;
            config.tts.tts_enabled = Some(enable);
            config.audio.tts_enabled = enable;
            config.tts.provider = Some(provider);
            config.audio.tts_provider = provider;
        })
        .map_err(ui_error)?;
    reload_audio(&window)
}

#[tauri::command]
pub async fn settings_test_tts(window: WebviewWindow) -> Result<(), String> {
    require_settings(&window).map_err(ui_error)?;
    let audio_cfg = window.state::<LiveConfig>().get().audio;
    audio::test_voice(window.app_handle().clone(), audio_cfg, "Готово.")
        .await
        .map_err(ui_error)
}

#[tauri::command]
pub fn settings_whisper_status(window: WebviewWindow) -> Result<WhisperModelStatus, String> {
    require_settings(&window).map_err(ui_error)?;
    let config = window.state::<LiveConfig>().get();
    let manager = window.state::<WhisperModelManager>();
    Ok(manager.status(&config.whisper_model_path()))
}

#[tauri::command]
pub async fn settings_download_whisper(window: WebviewWindow) -> Result<WhisperModelStatus, String> {
    require_settings(&window).map_err(ui_error)?;
    let app = window.app_handle().clone();
    let manager = window.state::<WhisperModelManager>().inner().clone();
    let dest = window.state::<LiveConfig>().get().whisper_model_path();
    let config = window.state::<LiveConfig>();
    audio::model_manager::download_whisper(&app, &manager, &dest, &config)
        .await
        .map_err(ui_error)?;
    reload_audio(&window)?;
    Ok(manager.status(&dest))
}

#[tauri::command]
pub fn settings_cancel_whisper(window: WebviewWindow) -> Result<bool, String> {
    require_settings(&window).map_err(ui_error)?;
    Ok(window.state::<WhisperModelManager>().cancel())
}

#[tauri::command]
pub fn settings_remove_whisper(window: WebviewWindow) -> Result<WhisperModelStatus, String> {
    require_settings(&window).map_err(ui_error)?;
    let manager = window.state::<WhisperModelManager>().inner().clone();
    if manager.is_downloading() {
        return Err("Cancel the active Whisper download before removing the model".into());
    }
    let path = window.state::<LiveConfig>().get().whisper_model_path();
    if let Ok(meta) = std::fs::symlink_metadata(&path) {
        if meta.is_file() || meta.file_type().is_symlink() {
            std::fs::remove_file(&path).map_err(ui_error)?;
        }
    }
    let _ = std::fs::remove_file(format!("{}.part", path.display()));
    window
        .state::<LiveConfig>()
        .edit(|config| {
            config.audio.whisper_model_path = None;
        })
        .map_err(ui_error)?;
    reload_audio(&window)?;
    let config = window.state::<LiveConfig>().get();
    Ok(manager.status(&config.whisper_model_path()))
}

#[derive(Serialize, Clone)]
pub struct MicLevel {
    pub level: f64,
    pub rms: f32,
}

/// Smooths the input meter and keeps it shut under the room's noise floor so
/// the bar and label do not flicker while nothing is being said.
struct MicMeter {
    smoothed: f64,
    open: bool,
}

impl Default for MicMeter {
    fn default() -> Self {
        Self {
            smoothed: 0.0,
            open: false,
        }
    }
}

impl MicMeter {
    const OPEN_LEVEL: f64 = 0.07;
    const CLOSE_LEVEL: f64 = 0.045;

    fn update(&mut self, rms: f32) -> MicLevel {
        let db = 20.0 * f64::from(rms.max(1e-5)).log10();
        let level = ((db + 60.0) / 60.0).clamp(0.0, 1.0);
        let alpha = if level > self.smoothed { 0.6 } else { 0.15 };
        self.smoothed = self.smoothed * (1.0 - alpha) + level * alpha;
        if self.open {
            if self.smoothed < Self::CLOSE_LEVEL {
                self.open = false;
            }
        } else if self.smoothed > Self::OPEN_LEVEL {
            self.open = true;
        }
        if self.open {
            MicLevel {
                level: self.smoothed,
                rms,
            }
        } else {
            MicLevel { level: 0.0, rms: 0.0 }
        }
    }
}

static MIC_METER: std::sync::Mutex<Option<std::sync::Arc<std::sync::atomic::AtomicBool>>> =
    std::sync::Mutex::new(None);

fn stop_mic_meter_thread() {
    if let Some(flag) = MIC_METER.lock().unwrap_or_else(|e| e.into_inner()).take() {
        flag.store(true, std::sync::atomic::Ordering::Release);
    }
}

#[tauri::command]
pub fn settings_mic_meter_start(
    app: AppHandle,
    window: WebviewWindow,
) -> Result<(), String> {
    require_settings(&window).map_err(ui_error)?;
    stop_mic_meter_thread();
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    *MIC_METER.lock().unwrap_or_else(|e| e.into_inner()) = Some(stop.clone());
    let preferred = window.state::<LiveConfig>().get().audio.preferred_input;
    std::thread::Builder::new()
        .name("chief-settings-mic-meter".into())
        .spawn(move || {
            use std::sync::atomic::{AtomicU64, Ordering};
            use std::sync::Arc;
            let (frames_tx, frames_rx) = crossbeam_channel::bounded(32);
            let (errors_tx, _errors_rx) = crossbeam_channel::bounded::<String>(4);
            let sequence = Arc::new(AtomicU64::new(0));
            let Ok(_stream) = audio::capture::start(&preferred, frames_tx, errors_tx, sequence)
            else {
                let _ = app.emit_to(
                    LABEL,
                    "chief:settings-mic-level",
                    MicLevel { level: 0.0, rms: 0.0 },
                );
                return;
            };
            let mut meter = MicMeter::default();
            let mut last_emit = std::time::Instant::now();
            let mut energy = 0.0_f64;
            let mut frames_in_window = 0_u32;
            while !stop.load(Ordering::Acquire) {
                if app.get_webview_window(LABEL).is_none() {
                    break;
                }
                match frames_rx.recv_timeout(std::time::Duration::from_millis(40)) {
                    Ok(frame) => {
                        let rms = audio::capture::rms(&frame.samples);
                        energy += f64::from(rms) * f64::from(rms);
                        frames_in_window += 1;
                        if last_emit.elapsed() >= std::time::Duration::from_millis(100) {
                            let avg_rms =
                                (energy / f64::from(frames_in_window.max(1))).sqrt() as f32;
                            energy = 0.0;
                            frames_in_window = 0;
                            last_emit = std::time::Instant::now();
                            let _ = app.emit_to(
                                LABEL,
                                "chief:settings-mic-level",
                                meter.update(avg_rms),
                            );
                        }
                    }
                    Err(crossbeam_channel::RecvTimeoutError::Timeout) => {
                        if frames_in_window > 0
                            && last_emit.elapsed() >= std::time::Duration::from_millis(100)
                        {
                            let avg_rms =
                                (energy / f64::from(frames_in_window.max(1))).sqrt() as f32;
                            energy = 0.0;
                            frames_in_window = 0;
                            last_emit = std::time::Instant::now();
                            let _ = app.emit_to(
                                LABEL,
                                "chief:settings-mic-level",
                                meter.update(avg_rms),
                            );
                        }
                    }
                    Err(_) => break,
                }
            }
        })
        .map_err(ui_error)?;
    Ok(())
}

#[tauri::command]
pub fn settings_mic_meter_stop(window: WebviewWindow) -> Result<(), String> {
    require_settings(&window).map_err(ui_error)?;
    stop_mic_meter_thread();
    Ok(())
}

#[tauri::command]
pub fn settings_save_brain(
    window: WebviewWindow,
    brain: BrainConfig,
    budget: BudgetConfig,
) -> Result<(), String> {
    require_settings(&window).map_err(ui_error)?;
    if !budget.daily_cap_usd.is_finite()
        || !budget.monthly_cap_usd.is_finite()
        || budget.daily_cap_usd < 0.0
        || budget.monthly_cap_usd < 0.0
    {
        return Err("Enter finite, non-negative spending caps".into());
    }
    window
        .state::<LiveConfig>()
        .edit(|config| {
            config.brain.primary = brain.primary;
            config.brain.escalation = brain.escalation;
            config.brain.web_search = brain.web_search;
            if brain.default_model.is_some() {
                config.brain.default_model = brain.default_model;
            }
            if brain.round_one_crop_max_dim.is_some() {
                config.brain.round_one_crop_max_dim = brain.round_one_crop_max_dim;
            }
            if brain.round_one_crop_jpeg_quality.is_some() {
                config.brain.round_one_crop_jpeg_quality = brain.round_one_crop_jpeg_quality;
            }
            config.budget.daily_cap_usd = budget.daily_cap_usd;
            config.budget.monthly_cap_usd = budget.monthly_cap_usd;
        })
        .map_err(ui_error)
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
pub fn settings_save_voice(
    window: WebviewWindow,
    provider: TtsProvider,
    qwen_voice: Option<String>,
    tts_idle_unload_secs: Option<u64>,
    voice_ru: String,
    voice_en: String,
    rate: f32,
    voice_barge_in: bool,
    voice_followup_secs: u64,
) -> Result<(), String> {
    require_settings(&window).map_err(ui_error)?;
    let clamped_rate = if rate.is_finite() {
        rate.clamp(0.5, 2.0)
    } else {
        1.1
    };
    let live = window.state::<LiveConfig>();
    live.edit(|config| {
        config.audio.tts_provider = provider;
        config.tts.provider = Some(provider);
        if let Some(qwen) = qwen_voice.as_deref() {
            config.audio.qwen_voice = audio::qwen_tts::normalize_speaker(qwen).to_owned();
            config.tts.voice = Some(config.audio.qwen_voice.clone());
        }
        if let Some(unload) = tts_idle_unload_secs {
            config.audio.tts_idle_unload_secs = unload.min(3600);
        }
        if !voice_ru.trim().is_empty() {
            config.audio.tts_voice_ru = voice_ru.trim().to_owned();
        }
        if !voice_en.trim().is_empty() {
            config.audio.tts_voice_en = voice_en.trim().to_owned();
        }
        config.audio.tts_rate = clamped_rate;
        config.audio.voice_barge_in = voice_barge_in;
        config.audio.voice_followup_secs =
            voice_followup_secs.min(crate::config::FOLLOWUP_UNTIL_STOP_SECS);
    })
    .map_err(ui_error)?;
    let audio_cfg = live.get().audio;
    window
        .state::<RuntimeAudio>()
        .reload(window.app_handle(), audio_cfg)
        .map_err(ui_error)
}

#[tauri::command]
pub async fn settings_test_voice(
    window: WebviewWindow,
    provider: TtsProvider,
    qwen_voice: Option<String>,
    voice_ru: String,
    voice_en: String,
    rate: f32,
) -> Result<(), String> {
    require_settings(&window).map_err(ui_error)?;
    let mut cfg = window.state::<LiveConfig>().get().audio;
    cfg.tts_provider = provider;
    if let Some(qwen) = qwen_voice.as_deref() {
        cfg.qwen_voice = audio::qwen_tts::normalize_speaker(qwen).to_owned();
    }
    if !voice_ru.trim().is_empty() {
        cfg.tts_voice_ru = voice_ru.trim().to_owned();
    }
    if !voice_en.trim().is_empty() {
        cfg.tts_voice_en = voice_en.trim().to_owned();
    }
    cfg.tts_rate = if rate.is_finite() {
        rate.clamp(0.5, 2.0)
    } else {
        1.1
    };
    audio::test_voice(
        window.app_handle().clone(),
        cfg,
        audio::tts::TEST_SAMPLE_PHRASE,
    )
    .await
    .map_err(ui_error)
}

#[tauri::command]
pub async fn settings_install_qwen(
    window: WebviewWindow,
) -> Result<audio::qwen_tts::QwenStatus, String> {
    require_settings(&window).map_err(ui_error)?;
    let win = window.clone();
    audio::qwen_tts::install_qwen_runtime(move |progress| {
        let _ = win.emit("chief:qwen-install", progress);
    })
    .await
    .map_err(ui_error)
}

#[tauri::command]
pub async fn settings_delete_piper_voices(window: WebviewWindow) -> Result<(), String> {
    require_settings(&window).map_err(ui_error)?;
    let app = window.app_handle();
    let manager = app.state::<ModelManager>();
    let live = app.state::<LiveConfig>();
    let mut retired = Vec::new();
    for id in [ENGLISH_VOICE, RUSSIAN_VOICE] {
        if let Ok(job) = manager.hold(id) {
            if let Ok(tombstone) = job.retire(&live) {
                retired.push(tombstone);
            }
        }
    }
    app.state::<RuntimeAudio>()
        .reload(app, live.get().audio)
        .map_err(ui_error)?;
    drop(retired);
    Ok(())
}

#[tauri::command]
pub async fn settings_key(window: WebviewWindow, key: Option<String>) -> Result<(), String> {
    require_settings(&window).map_err(ui_error)?;
    tokio::task::spawn_blocking(move || match key {
        Some(key) => crate::secrets::store(key),
        None => crate::secrets::remove(),
    })
    .await
    .map_err(ui_error)?
    .map_err(ui_error)
}

#[tauri::command]
pub fn settings_general(
    window: WebviewWindow,
    shortcut: String,
    text_input: String,
    screen_region: String,
    launch_at_login: bool,
) -> Result<(), String> {
    update_general(
        &window,
        shortcut.trim(),
        text_input.trim(),
        screen_region.trim(),
        launch_at_login,
    )
    .map_err(ui_error)
}

fn update_general(
    window: &WebviewWindow,
    ptt_raw: &str,
    text_raw: &str,
    region_raw: &str,
    launch: bool,
) -> Result<()> {
    require_settings(window)?;
    let app = window.app_handle();
    let state = app.state::<LiveConfig>();
    let before = state.get();
    let autostart = app.autolaunch();
    let was_enabled = autostart.is_enabled()?;
    let parse = |input: &str, label: &str| -> Result<Option<Shortcut>> {
        if input.is_empty() {
            return Ok(None);
        }
        Ok(Some(
            input
                .parse()
                .with_context(|| format!("Invalid {label} shortcut"))?,
        ))
    };

    let old_ptt = parse(&before.shortcuts.push_to_talk, "push-to-talk")?;
    let new_ptt = parse(ptt_raw, "push-to-talk")?;
    let old_text = parse(&before.shortcuts.text_input, "text-input")?;
    let new_text = parse(text_raw, "text-input")?;
    let old_region = parse(&before.shortcuts.screen_region, "screen-region")?;
    let new_region = parse(region_raw, "screen-region")?;

    // Reject duplicate shortcuts among the configurable bindings.
    let active_new: Vec<_> = [new_ptt, new_text, new_region].into_iter().flatten().collect();
    for i in 0..active_new.len() {
        if active_new[i + 1..].contains(&active_new[i]) {
            bail!("Each global shortcut must be unique");
        }
    }

    let mut newly_registered = Vec::new();
    let ptt_changed = old_ptt != new_ptt;
    let text_changed = old_text != new_text;
    let region_changed = old_region != new_region;

    let rollback = |registered: &[Shortcut], autostart_changed: bool| {
        for sc in registered {
            let _ = app.global_shortcut().unregister(*sc);
        }
        if autostart_changed {
            let _ = if was_enabled {
                autostart.enable()
            } else {
                autostart.disable()
            };
        }
    };

    if ptt_changed {
        if let Err(err) = register_ptt(app, ptt_raw) {
            rollback(&newly_registered, false);
            return Err(err);
        }
        if let Some(sc) = new_ptt {
            newly_registered.push(sc);
        }
    }
    if text_changed {
        if let Err(err) = register_text_input(app, text_raw) {
            rollback(&newly_registered, false);
            return Err(err);
        }
        if let Some(sc) = new_text {
            newly_registered.push(sc);
        }
    }
    if region_changed {
        if let Err(err) = register_screen_region(app, region_raw) {
            rollback(&newly_registered, false);
            return Err(err);
        }
        if let Some(sc) = new_region {
            newly_registered.push(sc);
        }
    }

    let update = (|| -> Result<()> {
        if was_enabled != launch {
            if launch {
                autostart.enable()?;
            } else {
                autostart.disable()?;
            }
        }
        state.edit(|config| {
            config.shortcuts.push_to_talk = ptt_raw.into();
            config.shortcuts.text_input = text_raw.into();
            config.shortcuts.screen_region = region_raw.into();
            config.general.launch_at_login = launch;
        })
    })();
    if let Err(error) = update {
        rollback(&newly_registered, was_enabled != launch);
        return Err(error);
    }

    if ptt_changed {
        if let Some(old) = old_ptt {
            if !active_new.contains(&old) {
                let _ = app.global_shortcut().unregister(old);
            }
        }
        if let Some(audio) = app.try_state::<RuntimeAudio>() {
            audio.push_to_talk(false);
        }
    }
    if text_changed {
        if let Some(old) = old_text {
            if !active_new.contains(&old) {
                let _ = app.global_shortcut().unregister(old);
            }
        }
    }
    if region_changed {
        if let Some(old) = old_region {
            if !active_new.contains(&old) {
                let _ = app.global_shortcut().unregister(old);
            }
        }
    }
    Ok(())
}

#[tauri::command]
pub async fn settings_model(
    window: WebviewWindow,
    id: String,
    action: String,
) -> Result<(), String> {
    model_action(&window, &id, &action).await.map_err(ui_error)
}

async fn model_action(window: &WebviewWindow, id: &str, action: &str) -> Result<()> {
    require_settings(window)?;
    let app = window.app_handle();
    let manager = app.state::<ModelManager>();
    if action == "cancel" {
        manager.cancel(id);
        return Ok(());
    }
    let mut job = manager.hold(id)?;
    let config = app.state::<LiveConfig>();
    let retired = match action {
        "download" => {
            job.download(app).await?;
            job.activate(&config)?;
            None
        }
        "use" => {
            job.activate(&config)?;
            None
        }
        "delete" => Some(job.retire(&config)?),
        "test" => {
            let (audio, text) = job.test_voice(&config)?;
            return audio::test_voice(app.clone(), audio, text).await;
        }
        _ => bail!("Unknown model action"),
    };
    app.state::<RuntimeAudio>()
        .reload(app, config.get().audio)?;
    drop(retired);
    Ok(())
}

#[derive(Serialize)]
pub struct MemoryView {
    chief_dir: String,
    memory: String,
    playbooks: Vec<PlaybookEntry>,
    tools: Vec<SavedToolSummary>,
}

#[tauri::command]
pub async fn settings_memory_view(window: WebviewWindow) -> Result<MemoryView, String> {
    require_settings(&window).map_err(ui_error)?;
    tokio::task::spawn_blocking(|| -> Result<MemoryView> {
        let dir = Config::chief_dir();
        Ok(MemoryView {
            chief_dir: dir.display().to_string(),
            memory: memory::memory_text()?,
            playbooks: memory::playbooks_full()?,
            tools: custom::list_summaries(&dir.join("tools")),
        })
    })
    .await
    .map_err(ui_error)?
    .map_err(ui_error)
}

#[tauri::command]
pub async fn settings_save_memory(window: WebviewWindow, text: String) -> Result<(), String> {
    require_settings(&window).map_err(ui_error)?;
    tokio::task::spawn_blocking(move || memory::save_memory(&text))
        .await
        .map_err(ui_error)?
        .map_err(ui_error)
}

#[tauri::command]
pub async fn settings_save_playbook(
    window: WebviewWindow,
    name: String,
    content: String,
) -> Result<(), String> {
    require_settings(&window).map_err(ui_error)?;
    tokio::task::spawn_blocking(move || memory::save_playbook(&name, &content))
        .await
        .map_err(ui_error)?
        .map_err(ui_error)
}

#[tauri::command]
pub async fn settings_delete_playbook(window: WebviewWindow, name: String) -> Result<(), String> {
    require_settings(&window).map_err(ui_error)?;
    tokio::task::spawn_blocking(move || memory::delete_playbook(&name))
        .await
        .map_err(ui_error)?
        .map_err(ui_error)
}

#[tauri::command]
pub async fn settings_delete_tool(window: WebviewWindow, name: String) -> Result<(), String> {
    require_settings(&window).map_err(ui_error)?;
    let tools_dir = Config::chief_dir().join("tools");
    tokio::task::spawn_blocking(move || custom::delete(&tools_dir, &name))
        .await
        .map_err(ui_error)?
        .map_err(ui_error)?;
    if let Some(brain) = window.try_state::<Brain>() {
        brain.reload_tools();
    }
    Ok(())
}

#[tauri::command]
pub fn settings_open_chief_dir(window: WebviewWindow) -> Result<(), String> {
    require_settings(&window).map_err(ui_error)?;
    let dir = Config::chief_dir();
    std::fs::create_dir_all(&dir).map_err(ui_error)?;
    open::that_detached(&dir).map_err(ui_error)
}

#[tauri::command]
pub fn settings_open_onboarding(window: WebviewWindow) -> Result<(), String> {
    require_settings(&window).map_err(ui_error)?;
    crate::onboarding::open(window.app_handle(), Some(1))
        .map(|_| ())
        .map_err(ui_error)
}

pub fn ui_error(error: impl std::fmt::Display) -> String {
    error.to_string()
}


#[cfg(test)]
mod tests {
    use super::*;

    fn rms_for_level(level: f64) -> f32 {
        let db = level * 60.0 - 60.0;
        10.0_f32.powf((db / 20.0) as f32)
    }

    #[test]
    fn mic_meter_stays_shut_under_noise_floor_and_holds_hysteresis() {
        let mut meter = MicMeter::default();
        let quiet = rms_for_level(0.03);
        for _ in 0..30 {
            let reading = meter.update(quiet);
            assert_eq!(reading.level, 0.0);
            assert_eq!(reading.rms, 0.0);
        }
        let speech = rms_for_level(0.5);
        let mut opened = false;
        for _ in 0..10 {
            if meter.update(speech).level > 0.0 {
                opened = true;
            }
        }
        assert!(opened);
        let held = meter.update(rms_for_level(0.05));
        assert!(held.level > 0.0);
        for _ in 0..30 {
            meter.update(quiet);
        }
        assert_eq!(meter.update(quiet).level, 0.0);
    }
}
