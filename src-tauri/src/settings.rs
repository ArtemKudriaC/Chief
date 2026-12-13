use anyhow::{bail, Context, Result};
use serde::Serialize;
use tauri::{AppHandle, Manager, WebviewUrl, WebviewWindow, WebviewWindowBuilder};
use tauri_plugin_autostart::ManagerExt as _;
use tauri_plugin_global_shortcut::{GlobalShortcutExt, Shortcut, ShortcutState};

use crate::{
    audio::{self, RuntimeAudio},
    brain::Brain,
    config::{BrainConfig, BudgetConfig, Config, LiveConfig},
    memory::{self, PlaybookEntry},
    models::{ModelManager, ModelView},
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
        .inner_size(640.0, 620.0)
        .min_inner_size(460.0, 420.0)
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

#[derive(Serialize)]
pub struct SettingsView {
    config: Config,
    models: Vec<ModelView>,
    key_status: &'static str,
    launch_at_login: bool,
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
    Ok(SettingsView {
        config,
        models,
        key_status,
        launch_at_login,
    })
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
            config.brain = brain;
            config.budget = budget;
        })
        .map_err(ui_error)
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
    launch_at_login: bool,
) -> Result<(), String> {
    update_general(&window, shortcut.trim(), launch_at_login).map_err(ui_error)
}

fn update_general(window: &WebviewWindow, shortcut: &str, launch: bool) -> Result<()> {
    require_settings(window)?;
    let app = window.app_handle();
    let state = app.state::<LiveConfig>();
    let before = state.get();
    let previous = before.shortcuts.push_to_talk;
    let autostart = app.autolaunch();
    let was_enabled = autostart.is_enabled()?;
    let parsed = |input: &str| -> Result<Option<Shortcut>> {
        if input.is_empty() {
            return Ok(None);
        }
        Ok(Some(
            input.parse().context("Invalid push-to-talk shortcut")?,
        ))
    };
    let old = parsed(&previous)?;
    let new = parsed(shortcut)?;
    let changed = old != new;
    if changed {
        register_ptt(app, shortcut)?;
    }
    let apply_login = |enabled| {
        if enabled {
            autostart.enable()
        } else {
            autostart.disable()
        }
    };
    let update = (|| -> Result<()> {
        if was_enabled != launch {
            apply_login(launch)?;
        }
        state.edit(|config| {
            config.shortcuts.push_to_talk = shortcut.into();
            config.general.launch_at_login = launch;
        })
    })();
    if let Err(error) = update {
        if changed {
            if let Some(new) = new {
                let _ = app.global_shortcut().unregister(new);
            }
        }
        if was_enabled != launch {
            let _ = apply_login(was_enabled);
        }
        return Err(error);
    }
    if changed {
        if let Some(old) = old {
            app.global_shortcut().unregister(old)?;
        }
        if let Some(audio) = app.try_state::<RuntimeAudio>() {
            audio.push_to_talk(false);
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

pub fn ui_error(error: impl std::fmt::Display) -> String {
    error.to_string()
}
