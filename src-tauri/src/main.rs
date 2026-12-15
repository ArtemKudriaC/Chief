// Chief's non-activating Tauri HUD and local CLI.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod audio;
mod brain;
mod config;
mod hud;
mod memory;
mod models;
mod onboarding;
mod os;
mod region;
mod settings;
mod secrets;
mod socket;
mod state;
mod tools;
mod tray;

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

#[derive(Default)]
struct TextInputState(AtomicBool);

use tauri::{AppHandle, Manager, WebviewUrl, WebviewWindowBuilder};
use tauri_plugin_global_shortcut::{Shortcut, ShortcutState};

use crate::config::Config;
use crate::hud::{CardActions, ChiefEvent, Confirmations, CONFIRM_NO, CONFIRM_YES};
use crate::os::WindowOverlay;
use crate::state::{AppState, Phase};

// ---------------------------------------------------------------- commands (ui -> rust)

/// Called by the UI's ResizeObserver whenever content height changes.
#[tauri::command]
fn hud_resize(app: AppHandle, height: f64) -> Option<f64> {
    let st = app.state::<AppState>();
    let h = &st.config.hud;
    let w = hud::hud(&app)?;
    hud::place(&w, h.width, height, h.margin_top, h.margin_right)
}

/// Card button clicks. Confirm buttons go through the same `Confirmations`
/// path voice "yes"/"да" will use.
#[tauri::command]
fn card_action(app: AppHandle, card_id: String, action_id: String) {
    tracing::info!(%card_id, %action_id, "card action");
    match action_id.as_str() {
        CONFIRM_YES | CONFIRM_NO => {
            let approved = action_id == CONFIRM_YES;
            if let Some(audio) = app.try_state::<audio::RuntimeAudio>() {
                audio.stop_confirm_listen(card_id.clone());
            }
            if !app.state::<Confirmations>().resolve(&card_id, approved) {
                tracing::debug!("confirm card {card_id} had no pending request");
            }
            hud::emit(&app, ChiefEvent::DismissCard { id: card_id });
        }
        _ => {
            app.state::<CardActions>().dispatch(&card_id, &action_id);
        }
    }
}

#[tauri::command]
fn card_dismissed(app: AppHandle, card_id: String) {
    if let Some(audio) = app.try_state::<audio::RuntimeAudio>() {
        audio.stop_confirm_listen(card_id.clone());
    }
    app.state::<CardActions>().forget(&card_id);
    app.state::<Confirmations>().resolve(&card_id, false);
}

#[tauri::command]
fn stop(app: AppHandle) {
    kill_switch(&app);
}

#[tauri::command]
fn mic_toggle(app: AppHandle) {
    if let Some(id) = app.state::<Confirmations>().latest_id() {
        if !app.state::<AppState>().mic_enabled() {
            toggle_mic(&app);
        }
        if let Some(audio) = app.try_state::<audio::RuntimeAudio>() {
            audio.toggle_confirm_listen(id, brain::confirm::CONFIRM_LISTEN_GRACE_MS);
        }
        return;
    }
    let phase = app.state::<AppState>().phase();
    if matches!(phase, Phase::Thinking | Phase::Acting | Phase::Speaking) {
        if !app.state::<AppState>().mic_enabled() {
            toggle_mic(&app);
        }
        if let Some(audio) = app.try_state::<audio::RuntimeAudio>() {
            audio.barge_in_listen();
        }
        return;
    }
    toggle_mic(&app);
}

#[tauri::command]
fn hud_cancel_followup(app: AppHandle) {
    if let Some(audio) = app.try_state::<audio::RuntimeAudio>() {
        audio.cancel_followup();
    }
}

#[tauri::command]
fn hud_confirm_voice(app: AppHandle, card_id: String) {
    if !app.state::<Confirmations>().is_pending(&card_id) {
        return;
    }
    if !app.state::<AppState>().mic_enabled() {
        toggle_mic(&app);
    }
    if let Some(audio) = app.try_state::<audio::RuntimeAudio>() {
        audio.toggle_confirm_listen(card_id, brain::confirm::CONFIRM_LISTEN_GRACE_MS);
    }
}

#[tauri::command]
fn hud_hide(app: AppHandle) {
    close_text_input(&app, true);
    if let Some(audio) = app.try_state::<audio::RuntimeAudio>() {
        audio.cancel_followup();
        audio.end_voice_session();
    }
    if let Some(w) = hud::hud(&app) {
        os::current().hide(&w);
    }
    tray::refresh(&app);
}

#[tauri::command]
fn hud_toggle_input(app: AppHandle) {
    toggle_text_input(&app);
}

#[tauri::command]
fn hud_close_input(app: AppHandle) {
    close_text_input(&app, true);
}

#[tauri::command]
fn hud_clear_region(app: AppHandle) {
    app.state::<region::RegionStore>().clear();
    hud::emit_region(&app, None);
}

#[tauri::command]
fn hud_open_url(url: String) -> Result<(), String> {
    const ALLOWED_PREFS: &[&str] = &[
        "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility",
        "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture",
        "x-apple.systempreferences:com.apple.preference.security?Privacy_Calendars",
        "x-apple.systempreferences:com.apple.preference.security?Privacy_Reminders",
        "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone",
    ];
    if ALLOWED_PREFS.contains(&url.as_str()) {
        return open::that_detached(&url).map_err(|e| e.to_string());
    }
    let parsed = tools::shell::web_url(&url).map_err(|e| e.to_string())?;
    open::that_detached(parsed.as_str()).map_err(|e| e.to_string())
}

#[tauri::command]
fn hud_card_prompt(app: AppHandle, prompt: String) -> Result<(), String> {
    let trimmed = prompt.trim().to_owned();
    if trimmed.is_empty() {
        return Ok(());
    }
    let handle = app.clone();
    tauri::async_runtime::spawn(async move {
        if let Err(error) = handle
            .state::<brain::Brain>()
            .submit_typed(&handle, trimmed, None)
            .await
        {
            tracing::debug!(%error, "Card follow-up turn finished with an error");
        }
    });
    Ok(())
}

#[tauri::command]
fn hud_start_voice_input(app: AppHandle) {
    close_text_input(&app, false);
    if !app.state::<AppState>().mic_enabled() {
        toggle_mic(&app);
    }
    if let Some(audio) = app.try_state::<audio::RuntimeAudio>() {
        if let Some(id) = app.state::<Confirmations>().latest_id() {
            audio.listen_confirm(id, brain::confirm::CONFIRM_LISTEN_GRACE_MS);
        } else {
            audio.follow_up();
        }
    }
}

#[tauri::command]
fn hud_submit_text(app: AppHandle, prompt: String) -> Result<(), String> {
    let trimmed = prompt.trim().to_owned();
    if trimmed.is_empty() {
        close_text_input(&app, false);
        return Ok(());
    }
    close_text_input(&app, false);
    let region = app.state::<region::RegionStore>().take();
    if region.is_some() {
        hud::emit_region(&app, None);
    }
    let handle = app.clone();
    tauri::async_runtime::spawn(async move {
        if let Err(error) = handle
            .state::<brain::Brain>()
            .submit_typed(&handle, trimmed, region)
            .await
        {
            tracing::debug!(%error, "Silent HUD turn finished with an error");
        }
    });
    Ok(())
}

#[tauri::command]
fn debug_push_samples(app: AppHandle) {
    push_samples(&app);
}

#[tauri::command]
fn companion_toggle(app: AppHandle) -> Result<bool, String> {
    toggle_companion(&app).map_err(|e| e.to_string())
}

#[tauri::command]
fn overlay_ready(app: AppHandle) {
    os::overlay::mark_overlay_ready(&app);
}

/// Initial snapshot so a reloaded webview renders correct header state.
#[tauri::command]
fn hud_ready(app: AppHandle) {
    let st = app.state::<AppState>();
    hud::emit_state(&app, st.phase());
    hud::emit(&app, ChiefEvent::Mic { enabled: st.mic_enabled() });
    let companion_active = app
        .try_state::<os::live_capture::LiveCaptureService>()
        .is_some_and(|svc| svc.is_enabled());
    hud::emit(&app, ChiefEvent::CompanionMode { active: companion_active });
    hud::emit(&app, ChiefEvent::Spend { today_cents: st.spend_today_cents() });
}

pub fn toggle_companion(app: &AppHandle) -> anyhow::Result<bool> {
    let svc = app.state::<os::live_capture::LiveCaptureService>();
    let want = !svc.is_enabled();
    match svc.set_enabled(want) {
        Ok(active) => {
            if !active {
                app.state::<tools::screen_index::ScreenIndexStore>().clear();
                os::overlay::clear_overlay(app);
            }
            hud::emit(app, ChiefEvent::CompanionMode { active });
            Ok(active)
        }
        Err(err) => {
            hud::emit(app, ChiefEvent::CompanionMode { active: false });
            if !tools::screen::has_screen_recording_permission() {
                hud::emit(
                    app,
                    ChiefEvent::Card {
                        card: Box::new(tools::screen::screen_permission_card()),
                    },
                );
            }
            Err(err)
        }
    }
}

// ---------------------------------------------------------------- actions (shared by ui / tray / shortcuts)

pub fn interrupt_turn(app: &AppHandle, reason: &str) -> u64 {
    let generation = app.state::<AppState>().interrupt_turn(reason);
    for id in app.state::<Confirmations>().reject_all() {
        if let Some(audio) = app.try_state::<audio::RuntimeAudio>() {
            audio.stop_confirm_listen(id.clone());
        }
        hud::emit(app, ChiefEvent::DismissCard { id });
    }
    hud::emit(app, ChiefEvent::FollowUp { active: false });
    hud::emit_state(app, Phase::Idle);
    tray::refresh(app);
    generation
}

pub fn kill_switch(app: &AppHandle) -> u64 {
    let generation = app.state::<AppState>().cancel_all();
    for id in app.state::<Confirmations>().reject_all() {
        if let Some(audio) = app.try_state::<audio::RuntimeAudio>() {
            audio.stop_confirm_listen(id.clone());
        }
        hud::emit(app, ChiefEvent::DismissCard { id });
    }
    if let Some(store) = app.try_state::<region::RegionStore>() {
        store.clear();
        hud::emit_region(app, None);
    }
    if let Some(audio) = app.try_state::<audio::RuntimeAudio>() {
        audio.cancel_followup();
        audio.end_voice_session();
    }
    os::overlay::clear_overlay(app);
    hud::emit(app, ChiefEvent::FollowUp { active: false });
    hud::emit_state(app, Phase::Idle);
    tray::refresh(app);
    generation
}

pub fn open_text_input(app: &AppHandle) {
    app.state::<TextInputState>().0.store(true, Ordering::Release);
    let h = app.clone();
    let _ = app.run_on_main_thread(move || {
        if let Some(w) = hud::hud(&h) {
            os::current().focus_input(&w);
        }
        tray::refresh(&h);
        hud::emit_text_input(&h, true);
    });
}

pub fn close_text_input(app: &AppHandle, clear_region: bool) {
    app.state::<TextInputState>().0.store(false, Ordering::Release);
    if clear_region {
        if let Some(store) = app.try_state::<region::RegionStore>() {
            store.clear();
            hud::emit_region(app, None);
        }
    }
    hud::emit_text_input(app, false);
    let h = app.clone();
    let _ = app.run_on_main_thread(move || {
        if let Some(w) = hud::hud(&h) {
            os::current().release_input(&w);
        }
    });
}

pub fn toggle_text_input(app: &AppHandle) {
    if app.state::<TextInputState>().0.load(Ordering::Acquire) {
        close_text_input(app, false);
    } else {
        open_text_input(app);
    }
}

pub fn trigger_screen_region(app: &AppHandle) {
    let Some(lock) = app.state::<region::RegionStore>().try_begin_capture() else {
        return;
    };
    let handle = app.clone();
    tauri::async_runtime::spawn(async move {
        let _lock = lock;
        match region::capture_interactive().await {
            Ok(Some(capture)) => {
                let id = capture.id.clone();
                let path = capture.path.clone();
                match tokio::task::spawn_blocking(move || region::encode_thumbnail(&path)).await {
                    Ok(Ok((thumb, width, height))) => {
                        handle.state::<region::RegionStore>().replace(capture);
                        hud::emit_region(&handle, Some((id, thumb, width, height)));
                        open_text_input(&handle);
                    }
                    Ok(Err(error)) => {
                        tracing::warn!(%error, "Could not preview captured screen region");
                    }
                    Err(error) => {
                        tracing::warn!(%error, "Screen region preview worker failed");
                    }
                }
            }
            Ok(None) => {
                // User pressed Esc or produced an empty selection — abort silently.
            }
            Err(error) => {
                tracing::warn!(%error, "Interactive screen region capture failed");
            }
        }
    });
}

pub fn toggle_mic(app: &AppHandle) {
    if let Some(audio) = app.try_state::<audio::RuntimeAudio>() {
        audio.toggle(app);
    }
}

pub fn hud_visible(app: &AppHandle) -> bool {
    hud::hud(app).map(|w| os::current().is_visible(&w)).unwrap_or(false)
}

/// Shows the HUD. AppKit panel calls must happen on the main thread, so this
/// is safe to call from any thread.
pub fn show_hud(app: &AppHandle) {
    let h = app.clone();
    let _ = app.run_on_main_thread(move || {
        if let Some(w) = hud::hud(&h) {
            os::current().show(&w);
        }
        tray::refresh(&h);
    });
}

pub fn toggle_hud(app: &AppHandle) {
    if let Some(w) = hud::hud(app) {
        let ov = os::current();
        if ov.is_visible(&w) {
            ov.hide(&w);
        } else {
            ov.show(&w);
        }
    }
    tray::refresh(app);
}

/// Debug: plays a scripted turn through every state with one card of each type.
/// The confirm card is a real pending confirmation resolved by the card buttons.
pub fn push_samples(app: &AppHandle) {
    show_hud(app);
    let app = app.clone();
    std::thread::spawn(move || {
        let st = app.state::<AppState>();
        let Ok(_turn) = st.turn.try_lock() else { return };
        kill_switch(&app);
        if st.transition(Phase::Listening).is_err() { return; }
        for (phase, ms) in [
            (Phase::Listening, 900),
            (Phase::Thinking, 700),
            (Phase::Acting, 700),
            (Phase::Speaking, 0),
        ] {
            if st.transition_in_turn(phase).is_err() { return; }
            hud::emit_state(&app, phase);
            tray::refresh(&app);
            std::thread::sleep(Duration::from_millis(ms));
        }
        for ev in hud::sample_events() {
            if st.cancel.load(std::sync::atomic::Ordering::SeqCst) { return; }
            if let ChiefEvent::Card { card } = &ev {
                if matches!(card.body, hud::CardBody::Confirm { .. }) {
                    let (tx, rx) = tokio::sync::oneshot::channel();
                    app.state::<Confirmations>().register(card.id.clone(), tx);
                    let id = card.id.clone();
                    std::thread::spawn(move || match rx.blocking_recv() {
                        Ok(ok) => tracing::info!("sample confirm {id}: approved={ok}"),
                        Err(_) => tracing::info!("sample confirm {id}: dropped"),
                    });
                }
            }
            hud::emit(&app, ev);
            std::thread::sleep(Duration::from_millis(120));
        }
        std::thread::sleep(Duration::from_millis(1200));
        if st.transition(Phase::Idle).is_ok() {
            hud::emit_state(&app, Phase::Idle);
        }
        tray::refresh(&app);
    });
}

// ---------------------------------------------------------------- setup

fn create_hud(app: &AppHandle, cfg: &Config) -> anyhow::Result<()> {
    let w = WebviewWindowBuilder::new(app, hud::HUD_LABEL, WebviewUrl::App("index.html".into()))
        .title("Chief")
        .inner_size(cfg.hud.width, hud::COMPACT_HEIGHT)
        .decorations(false)
        .transparent(true)
        .shadow(false)
        .resizable(false)
        .always_on_top(true)
        .skip_taskbar(true)
        .visible_on_all_workspaces(true)
        .accept_first_mouse(true)
        .focused(false)
        .visible(false)
        .build()?;

    let ov = os::current();
    ov.make_overlay(&w)?;
    hud::place(&w, cfg.hud.width, hud::COMPACT_HEIGHT, cfg.hud.margin_top, cfg.hud.margin_right);
    if cfg.hud.show_on_start {
        ov.show(&w);
    }
    Ok(())
}

fn shortcut_plugin(cfg: &Config) -> tauri::plugin::TauriPlugin<tauri::Wry> {
    let parse = |s: &str| -> Option<Shortcut> {
        if s.trim().is_empty() {
            return None;
        }
        s.parse::<Shortcut>().map_err(|e| tracing::warn!("bad shortcut {s:?}: {e}")).ok()
    };
    let kill = parse(&cfg.shortcuts.kill_switch);
    let debug = parse(&cfg.shortcuts.debug_cards);
    let companion = parse(&cfg.shortcuts.companion);
    let all: Vec<Shortcut> = [kill, debug, companion].into_iter().flatten().collect();

    let builder = tauri_plugin_global_shortcut::Builder::new().with_handler(move |app, sc, ev| {
        if ev.state() != ShortcutState::Pressed {
            return;
        }
        if Some(*sc) == kill {
            kill_switch(app);
        } else if Some(*sc) == debug {
            push_samples(app);
        } else if Some(*sc) == companion {
            if let Err(err) = toggle_companion(app) {
                tracing::warn!(%err, "Companion shortcut toggle failed");
            }
        }
    });
    match builder.with_shortcuts(all) {
        Ok(b) => b.build(),
        Err(e) => {
            tracing::error!("global shortcut registration failed: {e}");
            tauri_plugin_global_shortcut::Builder::new().build()
        }
    }
}

fn main() {
    if let Some(result) = socket::cli() {
        if let Err(error) = result {
            eprintln!("{error:#}");
            std::process::exit(1);
        }
        return;
    }
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "chief=info,warn".into()),
        )
        .init();

    let cfg = Config::load();
    let shortcuts = shortcut_plugin(&cfg);

    let mut builder = tauri::Builder::default().plugin(shortcuts)
        .plugin(tauri_plugin_autostart::Builder::new().build());
    #[cfg(target_os = "macos")]
    {
        builder = builder.plugin(tauri_nspanel::init());
    }

    builder
        .manage(AppState::new(cfg.clone()))
        .manage(config::LiveConfig::new(cfg.clone()))
        .manage(audio::RuntimeAudio::new(cfg.audio.enabled))
        .manage(models::ModelManager::default())
        .manage(onboarding::OnboardingDownloads::default())
        .manage(Confirmations::default())
        .manage(CardActions::default())
        .manage(region::RegionStore::default())
        .manage(TextInputState::default())
        .manage(os::live_capture::LiveCaptureService::new())
        .manage(tools::screen_index::ScreenIndexStore::default())
        .invoke_handler(tauri::generate_handler![
            hud_resize,
            card_action,
            card_dismissed,
            stop,
            mic_toggle,
            companion_toggle,
            overlay_ready,
            hud_hide,
            hud_toggle_input,
            hud_close_input,
            hud_clear_region,
            hud_open_url,
            hud_card_prompt,
            hud_confirm_voice,
            hud_cancel_followup,
            hud_start_voice_input,
            hud_submit_text,
            debug_push_samples,
            hud_ready,
            settings::settings_view,
            settings::settings_save_brain,
            settings::settings_save_voice,
            settings::settings_test_voice,
            settings::settings_install_qwen,
            settings::settings_delete_piper_voices,
            settings::settings_key,
            settings::settings_general,
            settings::settings_model,
            settings::settings_memory_view,
            settings::settings_save_memory,
            settings::settings_save_playbook,
            settings::settings_delete_playbook,
            settings::settings_delete_tool,
            settings::settings_open_chief_dir,
            settings::settings_open_onboarding,
            onboarding::onboarding_state,
            onboarding::onboarding_verify_key,
            onboarding::check_permissions,
            onboarding::request_permission,
            onboarding::check_speech_models,
            onboarding::download_speech_models,
            onboarding::onboarding_open_url,
            onboarding::relaunch_app,
            onboarding::onboarding_try_voice,
            onboarding::onboarding_finish
        ])
        .setup(move |app| {
            // Menu-bar agent: no Dock icon, no app switcher entry.
            #[cfg(target_os = "macos")]
            app.set_activation_policy(tauri::ActivationPolicy::Accessory);
            os::desktop::init_main_thread(app.handle().clone());

            #[cfg(unix)]
            let socket = socket::bind()?;
            let brain = brain::Brain::new(&cfg)?;
            app.state::<AppState>().set_spend_today_cents(brain.initial_spend());
            app.manage(brain);
            create_hud(app.handle(), &cfg)?;
            if let Err(error) = os::overlay::create_overlay_window(app.handle()) {
                tracing::warn!(%error, "Click-through screen overlay window unavailable");
            }
            let esc_handle = app.handle().clone();
            os::pointer_guard::set_double_esc_handler(move || {
                tracing::info!("Global double-Esc kill switch triggered");
                kill_switch(&esc_handle);
            });
            tray::build(app.handle())?;
            app.state::<audio::RuntimeAudio>().reload(app.handle(), cfg.audio.clone())?;
            if let Err(error) = settings::register_ptt(app.handle(), &cfg.shortcuts.push_to_talk) {
                tracing::warn!(%error, "Push-to-talk shortcut is unavailable");
            }
            if let Err(error) =
                settings::register_text_input(app.handle(), &cfg.shortcuts.text_input)
            {
                tracing::warn!(%error, "Text-input shortcut is unavailable");
            }
            if let Err(error) =
                settings::register_screen_region(app.handle(), &cfg.shortcuts.screen_region)
            {
                tracing::warn!(%error, "Screen-region shortcut is unavailable");
            }
            if cfg.general.launch_at_login {
                use tauri_plugin_autostart::ManagerExt;
                if let Err(error) = app.autolaunch().enable() {
                    tracing::warn!(%error, "Launch at login is unavailable");
                }
            }
            #[cfg(unix)]
            socket.start(app.handle().clone());

            onboarding::maybe_auto_open(app.handle());

            // Visual QA: `CHIEF_DEMO=1 cargo run` plays the sample turn on launch.
            if std::env::var_os("CHIEF_DEMO").is_some() {
                let h = app.handle().clone();
                std::thread::spawn(move || {
                    std::thread::sleep(Duration::from_millis(800));
                    push_samples(&h);
                });
            }
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("failed to build Chief")
        .run(|app, ev| {
            match ev {
                // Closing the HUD must not quit the menu-bar app.
                tauri::RunEvent::ExitRequested { code: None, api, .. } => {
                    api.prevent_exit();
                }
                tauri::RunEvent::Exit => {
                    if let Some(capture) = app.try_state::<os::live_capture::LiveCaptureService>() {
                        capture.shutdown();
                    }
                    os::pointer_guard::shutdown();
                    os::overlay::clear_overlay(app);
                    if let Some(audio) = app.try_state::<audio::RuntimeAudio>() {
                        audio.shutdown();
                    }
                    audio::qwen_tts::shutdown_all_sync();
                }
                _ => {}
            }
        });
}
