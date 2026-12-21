// Chief's non-activating Tauri HUD and local CLI.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod audio;
mod brain;
mod config;
#[cfg(test)]
#[path = "../tests/golden_replay.rs"]
mod golden_replay;
mod hud;
mod memory;
mod models;
mod onboarding;
mod os;
mod privacy;
mod redact;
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
fn hud_resize(app: AppHandle, height: f64, expanded: bool) -> Option<f64> {
    let st = app.state::<AppState>();
    let h = &st.config.hud;
    let w = hud::hud(&app)?;
    hud::place(&w, hud::window_width(expanded, h.width), height, h.margin_top)
}

#[tauri::command]
fn hud_copy(text: String) -> Result<(), String> {
    arboard::Clipboard::new()
        .and_then(|mut clipboard| clipboard.set_text(text))
        .map_err(|error| error.to_string())
}

#[tauri::command]
fn hud_caption(visible: bool) {
    hud::set_caption_visible(visible);
}

#[tauri::command]
fn hud_menu(app: AppHandle, window: tauri::WebviewWindow) -> Result<(), String> {
    use tauri::menu::{Menu, MenuItem, PredefinedMenuItem};
    let build = || -> tauri::Result<Menu<tauri::Wry>> {
        let mic = if app.state::<AppState>().mic_enabled() { "Mute Mic" } else { "Unmute Mic" };
        Menu::with_items(
            &app,
            &[
                &MenuItem::with_id(&app, "pill.input", "Type a Question", true, Some("Alt+Shift+Space"))?,
                &MenuItem::with_id(&app, "pill.mic", mic, true, None::<&str>)?,
                &PredefinedMenuItem::separator(&app)?,
                &MenuItem::with_id(&app, "pill.settings", "Settings...", true, Some("CmdOrCtrl+,"))?,
                &MenuItem::with_id(&app, "pill.hide", "Hide HUD", true, None::<&str>)?,
            ],
        )
    };
    let menu = build().map_err(|e| e.to_string())?;
    window.popup_menu(&menu).map_err(|e| e.to_string())
}

fn on_pill_menu(app: &AppHandle, id: &str) {
    match id {
        "pill.input" => toggle_text_input(app),
        "pill.mic" => toggle_mic(app),
        "pill.settings" => {
            if let Err(error) = settings::open(app) {
                tracing::warn!(%error, "Cannot open Chief Settings");
            }
        }
        "pill.hide" => hud_hide(app.clone()),
        _ => {}
    }
}

/// Card button clicks. Confirm buttons go through the same `Confirmations`
/// path voice "yes"/"да" will use.
#[tauri::command]
fn card_action(app: AppHandle, card_id: String, action_id: String) {
    tracing::info!(%card_id, %action_id, "card action");
    match action_id.as_str() {
        CONFIRM_YES | CONFIRM_NO => {
            let approved = action_id == CONFIRM_YES;
            if approved {
                // Immediately reset pointer_guard deltas/tripped state and arm the post-approval
                // grace window so clicking Approve on Chief's card never trips `user_pointer`.
                os::pointer_guard::note_user_approval();
            }
            if let Some(audio) = app.try_state::<audio::RuntimeAudio>() {
                audio.stop_confirm_listen(card_id.clone());
            }
            if !app.state::<Confirmations>().resolve(&card_id, approved) {
                tracing::debug!("confirm card {card_id} had no pending request");
            }
            os::confirm_panel::hide_confirm(&app);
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
    if app.state::<Confirmations>().resolve(&card_id, false) {
        os::confirm_panel::hide_confirm(&app);
    }
}

#[tauri::command]
fn stop(app: AppHandle) {
    keyboard_interrupt(&app);
}

#[tauri::command]
fn hud_interrupt(app: AppHandle) {
    keyboard_interrupt(&app);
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
    match mic_click_action(phase) {
        MicClick::BargeIn => {
            if !app.state::<AppState>().mic_enabled() {
                toggle_mic(&app);
            }
            if let Some(audio) = app.try_state::<audio::RuntimeAudio>() {
                audio.barge_in_listen();
            }
        }
        MicClick::EndCapture => {
            if let Some(audio) = app.try_state::<audio::RuntimeAudio>() {
                audio.end_capture();
            }
        }
        MicClick::ToggleMute => toggle_mic(&app),
    }
}

#[derive(Debug, PartialEq, Eq)]
enum MicClick {
    BargeIn,
    EndCapture,
    ToggleMute,
}

/// A click while Chief listens ends that window; it never mutes the mic (a muted Chief
/// hears nothing, not even its wake word, and writes nothing to the log).
fn mic_click_action(phase: Phase) -> MicClick {
    match phase {
        Phase::Thinking | Phase::Acting | Phase::Speaking => MicClick::BargeIn,
        Phase::Listening => MicClick::EndCapture,
        Phase::Idle => MicClick::ToggleMute,
    }
}

#[tauri::command]
fn hud_toggle_always_on(app: AppHandle) {
    let phase = app.state::<AppState>().phase();
    match mic_click_action(phase) {
        MicClick::BargeIn => {
            if !app.state::<AppState>().mic_enabled() {
                toggle_mic(&app);
            }
            if let Some(audio) = app.try_state::<audio::RuntimeAudio>() {
                audio.barge_in_listen();
            }
        }
        MicClick::EndCapture => {
            if let Some(audio) = app.try_state::<audio::RuntimeAudio>() {
                audio.end_capture();
            }
        }
        MicClick::ToggleMute => {
            if let Some(audio) = app.try_state::<audio::RuntimeAudio>() {
                audio.toggle_always_on(&app);
            }
        }
    }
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
fn open_settings(app: AppHandle) -> Result<(), String> {
    crate::settings::open(&app).map(|_| ()).map_err(|error| error.to_string())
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
fn overlay_ready(app: AppHandle) {
    os::overlay::mark_overlay_ready(&app);
}

#[tauri::command]
fn confirm_ready(app: AppHandle) {
    os::confirm_panel::mark_ready(&app);
}

#[tauri::command]
fn confirm_resize(app: AppHandle, height: f64) {
    os::confirm_panel::resize_confirm(&app, height);
}

/// Initial snapshot so a reloaded webview renders correct header state.
#[tauri::command]
fn hud_ready(app: AppHandle) {
    let st = app.state::<AppState>();
    hud::emit_state(&app, st.phase());
            hud::emit(&app, ChiefEvent::Mic { enabled: st.mic_enabled() });
    let always_on_state = audio::always_on::shared_runtime()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .state;
    hud::emit(
        &app,
        ChiefEvent::AlwaysOn {
            state: always_on_state.ui_state(),
            reason: (always_on_state.paused_reason() != "none").then(|| always_on_state.paused_reason()),
        },
    );
    hud::emit(&app, ChiefEvent::Spend { today_cents: st.spend_today_cents() });
}

// ---------------------------------------------------------------- actions (shared by ui / tray / shortcuts)

pub fn interrupt_turn(app: &AppHandle, reason: &str) -> u64 {
    let generation = app.state::<AppState>().interrupt_turn(reason);
    brain::steer::clear_steer_waiter();
    for id in app.state::<Confirmations>().reject_all() {
        if let Some(audio) = app.try_state::<audio::RuntimeAudio>() {
            audio.stop_confirm_listen(id.clone());
        }
        os::confirm_panel::hide_confirm(app);
        hud::emit(app, ChiefEvent::DismissCard { id });
    }
    hud::emit(app, ChiefEvent::FollowUp { active: false });
    hud::emit_state(app, Phase::Idle);
    tray::refresh(app);
    generation
}

pub fn kill_switch(app: &AppHandle) -> u64 {
    if let Some(audio) = app.try_state::<audio::RuntimeAudio>() {
        audio.halt_playback();
    }
    let generation = app.state::<AppState>().cancel_all();
    brain::steer::clear_steer_waiter();
    brain::steer::clear_partial_fast_path_state();
    for id in app.state::<Confirmations>().reject_all() {
        if let Some(audio) = app.try_state::<audio::RuntimeAudio>() {
            audio.stop_confirm_listen(id.clone());
        }
        os::confirm_panel::hide_confirm(app);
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
    os::confirm_panel::hide_confirm(app);
    os::overlay::clear_overlay(app);
    hud::emit(app, ChiefEvent::FollowUp { active: false });
    hud::emit_state(app, Phase::Idle);
    tray::refresh(app);
    generation
}

pub const INTERRUPT_LABEL: &str = "Остановлено.";

const SESSION_LOSS_NOTIFICATIONS: [&str; 3] = [
    "com.apple.screenIsLocked",
    "NSWorkspaceWillSleepNotification",
    "NSWorkspaceSessionDidResignActiveNotification",
];

fn on_session_notification(name: &str, stop: impl FnOnce()) -> bool {
    let lost = SESSION_LOSS_NOTIFICATIONS.contains(&name);
    if lost {
        tracing::info!(notification = name, "Screen locked, sleeping or switched user: stopping Chief");
        stop();
    }
    lost
}

#[cfg(target_os = "macos")]
fn watch_session_loss(app: &AppHandle) {
    use block2::RcBlock;
    use objc2::{class, msg_send, runtime::AnyObject};
    use objc2_foundation::NSString;
    use std::ptr::NonNull;
    objc2::rc::autoreleasepool(|_| unsafe {
        let workspace: *mut AnyObject = msg_send![class!(NSWorkspace), sharedWorkspace];
        let workspace_center: *mut AnyObject = msg_send![workspace, notificationCenter];
        let distributed_center: *mut AnyObject =
            msg_send![class!(NSDistributedNotificationCenter), defaultCenter];
        for (index, name) in SESSION_LOSS_NOTIFICATIONS.into_iter().enumerate() {
            let center = if index == 0 { distributed_center } else { workspace_center };
            if center.is_null() {
                continue;
            }
            let handle = app.clone();
            let block = RcBlock::new(move |_note: NonNull<AnyObject>| {
                on_session_notification(name, || {
                    kill_switch(&handle);
                });
            });
            let ns_name = NSString::from_str(name);
            let _observer: *mut AnyObject = msg_send![
                center,
                addObserverForName: &*ns_name,
                object: std::ptr::null::<AnyObject>(),
                queue: std::ptr::null::<AnyObject>(),
                usingBlock: &*block,
            ];
        }
    });
}

#[cfg(not(target_os = "macos"))]
fn watch_session_loss(_app: &AppHandle) {}

pub fn keyboard_interrupt(app: &AppHandle) -> u64 {
    let started = std::time::Instant::now();
    let generation = kill_switch(app);
    hud::emit(app, ChiefEvent::Progress { text: INTERRUPT_LABEL.into() });
    tracing::info!(
        elapsed_us = started.elapsed().as_micros(),
        "Keyboard interrupt triggered"
    );
    generation
}

pub fn open_text_input(app: &AppHandle) {
    app.state::<TextInputState>().0.store(true, Ordering::Release);
    // Pre-warm HTTP/2 TLS connection pool while the user types in the HUD.
    if let Some(brain) = app.try_state::<brain::Brain>() {
        brain.warm_connection();
    }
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
    let width = hud::window_width(false, cfg.hud.width);
    let w = WebviewWindowBuilder::new(app, hud::HUD_LABEL, WebviewUrl::App("index.html".into()))
        .title("Chief")
        .inner_size(width, hud::COMPACT_HEIGHT)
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
    hud::place(&w, width, hud::COMPACT_HEIGHT, cfg.hud.margin_top);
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
    let interrupt = parse(&cfg.shortcuts.interrupt);
    let debug = parse(&cfg.shortcuts.debug_cards);
    let all: Vec<Shortcut> = [kill, interrupt, debug].into_iter().flatten().collect();

    let builder = tauri_plugin_global_shortcut::Builder::new().with_handler(move |app, sc, ev| {
        if ev.state() != ShortcutState::Pressed {
            return;
        }
        if Some(*sc) == kill || Some(*sc) == interrupt {
            keyboard_interrupt(app);
        } else if Some(*sc) == debug {
            push_samples(app);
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

const MAX_CHIEF_LOG_BYTES: u64 = 5 * 1024 * 1024;

/// Size-capped rolling log sink (`chief.log` + `chief.log.1`, bounded to `<= 2 × max_bytes`)
/// teeing tracing output to both `stdout` (when attached) and `~/.chief/chief.log` so
/// Finder/LaunchServices-launched `Chief.app` instances always preserve structured telemetry.
struct RollingLogFile {
    path: std::path::PathBuf,
    backup_path: std::path::PathBuf,
    max_bytes: u64,
    current_bytes: u64,
    file: Option<std::fs::File>,
}

impl RollingLogFile {
    fn open(path: std::path::PathBuf, max_bytes: u64) -> Self {
        let backup_path = path.with_extension("log.1");
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let mut s = Self {
            path,
            backup_path,
            max_bytes: max_bytes.max(1024),
            current_bytes: 0,
            file: None,
        };
        s.open_current();
        s
    }

    fn open_current(&mut self) {
        let mut opts = std::fs::OpenOptions::new();
        opts.create(true).append(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        if let Ok(f) = opts.open(&self.path) {
            self.current_bytes = f.metadata().map(|m| m.len()).unwrap_or(0);
            self.file = Some(f);
        }
    }

    fn write_bytes(&mut self, buf: &[u8]) {
        if self.current_bytes.saturating_add(buf.len() as u64) > self.max_bytes {
            self.rotate();
        }
        if self.file.is_none() {
            self.open_current();
        }
        if let Some(ref mut f) = self.file {
            use std::io::Write;
            if f.write_all(buf).is_ok() {
                self.current_bytes = self.current_bytes.saturating_add(buf.len() as u64);
            }
        }
    }

    fn rotate(&mut self) {
        self.file = None;
        let _ = std::fs::remove_file(&self.backup_path);
        let _ = std::fs::rename(&self.path, &self.backup_path);
        self.current_bytes = 0;
        self.open_current();
    }
}

fn redacted_log_bytes(buf: &[u8]) -> std::borrow::Cow<'_, [u8]> {
    match std::str::from_utf8(buf).map(redact::redact) {
        Ok(std::borrow::Cow::Owned(clean)) => std::borrow::Cow::Owned(clean.into_bytes()),
        _ => std::borrow::Cow::Borrowed(buf),
    }
}

#[derive(Clone)]
struct TeeLogMakeWriter {
    sink: std::sync::Arc<std::sync::Mutex<RollingLogFile>>,
}

struct TeeLogGuard {
    sink: std::sync::Arc<std::sync::Mutex<RollingLogFile>>,
}

impl std::io::Write for TeeLogGuard {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let clean = redacted_log_bytes(buf);
        let _ = std::io::stdout().write_all(&clean);
        if let Ok(mut guard) = self.sink.lock() {
            guard.write_bytes(&clean);
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        let _ = std::io::stdout().flush();
        Ok(())
    }
}

impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for TeeLogMakeWriter {
    type Writer = TeeLogGuard;

    fn make_writer(&'a self) -> Self::Writer {
        TeeLogGuard {
            sink: self.sink.clone(),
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
    let log_path = Config::chief_dir().join("chief.log");
    let tee_writer = TeeLogMakeWriter {
        sink: std::sync::Arc::new(std::sync::Mutex::new(RollingLogFile::open(
            log_path,
            MAX_CHIEF_LOG_BYTES,
        ))),
    };
    tracing_subscriber::fmt()
        .with_ansi(false)
        .with_writer(tee_writer)
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "chief=info,warn".into()),
        )
        .init();

    let cfg = Config::load();
    let whisper_path = cfg
        .audio
        .whisper_model_path
        .clone()
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| Config::chief_dir().join("models").join(models::WHISPER));
    let whisper_present = whisper_path.is_file();
    tracing::info!(
        asr_backend = if cfg.audio.asr_backend == "sherpa-onnx" { "sherpa-onnx" } else if whisper_present { "whisper" } else { "sherpa-onnx" },
        whisper_model = %whisper_path.display(),
        whisper_present,
        voice_processing = cfg.audio.voice_processing,
        voice_replies = cfg.tts.voice_replies,
        initial_prompt_chars = cfg.audio.initial_prompt.chars().count(),
        hangover_ms = cfg.audio.min_silence_duration_ms,
        "Voice ASR backend status"
    );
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
        .manage(audio::model_manager::WhisperModelManager::default())
        .manage(onboarding::OnboardingDownloads::default())
        .manage(Confirmations::default())
        .manage(CardActions::default())
        .manage(region::RegionStore::default())
        .manage(TextInputState::default())
        .manage(tools::screen_index::ScreenIndexStore::default())
        .on_menu_event(|app, event| on_pill_menu(app, event.id().as_ref()))
        .invoke_handler(tauri::generate_handler![
            hud_resize,
            hud_caption,
            hud_copy,
            hud_menu,
            card_action,
            card_dismissed,
            stop,
            hud_interrupt,
            mic_toggle,
            hud_toggle_always_on,
            overlay_ready,
            confirm_ready,
            confirm_resize,
            hud_hide,
            open_settings,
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
            settings::settings_save_asr,
            settings::settings_save_microphone,
            settings::settings_save_tts,
            settings::settings_test_tts,
            settings::settings_whisper_status,
            settings::settings_download_whisper,
            settings::settings_cancel_whisper,
            settings::settings_remove_whisper,
            settings::settings_mic_meter_start,
            settings::settings_mic_meter_stop,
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
            if let Err(error) = os::confirm_panel::create_confirm_window(app.handle()) {
                tracing::warn!(%error, "Near-cursor confirmation popover window unavailable");
            }
            let esc_handle = app.handle().clone();
            os::pointer_guard::set_double_esc_handler(move || {
                tracing::info!("Global double-Esc kill switch triggered");
                keyboard_interrupt(&esc_handle);
            });
            let interrupt_handle = app.handle().clone();
            os::pointer_guard::set_esc_interrupt_handler(move || {
                let phase = interrupt_handle.state::<AppState>().phase();
                let confirmation = interrupt_handle
                    .state::<Confirmations>()
                    .latest_id()
                    .is_some();
                if phase != Phase::Idle
                    || (confirmation
                        && (hud_visible(&interrupt_handle) || os::confirm_panel::is_visible()))
                {
                    tracing::info!("Esc interrupt triggered");
                    keyboard_interrupt(&interrupt_handle);
                } else if hud::caption_visible() || os::overlay::reply_visible() {
                    hud::emit(&interrupt_handle, ChiefEvent::DismissCaption);
                }
            });
            os::pointer_guard::start_esc_monitor();
            watch_session_loss(app.handle());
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
                    os::pointer_guard::shutdown();
                    os::confirm_panel::hide_confirm(app);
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

#[cfg(test)]
mod log_tests {
    use super::*;

    #[test]
    fn a_mic_click_while_listening_ends_the_window_and_never_mutes() {
        assert_eq!(mic_click_action(Phase::Listening), MicClick::EndCapture);
        for phase in [Phase::Thinking, Phase::Acting, Phase::Speaking] {
            assert_eq!(mic_click_action(phase), MicClick::BargeIn, "{phase:?}");
        }
        assert_eq!(mic_click_action(Phase::Idle), MicClick::ToggleMute);
    }

    #[test]
    fn lock_sleep_and_user_switch_fire_the_kill_switch_once_each() {
        let mut stops = 0;
        for name in SESSION_LOSS_NOTIFICATIONS {
            assert!(on_session_notification(name, || stops += 1));
        }
        assert_eq!(stops, 3);
        assert!(!on_session_notification("com.apple.screenIsUnlocked", || stops += 1));
        assert!(!on_session_notification("NSWorkspaceDidWakeNotification", || stops += 1));
        assert_eq!(stops, 3);
    }

    #[test]
    fn log_lines_never_carry_raw_secrets() {
        let line = b"INFO tool ok token=ghp_0123456789abcdefABCDEF0123456789wxyz card 5555555555554444\n";
        let clean = redacted_log_bytes(line);
        let text = std::str::from_utf8(&clean).unwrap();
        assert!(!text.contains("ghp_0123") && !text.contains("5555555555554444"));
        assert!(text.contains(redact::API_KEY) && text.contains(redact::CARD));
        let plain = b"INFO Chief tool failed reason=timeout\n";
        assert!(matches!(redacted_log_bytes(plain), std::borrow::Cow::Borrowed(_)));
    }

    #[test]
    fn rolling_log_rotates_at_cap_and_bounds_to_two_files() {
        let dir = std::env::temp_dir().join(format!("chief-log-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let log_path = dir.join("chief.log");
        let backup_path = dir.join("chief.log.1");

        let mut sink = RollingLogFile::open(log_path.clone(), 1024);
        let chunk = vec![b'A'; 600];
        sink.write_bytes(&chunk);
        assert!(log_path.is_file());
        assert!(!backup_path.exists());

        // Second 600-byte write exceeds 1024 cap -> rotates chief.log to chief.log.1!
        sink.write_bytes(&chunk);
        assert!(backup_path.is_file());
        assert_eq!(std::fs::metadata(&backup_path).unwrap().len(), 600);
        assert_eq!(std::fs::metadata(&log_path).unwrap().len(), 600);

        // Third 600-byte write rotates again, replacing old chief.log.1 so max 2 files exist.
        let chunk_b = vec![b'B'; 700];
        sink.write_bytes(&chunk_b);
        assert_eq!(std::fs::metadata(&backup_path).unwrap().len(), 600);
        assert_eq!(std::fs::metadata(&log_path).unwrap().len(), 700);

        let entries = std::fs::read_dir(&dir).unwrap().count();
        assert_eq!(entries, 2, "rolling log must stay bounded to chief.log + chief.log.1");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
