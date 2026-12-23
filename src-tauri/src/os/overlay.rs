//! Non-activating, click-through transparent Tauri overlay window for pixel-exact
//! visual highlights and callouts on macOS (never steals keyboard focus).

use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};
use tauri::{AppHandle, Emitter, Manager, Runtime, WebviewUrl, WebviewWindow, WebviewWindowBuilder};

use crate::os::coords::{
    DisplayGeometry, DisplayLocalRect, LogicalPoint, LogicalRect,
};

pub const OVERLAY_LABEL: &str = "overlay";
pub const OVERLAY_EVENT: &str = "chief:overlay";
pub const DEFAULT_OVERLAY_TTL_MS: u64 = 6000;
pub const MIN_OVERLAY_TTL_MS: u64 = 1200;
pub const MAX_OVERLAY_TTL_MS: u64 = 30_000;

static NEXT_ANNOTATION_ID: AtomicU64 = AtomicU64::new(1);

/// Snapshot of the single currently active highlight target (used by `"жми туда"` / `"click it"`
/// partial-STT reflex when exactly one highlight is visible on screen).
#[derive(Clone, Debug, PartialEq)]
pub struct ActiveHighlightTarget {
    pub id: String,
    pub rect: LogicalRect,
    pub label: Option<String>,
    pub expires_at: Instant,
}

#[derive(Default)]
struct OverlayRuntimeState {
    ready: AtomicBool,
    reply_visible: AtomicBool,
    cursor_visible: AtomicBool,
    pending: Mutex<Vec<OverlayCommand>>,
    active_highlights: Mutex<Vec<ActiveHighlightTarget>>,
}

pub fn reply_visible() -> bool {
    overlay_state().reply_visible.load(Ordering::Acquire)
}

pub fn reply_fade_ms(text: &str) -> u64 {
    let chars = text.trim().chars().count() as u64;
    (4_500 + chars * 35).clamp(4_500, 12_000)
}

pub fn single_active_highlight() -> Option<ActiveHighlightTarget> {
    let now = Instant::now();
    let mut guard = overlay_state()
        .active_highlights
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    guard.retain(|h| h.expires_at > now);
    if guard.len() == 1 {
        Some(guard[0].clone())
    } else {
        None
    }
}

fn overlay_state() -> &'static OverlayRuntimeState {
    static STATE: OnceLock<OverlayRuntimeState> = OnceLock::new();
    STATE.get_or_init(OverlayRuntimeState::default)
}

/// Called by `ui/overlay.js` right after `listen("chief:overlay")` is registered so any
/// first-call highlight buffered during webview startup renders immediately.
pub fn mark_overlay_ready<R: Runtime>(app: &AppHandle<R>) {
    let state = overlay_state();
    state.ready.store(true, Ordering::Release);
    let queued: Vec<OverlayCommand> = {
        let mut guard = state.pending.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *guard)
    };
    if !queued.is_empty() {
        tracing::info!(
            queued_count = queued.len(),
            "Overlay webview ready — flushing buffered annotations"
        );
        for cmd in queued {
            let _ = app.emit_to(OVERLAY_LABEL, OVERLAY_EVENT, &cmd);
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
pub struct DisplayLocalPoint {
    pub x: f64,
    pub y: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum OverlayCommand {
    Highlight {
        id: String,
        rect: DisplayLocalRect,
        #[serde(skip_serializing_if = "Option::is_none")]
        label: Option<String>,
        color: String,
        ttl_ms: u64,
    },
    Callout {
        id: String,
        rect: DisplayLocalRect,
        text: String,
        color: String,
        ttl_ms: u64,
    },
    ActionPreview {
        id: String,
        /// `"ripple"` (safe 0ms read-nav click), `"reticle"` (mutating click), or `"drag"` (`from -> to`).
        kind: String,
        from: DisplayLocalPoint,
        #[serde(skip_serializing_if = "Option::is_none")]
        to: Option<DisplayLocalPoint>,
        #[serde(skip_serializing_if = "Option::is_none")]
        label: Option<String>,
        color: String,
        ttl_ms: u64,
    },
    /// Moves Chief's virtual agent cursor to `point` (display-local logical pts).
    /// When `pulse` is true, plays a short click pulse (`scale 0.88 -> 1.0` + thin ring).
    CursorMove {
        point: DisplayLocalPoint,
        pulse: bool,
    },
    /// Smoothly fades out Chief's virtual cursor (called on Idle).
    CursorHide,
    /// Streams floating Skydive reply typography directly over the screen (click-through).
    ReplyText {
        delta: String,
        reset: bool,
        #[serde(skip_serializing_if = "Option::is_none")]
        surface: Option<String>,
    },
    /// Gently dims the currently visible reply during a mid-turn tool call or escalation so the
    /// previous text stays readable until the updated reply smoothly replaces it.
    ReplyHold,
    /// Arms smooth auto-fadeout for the floating reply text after the reply finishes.
    ReplyFinish {
        auto_fade_ms: u64,
    },
    /// Immediately clears the floating reply text (on new turn or Esc).
    ReplyClear,
    Clear,
}

#[cfg(target_os = "macos")]
mod macos_panel {
    use super::*;
    use tauri_nspanel::{
        objc2_app_kit::NSWindowStyleMask, tauri_panel, CollectionBehavior, ManagerExt, PanelLevel,
        WebviewWindowExt,
    };

    tauri_panel! {
        panel!(ChiefOverlayPanel {
            config: {
                // Strictly non-activating & click-through: NEVER becomes key or main window.
                can_become_key_window: false,
                can_become_main_window: false,
                is_floating_panel: true,
                hides_on_deactivate: false
            }
        })
    }

    pub fn configure<R: Runtime>(window: &WebviewWindow<R>) -> Result<()> {
        let panel = window.to_panel::<ChiefOverlayPanel<R>>()?;
        // Status window level ensures highlights float cleanly above browsers & fullscreen apps
        // while staying strictly non-activating and click-through.
        panel.set_level(PanelLevel::Status.value());
        panel.set_collection_behavior(
            CollectionBehavior::new()
                .can_join_all_spaces()
                .full_screen_auxiliary()
                .stationary()
                .ignores_cycle()
                .into(),
        );
        panel
            .add_style_mask(NSWindowStyleMask::NonactivatingPanel)
            .map_err(|e| anyhow::anyhow!("overlay style mask: {e}"))?;
        panel.set_has_shadow(false);
        panel.set_hides_on_deactivate(false);
        panel.set_works_when_modal(true);

        // Enforce complete click-through at both Tauri and native NSWindow layers.
        let _ = window.set_ignore_cursor_events(true);
        if let Ok(ns_win) = window.ns_window() {
            let obj = ns_win as *mut AnyObject;
            if !obj.is_null() {
                unsafe {
                    let _: () = msg_send![obj, setIgnoresMouseEvents: Bool::YES];
                    let _: () = msg_send![obj, setOpaque: Bool::NO];
                    let _: () = msg_send![obj, setSharingType: crate::os::NS_WINDOW_SHARING_NONE];
                }
            }
        }
        Ok(())
    }

    pub fn align_and_show<R: Runtime>(window: &WebviewWindow<R>, display: &DisplayGeometry) -> bool {
        let ns_frame = display.ns_frame();
        if let Ok(ns_win) = window.ns_window() {
            let obj = ns_win as *mut AnyObject;
            if !obj.is_null() {
                let frame = NSRect::new(
                    NSPoint::new(ns_frame.x, ns_frame.y),
                    NSSize::new(ns_frame.width, ns_frame.height),
                );
                unsafe {
                    let _: () = msg_send![obj, setFrame: frame, display: Bool::YES];
                    let _: () = msg_send![obj, setIgnoresMouseEvents: Bool::YES];
                }
            }
        }
        if let Ok(panel) = window.app_handle().get_webview_panel(window.label()) {
            panel.set_level(PanelLevel::Status.value());
            panel.order_front_regardless();
            return panel.is_visible();
        }
        window.is_visible().unwrap_or(false)
    }

    pub fn hide<R: Runtime>(window: &WebviewWindow<R>) {
        if let Ok(panel) = window.app_handle().get_webview_panel(window.label()) {
            panel.hide();
        } else {
            let _ = window.hide();
        }
    }
}

/// Creates the dedicated transparent, borderless, non-activating click-through overlay window.
pub fn create_overlay_window<R: Runtime>(app: &AppHandle<R>) -> Result<()> {
    if app.get_webview_window(OVERLAY_LABEL).is_some() {
        return Ok(());
    }
    let primary = crate::os::coords::primary_display();
    let window = WebviewWindowBuilder::new(
        app,
        OVERLAY_LABEL,
        WebviewUrl::App("overlay.html".into()),
    )
    .title("Chief Overlay")
    .inner_size(primary.bounds.width, primary.bounds.height)
    .position(primary.bounds.x, primary.bounds.y)
    .decorations(false)
    .transparent(true)
    .shadow(false)
    .resizable(false)
    .always_on_top(true)
    .skip_taskbar(true)
    .visible_on_all_workspaces(true)
    .focused(false)
    .visible(false)
    .build()?;

    #[cfg(target_os = "macos")]
    macos_panel::configure(&window)?;
    #[cfg(not(target_os = "macos"))]
    {
        let _ = window.set_ignore_cursor_events(true);
    }
    Ok(())
}

pub fn sanitize_overlay_color(raw: Option<&str>) -> String {
    match raw.map(str::trim).unwrap_or("cyan").to_ascii_lowercase().as_str() {
        "amber" | "orange" | "yellow" | "warn" => "#F59E0B".into(),
        "red" | "error" | "danger" => "#EF4444".into(),
        "green" | "emerald" | "success" => "#10B981".into(),
        "violet" | "purple" => "#8B5CF6".into(),
        "blue" | "indigo" => "#3B82F6".into(),
        hex if hex.starts_with('#')
            && (hex.len() == 4 || hex.len() == 7)
            && hex[1..].bytes().all(|b| b.is_ascii_hexdigit()) =>
        {
            hex.to_owned()
        }
        _ => "#38BDF8".into(),
    }
}

pub fn clamp_ttl_ms(raw: Option<u64>) -> u64 {
    raw.unwrap_or(DEFAULT_OVERLAY_TTL_MS)
        .clamp(MIN_OVERLAY_TTL_MS, MAX_OVERLAY_TTL_MS)
}

/// Shows a pixel-exact click-through highlight box + optional pill label on the target display
/// without stealing keyboard focus.
pub fn show_highlight<R: Runtime>(
    app: &AppHandle<R>,
    rect: LogicalRect,
    display: DisplayGeometry,
    label: Option<String>,
    color: Option<&str>,
    ttl_ms: Option<u64>,
) -> Result<String> {
    let local = rect.to_display_local(&display);
    let id = format!("hl-{}", NEXT_ANNOTATION_ID.fetch_add(1, Ordering::Relaxed));
    let ttl = clamp_ttl_ms(ttl_ms);
    let clean_label = label.map(|s| s.trim().to_owned()).filter(|s| !s.is_empty());
    let cmd = OverlayCommand::Highlight {
        id: id.clone(),
        rect: local,
        label: clean_label.clone(),
        color: sanitize_overlay_color(color),
        ttl_ms: ttl,
    };
    {
        let now = Instant::now();
        let mut guard = overlay_state()
            .active_highlights
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        guard.retain(|h| h.expires_at > now && h.id != id);
        guard.push(ActiveHighlightTarget {
            id: id.clone(),
            rect,
            label: clean_label,
            expires_at: now + Duration::from_millis(ttl),
        });
    }
    dispatch_to_overlay(app, display, cmd)?;
    Ok(id)
}

/// Renders a risk-differentiated action preview on `ChiefOverlayPanel`:
/// - `kind = "ripple"`: instant non-blocking click ripple for safe read-nav clicks (0ms delay).
/// - `kind = "reticle"`: clear targeting reticle shown ~200ms prior to a mutating click.
/// - `kind = "drag"`: `from -> to` trajectory line + reticle shown ~200ms prior to a drag.
#[allow(dead_code, clippy::too_many_arguments)]
pub fn show_action_preview<R: Runtime>(
    app: &AppHandle<R>,
    display: DisplayGeometry,
    kind: &str,
    from: LogicalPoint,
    to: Option<LogicalPoint>,
    label: Option<String>,
    color: Option<&str>,
    ttl_ms: u64,
) -> Result<String> {
    let id = format!("pv-{}", NEXT_ANNOTATION_ID.fetch_add(1, Ordering::Relaxed));
    let from_local = DisplayLocalPoint {
        x: from.x - display.bounds.x,
        y: from.y - display.bounds.y,
    };
    let to_local = to.map(|p| DisplayLocalPoint {
        x: p.x - display.bounds.x,
        y: p.y - display.bounds.y,
    });
    let cmd = OverlayCommand::ActionPreview {
        id: id.clone(),
        kind: kind.to_owned(),
        from: from_local,
        to: to_local,
        label: label.map(|s| s.trim().to_owned()).filter(|s| !s.is_empty()),
        color: sanitize_overlay_color(color),
        ttl_ms: ttl_ms.clamp(220, 4000),
    };
    dispatch_to_overlay(app, display, cmd)?;
    Ok(id)
}

/// Shows a directional pointer/callout badge anchored cleanly outside `rect` without covering it.
pub fn show_callout<R: Runtime>(
    app: &AppHandle<R>,
    rect: LogicalRect,
    display: DisplayGeometry,
    text: String,
    color: Option<&str>,
    ttl_ms: Option<u64>,
) -> Result<String> {
    let local = rect.to_display_local(&display);
    let id = format!("co-{}", NEXT_ANNOTATION_ID.fetch_add(1, Ordering::Relaxed));
    let cmd = OverlayCommand::Callout {
        id: id.clone(),
        rect: local,
        text: text.trim().to_owned(),
        color: sanitize_overlay_color(color),
        ttl_ms: clamp_ttl_ms(ttl_ms),
    };
    dispatch_to_overlay(app, display, cmd)?;
    Ok(id)
}

/// Moves Chief's click-through virtual agent cursor to global logical `point` with zero blocking
/// delay. When `pulse` is true, renders a brief click feedback pulse at the hotspot tip.
pub fn show_cursor<R: Runtime>(
    app: &AppHandle<R>,
    point: LogicalPoint,
    pulse: bool,
) -> Result<()> {
    let displays = crate::os::coords::active_displays();
    let display = crate::os::coords::display_for_point(&displays, point)
        .unwrap_or_else(crate::os::coords::primary_display);
    let local = DisplayLocalPoint {
        x: point.x - display.bounds.x,
        y: point.y - display.bounds.y,
    };
    overlay_state().cursor_visible.store(true, Ordering::Release);
    dispatch_to_overlay_nonblocking(
        app,
        display,
        OverlayCommand::CursorMove {
            point: local,
            pulse,
        },
    )
}

/// Smoothly fades out Chief's virtual agent cursor without disturbing floating reply text.
pub fn hide_cursor<R: Runtime>(app: &AppHandle<R>) {
    let state = overlay_state();
    if !state.cursor_visible.swap(false, Ordering::AcqRel) {
        return;
    }
    let _ = app.emit_to(OVERLAY_LABEL, OVERLAY_EVENT, &OverlayCommand::CursorHide);
}

/// Samples the upper-center band of `frame` (where the floating reply sits: `x: 24%..76%`,
/// `y: 60..170 pt`) and returns `"light"` when the underlying screen is bright (`luma >= 0.56`),
/// or `"dark"` otherwise, so the SkyDive reply capsule always renders with clean contrast even
/// when a light app/website runs under macOS Dark Mode.
pub fn sample_reply_surface(frame: &crate::os::live_capture::LiveFrame) -> &'static str {
    let w = frame.width as usize;
    let h = frame.height as usize;
    if w == 0 || h == 0 || frame.bgra.len() < w.saturating_mul(h).saturating_mul(4) {
        return "dark";
    }
    let scale_y = f64::from(frame.height) / frame.display.bounds.height.max(1.0);
    let x0 = ((w as f64) * 0.24).floor() as usize;
    let x1 = ((w as f64) * 0.76).ceil() as usize;
    let y0 = (60.0 * scale_y).floor().clamp(0.0, (h - 1) as f64) as usize;
    let y1 = (170.0 * scale_y).ceil().clamp((y0 + 1) as f64, h as f64) as usize;
    if x1 <= x0 || y1 <= y0 {
        return "dark";
    }
    const COLS: usize = 16;
    const ROWS: usize = 8;
    let mut sum_luma = 0.0f64;
    let mut count = 0usize;
    for r in 0..ROWS {
        let y = (y0 + ((y1 - y0) * (2 * r + 1)) / (2 * ROWS)).min(h - 1);
        let row_off = y * w * 4;
        for c in 0..COLS {
            let x = (x0 + ((x1 - x0) * (2 * c + 1)) / (2 * COLS)).min(w - 1);
            let off = row_off + x * 4;
            let b = f64::from(frame.bgra[off]);
            let g = f64::from(frame.bgra[off + 1]);
            let r_ch = f64::from(frame.bgra[off + 2]);
            sum_luma += (0.2126 * r_ch + 0.7152 * g + 0.0722 * b) / 255.0;
            count += 1;
        }
    }
    if count > 0 && (sum_luma / count as f64) >= 0.56 {
        "light"
    } else {
        "dark"
    }
}

/// Streams a floating Skydive-style reply delta directly onto the active display (click-through).
pub fn stream_reply<R: Runtime>(app: &AppHandle<R>, delta: String, reset: bool) {
    if reset && delta.is_empty() {
        clear_reply(app);
        return;
    }
    let displays = crate::os::coords::active_displays();
    #[cfg(target_os = "macos")]
    let display = crate::os::ax::macos_impl::current_cg_cursor_location()
        .map(|(x, y)| LogicalPoint::new(f64::from(x), f64::from(y)))
        .and_then(|pt| crate::os::coords::display_for_point(&displays, pt))
        .unwrap_or_else(crate::os::coords::primary_display);
    #[cfg(not(target_os = "macos"))]
    let display = displays
        .into_iter()
        .next()
        .unwrap_or_else(crate::os::coords::primary_display);
    let was_visible = overlay_state().reply_visible.swap(true, Ordering::AcqRel);
    let surface = if reset || !was_visible {
        crate::os::live_capture::frame_ring()
            .recent_frame_for_surface(display.display_id, Instant::now())
            .map(|frame| sample_reply_surface(&frame).to_owned())
    } else {
        None
    };
    let _ = dispatch_to_overlay_nonblocking(
        app,
        display,
        OverlayCommand::ReplyText {
            delta,
            reset,
            surface,
        },
    );
}

/// Keeps the currently visible floating reply calmly dimmed while a mid-turn tool or escalation
/// runs, so the user does not lose the previous thought before the updated reply replaces it.
pub fn hold_reply<R: Runtime>(app: &AppHandle<R>) {
    if !overlay_state().reply_visible.load(Ordering::Acquire) {
        return;
    }
    let _ = app.emit_to(OVERLAY_LABEL, OVERLAY_EVENT, &OverlayCommand::ReplyHold);
}

/// Arms smooth auto-fadeout for the currently displayed floating reply overlay.
pub fn finish_reply<R: Runtime>(app: &AppHandle<R>, auto_fade_ms: u64) {
    if !overlay_state().reply_visible.load(Ordering::Acquire) {
        return;
    }
    let _ = app.emit_to(
        OVERLAY_LABEL,
        OVERLAY_EVENT,
        &OverlayCommand::ReplyFinish {
            auto_fade_ms: auto_fade_ms.clamp(2500, 20_000),
        },
    );
}

/// Immediately hides the floating reply overlay (e.g. on Esc or start of a new turn).
pub fn clear_reply<R: Runtime>(app: &AppHandle<R>) {
    overlay_state().reply_visible.store(false, Ordering::Release);
    let _ = app.emit_to(OVERLAY_LABEL, OVERLAY_EVENT, &OverlayCommand::ReplyClear);
}

/// Immediately clears all active overlay annotations, cursor, and reply text and hides the overlay window.
pub fn clear_overlay<R: Runtime>(app: &AppHandle<R>) {
    let state = overlay_state();
    state.reply_visible.store(false, Ordering::Release);
    state.cursor_visible.store(false, Ordering::Release);
    state
        .pending
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clear();
    state
        .active_highlights
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clear();
    let _ = app.emit_to(OVERLAY_LABEL, OVERLAY_EVENT, &OverlayCommand::Clear);
    let handle = app.clone();
    let _ = app.run_on_main_thread(move || {
        if let Some(w) = handle.get_webview_window(OVERLAY_LABEL) {
            #[cfg(target_os = "macos")]
            macos_panel::hide(&w);
            #[cfg(not(target_os = "macos"))]
            let _ = w.hide();
        }
    });
}

/// Non-blocking overlay dispatch for high-frequency streaming tokens and virtual cursor moves
/// so neither LLM token streaming nor `fast_path`/`ui_act` clicks ever block on main-thread UI IPC.
fn dispatch_to_overlay_nonblocking<R: Runtime>(
    app: &AppHandle<R>,
    target_display: DisplayGeometry,
    cmd: OverlayCommand,
) -> Result<()> {
    let handle = app.clone();
    let _ = app.run_on_main_thread(move || {
        if handle.get_webview_window(OVERLAY_LABEL).is_none() {
            if let Err(err) = create_overlay_window(&handle) {
                tracing::warn!(%err, "Failed to lazily create overlay window");
                return;
            }
        }
        if let Some(w) = handle.get_webview_window(OVERLAY_LABEL) {
            #[cfg(target_os = "macos")]
            {
                let _ = macos_panel::align_and_show(&w, &target_display);
            }
            #[cfg(not(target_os = "macos"))]
            {
                let _ = target_display;
                let _ = w.show();
            }
        }
    });
    let state = overlay_state();
    if !state.ready.load(Ordering::Acquire) {
        let mut pending = state.pending.lock().unwrap_or_else(|e| e.into_inner());
        pending.push(cmd.clone());
        if pending.len() > 24 {
            let overflow = pending.len() - 24;
            pending.drain(..overflow);
        }
    }
    app.emit_to(OVERLAY_LABEL, OVERLAY_EVENT, &cmd)?;
    Ok(())
}

fn dispatch_to_overlay<R: Runtime>(
    app: &AppHandle<R>,
    target_display: DisplayGeometry,
    cmd: OverlayCommand,
) -> Result<()> {
    let handle = app.clone();
    let (tx, rx) = std::sync::mpsc::channel::<bool>();
    let _ = app.run_on_main_thread(move || {
        if handle.get_webview_window(OVERLAY_LABEL).is_none() {
            if let Err(err) = create_overlay_window(&handle) {
                tracing::warn!(%err, "Failed to lazily create overlay window");
                let _ = tx.send(false);
                return;
            }
        }
        let visible = if let Some(w) = handle.get_webview_window(OVERLAY_LABEL) {
            #[cfg(target_os = "macos")]
            {
                macos_panel::align_and_show(&w, &target_display)
            }
            #[cfg(not(target_os = "macos"))]
            {
                let _ = target_display;
                let _ = w.show();
                w.is_visible().unwrap_or(false)
            }
        } else {
            false
        };
        let _ = tx.send(visible);
    });
    let panel_visible = rx
        .recv_timeout(Duration::from_millis(350))
        .unwrap_or(false);

    let state = overlay_state();
    let ready = state.ready.load(Ordering::Acquire);
    if !ready {
        let mut pending = state.pending.lock().unwrap_or_else(|e| e.into_inner());
        pending.push(cmd.clone());
        if pending.len() > 8 {
            let overflow = pending.len() - 8;
            pending.drain(..overflow);
        }
    }

    match &cmd {
        OverlayCommand::Highlight {
            id,
            rect,
            label,
            color,
            ttl_ms,
        } => {
            tracing::info!(
                id = %id,
                label = ?label,
                color = %color,
                ttl_ms = *ttl_ms,
                local_x = rect.x.round(),
                local_y = rect.y.round(),
                local_w = rect.width.round(),
                local_h = rect.height.round(),
                display_id = target_display.display_id,
                display_origin_x = target_display.bounds.x,
                display_origin_y = target_display.bounds.y,
                backing_scale = target_display.backing_scale,
                panel_visible,
                overlay_ready = ready,
                "Rendered click-through overlay_highlight"
            );
        }
        OverlayCommand::Callout {
            id,
            rect,
            text,
            color,
            ttl_ms,
        } => {
            tracing::info!(
                id = %id,
                text = %text,
                color = %color,
                ttl_ms = *ttl_ms,
                local_x = rect.x.round(),
                local_y = rect.y.round(),
                local_w = rect.width.round(),
                local_h = rect.height.round(),
                display_id = target_display.display_id,
                display_origin_x = target_display.bounds.x,
                display_origin_y = target_display.bounds.y,
                backing_scale = target_display.backing_scale,
                panel_visible,
                overlay_ready = ready,
                "Rendered click-through overlay_callout"
            );
        }
        OverlayCommand::ActionPreview {
            id,
            kind,
            from,
            to,
            ttl_ms,
            ..
        } => {
            tracing::debug!(
                id = %id,
                kind = %kind,
                from_x = from.x.round(),
                from_y = from.y.round(),
                has_to = to.is_some(),
                ttl_ms = *ttl_ms,
                panel_visible,
                "Dispatched overlay ActionPreview"
            );
        }
        OverlayCommand::CursorMove { .. }
        | OverlayCommand::CursorHide
        | OverlayCommand::ReplyText { .. }
        | OverlayCommand::ReplyHold
        | OverlayCommand::ReplyFinish { .. }
        | OverlayCommand::ReplyClear
        | OverlayCommand::Clear => {}
    }

    app.emit_to(OVERLAY_LABEL, OVERLAY_EVENT, &cmd)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitizes_colors_and_clamps_ttl() {
        assert_eq!(sanitize_overlay_color(None), "#38BDF8");
        assert_eq!(sanitize_overlay_color(Some("amber")), "#F59E0B");
        assert_eq!(sanitize_overlay_color(Some("red")), "#EF4444");
        assert_eq!(sanitize_overlay_color(Some("#22d3ee")), "#22d3ee");
        assert_eq!(sanitize_overlay_color(Some("javascript:alert(1)")), "#38BDF8");

        assert_eq!(clamp_ttl_ms(None), DEFAULT_OVERLAY_TTL_MS);
        assert_eq!(clamp_ttl_ms(Some(100)), MIN_OVERLAY_TTL_MS);
        assert_eq!(clamp_ttl_ms(Some(999_999)), MAX_OVERLAY_TTL_MS);
    }

    #[test]
    fn sample_reply_surface_distinguishes_light_and_dark_upper_center_screens() {
        let display = DisplayGeometry::new(1, LogicalRect::new(0.0, 0.0, 1440.0, 900.0), 1.0, 900.0);
        let solid = |r: u8, g: u8, b: u8| {
            let mut bgra = Vec::with_capacity(1440 * 900 * 4);
            for _ in 0..(1440 * 900) {
                bgra.extend_from_slice(&[b, g, r, 255]);
            }
            crate::os::live_capture::LiveFrame {
                display,
                width: 1440,
                height: 900,
                bgra: std::sync::Arc::new(bgra),
                fingerprint: 1,
            }
        };
        assert_eq!(sample_reply_surface(&solid(250, 251, 253)), "light");
        assert_eq!(sample_reply_surface(&solid(24, 26, 32)), "dark");

        // Dark sidebar on the left (< 24%) with a white web page (like ifirma.pl) in the center -> "light".
        let mut mixed = vec![0u8; 1440 * 900 * 4];
        for y in 0..900 {
            for x in 0..1440 {
                let off = (y * 1440 + x) * 4;
                let (r, g, b) = if x < 280 { (20, 22, 28) } else { (248, 250, 252) };
                mixed[off] = b;
                mixed[off + 1] = g;
                mixed[off + 2] = r;
                mixed[off + 3] = 255;
            }
        }
        let mixed_frame = crate::os::live_capture::LiveFrame {
            display,
            width: 1440,
            height: 900,
            bgra: std::sync::Arc::new(mixed),
            fingerprint: 2,
        };
        assert_eq!(sample_reply_surface(&mixed_frame), "light");
    }
}
