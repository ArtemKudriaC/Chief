//! Non-activating, click-through transparent Tauri overlay window for pixel-exact
//! visual highlights and callouts on macOS (never steals keyboard focus).

use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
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
pub const ANCHORED_REPLY_MIN_FADE_MS: u64 = 12_000;
pub const ANCHORED_REPLY_MAX_FADE_MS: u64 = 20_000;
pub const MAX_ANCHORED_ANNOTATIONS: usize = 2;
const MAX_CLOSED_ANCHORED_IDS: usize = 64;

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

#[derive(Clone, Debug)]
pub struct AnchoredTargetSpec {
    pub rect: LogicalRect,
    pub display: DisplayGeometry,
    pub color: Option<String>,
    pub owner_pid: Option<i32>,
    pub owner_window_rect: Option<LogicalRect>,
    pub is_system_menu_bar: bool,
    pub force_compact_pointer: bool,
}

#[derive(Clone, Debug)]
struct AnchoredAnnotationMeta {
    id: String,
    display: DisplayGeometry,
    rect: LogicalRect,
    owner_pid: Option<i32>,
    owner_window_rect: Option<LogicalRect>,
    initial_ax_signature: Option<String>,
    is_system_menu_bar: bool,
    expires_at: Option<Instant>,
}

#[derive(Default)]
struct OverlayRuntimeState {
    ready: AtomicBool,
    reply_visible: AtomicBool,
    cursor_visible: AtomicBool,
    cursor_seq: AtomicU64,
    watcher_running: AtomicBool,
    pending: Mutex<Vec<OverlayCommand>>,
    active_highlights: Mutex<Vec<ActiveHighlightTarget>>,
    anchored: Mutex<Vec<AnchoredAnnotationMeta>>,
    closed_anchored_ids: Mutex<VecDeque<String>>,
}

pub fn reply_visible() -> bool {
    overlay_state().reply_visible.load(Ordering::Acquire)
}

pub fn reply_fade_ms(text: &str) -> u64 {
    let chars = text.trim().chars().count() as u64;
    (10_000 + chars * 45).clamp(10_000, 18_000)
}

/// Reading duration for an anchored reply after streaming finishes (12 s short .. 20 s multi-line).
pub fn anchored_reply_fade_ms(text: &str) -> u64 {
    let trimmed = text.trim();
    let chars = trimmed.chars().count() as u64;
    let lines = trimmed.lines().count().saturating_sub(1) as u64;
    (ANCHORED_REPLY_MIN_FADE_MS + chars * 36 + lines * 1_400)
        .clamp(ANCHORED_REPLY_MIN_FADE_MS, ANCHORED_REPLY_MAX_FADE_MS)
}

pub fn same_anchored_target(a: LogicalRect, b: LogicalRect) -> bool {
    if a.iou(b) >= 0.30 {
        return true;
    }
    let ca = a.center();
    let cb = b.center();
    let dist_sq = (ca.x - cb.x).powi(2) + (ca.y - cb.y).powi(2);
    dist_sq <= 28.0 * 28.0 && (a.iou(b) > 0.0 || (a.width - b.width).abs() <= 40.0)
}

fn anchored_style_for(rect: LogicalRect, force_compact: bool) -> &'static str {
    if force_compact || (rect.width <= 180.0 && rect.height <= 48.0) {
        "compact_pointer"
    } else {
        "side_note"
    }
}

fn pointer_edge_for_target(rect: LogicalRect, display: DisplayGeometry) -> LogicalPoint {
    let local = rect.to_display_local(&display);
    let near_right = local.x + local.width > display.bounds.width * 0.72;
    let near_top = local.y <= 46.0;
    if near_top && near_right {
        // Menu-bar clock: hover gently at its lower-left outer edge without covering digits.
        LogicalPoint::new(
            (rect.x - 4.0).max(display.bounds.x + 6.0),
            (rect.y + rect.height + 4.0).min(display.bounds.y + display.bounds.height - 6.0),
        )
    } else if near_right {
        LogicalPoint::new(
            (rect.x - 6.0).max(display.bounds.x + 6.0),
            rect.y + (rect.height * 0.35).min(28.0),
        )
    } else {
        LogicalPoint::new(
            (rect.x + rect.width + 6.0).min(display.bounds.x + display.bounds.width - 6.0),
            rect.y + (rect.height * 0.35).min(28.0),
        )
    }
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
    /// Arms smooth auto-fadeout for the floating reply text after the reply finishes.
    ReplyFinish {
        auto_fade_ms: u64,
    },
    /// Immediately clears the floating reply text (on new turn or Esc).
    ReplyClear,
    /// Starts or updates an element-anchored SkyDive reply bound to a target rect on `display_id`.
    AnchoredReplyStart {
        id: String,
        display_id: u32,
        rect: DisplayLocalRect,
        /// `"compact_pointer"` (small target like menu-bar clock) or `"side_note"` (block/card).
        style: String,
        color: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        surface: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        initial_text: Option<String>,
        streaming: bool,
    },
    /// Streams text updates into an active anchored annotation (drops silently if closed).
    AnchoredReplyDelta {
        id: String,
        delta: String,
        reset: bool,
        streaming: bool,
    },
    /// Signals streaming completion and starts the 12–20 s reading timer before unified fadeout.
    AnchoredReplyFinish {
        id: String,
        auto_fade_ms: u64,
    },
    /// Immediately dismisses one anchored annotation (stale target, evicted, or display lost).
    AnchoredReplyDismiss {
        id: String,
    },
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
#[allow(dead_code)]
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
    show_cursor_on_display(app, display, local, pulse)
}

fn show_cursor_on_display<R: Runtime>(
    app: &AppHandle<R>,
    display: DisplayGeometry,
    local: DisplayLocalPoint,
    pulse: bool,
) -> Result<()> {
    let state = overlay_state();
    state.cursor_visible.store(true, Ordering::Release);
    state.cursor_seq.fetch_add(1, Ordering::AcqRel);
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

/// Samples a display-local region of `frame` and returns `"light"` when mean Rec. 709 luma is
/// `>= 0.56`, or `"dark"` otherwise.
pub fn sample_surface_for_local_rect(
    frame: &crate::os::live_capture::LiveFrame,
    region: DisplayLocalRect,
) -> &'static str {
    let w = frame.width as usize;
    let h = frame.height as usize;
    if w == 0 || h == 0 || frame.bgra.len() < w.saturating_mul(h).saturating_mul(4) {
        return "dark";
    }
    let scale_x = f64::from(frame.width) / frame.display.bounds.width.max(1.0);
    let scale_y = f64::from(frame.height) / frame.display.bounds.height.max(1.0);
    let x0 = (region.x * scale_x).floor().clamp(0.0, (w - 1) as f64) as usize;
    let x1 = ((region.x + region.width) * scale_x)
        .ceil()
        .clamp((x0 + 1) as f64, w as f64) as usize;
    let y0 = (region.y * scale_y).floor().clamp(0.0, (h - 1) as f64) as usize;
    let y1 = ((region.y + region.height) * scale_y)
        .ceil()
        .clamp((y0 + 1) as f64, h as f64) as usize;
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

/// Samples the upper-center band of `frame` (where the unanchored floating reply sits).
pub fn sample_reply_surface(frame: &crate::os::live_capture::LiveFrame) -> &'static str {
    let dw = frame.display.bounds.width.max(1.0);
    let dh = frame.display.bounds.height.max(1.0);
    sample_surface_for_local_rect(
        frame,
        DisplayLocalRect {
            x: dw * 0.24,
            y: 60.0_f64.min(dh * 0.5),
            width: dw * 0.52,
            height: 110.0_f64.min(dh * 0.5),
        },
    )
}

fn sample_anchored_local_surface(
    frame: &crate::os::live_capture::LiveFrame,
    target_local: DisplayLocalRect,
) -> &'static str {
    let dw = frame.display.bounds.width.max(1.0);
    let dh = frame.display.bounds.height.max(1.0);
    // Sample the adjacent area where the caption will land (below-left for top-right menu bar,
    // right side when space allows, otherwise left/below).
    let sample = if target_local.y <= 46.0 && target_local.x + target_local.width > dw * 0.72 {
        DisplayLocalRect {
            x: (target_local.x - 160.0).max(16.0),
            y: (target_local.y + target_local.height + 10.0).min(dh - 60.0),
            width: 220.0,
            height: 76.0,
        }
    } else if dw - (target_local.x + target_local.width) >= 240.0 {
        DisplayLocalRect {
            x: target_local.x + target_local.width + 12.0,
            y: target_local.y.max(38.0),
            width: 240.0,
            height: target_local.height.clamp(70.0, 180.0),
        }
    } else if target_local.x >= 240.0 {
        DisplayLocalRect {
            x: (target_local.x - 252.0).max(12.0),
            y: target_local.y.max(38.0),
            width: 240.0,
            height: target_local.height.clamp(70.0, 180.0),
        }
    } else {
        DisplayLocalRect {
            x: target_local.x.max(12.0),
            y: (target_local.y + target_local.height + 12.0).min((dh - 80.0).max(0.0)),
            width: target_local.width.clamp(160.0, 280.0),
            height: 80.0,
        }
    };
    sample_surface_for_local_rect(frame, sample)
}

fn mark_anchored_closed(state: &OverlayRuntimeState, id: &str) {
    let mut closed = state
        .closed_anchored_ids
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if !closed.iter().any(|existing| existing == id) {
        closed.push_back(id.to_owned());
        while closed.len() > MAX_CLOSED_ANCHORED_IDS {
            closed.pop_front();
        }
    }
    let mut pending = state.pending.lock().unwrap_or_else(|e| e.into_inner());
    pending.retain(|cmd| !command_matches_anchored_id(cmd, id));
}

fn is_anchored_closed(state: &OverlayRuntimeState, id: &str) -> bool {
    state
        .closed_anchored_ids
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .any(|existing| existing == id)
}

fn command_matches_anchored_id(cmd: &OverlayCommand, id: &str) -> bool {
    match cmd {
        OverlayCommand::AnchoredReplyStart { id: cid, .. }
        | OverlayCommand::AnchoredReplyDelta { id: cid, .. }
        | OverlayCommand::AnchoredReplyFinish { id: cid, .. }
        | OverlayCommand::AnchoredReplyDismiss { id: cid } => cid == id,
        _ => false,
    }
}

fn ax_signature_at_point(point: LogicalPoint) -> Option<String> {
    let info = crate::os::ax::ax_element_at_point(point.x, point.y)?;
    let role = info.role.trim();
    let label = if !info.label.trim().is_empty() {
        info.label.trim()
    } else {
        info.value.as_deref().unwrap_or("").trim()
    };
    let clipped: String = label.chars().take(48).collect();
    if role.is_empty() && clipped.is_empty() {
        None
    } else {
        Some(format!("{role}:{clipped}"))
    }
}

fn window_shifted_significantly(before: LogicalRect, now: crate::os::ax::ScreenRect) -> bool {
    (before.x - now.x).abs() > 16.0
        || (before.y - now.y).abs() > 16.0
        || (before.width - now.width).abs() > 24.0
        || (before.height - now.height).abs() > 24.0
}

fn ensure_anchored_watcher<R: Runtime>(app: &AppHandle<R>) {
    let state = overlay_state();
    if state.watcher_running.swap(true, Ordering::AcqRel) {
        return;
    }
    let handle = app.clone();
    tauri::async_runtime::spawn(async move {
        loop {
            tokio::time::sleep(Duration::from_millis(700)).await;
            let snapshot: Vec<AnchoredAnnotationMeta> = {
                let guard = overlay_state()
                    .anchored
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                guard.clone()
            };
            if snapshot.is_empty() {
                overlay_state().watcher_running.store(false, Ordering::Release);
                // Re-check once after clearing flag so a concurrent insert never misses a watcher.
                let still_empty = overlay_state()
                    .anchored
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .is_empty();
                if still_empty {
                    break;
                }
                if overlay_state().watcher_running.swap(true, Ordering::AcqRel) {
                    break;
                }
                continue;
            }
            let now = Instant::now();
            let displays = crate::os::coords::active_displays();
            let front_pid = {
                use crate::os::ax::AppAutomation;
                let own_pid = std::process::id() as i32;
                crate::os::current()
                    .frontmost_app()
                    .map(|(pid, _)| pid)
                    .filter(|pid| *pid != own_pid)
            };
            let mut to_dismiss: Vec<String> = Vec::new();
            for meta in snapshot {
                if meta.expires_at.is_some_and(|exp| now >= exp) {
                    to_dismiss.push(meta.id);
                    continue;
                }
                if !displays.iter().any(|d| d.display_id == meta.display.display_id) {
                    to_dismiss.push(meta.id);
                    continue;
                }
                if meta.is_system_menu_bar {
                    continue;
                }
                if let Some(owner_pid) = meta.owner_pid {
                    if front_pid.is_some_and(|fp| fp != owner_pid) {
                        to_dismiss.push(meta.id);
                        continue;
                    }
                    if let Some(before_win) = meta.owner_window_rect {
                        use crate::os::ax::AppAutomation;
                        match crate::os::current().window_bounds_for_pid(owner_pid) {
                            Some(now_win) if !window_shifted_significantly(before_win, now_win) => {}
                            _ => {
                                to_dismiss.push(meta.id);
                                continue;
                            }
                        }
                    }
                }
                if let Some(ref initial_sig) = meta.initial_ax_signature {
                    let center = meta.rect.center();
                    let moved = tokio::task::spawn_blocking(move || ax_signature_at_point(center))
                        .await
                        .ok()
                        .flatten();
                    if let Some(cur_sig) = moved {
                        if &cur_sig != initial_sig {
                            to_dismiss.push(meta.id);
                        }
                    }
                }
            }
            for id in to_dismiss {
                dismiss_anchored_reply(&handle, &id);
            }
        }
    });
}

/// Starts or updates an element-anchored SkyDive reply bound to `spec.display` for its entire
/// lifetime. Does NOT register in `active_highlights`, glides Chief's virtual cursor visually
/// without a click pulse, and allows up to 2 simultaneous annotations on the same display.
pub fn begin_anchored_reply<R: Runtime>(
    app: &AppHandle<R>,
    spec: AnchoredTargetSpec,
    initial_text: Option<String>,
    streaming: bool,
) -> Result<String> {
    let state = overlay_state();
    let local = spec.rect.to_display_local(&spec.display);
    let style = anchored_style_for(spec.rect, spec.force_compact_pointer).to_owned();
    let color = sanitize_overlay_color(spec.color.as_deref());
    let surface = crate::os::live_capture::frame_ring()
        .recent_frame_for_surface(spec.display.display_id, Instant::now())
        .map(|frame| sample_anchored_local_surface(&frame, local).to_owned());
    let initial_ax_signature = if spec.is_system_menu_bar {
        None
    } else {
        ax_signature_at_point(spec.rect.center())
    };

    let mut evicted_ids: Vec<String> = Vec::new();
    let id = {
        let mut guard = state.anchored.lock().unwrap_or_else(|e| e.into_inner());
        // If switching to another display, dismiss prior display's anchored annotations cleanly.
        let other_display_ids: Vec<String> = guard
            .iter()
            .filter(|a| a.display.display_id != spec.display.display_id)
            .map(|a| a.id.clone())
            .collect();
        if !other_display_ids.is_empty() {
            guard.retain(|a| a.display.display_id == spec.display.display_id);
            evicted_ids.extend(other_display_ids);
        }

        if let Some(existing) = guard
            .iter_mut()
            .find(|a| same_anchored_target(a.rect, spec.rect))
        {
            existing.rect = spec.rect;
            existing.display = spec.display;
            existing.owner_pid = spec.owner_pid;
            existing.owner_window_rect = spec.owner_window_rect;
            existing.initial_ax_signature = initial_ax_signature;
            existing.is_system_menu_bar = spec.is_system_menu_bar;
            existing.expires_at = None;
            existing.id.clone()
        } else {
            while guard.len() >= MAX_ANCHORED_ANNOTATIONS {
                let oldest = guard.remove(0);
                evicted_ids.push(oldest.id);
            }
            let new_id = format!("ar-{}", NEXT_ANNOTATION_ID.fetch_add(1, Ordering::Relaxed));
            guard.push(AnchoredAnnotationMeta {
                id: new_id.clone(),
                display: spec.display,
                rect: spec.rect,
                owner_pid: spec.owner_pid,
                owner_window_rect: spec.owner_window_rect,
                initial_ax_signature,
                is_system_menu_bar: spec.is_system_menu_bar,
                expires_at: None,
            });
            new_id
        }
    };

    for evicted in evicted_ids {
        mark_anchored_closed(state, &evicted);
        let _ = app.emit_to(
            OVERLAY_LABEL,
            OVERLAY_EVENT,
            &OverlayCommand::AnchoredReplyDismiss { id: evicted },
        );
    }

    let edge_pt = pointer_edge_for_target(spec.rect, spec.display);
    let edge_local = DisplayLocalPoint {
        x: edge_pt.x - spec.display.bounds.x,
        y: edge_pt.y - spec.display.bounds.y,
    };
    let _ = show_cursor_on_display(app, spec.display, edge_local, false);
    let seq_snapshot = state.cursor_seq.load(Ordering::Acquire);
    let cursor_app = app.clone();
    tauri::async_runtime::spawn(async move {
        tokio::time::sleep(Duration::from_millis(1600)).await;
        if overlay_state().cursor_seq.load(Ordering::Acquire) == seq_snapshot {
            hide_cursor(&cursor_app);
        }
    });

    dispatch_to_overlay_nonblocking(
        app,
        spec.display,
        OverlayCommand::AnchoredReplyStart {
            id: id.clone(),
            display_id: spec.display.display_id,
            rect: local,
            style,
            color,
            surface,
            initial_text: initial_text
                .map(|t| t.trim().to_owned())
                .filter(|t| !t.is_empty()),
            streaming,
        },
    )?;
    ensure_anchored_watcher(app);
    Ok(id)
}

/// Returns true when a reply delta carries no visible content and should not open or redraw
/// the overlay.
pub fn should_skip_reply_delta(delta: &str, reset: bool, already_visible: bool) -> bool {
    if delta.is_empty() {
        return true;
    }
    if (reset || !already_visible) && delta.trim().is_empty() {
        return true;
    }
    false
}

/// Streams a text delta into an active anchored annotation on its bound display.
/// Silently drops late updates if the annotation has already been closed or dismissed,
/// and never renders empty or whitespace-only fragments.
pub fn stream_anchored_reply<R: Runtime>(
    app: &AppHandle<R>,
    id: &str,
    delta: String,
    reset: bool,
) -> bool {
    if delta.is_empty() || (reset && delta.trim().is_empty()) {
        return false;
    }
    let state = overlay_state();
    if is_anchored_closed(state, id) {
        return false;
    }
    let display = {
        let mut guard = state.anchored.lock().unwrap_or_else(|e| e.into_inner());
        let Some(meta) = guard.iter_mut().find(|a| a.id == id) else {
            return false;
        };
        meta.expires_at = None;
        meta.display
    };
    let _ = dispatch_to_overlay_nonblocking(
        app,
        display,
        OverlayCommand::AnchoredReplyDelta {
            id: id.to_owned(),
            delta,
            reset,
            streaming: true,
        },
    );
    true
}

/// Marks an active anchored annotation as finished streaming and starts its 12–20 s reading timer.
pub fn finish_anchored_reply<R: Runtime>(app: &AppHandle<R>, id: &str, auto_fade_ms: u64) -> bool {
    let state = overlay_state();
    if is_anchored_closed(state, id) {
        return false;
    }
    let fade_ms = auto_fade_ms.clamp(ANCHORED_REPLY_MIN_FADE_MS, ANCHORED_REPLY_MAX_FADE_MS);
    let display = {
        let mut guard = state.anchored.lock().unwrap_or_else(|e| e.into_inner());
        let Some(meta) = guard.iter_mut().find(|a| a.id == id) else {
            return false;
        };
        // Give the WebView typewriter queue up to ~2.5 s to finish revealing graphemes before
        // starting its own 12–20 s reading timer, so the Rust safety watcher never cuts off early.
        meta.expires_at = Some(Instant::now() + Duration::from_millis(fade_ms + 2_500));
        meta.display
    };
    let _ = dispatch_to_overlay_nonblocking(
        app,
        display,
        OverlayCommand::AnchoredReplyFinish {
            id: id.to_owned(),
            auto_fade_ms: fade_ms,
        },
    );
    ensure_anchored_watcher(app);
    true
}

/// Dismisses one anchored annotation and records its ID as closed so late deltas are dropped.
pub fn dismiss_anchored_reply<R: Runtime>(app: &AppHandle<R>, id: &str) {
    let state = overlay_state();
    let removed = {
        let mut guard = state.anchored.lock().unwrap_or_else(|e| e.into_inner());
        let before = guard.len();
        guard.retain(|a| a.id != id);
        guard.len() < before
    };
    mark_anchored_closed(state, id);
    if removed {
        let _ = app.emit_to(
            OVERLAY_LABEL,
            OVERLAY_EVENT,
            &OverlayCommand::AnchoredReplyDismiss { id: id.to_owned() },
        );
    }
}

/// Streams a floating Skydive-style reply delta directly onto the active display (click-through).
pub fn stream_reply<R: Runtime>(app: &AppHandle<R>, delta: String, reset: bool) {
    if reset && delta.trim().is_empty() {
        clear_reply(app);
        return;
    }
    let already_visible = overlay_state().reply_visible.load(Ordering::Acquire);
    if should_skip_reply_delta(&delta, reset, already_visible) {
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
    let anchored_ids: Vec<String> = {
        let mut guard = state.anchored.lock().unwrap_or_else(|e| e.into_inner());
        let ids = guard.iter().map(|a| a.id.clone()).collect();
        guard.clear();
        ids
    };
    for id in anchored_ids {
        mark_anchored_closed(state, &id);
    }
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
        | OverlayCommand::ReplyFinish { .. }
        | OverlayCommand::ReplyClear
        | OverlayCommand::AnchoredReplyStart { .. }
        | OverlayCommand::AnchoredReplyDelta { .. }
        | OverlayCommand::AnchoredReplyFinish { .. }
        | OverlayCommand::AnchoredReplyDismiss { .. }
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

    #[test]
    fn anchored_reply_timing_target_matching_local_surface_and_commands() {
        // Reading timer: 12 s short .. up to 20 s multi-line.
        assert_eq!(anchored_reply_fade_ms("17:40"), 12_180);
        assert_eq!(anchored_reply_fade_ms(""), ANCHORED_REPLY_MIN_FADE_MS);
        assert_eq!(
            anchored_reply_fade_ms(&format!("{}\n{}\n{}", "a".repeat(120), "b".repeat(120), "c".repeat(120))),
            ANCHORED_REPLY_MAX_FADE_MS
        );

        // Same-target detection reuses in-place annotation for overlapping targets and separates distinct ones.
        let clock = LogicalRect::new(1340.0, 4.0, 88.0, 24.0);
        let clock_shifted = LogicalRect::new(1344.0, 4.0, 84.0, 24.0);
        let safari_weather = LogicalRect::new(220.0, 200.0, 320.0, 260.0);
        assert!(same_anchored_target(clock, clock_shifted));
        assert!(!same_anchored_target(clock, safari_weather));

        assert_eq!(anchored_style_for(clock, false), "compact_pointer");
        assert_eq!(anchored_style_for(safari_weather, false), "side_note");

        // Local surface sampling adapts independently to the target's side of the screen.
        let display = DisplayGeometry::new(1, LogicalRect::new(0.0, 0.0, 1440.0, 900.0), 1.0, 900.0);
        let mut split = vec![0u8; 1440 * 900 * 4];
        for y in 0..900 {
            for x in 0..1440 {
                let off = (y * 1440 + x) * 4;
                // Left half dark, right half white
                let v = if x < 720 { 22u8 } else { 248u8 };
                split[off] = v;
                split[off + 1] = v;
                split[off + 2] = v;
                split[off + 3] = 255;
            }
        }
        let split_frame = crate::os::live_capture::LiveFrame {
            display,
            width: 1440,
            height: 900,
            bgra: std::sync::Arc::new(split),
            fingerprint: 9,
        };
        assert_eq!(
            sample_surface_for_local_rect(
                &split_frame,
                DisplayLocalRect { x: 800.0, y: 120.0, width: 220.0, height: 100.0 }
            ),
            "light"
        );
        assert_eq!(
            sample_surface_for_local_rect(
                &split_frame,
                DisplayLocalRect { x: 80.0, y: 120.0, width: 220.0, height: 100.0 }
            ),
            "dark"
        );

        // Pointer hover edge stays outside clock digits and within display bounds.
        let edge = pointer_edge_for_target(clock, display);
        assert!(edge.x < clock.x && edge.y > clock.y + clock.height);
        assert!(display.bounds.contains_point(edge));

        // Anchored commands serialize cleanly with snake_case action tags.
        let start = serde_json::to_value(OverlayCommand::AnchoredReplyStart {
            id: "ar-1".into(),
            display_id: 2,
            rect: clock.to_display_local(&display),
            style: "compact_pointer".into(),
            color: "#38BDF8".into(),
            surface: Some("light".into()),
            initial_text: Some("17:40".into()),
            streaming: false,
        })
        .unwrap();
        assert_eq!(start["action"], "anchored_reply_start");
        assert_eq!(start["display_id"], 2);
        assert_eq!(start["initial_text"], "17:40");
    }

    #[test]
    fn skips_empty_and_whitespace_only_overlay_deltas() {
        assert!(should_skip_reply_delta("", true, false));
        assert!(should_skip_reply_delta("   \n\t ", true, false));
        assert!(should_skip_reply_delta("   ", false, false));
        assert!(!should_skip_reply_delta(" ", false, true));
        assert!(!should_skip_reply_delta("17:40", true, false));
        assert!(!should_skip_reply_delta("Завтра +12", false, false));

        // Floating replies hold for 10-18 s so short answers never disappear prematurely.
        assert_eq!(reply_fade_ms(""), 10_000);
        assert!(reply_fade_ms("Четыре.") >= 10_000);
        assert_eq!(reply_fade_ms(&"a".repeat(500)), 18_000);
    }
}
