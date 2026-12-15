//! Non-activating, click-through transparent Tauri overlay window for pixel-exact
//! visual highlights and callouts on macOS (never steals keyboard focus).

use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};
use tauri::{AppHandle, Emitter, Manager, Runtime, WebviewUrl, WebviewWindow, WebviewWindowBuilder};

use crate::os::coords::{
    DisplayGeometry, DisplayLocalRect, LogicalPoint, LogicalRect, NormalizedTopLeftRect,
};
use crate::os::pointer_guard::{self, PointerGuardHandle};
use crate::tools::screen_index::ScreenIndex;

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
    pending: Mutex<Vec<OverlayCommand>>,
    active_highlights: Mutex<Vec<ActiveHighlightTarget>>,
    step_coach: Mutex<Option<StepCoachSession>>,
}

/// One step in a self-regrounding interactive `overlay_steps` walkthrough.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct CoachStepSpec {
    pub instruction: String,
    #[serde(default)]
    pub node_id: Option<usize>,
    #[serde(default)]
    pub text_query: Option<String>,
    #[serde(default)]
    pub ax_role: Option<String>,
    #[serde(default)]
    pub rect_norm: Option<NormalizedTopLeftRect>,
    #[serde(skip)]
    pub resolved_rect: Option<LogicalRect>,
}

struct StepCoachSession {
    steps: Vec<CoachStepSpec>,
    current_index: usize,
    display: DisplayGeometry,
    color: String,
    _guard: PointerGuardHandle,
}

/// Forgiving hit test for interactive walkthrough clicks (`14pt` outer padding around the step box).
pub fn step_hit_test(step_rect: LogicalRect, click: LogicalPoint) -> bool {
    let pad = 14.0;
    click.x >= step_rect.x - pad
        && click.x <= step_rect.right() + pad
        && click.y >= step_rect.y - pad
        && click.y <= step_rect.bottom() + pad
}

/// Locally re-grounds a walkthrough step against a freshly captured `ScreenIndex` (0 cloud tokens)
/// preferring semantic `text_query` (+ optional `ax_role`), then `node_id`, then `rect_norm`.
pub fn reground_step_against_index(
    step: &CoachStepSpec,
    index: &ScreenIndex,
) -> Option<LogicalRect> {
    if let Some(q) = step.text_query.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        if let Some(role) = step.ax_role.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            let role_low = role.to_lowercase();
            let q_low = q.to_lowercase();
            if let Some(node) = index.nodes.iter().find(|n| {
                n.role.to_lowercase().contains(&role_low)
                    && n.text.to_lowercase().contains(&q_low)
            }) {
                return Some(node.rect);
            }
        }
        if let Some(node) = index.fuzzy_find_node(q) {
            return Some(node.rect);
        }
    }
    if let Some(id) = step.node_id {
        if let Some(node) = index.node_by_id(id) {
            return Some(node.rect);
        }
    }
    if let Some(norm) = step.rect_norm {
        let base = if index.window_rect.is_valid() {
            index.window_rect
        } else {
            index.display.bounds
        };
        let rect = norm.to_logical_in(base);
        if rect.is_valid() {
            return Some(rect);
        }
    }
    step.resolved_rect
}

fn build_step_pins(
    steps: &[CoachStepSpec],
    current_index: usize,
    display: &DisplayGeometry,
) -> Vec<OverlayStepPin> {
    steps
        .iter()
        .enumerate()
        .filter_map(|(i, s)| {
            let rect = s.resolved_rect?;
            Some(OverlayStepPin {
                index: i,
                rect: rect.to_display_local(display),
                instruction: s.instruction.clone(),
                active: i == current_index,
                completed: i < current_index,
            })
        })
        .collect()
}

/// Starts a self-regrounding interactive `overlay_steps` walkthrough coach:
/// - Draws numbered pins + soft dimmed spotlight around step 1 on `ChiefOverlayPanel`.
/// - Monitors real user left-clicks passively via `pointer_guard` (no Input Monitoring prompt).
/// - When the user clicks the active step's rect, advances immediately (~10ms), waits 150ms for
///   the UI to settle, locally refreshes `ScreenIndex` (0 cloud tokens), semantically re-grounds
///   the next step, and updates the spotlight until all steps finish (or `Esc × 2` clears it).
pub fn start_steps_coach(
    app: &AppHandle,
    mut steps: Vec<CoachStepSpec>,
    initial_index: &ScreenIndex,
    color: Option<&str>,
) -> Result<usize> {
    if steps.is_empty() {
        anyhow::bail!("overlay_steps requires at least one step");
    }
    stop_steps_coach();

    for step in &mut steps {
        step.resolved_rect = reground_step_against_index(step, initial_index);
    }
    let resolved_count = steps.iter().filter(|s| s.resolved_rect.is_some()).count();
    if steps[0].resolved_rect.is_none() {
        anyhow::bail!("Could not resolve screen bounds for step 1 of overlay_steps");
    }

    let display = initial_index.display;
    let accent = sanitize_overlay_color(color);
    let pins = build_step_pins(&steps, 0, &display);
    show_steps_coach(app, display, pins, 0, Some(&accent))?;

    let guard = PointerGuardHandle::acquire(false);
    *overlay_state()
        .step_coach
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = Some(StepCoachSession {
        steps,
        current_index: 0,
        display,
        color: accent,
        _guard: guard,
    });

    let app_for_click = app.clone();
    pointer_guard::set_left_click_handler(Some(Arc::new(move |x, y| {
        let click = LogicalPoint::new(x, y);
        let (advanced_to, display, color, pins_now, done) = {
            let mut slot = overlay_state()
                .step_coach
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let Some(session) = slot.as_mut() else {
                return;
            };
            let Some(cur_rect) = session
                .steps
                .get(session.current_index)
                .and_then(|s| s.resolved_rect)
            else {
                return;
            };
            if !step_hit_test(cur_rect, click) {
                return;
            }
            session.current_index += 1;
            if session.current_index >= session.steps.len() {
                (session.current_index, session.display, session.color.clone(), Vec::new(), true)
            } else {
                let pins = build_step_pins(&session.steps, session.current_index, &session.display);
                (session.current_index, session.display, session.color.clone(), pins, false)
            }
        };

        if done {
            tracing::info!("overlay_steps walkthrough completed by user click — clearing overlay");
            clear_overlay(&app_for_click);
            return;
        }

        // Immediate ~10ms visual advance so the user gets instant feedback.
        if !pins_now.is_empty() {
            let _ = show_steps_coach(&app_for_click, display, pins_now, advanced_to, Some(&color));
        }

        // 150ms UI settle + local zero-token ScreenIndex refresh + semantic re-grounding!
        let app_reground = app_for_click.clone();
        tauri::async_runtime::spawn(async move {
            tokio::time::sleep(Duration::from_millis(150)).await;
            let Ok(staged) = crate::tools::screen_index::prestage_one_shot(&app_reground).await
            else {
                return;
            };
            let fresh_idx = staged.index;
            let next_render = {
                let mut slot = overlay_state()
                    .step_coach
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                let Some(session) = slot.as_mut() else {
                    return;
                };
                if session.current_index != advanced_to {
                    return;
                }
                session.display = fresh_idx.display;
                for s in session.steps.iter_mut().skip(session.current_index) {
                    if let Some(regrounded) = reground_step_against_index(s, &fresh_idx) {
                        s.resolved_rect = Some(regrounded);
                    }
                }
                let pins = build_step_pins(&session.steps, session.current_index, &session.display);
                Some((session.display, pins, session.current_index, session.color.clone()))
            };
            if let Some((disp, pins, cur, col)) = next_render {
                if !pins.is_empty() {
                    let _ = show_steps_coach(&app_reground, disp, pins, cur, Some(&col));
                }
            }
        });
    })));

    Ok(resolved_count)
}

/// Tears down any active `overlay_steps` coach session and removes its passive left-click observer.
pub fn stop_steps_coach() {
    pointer_guard::set_left_click_handler(None);
    *overlay_state()
        .step_coach
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = None;
}

/// Returns the active highlight target ONLY when **exactly one** unexpired highlight is currently
/// visible on screen (preventing ambiguous clicks for `"жми туда"` / `"click it"`).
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
pub struct OverlayStepPin {
    pub index: usize,
    pub rect: DisplayLocalRect,
    pub instruction: String,
    pub active: bool,
    pub completed: bool,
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
    Steps {
        steps: Vec<OverlayStepPin>,
        current_index: usize,
        color: String,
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
#[allow(clippy::too_many_arguments)]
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

/// Renders an interactive multi-step walkthrough with numbered pins and a soft spotlight around
/// the active step (`current_index`).
pub fn show_steps_coach<R: Runtime>(
    app: &AppHandle<R>,
    display: DisplayGeometry,
    pins: Vec<OverlayStepPin>,
    current_index: usize,
    color: Option<&str>,
) -> Result<()> {
    let cmd = OverlayCommand::Steps {
        steps: pins,
        current_index,
        color: sanitize_overlay_color(color),
    };
    dispatch_to_overlay(app, display, cmd)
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

/// Immediately clears all active overlay annotations and hides the overlay window.
pub fn clear_overlay<R: Runtime>(app: &AppHandle<R>) {
    stop_steps_coach();
    overlay_state()
        .pending
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clear();
    overlay_state()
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
        OverlayCommand::Steps {
            steps,
            current_index,
            ..
        } => {
            tracing::info!(
                step_count = steps.len(),
                current_index = *current_index,
                panel_visible,
                "Dispatched overlay_steps coach"
            );
        }
        OverlayCommand::Clear => {}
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
    fn step_coach_hit_test_and_semantic_regrounding_track_shifted_ui() {
        use crate::tools::screen_index::{NodeSource, ScreenDelta, ScreenNode};

        let target_rect = LogicalRect::new(200.0, 120.0, 110.0, 32.0);
        // Inside rect and within 14pt outer padding -> hits!
        assert!(step_hit_test(target_rect, LogicalPoint::new(255.0, 136.0)));
        assert!(step_hit_test(target_rect, LogicalPoint::new(190.0, 115.0)));
        // Far outside -> does not prematurely advance!
        assert!(!step_hit_test(target_rect, LogicalPoint::new(600.0, 500.0)));

        // Semantic re-grounding after UI opens a modal/dropdown at a new location (0 cloud tokens).
        let step = CoachStepSpec {
            instruction: "Click Export PDF".into(),
            node_id: Some(99), // stale old node_id
            text_query: Some("Export PDF".into()),
            ax_role: Some("button".into()),
            rect_norm: None,
            resolved_rect: Some(LogicalRect::new(100.0, 100.0, 80.0, 24.0)),
        };
        let display = DisplayGeometry::new(1, LogicalRect::new(0.0, 0.0, 1512.0, 982.0), 2.0, 982.0);
        let fresh_idx = ScreenIndex {
            captured_at: Instant::now(),
            app_name: "Preview".into(),
            pid: 777,
            window_title: "Export".into(),
            display,
            window_rect: LogicalRect::new(100.0, 80.0, 900.0, 600.0),
            frame_fingerprint: 5,
            nodes: vec![ScreenNode {
                id: 14,
                role: "button".into(),
                text: "Export PDF".into(),
                rect: LogicalRect::new(520.0, 440.0, 120.0, 30.0),
                source: NodeSource::Merged,
            }],
            ax_elapsed_ms: 6,
            ax_timed_out: false,
            ocr_elapsed_ms: 35,
            delta: ScreenDelta::default(),
            cursor: None,
            hovered_node_id: None,
            selected_text: None,
            active_url: None,
            open_windows: Vec::new(),
        };
        let regrounded = reground_step_against_index(&step, &fresh_idx).unwrap();
        assert_eq!(regrounded, LogicalRect::new(520.0, 440.0, 120.0, 30.0));
    }
}
