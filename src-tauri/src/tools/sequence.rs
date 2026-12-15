//! Batched GUI execution engine (`ui_act_sequence`), 2× Retina `inspect_region`,
//! Pre-Click Drift Guard, Local Effect Guard, `wait_settled` (`< 0.8%` cell-change threshold),
//! Risk-Differentiated Action Preview, and `LastActionJournal` (instant undo via ANSI `Cmd+Z`).

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};
use tauri::AppHandle;

use crate::os::ax::{self, AppAutomation, FocusedElementInfo};
use crate::os::coords::{
    DisplayGeometry, ImageFrameGeometry, ImagePoint, LogicalPoint, LogicalRect,
    NormalizedTopLeftRect,
};
use crate::os::live_capture::{self, LiveFrame};
use crate::os::overlay;
use crate::tools::screen_index::{self, ScreenIndex, ScreenNode, SomTag};
use crate::tools::{ActionClass, Output};

/// Maximum atomic steps allowed in a single `ui_act_sequence` call.
pub const MAX_SEQUENCE_STEPS: usize = 6;
/// Noise threshold for `wait_settled`: `< 0.8%` of cells changing on a 32×32 luma grid counts as settled
/// so blinking cursors or tiny animated badges never cause false timeouts.
pub const WAIT_SETTLED_NOISE_THRESHOLD: f64 = 0.008;
/// Preview dwell (ms) before executing a drag or state-mutating click so the user can intercept.
const MUTATING_PREVIEW_MS: u64 = 200;

// ---------------------------------------------------------------- LastActionJournal

#[derive(Clone, Debug)]
pub struct ActionJournalEntry {
    pub target_pid: i32,
    pub prev_pid: Option<i32>,
    pub app_name: String,
    pub summary: String,
    pub recorded_at: Instant,
}

fn action_journal() -> &'static Mutex<Option<ActionJournalEntry>> {
    static JOURNAL: OnceLock<Mutex<Option<ActionJournalEntry>>> = OnceLock::new();
    JOURNAL.get_or_init(|| Mutex::new(None))
}

pub fn record_last_action(
    target_pid: i32,
    prev_pid: Option<i32>,
    app_name: String,
    summary: String,
) {
    *action_journal().lock().unwrap_or_else(|e| e.into_inner()) = Some(ActionJournalEntry {
        target_pid,
        prev_pid,
        app_name,
        summary,
        recorded_at: Instant::now(),
    });
}

pub fn latest_action_entry() -> Option<ActionJournalEntry> {
    action_journal()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

/// Instant local undo (`"откати"` / `"верни назад"` / `"undo"`): focuses `LastActionJournal.target_pid`
/// (if recorded within the last 10 minutes) and dispatches physical ANSI `Cmd+Z`.
pub fn undo_last_action() -> Result<String> {
    let entry = latest_action_entry()
        .filter(|e| e.recorded_at.elapsed() <= Duration::from_secs(600))
        .context("No recent automated action to undo")?;
    if entry.target_pid > 0 {
        let _ = crate::os::current().activate_pid(entry.target_pid);
        std::thread::sleep(Duration::from_millis(60));
    }
    ax::post_ansi_hotkey("cmd+z")?;
    tracing::info!(
        target_pid = entry.target_pid,
        prev_pid = ?entry.prev_pid,
        summary = %entry.summary,
        "Undid last automated action via ANSI Cmd+Z"
    );
    Ok(format!("Откатил последнее действие в {} (Cmd+Z).", entry.app_name))
}

// ---------------------------------------------------------------- Step schema

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct StepTarget {
    #[serde(default)]
    pub node_id: Option<usize>,
    #[serde(default)]
    pub som_tag: Option<usize>,
    #[serde(default)]
    pub text_query: Option<String>,
    #[serde(default)]
    pub image_point: Option<ImagePoint>,
    #[serde(default)]
    pub x: Option<f64>,
    #[serde(default)]
    pub y: Option<f64>,
    #[serde(default)]
    pub rect_norm: Option<NormalizedTopLeftRect>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum UiStep {
    Click {
        target: StepTarget,
    },
    DoubleClick {
        target: StepTarget,
    },
    Drag {
        from: StepTarget,
        to: StepTarget,
        #[serde(default)]
        duration_ms: Option<u64>,
    },
    Hover {
        target: StepTarget,
    },
    ScrollAt {
        target: StepTarget,
        #[serde(default)]
        delta_x: i32,
        #[serde(default)]
        delta_y: i32,
    },
    Hotkey {
        keys: String,
    },
    TypeText {
        text: String,
    },
    AxMenuInvoke {
        path: Vec<String>,
    },
    WaitSettled {
        #[serde(default)]
        timeout_ms: Option<u64>,
    },
}

impl UiStep {
    pub fn short_label(&self) -> String {
        match self {
            UiStep::Click { target } => format!("click({})", target.describe()),
            UiStep::DoubleClick { target } => format!("double_click({})", target.describe()),
            UiStep::Drag { from, to, .. } => format!("drag({} -> {})", from.describe(), to.describe()),
            UiStep::Hover { target } => format!("hover({})", target.describe()),
            UiStep::ScrollAt { delta_x, delta_y, .. } => format!("scroll_at({delta_x},{delta_y})"),
            UiStep::Hotkey { keys } => format!("hotkey({keys})"),
            UiStep::TypeText { text } => {
                let preview: String = text.chars().take(24).collect();
                format!("type_text(\"{preview}\")")
            }
            UiStep::AxMenuInvoke { path } => format!("ax_menu_invoke({})", path.join(" > ")),
            UiStep::WaitSettled { .. } => "wait_settled".into(),
        }
    }
}

impl StepTarget {
    pub fn describe(&self) -> String {
        if let Some(id) = self.node_id {
            return format!("#{id}");
        }
        if let Some(tag) = self.som_tag {
            return format!("som[{tag}]");
        }
        if let Some(ref q) = self.text_query {
            return format!("\"{q}\"");
        }
        if let (Some(x), Some(y)) = (self.x, self.y) {
            return format!("{:.0},{:.0}", x, y);
        }
        "target".into()
    }
}

#[derive(Clone, Debug)]
pub struct ResolvedStepPoint {
    pub point: LogicalPoint,
    pub expected_node: Option<ScreenNode>,
}

pub fn resolve_step_target_with_frame(
    target: &StepTarget,
    index: Option<&ScreenIndex>,
    som_tags: &[SomTag],
    attached_frame: Option<&ImageFrameGeometry>,
) -> Result<ResolvedStepPoint> {
    if let Some(tag_id) = target.som_tag {
        if let Some(tag) = som_tags.iter().find(|t| t.id == tag_id) {
            return Ok(ResolvedStepPoint {
                point: tag.rect.center(),
                expected_node: None,
            });
        }
        bail!("Set-of-Mark tag [{tag_id}] was not found in the active snapshot");
    }

    if let (Some(id), Some(idx)) = (target.node_id, index) {
        if let Some(node) = idx.node_by_id(id) {
            return Ok(ResolvedStepPoint {
                point: node.rect.center(),
                expected_node: Some(node.clone()),
            });
        }
    }

    if let (Some(q), Some(idx)) = (
        target.text_query.as_deref().map(str::trim).filter(|s| !s.is_empty()),
        index,
    ) {
        if let Some(node) = idx.fuzzy_find_node(q) {
            return Ok(ResolvedStepPoint {
                point: node.rect.center(),
                expected_node: Some(node.clone()),
            });
        }
    }

    if let Some(ip) = target.image_point.or_else(|| {
        let (x, y) = (target.x?, target.y?);
        attached_frame.map(|_| ImagePoint::new(x, y))
    }) {
        let frame = attached_frame.context("No screenshot frame for pixel coordinates")?;
        let point = frame.image_point_to_logical(ip)
            .context("Pixel coordinates are outside the attached screenshot")?;
        return Ok(ResolvedStepPoint { point, expected_node: None });
    }

    if let Some(norm) = target.rect_norm {
        let base = attached_frame.map(|frame| frame.container).or_else(|| {
            index.map(|idx| {
                if idx.window_rect.is_valid() { idx.window_rect } else { idx.display.bounds }
            })
        }).context("No screen context for rect_norm")?;
        let rect = norm.to_logical_in(base);
        if rect.is_valid() {
            return Ok(ResolvedStepPoint { point: rect.center(), expected_node: None });
        }
    }

    if let (Some(x), Some(y)) = (target.x, target.y) {
        if x.is_finite() && y.is_finite() {
            return Ok(ResolvedStepPoint {
                point: LogicalPoint::new(x, y),
                expected_node: None,
            });
        }
    }

    bail!("Step target must specify node_id, som_tag, text_query, image_point, rect_norm, or (x, y)")
}

// ---------------------------------------------------------------- Safety classification

/// Validates messaging-app protections across ALL steps in a `ui_act_sequence` and returns the
/// strictest required [`ActionClass`]:
/// - Any click/double_click/drag inside a messaging app's message history / composer (`rel_x >= 0.45`)
///   is **strictly rejected**.
/// - Pure read-navigation steps (hover, wait_settled, right-pane scroll `>= 55%`, left-sidebar
///   `< 40%` messaging click, safe read-only hotkey/menu) return `ActionClass::ReadNavigation`.
/// - Any drag, type_text (outside armed top-left sidebar search), mutating click, or mutating
///   hotkey requires `ActionClass::MutatingExternal` confirmation.
fn is_destructive_ui_label(text: &str) -> bool {
    let low = text.trim().to_lowercase();
    if low.is_empty() {
        return false;
    }
    const RISKY_KEYWORDS: &[&str] = &[
        "delete",
        "remove",
        "trash",
        "erase",
        "wipe",
        "destroy",
        "pay ",
        "pay now",
        "buy ",
        "buy now",
        "purchase",
        "checkout",
        "place order",
        "confirm order",
        "transfer",
        "publish",
        "deploy",
        "send email",
        "send message",
        "отправить сообщение",
        "удали",
        "удалить",
        "очистить",
        "оплат",
        "купи",
        "оформить заказ",
        "перевести",
        "опубликовать",
        "отправить письмо",
    ];
    matches!(low.as_str(), "pay" | "buy") || RISKY_KEYWORDS.iter().any(|k| low.contains(k))
}

pub fn classify_sequence_safety_with_frame(
    steps: &[UiStep],
    index: Option<&ScreenIndex>,
    som_tags: &[SomTag],
    attached_frame: Option<&ImageFrameGeometry>,
    user_requested_text_entry: bool,
) -> Result<ActionClass> {
    if steps.is_empty() || steps.len() > MAX_SEQUENCE_STEPS {
        bail!("ui_act requires between 1 and {MAX_SEQUENCE_STEPS} steps");
    }

    let is_messaging = index.is_some_and(|i| ax::is_messaging_app(&i.app_name));
    let win_rect = index.map(|i| i.window_rect).filter(|r| r.is_valid());
    let mut class = ActionClass::ReadNavigation;
    let direct_text_entry = user_requested_text_entry && index.is_some() && !is_messaging;

    let check_messaging_point = |pt: LogicalPoint, is_scroll: bool| -> Result<bool> {
        if !is_messaging {
            return Ok(false);
        }
        let Some(win) = win_rect else {
            return Ok(false);
        };
        if !win.contains_point(pt) {
            bail!("Messaging app actions must stay inside the captured window");
        }
        let rel_x = (pt.x - win.x) / win.width.max(1.0);
        let rel_y = pt.y - win.y;
        if is_scroll {
            if rel_x < 0.55 {
                bail!("Blocked scroll_at in messaging app: scroll target must stay in right message pane (x >= 55% of window width)");
            }
            return Ok(true);
        }
        if rel_x >= 0.45 {
            bail!("Blocked click/drag in messaging app message history / composer pane (rel_x={:.0}% >= 45%): zero clicks inside message history or composer are allowed", rel_x * 100.0);
        }
        if rel_x < 0.45 && rel_y < 90.0 {
            return Ok(true); // top-left search bar
        }
        Ok(rel_x < 0.40) // safe left-sidebar chat navigation
    };

    for step in steps {
        match step {
            UiStep::WaitSettled { .. } => {}
            UiStep::Hover { target } => {
                let _ = resolve_step_target_with_frame(target, index, som_tags, attached_frame)?;
            }
            UiStep::ScrollAt { target, .. } => {
                let resolved =
                    resolve_step_target_with_frame(target, index, som_tags, attached_frame)?;
                let _ = check_messaging_point(resolved.point, true)?;
            }
            UiStep::Click { target } | UiStep::DoubleClick { target } => {
                let resolved =
                    resolve_step_target_with_frame(target, index, som_tags, attached_frame)?;
                let is_safe_sidebar = check_messaging_point(resolved.point, false)?;
                let risky_label = resolved.expected_node.as_ref()
                    .is_some_and(|node| is_destructive_ui_label(&node.text))
                    || target.text_query.as_deref().is_some_and(is_destructive_ui_label)
                    || index.is_some_and(|idx| idx.nodes.iter().any(|node| {
                        node.rect.contains_point(resolved.point) && is_destructive_ui_label(&node.text)
                    }));
                if risky_label || (is_messaging && !is_safe_sidebar) || index.is_none() {
                    class = ActionClass::MutatingExternal;
                }
            }
            UiStep::Drag { from, to, .. } => {
                let r_from =
                    resolve_step_target_with_frame(from, index, som_tags, attached_frame)?;
                let r_to = resolve_step_target_with_frame(to, index, som_tags, attached_frame)?;
                let _ = check_messaging_point(r_from.point, false)?;
                let _ = check_messaging_point(r_to.point, false)?;
                class = ActionClass::MutatingExternal;
            }
            UiStep::Hotkey { keys } => {
                let _ = ax::parse_ansi_hotkey(keys)?;
                let norm = keys.trim().to_ascii_lowercase();
                if is_messaging && norm == "cmd+k" {
                    bail!("Blocked Cmd+K in messaging app (hyperlink shortcut in Telegram)");
                }
                let safe_read_hotkey = matches!(
                    norm.as_str(),
                    "escape" | "esc" | "cmd+f" | "pageup" | "pagedown" | "home" | "end" | "tab"
                );
                let safe_non_messaging_submit = direct_text_entry
                    && matches!(
                        norm.as_str(),
                        "return" | "enter" | "cmd+return" | "cmd+enter" | "cmd+a" | "cmd+c"
                    );
                if !safe_read_hotkey && !safe_non_messaging_submit {
                    class = ActionClass::MutatingExternal;
                }
            }
            UiStep::TypeText { text } => {
                if text.trim().is_empty() {
                    bail!("type_text step cannot be empty");
                }
                if !direct_text_entry {
                    class = ActionClass::MutatingExternal;
                }
            }
            UiStep::AxMenuInvoke { path } => {
                if path.is_empty() {
                    bail!("ax_menu_invoke requires a non-empty path");
                }
                let last = path.last().map(|s| s.to_lowercase()).unwrap_or_default();
                let safe_read_menu = ["settings", "preferences", "настройки", "about", "find", "view"]
                    .iter()
                    .any(|k| last.contains(k));
                if !safe_read_menu {
                    class = ActionClass::MutatingExternal;
                }
            }
        }
    }

    Ok(class)
}

// ---------------------------------------------------------------- Wait-Settled & Guards

/// Computes a 32×32 grayscale luma grid (`1024` bytes) from a BGRA frame inside `crop_logical`.
pub fn luma_grid_32x32(frame: &LiveFrame, crop_logical: LogicalRect) -> Vec<u8> {
    let clamped = crop_logical.clamp_to(frame.display.bounds);
    let scale_x = f64::from(frame.width) / frame.display.bounds.width.max(1.0);
    let scale_y = f64::from(frame.height) / frame.display.bounds.height.max(1.0);
    let local = clamped.to_display_local(&frame.display);
    let x0 = (local.x * scale_x).floor().clamp(0.0, f64::from(frame.width.saturating_sub(1))) as u32;
    let y0 = (local.y * scale_y).floor().clamp(0.0, f64::from(frame.height.saturating_sub(1))) as u32;
    let cw = ((local.width * scale_x).ceil() as u32).min(frame.width.saturating_sub(x0)).max(1);
    let ch = ((local.height * scale_y).ceil() as u32).min(frame.height.saturating_sub(y0)).max(1);

    let mut grid = Vec::with_capacity(32 * 32);
    let stride = (frame.width as usize) * 4;
    for gy in 0..32u32 {
        let py = y0 + (gy * ch) / 32;
        let row_off = (py as usize) * stride;
        for gx in 0..32u32 {
            let px = x0 + (gx * cw) / 32;
            let off = row_off + (px as usize) * 4;
            let b = u32::from(frame.bgra[off]);
            let g = u32::from(frame.bgra[off + 1]);
            let r = u32::from(frame.bgra[off + 2]);
            let luma = ((299 * r + 587 * g + 114 * b) / 1000) as u8;
            grid.push(luma);
        }
    }
    grid
}

/// Fraction (`0.0..=1.0`) of cells in a 32×32 luma grid whose brightness changed by `> 6` levels.
/// A value `< 0.008` (`< 0.8%`, i.e., `<= 8` cells out of `1024`) means the UI has settled even
/// when a blinking caret or tiny status dot is animating.
pub fn grid_changed_fraction_32x32(a: &[u8], b: &[u8]) -> f64 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }
    let changed = a
        .iter()
        .zip(b.iter())
        .filter(|(x, y)| x.abs_diff(**y) > 6)
        .count();
    (changed as f64) / (n as f64)
}

/// Fast FNV-1a hash of a 64×64 logical-pt micro-crop centered on `pt` (used by Local Effect Guard).
pub fn patch_64x64_hash(frame: &LiveFrame, pt: LogicalPoint) -> u64 {
    let crop = LogicalRect::new(pt.x - 32.0, pt.y - 32.0, 64.0, 64.0).clamp_to(frame.display.bounds);
    let grid = luma_grid_32x32(frame, crop);
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in grid {
        // Quantize to 4-bit buckets so 1-LSB subpixel noise doesn't cause false positives.
        h ^= u64::from(byte >> 4);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Outcome of the Pre-Click Drift Guard checking whether a `node_id` target still matches the
/// live Accessibility element right underneath its coordinates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DriftVerdict {
    Ok,
    Shifted { observed_label: String },
}

/// Pure check comparing the expected `ScreenNode` against the live `AXUIElementCopyElementAtPosition`
/// info right before clicking. Only flags `Shifted` when AX exposes a concrete contradicting label
/// (leaving opaque Qt/Canvas/WebGL elements that expose empty AX labels unaffected).
pub fn check_pre_click_drift(
    expected: &ScreenNode,
    observed: Option<&FocusedElementInfo>,
) -> DriftVerdict {
    let Some(obs) = observed else {
        return DriftVerdict::Ok;
    };
    let obs_label = obs.label.trim().to_lowercase();
    let exp_label = expected.text.trim().to_lowercase();
    if obs_label.is_empty() || exp_label.chars().count() < 3 {
        return DriftVerdict::Ok;
    }
    // Check if the live element's label still shares tokens or substring with expected node text.
    if obs_label.contains(&exp_label) || exp_label.contains(&obs_label) {
        return DriftVerdict::Ok;
    }
    let exp_words: Vec<&str> = exp_label
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.chars().count() >= 3)
        .collect();
    if exp_words.iter().any(|w| obs_label.contains(w)) {
        return DriftVerdict::Ok;
    }
    // Only treat as shifted when the live element is a distinct interactive control with a different name.
    if matches!(
        obs.role.as_str(),
        "AXButton" | "AXLink" | "AXMenuItem" | "AXTab" | "AXCheckBox" | "AXPopUpButton" | "AXTextField"
    ) {
        return DriftVerdict::Shifted {
            observed_label: obs.label.clone(),
        };
    }
    DriftVerdict::Ok
}

/// Snapshot captured right before and immediately after a click/hotkey for Local Effect Guard.
#[derive(Clone, Debug)]
pub struct LocalEffectProbe {
    pub patch_hash: u64,
    pub window_grid: Vec<u8>,
    pub focused_sig: Option<String>,
}

/// Returns `true` if the click/hotkey produced ANY measurable local effect (64×64 patch changed,
/// >= 0.8% window grid changed, or `AXFocusedUIElement` changed).
pub fn detect_local_effect(before: &LocalEffectProbe, after: &LocalEffectProbe) -> bool {
    if before.patch_hash != after.patch_hash {
        return true;
    }
    if before.focused_sig != after.focused_sig {
        return true;
    }
    grid_changed_fraction_32x32(&before.window_grid, &after.window_grid) >= WAIT_SETTLED_NOISE_THRESHOLD
}

fn capture_effect_probe(pid: i32, win_rect: LogicalRect, pt: LogicalPoint) -> Option<LocalEffectProbe> {
    let frame = live_capture::capture_active_display_once().ok()?;
    let patch_hash = patch_64x64_hash(&frame, pt);
    let window_grid = luma_grid_32x32(&frame, win_rect);
    let focused_sig = if pid > 0 {
        crate::os::current()
            .focused_element_for_pid(pid)
            .map(|f| format!("{}:{}:{}", f.role, f.subrole, f.label))
    } else {
        None
    };
    Some(LocalEffectProbe {
        patch_hash,
        window_grid,
        focused_sig,
    })
}

/// Runs `3–6` fast in-memory `SCScreenshotManager` polls until consecutive frames have
/// `< 0.8%` changed cells on a 32×32 luma grid (typically settling in `~120–180ms`).
pub async fn wait_ui_settled(win_rect: LogicalRect, timeout_ms: u64) -> (bool, u64) {
    let started = Instant::now();
    let deadline = started + Duration::from_millis(timeout_ms.clamp(120, 2000));
    let mut prev_grid: Option<Vec<u8>> = None;
    let mut polls = 0usize;
    while polls < 6 && Instant::now() < deadline {
        polls += 1;
        let frame_res = tokio::task::spawn_blocking(live_capture::capture_active_display_once).await;
        if let Ok(Ok(frame)) = frame_res {
            let grid = luma_grid_32x32(&frame, win_rect);
            if let Some(ref prev) = prev_grid {
                let frac = grid_changed_fraction_32x32(prev, &grid);
                if frac < WAIT_SETTLED_NOISE_THRESHOLD && polls >= 2 {
                    return (true, started.elapsed().as_millis() as u64);
                }
            }
            prev_grid = Some(grid);
        }
        tokio::time::sleep(Duration::from_millis(55)).await;
    }
    (false, started.elapsed().as_millis() as u64)
}

#[cfg(target_os = "macos")]
fn post_tagged_click(pt: LogicalPoint, double_click: bool) -> Result<()> {
    use crate::os::desktop::with_input;
    use enigo::{Button, Coordinate, Direction, Mouse};
    let coords = (pt.x.round() as i32, pt.y.round() as i32);
    crate::tools::gui::record_programmatic_move_start(coords);
    let res = with_input(move |input| {
        input.0.move_mouse(coords.0, coords.1, Coordinate::Abs)?;
        input.0.button(Button::Left, Direction::Click)?;
        if double_click {
            std::thread::sleep(Duration::from_millis(45));
            input.0.button(Button::Left, Direction::Click)?;
        }
        Ok(())
    });
    crate::tools::gui::record_programmatic_move_finish(coords);
    res
}

#[cfg(target_os = "macos")]
fn post_tagged_drag(from: LogicalPoint, to: LogicalPoint, duration_ms: u64) -> Result<()> {
    use crate::os::desktop::with_input;
    use enigo::{Button, Coordinate, Direction, Mouse};
    let steps = (duration_ms.clamp(80, 900) / 20).clamp(4, 30);
    let step_delay = Duration::from_millis((duration_ms.clamp(80, 900)) / steps);
    let start_i = (from.x.round() as i32, from.y.round() as i32);
    let end_i = (to.x.round() as i32, to.y.round() as i32);
    crate::tools::gui::record_programmatic_move_start(start_i);
    let res = with_input(move |input| {
        input.0.move_mouse(start_i.0, start_i.1, Coordinate::Abs)?;
        std::thread::sleep(Duration::from_millis(18));
        input.0.button(Button::Left, Direction::Press)?;
        for s in 1..=steps {
            let t = (s as f64) / (steps as f64);
            let cx = (from.x + (to.x - from.x) * t).round() as i32;
            let cy = (from.y + (to.y - from.y) * t).round() as i32;
            crate::tools::gui::record_programmatic_move_start((cx, cy));
            input.0.move_mouse(cx, cy, Coordinate::Abs)?;
            std::thread::sleep(step_delay);
        }
        input.0.button(Button::Left, Direction::Release)?;
        Ok(())
    });
    crate::tools::gui::record_programmatic_move_finish(end_i);
    res
}

// ---------------------------------------------------------------- Execution Engine

pub struct SequenceRunOutcome {
    pub output: Output,
    pub paused_by_speech: bool,
    pub settle_ms: u64,
}

/// Executes a validated `ui_act_sequence` (2–6 atomic steps in one LLM turn) with:
/// - Hardware-delta `PointerGuardHandle` (`Esc × 2` + real trackpad takeover)
/// - Speech-Onset Freeze (`freeze_flag` checked before every atomic step -> pauses cleanly!)
/// - Risk-differentiated `ChiefOverlayPanel` action previews (`ripple` 0ms / `reticle` & `drag` 200ms)
/// - Pre-Click Drift Guard (`target_shifted` early abort)
/// - Local Effect Guard (`step_no_effect` early abort before dependent `type_text`)
/// - `LastActionJournal` recording for instant `Cmd+Z` undo.
#[allow(clippy::too_many_arguments)]
pub async fn run_ui_act_sequence(
    steps: Vec<UiStep>,
    index: Option<ScreenIndex>,
    som_tags: Vec<SomTag>,
    attached_frame: Option<ImageFrameGeometry>,
    action_class: ActionClass,
    app: Option<&AppHandle>,
    cancel: &AtomicBool,
    speech_freeze_flag: Option<&AtomicBool>,
) -> Result<SequenceRunOutcome> {
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (
            steps,
            index,
            som_tags,
            attached_frame,
            action_class,
            app,
            cancel,
            speech_freeze_flag,
        );
        bail!("ui_act is available on macOS");
    }

    #[cfg(target_os = "macos")]
    {
        let started = Instant::now();
        let total_steps = steps.len();
        let display: DisplayGeometry = index
            .as_ref()
            .map(|i| i.display)
            .unwrap_or_else(crate::os::coords::primary_display);
        let win_rect = index
            .as_ref()
            .map(|i| i.window_rect)
            .unwrap_or(display.bounds);
        let frontmost = crate::os::current().frontmost_app();
        let prev_pid = frontmost.as_ref().map(|(pid, _)| *pid);
        if index.is_none() && frontmost.as_ref().is_some_and(|(_, app)| ax::is_messaging_app(app)) {
            bail!("Capture the messaging window before using ui_act");
        }
        let target_pid = index
            .as_ref()
            .map(|i| i.pid)
            .filter(|&p| p > 0)
            .or(prev_pid)
            .unwrap_or(0);
        let target_app = index
            .as_ref()
            .map(|i| i.app_name.clone())
            .unwrap_or_else(|| "Desktop".into());

        let messaging = ax::is_messaging_app(&target_app);
        let pointer_guard = crate::os::pointer_guard::PointerGuardHandle::acquire(true);
        let mut completed_log: Vec<String> = Vec::with_capacity(total_steps);
        let mut total_settle_ms: u64 = 0;

        for (step_idx, step) in steps.iter().enumerate() {
            if cancel.load(Ordering::SeqCst) {
                bail!("Turn stopped");
            }
            pointer_guard.check()?;
            if crate::os::current().frontmost_app().map(|(pid, _)| pid) != Some(target_pid) {
                bail!("The active app changed after capture. Capture it again before using ui_act.");
            }

            // Speech-Onset Freeze: stop immediately BEFORE executing the next atomic step if the
            // user started speaking so zero stray clicks fire during the VAD silence tail!
            if speech_freeze_flag.is_some_and(|f| f.load(Ordering::Acquire)) {
                let remaining: Vec<String> = steps[step_idx..]
                    .iter()
                    .map(UiStep::short_label)
                    .collect();
                return Ok(SequenceRunOutcome {
                    output: Output::text(format!(
                        "ui_act paused by user speech after {}/{total_steps} step(s).\nCompleted: {}\nRemaining: {}",
                        completed_log.len(),
                        if completed_log.is_empty() { "none".into() } else { completed_log.join(" -> ") },
                        remaining.join(" -> ")
                    )),
                    paused_by_speech: true,
                    settle_ms: total_settle_ms,
                });
            }

            let next_is_type_text = matches!(steps.get(step_idx + 1), Some(UiStep::TypeText { .. }));
            let label = step.short_label();

            match step {
                UiStep::Click { target } | UiStep::DoubleClick { target } => {
                    let is_double = matches!(step, UiStep::DoubleClick { .. });
                    let mut resolved = resolve_step_target_with_frame(
                        target,
                        index.as_ref(),
                        &som_tags,
                        attached_frame.as_ref(),
                    )?;

                    // 1. Pre-Click Drift Guard (~10–15ms) when targeting a ScreenIndex node_id.
                    if let Some(ref expected_node) = resolved.expected_node {
                        let pt = resolved.point;
                        let expected_clone = expected_node.clone();
                        let obs = tokio::task::spawn_blocking(move || ax::ax_element_at_point(pt.x, pt.y))
                            .await
                            .ok()
                            .flatten();
                        if let DriftVerdict::Shifted { observed_label } =
                            check_pre_click_drift(&expected_clone, obs.as_ref())
                        {
                            // Try one local nearby offset re-check (±24pt vertically) before aborting.
                            let mut recovered = None;
                            for dy in [-24.0f64, 24.0] {
                                let cand = LogicalPoint::new(pt.x, pt.y + dy);
                                let obs2 = tokio::task::spawn_blocking(move || {
                                    ax::ax_element_at_point(cand.x, cand.y)
                                })
                                .await
                                .ok()
                                .flatten();
                                if matches!(
                                    check_pre_click_drift(&expected_clone, obs2.as_ref()),
                                    DriftVerdict::Ok
                                ) {
                                    recovered = Some(cand);
                                    break;
                                }
                            }
                            if let Some(new_pt) = recovered {
                                resolved.point = new_pt;
                            } else {
                                return Ok(SequenceRunOutcome {
                                    output: Output::text(format!(
                                        "target_shifted: Aborted ui_act before step {} ({label}) because live AX element at ({:.0},{:.0}) is now “{observed_label}” instead of “{}”. Completed so far: {}/{total_steps}.",
                                        step_idx + 1,
                                        pt.x,
                                        pt.y,
                                        expected_clone.text,
                                        completed_log.len()
                                    )),
                                    paused_by_speech: false,
                                    settle_ms: total_settle_ms,
                                });
                            }
                        }
                    }

                    // 2. Risk-Differentiated Action Preview:
                    //    - ReadNavigation: instant 0ms ripple (non-blocking)
                    //    - MutatingExternal: clear targeting reticle shown 200ms before click
                    if let Some(app_h) = app {
                        let show_reticle_preview =
                            action_class != ActionClass::ReadNavigation || next_is_type_text;
                        let (kind, color, ttl) = if !show_reticle_preview {
                            ("ripple", "#38BDF8", 450)
                        } else {
                            ("reticle", "#F59E0B", 520)
                        };
                        let _ = overlay::show_action_preview(
                            app_h,
                            display,
                            kind,
                            resolved.point,
                            None,
                            Some(label.clone()),
                            Some(color),
                            ttl,
                        );
                        if show_reticle_preview {
                            tokio::time::sleep(Duration::from_millis(MUTATING_PREVIEW_MS)).await;
                            pointer_guard.check()?;
                            if speech_freeze_flag.is_some_and(|f| f.load(Ordering::Acquire)) {
                                return Ok(SequenceRunOutcome {
                                    output: Output::text(format!(
                                        "ui_act paused by user speech during action preview before step {} ({label}). Completed: {}/{total_steps}.",
                                        step_idx + 1,
                                        completed_log.len()
                                    )),
                                    paused_by_speech: true,
                                    settle_ms: total_settle_ms,
                                });
                            }
                        }
                    }

                    // 3. Optional Local Effect Guard before snapshot when a dependent `type_text` follows.
                    let before_probe = if next_is_type_text {
                        let pt = resolved.point;
                        tokio::task::spawn_blocking(move || capture_effect_probe(target_pid, win_rect, pt))
                            .await
                            .ok()
                            .flatten()
                    } else {
                        None
                    };

                    // 4. Execute click (prefer native AXPress on single click when supported, else CGEvent).
                    let pt = resolved.point;
                    tokio::task::spawn_blocking(move || -> Result<()> {
                        if !is_double && ax::ax_press_at_point(pt.x, pt.y) {
                            return Ok(());
                        }
                        post_tagged_click(pt, is_double)
                    })
                    .await??;

                    // 5. Verify local effect before continuing into a dependent `type_text`!
                    if let Some(before) = before_probe {
                        tokio::time::sleep(Duration::from_millis(90)).await;
                        let pt = resolved.point;
                        if let Some(after) = tokio::task::spawn_blocking(move || {
                            capture_effect_probe(target_pid, win_rect, pt)
                        })
                        .await
                        .ok()
                        .flatten()
                        {
                            if !detect_local_effect(&before, &after) {
                                return Ok(SequenceRunOutcome {
                                    output: Output::text(format!(
                                        "step_no_effect: Aborted ui_act after step {} ({label}) because clicking ({:.0},{:.0}) produced zero local visual or focus change before dependent type_text. Refusing to type blindly. Completed: {}/{total_steps}.",
                                        step_idx + 1,
                                        pt.x,
                                        pt.y,
                                        completed_log.len()
                                    )),
                                    paused_by_speech: false,
                                    settle_ms: total_settle_ms,
                                });
                            }
                        }
                    }
                    completed_log.push(label);
                }

                UiStep::Drag {
                    from,
                    to,
                    duration_ms,
                } => {
                    let r_from = resolve_step_target_with_frame(
                        from,
                        index.as_ref(),
                        &som_tags,
                        attached_frame.as_ref(),
                    )?;
                    let r_to = resolve_step_target_with_frame(
                        to,
                        index.as_ref(),
                        &som_tags,
                        attached_frame.as_ref(),
                    )?;
                    if let Some(app_h) = app {
                        let _ = overlay::show_action_preview(
                            app_h,
                            display,
                            "drag",
                            r_from.point,
                            Some(r_to.point),
                            Some(label.clone()),
                            Some("#F59E0B"),
                            700,
                        );
                        tokio::time::sleep(Duration::from_millis(MUTATING_PREVIEW_MS)).await;
                        pointer_guard.check()?;
                    }
                    let dur = duration_ms.unwrap_or(280);
                    let pf = r_from.point;
                    let pt = r_to.point;
                    tokio::task::spawn_blocking(move || post_tagged_drag(pf, pt, dur)).await??;
                    completed_log.push(label);
                }

                UiStep::Hover { target } => {
                    let resolved = resolve_step_target_with_frame(
                        target,
                        index.as_ref(),
                        &som_tags,
                        attached_frame.as_ref(),
                    )?;
                    let coords = (
                        resolved.point.x.round() as i32,
                        resolved.point.y.round() as i32,
                    );
                    tokio::task::spawn_blocking(move || {
                        ax::macos_impl::position_cursor_for_scroll(target_pid, coords)
                    })
                    .await??;
                    completed_log.push(label);
                }

                UiStep::ScrollAt {
                    target,
                    delta_x,
                    delta_y,
                } => {
                    let resolved = resolve_step_target_with_frame(
                        target,
                        index.as_ref(),
                        &som_tags,
                        attached_frame.as_ref(),
                    )?;
                    let coords = (
                        resolved.point.x.round() as i32,
                        resolved.point.y.round() as i32,
                    );
                    let dx = *delta_x;
                    let dy = *delta_y;
                    tokio::task::spawn_blocking(move || -> Result<()> {
                        let _ = ax::macos_impl::position_cursor_for_scroll(target_pid, coords)?;
                        ax::macos_impl::post_pixel_scroll_wheel_xy(coords, dx, dy)
                    })
                    .await??;
                    completed_log.push(label);
                }

                UiStep::Hotkey { keys } => {
                    let before_probe = if next_is_type_text {
                        let center = win_rect.center();
                        tokio::task::spawn_blocking(move || {
                            capture_effect_probe(target_pid, win_rect, center)
                        })
                        .await
                        .ok()
                        .flatten()
                    } else {
                        None
                    };
                    let combo = keys.clone();
                    tokio::task::spawn_blocking(move || ax::post_ansi_hotkey(&combo)).await??;
                    if let Some(before) = before_probe {
                        tokio::time::sleep(Duration::from_millis(90)).await;
                        let center = win_rect.center();
                        if let Some(after) = tokio::task::spawn_blocking(move || {
                            capture_effect_probe(target_pid, win_rect, center)
                        })
                        .await
                        .ok()
                        .flatten()
                        {
                            if !detect_local_effect(&before, &after) {
                                return Ok(SequenceRunOutcome {
                                    output: Output::text(format!(
                                        "step_no_effect: Aborted ui_act after hotkey({keys}) because zero focus/UI change occurred before dependent type_text. Completed: {}/{total_steps}.",
                                        completed_log.len()
                                    )),
                                    paused_by_speech: false,
                                    settle_ms: total_settle_ms,
                                });
                            }
                        }
                    }
                    completed_log.push(label);
                }

                UiStep::TypeText { text } => {
                    if let Some(app_h) = app.filter(|_| step_idx == 0 || !matches!(
                        steps[step_idx - 1], UiStep::Click { .. } | UiStep::DoubleClick { .. }
                    )) {
                        let point = ax::macos_impl::current_cg_cursor_location()
                            .map(|(x, y)| LogicalPoint::new(f64::from(x), f64::from(y)))
                            .unwrap_or_else(|| win_rect.center());
                        let _ = overlay::show_action_preview(
                            app_h, display, "reticle", point, None,
                            Some("Type text".into()), Some("#F59E0B"), 520,
                        );
                        tokio::time::sleep(Duration::from_millis(MUTATING_PREVIEW_MS)).await;
                        pointer_guard.check()?;
                        if cancel.load(Ordering::SeqCst) {
                            bail!("Turn stopped");
                        }
                        if speech_freeze_flag.is_some_and(|f| f.load(Ordering::Acquire)) {
                            return Ok(SequenceRunOutcome {
                                output: Output::text("ui_act paused by user speech before typing."),
                                paused_by_speech: true,
                                settle_ms: total_settle_ms,
                            });
                        }
                    }
                    let payload = text.clone();
                    tokio::task::spawn_blocking(move || {
                        if crate::os::current().frontmost_app().map(|(pid, _)| pid) != Some(target_pid) {
                            bail!("The active app changed before typing");
                        }
                        if messaging {
                            let focused = crate::os::current().focused_element_for_pid(target_pid);
                            if !focused.as_ref().is_some_and(|field| {
                                ax::is_verified_search_input(field, win_rect.into(), true)
                            }) {
                                bail!("The messaging app's sidebar search field is not focused");
                            }
                        }
                        ax::pasteboard_type_text(&payload)
                    }).await??;
                    completed_log.push(label);
                }

                UiStep::AxMenuInvoke { path } => {
                    let path_owned = path.clone();
                    let matched =
                        tokio::task::spawn_blocking(move || ax::ax_menu_invoke(target_pid, &path_owned))
                            .await??;
                    completed_log.push(format!("ax_menu_invoke({matched})"));
                }

                UiStep::WaitSettled { timeout_ms } => {
                    let (settled, elapsed) =
                        wait_ui_settled(win_rect, timeout_ms.unwrap_or(650)).await;
                    total_settle_ms += elapsed;
                    completed_log.push(format!(
                        "wait_settled({},{elapsed}ms)",
                        if settled { "ok" } else { "timeout" }
                    ));
                }
            }
        }

        drop(pointer_guard);
        let summary = completed_log.join(" -> ");
        record_last_action(target_pid, prev_pid, target_app.clone(), summary.clone());

        let elapsed_ms = started.elapsed().as_millis() as u64;
        tracing::info!(
            app = %target_app,
            steps_completed = completed_log.len(),
            total_steps,
            settle_ms = total_settle_ms,
            elapsed_ms,
            "ui_act completed"
        );

        Ok(SequenceRunOutcome {
            output: Output::text(format!(
                "ui_act completed {}/{total_steps} step(s) in {target_app} ({elapsed_ms}ms): {summary}",
                completed_log.len()
            )),
            paused_by_speech: false,
            settle_ms: total_settle_ms,
        })
    }
}

/// Captures a sharp native 2× Retina RAM crop of `rect_norm` inside the active window (up to
/// `1200px` with zero blur on tiny 16×16 toolbar icons) and stamps enlarged OCR-subtracted
/// Set-of-Mark `[1]..[24]` tags over unlabeled interactive controls inside that region.
pub async fn inspect_region(
    rect_norm: NormalizedTopLeftRect,
    index: Option<ScreenIndex>,
) -> Result<(Output, ImageFrameGeometry, Vec<SomTag>)> {
    let frame = tokio::task::spawn_blocking(live_capture::capture_active_display_once).await??;
    let base_rect = index
        .as_ref()
        .map(|i| i.window_rect)
        .filter(|r| r.is_valid())
        .unwrap_or(frame.display.bounds);
    let region = rect_norm.to_logical_in(base_rect).clamp_to(frame.display.bounds);
    if !region.is_valid() {
        bail!("inspect_region rect_norm resolved to an empty region");
    }

    let som_tags: Vec<SomTag> = index
        .as_ref()
        .map(|idx| {
            let inside: Vec<ScreenNode> = idx
                .nodes
                .iter()
                .filter(|n| region.contains_point(n.rect.center()))
                .cloned()
                .collect();
            screen_index::select_ocr_subtracted_som_candidates(&inside, 24)
        })
        .unwrap_or_default();

    let som_for_encode = som_tags.clone();
    let (b64, img_w, img_h, geom) = tokio::task::spawn_blocking(move || {
        screen_index::encode_logical_crop_with_som_jpeg(&frame, region, 1200, &som_for_encode)
    })
    .await?
    .context("Failed to encode 2× Retina region crop")?;

    let mut text = format!(
        "2× Retina inspect_region crop ({img_w}x{img_h} px) covering logical ({:.0},{:.0} {:.0}x{:.0}). Use screenshot x/y, image_point, or som_tag directly.",
        region.x, region.y, region.width, region.height
    );
    if !som_tags.is_empty() {
        let legend = som_tags
            .iter()
            .map(|t| format!("[{}] {}", t.id, t.label))
            .collect::<Vec<_>>()
            .join(", ");
        text.push_str(&format!("\nSet-of-Mark tags: {legend}"));
    }

    Ok((
        Output {
            content: vec![
                json!({"type": "text", "text": text}),
                json!({
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": b64
                    }
                }),
            ],
            card: None,
        },
        geom,
        som_tags,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::screen_index::{NodeSource, ScreenDelta};

    fn make_index(app_name: &str, nodes: Vec<ScreenNode>) -> ScreenIndex {
        let display = DisplayGeometry::new(1, LogicalRect::new(0.0, 0.0, 1512.0, 982.0), 2.0, 982.0);
        ScreenIndex {
            captured_at: Instant::now(),
            app_name: app_name.into(),
            pid: 4242,
            window_title: app_name.into(),
            display,
            window_rect: LogicalRect::new(100.0, 50.0, 1200.0, 800.0),
            frame_fingerprint: 1,
            nodes,
            ax_elapsed_ms: 8,
            ax_timed_out: false,
            ocr_elapsed_ms: 40,
            delta: ScreenDelta::default(),
            cursor: None,
            hovered_node_id: None,
            selected_text: None,
            active_url: None,
            open_windows: Vec::new(),
        }
    }

    #[test]
    fn ansi_hotkey_parser_maps_physical_vk_codes_layout_independently() {
        let cmd_k = ax::parse_ansi_hotkey("Cmd+K").unwrap();
        assert_eq!(cmd_k.keycode, 0x28);
        assert_eq!(cmd_k.flags, ax::CG_FLAG_CMD);

        let cmd_shift_z = ax::parse_ansi_hotkey("Cmd+Shift+Z").unwrap();
        assert_eq!(cmd_shift_z.keycode, 0x06);
        assert_eq!(cmd_shift_z.flags, ax::CG_FLAG_CMD | ax::CG_FLAG_SHIFT);

        let cmd_v = ax::parse_ansi_hotkey("cmd+v").unwrap();
        assert_eq!(cmd_v.keycode, 0x09);
        assert_eq!(cmd_v.flags, ax::CG_FLAG_CMD);

        assert!(ax::parse_ansi_hotkey("Cmd+UnknownKey").is_err());
    }

    #[test]
    fn wait_settled_ignores_tiny_blinking_cursor_under_0_8_percent() {
        let a = vec![120u8; 1024];
        let mut b = a.clone();
        // Change 5 cells out of 1024 (~0.49% < 0.8%) -> blinking cursor -> settled!
        for cell in b.iter_mut().take(5) {
            *cell = 240;
        }
        assert!(grid_changed_fraction_32x32(&a, &b) < WAIT_SETTLED_NOISE_THRESHOLD);

        // Change 30 cells out of 1024 (~2.9% >= 0.8%) -> real UI transition -> not settled yet!
        for cell in b.iter_mut().take(30) {
            *cell = 240;
        }
        assert!(grid_changed_fraction_32x32(&a, &b) >= WAIT_SETTLED_NOISE_THRESHOLD);
    }

    #[test]
    fn pre_click_drift_guard_detects_shifted_button_and_allows_matching_or_opaque_ui() {
        let expected = ScreenNode {
            id: 1,
            role: "button".into(),
            text: "Export PDF".into(),
            rect: LogicalRect::new(200.0, 100.0, 100.0, 30.0),
            source: NodeSource::Merged,
        };
        let matching = FocusedElementInfo {
            role: "AXButton".into(),
            subrole: String::new(),
            label: "Export PDF...".into(),
            value: None,
            rect: None,
        };
        assert_eq!(check_pre_click_drift(&expected, Some(&matching)), DriftVerdict::Ok);

        let shifted = FocusedElementInfo {
            role: "AXButton".into(),
            subrole: String::new(),
            label: "Delete Account".into(),
            value: None,
            rect: None,
        };
        assert_eq!(
            check_pre_click_drift(&expected, Some(&shifted)),
            DriftVerdict::Shifted {
                observed_label: "Delete Account".into()
            }
        );

        // Opaque Qt/Canvas UI exposing no AX label does NOT false-abort.
        assert_eq!(check_pre_click_drift(&expected, None), DriftVerdict::Ok);
    }

    #[test]
    fn local_effect_guard_flags_zero_change_and_accepts_focus_or_patch_change() {
        let before = LocalEffectProbe {
            patch_hash: 0xAA,
            window_grid: vec![100u8; 1024],
            focused_sig: Some("AXWindow::Main".into()),
        };
        assert!(!detect_local_effect(&before, &before));

        let mut focus_changed = before.clone();
        focus_changed.focused_sig = Some("AXTextField::Search".into());
        assert!(detect_local_effect(&before, &focus_changed));

        let mut patch_changed = before.clone();
        patch_changed.patch_hash = 0xBB;
        assert!(detect_local_effect(&before, &patch_changed));
    }

    #[test]
    fn sequence_safety_preserves_messaging_app_guardrails_across_all_steps() {
        let tg = make_index(
            "Telegram",
            vec![
                ScreenNode {
                    id: 1,
                    role: "input".into(),
                    text: "Search".into(),
                    rect: LogicalRect::new(140.0, 66.0, 180.0, 28.0),
                    source: NodeSource::Ocr,
                },
                ScreenNode {
                    id: 2,
                    role: "text".into(),
                    text: "Wishes".into(),
                    rect: LogicalRect::new(140.0, 180.0, 140.0, 28.0),
                    source: NodeSource::Ocr,
                },
                ScreenNode {
                    id: 3,
                    role: "link".into(),
                    text: "https://example.com".into(),
                    // rel_x = (900 - 100) / 1200 = 66.7% (>= 45% message pane!)
                    rect: LogicalRect::new(820.0, 400.0, 160.0, 26.0),
                    source: NodeSource::Ocr,
                },
            ],
        );

        // 1. Left-sidebar click (< 40%) stays ReadNavigation (no confirmation prompt).
        let sidebar_steps = vec![UiStep::Click {
            target: StepTarget {
                node_id: Some(2),
                som_tag: None,
                text_query: None,
                image_point: None,
                x: None,
                y: None,
                rect_norm: None,
            },
        }];
        assert_eq!(
            classify_sequence_safety_with_frame(&sidebar_steps, Some(&tg), &[], None, false).unwrap(),
            ActionClass::ReadNavigation
        );

        // 2. Click inside right-hand message history pane (>= 45%) MUST be strictly rejected!
        let pane_steps = vec![UiStep::Click {
            target: StepTarget {
                node_id: Some(3),
                som_tag: None,
                text_query: None,
                image_point: None,
                x: None,
                y: None,
                rect_norm: None,
            },
        }];
        assert!(classify_sequence_safety_with_frame(&pane_steps, Some(&tg), &[], None, false).is_err());

        // 3. Cmd+K in Telegram MUST be strictly rejected!
        let cmd_k_steps = vec![UiStep::Hotkey { keys: "Cmd+K".into() }];
        assert!(classify_sequence_safety_with_frame(&cmd_k_steps, Some(&tg), &[], None, false).is_err());

        // 4. Drag in any app requires MutatingExternal confirmation.
        let ide = make_index("Visual Studio Code", vec![]);
        let drag_steps = vec![UiStep::Drag {
            from: StepTarget {
                node_id: None,
                som_tag: None,
                text_query: None,
                image_point: None,
                x: Some(200.0),
                y: Some(200.0),
                rect_norm: None,
            },
            to: StepTarget {
                node_id: None,
                som_tag: None,
                text_query: None,
                image_point: None,
                x: Some(400.0),
                y: Some(400.0),
                rect_norm: None,
            },
            duration_ms: Some(240),
        }];
        assert_eq!(
            classify_sequence_safety_with_frame(&drag_steps, Some(&ide), &[], None, false).unwrap(),
            ActionClass::MutatingExternal
        );
    }

    #[test]
    fn ocr_subtracted_som_skips_ocr_text_nodes_and_keeps_unlabeled_icon_controls() {
        let nodes = vec![
            ScreenNode {
                id: 1,
                role: "text".into(),
                text: "Search".into(),
                rect: LogicalRect::new(100.0, 50.0, 120.0, 28.0),
                source: NodeSource::Ocr,
            },
            ScreenNode {
                id: 2,
                role: "button".into(),
                text: "button".into(), // unlabeled compact 24x24 icon
                rect: LogicalRect::new(300.0, 52.0, 24.0, 24.0),
                source: NodeSource::Ax,
            },
            ScreenNode {
                id: 3,
                role: "button".into(),
                text: "button".into(), // overlaps OCR node #1 -> must be subtracted!
                rect: LogicalRect::new(110.0, 52.0, 24.0, 24.0),
                source: NodeSource::Ax,
            },
        ];
        let som = screen_index::select_ocr_subtracted_som_candidates(&nodes, 24);
        assert_eq!(som.len(), 1);
        assert_eq!(som[0].id, 1);
        assert_eq!(som[0].rect, LogicalRect::new(300.0, 52.0, 24.0, 24.0));
    }
}
