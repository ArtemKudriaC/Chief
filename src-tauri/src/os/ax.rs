use anyhow::{bail, Result};
use serde::Serialize;
use std::collections::HashMap;

#[cfg(test)]
pub const MAX_AX_OUTPUT_BYTES: usize = 16 * 1024;
pub const MAX_NODES_CAP: usize = 320;

#[derive(Debug)]
pub struct AccessibilityDenied {
    pub message: String,
}

impl std::fmt::Display for AccessibilityDenied {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for AccessibilityDenied {}

#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct WindowInfo {
    pub app_name: String,
    pub pid: i32,
    pub window_id: u32,
    pub title: String,
    pub is_frontmost: bool,
    pub on_current_space: bool,
    pub hidden: bool,
    pub has_window: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunningAppRecord {
    pub app_name: String,
    pub bundle_id: String,
    pub pid: i32,
    pub hidden: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RawWindowRecord {
    pub app_name: String,
    pub pid: i32,
    pub window_id: u32,
    pub title: String,
}

#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct AxNode {
    pub id: usize,
    pub role: String,
    pub label: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub value: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub actions: Vec<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct AxSnapshot {
    pub app_name: String,
    pub pid: i32,
    pub hidden: bool,
    pub has_window: bool,
    pub on_current_space: bool,
    pub nodes: Vec<AxNode>,
    pub truncated: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct InteractiveAxElement {
    pub role: String,
    pub label: String,
    pub rect: ScreenRect,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct InteractiveAxQueryResult {
    pub window_title: Option<String>,
    pub window_rect: Option<ScreenRect>,
    pub elements: Vec<InteractiveAxElement>,
    pub elapsed_ms: u64,
    pub timed_out: bool,
    /// The walk did not see the whole tree: time budget, element/child caps, or a node that
    /// failed to answer.
    pub truncated: bool,
    /// The app replaced part of its tree during the walk, so the result may mix old and new.
    pub changed_midway: bool,
    /// Largest `AXWebArea` met on the way, i.e. the page as opposed to the browser's own toolbar.
    pub web_area: Option<ScreenRect>,
}

/// Bookkeeping of a tree walk over an app that may rebuild parts of its tree meanwhile. Ids are
/// handed out in the order nodes are discovered, so a parent always precedes its children.
#[derive(Default)]
struct WalkTree {
    nodes: Vec<(Option<usize>, bool)>,
}

impl WalkTree {
    fn add(&mut self, parent: Option<usize>) -> usize {
        self.nodes.push((parent, true));
        self.nodes.len() - 1
    }

    fn parent(&self, id: usize) -> Option<usize> {
        self.nodes[id].0
    }

    /// `false` once an ancestor was refreshed: the node belongs to a replaced branch.
    fn is_live(&self, id: usize) -> bool {
        self.nodes[id].1
    }

    /// Forgets everything below `id`, which is about to be read again.
    fn refresh(&mut self, id: usize) {
        for at in id + 1..self.nodes.len() {
            if self.nodes[at].0.is_some_and(|parent| parent == id || !self.nodes[parent].1) {
                self.nodes[at].1 = false;
            }
        }
    }
}

/// Returns `true` for interactive Accessibility roles collected by the budgeted Companion
/// `ScreenIndex` enrichment layer.
pub fn is_companion_interactive_role(role: &str) -> bool {
    matches!(
        role,
        "AXButton"
            | "AXTextField"
            | "AXSearchField"
            | "AXLink"
            | "AXTab"
            | "AXMenuItem"
            | "AXCheckBox"
            | "AXPopUpButton"
            | "AXRadioButton"
            | "AXComboBox"
    )
}

/// Budgeted Accessibility traversal for visible controls in the focused window.
pub fn query_interactive_elements_budgeted(
    pid: i32,
    budget_ms: u64,
    max_depth: usize,
    max_elements: usize,
    matches_label: impl Fn(&str) -> bool,
) -> InteractiveAxQueryResult {
    #[cfg(target_os = "macos")]
    {
        macos_impl::query_interactive_elements_budgeted(
            pid, budget_ms, max_depth, max_elements, matches_label,
        )
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (pid, budget_ms, max_depth, max_elements, matches_label);
        InteractiveAxQueryResult::default()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScreenRect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl ScreenRect {
    pub fn is_valid(&self) -> bool {
        self.x.is_finite()
            && self.y.is_finite()
            && self.width.is_finite()
            && self.height.is_finite()
            && self.width >= 20.0
            && self.height >= 20.0
    }

    pub fn right(&self) -> f64 {
        self.x + self.width
    }

    pub fn bottom(&self) -> f64 {
        self.y + self.height
    }

    pub fn center_x(&self) -> f64 {
        self.x + self.width * 0.5
    }

    pub fn center_y(&self) -> f64 {
        self.y + self.height * 0.5
    }

    pub fn area(&self) -> f64 {
        self.width * self.height
    }
}

/// Target coordinates inside an app window's right-hand content/message scroll pane.
///
/// Safety invariant: scrolling routes to the widget under the cursor via cursor positioning
/// and `CGEvent` scroll wheel events only — never click inside the message history pane
/// (where hyperlinks and media live).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PaneTarget {
    /// Target point strictly inside the right-hand message/content pane (`x >= window.x + 0.55 * width`).
    pub scroll_point: (i32, i32),
    /// Whether coordinates came from an Accessibility `AXScrollArea` or window geometry fallback.
    pub from_ax_scroll_area: bool,
}

/// Resolves the scroll target point strictly inside the right-hand content/message pane of `window`.
///
/// Guarantees `scroll_point.0 >= (window.x + window.width * 0.55).round()` so scroll events NEVER
/// land on a left-hand chat list sidebar or folder rail (even if a custom/Qt app exposes a wide
/// full-window root `AXScrollArea`). Falls back to `(window.x + window.width * 0.72, window.y + window.height * 0.50)`.
pub fn resolve_content_pane_target(window: ScreenRect, scroll_areas: &[ScreenRect]) -> PaneTarget {
    let min_w = (window.width * 0.25).max(160.0);
    let min_h = (window.height * 0.25).max(120.0);
    let min_right_x = window.x + window.width * 0.55;
    let fallback_x = window.x + window.width * 0.72;
    let fallback_y = window.y + window.height * 0.50;

    let candidates: Vec<&ScreenRect> = scroll_areas
        .iter()
        .filter(|r| {
            r.is_valid()
                && r.width >= min_w
                && r.height >= min_h
                && r.center_x() >= window.x - 10.0
                && r.center_x() <= window.right() + 10.0
                && r.center_y() >= window.y - 10.0
                && r.center_y() <= window.bottom() + 10.0
        })
        .collect();

    let best_area = |list: &[&ScreenRect]| -> Option<ScreenRect> {
        list.iter()
            .copied()
            .max_by(|a, b| {
                a.area()
                    .total_cmp(&b.area())
                    .then_with(|| a.x.total_cmp(&b.x))
            })
            .copied()
    };

    // Prefer an AXScrollArea whose horizontal center is strictly in the right-hand message pane
    // (>= 55% of window width) and not a full-window wrapper covering the left sidebar.
    let right_candidates: Vec<&ScreenRect> = candidates
        .iter()
        .copied()
        .filter(|r| r.center_x() >= min_right_x && r.x >= window.x + window.width * 0.22)
        .collect();

    let chosen = best_area(&right_candidates).or_else(|| {
        // Accept a full-width single-pane AXScrollArea (e.g. browser/article view), while still
        // clamping the cursor strictly into the right half (>= 55% of window width) so a wide root
        // AXScrollArea in a two-pane messaging app never scrolls the left sidebar.
        let wide_single: Vec<&ScreenRect> = candidates
            .iter()
            .copied()
            .filter(|r| r.width >= window.width * 0.70 && r.right() >= window.x + window.width * 0.80)
            .collect();
        best_area(&wide_single)
    });

    if let Some(area) = chosen {
        let raw_x = if area.width >= window.width * 0.85 {
            fallback_x
        } else {
            area.x + area.width * 0.5
        };
        let max_safe_x = (area.right() - 24.0).max(min_right_x);
        let scroll_x = raw_x.max(min_right_x).min(max_safe_x).round() as i32;
        let scroll_y = (area.y + area.height * 0.50).round() as i32;
        PaneTarget {
            scroll_point: (scroll_x, scroll_y),
            from_ax_scroll_area: true,
        }
    } else {
        PaneTarget {
            scroll_point: (fallback_x.round() as i32, fallback_y.round() as i32),
            from_ax_scroll_area: false,
        }
    }
}

/// Primary and fallback cursor points inside a scrollable window pane that avoid the top header,
/// bottom composer/footer, right scrollbar, and any overlapping Chief floating HUD rect.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScrollPoints {
    pub primary: (i32, i32),
    pub fallback: (i32, i32),
    pub from_ax_scroll_area: bool,
}

fn point_overlaps_any_rect(pt: (i32, i32), rects: &[ScreenRect], margin: f64) -> bool {
    let fx = f64::from(pt.0);
    let fy = f64::from(pt.1);
    rects.iter().any(|r| {
        r.is_valid()
            && fx >= r.x - margin
            && fx <= r.right() + margin
            && fy >= r.y - margin
            && fy <= r.bottom() + margin
    })
}

/// Computes HUD-safe primary and fallback scroll points strictly inside `window`'s scrollable body.
///
/// - For messaging/two-pane apps (`is_messaging == true`): guarantees BOTH `primary.0` and
///   `fallback.0` are `>= (window.x + window.width * 0.55).round()` while avoiding header,
///   bottom composer, right scrollbar, and any overlapping `hud_rects`.
/// - For general apps (`is_messaging == false`): targets the center-body interior while avoiding
///   header, footer, scrollbar, and any overlapping `hud_rects`.
pub fn resolve_safe_scroll_points(
    window: ScreenRect,
    scroll_areas: &[ScreenRect],
    is_messaging: bool,
    hud_rects: &[ScreenRect],
) -> ScrollPoints {
    let min_x = if is_messaging {
        (window.x + window.width * 0.55).ceil()
    } else {
        (window.x + window.width * 0.18).ceil()
    };
    let max_x = (window.right() - 28.0).max(min_x);
    let min_y = (window.y + 84.0).min(window.center_y());
    let bottom_pad = if is_messaging { 92.0 } else { 48.0 };
    let max_y = (window.bottom() - bottom_pad).max(min_y);

    let clamp_pt = |x: f64, y: f64| -> (i32, i32) {
        (
            x.clamp(min_x, max_x).round() as i32,
            y.clamp(min_y, max_y).round() as i32,
        )
    };

    let base = resolve_content_pane_target(window, scroll_areas);
    let mut candidates: Vec<(i32, i32)> = Vec::with_capacity(6);
    if is_messaging {
        candidates.push(clamp_pt(
            f64::from(base.scroll_point.0),
            f64::from(base.scroll_point.1),
        ));
        // Lower-left of right pane (avoids top-right floating Chief HUD).
        candidates.push(clamp_pt(
            window.x + window.width * 0.62,
            window.y + window.height * 0.64,
        ));
        // Lower-center of right pane.
        candidates.push(clamp_pt(
            window.x + window.width * 0.72,
            window.y + window.height * 0.74,
        ));
        // Upper-left of right pane (below header, left of top-right HUD).
        candidates.push(clamp_pt(
            window.x + window.width * 0.60,
            window.y + window.height * 0.34,
        ));
        // Far-right lower body.
        candidates.push(clamp_pt(
            window.x + window.width * 0.84,
            window.y + window.height * 0.76,
        ));
    } else {
        candidates.push(clamp_pt(
            window.x + window.width * 0.50,
            window.y + window.height * 0.50,
        ));
        candidates.push(clamp_pt(
            window.x + window.width * 0.36,
            window.y + window.height * 0.62,
        ));
        candidates.push(clamp_pt(
            window.x + window.width * 0.36,
            window.y + window.height * 0.34,
        ));
        candidates.push(clamp_pt(
            window.x + window.width * 0.52,
            window.y + window.height * 0.74,
        ));
        candidates.push(clamp_pt(
            f64::from(base.scroll_point.0),
            f64::from(base.scroll_point.1),
        ));
    }

    // Deduplicate while preserving preference order.
    let mut unique: Vec<(i32, i32)> = Vec::new();
    for pt in candidates {
        if !unique.contains(&pt) {
            unique.push(pt);
        }
    }

    let safe: Vec<(i32, i32)> = unique
        .iter()
        .copied()
        .filter(|&pt| !point_overlaps_any_rect(pt, hud_rects, 8.0))
        .collect();

    let primary = safe
        .first()
        .copied()
        .or_else(|| unique.first().copied())
        .unwrap_or(base.scroll_point);
    let fallback = safe
        .iter()
        .copied()
        .find(|&pt| pt != primary)
        .or_else(|| unique.iter().copied().find(|&pt| pt != primary))
        .unwrap_or(primary);

    ScrollPoints {
        primary,
        fallback,
        from_ax_scroll_area: base.from_ax_scroll_area,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct FocusedElementInfo {
    pub role: String,
    pub subrole: String,
    pub label: String,
    pub value: Option<String>,
    pub rect: Option<ScreenRect>,
}

/// Returns `true` when `app_name` refers to Telegram Desktop / Telegram Lite on macOS.
#[cfg(test)]
pub fn is_telegram_app(app_name: &str) -> bool {
    app_name.trim().to_lowercase().contains("telegram")
}

/// Returns `true` when `app_name` is a two-pane messaging/chat desktop client where the
/// right-hand pane holds message history (links/media) and the message composer.
pub fn is_messaging_app(app_name: &str) -> bool {
    let lower = app_name.trim().to_lowercase();
    [
        "telegram",
        "slack",
        "discord",
        "whatsapp",
        "messages",
        "signal",
        "element",
        "messenger",
        "viber",
        "google chat",
    ]
    .iter()
    .any(|name| lower.contains(name))
}

/// Returns `true` when a logical screen point falls inside the right-hand message history or
/// composer area of a two-pane messaging app window (`x >= 45%` width and below the top 68px header).
///
/// Safety invariant: vision-guided clicks MUST NEVER land inside the message history pane
/// (where hyperlinks and media live) or the message composer.
#[cfg(test)]
pub fn is_in_protected_message_pane(point: (i32, i32), window: ScreenRect) -> bool {
    if !window.is_valid() {
        return true;
    }
    let fx = f64::from(point.0);
    let fy = f64::from(point.1);
    fx >= window.x + window.width * 0.45 && fy >= window.y + 68.0
}

/// Returns `true` when a logical screen point is strictly inside the left-hand sidebar
/// (`x < 40%` window width: chat list / search bar / folder rail) of a two-pane messaging app
/// window — strictly outside the right-hand message history pane (`x >= 45%`) and composer.
#[cfg(test)]
pub fn is_safe_sidebar_navigation_point(point: (i32, i32), window: ScreenRect) -> bool {
    if !window.is_valid() {
        return false;
    }
    let fx = f64::from(point.0);
    let fy = f64::from(point.1);
    fx >= window.x + 4.0
        && fx < window.x + window.width * 0.40
        && fy >= window.y + 12.0
        && fy <= window.bottom() - 8.0
}

/// Extracts a safe `tg://resolve?domain=<handle>` deep link when `target_chat` contains a
/// Telegram username (`@handle`), `t.me/<handle>` / `t.me/s/<handle>` URL, or `tg://resolve?domain=`.
/// Returns `None` for plain display names or any handle containing invalid characters.
#[cfg(test)]
pub fn telegram_resolve_url(target_chat: &str) -> Option<String> {
    let trimmed = target_chat.trim();
    if trimmed.is_empty() {
        return None;
    }
    let candidate = if let Some(rest) = trimmed.strip_prefix("tg://resolve?domain=") {
        rest.split(['&', '#', '?', '/']).next().unwrap_or("")
    } else if let Some(rest) = trimmed
        .strip_prefix("https://t.me/s/")
        .or_else(|| trimmed.strip_prefix("http://t.me/s/"))
        .or_else(|| trimmed.strip_prefix("t.me/s/"))
        .or_else(|| trimmed.strip_prefix("https://t.me/"))
        .or_else(|| trimmed.strip_prefix("http://t.me/"))
        .or_else(|| trimmed.strip_prefix("t.me/"))
    {
        let seg = rest.split(['/', '?', '#']).next().unwrap_or("");
        // Exclude invite links (`+...`, `joinchat`) and numeric private paths (`c`).
        if seg.starts_with('+') || seg.eq_ignore_ascii_case("joinchat") || seg.eq_ignore_ascii_case("c") {
            return None;
        }
        seg
    } else {
        trimmed.strip_prefix('@')?
    };

    let handle = candidate.trim();
    let valid_len = (3..=64).contains(&handle.len());
    let valid_chars = handle
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'_');
    let starts_valid = handle.bytes().next().is_some_and(|b| b.is_ascii_alphabetic());
    if valid_len && valid_chars && starts_valid {
        Some(format!("tg://resolve?domain={handle}"))
    } else {
        None
    }
}

/// Returns the center of an AX-discovered top-left sidebar search field when available.
/// Returns `None` when AX does not expose the search field — never falls back to guessed pixels.
#[cfg(test)]
pub fn verified_sidebar_search_point(
    window: ScreenRect,
    ax_search_rect: Option<ScreenRect>,
) -> Option<(i32, i32)> {
    let r = ax_search_rect.filter(ScreenRect::is_valid)?;
    let in_top_left_sidebar = r.center_x() >= window.x + 8.0
        && r.center_x() <= window.x + window.width * 0.48
        && r.center_y() >= window.y + 8.0
        && r.center_y() <= window.y + 130.0;
    in_top_left_sidebar.then(|| (r.center_x().round() as i32, r.center_y().round() as i32))
}

/// Validates an AX-discovered left-sidebar search result row coordinate.
/// Returns `None` when AX does not expose a matching result row — NEVER falls back to hardcoded
/// guessed pixels like `(window.x + 145, window.y + 118)`.
#[cfg(test)]
pub fn verified_sidebar_result_point(
    window: ScreenRect,
    ax_result_pt: Option<(i32, i32)>,
) -> Option<(i32, i32)> {
    let (rx, ry) = ax_result_pt?;
    let fx = f64::from(rx);
    let fy = f64::from(ry);
    let in_left_sidebar = fx >= window.x + 10.0
        && fx <= window.x + window.width * 0.48
        && fy >= window.y + 68.0
        && fy <= window.bottom() - 20.0;
    in_left_sidebar.then_some((rx, ry))
}

fn contains_composer_cue(text_lower: &str) -> bool {
    const COMPOSER_CUES: &[&str] = &[
        "write a message",
        "type a message",
        "message",
        "broadcast",
        "reply",
        "comment",
        "caption",
        "написать сообщение",
        "напишите сообщение",
        "сообщение",
        "комментарий",
        "подпись",
        "ответить",
    ];
    COMPOSER_CUES.iter().any(|cue| text_lower.contains(cue))
}

fn contains_search_cue(text_lower: &str) -> bool {
    const SEARCH_CUES: &[&str] = &[
        "search",
        "find",
        "jump",
        "quick",
        "switch",
        "filter",
        "go to",
        "поиск",
        "найти",
        "перейти",
        "фильтр",
    ];
    SEARCH_CUES.iter().any(|cue| text_lower.contains(cue))
}

/// Verifies that `focused` (`AXFocusedUIElement`) is genuinely a chat/sidebar search input
/// and NOT a message composer near the bottom of the window.
///
/// Safety invariant (fail closed):
/// - Rejects `AXTextArea` and any non-search/non-text-field role.
/// - Rejects any input whose label/value looks like a message composer ("Write a message", etc.).
/// - Rejects any input positioned in the lower half / composer area of `window`.
/// - When `require_sidebar` is `true` (Telegram), requires the search input to be in the upper-left
///   sidebar region (`center_x <= window.x + window.width * 0.48`), rejecting right-pane inputs.
pub fn is_verified_search_input(
    focused: &FocusedElementInfo,
    window: ScreenRect,
    require_sidebar: bool,
) -> bool {
    let is_search_role = focused.role == "AXSearchField" || focused.subrole == "AXSearchField";
    let is_single_line_input = matches!(focused.role.as_str(), "AXTextField" | "AXComboBox");
    if !is_search_role && !is_single_line_input {
        return false;
    }

    let label_lower = focused.label.to_lowercase();
    let val_lower = focused.value.as_deref().unwrap_or("").to_lowercase();
    if contains_composer_cue(&label_lower) || contains_composer_cue(&val_lower) {
        return false;
    }

    let has_search_cue = contains_search_cue(&label_lower);
    if let Some(rect) = focused.rect.filter(ScreenRect::is_valid) {
        // Hard rejection of bottom message composer zone.
        let max_y = if is_search_role {
            window.y + window.height * 0.45
        } else {
            window.y + window.height * 0.38
        };
        if rect.center_y() > max_y {
            return false;
        }
        if require_sidebar && rect.center_x() > window.x + window.width * 0.48 {
            return false;
        }
        if is_search_role || has_search_cue {
            return true;
        }
        // Unlabeled single-line AXTextField is accepted ONLY when strictly inside the top-left
        // sidebar search bar region (e.g. Telegram Desktop Qt top-left search input).
        let in_top_left_sidebar = rect.center_x() <= window.x + window.width * 0.45
            && rect.center_y() <= window.y + 120.0;
        return in_top_left_sidebar;
    }

    // Without geometry, accept ONLY explicit AXSearchField or search-labeled single-line inputs
    // (never unlabeled AXTextField that could be a message composer).
    is_search_role || has_search_cue
}

/// Platform-agnostic background app inspection and interaction trait.
pub trait AppAutomation {
    fn list_windows(&self) -> Result<Vec<WindowInfo>> {
        bail!("Window inspection is available on macOS")
    }

    fn inspect_app_ui(&self, _app_name: &str, _max_nodes: usize) -> Result<AxSnapshot> {
        bail!("Background app UI inspection is available on macOS")
    }

    fn frontmost_app(&self) -> Option<(i32, String)> {
        None
    }

    fn find_app_pid(&self, _app_name: &str) -> Result<(i32, String)> {
        bail!("App lookup is available on macOS")
    }

    fn activate_pid(&self, _pid: i32) -> Result<()> {
        bail!("App activation is available on macOS")
    }

    fn on_screen_windows_ordered(&self) -> Result<Vec<WindowInfo>> {
        bail!("Window inspection is available on macOS")
    }

    fn active_window_url(&self, _pid: i32) -> Option<String> {
        None
    }

    fn window_bounds_for_pid(&self, _pid: i32) -> Option<ScreenRect> {
        None
    }

    fn window_bounds_for_window_id(&self, _window_id: u32) -> Option<ScreenRect> {
        None
    }

    fn focused_element_for_pid(&self, _pid: i32) -> Option<FocusedElementInfo> {
        None
    }

    fn active_chat_header_texts_for_pid(&self, _pid: i32) -> Vec<String> {
        Vec::new()
    }
}

/// Merges `NSWorkspace.runningApplications` (regular apps) with `CGWindowList(OptionAll)`
/// and `OnScreenOnly` window IDs so apps on other Spaces, minimized, hidden (`Cmd+H`), or
/// windowless (`Cmd+W`) are all accurately represented.
pub fn merge_running_apps_and_windows(
    running_apps: &[RunningAppRecord],
    all_windows: &[RawWindowRecord],
    on_screen_ids: &std::collections::HashSet<u32>,
    frontmost_pid: i32,
) -> Vec<WindowInfo> {
    let app_by_pid: HashMap<i32, &RunningAppRecord> =
        running_apps.iter().map(|a| (a.pid, a)).collect();
    let mut seen_pids = std::collections::HashSet::new();
    let mut result = Vec::new();

    for win in all_windows {
        let app = app_by_pid.get(&win.pid).copied();
        let app_name = app
            .map(|a| a.app_name.clone())
            .filter(|n| !n.is_empty())
            .unwrap_or_else(|| win.app_name.clone());
        let hidden = app.is_some_and(|a| a.hidden);
        seen_pids.insert(win.pid);
        result.push(WindowInfo {
            app_name,
            pid: win.pid,
            window_id: win.window_id,
            title: win.title.clone(),
            is_frontmost: win.pid == frontmost_pid,
            on_current_space: !hidden && on_screen_ids.contains(&win.window_id),
            hidden,
            has_window: true,
        });
    }

    // Include running regular GUI apps that currently have no open layer-0 window
    // (e.g., closed with Cmd+W or hidden with Cmd+H).
    for app in running_apps {
        if !seen_pids.contains(&app.pid) {
            result.push(WindowInfo {
                app_name: app.app_name.clone(),
                pid: app.pid,
                window_id: 0,
                title: String::new(),
                is_frontmost: app.pid == frontmost_pid,
                on_current_space: false,
                hidden: app.hidden,
                has_window: false,
            });
        }
    }

    result.sort_by(|a, b| {
        b.is_frontmost
            .cmp(&a.is_frontmost)
            .then_with(|| b.on_current_space.cmp(&a.on_current_space))
            .then_with(|| b.has_window.cmp(&a.has_window))
            .then_with(|| a.app_name.to_lowercase().cmp(&b.app_name.to_lowercase()))
    });
    result
}

/// Resolves a target running app by localized name, bundle identifier, or common alias.
pub fn match_running_app<'a>(
    apps: &'a [RunningAppRecord],
    query: &str,
) -> Option<&'a RunningAppRecord> {
    let needle = query.trim().to_lowercase();
    if needle.is_empty() {
        return None;
    }
    let aliases: Vec<&str> = match needle.as_str() {
        "telegram" | "telegram desktop" => vec!["telegram", "telegram desktop", "telegram lite"],
        "vscode" | "vs code" | "code" => vec!["visual studio code", "code", "vscode"],
        "chrome" | "google chrome" => vec!["google chrome", "chrome"],
        "iterm" | "iterm2" => vec!["iterm2", "iterm"],
        "whatsapp" | "whatsapp desktop" => vec!["whatsapp", "whatsapp desktop"],
        _ => vec![needle.as_str()],
    };

    // 1. Exact localized name match against query or alias.
    for candidate in &aliases {
        if let Some(app) = apps.iter().find(|a| a.app_name.to_lowercase() == *candidate) {
            return Some(app);
        }
    }
    // 2. Substring match on localized name or bundle identifier.
    for candidate in &aliases {
        if let Some(app) = apps.iter().find(|a| {
            let name = a.app_name.to_lowercase();
            let bundle = a.bundle_id.to_lowercase();
            name.contains(candidate) || bundle.contains(candidate)
        }) {
            return Some(app);
        }
    }
    None
}

/// Formats an `AxSnapshot` into a compact, token-efficient numbered list capped to `max_bytes`.
#[cfg(test)]
pub fn format_snapshot(snapshot: &AxSnapshot, max_bytes: usize) -> String {
    let mut state_flags = Vec::new();
    if snapshot.hidden {
        state_flags.push("hidden");
    }
    if !snapshot.has_window {
        state_flags.push("no_open_window");
    } else if !snapshot.on_current_space {
        state_flags.push("other_space_or_minimized");
    }
    let state_note = if state_flags.is_empty() {
        String::new()
    } else {
        format!(" [{}]", state_flags.join(", "))
    };
    let mut out = format!(
        "App: {} (pid {}){state_note}\n",
        snapshot.app_name, snapshot.pid
    );
    if snapshot.nodes.is_empty() {
        if snapshot.hidden || !snapshot.has_window {
            out.push_str(
                "(App IS running, but its window is currently hidden or closed — use borrow_focus_read to unhide/reopen it briefly and inspect it.)",
            );
        } else {
            out.push_str(
                "(No accessible UI elements exposed in background. The app may use custom rendering such as Qt/Canvas — try capture_window or borrow_focus_read.)",
            );
        }
        return out;
    }
    let marker = "\n...truncated";
    let budget = max_bytes.saturating_sub(marker.len());
    let mut cut = snapshot.truncated;
    for node in &snapshot.nodes {
        let mut line = format!("#{} [{}]", node.id, short_role(&node.role));
        if !node.label.is_empty() {
            line.push_str(&format!(" {:?}", truncate_chars(&node.label, 120)));
        }
        if let Some(val) = node.value.as_deref().filter(|v| !v.is_empty() && *v != node.label) {
            line.push_str(&format!(" value={:?}", truncate_chars(val, 140)));
        }
        line.push('\n');
        if out.len() + line.len() > budget {
            cut = true;
            break;
        }
        out.push_str(&line);
    }
    if cut {
        out.push_str(marker);
    }
    out
}

#[cfg(test)]
pub fn short_role(role: &str) -> &str {
    role.strip_prefix("AX").unwrap_or(role)
}

fn truncate_chars(s: &str, max: usize) -> String {
    let trimmed = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if trimmed.chars().count() <= max {
        trimmed
    } else {
        let mut out: String = trimmed.chars().take(max.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

/// Normalizes a chat/channel/window label for case- and punctuation-insensitive matching.
/// Strips trailing numeric unread badges like `" (12)"` and folds Cyrillic `ё -> е`.
pub fn normalize_chat_label(raw: &str) -> String {
    let mut trimmed = raw.trim();
    // Strip trailing unread count suffix such as " (3)" or " [12]".
    while let Some((head, tail)) = trimmed
        .rsplit_once('(')
        .filter(|(_, t)| t.ends_with(')'))
        .or_else(|| trimmed.rsplit_once('[').filter(|(_, t)| t.ends_with(']')))
    {
        let inner = &tail[..tail.len() - 1].trim();
        if !inner.is_empty() && inner.chars().all(|c| c.is_ascii_digit() || c == '+') {
            trimmed = head.trim_end();
        } else {
            break;
        }
    }
    let mut out = String::with_capacity(trimmed.len());
    for ch in trimmed.chars() {
        let mapped = match ch {
            'Ё' | 'ё' => 'е',
            c if c.is_alphanumeric() => c,
            _ => ' ',
        };
        for lc in mapped.to_lowercase() {
            out.push(lc);
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Returns the preferred read-only quick-search shortcut to jump to a chat or channel in `app_name`.
///
/// Returns `None` for Telegram Desktop/Lite because `Cmd+K` in Telegram is hyperlink formatting
/// (NOT chat search) and `Cmd+F` searches inside the currently open chat — Telegram MUST use
/// verified sidebar search activation instead of a blind shortcut.
#[cfg(test)]
pub fn default_chat_search_shortcut(app_name: &str) -> Option<&'static str> {
    if is_telegram_app(app_name) {
        return None;
    }
    let lower = app_name.trim().to_lowercase();
    if lower.contains("whatsapp")
        || lower == "messages"
        || lower == "mail"
        || lower == "notes"
    {
        Some("Cmd+F")
    } else {
        Some("Cmd+K")
    }
}

fn is_generic_app_title(norm_title: &str, norm_app: &str) -> bool {
    if norm_title.is_empty() || norm_title == norm_app {
        return true;
    }
    matches!(
        norm_title,
        "telegram"
            | "telegram desktop"
            | "telegram lite"
            | "slack"
            | "discord"
            | "messages"
            | "whatsapp"
            | "whatsapp desktop"
            | "google chat"
            | "chats"
            | "чаты"
    )
}

fn label_matches_target(candidate_raw: &str, norm_app: &str, norm_target: &str) -> bool {
    let cand = normalize_chat_label(candidate_raw);
    if is_generic_app_title(&cand, norm_app) {
        return false;
    }
    if cand == norm_target {
        return true;
    }
    if norm_target.chars().count() >= 3 && cand.contains(norm_target) {
        return true;
    }
    let padded_cand = format!(" {cand} ");
    let padded_target = format!(" {norm_target} ");
    padded_cand.contains(&padded_target)
}

/// Returns `true` when the active window title, right-pane header texts, or active pane heading
/// clearly matches `target_chat` (case-insensitive substring match).
/// Intentionally ignores sidebar list rows (`AXRow`, `AXOutlineRow`, `AXCell`) so merely having a
/// chat visible in the sidebar does not count as being inside that chat.
pub fn active_chat_matches_target_with_headers(
    window_title: &str,
    header_texts: &[String],
    snapshot: &AxSnapshot,
    target_chat: &str,
) -> bool {
    let norm_target = normalize_chat_label(target_chat);
    if norm_target.is_empty() {
        return true;
    }
    let norm_app = normalize_chat_label(&snapshot.app_name);
    if label_matches_target(window_title, &norm_app, &norm_target) {
        return true;
    }
    if header_texts
        .iter()
        .any(|h| label_matches_target(h, &norm_app, &norm_target))
    {
        return true;
    }
    snapshot.nodes.iter().any(|node| {
        matches!(node.role.as_str(), "AXWindow" | "AXHeading" | "AXWebArea")
            && (label_matches_target(&node.label, &norm_app, &norm_target)
                || node
                    .value
                    .as_deref()
                    .is_some_and(|v| label_matches_target(v, &norm_app, &norm_target)))
    })
}

/// Returns `true` when the active window title or active pane heading clearly matches `target_chat`.
/// Intentionally ignores sidebar list rows (`AXRow`, `AXOutlineRow`, `AXCell`) so merely having a
/// chat visible in the sidebar does not suppress switching into it.
#[cfg(test)]
pub fn active_chat_matches_target(
    window_title: &str,
    snapshot: &AxSnapshot,
    target_chat: &str,
) -> bool {
    active_chat_matches_target_with_headers(window_title, &[], snapshot, target_chat)
}

/// Three-state post-switch verification distinguishing confirmed matches, confirmed wrong chats,
/// and inconclusive generic-title Qt/custom apps where a visual `front_window` check is needed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PostSwitchVerification {
    VerifiedMatch,
    ConfirmedMismatch { observed: String },
    InconclusiveGenericQt { observed: String },
}

fn collect_non_generic_active_headers(
    window_title: &str,
    header_texts: &[String],
    snapshot: &AxSnapshot,
) -> Vec<String> {
    let norm_app = normalize_chat_label(&snapshot.app_name);
    let mut found = Vec::new();
    let mut push_if_specific = |raw: &str| {
        let trimmed = raw.trim();
        let norm = normalize_chat_label(trimmed);
        if !trimmed.is_empty()
            && !is_generic_app_title(&norm, &norm_app)
            && !found.iter().any(|existing: &String| existing == trimmed)
        {
            found.push(trimmed.to_owned());
        }
    };
    push_if_specific(window_title);
    for h in header_texts {
        push_if_specific(h);
    }
    for node in &snapshot.nodes {
        if matches!(node.role.as_str(), "AXWindow" | "AXHeading" | "AXWebArea") {
            push_if_specific(&node.label);
            if let Some(v) = node.value.as_deref() {
                push_if_specific(v);
            }
        }
    }
    found
}

/// Evaluates whether the active chat after switching matches `target_chat`, is a confirmed
/// mismatch (different chat name visible in AX/title), or is inconclusive on a Qt/custom app
/// exposing only a generic app title (e.g. `"Telegram"`).
pub fn evaluate_post_switch_target(
    app_name: &str,
    window_title: &str,
    header_texts: &[String],
    snapshot: &AxSnapshot,
    target_chat: &str,
) -> PostSwitchVerification {
    if active_chat_matches_target_with_headers(window_title, header_texts, snapshot, target_chat) {
        return PostSwitchVerification::VerifiedMatch;
    }
    let specific = collect_non_generic_active_headers(window_title, header_texts, snapshot);
    if !specific.is_empty() {
        return PostSwitchVerification::ConfirmedMismatch {
            observed: specific.join(" | "),
        };
    }
    let observed = if !window_title.trim().is_empty() {
        window_title.trim().to_owned()
    } else {
        app_name.trim().to_owned()
    };
    PostSwitchVerification::InconclusiveGenericQt { observed }
}

/// Fail-closed scroll gate evaluated after attempting to switch to/verify `target_chat`.
///
/// Guarantees that when `target_chat` was requested, `borrow_focus_read` NEVER silently falls
/// through to scrolling whatever unrelated chat happens to be currently open unless `target_chat`
/// was confirmed (`VerifiedMatch`) or already verified earlier in this turn without a mismatch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ScrollGateDecision {
    /// Safe to execute right-pane scrolling. `verified_target_chat` is `true` only when a requested
    /// `target_chat` was positively confirmed (`VerifiedMatch` or prior confirmed switch).
    AllowScroll { verified_target_chat: bool },
    /// Do NOT scroll: `target_chat` could not be confirmed as active (e.g. Qt app did not expose
    /// AX search or exposed only a generic title). Return a `front_window` view for vision-guided
    /// chat selection or user handoff.
    BlockScrollUnverified { observed: Option<String> },
    /// Do NOT scroll: active chat positively matches a DIFFERENT chat than `target_chat`.
    AbortWrongChat { observed: String },
}

/// Decides whether `borrow_focus_read` may proceed to scroll the active pane.
pub fn decide_target_chat_scroll_gate(
    target_chat: Option<&str>,
    skip_redundant_chat_switch: bool,
    verification: Option<&PostSwitchVerification>,
) -> ScrollGateDecision {
    let has_target = target_chat.map(str::trim).is_some_and(|s| !s.is_empty());
    if !has_target {
        return ScrollGateDecision::AllowScroll {
            verified_target_chat: false,
        };
    }

    match verification {
        Some(PostSwitchVerification::VerifiedMatch) => ScrollGateDecision::AllowScroll {
            verified_target_chat: true,
        },
        Some(PostSwitchVerification::ConfirmedMismatch { observed }) => {
            ScrollGateDecision::AbortWrongChat {
                observed: observed.clone(),
            }
        }
        Some(PostSwitchVerification::InconclusiveGenericQt { observed }) => {
            if skip_redundant_chat_switch {
                ScrollGateDecision::AllowScroll {
                    verified_target_chat: true,
                }
            } else {
                ScrollGateDecision::BlockScrollUnverified {
                    observed: Some(observed.clone()),
                }
            }
        }
        None => {
            if skip_redundant_chat_switch {
                ScrollGateDecision::AllowScroll {
                    verified_target_chat: true,
                }
            } else {
                ScrollGateDecision::BlockScrollUnverified { observed: None }
            }
        }
    }
}

/// Mandatory post-switch verification gate executed before any scrolling occurs.
/// Fails closed if the active chat header/window title does not match `target_chat`.
#[cfg(test)]
pub fn verify_post_switch_target(
    app_name: &str,
    window_title: &str,
    header_texts: &[String],
    snapshot: &AxSnapshot,
    target_chat: &str,
) -> Result<()> {
    match evaluate_post_switch_target(app_name, window_title, header_texts, snapshot, target_chat) {
        PostSwitchVerification::VerifiedMatch => Ok(()),
        PostSwitchVerification::ConfirmedMismatch { observed }
        | PostSwitchVerification::InconclusiveGenericQt { observed } => {
            bail!(
                "Aborted before scrolling: active chat in {app_name} could not be verified as “{}” (observed: “{observed}”). Refusing to scroll an unverified or wrong chat.",
                target_chat.trim()
            );
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg(test)]
pub enum ChatSwitchPlan {
    AlreadyOnTarget {
        matched_target: String,
    },
    /// Open a Telegram channel/chat directly via `tg://resolve?domain=<handle>` (zero typing,
    /// zero Return, zero guessed sidebar clicks).
    SwitchViaTelegramLink {
        url: String,
        target_chat: String,
    },
    /// Safely focus an AX-exposed top-left sidebar search bar (never blind `Cmd+K` or guessed
    /// pixel coordinates in Telegram).
    SwitchViaSidebarSearch {
        target_chat: String,
    },
    /// Focus quick switcher via safe shortcut (`Cmd+K` for Slack/Discord, `Cmd+F` for WhatsApp/Messages),
    /// always followed by mandatory `AXFocusedUIElement` verification before typing or `Return`.
    SwitchViaQuickSearch {
        shortcut: String,
        target_chat: String,
    },
}

/// Decides whether we are already viewing `target_chat`, can open it directly via `tg://resolve`,
/// should use AX-verified sidebar search (Telegram), or verified quick-search shortcut.
#[cfg(test)]
pub fn plan_chat_switch(
    app_name: &str,
    window_title: &str,
    snapshot: &AxSnapshot,
    target_chat: &str,
    shortcut_override: Option<&str>,
) -> ChatSwitchPlan {
    plan_chat_switch_with_headers(app_name, window_title, &[], snapshot, target_chat, shortcut_override)
}

#[cfg(test)]
pub fn plan_chat_switch_with_headers(
    app_name: &str,
    window_title: &str,
    header_texts: &[String],
    snapshot: &AxSnapshot,
    target_chat: &str,
    shortcut_override: Option<&str>,
) -> ChatSwitchPlan {
    let cleaned = target_chat.trim();
    if active_chat_matches_target_with_headers(window_title, header_texts, snapshot, cleaned) {
        return ChatSwitchPlan::AlreadyOnTarget {
            matched_target: cleaned.to_owned(),
        };
    }
    if is_telegram_app(app_name) {
        if let Some(url) = telegram_resolve_url(cleaned) {
            return ChatSwitchPlan::SwitchViaTelegramLink {
                url,
                target_chat: cleaned.to_owned(),
            };
        }
        return ChatSwitchPlan::SwitchViaSidebarSearch {
            target_chat: cleaned.to_owned(),
        };
    }
    let override_clean = shortcut_override
        .map(str::trim)
        .filter(|s| !s.is_empty());
    match override_clean.or_else(|| default_chat_search_shortcut(app_name)) {
        Some(shortcut) => ChatSwitchPlan::SwitchViaQuickSearch {
            shortcut: shortcut.to_owned(),
            target_chat: cleaned.to_owned(),
        },
        None => ChatSwitchPlan::SwitchViaSidebarSearch {
            target_chat: cleaned.to_owned(),
        },
    }
}

/// Combines distinct non-empty Accessibility label attributes (`AXTitle`, `AXDescription`,
/// `AXHelp`, `AXPlaceholderValue`) without discarding `AXDescription` when `AXTitle` is present.
pub fn combine_ax_label_parts(
    title: Option<&str>,
    desc: Option<&str>,
    help: Option<&str>,
    placeholder: Option<&str>,
) -> String {
    let mut parts: Vec<String> = Vec::new();
    for raw in [title, desc, help, placeholder].into_iter().flatten() {
        let compact = raw.split_whitespace().collect::<Vec<_>>().join(" ");
        if compact.is_empty() {
            continue;
        }
        let lower = compact.to_lowercase();
        let already_covered = parts
            .iter()
            .any(|existing| existing.to_lowercase().contains(&lower));
        if !already_covered {
            // If the new part completely subsumes an earlier shorter part, replace it.
            parts.retain(|existing| !lower.contains(&existing.to_lowercase()));
            parts.push(compact);
        }
    }
    parts.join(" — ")
}

/// Compact on-screen window entry from `CGWindowListCopyWindowInfo` (<2ms, zero permissions).
#[derive(Clone, Debug, PartialEq)]
pub struct OpenWindowSummary {
    pub pid: i32,
    pub app_name: String,
    pub title: String,
    pub rect: ScreenRect,
}

/// Physical macOS ANSI virtual keycode + CGEventFlags parsed from a shortcut string like `"Cmd+K"`,
/// `"Cmd+Shift+P"`, `"Ctrl+Alt+Tab"`, `"Escape"`. Layout-independent across RU/EN keyboards.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AnsiHotkeySpec {
    pub keycode: u16,
    pub flags: u64,
}

pub const CG_FLAG_SHIFT: u64 = 0x0002_0000;
pub const CG_FLAG_CTRL: u64 = 0x0004_0000;
pub const CG_FLAG_ALT: u64 = 0x0008_0000;
pub const CG_FLAG_CMD: u64 = 0x0010_0000;

/// Maps an ANSI key name to its physical macOS Carbon virtual keycode (`kVK_ANSI_*` / special keys)
/// so shortcuts like `Cmd+C`, `Cmd+V`, `Cmd+K`, `Cmd+Z` work identically on Russian & English layouts.
pub fn parse_ansi_hotkey(combo: &str) -> Result<AnsiHotkeySpec> {
    let parts: Vec<String> = combo
        .split('+')
        .map(|p| p.trim().to_ascii_lowercase())
        .filter(|p| !p.is_empty())
        .collect();
    if parts.is_empty() {
        bail!("Empty hotkey string");
    }
    let mut flags: u64 = 0;
    let mut main_key: Option<&str> = None;
    for part in &parts {
        match part.as_str() {
            "cmd" | "command" | "meta" | "super" | "⌘" => flags |= CG_FLAG_CMD,
            "shift" | "⇧" => flags |= CG_FLAG_SHIFT,
            "alt" | "opt" | "option" | "⌥" => flags |= CG_FLAG_ALT,
            "ctrl" | "control" | "⌃" => flags |= CG_FLAG_CTRL,
            other => {
                if main_key.is_some() {
                    bail!("Hotkey '{combo}' has multiple primary keys");
                }
                main_key = Some(other);
            }
        }
    }
    let mut key = main_key.ok_or_else(|| anyhow::anyhow!("Hotkey '{combo}' is missing a primary key"))?;
    // Cmd+End / Cmd+Home only scroll a Cocoa text view; the caret moves with Cmd+Down / Cmd+Up.
    // A model plan reaching for the Windows habit typed mid-word in the live run (18:01:21).
    if flags & CG_FLAG_CMD != 0 {
        key = match key {
            "end" => "down",
            "home" => "up",
            other => other,
        };
    }
    let keycode: u16 = match key {
        "a" => 0x00,
        "s" => 0x01,
        "d" => 0x02,
        "f" => 0x03,
        "h" => 0x04,
        "g" => 0x05,
        "z" => 0x06,
        "x" => 0x07,
        "c" => 0x08,
        "v" => 0x09,
        "b" => 0x0B,
        "q" => 0x0C,
        "w" => 0x0D,
        "e" => 0x0E,
        "r" => 0x0F,
        "y" => 0x10,
        "t" => 0x11,
        "1" => 0x12,
        "2" => 0x13,
        "3" => 0x14,
        "4" => 0x15,
        "6" => 0x16,
        "5" => 0x17,
        "=" | "equal" | "plus" => 0x18,
        "9" => 0x19,
        "7" => 0x1A,
        "-" | "minus" => 0x1B,
        "8" => 0x1C,
        "0" => 0x1D,
        "]" | "rightbracket" => 0x1E,
        "o" => 0x1F,
        "u" => 0x20,
        "[" | "leftbracket" => 0x21,
        "i" => 0x22,
        "p" => 0x23,
        "return" | "enter" => 0x24,
        "l" => 0x25,
        "j" => 0x26,
        "'" | "quote" => 0x27,
        "k" => 0x28,
        ";" | "semicolon" => 0x29,
        "\\" | "backslash" => 0x2A,
        "," | "comma" => 0x2B,
        "/" | "slash" => 0x2C,
        "n" => 0x2D,
        "m" => 0x2E,
        "." | "period" => 0x2F,
        "tab" => 0x30,
        "space" => 0x31,
        "`" | "grave" => 0x32,
        "backspace" | "delete" => 0x33,
        "esc" | "escape" => 0x35,
        "f1" => 0x7A,
        "f2" => 0x78,
        "f3" => 0x63,
        "f4" => 0x76,
        "f5" => 0x60,
        "f6" => 0x61,
        "f7" => 0x62,
        "f8" => 0x64,
        "f9" => 0x65,
        "f10" => 0x6D,
        "f11" => 0x67,
        "f12" => 0x6F,
        "home" => 0x73,
        "pageup" => 0x74,
        "forwarddelete" => 0x75,
        "end" => 0x77,
        "pagedown" => 0x79,
        "left" | "leftarrow" => 0x7B,
        "right" | "rightarrow" => 0x7C,
        "down" | "downarrow" => 0x7D,
        "up" | "uparrow" => 0x7E,
        other => bail!("Unsupported ANSI hotkey key '{other}' in '{combo}'"),
    };
    Ok(AnsiHotkeySpec { keycode, flags })
}

/// Returns `true` if `app_name` is a known desktop web browser (used to opportunistically extract
/// the active tab URL via `AXDocument` / `AXWebArea`).
pub fn is_browser_app(app_name: &str) -> bool {
    let lower = app_name.to_ascii_lowercase();
    [
        "safari", "chrome", "chromium", "dia", "arc", "firefox", "brave", "edge", "opera",
        "vivaldi", "orion", "zen",
    ]
    .iter()
    .any(|b| lower.contains(b))
}

/// Fast (<2ms, zero permissions) map of visible desktop app windows from `CGWindowList`.
pub fn compact_window_map() -> Vec<OpenWindowSummary> {
    #[cfg(target_os = "macos")]
    {
        macos_impl::compact_window_map()
    }
    #[cfg(not(target_os = "macos"))]
    {
        Vec::new()
    }
}

/// Which opt-in Web/Electron accessibility flags should be enabled (once per PID) so hidden
/// web DOM `aria-label` / `AXDescription` attributes are exposed to `ScreenIndex`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnhancedAxMode {
    None,
    /// Chromium / WebKit browsers (Dia, Chrome, Arc, Brave, Edge, Safari): `AXEnhancedUserInterface = true`.
    BrowserWebAx,
    /// Electron / Chromium desktop apps (VS Code, Cursor, Slack, Notion, Linear, Figma):
    /// both `AXEnhancedUserInterface = true` and `AXManualAccessibility = true`.
    ElectronAndWebAx,
}

/// Classifies whether an application should receive opt-in Web/Electron accessibility flags.
pub fn classify_enhanced_ax_mode(bundle_id: Option<&str>, app_name: &str) -> EnhancedAxMode {
    let bid = bundle_id.unwrap_or("").trim().to_ascii_lowercase();
    let name = app_name.trim().to_ascii_lowercase();

    const ELECTRON_MARKERS: &[&str] = &[
        "com.microsoft.vscode",
        "com.todesktop.230313mzl4w4u92", // Cursor
        "com.tinyspeck.slackmacgap",
        "notion.id",
        "com.linear",
        "com.figma.desktop",
        "com.hnc.discord",
    ];
    if ELECTRON_MARKERS.iter().any(|m| bid.contains(m))
        || ["visual studio code", "cursor", "slack", "notion", "linear", "figma", "discord"]
            .iter()
            .any(|n| name.contains(n))
    {
        return EnhancedAxMode::ElectronAndWebAx;
    }

    const BROWSER_MARKERS: &[&str] = &[
        "company.thebrowser.dia",
        "company.thebrowser.browser", // Arc
        "com.google.chrome",
        "com.brave.browser",
        "com.microsoft.edgemac",
        "com.apple.safari",
        "org.chromium.chromium",
        "com.vivaldi.vivaldi",
    ];
    if BROWSER_MARKERS.iter().any(|m| bid.contains(m)) || is_browser_app(&name) {
        return EnhancedAxMode::BrowserWebAx;
    }

    EnhancedAxMode::None
}

/// Deduplicates per-PID `AXEnhancedUserInterface` opt-in so we set the attribute at most once
/// per running process PID instead of spamming AX IPC on every turn.
pub fn mark_enhanced_ax_pid_once(seen: &mut std::collections::HashSet<i32>, pid: i32) -> bool {
    if pid <= 0 {
        return false;
    }
    seen.insert(pid)
}

/// Fast (<= 25ms wall-clock cap) Accessibility probe locating the left `x` edge of the
/// right-hand message/content pane (`AXSplitter` right edge or rightmost wide `AXScrollArea`).
pub fn query_right_pane_left_edge_for_pid(pid: i32, window_rect: ScreenRect) -> Option<f64> {
    #[cfg(target_os = "macos")]
    {
        macos_impl::query_right_pane_left_edge_for_pid(pid, window_rect)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (pid, window_rect);
        None
    }
}

/// Fast (<2ms) list of running regular GUI applications via `NSWorkspace.runningApplications`
/// (includes hidden, minimized, and other-Space apps omitted from `ON_SCREEN_ONLY` window lists).
pub fn running_regular_apps() -> Vec<RunningAppRecord> {
    #[cfg(target_os = "macos")]
    {
        macos_impl::running_regular_apps()
    }
    #[cfg(not(target_os = "macos"))]
    {
        Vec::new()
    }
}

/// Fast (<5ms) query for the currently highlighted text (`AXSelectedText`) in `pid`.
pub fn focused_selected_text_for_pid(pid: i32) -> Option<String> {
    #[cfg(target_os = "macos")]
    {
        macos_impl::focused_selected_text_for_pid(pid)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = pid;
        None
    }
}

/// Invokes a macOS top menu bar item directly via `AXMenuBar` in ~20–40ms without moving the mouse.
pub fn ax_menu_invoke(pid: i32, path: &[String]) -> Result<String> {
    #[cfg(target_os = "macos")]
    {
        macos_impl::ax_menu_invoke(pid, path)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (pid, path);
        bail!("AXMenuBar invocation is available on macOS")
    }
}

/// Returns `true` when AX metadata belongs to the macOS menu-bar system clock item.
pub fn is_clock_menu_item(identifier: &str, description: &str, title: &str, value: &str) -> bool {
    let id_lower = identifier.trim().to_ascii_lowercase();
    if id_lower.contains("clock") {
        return true;
    }
    for field in [description, title, value] {
        let lower = field.trim().to_lowercase();
        if lower.is_empty() {
            continue;
        }
        if lower.contains("clock")
            || lower.contains("часы")
            || lower.contains("date and time")
            || lower.contains("дата и время")
            || contains_clock_time_token(&lower)
        {
            return true;
        }
    }
    false
}

/// Returns `true` when `text` contains a `HH:MM` or `H:MM` clock token (0..=23 : 00..=59).
pub fn contains_clock_time_token(text: &str) -> bool {
    let bytes = text.as_bytes();
    for i in 0..bytes.len() {
        if bytes[i] != b':' || i == 0 || i + 2 >= bytes.len() {
            continue;
        }
        let m1 = bytes[i + 1];
        let m2 = bytes[i + 2];
        if !m1.is_ascii_digit() || !m2.is_ascii_digit() {
            continue;
        }
        let min = (m1 - b'0') * 10 + (m2 - b'0');
        if min > 59 {
            continue;
        }
        let h2 = bytes[i - 1];
        if !h2.is_ascii_digit() {
            continue;
        }
        let hour = if i >= 2 && bytes[i - 2].is_ascii_digit() {
            (bytes[i - 2] - b'0') * 10 + (h2 - b'0')
        } else {
            h2 - b'0'
        };
        if hour <= 23 {
            return true;
        }
    }
    false
}

/// Validates that a candidate clock rect actually sits visibly inside `display`'s top menu bar.
pub fn is_valid_menu_bar_clock_rect(rect: ScreenRect, display: ScreenRect) -> bool {
    rect.is_valid()
        && rect.width >= 18.0
        && rect.width <= 320.0
        && rect.height >= 12.0
        && rect.height <= 46.0
        && rect.x >= display.x - 2.0
        && rect.right() <= display.right() + 2.0
        && rect.y >= display.y - 2.0
        && rect.bottom() <= display.y + 48.0
}

/// Locates the visible macOS menu-bar system clock on `display_bounds` via Accessibility APIs
/// (`ControlCenter` / `SystemUIServer` `AXExtrasMenuBar` + top-right hit-test fallback).
/// Returns `None` when the menu bar is auto-hidden or the clock rect cannot be verified.
pub fn locate_menu_bar_clock_ax(display_bounds: ScreenRect) -> Option<ScreenRect> {
    #[cfg(target_os = "macos")]
    {
        macos_impl::locate_menu_bar_clock_ax(display_bounds)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = display_bounds;
        None
    }
}

/// Queries the UI element directly under global logical screen coordinates `(x, y)` via
/// `AXUIElementCopyElementAtPosition` (used by Pre-Click Drift Guard).
pub fn ax_element_at_point(x: f64, y: f64) -> Option<FocusedElementInfo> {
    #[cfg(target_os = "macos")]
    {
        macos_impl::ax_element_at_point(x, y)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (x, y);
        None
    }
}

/// Pure visibility & clipping check for Web-AX / desktop AX candidates:
/// rejects hidden, zero-area, `1×1` sr-only, off-screen, or scrolled-out rects (`< 35%` visible
/// inside the active window / ancestor `AXScrollArea` / `AXWebArea` bounds).
pub fn is_visible_ax_candidate_rect(
    rect: ScreenRect,
    clip_bounds: Option<ScreenRect>,
) -> bool {
    if !rect.is_valid() || rect.width < 8.0 || rect.height < 8.0 {
        return false;
    }
    let Some(clip) = clip_bounds.filter(ScreenRect::is_valid) else {
        return true;
    };
    let Some(inter) = intersect_screen_rects(rect, clip) else {
        return false;
    };
    if inter.width < 6.0 || inter.height < 6.0 {
        return false;
    }
    let orig_area = rect.width * rect.height;
    let vis_area = inter.width * inter.height;
    orig_area > 0.0 && (vis_area / orig_area) >= 0.35
}

/// Computes the visible intersection of two `ScreenRect`s, or `None` if disjoint.
pub fn intersect_screen_rects(a: ScreenRect, b: ScreenRect) -> Option<ScreenRect> {
    if !a.is_valid() || !b.is_valid() {
        return None;
    }
    let x1 = a.x.max(b.x);
    let y1 = a.y.max(b.y);
    let x2 = a.right().min(b.right());
    let y2 = a.bottom().min(b.bottom());
    let w = x2 - x1;
    let h = y2 - y1;
    if w > 0.0 && h > 0.0 {
        Some(ScreenRect {
            x: x1,
            y: y1,
            width: w,
            height: h,
        })
    } else {
        None
    }
}

fn screen_rect_iou(a: ScreenRect, b: ScreenRect) -> f64 {
    let Some(inter) = intersect_screen_rects(a, b) else {
        return 0.0;
    };
    let inter_area = inter.width * inter.height;
    let union = a.width * a.height + b.width * b.height - inter_area;
    if union <= 0.0 {
        0.0
    } else {
        (inter_area / union).clamp(0.0, 1.0)
    }
}

/// Pure hit-test occlusion check for Web-AX candidates verified via
/// `AXUIElementCopyElementAtPosition(app_el, cx, cy)`.
/// Accepts when the topmost element at `(cx, cy)` is the candidate itself, a direct parent/child
/// sharing the same control bounds (e.g. `AXImage`/`AXStaticText` inside an `AXButton`), or has
/// strong bounding-box overlap (`IoU >= 0.30`). Rejects when `(cx, cy)` hits a different covering
/// element (such as a logo, modal, or non-matching control occluding a collapsed sidebar item).
pub fn hit_test_accepts_ax_candidate(
    candidate_rect: ScreenRect,
    hit_rect: Option<ScreenRect>,
    hit_parent_rect: Option<ScreenRect>,
    hit_is_same_or_related: bool,
) -> bool {
    if hit_is_same_or_related {
        return true;
    }
    let Some(hr) = hit_rect.filter(|rect| {
        [rect.x, rect.y, rect.width, rect.height].into_iter().all(f64::is_finite)
            && rect.width > 0.0 && rect.height > 0.0
    }) else {
        return false;
    };
    if screen_rect_iou(candidate_rect, hr) >= 0.30 {
        return true;
    }
    // Inner icon/text/paragraph child sitting cleanly inside the candidate control or text composer
    // (e.g. `<p>` / placeholder `AXStaticText` inside a web `AXTextArea` / `AXTextField` /
    // `contenteditable` box).
    let hr_cx = hr.x + hr.width * 0.5;
    let hr_cy = hr.y + hr.height * 0.5;
    let hit_inside_candidate = hr_cx >= candidate_rect.x - 4.0
        && hr_cx <= candidate_rect.right() + 4.0
        && hr_cy >= candidate_rect.y - 4.0
        && hr_cy <= candidate_rect.bottom() + 4.0
        && hr.width <= candidate_rect.width + 14.0
        && hr.height <= candidate_rect.height + 14.0
        && hr.x >= candidate_rect.x - 10.0
        && hr.y >= candidate_rect.y - 10.0
        && hr.right() <= candidate_rect.right() + 10.0
        && hr.bottom() <= candidate_rect.bottom() + 10.0;
    if hit_inside_candidate {
        return true;
    }
    if let Some(pr) = hit_parent_rect.filter(ScreenRect::is_valid) {
        if screen_rect_iou(candidate_rect, pr) >= 0.35 {
            return true;
        }
    }
    false
}

/// Verifies via `AXUIElementCopyElementAtPosition` that the element at `candidate_rect`'s center
/// inside `pid` is NOT occluded by a different covering element. Used by `fast_path.rs` before
/// committing a direct Tier-1 highlight.
pub fn verify_ax_point_not_occluded(pid: i32, candidate_rect: ScreenRect) -> bool {
    #[cfg(target_os = "macos")]
    {
        macos_impl::verify_ax_point_not_occluded(pid, candidate_rect)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (pid, candidate_rect);
        true
    }
}

/// Attempts native `AXPress` on the element at global logical `(x, y)` before falling back to CGEvent.
pub fn ax_press_at_point(x: f64, y: f64) -> bool {
    #[cfg(target_os = "macos")]
    {
        macos_impl::ax_press_at_point(x, y)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (x, y);
        false
    }
}

/// Attempts native `AXFocused = true` on an editable Accessibility field at global logical `(x, y)`
/// with zero physical mouse cursor movement.
pub fn ax_focus_editable_at_point(x: f64, y: f64) -> bool {
    #[cfg(target_os = "macos")]
    {
        macos_impl::ax_focus_editable_at_point(x, y)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (x, y);
        false
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct FocusedTextEdit {
    pub role: String,
    pub rect: ScreenRect,
    pub value: String,
    pub selection: Option<String>,
}

impl FocusedTextEdit {
    pub fn same_editor(&self, other: &Self) -> bool {
        self.role == other.role
            && (self.rect.x - other.rect.x).abs() <= 16.0
            && ((self.rect.y - other.rect.y).abs() <= 16.0
                || (self.rect.bottom() - other.rect.bottom()).abs() <= 16.0)
    }

    pub fn has_full_selection(&self) -> bool {
        let value = self.value.trim_end_matches(['\r', '\n']);
        !value.is_empty()
            && self.selection.as_deref().is_some_and(|text| {
                text.trim_end_matches(['\r', '\n']) == value
            })
    }
}

/// A web page as the accessibility tree of the browser describes it.
pub struct Page {
    pub url: String,
    pub nodes: Vec<PageNode>,
}

pub struct PageNode {
    pub role: String,
    pub value: String,
    pub label: String,
    pub url: String,
}

pub fn page_nodes(pid: i32, budget: std::time::Duration) -> Option<Page> {
    #[cfg(target_os = "macos")]
    return macos_impl::page_nodes(pid, budget);
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (pid, budget);
        None
    }
}

/// Read the focused editable field without changing accessibility settings or focus.
const FOCUS_READ_TIMEOUTS: [f32; 2] = [0.015, 0.25];

fn is_text_edit_role(role: &str) -> bool {
    matches!(role, "AXTextArea" | "AXTextField" | "AXSearchField" | "AXComboBox")
}

fn is_editable_focus(role: &str, has_insertion_point: bool) -> bool {
    is_text_edit_role(role) || (has_insertion_point && role != "AXStaticText")
}

#[derive(Clone, Debug, Default)]
pub struct FocusedField {
    pub role: String,
    pub subrole: String,
    pub labels: Vec<String>,
    pub ancestors: Vec<String>,
    pub page_urls: Vec<String>,
}

fn lowercase_words(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|ch: char| !ch.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(str::to_owned)
        .collect()
}

fn is_search_word(word: &str) -> bool {
    word == "search" || word.starts_with("поиск")
}

fn starts_like_a_search_label(label: &str) -> bool {
    lowercase_words(label).first().is_some_and(|word| is_search_word(word))
}

fn is_messaging_or_mail_page(url: &str) -> bool {
    const NAMES: &[&str] = &[
        "mail", "email", "webmail", "gmail", "fastmail", "inbox", "outlook", "messages", "messenger", "messaging",
        "direct", "dm", "im", "chat", "chats", "slack", "discord", "telegram", "whatsapp", "wechat", "skype", "teams",
        "element", "viber", "signal",
    ];
    let Ok(url) = reqwest::Url::parse(url) else { return true };
    let Some(host) = url.host_str() else { return true };
    let address = format!("{}/{}", host.replace('.', "/"), url.path()).to_lowercase();
    address.split('/').any(|part| NAMES.contains(&part))
}

fn is_messaging_or_mail_bundle(bundle_id: &str) -> bool {
    let id = bundle_id.to_lowercase();
    [
        "mail", "mobilesms", "telegram", "whatsapp", "slack", "discord", "messenger", "archon", "teams", "outlook",
        "thunderbird", "viber", "signal", "riot", "element", "skype", "wechat", "naver.line", "readdle.spark",
        "superhuman", "mimestream", "chat",
    ]
    .iter()
    .any(|name| id.contains(name))
}

fn is_search_entry_focus(field: &FocusedField, in_browser: bool) -> bool {
    if !matches!(field.role.as_str(), "AXSearchField" | "AXTextField" | "AXComboBox")
        || field.subrole == "AXSecureTextField"
    {
        return false;
    }
    let labelled_first = field.labels.iter().any(|label| starts_like_a_search_label(label));
    let pages = field.ancestors.iter().filter(|role| *role == "AXWebArea").count();
    if field.ancestors.last().is_none_or(|top| top != "AXWindow") || field.page_urls.len() != pages {
        return false;
    }
    if pages > 0 {
        return labelled_first && !field.page_urls.iter().any(|url| is_messaging_or_mail_page(url));
    }
    labelled_first
        || (in_browser
            && field.labels.iter().any(|label| lowercase_words(label).iter().any(|word| is_search_word(word))))
}

pub fn focus_is_search_entry(pid: i32, in_browser: bool) -> bool {
    #[cfg(target_os = "macos")]
    return bundle_id_for_pid(pid).is_some_and(|id| !is_messaging_or_mail_bundle(&id))
        && macos_impl::focused_field(pid).is_some_and(|field| is_search_entry_focus(&field, in_browser));
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (pid, in_browser);
        false
    }
}

fn first_answer<T>(timeouts: &[f32], mut read: impl FnMut(f32) -> Option<T>) -> Option<T> {
    timeouts.iter().find_map(|&timeout| read(timeout))
}

pub fn focused_text_edit(pid: i32) -> Option<FocusedTextEdit> {
    #[cfg(target_os = "macos")]
    return macos_impl::focused_text_edit(pid);
    #[cfg(not(target_os = "macos"))]
    {
        let _ = pid;
        None
    }
}

pub fn bundle_id_for_pid(pid: i32) -> Option<String> {
    #[cfg(target_os = "macos")]
    return macos_impl::bundle_id_for_pid(pid);
    #[cfg(not(target_os = "macos"))]
    {
        let _ = pid;
        None
    }
}

pub fn focused_is_secure(pid: i32) -> bool {
    #[cfg(target_os = "macos")]
    return macos_impl::focused_is_secure(pid);
    #[cfg(not(target_os = "macos"))]
    {
        let _ = pid;
        false
    }
}

/// Posts a layout-independent physical ANSI hotkey (`kVK_ANSI_*`) tagged with `CHIEF_EVENT_TAG`.
pub fn post_ansi_hotkey(combo: &str) -> Result<()> {
    #[cfg(target_os = "macos")]
    {
        macos_impl::post_ansi_hotkey(combo)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = combo;
        bail!("ANSI hotkey posting is available on macOS")
    }
}

/// The user's clipboard text saved by a paste, and the pasteboard `changeCount` right after
/// Chief wrote its own text. Restoring is safe only while the count is still that one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PendingRestore {
    pub saved: Option<String>,
    pub change_count: isize,
    pub pasted_at: std::time::Instant,
}

/// The target app reads the pasteboard after Cmd+V arrives. A step that fails right after the
/// paste must not restore before that, or the user's own clipboard is what gets pasted.
// Counted from just before Cmd+V is posted (12 ms key press), so 55 ms after the key as before.
pub const PASTE_READ_GRACE: std::time::Duration = std::time::Duration::from_millis(67);

pub fn restore_wait(since_paste: std::time::Duration) -> std::time::Duration {
    PASTE_READ_GRACE.saturating_sub(since_paste)
}

static PENDING_RESTORE: std::sync::Mutex<Option<PendingRestore>> = std::sync::Mutex::new(None);

/// What a new paste must save: the text still waiting from an earlier paste whose restore has
/// not run (the clipboard now holds Chief's own text), else what the clipboard holds now.
pub fn text_to_save(pending: Option<PendingRestore>, current_count: isize, current: impl FnOnce() -> Option<String>) -> Option<String> {
    match pending {
        Some(pending) if pending.change_count == current_count => pending.saved,
        _ => current(),
    }
}

/// Restores the saved text only when nobody wrote to the clipboard since Chief's paste:
/// a copy by the user or a later step bumps `changeCount` and the restore is skipped.
pub fn restore_if_unchanged(pending: Option<PendingRestore>, current_count: isize, write: impl FnOnce(Option<String>)) -> bool {
    match pending {
        Some(pending) if pending.change_count == current_count => {
            write(pending.saved);
            true
        }
        _ => false,
    }
}

/// Dropped once a typed paste is confirmed or its step fails (a failed paste included):
/// restores the clipboard right then. The restore itself takes well under a millisecond; it runs
/// in line, not on a thread, so it can never land after the next step's paste.
/// `confirmed` is set once the pasted text is seen in the field: the app has read the clipboard,
/// so the restore needs no grace.
#[derive(Default)]
pub struct PasteboardRestore {
    pub confirmed: bool,
}

impl Drop for PasteboardRestore {
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        macos_impl::restore_pasteboard(self.confirmed);
    }
}

/// Types arbitrary UTF-8 / Cyrillic / multi-word text reliably across RU/EN layouts via
/// NSPasteboard save -> set -> physical ANSI `Cmd+V`; `PasteboardRestore` puts the old text back.
pub fn pasteboard_type_text(text: &str) -> Result<()> {
    #[cfg(target_os = "macos")]
    {
        macos_impl::pasteboard_type_text(text)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = text;
        bail!("Pasteboard text input is available on macOS")
    }
}

#[cfg(target_os = "macos")]
pub mod macos_impl {
    use super::*;
    use anyhow::Context;
    use objc2::runtime::AnyObject;
    use objc2::{class, msg_send};
    use objc2_foundation::{NSArray, NSString};
    use std::collections::VecDeque;
    use std::ffi::c_void;
    use std::ptr;
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        OnceLock,
    };

    static AX_PROMPTED: AtomicBool = AtomicBool::new(false);

    fn enhanced_ax_pids() -> &'static std::sync::Mutex<std::collections::HashSet<i32>> {
        static SET: OnceLock<std::sync::Mutex<std::collections::HashSet<i32>>> = OnceLock::new();
        SET.get_or_init(|| std::sync::Mutex::new(std::collections::HashSet::new()))
    }

    unsafe fn ensure_enhanced_ax_for_pid(pid: i32, app_el: CFTypeRef) {
        let (app_name, bid) = objc2::rc::autoreleasepool(|_| {
            let app: *mut AnyObject = msg_send![
                class!(NSRunningApplication),
                runningApplicationWithProcessIdentifier: pid
            ];
            if app.is_null() {
                return (String::new(), None);
            }
            let name: *mut NSString = msg_send![app, localizedName];
            let bundle: *mut NSString = msg_send![app, bundleIdentifier];
            (
                name.as_ref().map(ToString::to_string).unwrap_or_default(),
                bundle.as_ref().map(ToString::to_string),
            )
        });
        let mode = classify_enhanced_ax_mode(bid.as_deref(), &app_name);
        if mode == EnhancedAxMode::None {
            return;
        }
        let first_time = {
            let mut guard = enhanced_ax_pids()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            mark_enhanced_ax_pid_once(&mut guard, pid)
        };
        if !first_time {
            return;
        }
        let enhanced_key = cf_str("AXEnhancedUserInterface");
        let _ = AXUIElementSetAttributeValue(app_el, enhanced_key.as_ptr(), kCFBooleanTrue);
        if mode == EnhancedAxMode::ElectronAndWebAx {
            let manual_key = cf_str("AXManualAccessibility");
            let _ = AXUIElementSetAttributeValue(app_el, manual_key.as_ptr(), kCFBooleanTrue);
        }
        tracing::info!(
            pid,
            app = %app_name,
            bundle_id = ?bid,
            mode = ?mode,
            "Enabled opt-in Web/Electron AXEnhancedUserInterface once for PID"
        );
    }

    type CFTypeRef = *const c_void;
    type CFStringRef = *const c_void;
    type CFArrayRef = *const c_void;
    type CFDictionaryRef = *const c_void;

    const K_CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;
    const K_CF_NUMBER_SINT32_TYPE: isize = 3;
    const K_CF_NUMBER_FLOAT64_TYPE: isize = 6;
    const K_CG_WINDOW_LIST_OPTION_ALL: u32 = 0;
    const K_CG_WINDOW_LIST_OPTION_ON_SCREEN_ONLY: u32 = 1 << 0;
    const K_CG_WINDOW_LIST_EXCLUDE_DESKTOP_ELEMENTS: u32 = 1 << 4;
    const K_CG_SCROLL_EVENT_UNIT_PIXEL: u32 = 0;
    const K_CG_EVENT_MOUSE_MOVED: u32 = 5;
    const K_CG_EVENT_SOURCE_USER_DATA: u32 = 42;
    const K_CG_HID_EVENT_TAP: u32 = 0;
    /// Magic value written to `kCGEventSourceUserData` on Chief's own synthetic CoreGraphics
    /// mouse/scroll events so pointer-takeover monitors distinguish Chief from hardware input.
    pub const CHIEF_SYNTHETIC_EVENT_USER_DATA: i64 = crate::os::pointer_guard::CHIEF_EVENT_TAG;
    const K_AX_ERROR_SUCCESS: i32 = 0;
    /// The element no longer exists: the app rebuilt this part of its tree.
    const K_AX_ERROR_INVALID_UI_ELEMENT: i32 = -25202;
    const K_AX_VALUE_CGPOINT_TYPE: u32 = 1;
    const K_AX_VALUE_CGSIZE_TYPE: u32 = 2;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct CGPoint {
        x: f64,
        y: f64,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct CGSize {
        width: f64,
        height: f64,
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    extern "C" {
        static kCFBooleanTrue: CFTypeRef;
        static kCFTypeArrayCallBacks: c_void;
        static kCFTypeDictionaryKeyCallBacks: c_void;
        static kCFTypeDictionaryValueCallBacks: c_void;
        fn CFRetain(cf: CFTypeRef) -> CFTypeRef;
        fn CFRelease(cf: CFTypeRef);
        fn CFEqual(cf1: CFTypeRef, cf2: CFTypeRef) -> bool;
        fn CFGetTypeID(cf: CFTypeRef) -> usize;
        fn CFStringGetTypeID() -> usize;
        fn CFURLGetTypeID() -> usize;
        fn CFURLGetString(an_url: CFTypeRef) -> CFStringRef;
        fn CFArrayGetTypeID() -> usize;
        fn CFNumberGetTypeID() -> usize;
        fn CFDictionaryGetTypeID() -> usize;
        fn CFDictionaryCreate(
            allocator: *const c_void,
            keys: *const CFTypeRef,
            values: *const CFTypeRef,
            num_values: isize,
            key_callbacks: *const c_void,
            value_callbacks: *const c_void,
        ) -> CFDictionaryRef;
        fn CFStringCreateWithBytes(
            alloc: *const c_void,
            bytes: *const u8,
            num_bytes: isize,
            encoding: u32,
            is_external_representation: bool,
        ) -> CFStringRef;
        fn CFStringGetLength(the_string: CFStringRef) -> isize;
        fn CFStringGetMaximumSizeForEncoding(length: isize, encoding: u32) -> isize;
        fn CFStringGetCString(
            the_string: CFStringRef,
            buffer: *mut u8,
            buffer_size: isize,
            encoding: u32,
        ) -> bool;
        fn CFArrayCreate(
            allocator: *const c_void,
            values: *const CFTypeRef,
            count: isize,
            callbacks: *const c_void,
        ) -> CFArrayRef;
        fn CFArrayGetCount(the_array: CFArrayRef) -> isize;
        fn CFArrayGetValueAtIndex(the_array: CFArrayRef, idx: isize) -> CFTypeRef;
        fn CFDictionaryGetValue(the_dict: CFDictionaryRef, key: CFTypeRef) -> CFTypeRef;
        fn CFNumberGetValue(
            number: CFTypeRef,
            the_type: isize,
            value_ptr: *mut c_void,
        ) -> bool;
    }

    #[link(name = "CoreGraphics", kind = "framework")]
    extern "C" {
        fn CGWindowListCopyWindowInfo(option: u32, relative_to_window: u32) -> CFArrayRef;
        fn CGWarpMouseCursorPosition(new_cursor_position: CGPoint) -> i32;
        fn CGAssociateMouseAndMouseCursorPosition(connected: bool) -> i32;
        fn CGEventCreate(source: CFTypeRef) -> CFTypeRef;
        fn CGEventGetLocation(event: CFTypeRef) -> CGPoint;
        fn CGEventCreateMouseEvent(
            source: CFTypeRef,
            mouse_type: u32,
            mouse_cursor_position: CGPoint,
            mouse_button: u32,
        ) -> CFTypeRef;
        fn CGEventCreateScrollWheelEvent2(
            source: CFTypeRef,
            units: u32,
            wheel_count: u32,
            wheel1: i32,
            wheel2: i32,
            wheel3: i32,
        ) -> CFTypeRef;
        fn CGEventSetLocation(event: CFTypeRef, location: CGPoint);
        fn CGEventSetIntegerValueField(event: CFTypeRef, field: u32, value: i64);
        fn CGEventSetFlags(event: CFTypeRef, flags: u64);
        fn CGEventCreateKeyboardEvent(
            source: CFTypeRef,
            virtual_key: u16,
            key_down: bool,
        ) -> CFTypeRef;
        fn CGEventPost(tap: u32, event: CFTypeRef);
    }

    #[link(name = "ApplicationServices", kind = "framework")]
    extern "C" {
        static kAXTrustedCheckOptionPrompt: CFStringRef;
        fn AXIsProcessTrusted() -> bool;
        fn AXIsProcessTrustedWithOptions(options: CFDictionaryRef) -> bool;
        fn AXUIElementGetTypeID() -> usize;
        fn AXUIElementCreateSystemWide() -> CFTypeRef;
        fn AXUIElementCreateApplication(pid: i32) -> CFTypeRef;
        fn AXUIElementCopyElementAtPosition(
            application: CFTypeRef,
            x: f32,
            y: f32,
            element: *mut CFTypeRef,
        ) -> i32;
        fn AXUIElementCopyAttributeValue(
            element: CFTypeRef,
            attribute: CFStringRef,
            value: *mut CFTypeRef,
        ) -> i32;
        fn AXUIElementCopyMultipleAttributeValues(
            element: CFTypeRef,
            attributes: CFArrayRef,
            options: u32,
            values: *mut CFArrayRef,
        ) -> i32;
        fn AXUIElementSetAttributeValue(
            element: CFTypeRef,
            attribute: CFStringRef,
            value: CFTypeRef,
        ) -> i32;
        fn AXUIElementPerformAction(element: CFTypeRef, action: CFStringRef) -> i32;
        fn AXUIElementCopyActionNames(element: CFTypeRef, names: *mut CFTypeRef) -> i32;
        fn AXUIElementSetMessagingTimeout(element: CFTypeRef, timeout_in_seconds: f32) -> i32;
        fn AXValueGetTypeID() -> usize;
        fn AXValueGetValue(value: CFTypeRef, the_type: u32, value_ptr: *mut c_void) -> bool;
    }

    /// Owned CoreFoundation / AXUIElement reference released automatically on drop.
    struct CfRef(CFTypeRef);

    unsafe impl Send for CfRef {}

    impl CfRef {
        unsafe fn wrap_owned(ptr: CFTypeRef) -> Option<Self> {
            if ptr.is_null() {
                None
            } else {
                Some(Self(ptr))
            }
        }

        unsafe fn retain(ptr: CFTypeRef) -> Option<Self> {
            if ptr.is_null() {
                None
            } else {
                CFRetain(ptr);
                Some(Self(ptr))
            }
        }

        fn as_ptr(&self) -> CFTypeRef {
            self.0
        }
    }

    impl Drop for CfRef {
        fn drop(&mut self) {
            unsafe {
                CFRelease(self.0);
            }
        }
    }

    fn cf_str(text: &str) -> CfRef {
        unsafe {
            let ptr = CFStringCreateWithBytes(
                ptr::null(),
                text.as_ptr(),
                text.len() as isize,
                K_CF_STRING_ENCODING_UTF8,
                false,
            );
            CfRef(ptr)
        }
    }

    unsafe fn cf_to_string(ptr: CFTypeRef) -> Option<String> {
        if ptr.is_null() || CFGetTypeID(ptr) != CFStringGetTypeID() {
            return None;
        }
        let len = CFStringGetLength(ptr);
        if len == 0 {
            return Some(String::new());
        }
        let max_bytes = CFStringGetMaximumSizeForEncoding(len, K_CF_STRING_ENCODING_UTF8) + 1;
        if max_bytes <= 0 || max_bytes > 1024 * 1024 {
            return None;
        }
        let mut buf = vec![0u8; max_bytes as usize];
        if CFStringGetCString(ptr, buf.as_mut_ptr(), max_bytes, K_CF_STRING_ENCODING_UTF8) {
            let nul = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
            buf.truncate(nul);
            Some(String::from_utf8_lossy(&buf).into_owned())
        } else {
            None
        }
    }

    unsafe fn cf_to_i32(ptr: CFTypeRef) -> Option<i32> {
        if ptr.is_null() || CFGetTypeID(ptr) != CFNumberGetTypeID() {
            return None;
        }
        let mut val: i32 = 0;
        if CFNumberGetValue(ptr, K_CF_NUMBER_SINT32_TYPE, (&mut val as *mut i32).cast()) {
            Some(val)
        } else {
            None
        }
    }

    unsafe fn cf_to_f64(ptr: CFTypeRef) -> Option<f64> {
        if ptr.is_null() || CFGetTypeID(ptr) != CFNumberGetTypeID() {
            return None;
        }
        let mut val: f64 = 0.0;
        if CFNumberGetValue(ptr, K_CF_NUMBER_FLOAT64_TYPE, (&mut val as *mut f64).cast()) {
            Some(val)
        } else {
            None
        }
    }

    unsafe fn dict_val(dict: CFDictionaryRef, key: &str) -> CFTypeRef {
        let k = cf_str(key);
        CFDictionaryGetValue(dict, k.as_ptr())
    }

    unsafe fn ax_copy_attr(el: CFTypeRef, attr: &str) -> Option<CfRef> {
        let key = cf_str(attr);
        let mut out: CFTypeRef = ptr::null();
        let err = AXUIElementCopyAttributeValue(el, key.as_ptr(), &mut out);
        if err == K_AX_ERROR_SUCCESS {
            CfRef::wrap_owned(out)
        } else {
            None
        }
    }

    unsafe fn ax_string_attr(el: CFTypeRef, attr: &str) -> Option<String> {
        let val = ax_copy_attr(el, attr)?;
        cf_to_string(val.as_ptr()).filter(|s| !s.trim().is_empty())
    }

    unsafe fn ax_actions(el: CFTypeRef) -> Vec<String> {
        let mut out: CFTypeRef = ptr::null();
        if AXUIElementCopyActionNames(el, &mut out) != K_AX_ERROR_SUCCESS {
            return Vec::new();
        }
        let Some(arr) = CfRef::wrap_owned(out) else {
            return Vec::new();
        };
        if CFGetTypeID(arr.as_ptr()) != CFArrayGetTypeID() {
            return Vec::new();
        }
        let count = CFArrayGetCount(arr.as_ptr());
        let mut result = Vec::new();
        for i in 0..count {
            if let Some(name) = cf_to_string(CFArrayGetValueAtIndex(arr.as_ptr(), i)) {
                result.push(name);
            }
        }
        result
    }

    pub fn frontmost_app() -> Option<(i32, String)> {
        objc2::rc::autoreleasepool(|_| unsafe {
            let ws: *mut AnyObject = msg_send![class!(NSWorkspace), sharedWorkspace];
            if ws.is_null() {
                return None;
            }
            let app: *mut AnyObject = msg_send![ws, frontmostApplication];
            if app.is_null() {
                return None;
            }
            let pid: i32 = msg_send![app, processIdentifier];
            let name: *mut NSString = msg_send![app, localizedName];
            let name_str = if name.is_null() {
                String::new()
            } else {
                (&*name).to_string()
            };
            Some((pid, name_str))
        })
    }

    pub fn activate_pid(pid: i32) -> Result<()> {
        objc2::rc::autoreleasepool(|_| unsafe {
            let app: *mut AnyObject = msg_send![
                class!(NSRunningApplication),
                runningApplicationWithProcessIdentifier: pid
            ];
            if app.is_null() {
                bail!("No running application with pid {pid}");
            }
            let hidden: bool = msg_send![app, isHidden];
            if hidden {
                let _: bool = msg_send![app, unhide];
            }
            // NSApplicationActivateIgnoringOtherApps = 1 << 1
            let ok: bool = msg_send![app, activateWithOptions: 2usize];
            if !ok {
                bail!("macOS refused to activate pid {pid}");
            }
            Ok(())
        })
    }

    fn running_apps_with_policy(include_accessory: bool) -> Vec<RunningAppRecord> {
        let self_pid = std::process::id() as i32;
        objc2::rc::autoreleasepool(|_| unsafe {
            let ws: *mut AnyObject = msg_send![class!(NSWorkspace), sharedWorkspace];
            if ws.is_null() {
                return Vec::new();
            }
            let apps: *mut NSArray<AnyObject> = msg_send![ws, runningApplications];
            if apps.is_null() {
                return Vec::new();
            }
            let mut result = Vec::new();
            for app in (&*apps).iter() {
                let pid: i32 = msg_send![&*app, processIdentifier];
                if pid <= 0 || pid == self_pid {
                    continue;
                }
                // NSApplicationActivationPolicyRegular = 0, Accessory = 1
                let policy: isize = msg_send![&*app, activationPolicy];
                let allowed = policy == 0 || (include_accessory && policy == 1);
                if !allowed {
                    continue;
                }
                let name: *mut NSString = msg_send![&*app, localizedName];
                let app_name = if name.is_null() {
                    String::new()
                } else {
                    (&*name).to_string()
                };
                if app_name.is_empty() {
                    continue;
                }
                let bundle: *mut NSString = msg_send![&*app, bundleIdentifier];
                let bundle_id = if bundle.is_null() {
                    String::new()
                } else {
                    (&*bundle).to_string()
                };
                let hidden: bool = msg_send![&*app, isHidden];
                result.push(RunningAppRecord {
                    app_name,
                    bundle_id,
                    pid,
                    hidden,
                });
            }
            result
        })
    }

    /// Fast (<= 25ms wall-clock budgeted) AX query locating the exact left `x` edge of the
    /// right-hand message/content pane via `AXSplitGroup`/`AXSplitter` or rightmost wide
    /// `AXScrollArea` (`width >= 35%` of window, `x >= 25%` of window).
    pub fn query_right_pane_left_edge_for_pid(pid: i32, window_rect: ScreenRect) -> Option<f64> {
        if pid <= 0 || !window_rect.is_valid() || !unsafe { AXIsProcessTrusted() } {
            return None;
        }
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(25);
        unsafe {
            let app_el = CfRef::wrap_owned(AXUIElementCreateApplication(pid))?;
            AXUIElementSetMessagingTimeout(app_el.as_ptr(), 0.025);
            let win = ax_copy_attr(app_el.as_ptr(), "AXFocusedWindow").or_else(|| {
                let arr = ax_copy_attr(app_el.as_ptr(), "AXWindows")?;
                if CFGetTypeID(arr.as_ptr()) != CFArrayGetTypeID()
                    || CFArrayGetCount(arr.as_ptr()) <= 0
                {
                    return None;
                }
                CfRef::retain(CFArrayGetValueAtIndex(arr.as_ptr(), 0))
            })?;

            let mut best_splitter_right: Option<f64> = None;
            let mut best_scroll_x: Option<f64> = None;
            let mut queue: VecDeque<(CfRef, usize)> = VecDeque::new();
            queue.push_back((win, 0));
            let mut visited = 0usize;

            while let Some((node, depth)) = queue.pop_front() {
                visited += 1;
                if visited > 120 || std::time::Instant::now() >= deadline {
                    break;
                }
                let role = ax_string_attr(node.as_ptr(), "AXRole").unwrap_or_default();
                if role == "AXSplitter" {
                    if let Some(r) = ax_element_rect(node.as_ptr()).filter(ScreenRect::is_valid) {
                        let rel_x = (r.x - window_rect.x) / window_rect.width.max(1.0);
                        if (0.22..=0.65).contains(&rel_x)
                            && r.height >= window_rect.height * 0.45
                        {
                            let edge = r.right();
                            if best_splitter_right.is_none_or(|prev| edge > prev) {
                                best_splitter_right = Some(edge);
                            }
                        }
                    }
                } else if role == "AXScrollArea" {
                    if let Some(r) = ax_element_rect(node.as_ptr()).filter(ScreenRect::is_valid) {
                        let rel_x = (r.x - window_rect.x) / window_rect.width.max(1.0);
                        let rel_w = r.width / window_rect.width.max(1.0);
                        if rel_x >= 0.25
                            && rel_w >= 0.35
                            && r.height >= window_rect.height * 0.45
                            && best_scroll_x.is_none_or(|prev| r.x > prev)
                        {
                            best_scroll_x = Some(r.x);
                        }
                    }
                }

                if depth < 6 {
                    if let Some(children) = ax_copy_attr(node.as_ptr(), "AXChildren") {
                        if CFGetTypeID(children.as_ptr()) == CFArrayGetTypeID() {
                            let count = CFArrayGetCount(children.as_ptr()).min(30);
                            for i in 0..count {
                                if std::time::Instant::now() >= deadline {
                                    break;
                                }
                                let child = CFArrayGetValueAtIndex(children.as_ptr(), i);
                                if !child.is_null() && CFGetTypeID(child) == AXUIElementGetTypeID()
                                {
                                    if let Some(retained) = CfRef::retain(child) {
                                        queue.push_back((retained, depth + 1));
                                    }
                                }
                            }
                        }
                    }
                }
            }

            best_splitter_right.or(best_scroll_x)
        }
    }

    pub fn locate_menu_bar_clock_ax(display_bounds: ScreenRect) -> Option<ScreenRect> {
        let mut candidate_pids: Vec<i32> = Vec::new();
        objc2::rc::autoreleasepool(|_| unsafe {
            let ws: *mut AnyObject = msg_send![class!(NSWorkspace), sharedWorkspace];
            if ws.is_null() {
                return;
            }
            let apps: *mut NSArray<AnyObject> = msg_send![ws, runningApplications];
            if apps.is_null() {
                return;
            }
            for app in (&*apps).iter() {
                let bundle: *mut NSString = msg_send![&*app, bundleIdentifier];
                let Some(bid) = bundle.as_ref().map(ToString::to_string) else {
                    continue;
                };
                if matches!(
                    bid.to_ascii_lowercase().as_str(),
                    "com.apple.menubaragent"
                        | "com.apple.controlcenter"
                        | "com.apple.systemuiserver"
                ) {
                    let pid: i32 = msg_send![&*app, processIdentifier];
                    if pid > 0 && !candidate_pids.contains(&pid) {
                        candidate_pids.push(pid);
                    }
                }
            }
        });

        unsafe {
            let mut best: Option<ScreenRect> = None;
            let mut check_item = |elem: CFTypeRef| {
                let Some(rect) = ax_element_rect_min(elem, 6.0) else {
                    return;
                };
                if !is_valid_menu_bar_clock_rect(rect, display_bounds) {
                    return;
                }
                let identifier = ax_string_attr(elem, "AXIdentifier").unwrap_or_default();
                let description = ax_string_attr(elem, "AXDescription").unwrap_or_default();
                let title = ax_string_attr(elem, "AXTitle").unwrap_or_default();
                let value = ax_string_attr(elem, "AXValue").unwrap_or_default();
                if is_clock_menu_item(&identifier, &description, &title, &value) {
                    // Prefer the rightmost matching clock item on this display.
                    if best.is_none_or(|prev| rect.x > prev.x) {
                        best = Some(rect);
                    }
                }
            };
            for pid in candidate_pids {
                let Some(app_el) = CfRef::wrap_owned(AXUIElementCreateApplication(pid)) else {
                    continue;
                };
                AXUIElementSetMessagingTimeout(app_el.as_ptr(), 0.12);
                for bar_attr in ["AXExtrasMenuBar", "AXMenuBar"] {
                    let Some(bar) = ax_copy_attr(app_el.as_ptr(), bar_attr) else {
                        continue;
                    };
                    let Some(children) = ax_copy_attr(bar.as_ptr(), "AXChildren") else {
                        continue;
                    };
                    if CFGetTypeID(children.as_ptr()) != CFArrayGetTypeID() {
                        continue;
                    }
                    let count = CFArrayGetCount(children.as_ptr()).min(48);
                    for i in 0..count {
                        let child = CFArrayGetValueAtIndex(children.as_ptr(), i);
                        if child.is_null() || CFGetTypeID(child) != AXUIElementGetTypeID() {
                            continue;
                        }
                        check_item(child);
                        // macOS MenuBarAgent wraps each AXMenuBarItem inside an AXGroup container.
                        if let Some(sub_children) = ax_copy_attr(child, "AXChildren") {
                            if CFGetTypeID(sub_children.as_ptr()) == CFArrayGetTypeID() {
                                let sub_count = CFArrayGetCount(sub_children.as_ptr()).min(12);
                                for j in 0..sub_count {
                                    let sub = CFArrayGetValueAtIndex(sub_children.as_ptr(), j);
                                    if !sub.is_null() && CFGetTypeID(sub) == AXUIElementGetTypeID() {
                                        check_item(sub);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if best.is_some() {
                return best;
            }

            // Secondary-display fallback: probe the top-right menu-bar strip directly via
            // system-wide AX hit-test (never moves the mouse).
            let sys = CfRef::wrap_owned(AXUIElementCreateSystemWide())?;
            AXUIElementSetMessagingTimeout(sys.as_ptr(), 0.08);
            let probe_y = (display_bounds.y + 12.0) as f32;
            for offset in [32.0, 72.0, 118.0] {
                let probe_x = (display_bounds.right() - offset).max(display_bounds.x + 12.0) as f32;
                let mut hit: CFTypeRef = std::ptr::null();
                if AXUIElementCopyElementAtPosition(sys.as_ptr(), probe_x, probe_y, &mut hit)
                    != K_AX_ERROR_SUCCESS
                    || hit.is_null()
                {
                    continue;
                }
                let Some(hit_ref) = CfRef::wrap_owned(hit) else {
                    continue;
                };
                let role = ax_string_attr(hit_ref.as_ptr(), "AXRole").unwrap_or_default();
                if role != "AXMenuBarItem" {
                    continue;
                }
                let Some(rect) = ax_element_rect_min(hit_ref.as_ptr(), 6.0) else {
                    continue;
                };
                if !is_valid_menu_bar_clock_rect(rect, display_bounds) {
                    continue;
                }
                let identifier = ax_string_attr(hit_ref.as_ptr(), "AXIdentifier").unwrap_or_default();
                let description =
                    ax_string_attr(hit_ref.as_ptr(), "AXDescription").unwrap_or_default();
                let title = ax_string_attr(hit_ref.as_ptr(), "AXTitle").unwrap_or_default();
                let value = ax_string_attr(hit_ref.as_ptr(), "AXValue").unwrap_or_default();
                if is_clock_menu_item(&identifier, &description, &title, &value) {
                    return Some(rect);
                }
            }
            None
        }
    }

    pub fn running_regular_apps() -> Vec<RunningAppRecord> {
        running_apps_with_policy(false)
    }

    fn cg_windows(option: u32) -> Vec<RawWindowRecord> {
        let self_pid = std::process::id() as i32;
        unsafe {
            let raw = CGWindowListCopyWindowInfo(option, 0);
            let Some(arr) = CfRef::wrap_owned(raw) else {
                return Vec::new();
            };
            let count = CFArrayGetCount(arr.as_ptr());
            let mut windows = Vec::new();
            for i in 0..count {
                let dict = CFArrayGetValueAtIndex(arr.as_ptr(), i);
                if dict.is_null() || CFGetTypeID(dict) != CFDictionaryGetTypeID() {
                    continue;
                }
                let layer = cf_to_i32(dict_val(dict, "kCGWindowLayer")).unwrap_or(-1);
                if layer != 0 {
                    continue;
                }
                let pid = cf_to_i32(dict_val(dict, "kCGWindowOwnerPID")).unwrap_or(0);
                if pid <= 0 || pid == self_pid {
                    continue;
                }
                let Some(app_name) = cf_to_string(dict_val(dict, "kCGWindowOwnerName")) else {
                    continue;
                };
                if app_name.is_empty() {
                    continue;
                }
                let window_id = cf_to_i32(dict_val(dict, "kCGWindowNumber")).unwrap_or(0) as u32;
                if window_id == 0 {
                    continue;
                }
                let bounds = dict_val(dict, "kCGWindowBounds");
                if !bounds.is_null() && CFGetTypeID(bounds) == CFDictionaryGetTypeID() {
                    let w = cf_to_f64(dict_val(bounds, "Width")).unwrap_or(0.0);
                    let h = cf_to_f64(dict_val(bounds, "Height")).unwrap_or(0.0);
                    if w < 50.0 || h < 50.0 {
                        continue;
                    }
                }
                let title = cf_to_string(dict_val(dict, "kCGWindowName")).unwrap_or_default();
                windows.push(RawWindowRecord {
                    app_name,
                    pid,
                    window_id,
                    title,
                });
            }
            windows
        }
    }

    pub fn list_windows() -> Result<Vec<WindowInfo>> {
        let front_pid = frontmost_app().map(|(pid, _)| pid).unwrap_or(-1);
        let running = running_regular_apps();
        let on_screen: std::collections::HashSet<u32> = cg_windows(
            K_CG_WINDOW_LIST_OPTION_ON_SCREEN_ONLY | K_CG_WINDOW_LIST_EXCLUDE_DESKTOP_ELEMENTS,
        )
        .into_iter()
        .map(|w| w.window_id)
        .collect();
        let all = cg_windows(K_CG_WINDOW_LIST_OPTION_ALL | K_CG_WINDOW_LIST_EXCLUDE_DESKTOP_ELEMENTS);
        Ok(merge_running_apps_and_windows(
            &running, &all, &on_screen, front_pid,
        ))
    }

    /// Returns on-screen layer-0 windows in macOS front-to-back z-order (excluding Chief's PID).
    pub fn on_screen_windows_ordered() -> Result<Vec<WindowInfo>> {
        let front_pid = frontmost_app().map(|(pid, _)| pid).unwrap_or(-1);
        let running = running_apps_with_policy(true);
        let app_by_pid: HashMap<i32, &RunningAppRecord> =
            running.iter().map(|a| (a.pid, a)).collect();
        let on_screen = cg_windows(
            K_CG_WINDOW_LIST_OPTION_ON_SCREEN_ONLY | K_CG_WINDOW_LIST_EXCLUDE_DESKTOP_ELEMENTS,
        );
        let mut out = Vec::with_capacity(on_screen.len());
        for win in on_screen {
            let app = app_by_pid.get(&win.pid).copied();
            let app_name = app
                .map(|a| a.app_name.clone())
                .filter(|n| !n.is_empty())
                .unwrap_or(win.app_name);
            let hidden = app.is_some_and(|a| a.hidden);
            out.push(WindowInfo {
                app_name,
                pid: win.pid,
                window_id: win.window_id,
                title: win.title,
                is_frontmost: win.pid == front_pid,
                on_current_space: !hidden,
                hidden,
                has_window: true,
            });
        }
        Ok(out)
    }

    fn cg_window_bounds_for_pid(pid: i32, option: u32) -> Option<ScreenRect> {
        unsafe {
            let raw = CGWindowListCopyWindowInfo(option, 0);
            let arr = CfRef::wrap_owned(raw)?;
            let count = CFArrayGetCount(arr.as_ptr());
            for i in 0..count {
                let dict = CFArrayGetValueAtIndex(arr.as_ptr(), i);
                if dict.is_null() || CFGetTypeID(dict) != CFDictionaryGetTypeID() {
                    continue;
                }
                let layer = cf_to_i32(dict_val(dict, "kCGWindowLayer")).unwrap_or(-1);
                if layer != 0 {
                    continue;
                }
                if cf_to_i32(dict_val(dict, "kCGWindowOwnerPID")).unwrap_or(0) != pid {
                    continue;
                }
                let bounds = dict_val(dict, "kCGWindowBounds");
                if bounds.is_null() || CFGetTypeID(bounds) != CFDictionaryGetTypeID() {
                    continue;
                }
                let rect = ScreenRect {
                    x: cf_to_f64(dict_val(bounds, "X")).unwrap_or(0.0),
                    y: cf_to_f64(dict_val(bounds, "Y")).unwrap_or(0.0),
                    width: cf_to_f64(dict_val(bounds, "Width")).unwrap_or(0.0),
                    height: cf_to_f64(dict_val(bounds, "Height")).unwrap_or(0.0),
                };
                if rect.width < 120.0 || rect.height < 120.0 {
                    continue;
                }
                // CGWindowListCopyWindowInfo returns windows in front-to-back z-order;
                // return the frontmost eligible layer-0 window rather than the largest one.
                return Some(rect);
            }
            None
        }
    }

    pub fn window_bounds_for_window_id(window_id: u32) -> Option<ScreenRect> {
        if window_id == 0 {
            return None;
        }
        unsafe {
            let raw = CGWindowListCopyWindowInfo(
                K_CG_WINDOW_LIST_OPTION_ALL | K_CG_WINDOW_LIST_EXCLUDE_DESKTOP_ELEMENTS,
                0,
            );
            let arr = CfRef::wrap_owned(raw)?;
            let count = CFArrayGetCount(arr.as_ptr());
            for i in 0..count {
                let dict = CFArrayGetValueAtIndex(arr.as_ptr(), i);
                if dict.is_null() || CFGetTypeID(dict) != CFDictionaryGetTypeID() {
                    continue;
                }
                let wid = cf_to_i32(dict_val(dict, "kCGWindowNumber")).unwrap_or(0) as u32;
                if wid != window_id {
                    continue;
                }
                let bounds = dict_val(dict, "kCGWindowBounds");
                if bounds.is_null() || CFGetTypeID(bounds) != CFDictionaryGetTypeID() {
                    continue;
                }
                let rect = ScreenRect {
                    x: cf_to_f64(dict_val(bounds, "X")).unwrap_or(0.0),
                    y: cf_to_f64(dict_val(bounds, "Y")).unwrap_or(0.0),
                    width: cf_to_f64(dict_val(bounds, "Width")).unwrap_or(0.0),
                    height: cf_to_f64(dict_val(bounds, "Height")).unwrap_or(0.0),
                };
                if rect.is_valid() {
                    return Some(rect);
                }
            }
            None
        }
    }

    unsafe fn ax_element_rect_min(el: CFTypeRef, min_dim: f64) -> Option<ScreenRect> {
        let pos_val = ax_copy_attr(el, "AXPosition")?;
        let size_val = ax_copy_attr(el, "AXSize")?;
        decode_ax_rect(pos_val.as_ptr(), size_val.as_ptr(), min_dim)
    }

    unsafe fn decode_ax_rect(
        pos_val: CFTypeRef, size_val: CFTypeRef, min_dim: f64,
    ) -> Option<ScreenRect> {
        if pos_val.is_null() || size_val.is_null()
            || CFGetTypeID(pos_val) != AXValueGetTypeID()
            || CFGetTypeID(size_val) != AXValueGetTypeID()
        {
            return None;
        }
        let mut pt = CGPoint::default();
        let mut sz = CGSize::default();
        let ok_pos = AXValueGetValue(
            pos_val,
            K_AX_VALUE_CGPOINT_TYPE,
            (&mut pt as *mut CGPoint).cast(),
        );
        let ok_size = AXValueGetValue(
            size_val,
            K_AX_VALUE_CGSIZE_TYPE,
            (&mut sz as *mut CGSize).cast(),
        );
        if !ok_pos || !ok_size {
            return None;
        }
        let rect = ScreenRect {
            x: pt.x,
            y: pt.y,
            width: sz.width,
            height: sz.height,
        };
        if rect.x.is_finite()
            && rect.y.is_finite()
            && rect.width.is_finite()
            && rect.height.is_finite()
            && rect.width >= min_dim
            && rect.height >= min_dim
        {
            Some(rect)
        } else {
            None
        }
    }

    unsafe fn ax_element_rect(el: CFTypeRef) -> Option<ScreenRect> {
        ax_element_rect_min(el, 20.0)
    }

    /// Strictly time-budgeted (`<= budget_ms`) shallow (`max_depth`) BFS over `pid`'s focused
    /// window collecting interactive controls (`AXButton`, `AXTextField`, `AXLink`, `AXTab`,
    /// `AXMenuItem`, `AXCheckBox`, `AXPopUpButton`, etc.) without ever hanging on heavy Electron/Qt/Chrome trees.
    pub fn query_interactive_elements_budgeted(
        pid: i32,
        budget_ms: u64,
        max_depth: usize,
        max_elements: usize,
        matches_label: impl Fn(&str) -> bool,
    ) -> InteractiveAxQueryResult {
        use std::time::{Duration, Instant};

        let started = Instant::now();
        let budget = Duration::from_millis(budget_ms.clamp(5, 300));
        let deadline = started + budget;
        /// Branches re-read because the app replaced them during the walk (a page clock needs one
        /// or two). Past this the tree is changing too fast to trust.
        const MAX_REFRESHES: usize = 24;

        let mut out = InteractiveAxQueryResult::default();
        if pid <= 0 || !unsafe { AXIsProcessTrusted() } {
            out.elapsed_ms = started.elapsed().as_millis() as u64;
            return out;
        }

        unsafe {
            let Some(app_el) = CfRef::wrap_owned(AXUIElementCreateApplication(pid)) else {
                out.elapsed_ms = started.elapsed().as_millis() as u64;
                return out;
            };
            // Keep per-IPC messaging timeout strictly under the overall budget.
            let _ = AXUIElementSetMessagingTimeout(app_el.as_ptr(), 0.025);
            // Enable AXEnhancedUserInterface / AXManualAccessibility once per browser/Electron PID
            // so web DOM `aria-label` / `AXDescription` icon buttons are exposed to ScreenIndex.
            ensure_enhanced_ax_for_pid(pid, app_el.as_ptr());

            let win = ax_copy_attr(app_el.as_ptr(), "AXFocusedWindow").or_else(|| {
                if Instant::now() >= deadline {
                    return None;
                }
                let arr = ax_copy_attr(app_el.as_ptr(), "AXWindows")?;
                if CFGetTypeID(arr.as_ptr()) != CFArrayGetTypeID()
                    || CFArrayGetCount(arr.as_ptr()) <= 0
                {
                    return None;
                }
                CfRef::retain(CFArrayGetValueAtIndex(arr.as_ptr(), 0))
            });
            let Some(win) = win else {
                out.elapsed_ms = started.elapsed().as_millis() as u64;
                out.timed_out = Instant::now() >= deadline;
                return out;
            };
            let _ = AXUIElementSetMessagingTimeout(win.as_ptr(), 0.025);

            out.window_title = ax_string_attr(win.as_ptr(), "AXTitle");
            out.window_rect = ax_element_rect(win.as_ptr());

            // Batch traversal and labels. Read geometry after filtering by role and label
            // so direct highlighting avoids layout queries on unrelated Chromium nodes.
            let attribute_names = [
                "AXRole", "AXHidden", "AXChildren",
                "AXDescription", "AXTitle", "AXPlaceholderValue", "AXHelp",
            ].map(cf_str);
            let names = attribute_names.each_ref().map(CfRef::as_ptr);
            let Some(attributes) = CfRef::wrap_owned(CFArrayCreate(
                ptr::null(), names.as_ptr(), names.len() as isize, &kCFTypeArrayCallBacks,
            )) else {
                return out;
            };

            let ax_type_id = AXUIElementGetTypeID();
            let mut tree = super::WalkTree::default();
            let mut nodes: Vec<(CfRef, usize, Option<ScreenRect>)> = vec![(win, 0, out.window_rect)];
            let mut queue = VecDeque::from([tree.add(None)]);
            let mut found: Vec<(usize, InteractiveAxElement)> = Vec::new();
            let mut refreshes = 0usize;
            let mut visited = 0usize;
            let depth_cap = max_depth.min(16);
            let elem_cap = max_elements.min(120);
            let check_hit_test = enhanced_ax_pids()
                .lock()
                .map(|s| s.contains(&pid))
                .unwrap_or(false);

            while let Some(at) = queue.pop_front() {
                if !tree.is_live(at) {
                    continue;
                }
                let (node, depth, clip_rect) = (nodes[at].0.as_ptr(), nodes[at].1, nodes[at].2);
                if Instant::now() >= deadline {
                    out.timed_out = true;
                    break;
                }
                visited += 1;
                if visited > 700 || found.len() >= elem_cap {
                    out.truncated = true;
                    break;
                }
                let _ = AXUIElementSetMessagingTimeout(node, 0.025);

                let mut values: CFArrayRef = ptr::null();
                let status = AXUIElementCopyMultipleAttributeValues(
                    node, attributes.as_ptr(), 0, &mut values,
                );
                if status == K_AX_ERROR_INVALID_UI_ELEMENT {
                    // Its parent holds the replacement, unless the parent is gone too: then the
                    // next pass climbs one more level.
                    match tree.parent(at) {
                        Some(parent) if refreshes < MAX_REFRESHES => {
                            refreshes += 1;
                            tree.refresh(parent);
                            found.retain(|(origin, _)| *origin != parent && tree.is_live(*origin));
                            queue.push_front(parent);
                        }
                        _ => out.changed_midway = true,
                    }
                    continue;
                }
                if status != K_AX_ERROR_SUCCESS {
                    tracing::debug!(status, depth, "AX node did not answer");
                    out.truncated = true;
                    continue;
                }
                let Some(values) = CfRef::wrap_owned(values) else {
                    out.truncated = true;
                    continue;
                };
                if CFArrayGetCount(values.as_ptr()) != names.len() as isize {
                    out.truncated = true;
                    continue;
                }
                let value = |index| CFArrayGetValueAtIndex(values.as_ptr(), index);
                if value(1) == kCFBooleanTrue {
                    continue;
                }

                let role = cf_to_string(value(0)).unwrap_or_default();
                let mut child_clip = clip_rect;
                if matches!(role.as_str(), "AXScrollArea" | "AXWebArea") {
                    if let Some(area_rect) = ax_element_rect(node) {
                        if role == "AXWebArea" && out.web_area.is_none_or(|held| held.area() < area_rect.area()) {
                            out.web_area = Some(area_rect);
                        }
                        child_clip = match child_clip {
                            Some(prev) => intersect_screen_rects(prev, area_rect).or(Some(prev)),
                            None => Some(area_rect),
                        };
                    }
                }

                if is_companion_interactive_role(&role) {
                    let [desc, title, placeholder, help] = [3, 4, 5, 6]
                        .map(|index| cf_to_string(value(index)));
                    let combined = combine_ax_label_parts(
                        desc.as_deref(), title.as_deref(), placeholder.as_deref(), help.as_deref(),
                    );
                    let label = if combined.is_empty() {
                        role.strip_prefix("AX").unwrap_or(&role).to_ascii_lowercase()
                    } else {
                        combined
                    };
                    if matches_label(&label) {
                        let role = if matches!(role.as_str(), "AXTextField" | "AXComboBox")
                            && ax_string_attr(node, "AXSubrole").as_deref() == Some("AXSearchField")
                        {
                            "AXSearchField".to_owned()
                        } else {
                            role
                        };
                        if let Some(rect) = ax_element_rect_min(node, 8.0) {
                            if is_visible_ax_candidate_rect(rect, clip_rect)
                                && (!check_hit_test
                                    || deadline.saturating_duration_since(Instant::now())
                                        < Duration::from_millis(4)
                                    || verify_ax_node_not_occluded_raw(app_el.as_ptr(), node, rect))
                            {
                                found.push((at, InteractiveAxElement { role, label, rect }));
                            }
                        }
                    }
                }

                let children = value(2);
                if depth < depth_cap && !children.is_null()
                    && CFGetTypeID(children) == CFArrayGetTypeID()
                {
                    let total = CFArrayGetCount(children);
                    let count = total.min(48);
                    out.truncated |= total > count;
                    for i in 0..count {
                        if Instant::now() >= deadline {
                            out.timed_out = true;
                            break;
                        }
                        let child = CFArrayGetValueAtIndex(children, i);
                        if !child.is_null() && CFGetTypeID(child) == ax_type_id {
                            if let Some(child) = CfRef::retain(child) {
                                nodes.push((child, depth + 1, child_clip));
                                queue.push_back(tree.add(Some(at)));
                            }
                        }
                    }
                }
            }
            out.elements = found.into_iter().map(|(_, element)| element).collect();
        }

        out.truncated |= out.timed_out;
        out.elapsed_ms = started.elapsed().as_millis() as u64;
        out
    }

    unsafe fn verify_ax_node_not_occluded_raw(
        app_el: CFTypeRef,
        candidate_node: CFTypeRef,
        candidate_rect: ScreenRect,
    ) -> bool {
        let cx = (candidate_rect.x + candidate_rect.width * 0.5) as f32;
        let cy = (candidate_rect.y + candidate_rect.height * 0.5) as f32;
        let mut hit: CFTypeRef = ptr::null();
        if AXUIElementCopyElementAtPosition(app_el, cx, cy, &mut hit) != K_AX_ERROR_SUCCESS
            || hit.is_null()
        {
            return true;
        }
        let Some(hit_ref) = CfRef::wrap_owned(hit) else {
            return true;
        };
        let _ = AXUIElementSetMessagingTimeout(hit_ref.as_ptr(), 0.025);
        let hit_role = ax_string_attr(hit_ref.as_ptr(), "AXRole").unwrap_or_default();
        // If another window/menu bar is currently over this app during background capture, do not
        // falsely mark the app's own controls as occluded.
        if hit_role == "AXMenuBar" || hit_role == "AXMenuBarItem" {
            return true;
        }
        let mut same_or_related = CFEqual(hit_ref.as_ptr(), candidate_node);
        let hit_parent = ax_copy_attr(hit_ref.as_ptr(), "AXParent");
        if let Some(ref parent) = hit_parent {
            let _ = AXUIElementSetMessagingTimeout(parent.as_ptr(), 0.025);
        }
        if !same_or_related {
            if let Some(ref parent) = hit_parent {
                if CFEqual(parent.as_ptr(), candidate_node) {
                    same_or_related = true;
                }
            }
        }
        if !same_or_related {
            if let Some(cand_parent) = ax_copy_attr(candidate_node, "AXParent") {
                if CFEqual(cand_parent.as_ptr(), hit_ref.as_ptr()) {
                    same_or_related = true;
                }
            }
        }
        let hit_rect = ax_element_rect_min(hit_ref.as_ptr(), 1.0);
        let hit_parent_rect = hit_parent.as_ref().and_then(|p| ax_element_rect_min(p.as_ptr(), 1.0));
        hit_test_accepts_ax_candidate(candidate_rect, hit_rect, hit_parent_rect, same_or_related)
    }

    pub fn verify_ax_point_not_occluded(pid: i32, candidate_rect: ScreenRect) -> bool {
        if pid <= 0 || !candidate_rect.is_valid() || !unsafe { AXIsProcessTrusted() } {
            return true;
        }
        unsafe {
            let Some(app_el) = CfRef::wrap_owned(AXUIElementCreateApplication(pid)) else {
                return true;
            };
            let _ = AXUIElementSetMessagingTimeout(app_el.as_ptr(), 0.025);
            let cx = (candidate_rect.x + candidate_rect.width * 0.5) as f32;
            let cy = (candidate_rect.y + candidate_rect.height * 0.5) as f32;
            let mut hit: CFTypeRef = ptr::null();
            if AXUIElementCopyElementAtPosition(app_el.as_ptr(), cx, cy, &mut hit)
                != K_AX_ERROR_SUCCESS
                || hit.is_null()
            {
                return true;
            }
            let Some(hit_ref) = CfRef::wrap_owned(hit) else {
                return true;
            };
            let hit_role = ax_string_attr(hit_ref.as_ptr(), "AXRole").unwrap_or_default();
            if hit_role == "AXMenuBar" || hit_role == "AXMenuBarItem" {
                return true;
            }
            let hit_rect = ax_element_rect_min(hit_ref.as_ptr(), 1.0);
            let hit_parent_rect = ax_copy_attr(hit_ref.as_ptr(), "AXParent")
                .and_then(|p| ax_element_rect_min(p.as_ptr(), 1.0));
            hit_test_accepts_ax_candidate(candidate_rect, hit_rect, hit_parent_rect, false)
        }
    }

    fn ax_window_and_scroll_areas(pid: i32) -> (Option<ScreenRect>, Vec<ScreenRect>) {
        if pid <= 0 || !unsafe { AXIsProcessTrusted() } {
            return (None, Vec::new());
        }
        unsafe {
            let Some(app_el) = CfRef::wrap_owned(AXUIElementCreateApplication(pid)) else {
                return (None, Vec::new());
            };
            let _ = AXUIElementSetMessagingTimeout(app_el.as_ptr(), 0.4);
            let manual_key = cf_str("AXManualAccessibility");
            let _ = AXUIElementSetAttributeValue(
                app_el.as_ptr(),
                manual_key.as_ptr(),
                kCFBooleanTrue,
            );

            let win = ax_copy_attr(app_el.as_ptr(), "AXFocusedWindow").or_else(|| {
                let arr = ax_copy_attr(app_el.as_ptr(), "AXWindows")?;
                if CFGetTypeID(arr.as_ptr()) != CFArrayGetTypeID()
                    || CFArrayGetCount(arr.as_ptr()) <= 0
                {
                    return None;
                }
                CfRef::retain(CFArrayGetValueAtIndex(arr.as_ptr(), 0))
            });
            let Some(win) = win else {
                return (None, Vec::new());
            };
            let win_rect = ax_element_rect(win.as_ptr());

            let ax_type_id = AXUIElementGetTypeID();
            let mut queue: VecDeque<(CfRef, usize)> = VecDeque::new();
            queue.push_back((win, 0));
            let mut scroll_areas = Vec::new();
            let mut visited = 0usize;
            while let Some((node, depth)) = queue.pop_front() {
                visited += 1;
                if visited > 450 {
                    break;
                }
                let role = ax_string_attr(node.as_ptr(), "AXRole").unwrap_or_default();
                if role == "AXScrollArea" {
                    if let Some(rect) = ax_element_rect(node.as_ptr()) {
                        scroll_areas.push(rect);
                    }
                }
                if depth < 12 {
                    if let Some(children) = ax_copy_attr(node.as_ptr(), "AXChildren") {
                        if CFGetTypeID(children.as_ptr()) == CFArrayGetTypeID() {
                            let count = CFArrayGetCount(children.as_ptr()).min(64);
                            for i in 0..count {
                                let child = CFArrayGetValueAtIndex(children.as_ptr(), i);
                                if !child.is_null() && CFGetTypeID(child) == ax_type_id {
                                    if let Some(retained) = CfRef::retain(child) {
                                        queue.push_back((retained, depth + 1));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            (win_rect, scroll_areas)
        }
    }

    pub fn window_bounds_for_pid(pid: i32) -> Option<ScreenRect> {
        let cg_rect = cg_window_bounds_for_pid(
            pid,
            K_CG_WINDOW_LIST_OPTION_ON_SCREEN_ONLY | K_CG_WINDOW_LIST_EXCLUDE_DESKTOP_ELEMENTS,
        )
        .or_else(|| {
            cg_window_bounds_for_pid(
                pid,
                K_CG_WINDOW_LIST_OPTION_ALL | K_CG_WINDOW_LIST_EXCLUDE_DESKTOP_ELEMENTS,
            )
        });
        if cg_rect.is_some() {
            return cg_rect;
        }
        ax_window_and_scroll_areas(pid).0
    }

    pub fn focused_text_edit(pid: i32) -> Option<FocusedTextEdit> {
        if pid <= 0 || !unsafe { AXIsProcessTrusted() } {
            return None;
        }
        unsafe {
            let app_el = CfRef::wrap_owned(AXUIElementCreateApplication(pid))?;
            let focused = first_answer(&FOCUS_READ_TIMEOUTS, |timeout| {
                let _ = AXUIElementSetMessagingTimeout(app_el.as_ptr(), timeout);
                ax_copy_attr(app_el.as_ptr(), "AXFocusedUIElement")
            })?;
            let names = [
                "AXRole", "AXPosition", "AXSize", "AXValue", "AXSelectedText", "AXSelectedTextRange",
                "AXSubrole",
            ].map(cf_str);
            let name_refs = names.each_ref().map(CfRef::as_ptr);
            let attrs = CfRef::wrap_owned(CFArrayCreate(
                ptr::null(), name_refs.as_ptr(), name_refs.len() as isize, &kCFTypeArrayCallBacks,
            ))?;
            let mut values: CFArrayRef = ptr::null();
            if AXUIElementCopyMultipleAttributeValues(focused.as_ptr(), attrs.as_ptr(), 0, &mut values)
                != K_AX_ERROR_SUCCESS
            {
                return None;
            }
            let values = CfRef::wrap_owned(values)?;
            if CFArrayGetCount(values.as_ptr()) != name_refs.len() as isize {
                return None;
            }
            let attr = |idx| CFArrayGetValueAtIndex(values.as_ptr(), idx);
            let role = cf_to_string(attr(0))?;
            let subrole = cf_to_string(attr(6)).unwrap_or_default();
            let range = attr(5);
            let has_insertion_point = !range.is_null() && CFGetTypeID(range) == AXValueGetTypeID();
            if !is_editable_focus(&role, has_insertion_point) || crate::privacy::is_secure_ax(&role, &subrole) {
                return None;
            }
            let rect = decode_ax_rect(attr(1), attr(2), 1.0)?;
            let value = cf_to_string(attr(3))?;
            let selection = cf_to_string(attr(4)).filter(|text| !text.is_empty()).or_else(|| {
                let range = attr(5);
                if range.is_null() || CFGetTypeID(range) != AXValueGetTypeID() {
                    return None;
                }
                let mut bounds = [0isize; 2];
                const AX_VALUE_CF_RANGE: u32 = 4;
                if !AXValueGetValue(range, AX_VALUE_CF_RANGE, bounds.as_mut_ptr().cast()) {
                    return None;
                }
                let start = usize::try_from(bounds[0]).ok()?;
                let count = usize::try_from(bounds[1]).ok()?;
                if count == 0 {
                    return None;
                }
                let text: Vec<u16> = value.encode_utf16().collect();
                String::from_utf16(text.get(start..start.checked_add(count)?)?).ok()
            });
            Some(FocusedTextEdit {
                role,
                rect,
                value,
                selection,
            })
        }
    }

    pub fn bundle_id_for_pid(pid: i32) -> Option<String> {
        if pid <= 0 {
            return None;
        }
        objc2::rc::autoreleasepool(|_| unsafe {
            let app: *mut AnyObject = msg_send![
                class!(NSRunningApplication),
                runningApplicationWithProcessIdentifier: pid
            ];
            if app.is_null() {
                return None;
            }
            let bundle: *mut NSString = msg_send![app, bundleIdentifier];
            bundle.as_ref().map(ToString::to_string)
        })
    }

    unsafe fn node_is_secure(el: CFTypeRef, role: &str) -> bool {
        role == "AXSecureTextField"
            || (matches!(role, "AXTextField" | "AXComboBox" | "")
                && ax_string_attr(el, "AXSubrole")
                    .is_some_and(|subrole| crate::privacy::is_secure_ax(role, &subrole)))
    }

    unsafe fn value_unless_secure(el: CFTypeRef, role: &str) -> Option<String> {
        if node_is_secure(el, role) {
            None
        } else {
            ax_string_attr(el, "AXValue")
        }
    }

    pub fn focused_is_secure(pid: i32) -> bool {
        if pid <= 0 || !unsafe { AXIsProcessTrusted() } {
            return false;
        }
        unsafe {
            let Some(app_el) = CfRef::wrap_owned(AXUIElementCreateApplication(pid)) else {
                return false;
            };
            let _ = AXUIElementSetMessagingTimeout(app_el.as_ptr(), 0.15);
            let Some(focused) = ax_copy_attr(app_el.as_ptr(), "AXFocusedUIElement") else {
                return false;
            };
            let role = ax_string_attr(focused.as_ptr(), "AXRole").unwrap_or_default();
            node_is_secure(focused.as_ptr(), &role)
        }
    }

    pub fn focused_field(pid: i32) -> Option<FocusedField> {
        const MAX_ANCESTORS: usize = 120;
        if pid <= 0 || !unsafe { AXIsProcessTrusted() } {
            return None;
        }
        unsafe {
            let app_el = CfRef::wrap_owned(AXUIElementCreateApplication(pid))?;
            let _ = AXUIElementSetMessagingTimeout(app_el.as_ptr(), 0.15);
            let focused = ax_copy_attr(app_el.as_ptr(), "AXFocusedUIElement")?;
            let role = ax_string_attr(focused.as_ptr(), "AXRole")?;
            let subrole = ax_string_attr(focused.as_ptr(), "AXSubrole").unwrap_or_default();
            let labels = ["AXTitle", "AXDescription", "AXPlaceholderValue"]
                .iter()
                .filter_map(|attr| ax_string_attr(focused.as_ptr(), attr))
                .collect();
            let mut page_urls = Vec::new();
            let mut ancestors = Vec::new();
            let mut current = focused;
            while ancestors.len() < MAX_ANCESTORS {
                let Some(parent) = ax_copy_attr(current.as_ptr(), "AXParent") else { break };
                let parent_role = ax_string_attr(parent.as_ptr(), "AXRole").unwrap_or_default();
                let done = parent_role == "AXWindow";
                if parent_role == "AXWebArea" {
                    page_urls.extend(ax_url_or_string_attr(parent.as_ptr(), "AXURL"));
                }
                ancestors.push(parent_role);
                if done {
                    break;
                }
                current = parent;
            }
            Some(FocusedField { role, subrole, labels, ancestors, page_urls })
        }
    }

    pub fn focused_element_for_pid(pid: i32) -> Option<FocusedElementInfo> {
        if pid <= 0 || !unsafe { AXIsProcessTrusted() } {
            return None;
        }
        unsafe {
            let app_el = CfRef::wrap_owned(AXUIElementCreateApplication(pid))?;
            let _ = AXUIElementSetMessagingTimeout(app_el.as_ptr(), 0.4);
            let manual_key = cf_str("AXManualAccessibility");
            let _ = AXUIElementSetAttributeValue(
                app_el.as_ptr(),
                manual_key.as_ptr(),
                kCFBooleanTrue,
            );
            let focused = ax_copy_attr(app_el.as_ptr(), "AXFocusedUIElement")?;
            if CFGetTypeID(focused.as_ptr()) != AXUIElementGetTypeID() {
                return None;
            }
            let role = ax_string_attr(focused.as_ptr(), "AXRole").unwrap_or_default();
            let subrole = ax_string_attr(focused.as_ptr(), "AXSubrole").unwrap_or_default();
            let title = ax_string_attr(focused.as_ptr(), "AXTitle");
            let desc = ax_string_attr(focused.as_ptr(), "AXDescription");
            let help = ax_string_attr(focused.as_ptr(), "AXHelp");
            let placeholder = ax_string_attr(focused.as_ptr(), "AXPlaceholderValue");
            let value = if crate::privacy::is_secure_ax(&role, &subrole) {
                None
            } else {
                ax_string_attr(focused.as_ptr(), "AXValue")
            };
            let label = combine_ax_label_parts(
                title.as_deref(),
                desc.as_deref(),
                help.as_deref(),
                placeholder.as_deref(),
            );
            let rect = ax_element_rect(focused.as_ptr());
            Some(FocusedElementInfo {
                role,
                subrole,
                label,
                value,
                rect,
            })
        }
    }

    /// Reads visible header labels strictly in the top header bar of the right-hand chat pane
    /// (excluding left sidebar list rows and search inputs) to verify the currently open chat.
    pub fn active_chat_header_texts_for_pid(pid: i32) -> Vec<String> {
        if pid <= 0 || !unsafe { AXIsProcessTrusted() } {
            return Vec::new();
        }
        let Some(window_rect) = window_bounds_for_pid(pid) else {
            return Vec::new();
        };
        unsafe {
            let Some(app_el) = CfRef::wrap_owned(AXUIElementCreateApplication(pid)) else {
                return Vec::new();
            };
            let _ = AXUIElementSetMessagingTimeout(app_el.as_ptr(), 0.4);
            let win = ax_copy_attr(app_el.as_ptr(), "AXFocusedWindow").or_else(|| {
                let arr = ax_copy_attr(app_el.as_ptr(), "AXWindows")?;
                if CFGetTypeID(arr.as_ptr()) != CFArrayGetTypeID()
                    || CFArrayGetCount(arr.as_ptr()) <= 0
                {
                    return None;
                }
                CfRef::retain(CFArrayGetValueAtIndex(arr.as_ptr(), 0))
            });
            let Some(win) = win else {
                return Vec::new();
            };

            let ax_type_id = AXUIElementGetTypeID();
            let mut queue: VecDeque<(CfRef, usize)> = VecDeque::new();
            queue.push_back((win, 0));
            let mut headers = Vec::new();
            let mut visited = 0usize;
            while let Some((node, depth)) = queue.pop_front() {
                visited += 1;
                if visited > 700 || headers.len() >= 12 {
                    break;
                }
                let role = ax_string_attr(node.as_ptr(), "AXRole").unwrap_or_default();
                if matches!(
                    role.as_str(),
                    "AXStaticText" | "AXHeading" | "AXButton" | "AXGroup"
                ) {
                    if let Some(rect) = ax_element_rect(node.as_ptr()) {
                        let in_right_chat_header =
                            rect.center_x() >= window_rect.x + window_rect.width * 0.28
                                && rect.center_y() >= window_rect.y
                                && rect.center_y() <= window_rect.y + 100.0
                                && rect.height <= 75.0;
                        if in_right_chat_header {
                            let title = ax_string_attr(node.as_ptr(), "AXTitle");
                            let desc = ax_string_attr(node.as_ptr(), "AXDescription");
                            let val = value_unless_secure(node.as_ptr(), &role);
                            let combined = combine_ax_label_parts(
                                title.as_deref(),
                                desc.as_deref(),
                                val.as_deref(),
                                None,
                            );
                            if !combined.is_empty() && !headers.contains(&combined) {
                                headers.push(combined);
                            }
                        }
                    }
                }
                if depth < 14 {
                    if let Some(children) = ax_copy_attr(node.as_ptr(), "AXChildren") {
                        if CFGetTypeID(children.as_ptr()) == CFArrayGetTypeID() {
                            let count = CFArrayGetCount(children.as_ptr()).min(80);
                            for i in 0..count {
                                let child = CFArrayGetValueAtIndex(children.as_ptr(), i);
                                if !child.is_null() && CFGetTypeID(child) == ax_type_id {
                                    if let Some(retained) = CfRef::retain(child) {
                                        queue.push_back((retained, depth + 1));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            headers
        }
    }

    /// Reads the live macOS pointer location directly via `CGEventGetLocation`.
    pub fn current_cg_cursor_location() -> Option<(i32, i32)> {
        unsafe {
            let ev = CfRef::wrap_owned(CGEventCreate(ptr::null()))?;
            let loc = CGEventGetLocation(ev.as_ptr());
            if loc.x.is_finite() && loc.y.is_finite() {
                Some((loc.x.round() as i32, loc.y.round() as i32))
            } else {
                None
            }
        }
    }

    /// Returns on-screen window rects belonging to Chief's own process (e.g. floating HUD) so
    /// scroll points avoid overlapping Chief's HUD even before mouse-passthrough kicks in.
    pub fn own_window_rects() -> Vec<ScreenRect> {
        let self_pid = std::process::id() as i32;
        let mut rects = Vec::new();
        unsafe {
            let raw = CGWindowListCopyWindowInfo(
                K_CG_WINDOW_LIST_OPTION_ON_SCREEN_ONLY | K_CG_WINDOW_LIST_EXCLUDE_DESKTOP_ELEMENTS,
                0,
            );
            let Some(arr) = CfRef::wrap_owned(raw) else {
                return rects;
            };
            let count = CFArrayGetCount(arr.as_ptr());
            for i in 0..count {
                let dict = CFArrayGetValueAtIndex(arr.as_ptr(), i);
                if dict.is_null() || CFGetTypeID(dict) != CFDictionaryGetTypeID() {
                    continue;
                }
                let pid = cf_to_i32(dict_val(dict, "kCGWindowOwnerPID")).unwrap_or(0);
                if pid != self_pid {
                    continue;
                }
                let bounds = dict_val(dict, "kCGWindowBounds");
                if bounds.is_null() || CFGetTypeID(bounds) != CFDictionaryGetTypeID() {
                    continue;
                }
                let rect = ScreenRect {
                    x: cf_to_f64(dict_val(bounds, "X")).unwrap_or(0.0),
                    y: cf_to_f64(dict_val(bounds, "Y")).unwrap_or(0.0),
                    width: cf_to_f64(dict_val(bounds, "Width")).unwrap_or(0.0),
                    height: cf_to_f64(dict_val(bounds, "Height")).unwrap_or(0.0),
                };
                if rect.is_valid() {
                    rects.push(rect);
                }
            }
        }
        rects
    }

    /// Resolves HUD-safe primary & fallback scroll points plus window bounds for `pid`.
    pub fn scroll_points_for_pid(
        pid: i32,
        is_messaging: bool,
        extra_hud_rects: &[ScreenRect],
    ) -> Option<(ScrollPoints, ScreenRect)> {
        let (ax_rect, scroll_areas) = ax_window_and_scroll_areas(pid);
        let win = window_bounds_for_pid(pid)
            .or(ax_rect)
            .filter(ScreenRect::is_valid)?;
        let mut hud_rects = own_window_rects();
        hud_rects.extend(extra_hud_rects.iter().copied().filter(ScreenRect::is_valid));
        let points = resolve_safe_scroll_points(win, &scroll_areas, is_messaging, &hud_rects);
        Some((points, win))
    }

    /// Deterministically positions and verifies the macOS cursor over `point` before scrolling:
    /// confirms `target_pid` is frontmost, warps pointer via `CGWarpMouseCursorPosition`, posts a
    /// synthetic `CGEventType::MouseMoved` at `point` with ~25ms settle pause, and verifies the
    /// live cursor location via `CGEventGetLocation`.
    pub fn position_cursor_for_scroll(target_pid: i32, point: (i32, i32)) -> Result<(i32, i32)> {
        if frontmost_app().map(|(pid, _)| pid) != Some(target_pid) {
            let _ = activate_pid(target_pid);
            std::thread::sleep(std::time::Duration::from_millis(60));
        }
        let loc = CGPoint {
            x: f64::from(point.0),
            y: f64::from(point.1),
        };
        let mut verified = point;
        for attempt in 0..2 {
            crate::tools::gui::record_programmatic_move_start(point);
            unsafe {
                let _ = CGWarpMouseCursorPosition(loc);
                if let Some(ev) = CfRef::wrap_owned(CGEventCreateMouseEvent(
                    ptr::null(),
                    K_CG_EVENT_MOUSE_MOVED,
                    loc,
                    0,
                )) {
                    CGEventSetIntegerValueField(
                        ev.as_ptr(),
                        K_CG_EVENT_SOURCE_USER_DATA,
                        CHIEF_SYNTHETIC_EVENT_USER_DATA,
                    );
                    CGEventSetLocation(ev.as_ptr(), loc);
                    CGEventPost(K_CG_HID_EVENT_TAP, ev.as_ptr());
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(25));
            if let Some(actual) = current_cg_cursor_location() {
                verified = actual;
                let dx = (actual.0 - point.0).abs();
                let dy = (actual.1 - point.1).abs();
                if dx <= 6 && dy <= 6 {
                    crate::tools::gui::record_programmatic_move_finish(verified);
                    return Ok(verified);
                }
                if attempt == 1 {
                    crate::tools::gui::record_programmatic_move_finish(verified);
                    return Ok(verified);
                }
            }
        }
        let final_pos = current_cg_cursor_location().unwrap_or(verified);
        crate::tools::gui::record_programmatic_move_finish(final_pos);
        Ok(final_pos)
    }

    #[allow(dead_code)]
    pub fn post_tagged_mouse_move(x: f64, y: f64) {
        let loc = CGPoint { x, y };
        unsafe {
            if let Some(ev) = CfRef::wrap_owned(CGEventCreateMouseEvent(
                ptr::null(),
                K_CG_EVENT_MOUSE_MOVED,
                loc,
                0,
            )) {
                CGEventSetIntegerValueField(
                    ev.as_ptr(),
                    K_CG_EVENT_SOURCE_USER_DATA,
                    CHIEF_SYNTHETIC_EVENT_USER_DATA,
                );
                CGEventSetLocation(ev.as_ptr(), loc);
                CGEventPost(K_CG_HID_EVENT_TAP, ev.as_ptr());
            }
        }
    }

    const K_CG_EVENT_LEFT_MOUSE_DOWN: u32 = 1;
    const K_CG_EVENT_LEFT_MOUSE_UP: u32 = 2;
    const K_CG_EVENT_LEFT_MOUSE_DRAGGED: u32 = 6;
    const K_CG_MOUSE_EVENT_CLICK_STATE: u32 = 1;

    /// Performs a tagged CoreGraphics left click at `(x, y)` and immediately restores the user's
    /// physical mouse cursor to its prior position while re-associating pointer input so the user
    /// experiences zero cursor theft or post-warp freeze.
    pub fn post_tagged_click_preserving_cursor(x: f64, y: f64, double_click: bool) -> Result<()> {
        let saved = current_cg_cursor_location()
            .map(|(sx, sy)| (f64::from(sx), f64::from(sy)))
            .unwrap_or((x, y));
        let target = CGPoint { x, y };
        let saved_pt = CGPoint {
            x: saved.0,
            y: saved.1,
        };
        crate::os::pointer_guard::begin_cursor_roundtrip(saved, (x, y));
        let res = (|| -> Result<()> {
            unsafe {
                let _ = CGWarpMouseCursorPosition(target);
                let post_button = |ev_type: u32, click_state: i64| -> Result<()> {
                    let ev = CfRef::wrap_owned(CGEventCreateMouseEvent(
                        ptr::null(),
                        ev_type,
                        target,
                        0,
                    ))
                    .ok_or_else(|| anyhow::anyhow!("Failed to create synthetic click event"))?;
                    CGEventSetIntegerValueField(
                        ev.as_ptr(),
                        K_CG_EVENT_SOURCE_USER_DATA,
                        CHIEF_SYNTHETIC_EVENT_USER_DATA,
                    );
                    CGEventSetIntegerValueField(
                        ev.as_ptr(),
                        K_CG_MOUSE_EVENT_CLICK_STATE,
                        click_state,
                    );
                    CGEventSetLocation(ev.as_ptr(), target);
                    CGEventPost(K_CG_HID_EVENT_TAP, ev.as_ptr());
                    Ok(())
                };
                post_button(K_CG_EVENT_LEFT_MOUSE_DOWN, 1)?;
                post_button(K_CG_EVENT_LEFT_MOUSE_UP, 1)?;
                if double_click {
                    std::thread::sleep(std::time::Duration::from_millis(35));
                    post_button(K_CG_EVENT_LEFT_MOUSE_DOWN, 2)?;
                    post_button(K_CG_EVENT_LEFT_MOUSE_UP, 2)?;
                }
            }
            Ok(())
        })();
        unsafe {
            let _ = CGWarpMouseCursorPosition(saved_pt);
            let _ = CGAssociateMouseAndMouseCursorPosition(true);
        }
        crate::os::pointer_guard::finish_cursor_roundtrip(saved, (x, y));
        res
    }

    /// Performs a tagged CoreGraphics drag from `from` to `to` and immediately restores the user's
    /// physical mouse cursor to its saved position.
    pub fn post_tagged_drag_preserving_cursor(
        from: (f64, f64),
        to: (f64, f64),
        duration_ms: u64,
    ) -> Result<()> {
        let saved = current_cg_cursor_location()
            .map(|(sx, sy)| (f64::from(sx), f64::from(sy)))
            .unwrap_or(from);
        let steps = (duration_ms.clamp(80, 900) / 20).clamp(4, 30);
        let step_delay = std::time::Duration::from_millis(duration_ms.clamp(80, 900) / steps);
        let start_pt = CGPoint { x: from.0, y: from.1 };
        let end_pt = CGPoint { x: to.0, y: to.1 };
        let saved_pt = CGPoint {
            x: saved.0,
            y: saved.1,
        };
        crate::os::pointer_guard::begin_cursor_roundtrip(saved, to);
        unsafe {
            let post = |ev_type: u32, pt: CGPoint| {
                if let Some(ev) = CfRef::wrap_owned(CGEventCreateMouseEvent(
                    ptr::null(),
                    ev_type,
                    pt,
                    0,
                )) {
                    CGEventSetIntegerValueField(
                        ev.as_ptr(),
                        K_CG_EVENT_SOURCE_USER_DATA,
                        CHIEF_SYNTHETIC_EVENT_USER_DATA,
                    );
                    CGEventSetLocation(ev.as_ptr(), pt);
                    CGEventPost(K_CG_HID_EVENT_TAP, ev.as_ptr());
                }
            };
            let _ = CGWarpMouseCursorPosition(start_pt);
            std::thread::sleep(std::time::Duration::from_millis(12));
            post(K_CG_EVENT_LEFT_MOUSE_DOWN, start_pt);
            for s in 1..=steps {
                let t = (s as f64) / (steps as f64);
                let pt = CGPoint {
                    x: from.0 + (to.0 - from.0) * t,
                    y: from.1 + (to.1 - from.1) * t,
                };
                let _ = CGWarpMouseCursorPosition(pt);
                post(K_CG_EVENT_LEFT_MOUSE_DRAGGED, pt);
                std::thread::sleep(step_delay);
            }
            post(K_CG_EVENT_LEFT_MOUSE_UP, end_pt);
            let _ = CGWarpMouseCursorPosition(saved_pt);
            let _ = CGAssociateMouseAndMouseCursorPosition(true);
        }
        crate::os::pointer_guard::finish_cursor_roundtrip(saved, to);
        Ok(())
    }

    /// Scrolls at `point` and immediately restores the user's physical cursor position.
    pub fn post_tagged_scroll_preserving_cursor(
        target_pid: i32,
        point: (i32, i32),
        dx: i32,
        dy: i32,
    ) -> Result<()> {
        let saved = current_cg_cursor_location()
            .map(|(sx, sy)| (f64::from(sx), f64::from(sy)))
            .unwrap_or((f64::from(point.0), f64::from(point.1)));
        let target = (f64::from(point.0), f64::from(point.1));
        crate::os::pointer_guard::begin_cursor_roundtrip(saved, target);
        if frontmost_app().map(|(pid, _)| pid) != Some(target_pid) {
            let _ = activate_pid(target_pid);
            std::thread::sleep(std::time::Duration::from_millis(45));
        }
        unsafe {
            let _ = CGWarpMouseCursorPosition(CGPoint {
                x: target.0,
                y: target.1,
            });
        }
        let res = post_pixel_scroll_wheel_xy(point, dx, dy);
        unsafe {
            let _ = CGWarpMouseCursorPosition(CGPoint {
                x: saved.0,
                y: saved.1,
            });
            let _ = CGAssociateMouseAndMouseCursorPosition(true);
        }
        crate::os::pointer_guard::finish_cursor_roundtrip(saved, target);
        res
    }

        /// Posts smooth pixel-unit CoreGraphics 2D scroll-wheel events (`kCGScrollEventUnitPixel`)
    /// at exact screen coordinates. `total_dy_px > 0` scrolls UP (earlier history); `< 0` scrolls
    /// DOWN (newer history). Tagged with `CHIEF_SYNTHETIC_EVENT_USER_DATA`.
    pub fn post_pixel_scroll_wheel_xy(
        point: (i32, i32),
        total_dx_px: i32,
        total_dy_px: i32,
    ) -> Result<()> {
        if total_dx_px == 0 && total_dy_px == 0 {
            return Ok(());
        }
        let max_mag = total_dx_px.abs().max(total_dy_px.abs());
        let steps = ((max_mag + 179) / 180).clamp(1, 6);
        let loc = CGPoint {
            x: f64::from(point.0),
            y: f64::from(point.1),
        };
        let mut rem_x = total_dx_px;
        let mut rem_y = total_dy_px;
        for step in 0..steps {
            let left = steps - step;
            let dx = if left == 1 { rem_x } else { rem_x / left };
            let dy = if left == 1 { rem_y } else { rem_y / left };
            rem_x -= dx;
            rem_y -= dy;
            unsafe {
                let raw = CGEventCreateScrollWheelEvent2(
                    ptr::null(),
                    K_CG_SCROLL_EVENT_UNIT_PIXEL,
                    if dx != 0 { 2 } else { 1 },
                    dy,
                    dx,
                    0,
                );
                let event = CfRef::wrap_owned(raw)
                    .context("Failed to create macOS pixel CGEvent scroll wheel event")?;
                CGEventSetIntegerValueField(
                    event.as_ptr(),
                    K_CG_EVENT_SOURCE_USER_DATA,
                    CHIEF_SYNTHETIC_EVENT_USER_DATA,
                );
                CGEventSetLocation(event.as_ptr(), loc);
                CGEventPost(K_CG_HID_EVENT_TAP, event.as_ptr());
            }
            if step + 1 < steps {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        }
        Ok(())
    }

    /// Posts crisp pixel-unit vertical scroll-wheel bursts (`kCGScrollEventUnitPixel`) at `point`.
    pub fn post_pixel_scroll_wheel(point: (i32, i32), total_dy_px: i32) -> Result<()> {
        post_pixel_scroll_wheel_xy(point, 0, total_dy_px)
    }

    /// The nodes of the page in the focused window, in reading order. Fields the user types into
    /// are left out with everything inside them.
    pub fn page_nodes(pid: i32, budget: std::time::Duration) -> Option<super::Page> {
        const MAX_VISITED: usize = 8_000;
        if pid <= 0 || !unsafe { AXIsProcessTrusted() } {
            return None;
        }
        let deadline = std::time::Instant::now() + budget;
        unsafe {
            let app_el = CfRef::wrap_owned(AXUIElementCreateApplication(pid))?;
            let _ = AXUIElementSetMessagingTimeout(app_el.as_ptr(), 0.25);
            ensure_enhanced_ax_for_pid(pid, app_el.as_ptr());
            let window = ax_copy_attr(app_el.as_ptr(), "AXFocusedWindow")?;
            let attribute_names =
                ["AXRole", "AXHidden", "AXChildren", "AXValue", "AXDescription", "AXTitle", "AXURL"].map(cf_str);
            let names = attribute_names.each_ref().map(CfRef::as_ptr);
            let attributes = CfRef::wrap_owned(CFArrayCreate(
                ptr::null(), names.as_ptr(), names.len() as isize, &kCFTypeArrayCallBacks,
            ))?;
            let mut page: Option<super::Page> = None;
            let mut stack = vec![(window, false)];
            let mut visited = 0usize;
            while let Some((node, in_page)) = stack.pop() {
                visited += 1;
                if visited > MAX_VISITED || std::time::Instant::now() >= deadline {
                    break;
                }
                let mut values: CFArrayRef = ptr::null();
                let status =
                    AXUIElementCopyMultipleAttributeValues(node.as_ptr(), attributes.as_ptr(), 0, &mut values);
                if status != K_AX_ERROR_SUCCESS {
                    continue;
                }
                let Some(values) = CfRef::wrap_owned(values) else { continue };
                if CFArrayGetCount(values.as_ptr()) != names.len() as isize {
                    continue;
                }
                let value = |index| CFArrayGetValueAtIndex(values.as_ptr(), index);
                let text = |index| cf_to_string(value(index)).unwrap_or_default();
                let role = text(0);
                if value(1) == kCFBooleanTrue || super::is_text_edit_role(&role) || role == "AXSecureTextField" {
                    continue;
                }
                let url = if CFGetTypeID(value(6)) == CFURLGetTypeID() {
                    cf_to_string(CFURLGetString(value(6))).unwrap_or_default()
                } else {
                    text(6)
                };
                if role == "AXWebArea" && page.is_none() {
                    page = Some(super::Page { url: url.clone(), nodes: Vec::new() });
                }
                let in_page = in_page || role == "AXWebArea";
                if let Some(page) = page.as_mut().filter(|_| in_page) {
                    let label = Some(text(4)).filter(|label| !label.trim().is_empty()).unwrap_or_else(|| text(5));
                    page.nodes.push(super::PageNode { role, value: text(3), label, url });
                }
                let children = value(2);
                if !children.is_null() && CFGetTypeID(children) == CFArrayGetTypeID() {
                    for i in (0..CFArrayGetCount(children)).rev() {
                        let child = CFArrayGetValueAtIndex(children, i);
                        if !child.is_null() && CFGetTypeID(child) == AXUIElementGetTypeID() {
                            stack.extend(CfRef::retain(child).map(|child| (child, in_page)));
                        }
                    }
                }
            }
            page
        }
    }

    /// Best-effort browser URL lookup via Accessibility without triggering Automation dialogs.
    /// Returns `None` immediately if Accessibility is not trusted or no HTTP(S) URL is exposed.
    pub fn active_window_url(pid: i32) -> Option<String> {
        use std::time::{Duration, Instant};

        if pid <= 0 || !unsafe { AXIsProcessTrusted() } {
            return None;
        }
        let deadline = Instant::now() + Duration::from_millis(35);
        unsafe {
            let app_el = CfRef::wrap_owned(AXUIElementCreateApplication(pid))?;
            AXUIElementSetMessagingTimeout(app_el.as_ptr(), 0.025);

            let win = ax_copy_attr(app_el.as_ptr(), "AXFocusedWindow").or_else(|| {
                if Instant::now() >= deadline {
                    return None;
                }
                let arr = ax_copy_attr(app_el.as_ptr(), "AXWindows")?;
                if CFGetTypeID(arr.as_ptr()) != CFArrayGetTypeID()
                    || CFArrayGetCount(arr.as_ptr()) <= 0
                {
                    return None;
                }
                CfRef::retain(CFArrayGetValueAtIndex(arr.as_ptr(), 0))
            })?;
            AXUIElementSetMessagingTimeout(win.as_ptr(), 0.025);

            // Check direct AXDocument / AXURL on the window first.
            for attr in ["AXDocument", "AXURL"] {
                if Instant::now() >= deadline {
                    return None;
                }
                if let Some(raw) = ax_url_or_string_attr(win.as_ptr(), attr) {
                    if let Some(url) = extract_http_url(&raw) {
                        return Some(url);
                    }
                }
            }

            // Shallow time-budgeted BFS (<= 60 nodes, <= 35ms) for AXWebArea AXURL or an address bar AXTextField.
            let mut queue = VecDeque::new();
            queue.push_back((win, 0usize));
            let mut visited = 0usize;
            while let Some((node, depth)) = queue.pop_front() {
                if Instant::now() >= deadline {
                    break;
                }
                visited += 1;
                if visited > 60 {
                    break;
                }
                AXUIElementSetMessagingTimeout(node.as_ptr(), 0.025);
                let role = ax_string_attr(node.as_ptr(), "AXRole").unwrap_or_default();
                if role == "AXWebArea" {
                    if let Some(raw) = ax_url_or_string_attr(node.as_ptr(), "AXURL") {
                        if let Some(url) = extract_http_url(&raw) {
                            return Some(url);
                        }
                    }
                } else if matches!(role.as_str(), "AXTextField" | "AXComboBox") {
                    let desc = ax_string_attr(node.as_ptr(), "AXDescription")
                        .or_else(|| ax_string_attr(node.as_ptr(), "AXTitle"))
                        .unwrap_or_default()
                        .to_lowercase();
                    if desc.contains("address")
                        || desc.contains("location")
                        || desc.contains("url")
                        || desc.contains("адрес")
                    {
                        if let Some(val) = value_unless_secure(node.as_ptr(), &role) {
                            if let Some(url) = extract_http_url(&val) {
                                return Some(url);
                            }
                        }
                    }
                }
                if depth < 6 {
                    if let Some(children) = ax_copy_attr(node.as_ptr(), "AXChildren") {
                        if CFGetTypeID(children.as_ptr()) == CFArrayGetTypeID() {
                            let count = CFArrayGetCount(children.as_ptr()).min(24);
                            for i in 0..count {
                                let child = CFArrayGetValueAtIndex(children.as_ptr(), i);
                                if !child.is_null() && CFGetTypeID(child) == AXUIElementGetTypeID() {
                                    if let Some(retained) = CfRef::retain(child) {
                                        queue.push_back((retained, depth + 1));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            None
        }
    }

    unsafe fn ax_url_or_string_attr(el: CFTypeRef, attr: &str) -> Option<String> {
        let val = ax_copy_attr(el, attr)?;
        if let Some(s) = cf_to_string(val.as_ptr()) {
            return Some(s);
        }
        if CFGetTypeID(val.as_ptr()) == CFURLGetTypeID() {
            let url_str = CFURLGetString(val.as_ptr());
            return cf_to_string(url_str);
        }
        None
    }

    fn extract_http_url(raw: &str) -> Option<String> {
        let trimmed = raw.trim();
        if trimmed.starts_with("https://") || trimmed.starts_with("http://") {
            Some(trimmed.chars().take(320).collect())
        } else if !trimmed.is_empty()
            && !trimmed.contains(char::is_whitespace)
            && trimmed.contains('.')
            && !trimmed.starts_with('/')
            && !trimmed.contains("://")
        {
            // Browsers like Chrome/Dia sometimes omit the scheme in the address bar AXValue.
            Some(format!("https://{}", trimmed.chars().take(300).collect::<String>()))
        } else {
            None
        }
    }

    /// Fast (<2ms, zero permissions) list of visible app windows from `CGWindowListCopyWindowInfo`.
    pub fn compact_window_map() -> Vec<OpenWindowSummary> {
        let own_pid = std::process::id() as i32;
        let mut out = Vec::new();
        let mut seen = std::collections::HashSet::<(i32, String)>::new();
        unsafe {
            let raw = CGWindowListCopyWindowInfo(
                K_CG_WINDOW_LIST_OPTION_ON_SCREEN_ONLY | K_CG_WINDOW_LIST_EXCLUDE_DESKTOP_ELEMENTS,
                0,
            );
            let Some(arr) = CfRef::wrap_owned(raw) else {
                return out;
            };
            let count = CFArrayGetCount(arr.as_ptr());
            for i in 0..count {
                let dict = CFArrayGetValueAtIndex(arr.as_ptr(), i);
                if dict.is_null() || CFGetTypeID(dict) != CFDictionaryGetTypeID() {
                    continue;
                }
                let layer = cf_to_i32(dict_val(dict, "kCGWindowLayer")).unwrap_or(0);
                if layer != 0 {
                    continue;
                }
                let pid = cf_to_i32(dict_val(dict, "kCGWindowOwnerPID")).unwrap_or(0);
                if pid <= 0 || pid == own_pid {
                    continue;
                }
                let app_name = cf_to_string(dict_val(dict, "kCGWindowOwnerName"))
                    .unwrap_or_default()
                    .trim()
                    .to_owned();
                if app_name.is_empty()
                    || matches!(
                        app_name.as_str(),
                        "Window Server" | "Control Center" | "Dock" | "Notification Center" | "Wallpaper"
                    )
                {
                    continue;
                }
                let bounds = dict_val(dict, "kCGWindowBounds");
                if bounds.is_null() || CFGetTypeID(bounds) != CFDictionaryGetTypeID() {
                    continue;
                }
                let rect = ScreenRect {
                    x: cf_to_f64(dict_val(bounds, "X")).unwrap_or(0.0),
                    y: cf_to_f64(dict_val(bounds, "Y")).unwrap_or(0.0),
                    width: cf_to_f64(dict_val(bounds, "Width")).unwrap_or(0.0),
                    height: cf_to_f64(dict_val(bounds, "Height")).unwrap_or(0.0),
                };
                if rect.width < 120.0 || rect.height < 80.0 {
                    continue;
                }
                let title = cf_to_string(dict_val(dict, "kCGWindowName"))
                    .unwrap_or_default()
                    .trim()
                    .chars()
                    .take(64)
                    .collect::<String>();
                if !seen.insert((pid, title.clone())) {
                    continue;
                }
                out.push(OpenWindowSummary {
                    pid,
                    app_name,
                    title,
                    rect,
                });
                if out.len() >= 12 {
                    break;
                }
            }
        }
        out
    }

    /// Fast (<5ms) query for `AXSelectedText` on `AXFocusedUIElement` of `pid`.
    pub fn focused_selected_text_for_pid(pid: i32) -> Option<String> {
        if pid <= 0 || !unsafe { AXIsProcessTrusted() } {
            return None;
        }
        unsafe {
            let app_el = CfRef::wrap_owned(AXUIElementCreateApplication(pid))?;
            AXUIElementSetMessagingTimeout(app_el.as_ptr(), 0.04);
            let focused = ax_copy_attr(app_el.as_ptr(), "AXFocusedUIElement")?;
            AXUIElementSetMessagingTimeout(focused.as_ptr(), 0.04);
            let raw = ax_string_attr(focused.as_ptr(), "AXSelectedText")?;
            let cleaned: String = raw.split_whitespace().collect::<Vec<_>>().join(" ");
            if cleaned.is_empty() {
                None
            } else {
                Some(cleaned.chars().take(320).collect())
            }
        }
    }

    /// Queries the UI element at global logical `(x, y)` via `AXUIElementCopyElementAtPosition`.
    pub fn ax_element_at_point(x: f64, y: f64) -> Option<FocusedElementInfo> {
        if !x.is_finite() || !y.is_finite() || !unsafe { AXIsProcessTrusted() } {
            return None;
        }
        unsafe {
            let sys = CfRef::wrap_owned(AXUIElementCreateSystemWide())?;
            AXUIElementSetMessagingTimeout(sys.as_ptr(), 0.06);
            let mut hit: CFTypeRef = ptr::null();
            let err = AXUIElementCopyElementAtPosition(sys.as_ptr(), x as f32, y as f32, &mut hit);
            if err != K_AX_ERROR_SUCCESS || hit.is_null() {
                return None;
            }
            let el = CfRef::wrap_owned(hit)?;
            let role = ax_string_attr(el.as_ptr(), "AXRole").unwrap_or_default();
            let subrole = ax_string_attr(el.as_ptr(), "AXSubrole").unwrap_or_default();
            let title = ax_string_attr(el.as_ptr(), "AXTitle");
            let desc = ax_string_attr(el.as_ptr(), "AXDescription");
            let help = ax_string_attr(el.as_ptr(), "AXHelp");
            let placeholder = ax_string_attr(el.as_ptr(), "AXPlaceholderValue");
            let value = if crate::privacy::is_secure_ax(&role, &subrole) {
                None
            } else {
                ax_string_attr(el.as_ptr(), "AXValue")
            };
            let label = combine_ax_label_parts(
                title.as_deref(),
                desc.as_deref(),
                help.as_deref(),
                placeholder.as_deref(),
            );
            let rect = ax_element_rect(el.as_ptr());
            Some(FocusedElementInfo {
                role,
                subrole,
                label,
                value,
                rect,
            })
        }
    }

    /// Attempts `AXPress` on the interactive UI element at global logical `(x, y)`.
    /// Returns `true` only when `AXUIElementPerformAction(AXPress)` succeeded.
    pub fn ax_press_at_point(x: f64, y: f64) -> bool {
        if !x.is_finite() || !y.is_finite() || !unsafe { AXIsProcessTrusted() } {
            return false;
        }
        unsafe {
            let Some(sys) = CfRef::wrap_owned(AXUIElementCreateSystemWide()) else {
                return false;
            };
            AXUIElementSetMessagingTimeout(sys.as_ptr(), 0.08);
            let mut hit: CFTypeRef = ptr::null();
            if AXUIElementCopyElementAtPosition(sys.as_ptr(), x as f32, y as f32, &mut hit)
                != K_AX_ERROR_SUCCESS
                || hit.is_null()
            {
                return false;
            }
            let Some(el) = CfRef::wrap_owned(hit) else {
                return false;
            };
            let role = ax_string_attr(el.as_ptr(), "AXRole").unwrap_or_default();
            // Only prefer AXPress on genuine native controls where AXPress is reliable.
            // Skip web DOM elements (Chromium/WebKit expose AXDOMClassList / AXDOMIdentifier)
            // because AXPress fires DOM `click` without `mousedown`/`pointerdown` events;
            // those fall back cleanly to cursor-preserving CGEvent click.
            if !matches!(
                role.as_str(),
                "AXButton" | "AXMenuItem" | "AXCheckBox" | "AXRadioButton" | "AXPopUpButton" | "AXTab" | "AXLink"
            ) || ax_copy_attr(el.as_ptr(), "AXDOMClassList").is_some()
                || ax_copy_attr(el.as_ptr(), "AXDOMIdentifier").is_some()
            {
                return false;
            }
            let mut actions_ptr: CFTypeRef = ptr::null();
            let has_press = AXUIElementCopyActionNames(el.as_ptr(), &mut actions_ptr)
                == K_AX_ERROR_SUCCESS
                && CfRef::wrap_owned(actions_ptr).is_some_and(|arr| {
                    if CFGetTypeID(arr.as_ptr()) != CFArrayGetTypeID() {
                        return false;
                    }
                    let count = CFArrayGetCount(arr.as_ptr());
                    for i in 0..count {
                        let item = CFArrayGetValueAtIndex(arr.as_ptr(), i);
                        if cf_to_string(item).as_deref() == Some("AXPress") {
                            return true;
                        }
                    }
                    false
                });
            if !has_press {
                return false;
            }
            let action = cf_str("AXPress");
            AXUIElementPerformAction(el.as_ptr(), action.as_ptr()) == K_AX_ERROR_SUCCESS
        }
    }

    /// Focuses an editable Accessibility input element (`AXTextArea`/`AXTextField`/`AXSearchField`/
    /// `AXComboBox`) at global logical `(x, y)` via `AXFocused = true` without moving the physical
    /// mouse cursor at all. Returns `true` only when Accessibility confirms focus was acquired.
    pub fn ax_focus_editable_at_point(x: f64, y: f64) -> bool {
        if !x.is_finite() || !y.is_finite() || !unsafe { AXIsProcessTrusted() } {
            return false;
        }
        unsafe {
            let Some(sys) = CfRef::wrap_owned(AXUIElementCreateSystemWide()) else {
                return false;
            };
            AXUIElementSetMessagingTimeout(sys.as_ptr(), 0.08);
            let mut hit: CFTypeRef = ptr::null();
            if AXUIElementCopyElementAtPosition(sys.as_ptr(), x as f32, y as f32, &mut hit)
                != K_AX_ERROR_SUCCESS
                || hit.is_null()
            {
                return false;
            }
            let Some(mut cur) = CfRef::wrap_owned(hit) else {
                return false;
            };
            let focused_attr = cf_str("AXFocused");
            for _ in 0..3 {
                let role = ax_string_attr(cur.as_ptr(), "AXRole").unwrap_or_default();
                if crate::brain::input_fast_path::is_editable_role(&role) {
                    if AXUIElementSetAttributeValue(
                        cur.as_ptr(),
                        focused_attr.as_ptr(),
                        kCFBooleanTrue,
                    ) == K_AX_ERROR_SUCCESS
                    {
                        let mut verify: CFTypeRef = ptr::null();
                        let confirmed = AXUIElementCopyAttributeValue(
                            cur.as_ptr(),
                            focused_attr.as_ptr(),
                            &mut verify,
                        ) == K_AX_ERROR_SUCCESS
                            && !verify.is_null()
                            && {
                                let verified = verify == kCFBooleanTrue;
                                CFRelease(verify);
                                verified
                            };
                        if confirmed {
                            return true;
                        }
                    }
                    return false;
                }
                let Some(parent) = ax_copy_attr(cur.as_ptr(), "AXParent") else {
                    break;
                };
                cur = parent;
            }
            false
        }
    }

    fn menu_title_matches(candidate: &str, needle: &str) -> bool {
        let norm_c = candidate
            .trim()
            .trim_end_matches('…')
            .trim_end_matches("...")
            .to_lowercase();
        let norm_n = needle
            .trim()
            .trim_end_matches('…')
            .trim_end_matches("...")
            .to_lowercase();
        if norm_c.is_empty() || norm_n.is_empty() {
            return false;
        }
        norm_c == norm_n || norm_c.starts_with(&norm_n) || norm_c.contains(&norm_n)
    }

    /// Invokes a macOS top menu bar item directly via `AXMenuBar` without moving the mouse.
    /// Accepts either a full path (`["File", "Export…"]`) or a single item name (`["Settings"]`)
    /// searched across top-level menus.
    pub fn ax_menu_invoke(pid: i32, path: &[String]) -> Result<String> {
        if pid <= 0 {
            bail!("Invalid target pid for ax_menu_invoke");
        }
        if !unsafe { AXIsProcessTrusted() } {
            bail!("Accessibility permission is required for ax_menu_invoke");
        }
        let cleaned: Vec<String> = path
            .iter()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .collect();
        if cleaned.is_empty() {
            bail!("ax_menu_invoke requires a non-empty menu path");
        }

        unsafe {
            let app_el = CfRef::wrap_owned(AXUIElementCreateApplication(pid))
                .context("Could not create AXUIElement for app")?;
            AXUIElementSetMessagingTimeout(app_el.as_ptr(), 0.25);
            let menu_bar = ax_copy_attr(app_el.as_ptr(), "AXMenuBar")
                .context("App does not expose AXMenuBar")?;
            let top_children = ax_copy_attr(menu_bar.as_ptr(), "AXChildren")
                .context("AXMenuBar has no children")?;
            if CFGetTypeID(top_children.as_ptr()) != CFArrayGetTypeID() {
                bail!("AXMenuBar children not an array");
            }
            let top_count = CFArrayGetCount(top_children.as_ptr());

            let find_in_menu = |container: CFTypeRef, needle: &str| -> Option<(CfRef, String)> {
                let children = ax_copy_attr(container, "AXChildren")?;
                if CFGetTypeID(children.as_ptr()) != CFArrayGetTypeID() {
                    return None;
                }
                let count = CFArrayGetCount(children.as_ptr());
                for i in 0..count {
                    let child = CFArrayGetValueAtIndex(children.as_ptr(), i);
                    if child.is_null() || CFGetTypeID(child) != AXUIElementGetTypeID() {
                        continue;
                    }
                    let role = ax_string_attr(child, "AXRole").unwrap_or_default();
                    if role == "AXMenu" {
                        if let Some(sub_children) = ax_copy_attr(child, "AXChildren") {
                            if CFGetTypeID(sub_children.as_ptr()) == CFArrayGetTypeID() {
                                let sc = CFArrayGetCount(sub_children.as_ptr());
                                for j in 0..sc {
                                    let item = CFArrayGetValueAtIndex(sub_children.as_ptr(), j);
                                    if item.is_null() || CFGetTypeID(item) != AXUIElementGetTypeID() {
                                        continue;
                                    }
                                    let title = ax_string_attr(item, "AXTitle").unwrap_or_default();
                                    if menu_title_matches(&title, needle) {
                                        return CfRef::retain(item).map(|r| (r, title));
                                    }
                                }
                            }
                        }
                    } else {
                        let title = ax_string_attr(child, "AXTitle").unwrap_or_default();
                        if menu_title_matches(&title, needle) {
                            return CfRef::retain(child).map(|r| (r, title));
                        }
                    }
                }
                None
            };

            // If single-segment path (e.g. ["Settings"]), search first level of every top menu.
            if cleaned.len() == 1 {
                for i in 0..top_count {
                    let top = CFArrayGetValueAtIndex(top_children.as_ptr(), i);
                    if top.is_null() || CFGetTypeID(top) != AXUIElementGetTypeID() {
                        continue;
                    }
                    if let Some((item, title)) = find_in_menu(top, &cleaned[0]) {
                        let press = cf_str("AXPress");
                        if AXUIElementPerformAction(item.as_ptr(), press.as_ptr())
                            == K_AX_ERROR_SUCCESS
                        {
                            return Ok(title);
                        }
                    }
                }
                bail!("Menu item '{}' not found in AXMenuBar", cleaned[0]);
            }

            // Multi-segment path: match top-level menu bar item, then descend.
            let mut current: Option<CfRef> = None;
            let mut matched_trail: Vec<String> = Vec::new();
            for i in 0..top_count {
                let top = CFArrayGetValueAtIndex(top_children.as_ptr(), i);
                if top.is_null() || CFGetTypeID(top) != AXUIElementGetTypeID() {
                    continue;
                }
                let title = ax_string_attr(top, "AXTitle").unwrap_or_default();
                if menu_title_matches(&title, &cleaned[0]) {
                    current = CfRef::retain(top);
                    matched_trail.push(title);
                    break;
                }
            }
            let mut node = current.with_context(|| {
                format!("Top-level menu '{}' not found in AXMenuBar", cleaned[0])
            })?;
            for seg in &cleaned[1..] {
                let (next, title) = find_in_menu(node.as_ptr(), seg).with_context(|| {
                    format!(
                        "Menu item '{}' not found under {}",
                        seg,
                        matched_trail.join(" > ")
                    )
                })?;
                matched_trail.push(title);
                node = next;
            }
            let press = cf_str("AXPress");
            let rc = AXUIElementPerformAction(node.as_ptr(), press.as_ptr());
            if rc != K_AX_ERROR_SUCCESS {
                bail!(
                    "AXPress failed on menu item '{}' (AXError={rc})",
                    matched_trail.join(" > ")
                );
            }
            Ok(matched_trail.join(" > "))
        }
    }

    /// Posts a layout-independent physical ANSI hotkey (`kVK_ANSI_*` + modifier flags) tagged with
    /// `CHIEF_SYNTHETIC_EVENT_USER_DATA` so Cmd+K/C/V/Z work identically on RU and EN layouts.
    pub fn post_ansi_hotkey(combo: &str) -> Result<()> {
        let spec = parse_ansi_hotkey(combo)?;
        unsafe {
            let down = CfRef::wrap_owned(CGEventCreateKeyboardEvent(ptr::null(), spec.keycode, true))
                .context("Failed to create CGEvent keyDown")?;
            CGEventSetFlags(down.as_ptr(), spec.flags);
            CGEventSetIntegerValueField(
                down.as_ptr(),
                K_CG_EVENT_SOURCE_USER_DATA,
                CHIEF_SYNTHETIC_EVENT_USER_DATA,
            );
            CGEventPost(K_CG_HID_EVENT_TAP, down.as_ptr());

            std::thread::sleep(std::time::Duration::from_millis(12));

            let up = CfRef::wrap_owned(CGEventCreateKeyboardEvent(ptr::null(), spec.keycode, false))
                .context("Failed to create CGEvent keyUp")?;
            CGEventSetFlags(up.as_ptr(), spec.flags);
            CGEventSetIntegerValueField(
                up.as_ptr(),
                K_CG_EVENT_SOURCE_USER_DATA,
                CHIEF_SYNTHETIC_EVENT_USER_DATA,
            );
            CGEventPost(K_CG_HID_EVENT_TAP, up.as_ptr());
        }
        Ok(())
    }

    fn general_pasteboard() -> Option<&'static AnyObject> {
        unsafe {
            let pb: *mut AnyObject = msg_send![class!(NSPasteboard), generalPasteboard];
            pb.as_ref()
        }
    }

    /// Types arbitrary UTF-8 / Cyrillic / multi-word text reliably on RU/EN macOS layouts via
    /// NSPasteboard save -> set -> physical ANSI `Cmd+V`. The saved text is restored later by
    /// `restore_pasteboard`, guarded by `changeCount`.
    pub fn pasteboard_type_text(text: &str) -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        let pb = general_pasteboard().context("Could not access NSPasteboard.generalPasteboard")?;
        let pb_type = NSString::from_str("public.utf8-plain-text");
        let mut pending = super::PENDING_RESTORE.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let count: isize = msg_send![pb, changeCount];
            let saved = super::text_to_save(pending.take(), count, || {
                let prev_ns: *mut NSString = msg_send![pb, stringForType: &*pb_type];
                prev_ns.as_ref().map(|prev| prev.to_string())
            });
            let _: isize = msg_send![pb, clearContents];
            let new_ns = NSString::from_str(text);
            let ok: bool = msg_send![pb, setString: &*new_ns, forType: &*pb_type];
            let change_count: isize = msg_send![pb, changeCount];
            // Even a failed write cleared the user's text, so it is still owed back.
            *pending = Some(super::PendingRestore { saved, change_count, pasted_at: std::time::Instant::now() });
            if !ok {
                bail!("Failed to write text to NSPasteboard");
            }
        }
        drop(pending);
        post_ansi_hotkey("cmd+v")
    }

    /// Puts back the clipboard text a paste saved, unless the clipboard changed since.
    pub fn restore_pasteboard(confirmed: bool) {
        let Some(pb) = general_pasteboard() else { return };
        let mut pending = super::PENDING_RESTORE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pasted_at) = pending.as_ref().map(|p| p.pasted_at).filter(|_| !confirmed) {
            std::thread::sleep(super::restore_wait(pasted_at.elapsed()));
        }
        unsafe {
            let count: isize = msg_send![pb, changeCount];
            super::restore_if_unchanged(pending.take(), count, |saved| {
                let _: isize = msg_send![pb, clearContents];
                if let Some(prev) = saved {
                    let prev_str = NSString::from_str(&prev);
                    let pb_type = NSString::from_str("public.utf8-plain-text");
                    let _: bool = msg_send![pb, setString: &*prev_str, forType: &*pb_type];
                }
            });
        }
    }

    pub fn find_app_pid(app_name: &str) -> Result<(i32, String)> {
        // Prefer Regular GUI apps first, then fall back to Accessory (menu-bar) apps
        // so apps sitting in the menu bar after Cmd+W are still recognized as running.
        let regular = running_regular_apps();
        if let Some(app) = match_running_app(&regular, app_name) {
            return Ok((app.pid, app.app_name.clone()));
        }
        let all_gui = running_apps_with_policy(true);
        if let Some(app) = match_running_app(&all_gui, app_name) {
            return Ok((app.pid, app.app_name.clone()));
        }
        // Fallback to CGWindowList owners in case of non-regular helper apps with visible windows.
        let needle = app_name.trim().to_lowercase();
        if !needle.is_empty() {
            let all = cg_windows(
                K_CG_WINDOW_LIST_OPTION_ALL | K_CG_WINDOW_LIST_EXCLUDE_DESKTOP_ELEMENTS,
            );
            if let Some(win) = all
                .iter()
                .find(|w| w.app_name.to_lowercase() == needle)
                .or_else(|| all.iter().find(|w| w.app_name.to_lowercase().contains(&needle)))
            {
                return Ok((win.pid, win.app_name.clone()));
            }
        }
        bail!("Application “{app_name}” is not running")
    }

    fn host_app_hint() -> String {
        let exe = std::env::current_exe()
            .ok()
            .map(|p| p.display().to_string())
            .unwrap_or_default();
        if exe.contains("Chief.app/Contents/MacOS/") {
            return "Chief.app".into();
        }
        if let Ok(term) = std::env::var("TERM_PROGRAM") {
            let trimmed = term.trim();
            if !trimmed.is_empty() {
                return format!("your terminal/IDE ({trimmed}) or Chief.app");
            }
        }
        if std::env::var_os("TERM").is_some() {
            return "your terminal/IDE host app or Chief.app".into();
        }
        "Chief.app".into()
    }

    fn ensure_accessibility_trusted() -> Result<()> {
        unsafe {
            if AXIsProcessTrusted() {
                return Ok(());
            }
            // Prompt natively via macOS at most once per app session so the OS
            // dialog appears and registers this process in Accessibility settings.
            if !AX_PROMPTED.swap(true, Ordering::AcqRel) {
                let keys = [kAXTrustedCheckOptionPrompt as CFTypeRef];
                let values = [kCFBooleanTrue];
                let dict = CFDictionaryCreate(
                    ptr::null(),
                    keys.as_ptr(),
                    values.as_ptr(),
                    1,
                    &kCFTypeDictionaryKeyCallBacks as *const c_void,
                    &kCFTypeDictionaryValueCallBacks as *const c_void,
                );
                if let Some(options) = CfRef::wrap_owned(dict) {
                    if AXIsProcessTrustedWithOptions(options.as_ptr()) {
                        return Ok(());
                    }
                }
            }
        }
        let host = host_app_hint();
        Err(AccessibilityDenied {
            message: format!(
                "Accessibility permission is required to read app UI. Enable {host} in macOS System Settings → Privacy & Security → Accessibility."
            ),
        }
        .into())
    }

    pub fn inspect_app_ui(app_name: &str, max_nodes: usize) -> Result<AxSnapshot> {
        ensure_accessibility_trusted()?;
        let (pid, resolved_name) = find_app_pid(app_name)?;
        let win_list = list_windows().unwrap_or_default();
        let pid_wins: Vec<_> = win_list.iter().filter(|w| w.pid == pid).collect();
        let hidden = pid_wins.iter().any(|w| w.hidden);
        let has_window = pid_wins.iter().any(|w| w.has_window);
        let on_current_space = pid_wins.iter().any(|w| w.on_current_space);
        let limit = max_nodes.clamp(20, MAX_NODES_CAP);

        unsafe {
            let app_el = CfRef::wrap_owned(AXUIElementCreateApplication(pid))
                .context("Could not create AX handle for target app")?;
            let _ = AXUIElementSetMessagingTimeout(app_el.as_ptr(), 1.5);
            // Unlock Electron/Chromium background AX trees without activating the app.
            let manual_key = cf_str("AXManualAccessibility");
            let _ = AXUIElementSetAttributeValue(
                app_el.as_ptr(),
                manual_key.as_ptr(),
                kCFBooleanTrue,
            );

            let ax_type_id = AXUIElementGetTypeID();
            let mut queue: VecDeque<(CfRef, usize)> = VecDeque::new();
            let push_children = |parent: CFTypeRef, attr: &str, depth: usize, q: &mut VecDeque<(CfRef, usize)>| -> usize {
                let mut pushed = 0usize;
                if let Some(arr) = ax_copy_attr(parent, attr) {
                    if CFGetTypeID(arr.as_ptr()) == CFArrayGetTypeID() {
                        let count = CFArrayGetCount(arr.as_ptr()).min(250);
                        for i in 0..count {
                            let child = CFArrayGetValueAtIndex(arr.as_ptr(), i);
                            if !child.is_null() && CFGetTypeID(child) == ax_type_id {
                                if let Some(retained) = CfRef::retain(child) {
                                    q.push_back((retained, depth));
                                    pushed += 1;
                                }
                            }
                        }
                    }
                }
                pushed
            };

            // Start from app windows (preferring focused/main window first).
            if let Some(focused) = ax_copy_attr(app_el.as_ptr(), "AXFocusedWindow") {
                if CFGetTypeID(focused.as_ptr()) == ax_type_id {
                    queue.push_back((focused, 0));
                }
            }
            push_children(app_el.as_ptr(), "AXWindows", 0, &mut queue);
            if queue.is_empty() {
                push_children(app_el.as_ptr(), "AXChildren", 0, &mut queue);
            }

            let mut nodes = Vec::new();
            let mut visited = 0usize;
            let mut truncated = false;
            const MAX_VISITED: usize = 4000;
            const MAX_DEPTH: usize = 24;

            while let Some((el, depth)) = queue.pop_front() {
                visited += 1;
                if visited > MAX_VISITED {
                    truncated = true;
                    break;
                }
                let role = ax_string_attr(el.as_ptr(), "AXRole").unwrap_or_default();
                let title = ax_string_attr(el.as_ptr(), "AXTitle");
                let desc = ax_string_attr(el.as_ptr(), "AXDescription");
                let help = ax_string_attr(el.as_ptr(), "AXHelp");
                let placeholder = ax_string_attr(el.as_ptr(), "AXPlaceholderValue");
                let value = value_unless_secure(el.as_ptr(), &role);

                let label = combine_ax_label_parts(
                    title.as_deref(),
                    desc.as_deref(),
                    help.as_deref(),
                    placeholder.as_deref(),
                );
                let actions = ax_actions(el.as_ptr());
                let interactive = is_interactive_role(&role)
                    || actions.iter().any(|a| a == "AXPress" || a == "AXConfirm");
                let informative = !label.is_empty() || value.as_deref().is_some_and(|v| !v.is_empty());

                // Keep any informative text-bearing node (including custom/nested message containers)
                // as well as relevant interactive controls.
                if informative || (is_relevant_role(&role) && interactive) {
                    let id = nodes.len() + 1;
                    let node = AxNode {
                        id,
                        role: role.clone(),
                        label: truncate_chars(&label, 320),
                        value: value.map(|v| truncate_chars(&v, 480)),
                        actions,
                    };
                    nodes.push(node);
                    if nodes.len() >= limit {
                        truncated = true;
                        break;
                    }
                }

                if depth < MAX_DEPTH {
                    let pushed = push_children(el.as_ptr(), "AXChildren", depth + 1, &mut queue);
                    if pushed == 0 {
                        // Virtualized AppKit/Qt/Electron containers sometimes expose visible items
                        // via AXVisibleChildren, AXVisibleRows, AXRows, or AXContents.
                        for alt in ["AXVisibleChildren", "AXVisibleRows", "AXRows", "AXContents"] {
                            if push_children(el.as_ptr(), alt, depth + 1, &mut queue) > 0 {
                                break;
                            }
                        }
                    }
                }
            }

            Ok(AxSnapshot {
                app_name: resolved_name,
                pid,
                hidden,
                has_window,
                on_current_space,
                nodes,
                truncated,
            })
        }
    }

    fn is_interactive_role(role: &str) -> bool {
        matches!(
            role,
            "AXButton"
                | "AXTextField"
                | "AXTextArea"
                | "AXSearchField"
                | "AXComboBox"
                | "AXPopUpButton"
                | "AXCheckBox"
                | "AXRadioButton"
                | "AXLink"
                | "AXMenuItem"
                | "AXTab"
                | "AXRow"
                | "AXOutlineRow"
                | "AXCell"
        )
    }

    fn is_relevant_role(role: &str) -> bool {
        is_interactive_role(role)
            || matches!(
                role,
                "AXStaticText" | "AXHeading" | "AXWindow" | "AXGroup" | "AXWebArea" | "AXList"
            )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_focused_field_labelled_as_search_takes_typing_without_a_card() {
        let field = |role: &str, label: &str, above: &[&str]| FocusedField {
            role: role.into(),
            labels: vec![label.into()],
            ancestors: above.iter().map(|role| (*role).to_owned()).collect(),
            page_urls: above
                .iter()
                .filter(|role| **role == "AXWebArea")
                .map(|_| "https://shop.example.com/all".into())
                .collect(),
            ..FocusedField::default()
        };
        const PAGE: &[&str] = &["AXGroup", "AXWebArea", "AXGroup", "AXWindow"];
        const TOOLBAR: &[&str] = &["AXToolbar", "AXWindow"];
        let page = |role: &str, label: &str| is_search_entry_focus(&field(role, label, PAGE), true);
        for role in ["AXSearchField", "AXTextField", "AXComboBox"] {
            for label in ["Search", "Search input", "Поиск", "🔍 Поиск по сайту"] {
                assert!(page(role, label), "{role} {label}");
            }
            for label in ["", "Research notes", "Add a comment", "Reply to search team", "Message"] {
                assert!(!page(role, label), "{role} {label}");
            }
        }
        for role in ["AXTextArea", "AXSecureTextField", "AXGroup", "AXButton"] {
            assert!(!page(role, "Search"), "{role}");
        }
        let password = FocusedField { subrole: "AXSecureTextField".into(), ..field("AXTextField", "Search", PAGE) };
        assert!(!is_search_entry_focus(&password, true));

        let address_bar = field("AXTextField", "Address and search bar", TOOLBAR);
        assert!(is_search_entry_focus(&address_bar, true));
        assert!(!is_search_entry_focus(&address_bar, false), "an address bar needs a browser");
        assert!(is_search_entry_focus(&field("AXTextField", "Адресная строка и строка поиска", TOOLBAR), true));
        for above in [&["AXGroup"][..], &["AXGroup", "AXWebArea"][..], &[][..]] {
            assert!(!is_search_entry_focus(&field("AXTextField", "Search", above), true), "the walk did not finish");
        }
    }

    #[test]
    fn a_search_field_on_a_messenger_or_mail_page_still_asks() {
        let inside = |pages: usize, urls: &[&str]| {
            let mut ancestors = vec!["AXWebArea".to_owned(); pages];
            ancestors.push("AXWindow".into());
            let field = FocusedField {
                role: "AXTextField".into(),
                labels: vec!["Search".into()],
                ancestors,
                page_urls: urls.iter().map(|url| (*url).to_owned()).collect(),
                ..FocusedField::default()
            };
            is_search_entry_focus(&field, true)
        };
        let shop = "https://shop.example.com/search";
        assert!(inside(1, &[shop]));
        assert!(inside(2, &[shop, shop]));
        assert!(!inside(2, &[shop, "https://mail.google.com/mail/u/0/"]), "a frame inside a mail page");
        assert!(!inside(2, &["about:blank", shop]), "a frame with no address of its own");
        assert!(!inside(2, &[shop]), "one page did not tell its address");
        for url in [
            "https://web.telegram.org/k/", "https://web.whatsapp.com/", "https://app.slack.com/client/T1",
            "https://discord.com/channels/@me", "https://mail.google.com/mail/u/0/", "https://outlook.live.com/mail/0/",
            "https://www.icloud.com/mail/", "https://example.com/messages/12", "https://www.instagram.com/direct/inbox/",
            "https://www.linkedin.com/messaging/", "https://vk.com/im", "https://x.com/i/chat",
            "https://app.fastmail.com/", "about:srcdoc", "not a url",
        ] {
            assert!(!inside(1, &[url]), "{url}");
        }
        assert!(!inside(1, &[]), "an unknown page");
    }

    #[test]
    fn messengers_and_mail_are_known_by_their_bundle_whatever_their_name_is_in_the_system_language() {
        for id in [
            "com.apple.mail", "com.apple.MobileSMS", "ru.keepcoder.Telegram", "com.tdesktop.Telegram",
            "net.whatsapp.WhatsApp", "com.tinyspeck.slackmacgap", "com.hnc.Discord", "com.microsoft.Outlook",
            "com.microsoft.teams2", "com.tencent.xinWeChat", "com.readdle.SparkDesktop",
        ] {
            assert!(is_messaging_or_mail_bundle(id), "{id}");
        }
        for id in ["com.google.Chrome", "com.apple.Safari", "company.thebrowser.dia", "com.apple.Notes"] {
            assert!(!is_messaging_or_mail_bundle(id), "{id}");
        }
    }

    #[test]
    fn background_restore_puts_the_text_back_only_if_nobody_copied_since() {
        let now = std::time::Instant::now();
        let pending = || Some(PendingRestore { saved: Some("user copy".into()), change_count: 7, pasted_at: now });
        let mut restored = None;
        assert!(restore_if_unchanged(pending(), 7, |saved| restored = saved));
        assert_eq!(restored.as_deref(), Some("user copy"));

        let mut wrote = false;
        assert!(!restore_if_unchanged(pending(), 8, |_| wrote = true), "the user copied after the paste");
        assert!(!wrote, "their new copy is not overwritten");
        assert!(!restore_if_unchanged(None, 7, |_| wrote = true));
        assert!(!wrote);
    }

    #[test]
    fn a_second_paste_before_the_restore_saves_the_users_text_not_chiefs() {
        let pending = Some(PendingRestore { saved: Some("user copy".into()), change_count: 7, pasted_at: std::time::Instant::now() });
        assert_eq!(text_to_save(pending.clone(), 7, || Some("привет".into())).as_deref(), Some("user copy"));
        assert_eq!(text_to_save(pending, 9, || Some("newer copy".into())).as_deref(), Some("newer copy"), "the user copied meanwhile");
        assert_eq!(text_to_save(None, 3, || None), None);
    }

    #[test]
    fn a_restore_right_after_the_paste_waits_for_the_app_to_read_it_and_a_late_one_does_not() {
        use std::time::Duration;
        assert_eq!(restore_wait(Duration::from_millis(5)), Duration::from_millis(62), "a step that failed at once");
        assert_eq!(restore_wait(Duration::from_millis(120)), Duration::ZERO, "a confirmed paste restores at once");
    }

    #[test]
    fn gemini_composer_is_a_text_edit_but_read_only_regions_are_not() {
        for role in ["AXTextArea", "AXTextField", "AXSearchField", "AXComboBox"] {
            assert!(is_text_edit_role(role), "{role}");
        }
        for role in ["AXGroup", "AXStaticText", "AXWebArea", "AXScrollArea", "AXList", "AXButton", ""] {
            assert!(!is_text_edit_role(role), "{role}");
        }
    }

    #[test]
    fn a_slow_focus_answer_gets_a_second_longer_read() {
        let mut asked = Vec::new();
        let focused = first_answer(&FOCUS_READ_TIMEOUTS, |timeout| {
            asked.push(timeout);
            (timeout > 0.033).then_some("AXTextArea")
        });
        assert_eq!(focused, Some("AXTextArea"));
        assert_eq!(asked, FOCUS_READ_TIMEOUTS);
        let mut calls = 0;
        assert_eq!(first_answer(&FOCUS_READ_TIMEOUTS, |_| { calls += 1; Some(1) }), Some(1));
        assert_eq!(calls, 1);
    }

    #[test]
    fn merges_apps_across_spaces_hidden_and_windowless_states() {
        let running = vec![
            RunningAppRecord {
                app_name: "Dia".into(),
                bundle_id: "company.thebrowser.dia".into(),
                pid: 100,
                hidden: false,
            },
            RunningAppRecord {
                app_name: "Telegram".into(),
                bundle_id: "ru.keepcoder.Telegram".into(),
                pid: 200,
                hidden: false,
            },
            RunningAppRecord {
                app_name: "Slack".into(),
                bundle_id: "com.tinyspeck.slackmacgap".into(),
                pid: 300,
                hidden: true,
            },
            RunningAppRecord {
                app_name: "Notes".into(),
                bundle_id: "com.apple.Notes".into(),
                pid: 400,
                hidden: false,
            },
        ];
        let all_windows = vec![
            RawWindowRecord {
                app_name: "Dia".into(),
                pid: 100,
                window_id: 1,
                title: "Docs".into(),
            },
            // Telegram window exists on another Space (not in on_screen_ids)
            RawWindowRecord {
                app_name: "Telegram".into(),
                pid: 200,
                window_id: 2,
                title: "Telegram".into(),
            },
            // Slack is hidden (Cmd+H)
            RawWindowRecord {
                app_name: "Slack".into(),
                pid: 300,
                window_id: 3,
                title: "Workspace".into(),
            },
            // Notes has NO window (closed with Cmd+W)
        ];
        let on_screen: std::collections::HashSet<u32> = [1].into_iter().collect();

        let merged = merge_running_apps_and_windows(&running, &all_windows, &on_screen, 100);
        assert_eq!(merged.len(), 4);

        let dia = merged.iter().find(|w| w.app_name == "Dia").unwrap();
        assert!(dia.is_frontmost && dia.on_current_space && dia.has_window && !dia.hidden);

        let tg = merged.iter().find(|w| w.app_name == "Telegram").unwrap();
        assert!(!tg.on_current_space && tg.has_window && !tg.hidden && tg.window_id == 2);

        let slack = merged.iter().find(|w| w.app_name == "Slack").unwrap();
        assert!(slack.hidden && !slack.on_current_space && slack.has_window);

        let notes = merged.iter().find(|w| w.app_name == "Notes").unwrap();
        assert!(!notes.has_window && !notes.hidden && notes.window_id == 0);

        // Alias matching resolves Telegram Desktop -> Telegram and vscode -> Visual Studio Code
        assert_eq!(match_running_app(&running, "Telegram Desktop").unwrap().pid, 200);
        assert_eq!(match_running_app(&running, "slack").unwrap().pid, 300);

        // Snapshot formatting reports hidden/windowless clearly instead of claiming not running
        let hidden_snap = AxSnapshot {
            app_name: "Notes".into(),
            pid: 400,
            hidden: false,
            has_window: false,
            on_current_space: false,
            nodes: vec![],
            truncated: false,
        };
        let formatted = format_snapshot(&hidden_snap, MAX_AX_OUTPUT_BYTES);
        assert!(formatted.contains("no_open_window"));
        assert!(formatted.contains("App IS running"));
    }

    #[test]
    fn chat_target_mismatch_plans_quick_search_switch_instead_of_aborting() {
        let telegram_with_wrong_chat = AxSnapshot {
            app_name: "Telegram".into(),
            pid: 200,
            hidden: false,
            has_window: true,
            on_current_space: true,
            nodes: vec![
                AxNode {
                    id: 1,
                    role: "AXHeading".into(),
                    label: "Saved Messages".into(),
                    value: None,
                    actions: vec![],
                },
                // Even if the target channel is listed in the sidebar, that does NOT mean it is open.
                AxNode {
                    id: 2,
                    role: "AXRow".into(),
                    label: "AI News Channel".into(),
                    value: None,
                    actions: vec!["AXPress".into()],
                },
            ],
            truncated: false,
        };

        assert!(!active_chat_matches_target(
            "Saved Messages — Telegram",
            &telegram_with_wrong_chat,
            "AI News Channel"
        ));
        // Telegram MUST NOT use Cmd+K (hyperlink shortcut); it always plans safe sidebar search,
        // even if Cmd+K is explicitly passed as an override.
        assert_eq!(default_chat_search_shortcut("Telegram"), None);
        assert_eq!(default_chat_search_shortcut("Telegram Desktop"), None);
        assert_eq!(default_chat_search_shortcut("Telegram Lite"), None);
        assert_eq!(default_chat_search_shortcut("Slack"), Some("Cmd+K"));
        assert_eq!(
            plan_chat_switch(
                "Telegram",
                "Saved Messages — Telegram",
                &telegram_with_wrong_chat,
                "AI News Channel",
                Some("Cmd+K")
            ),
            ChatSwitchPlan::SwitchViaSidebarSearch {
                target_chat: "AI News Channel".into(),
            }
        );

        // Slack still uses verified Cmd+K quick switcher when active chat mismatches.
        assert_eq!(
            plan_chat_switch(
                "Slack",
                "Slack - general",
                &telegram_with_wrong_chat,
                "ops-alerts",
                None
            ),
            ChatSwitchPlan::SwitchViaQuickSearch {
                shortcut: "Cmd+K".into(),
                target_chat: "ops-alerts".into(),
            }
        );

        // WhatsApp / Messages default to Cmd+F quick search when active chat mismatches.
        assert_eq!(
            plan_chat_switch(
                "WhatsApp",
                "WhatsApp (2)",
                &telegram_with_wrong_chat,
                "Family Chat",
                None
            ),
            ChatSwitchPlan::SwitchViaQuickSearch {
                shortcut: "Cmd+F".into(),
                target_chat: "Family Chat".into(),
            }
        );

        // Once the active window title or heading matches the target chat (ignoring unread badges
        // and Cyrillic ё/е), no switcher keystrokes are needed.
        let telegram_on_target = AxSnapshot {
            app_name: "Telegram".into(),
            pid: 200,
            hidden: false,
            has_window: true,
            on_current_space: true,
            nodes: vec![AxNode {
                id: 1,
                role: "AXHeading".into(),
                label: "Артём и Команда (12)".into(),
                value: None,
                actions: vec![],
            }],
            truncated: false,
        };
        assert!(active_chat_matches_target(
            "Telegram (12)",
            &telegram_on_target,
            "Артем и Команда"
        ));
        assert_eq!(
            plan_chat_switch(
                "Telegram",
                "Telegram (12)",
                &telegram_on_target,
                "Артем и Команда",
                None
            ),
            ChatSwitchPlan::AlreadyOnTarget {
                matched_target: "Артем и Команда".into(),
            }
        );
    }

    #[test]
    fn content_pane_resolution_always_targets_right_pane_ge_55pct_with_zero_clicks() {
        let telegram_window = ScreenRect {
            x: 100.0,
            y: 50.0,
            width: 1200.0,
            height: 800.0,
        };
        let min_right_x = (telegram_window.x + telegram_window.width * 0.55).round() as i32;
        let sidebar_scroll = ScreenRect {
            x: 100.0,
            y: 110.0,
            width: 440.0,
            height: 740.0,
        };
        let messages_scroll = ScreenRect {
            x: 540.0,
            y: 110.0,
            width: 760.0,
            height: 670.0,
        };
        let tiny_composer = ScreenRect {
            x: 540.0,
            y: 785.0,
            width: 760.0,
            height: 55.0,
        };

        // 1. Two-pane layout: picks the right-hand message history AXScrollArea (>= 55% window width).
        let target = resolve_content_pane_target(
            telegram_window,
            &[sidebar_scroll, messages_scroll, tiny_composer],
        );
        assert!(target.from_ax_scroll_area);
        assert_eq!(target.scroll_point, (920, 445));
        assert!(target.scroll_point.0 >= min_right_x);

        // 2. Fallback when no AXScrollArea is exposed (Qt/Canvas): 72% width / 50% height inside window frame.
        let fallback = resolve_content_pane_target(telegram_window, &[]);
        assert!(!fallback.from_ax_scroll_area);
        assert_eq!(fallback.scroll_point, (964, 450));
        assert!(fallback.scroll_point.0 >= min_right_x);

        // 3. Wide sidebar-only AXScrollArea must NOT hijack the right-hand message pane; falls back to 72%/50%.
        let sidebar_only = resolve_content_pane_target(telegram_window, &[sidebar_scroll]);
        assert!(!sidebar_only.from_ax_scroll_area);
        assert_eq!(sidebar_only.scroll_point, (964, 450));
        assert!(sidebar_only.scroll_point.0 >= min_right_x);

        // 4. Full-window root AXScrollArea (common in Qt/Electron) is clamped into right pane (72% >= 55%)
        // so scrolling NEVER hits the left chat list sidebar.
        let full_pane = ScreenRect {
            x: 110.0,
            y: 120.0,
            width: 1180.0,
            height: 700.0,
        };
        let single = resolve_content_pane_target(telegram_window, &[full_pane]);
        assert!(single.from_ax_scroll_area);
        assert_eq!(single.scroll_point, (964, 470));
        assert!(single.scroll_point.0 >= min_right_x);

        // 5. Smooth chunking splits wheel deltas cleanly while preserving sign and total.
    }

    #[test]
    fn rejects_bottom_message_composer_and_verifies_sidebar_search_and_post_switch_target() {
        let win = ScreenRect {
            x: 100.0,
            y: 50.0,
            width: 1200.0,
            height: 800.0,
        };

        // 1. No hardcoded blind sidebar search click when AX does not expose the search field.
        assert_eq!(verified_sidebar_search_point(win, None), None);
        assert_eq!(
            verified_sidebar_search_point(
                win,
                Some(ScreenRect {
                    x: 120.0,
                    y: 80.0,
                    width: 240.0,
                    height: 30.0,
                })
            ),
            Some((240, 95))
        );

        // 2. Genuine top-left sidebar search input passes both general and sidebar verification.
        let sidebar_search = FocusedElementInfo {
            role: "AXTextField".into(),
            subrole: String::new(),
            label: "Search".into(),
            value: None,
            rect: Some(ScreenRect {
                x: 120.0,
                y: 80.0,
                width: 240.0,
                height: 30.0,
            }),
        };
        assert!(is_verified_search_input(&sidebar_search, win, true));
        assert!(is_verified_search_input(&sidebar_search, win, false));

        // Unlabeled Qt top-left sidebar search box inside top-left zone is also accepted.
        let qt_sidebar_search = FocusedElementInfo {
            role: "AXTextField".into(),
            subrole: String::new(),
            label: String::new(),
            value: None,
            rect: Some(ScreenRect {
                x: 118.0,
                y: 78.0,
                width: 220.0,
                height: 28.0,
            }),
        };
        assert!(is_verified_search_input(&qt_sidebar_search, win, true));

        // 3. Bottom message composer MUST BE REJECTED regardless of role or empty/composer label!
        let bottom_composer_textarea = FocusedElementInfo {
            role: "AXTextArea".into(),
            subrole: String::new(),
            label: "Write a message...".into(),
            value: None,
            rect: Some(ScreenRect {
                x: 460.0,
                y: 790.0,
                width: 780.0,
                height: 44.0,
            }),
        };
        assert!(!is_verified_search_input(&bottom_composer_textarea, win, true));
        assert!(!is_verified_search_input(&bottom_composer_textarea, win, false));

        let bottom_composer_textfield = FocusedElementInfo {
            role: "AXTextField".into(),
            subrole: String::new(),
            label: String::new(),
            value: None,
            rect: Some(ScreenRect {
                x: 460.0,
                y: 785.0,
                width: 760.0,
                height: 40.0,
            }),
        };
        assert!(!is_verified_search_input(&bottom_composer_textfield, win, true));
        assert!(!is_verified_search_input(&bottom_composer_textfield, win, false));

        let ru_composer = FocusedElementInfo {
            role: "AXTextField".into(),
            subrole: String::new(),
            label: "Написать сообщение".into(),
            value: None,
            rect: Some(ScreenRect {
                x: 150.0,
                y: 90.0,
                width: 220.0,
                height: 30.0,
            }),
        };
        assert!(!is_verified_search_input(&ru_composer, win, true));
        assert!(!is_verified_search_input(&ru_composer, win, false));

        // Right-pane in-chat search box is rejected when sidebar global search is required (Telegram).
        let in_chat_find = FocusedElementInfo {
            role: "AXSearchField".into(),
            subrole: "AXSearchField".into(),
            label: "Search in chat".into(),
            value: None,
            rect: Some(ScreenRect {
                x: 820.0,
                y: 80.0,
                width: 300.0,
                height: 28.0,
            }),
        };
        assert!(!is_verified_search_input(&in_chat_find, win, true));
        assert!(is_verified_search_input(&in_chat_find, win, false));

        // 4. Mandatory post-switch verification hard-aborts before scrolling if wrong chat is open.
        let wrong_chat_snap = AxSnapshot {
            app_name: "Telegram".into(),
            pid: 200,
            hidden: false,
            has_window: true,
            on_current_space: true,
            nodes: vec![
                AxNode {
                    id: 1,
                    role: "AXHeading".into(),
                    label: "Friend Alex".into(),
                    value: None,
                    actions: vec![],
                },
                // Even if "Wishes" appears in sidebar AXRow, active chat is STILL "Friend Alex".
                AxNode {
                    id: 2,
                    role: "AXRow".into(),
                    label: "Wishes".into(),
                    value: None,
                    actions: vec!["AXPress".into()],
                },
            ],
            truncated: false,
        };
        let err = verify_post_switch_target(
            "Telegram",
            "Telegram",
            &["Friend Alex".into()],
            &wrong_chat_snap,
            "Wishes",
        )
        .unwrap_err();
        assert!(err.to_string().contains("Aborted before scrolling"));
        assert!(err.to_string().contains("Wishes"));

        // Once the right-hand chat header matches target_chat (case-insensitive substring), gate passes.
        assert!(verify_post_switch_target(
            "Telegram",
            "Telegram",
            &["Alisa Wishes".into()],
            &wrong_chat_snap,
            "wishes",
        )
        .is_ok());
    }

    #[test]
    fn no_hardcoded_blind_sidebar_clicks_and_telegram_deep_link_resolution() {
        let win = ScreenRect {
            x: 100.0,
            y: 50.0,
            width: 1200.0,
            height: 800.0,
        };

        // 1. Hardcoded blind sidebar result clicks (e.g. x+145, y+118) are REMOVED:
        // when AX does not expose a matching sidebar result row, returns None!
        assert_eq!(verified_sidebar_result_point(win, None), None);
        // Accepts an AX result point strictly inside the left sidebar below the search bar.
        assert_eq!(
            verified_sidebar_result_point(win, Some((260, 210))),
            Some((260, 210))
        );
        // Rejects any AX point in the right-hand chat pane.
        assert_eq!(verified_sidebar_result_point(win, Some((920, 210))), None);

        // 2. Direct Telegram tg://resolve?domain=<handle> resolution for handles and t.me links.
        assert_eq!(
            telegram_resolve_url("@alisa_wishes").as_deref(),
            Some("tg://resolve?domain=alisa_wishes")
        );
        assert_eq!(
            telegram_resolve_url("https://t.me/alisa_wishes").as_deref(),
            Some("tg://resolve?domain=alisa_wishes")
        );
        assert_eq!(
            telegram_resolve_url("t.me/s/alisa_wishes").as_deref(),
            Some("tg://resolve?domain=alisa_wishes")
        );
        assert_eq!(
            telegram_resolve_url("tg://resolve?domain=alisa_wishes").as_deref(),
            Some("tg://resolve?domain=alisa_wishes")
        );
        // Plain names, private invite links, and malformed/injected handles are NOT resolved.
        assert_eq!(telegram_resolve_url("Wishes"), None);
        assert_eq!(telegram_resolve_url("https://t.me/+AbCdEf123"), None);
        assert_eq!(telegram_resolve_url("@bad;rm -rf /"), None);

        // Planning a Telegram switch with a handle chooses direct SwitchViaTelegramLink!
        let generic_qt_snap = AxSnapshot {
            app_name: "Telegram".into(),
            pid: 200,
            hidden: false,
            has_window: true,
            on_current_space: true,
            nodes: vec![AxNode {
                id: 1,
                role: "AXWindow".into(),
                label: "Telegram (3)".into(),
                value: None,
                actions: vec![],
            }],
            truncated: false,
        };
        assert_eq!(
            plan_chat_switch("Telegram", "Telegram (3)", &generic_qt_snap, "@alisa_wishes", None),
            ChatSwitchPlan::SwitchViaTelegramLink {
                url: "tg://resolve?domain=alisa_wishes".into(),
                target_chat: "@alisa_wishes".into(),
            }
        );

        // 3. 3-state post-switch verification distinguishes generic Qt title vs. confirmed mismatch:
        assert_eq!(
            evaluate_post_switch_target("Telegram", "Telegram (3)", &[], &generic_qt_snap, "Wishes"),
            PostSwitchVerification::InconclusiveGenericQt {
                observed: "Telegram (3)".into(),
            }
        );

        // Confirmed different chat name still hard-aborts (ConfirmedMismatch).
        assert_eq!(
            evaluate_post_switch_target(
                "Telegram",
                "Telegram",
                &["Friend Alex".into()],
                &generic_qt_snap,
                "Wishes"
            ),
            PostSwitchVerification::ConfirmedMismatch {
                observed: "Friend Alex".into(),
            }
        );

        // Matching header confirms switch (VerifiedMatch).
        assert_eq!(
            evaluate_post_switch_target(
                "Telegram",
                "Telegram",
                &["Wishes Channel".into()],
                &generic_qt_snap,
                "Wishes"
            ),
            PostSwitchVerification::VerifiedMatch
        );
    }

    #[test]
    fn unverified_target_chat_blocks_scrolling_and_message_pane_click_guard_protects_right_pane() {
        // 1. Scroll gate NEVER falls through to scrolling when target_chat is unverified.
        assert_eq!(
            decide_target_chat_scroll_gate(Some("Wishes"), false, None),
            ScrollGateDecision::BlockScrollUnverified { observed: None }
        );
        let inconclusive = PostSwitchVerification::InconclusiveGenericQt {
            observed: "Telegram".into(),
        };
        assert_eq!(
            decide_target_chat_scroll_gate(Some("Wishes"), false, Some(&inconclusive)),
            ScrollGateDecision::BlockScrollUnverified {
                observed: Some("Telegram".into()),
            }
        );

        // Confirmed mismatch ALWAYS aborts — even if skip_redundant_chat_switch was set.
        let mismatch = PostSwitchVerification::ConfirmedMismatch {
            observed: "Friend Alex".into(),
        };
        assert_eq!(
            decide_target_chat_scroll_gate(Some("Wishes"), false, Some(&mismatch)),
            ScrollGateDecision::AbortWrongChat {
                observed: "Friend Alex".into(),
            }
        );
        assert_eq!(
            decide_target_chat_scroll_gate(Some("Wishes"), true, Some(&mismatch)),
            ScrollGateDecision::AbortWrongChat {
                observed: "Friend Alex".into(),
            }
        );

        // VerifiedMatch permits scrolling and marks the target chat verified.
        assert_eq!(
            decide_target_chat_scroll_gate(
                Some("Wishes"),
                false,
                Some(&PostSwitchVerification::VerifiedMatch)
            ),
            ScrollGateDecision::AllowScroll {
                verified_target_chat: true,
            }
        );

        // Omitting target_chat (e.g. after model visually verified header) allows scrolling.
        assert_eq!(
            decide_target_chat_scroll_gate(None, false, None),
            ScrollGateDecision::AllowScroll {
                verified_target_chat: false,
            }
        );

        // 2. Messaging app detection & message-history/composer click guard.
        assert!(is_messaging_app("Telegram"));
        assert!(is_messaging_app("Telegram Desktop"));
        assert!(is_messaging_app("Slack"));
        assert!(!is_messaging_app("Google Chrome"));

        let win = ScreenRect {
            x: 100.0,
            y: 50.0,
            width: 1200.0,
            height: 800.0,
        };
        // Right-hand message history pane & composer (x >= 100 + 576 = 676, y >= 118) are protected.
        assert!(is_in_protected_message_pane((850, 420), win));
        assert!(is_in_protected_message_pane((900, 810), win));
        assert!(!is_safe_sidebar_navigation_point((850, 420), win));

        // Left-hand sidebar chat list & search bar are safe navigation targets.
        assert!(!is_in_protected_message_pane((240, 260), win));
        assert!(is_safe_sidebar_navigation_point((240, 260), win));
        assert!(is_safe_sidebar_navigation_point((210, 96), win));
    }

    #[test]
    fn safe_scroll_points_avoid_hud_rect_and_stay_in_right_pane_for_messaging_apps() {
        let win = ScreenRect {
            x: 100.0,
            y: 50.0,
            width: 1200.0,
            height: 800.0,
        };
        let min_right_x = (win.x + win.width * 0.55).round() as i32; // 760

        // Place Chief's floating HUD directly over the default right-pane center (964, 450).
        let hud = ScreenRect {
            x: 840.0,
            y: 200.0,
            width: 380.0,
            height: 360.0,
        };
        let pts = resolve_safe_scroll_points(win, &[], true, &[hud]);
        assert!(pts.primary.0 >= min_right_x, "primary {:?} must stay >= 55%", pts.primary);
        assert!(pts.fallback.0 >= min_right_x, "fallback {:?} must stay >= 55%", pts.fallback);
        assert!(
            !point_overlaps_any_rect(pts.primary, &[hud], 8.0),
            "primary {:?} must avoid HUD rect {:?}",
            pts.primary,
            hud
        );
        assert_ne!(pts.primary, pts.fallback);
        // Header (y < 134) and bottom composer (y > 758) are avoided.
        assert!(pts.primary.1 >= 134 && pts.primary.1 <= 758);
        assert!(pts.fallback.1 >= 134 && pts.fallback.1 <= 758);

        // General (non-messaging) app targets center-body and avoids HUD rect as well.
        let general_hud = ScreenRect {
            x: 620.0,
            y: 360.0,
            width: 240.0,
            height: 180.0,
        };
        let gen_pts = resolve_safe_scroll_points(win, &[], false, &[general_hud]);
        assert!(!point_overlaps_any_rect(gen_pts.primary, &[general_hud], 8.0));
        assert_ne!(gen_pts.primary, gen_pts.fallback);
    }

    #[test]
    fn enhanced_web_ax_classifies_browsers_and_electron_and_deduplicates_per_pid() {
        assert_eq!(
            classify_enhanced_ax_mode(Some("company.thebrowser.dia"), "Dia"),
            EnhancedAxMode::BrowserWebAx
        );
        assert_eq!(
            classify_enhanced_ax_mode(Some("com.google.Chrome"), "Google Chrome"),
            EnhancedAxMode::BrowserWebAx
        );
        assert_eq!(
            classify_enhanced_ax_mode(Some("com.microsoft.VSCode"), "Visual Studio Code"),
            EnhancedAxMode::ElectronAndWebAx
        );
        assert_eq!(
            classify_enhanced_ax_mode(Some("com.apple.TextEdit"), "TextEdit"),
            EnhancedAxMode::None
        );

        let mut seen = std::collections::HashSet::new();
        assert!(mark_enhanced_ax_pid_once(&mut seen, 39575));
        assert!(
            !mark_enhanced_ax_pid_once(&mut seen, 39575),
            "AXEnhancedUserInterface must only be set once per PID"
        );
        assert!(mark_enhanced_ax_pid_once(&mut seen, 40001));
        assert!(!mark_enhanced_ax_pid_once(&mut seen, 0));
    }

    #[test]
    fn web_ax_visibility_and_hit_test_reject_occluded_zero_area_and_sr_only_nodes() {
        let win = ScreenRect {
            x: 0.0,
            y: 33.0,
            width: 1728.0,
            height: 1084.0,
        };
        let web_area = ScreenRect {
            x: 6.0,
            y: 81.0,
            width: 1716.0,
            height: 1030.0,
        };
        let clip = intersect_screen_rects(win, web_area);

        // Zero-height clipped sidebar link (like 270x0) and 1x1 sr-only nodes are rejected.
        assert!(!is_visible_ax_candidate_rect(
            ScreenRect { x: 12.0, y: 976.0, width: 270.0, height: 0.0 },
            clip,
        ));
        assert!(!is_visible_ax_candidate_rect(
            ScreenRect { x: 6.0, y: 81.0, width: 1.0, height: 1.0 },
            clip,
        ));
        // Off-screen collapsed drawer control (negative x) is rejected.
        assert!(!is_visible_ax_candidate_rect(
            ScreenRect { x: -240.0, y: 90.0, width: 36.0, height: 36.0 },
            clip,
        ));
        // Real visible Search button at (208, 89, 36x36) passes cleanly.
        let search_btn = ScreenRect {
            x: 208.0,
            y: 89.0,
            width: 36.0,
            height: 36.0,
        };
        assert!(is_visible_ax_candidate_rect(search_btn, clip));

        // Hit-test accepting exact button or child icon inside button.
        assert!(hit_test_accepts_ax_candidate(search_btn, Some(search_btn), None, true));
        assert!(hit_test_accepts_ax_candidate(
            ScreenRect { x: 87.0, y: 41.0, width: 36.0, height: 36.0 },
            Some(ScreenRect { x: 87.0, y: 44.0, width: 36.0, height: 31.0 }),
            None,
            false,
        ));

        // Occluded hidden button behind a different covering element (e.g. Gemini logo or wide
        // unrelated overlay container) is strictly REJECTED!
        let hidden_btn = ScreenRect {
            x: 20.0,
            y: 93.0,
            width: 36.0,
            height: 32.0,
        };
        let covering_logo = ScreenRect {
            x: 12.0,
            y: 88.0,
            width: 140.0,
            height: 44.0,
        };
        let unrelated_panel = ScreenRect {
            x: 6.0,
            y: 81.0,
            width: 288.0,
            height: 1030.0,
        };
        assert!(!hit_test_accepts_ax_candidate(
            hidden_btn,
            Some(covering_logo),
            Some(unrelated_panel),
            false,
        ));

        // Inner <p> / AXStaticText child inside a wide AXTextArea / contenteditable editor
        // MUST be accepted so Gemini/web prompt boxes are never falsely treated as occluded!
        let prompt_editor = ScreenRect {
            x: 340.0,
            y: 720.0,
            width: 760.0,
            height: 92.0,
        };
        let inner_p_child = ScreenRect {
            x: 360.0,
            y: 742.0,
            width: 310.0,
            height: 14.0,
        };
        assert!(hit_test_accepts_ax_candidate(
            prompt_editor,
            Some(inner_p_child),
            None,
            false,
        ));
    }

    #[test]
    fn swiftui_and_web_editors_with_an_insertion_point_count_as_editable() {
        for role in ["AXTextArea", "AXTextField", "AXSearchField", "AXComboBox"] {
            assert!(is_editable_focus(role, false), "{role}");
        }
        for role in ["AXGroup", "AXWebArea", "AXScrollArea", ""] {
            assert!(is_editable_focus(role, true), "{role} with AXSelectedTextRange");
            assert!(!is_editable_focus(role, false), "{role} without an insertion point");
        }
        assert!(!is_editable_focus("AXStaticText", true), "selectable labels are not inputs");
    }

    #[test]
    fn a_replaced_branch_is_forgotten_and_read_again_without_touching_its_siblings() {
        // window -> page -> (header -> clock text, field -> button -> button text)
        let mut tree = WalkTree::default();
        let window = tree.add(None);
        let page = tree.add(Some(window));
        let (header, field) = (tree.add(Some(page)), tree.add(Some(page)));
        let (clock, button) = (tree.add(Some(header)), tree.add(Some(field)));
        let text = tree.add(Some(button));

        // The clock ticked: only the header is read again.
        tree.refresh(tree.parent(clock).unwrap());
        assert!(!tree.is_live(clock));
        assert!([window, page, header, field, button, text].iter().all(|&id| tree.is_live(id)));
        let new_clock = tree.add(Some(header));

        // The button was replaced. Its text is found dead first, then the button itself.
        tree.refresh(tree.parent(text).unwrap());
        assert!(tree.is_live(button) && !tree.is_live(text));
        tree.refresh(tree.parent(button).unwrap());
        assert!(!tree.is_live(button), "the old button must leave the result");
        let new_button = tree.add(Some(field));
        assert!(tree.is_live(new_button) && tree.is_live(new_clock) && tree.is_live(field));

        // A replaced page takes every descendant with it, at any depth.
        tree.refresh(page);
        assert!([header, field, new_clock, new_button].iter().all(|&id| !tree.is_live(id)));
        assert!(tree.is_live(page) && tree.is_live(window));
    }

    #[test]
    fn menu_bar_clock_detection_matches_clock_extras_and_validates_visible_menu_bar() {
        assert!(is_clock_menu_item("com.apple.menuextra.clock", "", "", ""));
        assert!(is_clock_menu_item("", "Вт 23 дек. 17:40", "", ""));
        assert!(is_clock_menu_item("", "", "5:40 PM", ""));
        assert!(is_clock_menu_item("", "Часы", "", ""));
        assert!(!is_clock_menu_item("com.apple.controlcenter.wifi", "Wi-Fi", "Wi-Fi", ""));
        assert!(!is_clock_menu_item("com.apple.controlcenter.battery", "Battery 94%", "", ""));

        // Primary display menu bar
        let primary = ScreenRect { x: 0.0, y: 0.0, width: 1512.0, height: 982.0 };
        assert!(is_valid_menu_bar_clock_rect(
            ScreenRect { x: 1380.0, y: 4.0, width: 112.0, height: 24.0 },
            primary
        ));
        // Secondary external display with positive X offset and different resolution
        let external = ScreenRect { x: 1512.0, y: 0.0, width: 2560.0, height: 1440.0 };
        assert!(is_valid_menu_bar_clock_rect(
            ScreenRect { x: 3940.0, y: 2.0, width: 110.0, height: 24.0 },
            external
        ));
        // Auto-hidden menu bar (y above screen) or content-area rect -> rejected
        assert!(!is_valid_menu_bar_clock_rect(
            ScreenRect { x: 1380.0, y: -24.0, width: 112.0, height: 24.0 },
            primary
        ));
        assert!(!is_valid_menu_bar_clock_rect(
            ScreenRect { x: 1380.0, y: 120.0, width: 112.0, height: 24.0 },
            primary
        ));
    }
}
