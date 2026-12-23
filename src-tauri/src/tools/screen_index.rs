//! Budgeted hybrid `ScreenIndex` (Spatial DOM) combining universal Apple Vision OCR
//! (`VNRecognizeTextRequest`) with a strictly time-bounded (`<= 40ms`, `max_depth = 5`)
//! shallow Accessibility enrichment layer.
//!
//! Produces sequentially numbered `#1..#N` spatial nodes with exact global [`LogicalRect`]s,
//! computes compact deltas across captures, resolves `node_id` / fuzzy `text_query` targets
//! for zero-focus-steal overlay annotations and clicks, and drives Companion mode's
//! Text-First / Image-On-Demand routing.

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Monotonic node ID counter across every `ScreenIndex` snapshot so a `#node_id` from an earlier
/// screen capture can never collide with a node in a newer snapshot.
static NEXT_NODE_ID: AtomicUsize = AtomicUsize::new(1);

use crate::os::ax::{self, AppAutomation, InteractiveAxElement};
use crate::os::coords::{
    DisplayGeometry, ImageFrameGeometry, ImagePoint, ImageRect, LogicalPoint, LogicalRect,
    NormalizedTopLeftRect, DEFAULT_POINT_HIGHLIGHT_LOGICAL_PX,
};
use crate::os::live_capture::{self, LiveFrame};
use crate::os::vision_ocr::{self, RawOcrBox};
use crate::tools::screen::PixelCropRect;

/// Hard wall-clock cap (ms) for secondary AX enrichment so heavy Electron/Qt/Chrome trees never hang.
/// A clean walk of a Chrome page takes 25-60ms; the ceiling only matters under load, where it keeps
/// Chrome's depth-10 web DOM buttons from being truncated mid-BFS.
pub const AX_ENRICHMENT_BUDGET_MS: u64 = 120;
/// Maximum BFS depth for secondary AX interactive control discovery (deep enough for Chromium/Angular/React AXWebArea buttons at depth 10–14).
pub const AX_MAX_DEPTH: usize = 16;
/// Maximum AX elements gathered per enrichment pass.
pub const AX_MAX_ELEMENTS: usize = 80;
/// Maximum merged nodes stored in a single `ScreenIndex` (keeps prompt ~300–900 tokens).
pub const MAX_INDEX_NODES: usize = 160;
/// Minimum nodes for text-first screen turns without uploading a base64 screenshot.
pub const TEXT_FIRST_MIN_NODES: usize = 8;
/// Maximum age (ms) for a Speech-Onset pre-staged `ScreenIndex` to be reused directly.
pub const PRESTAGE_FRESH_MAX_AGE_MS: u64 = 3500;
/// Maximum width (logical pt) for preserving an AX control container rect around inner OCR text.
pub const MAX_AX_CONTROL_WIDTH: f64 = 600.0;
/// Maximum height (logical pt) for preserving an AX control container rect around inner OCR text.
pub const MAX_AX_CONTROL_HEIGHT: f64 = 120.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NodeSource {
    Ocr,
    Ax,
    Merged,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScreenNode {
    pub id: usize,
    pub role: String,
    pub text: String,
    pub rect: LogicalRect,
    pub source: NodeSource,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScreenDelta {
    pub app_changed: Option<(String, String)>,
    pub window_changed: Option<(String, String)>,
    pub appeared: Vec<String>,
    pub removed: Vec<String>,
}

impl ScreenDelta {
    pub fn is_empty(&self) -> bool {
        self.app_changed.is_none()
            && self.window_changed.is_none()
            && self.appeared.is_empty()
            && self.removed.is_empty()
    }
}

#[derive(Clone, Debug)]
pub struct ScreenIndex {
    pub captured_at: Instant,
    pub app_name: String,
    pub pid: i32,
    pub window_title: String,
    pub display: DisplayGeometry,
    pub window_rect: LogicalRect,
    pub frame_fingerprint: u64,
    pub nodes: Vec<ScreenNode>,
    pub ax_elapsed_ms: u64,
    pub ax_timed_out: bool,
    pub ocr_elapsed_ms: u64,
    pub delta: ScreenDelta,
    /// Live global cursor coordinates at capture time.
    pub cursor: Option<LogicalPoint>,
    /// Smallest spatial node currently under the cursor, if any.
    pub hovered_node_id: Option<usize>,
    /// Currently highlighted text in `AXFocusedUIElement` (`AXSelectedText`, <5ms).
    pub selected_text: Option<String>,
    /// Active browser tab URL (`AXDocument` / `AXWebArea`), if frontmost app is a browser.
    pub active_url: Option<String>,
    /// Every line read from the pixels, for the check before a click; the model never sees it. In
    /// `nodes` a longer AX name can replace the text of a control, and a dense page is cut. `None`
    /// when the pixels were not read.
    pub screen_text: Option<Vec<ScreenNode>>,
    /// Compact map of visible on-screen windows (`CGWindowList`, <2ms, zero permissions).
    pub open_windows: Vec<ax::OpenWindowSummary>,
}

/// One OCR-subtracted Set-of-Mark tag (`[1]..[24]`) stamped over unlabeled interactive controls or
/// compact visual icon candidates (`14–56pt`).
#[derive(Clone, Debug, PartialEq)]
pub struct SomTag {
    pub id: usize,
    pub rect: LogicalRect,
    pub label: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedTarget {
    pub rect: LogicalRect,
    pub node_id: Option<usize>,
    pub matched_text: Option<String>,
    pub display: DisplayGeometry,
}

#[derive(Clone, Debug, PartialEq)]
pub enum VisualAttachDecision {
    /// Text-first: `ScreenIndex` has sufficient structure and query doesn't require raw pixels.
    TextOnly,
    /// Deictic query ("это", "тут", "this", "here") over a non-text area under cursor -> compact 300x300 RAM crop.
    AttachCursorMicroCrop { center: LogicalPoint },
    /// Attach compressed JPEG crop from the one-shot RAM frame.
    AttachLatestCrop { reason: &'static str },
}

/// Pre-staged local RAM snapshot combining the structured `ScreenIndex` and optional ephemeral
/// BGRA frame (dropped immediately when a turn does not need screen context).
#[derive(Clone, Debug)]
pub struct PreStagedScreen {
    pub index: ScreenIndex,
    pub frame: Option<LiveFrame>,
}

/// Shared Tauri-managed store holding the latest locally pre-staged `ScreenIndex` + ephemeral RAM frame.
#[derive(Default)]
pub struct ScreenIndexStore {
    latest: Mutex<Option<PreStagedScreen>>,
}

impl ScreenIndexStore {
    pub fn update(&self, index: ScreenIndex, frame: Option<LiveFrame>) {
        *self.latest.lock().unwrap_or_else(|e| e.into_inner()) = Some(PreStagedScreen { index, frame });
    }

    pub fn latest(&self) -> Option<ScreenIndex> {
        self.latest
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|p| p.index.clone())
    }

    pub fn latest_fresh_staged(&self, max_age_ms: u64) -> Option<PreStagedScreen> {
        let current_pid = crate::os::current().frontmost_app().map(|(pid, _)| pid);
        let guard = self.latest.lock().unwrap_or_else(|e| e.into_inner());
        guard.as_ref().and_then(|staged| {
            let same_app = current_pid.is_none_or(|pid| {
                pid == staged.index.pid || pid == std::process::id() as i32
            });
            if same_app
                && staged.frame.is_some()
                && staged.index.captured_at.elapsed() <= Duration::from_millis(max_age_ms)
            {
                Some(staged.clone())
            } else {
                None
            }
        })
    }

    /// Drops any unused pre-staged RAM frame immediately (privacy & memory hygiene for non-screen turns).
    pub fn discard_unused_frame(&self) {
        let mut guard = self.latest.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(staged) = guard.as_mut() {
            staged.frame = None;
        }
    }
}

fn is_ax_control_container_role(role: &str) -> bool {
    matches!(
        role,
        "AXTextField" | "AXSearchField" | "AXButton" | "AXPopUpButton" | "AXTab" | "AXComboBox"
    )
}

fn is_reasonable_ax_control_rect(rect: LogicalRect) -> bool {
    rect.is_valid()
        && rect.width <= MAX_AX_CONTROL_WIDTH
        && rect.height <= MAX_AX_CONTROL_HEIGHT
}

/// Short, token-friendly role label from an Accessibility role name.
pub fn compact_ax_role(role: &str) -> String {
    match role {
        "AXButton" => "button".into(),
        "AXSearchField" => "searchfield".into(),
        "AXTextField" | "AXComboBox" => "input".into(),
        "AXLink" => "link".into(),
        "AXTab" => "tab".into(),
        "AXMenuItem" => "menu".into(),
        "AXCheckBox" => "checkbox".into(),
        "AXRadioButton" => "radio".into(),
        "AXPopUpButton" => "dropdown".into(),
        other => other
            .strip_prefix("AX")
            .unwrap_or(other)
            .to_ascii_lowercase(),
    }
}

/// Merges universal Vision OCR observations with time-budgeted AX interactive elements,
/// deduplicating overlapping regions and returning sequentially numbered `#1..#N` nodes.
pub fn merge_and_deduplicate_nodes(
    ocr_boxes: &[RawOcrBox],
    ax_elements: &[InteractiveAxElement],
    container: LogicalRect,
    max_nodes: usize,
) -> Vec<ScreenNode> {
    let mut nodes: Vec<ScreenNode> = Vec::new();

    // 1. Project OCR observations into global CoreGraphics logical coordinates.
    for obs in ocr_boxes {
        let text = normalize_space(&obs.text);
        if text.is_empty() {
            continue;
        }
        let norm = NormalizedTopLeftRect::new(obs.x_left, obs.y_top, obs.width, obs.height);
        let rect = norm.to_logical_in(container);
        if !rect.is_valid() {
            continue;
        }
        nodes.push(ScreenNode {
            id: 0,
            role: "text".into(),
            text,
            rect,
            source: NodeSource::Ocr,
        });
    }

    // 2. Enrich with AX interactive elements, merging when overlapping an OCR box or adding
    //    icon-only / non-OCR controls cleanly.
    for ax_el in ax_elements {
        let ax_rect: LogicalRect = ax_el.rect.into();
        if !ax_rect.is_valid() {
            continue;
        }
        let ax_role = compact_ax_role(&ax_el.role);
        let ax_label = normalize_space(&ax_el.label);

        let is_control_container =
            is_ax_control_container_role(&ax_el.role) && is_reasonable_ax_control_rect(ax_rect);

        let mut merged_into: Option<usize> = None;
        let mut best_score = 0.0f64;
        for (idx, existing) in nodes.iter().enumerate() {
            let iou = existing.rect.iou(ax_rect);
            let ocr_inside_ax = ax_rect.contains_point(existing.rect.center())
                && existing.rect.x >= ax_rect.x - 6.0
                && existing.rect.right() <= ax_rect.right() + 6.0
                && existing.rect.y >= ax_rect.y - 6.0
                && existing.rect.bottom() <= ax_rect.bottom() + 6.0;
            let center_in = ax_rect.contains_point(existing.rect.center())
                || existing.rect.contains_point(ax_rect.center());
            let same_text = !ax_label.is_empty()
                && existing.text.eq_ignore_ascii_case(&ax_label);
            let overlap_match = iou >= 0.30
                || (is_control_container && ocr_inside_ax)
                || (center_in && (iou >= 0.12 || same_text));
            if overlap_match {
                let score = iou
                    + if same_text { 0.5 } else { 0.0 }
                    + if is_control_container && ocr_inside_ax { 0.35 } else { 0.0 };
                if score > best_score {
                    best_score = score;
                    merged_into = Some(idx);
                }
            }
        }

        if let Some(idx) = merged_into {
            let target = &mut nodes[idx];
            // Prevent OCR/AX label contamination: only merge a broader AX container's label onto
            // an OCR box when their geometries tightly correspond or the AX label genuinely
            // refines the OCR text — never attach an unrelated container's description onto a
            // small overlapping logo or sibling text.
            let tight_geo = target.rect.iou(ax_rect) >= 0.35
                || ax_rect.area() <= target.rect.area() * 3.5;
            let text_related = !ax_label.is_empty()
                && (ax_label.to_lowercase().contains(&target.text.to_lowercase())
                    || target.text.to_lowercase().contains(&ax_label.to_lowercase()));
            if tight_geo || text_related {
                target.role = ax_role;
                // `Merged` vouches for text read from the pixels: two overlapping controls have none.
                if target.source != NodeSource::Ax {
                    target.source = NodeSource::Merged;
                }
                if !ax_label.is_empty()
                    && (target.text.len() < 2
                        || (ax_label.len() > target.text.len() + 4 && (tight_geo || text_related)))
                {
                    target.text = ax_label;
                }
                if is_control_container
                    || (ax_rect.area() <= target.rect.area() * 4.5
                        && ax_rect.width <= container.width * 0.85)
                {
                    target.rect = ax_rect;
                }
            } else {
                // Keep both distinct: preserve the OCR text node as-is and add the AX control
                // separately so neither contaminates the other's label or role.
                nodes.push(ScreenNode {
                    id: 0,
                    role: ax_role,
                    text: if ax_label.is_empty() {
                        compact_ax_role(&ax_el.role)
                    } else {
                        ax_label
                    },
                    rect: ax_rect,
                    source: NodeSource::Ax,
                });
            }
        } else {
            // Avoid adding duplicate AX controls that occupy the exact same rect.
            let dup_ax = nodes.iter().any(|n| {
                n.source == NodeSource::Ax
                    && n.rect.iou(ax_rect) >= 0.65
                    && n.text.eq_ignore_ascii_case(&ax_label)
            });
            if !dup_ax {
                nodes.push(ScreenNode {
                    id: 0,
                    role: ax_role,
                    text: if ax_label.is_empty() {
                        compact_ax_role(&ax_el.role)
                    } else {
                        ax_label
                    },
                    rect: ax_rect,
                    source: NodeSource::Ax,
                });
            }
        }
    }

    // 3. Sort top-to-bottom (row-quantized to 12px bands), then left-to-right.
    nodes.sort_by(|a, b| {
        let row_a = (a.rect.y / 12.0).floor() as i64;
        let row_b = (b.rect.y / 12.0).floor() as i64;
        row_a
            .cmp(&row_b)
            .then_with(|| a.rect.x.total_cmp(&b.rect.x))
    });

    nodes.truncate(max_nodes.max(1));
    let start_id = NEXT_NODE_ID.fetch_add(nodes.len(), Ordering::Relaxed);
    for (idx, node) in nodes.iter_mut().enumerate() {
        node.id = start_id + idx;
    }
    nodes
}

/// Computes a compact diff against the previous `ScreenIndex` (app/window change + appeared/removed text).
pub fn compute_delta(
    previous: Option<&ScreenIndex>,
    app_name: &str,
    window_title: &str,
    current_nodes: &[ScreenNode],
) -> ScreenDelta {
    let Some(prev) = previous else {
        return ScreenDelta::default();
    };
    let mut delta = ScreenDelta::default();
    if !prev.app_name.eq_ignore_ascii_case(app_name) {
        delta.app_changed = Some((prev.app_name.clone(), app_name.to_owned()));
    }
    if prev.window_title != window_title {
        delta.window_changed = Some((prev.window_title.clone(), window_title.to_owned()));
    }

    let prev_set: HashSet<String> = prev
        .nodes
        .iter()
        .map(|n| normalize_match_key(&n.text))
        .filter(|s| !s.is_empty())
        .collect();
    let curr_set: HashSet<String> = current_nodes
        .iter()
        .map(|n| normalize_match_key(&n.text))
        .filter(|s| !s.is_empty())
        .collect();

    let mut seen_app = HashSet::new();
    for node in current_nodes {
        let key = normalize_match_key(&node.text);
        if !key.is_empty() && !prev_set.contains(&key) && seen_app.insert(key) {
            delta.appeared.push(truncate_chars(&node.text, 90));
            if delta.appeared.len() >= 14 {
                break;
            }
        }
    }

    let mut seen_rem = HashSet::new();
    for node in &prev.nodes {
        let key = normalize_match_key(&node.text);
        if !key.is_empty() && !curr_set.contains(&key) && seen_rem.insert(key) {
            delta.removed.push(truncate_chars(&node.text, 90));
            if delta.removed.len() >= 8 {
                break;
            }
        }
    }

    delta
}

/// Maximum character count per node text serialized into `[Live ScreenIndex]`.
const DENSE_PROMPT_NODE_CHAR_LIMIT: usize = 88;
/// Maximum byte size of `[Live ScreenIndex]` before trailing nodes are omitted.
const DENSE_PROMPT_BYTE_LIMIT: usize = 3400;

/// Serialized `[Live ScreenIndex]` prompt block with explicit truncation counts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DensePromptIndex {
    pub text: String,
    pub omitted_nodes: usize,
    pub truncated_nodes: usize,
}

impl DensePromptIndex {
    pub fn is_truncated(&self) -> bool {
        self.omitted_nodes > 0 || self.truncated_nodes > 0
    }
}

impl ScreenIndex {
    /// Serializes the spatial DOM into a dense ~300–900 token text block for Claude,
    /// tracking whether any nodes were dropped at the byte cap or trimmed at the per-node char cap.
    pub fn to_dense_prompt(&self) -> DensePromptIndex {
        let mut out = String::with_capacity(2048);
        out.push_str(&format!(
            "[Live ScreenIndex] App: {} | Window: {} | Display: {}x{}@{:.1}x | Bounds: ({:.0},{:.0} {:.0}x{:.0}) | Nodes: {} (ocr={}ms, ax={}ms{})\n",
            self.app_name,
            if self.window_title.is_empty() {
                "-"
            } else {
                &self.window_title
            },
            self.display.bounds.width.round() as i32,
            self.display.bounds.height.round() as i32,
            self.display.backing_scale,
            self.window_rect.x,
            self.window_rect.y,
            self.window_rect.width,
            self.window_rect.height,
            self.nodes.len(),
            self.ocr_elapsed_ms,
            self.ax_elapsed_ms,
            if self.ax_timed_out { " cap" } else { "" },
        ));

        // Rich low-latency context header (cursor, hovered node, selected text, active browser URL, open windows).
        let mut meta_parts: Vec<String> = Vec::new();
        if let Some(cur) = self.cursor {
            if let Some(hid) = self.hovered_node_id {
                meta_parts.push(format!("Cursor: ({:.0},{:.0}) over node_id={hid}", cur.x, cur.y));
            } else {
                meta_parts.push(format!("Cursor: ({:.0},{:.0}) [non-text area]", cur.x, cur.y));
            }
        }
        if let Some(ref sel) = self.selected_text {
            meta_parts.push(format!("Selected: \"{}\"", truncate_chars(sel, 140)));
        }
        if let Some(ref url) = self.active_url {
            meta_parts.push(format!("URL: {}", truncate_chars(url, 140)));
        }
        if !meta_parts.is_empty() {
            out.push_str(&meta_parts.join(" | "));
            out.push('\n');
        }
        if !self.open_windows.is_empty() {
            let win_summary = self
                .open_windows
                .iter()
                .take(8)
                .map(|w| {
                    if w.title.is_empty() || w.title.eq_ignore_ascii_case(&w.app_name) {
                        format!(
                            "{} [{:.0},{:.0} {:.0}x{:.0}]",
                            w.app_name, w.rect.x, w.rect.y, w.rect.width, w.rect.height
                        )
                    } else {
                        format!(
                            "{} ({}) [{:.0},{:.0} {:.0}x{:.0}]",
                            w.app_name,
                            truncate_chars(&w.title, 28),
                            w.rect.x,
                            w.rect.y,
                            w.rect.width,
                            w.rect.height
                        )
                    }
                })
                .collect::<Vec<_>>()
                .join("; ");
            out.push_str(&format!("OpenWindows: {win_summary}\n"));
        }

        if !self.delta.is_empty() {
            let mut parts = Vec::new();
            if let Some((from, to)) = &self.delta.app_changed {
                parts.push(format!("app {from} -> {to}"));
            }
            if let Some((from, to)) = &self.delta.window_changed {
                parts.push(format!("window \"{from}\" -> \"{to}\""));
            }
            if !self.delta.appeared.is_empty() {
                let sample = self
                    .delta
                    .appeared
                    .iter()
                    .take(6)
                    .map(|s| format!("\"{s}\""))
                    .collect::<Vec<_>>()
                    .join(", ");
                parts.push(format!("+{} appeared: {sample}", self.delta.appeared.len()));
            }
            if !self.delta.removed.is_empty() {
                let sample = self
                    .delta
                    .removed
                    .iter()
                    .take(4)
                    .map(|s| format!("\"{s}\""))
                    .collect::<Vec<_>>()
                    .join(", ");
                parts.push(format!("-{} removed: {sample}", self.delta.removed.len()));
            }
            out.push_str("Delta: ");
            out.push_str(&parts.join(" | "));
            out.push('\n');
        }

        if self.nodes.is_empty() {
            out.push_str("(No text or interactive controls detected on screen.)\n");
            return DensePromptIndex {
                text: out,
                omitted_nodes: 0,
                truncated_nodes: 0,
            };
        }

        let mut omitted_nodes = 0usize;
        let mut truncated_nodes = 0usize;
        for (idx, node) in self.nodes.iter().enumerate() {
            if node.text.chars().count() > DENSE_PROMPT_NODE_CHAR_LIMIT {
                truncated_nodes += 1;
            }
            let text = truncate_chars(&node.text, DENSE_PROMPT_NODE_CHAR_LIMIT);
            out.push_str(&format!(
                "\"{}\" [{}] node_id={} @({:.0},{:.0} {:.0}x{:.0})\n",
                text,
                node.role,
                node.id,
                node.rect.x,
                node.rect.y,
                node.rect.width,
                node.rect.height,
            ));
            if out.len() >= DENSE_PROMPT_BYTE_LIMIT {
                omitted_nodes = self.nodes.len().saturating_sub(idx + 1);
                out.push_str(&format!("... ({omitted_nodes} more nodes omitted)\n"));
                break;
            }
        }
        DensePromptIndex {
            text: out,
            omitted_nodes,
            truncated_nodes,
        }
    }

    /// Serializes the spatial DOM into a dense ~300–900 token text block for Claude.
    pub fn to_dense_prompt_text(&self) -> String {
        self.to_dense_prompt().text
    }

    /// `true` when serializing this index for the prompt drops nodes at the 3,400-byte limit
    /// or trims any node's text at the 88-character limit.
    #[cfg(test)]
    pub fn is_prompt_truncated(&self) -> bool {
        self.to_dense_prompt().is_truncated()
    }

    /// `false` for an index built during a click loop from the AX tree alone: it lacks plain text,
    /// so it must not stand in for a full one.
    pub(crate) fn has_ocr_text(&self) -> bool {
        self.screen_text.is_some() || has_ocr(&self.nodes)
    }

    /// This index with only the controls and the window of a newer AX walk: the text read earlier belongs to an
    /// older screen, so the caller reads the pixels again before a click.
    pub(crate) fn with_controls(&self, elements: &[InteractiveAxElement], window_rect: LogicalRect) -> Self {
        let nodes = merge_and_deduplicate_nodes(&[], elements, window_rect, MAX_INDEX_NODES);
        Self { nodes, window_rect, screen_text: None, ..self.clone() }
    }

    /// Every text the user can read at `point`: the nodes under it and whatever is written on the
    /// innermost clickable control there, because a button reacts to its padding as well. A big
    /// control (a chat row, a card) counts only when the text fills it or belongs to its name: a
    /// preview line is content.
    pub(crate) fn texts_at(&self, point: LogicalPoint) -> impl Iterator<Item = &str> {
        let area = |n: &ScreenNode| n.rect.width * n.rect.height;
        let control = self
            .nodes
            .iter()
            .filter(|n| {
                n.source != NodeSource::Ocr
                    && n.rect.contains_point(point)
                    && matches!(
                        n.role.as_str(),
                        "button" | "link" | "tab" | "menu" | "checkbox" | "radio" | "dropdown"
                    )
            })
            .min_by(|a, b| area(a).total_cmp(&area(b)))
            .map(|n| (n.rect, if is_named_control(&n.role, &n.text) { n.text.to_lowercase() } else { String::new() }));
        // One OCR line can run across two neighbouring buttons, so any real overlap counts.
        let written_on = |(control, name): &(LogicalRect, String), node: &ScreenNode| {
            let (text, label) = (node.rect, node.text.to_lowercase());
            let related = !name.is_empty() && (label.contains(name.as_str()) || name.contains(&label));
            let across = control.right().min(text.right()) - control.x.max(text.x);
            let down = (control.y + control.height).min(text.y + text.height) - control.y.max(text.y);
            let fills = control.width * control.height <= 3.5 * text.width * text.height;
            across >= 8.0 && down >= text.height / 2.0 && (control.height <= 60.0 || fills || related)
        };
        self.nodes
            .iter()
            .chain(self.screen_text.iter().flatten())
            .filter(move |n| {
                n.rect.contains_point(point)
                    || (n.source == NodeSource::Ocr && control.as_ref().is_some_and(|c| written_on(c, n)))
            })
            .map(|n| n.text.as_str())
    }

    pub fn node_by_id(&self, id: usize) -> Option<&ScreenNode> {
        self.nodes.iter().find(|n| n.id == id)
    }

    /// Resolves a target rectangle from `node_id` (exact), `text_query` (fuzzy live OCR/AX match),
    /// `image_rect` / `image_point` (pixel coordinates in the attached screenshot), or `rect_norm`.
    pub fn resolve_target_with_image(
        &self,
        node_id: Option<usize>,
        text_query: Option<&str>,
        image_point: Option<ImagePoint>,
        image_rect: Option<ImageRect>,
        rect_norm: Option<NormalizedTopLeftRect>,
        attached_image: Option<&ImageFrameGeometry>,
    ) -> Option<ResolvedTarget> {
        if let Some(id) = node_id {
            if let Some(node) = self.node_by_id(id) {
                return Some(ResolvedTarget {
                    rect: node.rect,
                    node_id: Some(node.id),
                    matched_text: Some(node.text.clone()),
                    display: self.display,
                });
            }
        }

        if let Some(query) = text_query.map(str::trim).filter(|q| !q.is_empty()) {
            if let Some(node) = self.fuzzy_find_node(query) {
                return Some(ResolvedTarget {
                    rect: node.rect,
                    node_id: Some(node.id),
                    matched_text: Some(node.text.clone()),
                    display: self.display,
                });
            }
        }

        if let (Some(irect), Some(frame)) = (image_rect, attached_image) {
            if let Some(rect) = frame.project_image_rect(irect) {
                return Some(ResolvedTarget {
                    rect,
                    node_id: None,
                    matched_text: None,
                    display: frame.display,
                });
            }
        }

        if let (Some(ipt), Some(frame)) = (image_point, attached_image) {
            if let Some(rect) =
                frame.project_image_point(ipt, DEFAULT_POINT_HIGHLIGHT_LOGICAL_PX)
            {
                return Some(ResolvedTarget {
                    rect,
                    node_id: None,
                    matched_text: None,
                    display: frame.display,
                });
            }
        }

        if let Some(norm) = rect_norm {
            let base = if self.window_rect.is_valid() {
                self.window_rect
            } else {
                self.display.bounds
            };
            let rect = norm.to_logical_in(base);
            if rect.is_valid() {
                return Some(ResolvedTarget {
                    rect,
                    node_id: None,
                    matched_text: None,
                    display: self.display,
                });
            }
        }

        None
    }

    #[cfg(test)]
    pub fn resolve_target(
        &self,
        node_id: Option<usize>,
        text_query: Option<&str>,
        rect_norm: Option<NormalizedTopLeftRect>,
    ) -> Option<ResolvedTarget> {
        self.resolve_target_with_image(node_id, text_query, None, None, rect_norm, None)
    }

    /// Fuzzy-matches a user or model `text_query` against live nodes (exact > prefix > substring > token overlap).
    pub fn fuzzy_find_node(&self, query: &str) -> Option<&ScreenNode> {
        let q_key = normalize_match_key(query);
        if q_key.is_empty() {
            return None;
        }
        let q_tokens: Vec<&str> = q_key.split_whitespace().collect();

        let mut best: Option<(&ScreenNode, f64)> = None;
        for node in &self.nodes {
            let n_key = normalize_match_key(&node.text);
            if n_key.is_empty() {
                continue;
            }
            let score = if n_key == q_key {
                100.0
            } else if n_key.starts_with(&q_key) {
                85.0
            } else if n_key.contains(&q_key) {
                75.0 - ((n_key.len().saturating_sub(q_key.len())) as f64 * 0.1).min(15.0)
            } else if q_key.len() >= 4 && q_key.contains(&n_key) && n_key.len() >= 3 {
                55.0
            } else if !q_tokens.is_empty() {
                let hits = q_tokens
                    .iter()
                    .filter(|tok| tok.len() >= 2 && n_key.contains(**tok))
                    .count();
                let ratio = hits as f64 / q_tokens.len() as f64;
                if ratio >= 0.5 {
                    ratio * 50.0
                } else {
                    0.0
                }
            } else {
                0.0
            };

            if score <= 0.0 {
                continue;
            }
            // Slight preference for interactive AX/merged controls on ties.
            let bonus = if node.source != NodeSource::Ocr { 2.0 } else { 0.0 };
            let total = score + bonus;
            if best.is_none_or(|(_, prev)| total > prev) {
                best = Some((node, total));
            }
        }

        best.map(|(node, _)| node)
    }
}

/// Returns `true` when the user is asking Chief to visually point out, locate, or highlight
/// something on screen (e.g. "Покажи, где здесь поиск", "Where is Settings?", "Highlight X").
pub fn is_pointing_or_highlight_query(prompt: &str) -> bool {
    let lower = prompt.to_lowercase();
    const CLEAR_MARKERS: &[&str] = &[
        "убери подсветку",
        "удали подсветку",
        "очисти экран",
        "clear overlay",
        "clear highlight",
        "remove highlight",
    ];
    if CLEAR_MARKERS.iter().any(|m| lower.contains(m)) {
        return false;
    }

    const POINTING_CUES: &[&str] = &[
        "покажи",
        "подсвети",
        "выдели на экране",
        "где здесь",
        "где тут",
        "где кнопка",
        "где поиск",
        "где находит",
        "куда нажать",
        "куда кликнуть",
        "куда ткнуть",
        "найди на экране",
        "найди кнопку",
        "найди здесь",
        "show me where",
        "show where",
        "where is ",
        "where's ",
        "highlight ",
        "point to ",
        "point at ",
        "point out ",
        "locate ",
        "which button",
        "which icon",
        "where do i click",
    ];
    POINTING_CUES.iter().any(|cue| lower.contains(cue))
}

/// Checks whether any node in `index` text-matches the target control/element requested by a
/// pointing query (including common RU↔EN UI synonyms such as `поиск` ↔ `search`).
pub fn pointing_query_matches_index(prompt: &str, index: &ScreenIndex) -> bool {
    if index.nodes.is_empty() {
        return false;
    }
    const STOPWORDS: &[&str] = &[
        "покажи", "где", "здесь", "тут", "подсвети", "найди", "куда", "нажать", "кликнуть",
        "кнопка", "кнопку", "иконка", "иконку", "значок", "поле", "мне", "пожалуйста", "на",
        "экране", "этом", "этой", "этот", "в", "у", "ту", "тут", "там",
        "show", "me", "where", "is", "the", "this", "that", "here", "highlight", "point", "to",
        "at", "out", "locate", "find", "button", "icon", "field", "click", "press", "on", "screen",
        "please", "do", "i", "a", "an", "in",
    ];
    const SYNONYMS: &[(&str, &[&str])] = &[
        ("поиск", &["search", "find"]),
        ("искать", &["search", "find"]),
        ("настройк", &["settings", "preferences", "config"]),
        ("вкладк", &["tab", "tabs"]),
        ("меню", &["menu"]),
        ("закры", &["close"]),
        ("назад", &["back"]),
        ("вперед", &["forward"]),
        ("вперёд", &["forward"]),
        ("обнов", &["refresh", "reload"]),
        ("отправ", &["send", "submit"]),
        ("добав", &["add", "new"]),
        ("нов", &["new", "create"]),
        ("сохран", &["save"]),
        ("поделит", &["share"]),
        ("скача", &["download"]),
        ("профил", &["profile", "account"]),
        ("уведомл", &["notifications"]),
        ("фильтр", &["filter"]),
        ("корзин", &["trash", "delete", "cart"]),
        ("удалит", &["delete", "remove"]),
    ];

    let cleaned: String = prompt
        .to_lowercase()
        .chars()
        .map(|c| if c.is_alphanumeric() || c == '-' || c == '_' { c } else { ' ' })
        .collect();

    let mut target_terms: Vec<String> = Vec::new();
    for tok in cleaned.split_whitespace() {
        if tok.chars().count() < 2 || STOPWORDS.contains(&tok) {
            continue;
        }
        target_terms.push(tok.to_owned());
        for (ru_stem, en_list) in SYNONYMS {
            if tok.starts_with(ru_stem) {
                for en in *en_list {
                    target_terms.push((*en).to_owned());
                }
            }
        }
    }

    if target_terms.is_empty() {
        return false;
    }

    index.nodes.iter().any(|node| {
        let node_lower = normalize_match_key(&node.text);
        if node_lower.is_empty() {
            return false;
        }
        target_terms.iter().any(|term| {
            let t = term.as_str();
            node_lower.contains(t)
                || (t.chars().count() >= 5 && {
                    let stem: String = t.chars().take(t.chars().count() - 1).collect();
                    node_lower.contains(&stem)
                })
        })
    })
}

/// Returns `true` when the user prompt requests an interactive GUI action (typing, clicking,
/// filling, submitting, dragging, or interacting with the active screen/web composer).
pub fn is_gui_action_prompt(prompt: &str) -> bool {
    let lower = prompt.to_lowercase();
    requests_text_entry(prompt)
        || lower.split(|ch: char| !ch.is_alphanumeric()).any(|word| {
            matches!(
                word,
                "кликни" | "кликай" | "кликнуть" | "нажми" | "нажимай" | "нажимать"
                    | "щёлкни" | "щелкни" | "щёлкай" | "щелкай" | "тапни" | "тапай"
                    | "отправь" | "выбери" | "выбирай" | "перетащи" | "сюда" | "туда"
                    | "click" | "press" | "tap" | "send" | "submit" | "drag" | "select"
            )
        })
}

pub fn needs_visual_target(prompt: &str) -> bool {
    requests_text_entry(prompt)
        || prompt.to_lowercase().split(|ch: char| !ch.is_alphanumeric()).any(|word| {
            matches!(
                word,
                "кликни" | "кликай" | "кликнуть" | "нажми" | "нажимай" | "нажимать"
                    | "щёлкни" | "щелкни" | "щёлкай" | "щелкай" | "тапни" | "тапай"
                    | "выбери" | "выбирай" | "перетащи" | "сюда" | "туда"
                    | "click" | "press" | "tap" | "drag" | "select"
            )
        })
}

pub fn is_keyboard_only_command(prompt: &str) -> bool {
    use crate::brain::input_fast_path::{parse_input_command, InputCommand};
    matches!(parse_input_command(prompt, &[]), Some(InputCommand::Submit | InputCommand::Escape))
}

/// The user asked to send or press Enter, so a Return after typing is theirs, not the model's.
/// Fails closed: the request must end in its own clause that is exactly a submit command
/// ("напиши привет и отправь", "type hi and press enter"). Quoted text is what gets typed, and a
/// send word inside the text or a negated one ("no enter", "но не отправляй") does not count.
pub fn requests_submit(prompt: &str) -> bool {
    use crate::brain::input_fast_path::{parse_input_command, InputCommand};
    let mut unquoted = String::new();
    let mut quote: Option<char> = None;
    for ch in prompt.to_lowercase().chars() {
        match (quote, ch) {
            (None, '"' | '\'' | '«' | '“' | '`') => quote = Some(match ch { '«' => '»', '“' => '”', c => c }),
            (Some(close), c) if c == close => quote = None,
            (None, c) => unquoted.push(c),
            _ => {}
        }
    }
    let tail = [" и ", " and ", " then ", " затем ", " потом ", ","]
        .iter()
        .filter_map(|sep| unquoted.rfind(sep).map(|at| at + sep.len()))
        .max()
        .map(|at| &unquoted[at..]);
    tail.is_some_and(|clause| matches!(parse_input_command(clause, &[]), Some(InputCommand::Submit)))
        || matches!(parse_input_command(&unquoted, &[]), Some(InputCommand::Submit))
}

pub fn requests_text_entry(prompt: &str) -> bool {
    let lower = prompt.to_lowercase();
    if lower.contains("спроси здесь") || lower.contains("спроси сюда")
        || lower.contains("спроси в ") || lower.contains("ask here")
        || lower.contains("ask in ") {
        return true;
    }
    let mut words = lower.split(|ch: char| !ch.is_alphanumeric()).filter(|word| !word.is_empty());
    let mut verb = words.next();
    if matches!(verb, Some("can" | "could" | "will" | "would")) && words.next() == Some("you") {
        verb = words.next();
    }
    if verb == Some("please") {
        verb = words.next();
    }
    matches!(verb, Some("type" | "write" | "enter" | "fill"))
        || lower.split(|ch: char| !ch.is_alphanumeric()).any(|word| {
            matches!(
                word,
                "напечатай" | "напечатать" | "напиши" | "введи" | "ввести" | "заполни" | "вставь"
                    | "вставить" | "paste"
            )
        })
}

/// Returns `true` for short affirmative voice/text follow-ups (`"да"`, `"давай"`, `"ок"`, `"yes"`)
/// that confirm or continue an immediately preceding screen/action turn.
pub fn is_short_affirmative_followup(prompt: &str) -> bool {
    let norm = prompt
        .trim()
        .trim_matches(|c: char| matches!(c, '.' | '!' | '?' | ',' | '…'))
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase();
    matches!(
        norm.as_str(),
        "да" | "да да"
            | "давай"
            | "ок"
            | "окей"
            | "ага"
            | "угу"
            | "хорошо"
            | "ладно"
            | "сделай"
            | "делай"
            | "жми"
            | "yes"
            | "yeah"
            | "yep"
            | "ok"
            | "okay"
            | "sure"
            | "go ahead"
            | "do it"
    )
}

/// Smart privacy & token-savings gate determining whether a finalized user prompt actually
/// needs on-screen context (`ScreenIndex`) attached to the Anthropic request.
///
/// Pre-staging stays strictly local in RAM until this returns `true`; non-screen queries
/// (weather, timers, math, general knowledge, unrelated reminders) return `false` so private
/// screen text is never sent to Claude and zero extra tokens are spent.
#[cfg(test)]
pub fn should_attach_screen_context(prompt: &str, frontmost_app: Option<&str>) -> bool {
    should_attach_screen_context_with_history(prompt, frontmost_app, false)
}

pub fn is_meta_conversation_command(prompt: &str) -> bool {
    let norm: String = normalize_yo_lower(prompt)
        .chars()
        .map(|c| if c.is_alphanumeric() || c.is_whitespace() { c } else { ' ' })
        .collect();
    let compact = norm.split_whitespace().collect::<Vec<_>>().join(" ");
    matches!(
        compact.as_str(),
        "повтори"
            | "повтори еще раз"
            | "повтори пожалуйста"
            | "еще раз повтори"
            | "что ты сказал"
            | "что ты сказала"
            | "что ты ответил"
            | "repeat"
            | "repeat that"
            | "say that again"
            | "what did you say"
    )
}

pub fn should_attach_screen_context_in_dialogue(
    prompt: &str,
    frontmost_app: Option<&str>,
    prev_turn_used_screen: bool,
    same_screen_app_active: bool,
    explicit_invocation: bool,
) -> bool {
    if prompt.trim().is_empty() || is_meta_conversation_command(prompt) {
        return false;
    }
    if should_attach_screen_context_with_history(prompt, frontmost_app, prev_turn_used_screen) {
        return true;
    }
    if is_standalone_non_screen_query(prompt) {
        return false;
    }
    if explicit_invocation {
        // Explicit PTT, typed, or wake-word turns default to screen-aware (Privacy Shield still
        // guards password managers, excluded apps, and secure fields); only standalone non-screen
        // queries above, meta-commands, and cold bare affirmatives stay Screen-Off.
        return prev_turn_used_screen || !is_short_affirmative_followup(prompt);
    }
    prev_turn_used_screen && same_screen_app_active
}

fn is_standalone_non_screen_query(prompt: &str) -> bool {
    let lower = normalize_yo_lower(prompt);
    const NON_SCREEN_CUES: &[&str] = &[
        "погод",
        "прогноз",
        "таймер",
        "будильник",
        "напомни",
        "напоминани",
        "в календаре",
        "который час",
        "какая сегодня дата",
        "какое сегодня число",
        "какой сегодня день",
        "сколько времени",
        "сколько секунд",
        "сколько минут",
        "сколько часов",
        "сколько дней",
        "сколько будет",
        "умножить на",
        "разделить на",
        "кто написал",
        "weather",
        "forecast",
        "timer",
        "alarm",
        "remind me",
        "reminder",
        "my calendar",
        "what time is it",
        "what date is",
        "what is today's date",
        "what's today's date",
        "how many seconds",
        "how many minutes",
        "how many hours",
        "who wrote",
        "what is the capital",
    ];
    contains_any(&lower, NON_SCREEN_CUES)
}

/// Returns `true` ONLY for plain local current-time queries ("Сколько времени?", "Который час?",
/// "What time is it?"). Meeting times and other cities/timezones explicitly return `false` so they
/// continue through their normal calendar/LLM routes.
pub fn is_local_time_query(prompt: &str) -> bool {
    let lower = normalize_yo_lower(prompt);
    let trimmed = lower.trim();
    if trimmed.is_empty() || trimmed.split_whitespace().count() > 8 {
        return false;
    }
    const EXCLUSIONS: &[&str] = &[
        "встреч",
        "созвон",
        "митинг",
        "звонок",
        "ужин",
        "обед",
        "поезд",
        "рейс",
        "самолет",
        "таймер",
        "будильник",
        "календар",
        "часовой пояс",
        "поясе",
        "москв",
        "токио",
        "лондон",
        "нью-йорк",
        "нью йорк",
        "варшав",
        "берлин",
        "париж",
        "дуба",
        "киев",
        "питер",
        "санкт",
        "калифорн",
        "utc",
        "gmt",
        "pst",
        "est",
        "cet",
        "meeting",
        "standup",
        "sync",
        "flight",
        "train",
        "dinner",
        "lunch",
        "timer",
        "alarm",
        "calendar",
        "timezone",
        "time zone",
        "until",
        "tokyo",
        "london",
        "new york",
        "moscow",
        "berlin",
        "warsaw",
        "paris",
        "dubai",
        "california",
    ];
    if contains_any(trimmed, EXCLUSIONS) {
        return false;
    }
    // Reject "в <city>" / "in <city>" / "по <zone>" patterns (except "в mac" / "in right now").
    if trimmed.contains(" в ") || trimmed.contains(" in ") || trimmed.contains(" по ") {
        return false;
    }
    const LOCAL_TIME_CUES: &[&str] = &[
        "сколько времени",
        "сколько сейчас времени",
        "который час",
        "который сейчас час",
        "подскажи время",
        "скажи время",
        "какое сейчас время",
        "текущее время",
        "время на маке",
        "время mac",
        "what time is it",
        "what's the time",
        "whats the time",
        "current time",
        "time right now",
        "tell me the time",
    ];
    contains_any(trimmed, LOCAL_TIME_CUES)
}

/// Matches a local Vision OCR box inside the narrow top-right menu-bar strip against the current
/// local clock string (`expected_24h` like `"17:40"` or `expected_12h` like `"5:40"`).
pub fn match_clock_ocr_box(
    boxes: &[RawOcrBox],
    strip_rect: LogicalRect,
    expected_24h: &str,
    expected_12h: &str,
) -> Option<LogicalRect> {
    let mut best: Option<LogicalRect> = None;
    for b in boxes {
        let text = b.text.trim();
        let matched_token = if !expected_24h.is_empty() && text.contains(expected_24h) {
            Some(expected_24h)
        } else if !expected_12h.is_empty() && text.contains(expected_12h) {
            Some(expected_12h)
        } else {
            None
        };
        let Some(token) = matched_token else {
            continue;
        };
        let full_x = strip_rect.x + b.x_left * strip_rect.width;
        let full_w = (b.width * strip_rect.width).max(24.0);
        // When Vision OCR merges the date and clock into one wide observation (e.g.
        // "8 Wed 23 Dec 19:19 •"), narrow the target rect proportionally onto the HH:MM digits
        // so the anchored caption and pointer line aim at the clock itself rather than the date.
        let (x, width) = if full_w > 76.0 {
            if let Some(byte_start) = text.rfind(token) {
                let total_chars = text.chars().count().max(1) as f64;
                let prefix_chars = text[..byte_start].chars().count() as f64;
                let token_chars = token.chars().count().max(1) as f64;
                let slice_x = full_x + (prefix_chars / total_chars) * full_w;
                let slice_w = ((token_chars / total_chars) * full_w).clamp(32.0, full_w);
                (slice_x, slice_w)
            } else {
                (full_x, full_w)
            }
        } else {
            (full_x, full_w)
        };
        let rect = LogicalRect::new(
            x,
            strip_rect.y + b.y_top * strip_rect.height,
            width,
            (b.height * strip_rect.height).max(14.0),
        );
        if rect.is_valid() && best.is_none_or(|prev| rect.x > prev.x) {
            best = Some(rect);
        }
    }
    best
}

/// Locates the visible macOS menu-bar system clock on `display`:
/// 1. Native Accessibility geometry (`ControlCenter` / `SystemUIServer` `AXExtrasMenuBar`).
/// 2. Narrow local top-right menu-bar strip OCR fallback ONLY when capture policy allows.
///
/// Returns `None` if the menu bar is hidden or the clock position cannot be verified.
pub fn locate_menu_bar_clock(
    display: DisplayGeometry,
    expected_24h: &str,
    expected_12h: &str,
) -> Option<LogicalRect> {
    let disp_rect = ax::ScreenRect {
        x: display.bounds.x,
        y: display.bounds.y,
        width: display.bounds.width,
        height: display.bounds.height,
    };
    if let Some(ax_rect) = ax::locate_menu_bar_clock_ax(disp_rect) {
        return Some(LogicalRect::new(
            ax_rect.x,
            ax_rect.y,
            ax_rect.width,
            ax_rect.height,
        ));
    }

    // Tier 2: narrow local OCR strip on the top-right menu bar, respecting capture & privacy policy.
    if !crate::tools::screen::has_screen_recording_permission()
        || crate::privacy::guard_frontmost().is_err()
    {
        return None;
    }
    let frame = live_capture::frame_ring()
        .recent_frame_for_surface(display.display_id, Instant::now())
        .or_else(|| live_capture::capture_display_once(display).ok())?;
    let strip_w = 360.0_f64.min(display.bounds.width);
    let strip_h = 44.0_f64.min(display.bounds.height);
    let strip_logical = LogicalRect::new(
        display.bounds.x + (display.bounds.width - strip_w).max(0.0),
        display.bounds.y,
        strip_w,
        strip_h,
    );
    let scale_x = f64::from(frame.width) / display.bounds.width.max(1.0);
    let scale_y = f64::from(frame.height) / display.bounds.height.max(1.0);
    let crop = super::screen::PixelCropRect {
        x: ((strip_logical.x - display.bounds.x) * scale_x).floor().max(0.0) as u32,
        y: 0,
        width: (strip_logical.width * scale_x).ceil().min(f64::from(frame.width)) as u32,
        height: (strip_logical.height * scale_y).ceil().min(f64::from(frame.height)) as u32,
    };
    let boxes = crate::os::vision_ocr::ocr_bgra_boxes(&frame.bgra, frame.width, frame.height, Some(crop))
        .ok()?;
    match_clock_ocr_box(&boxes, strip_logical, expected_24h, expected_12h)
}

pub fn should_attach_screen_context_with_history(
    prompt: &str,
    frontmost_app: Option<&str>,
    prev_turn_used_screen: bool,
) -> bool {
    let lower = prompt.trim().to_lowercase();
    if lower.is_empty() {
        return false;
    }

    // 0. Short affirmative follow-up right after a screen/action turn MUST keep fresh screen context.
    if prev_turn_used_screen && is_short_affirmative_followup(prompt) {
        return true;
    }

    // 1. Explicit pointing / highlight / overlay requests ALWAYS need screen context.
    if is_pointing_or_highlight_query(prompt) {
        return true;
    }

    // 1b. Explicit GUI interaction / typing / clicking requests ALWAYS need screen context.
    if is_gui_action_prompt(prompt) {
        return true;
    }

    // 2. Explicit visual screen triggers from `tools::screen`.
    if crate::tools::screen::should_preattach_screen(prompt) {
        return true;
    }

    // 3. Explicit screen / UI / action / deictic phrases (RU & EN).
    const SCREEN_UI_ACTION_CUES: &[&str] = &[
        "нажми",
        "кликни",
        "спроси",
        "открой",
        "прочитай",
        "просканируй",
        "прокрути",
        "пролистай",
        "экран",
        "на экране",
        "в окне",
        "видишь",
        "тут",
        "здесь",
        "ошибк",
        "кнопк",
        "вкладк",
        "объясни это",
        "объясни этот",
        "объясни эту",
        "переведи",
        "что не так",
        "исправь",
        "что это",
        "что написано",
        "убери подсветку",
        "удали подсветку",
        "click",
        "press",
        "scroll",
        "scan",
        "screen",
        "on screen",
        "can you see",
        "in this window",
        "here",
        "this page",
        "this error",
        "this button",
        "explain this",
        "translate this",
        "what's wrong",
        "what is wrong",
        "fix this",
        "clear overlay",
        "clear highlight",
    ];
    if SCREEN_UI_ACTION_CUES.iter().any(|cue| lower.contains(cue)) {
        return true;
    }

    // 4. Short standalone deictic follow-ups (e.g. "объясни", "что тут?", "summarize this").
    let word_count = lower.split_whitespace().count();
    if word_count <= 4 {
        const SHORT_DEICTICS: &[&str] = &[
            "объясни",
            "переведи",
            "исправь",
            "подскажи",
            "explain",
            "translate",
            "summarize",
            "fix it",
            "what is this",
            "what's this",
        ];
        if SHORT_DEICTICS.iter().any(|d| lower.contains(d)) {
            return true;
        }
    }

    // 5. Reference to the currently frontmost application name (including common RU transliterations).
    if let Some(app) = frontmost_app.map(str::trim).filter(|a| !a.is_empty()) {
        let app_lower = app.to_lowercase();
        if app_lower.len() >= 3 && lower.contains(&app_lower) {
            return true;
        }
        const APP_ALIASES: &[(&str, &[&str])] = &[
            ("telegram", &["телеграм", "телеге", "телегу", "тг"]),
            ("slack", &["слак", "слаке"]),
            ("chrome", &["хром", "хроме", "браузер"]),
            ("dia", &["диа", "браузер"]),
            ("safari", &["сафари", "браузер"]),
            ("arc", &["арк", "браузер"]),
            ("terminal", &["терминал", "консол"]),
            ("iterm", &["терминал", "консол"]),
            ("code", &["vs code", "вс код", "редактор"]),
            ("cursor", &["курсор", "редактор"]),
            ("idea", &["идея", "intellij", "редактор"]),
            ("notion", &["ноушн", "ноушен"]),
            ("finder", &["файндер"]),
            ("mail", &["почт"]),
        ];
        for (en_key, aliases) in APP_ALIASES {
            if app_lower.contains(en_key) && aliases.iter().any(|a| lower.contains(a)) {
                return true;
            }
        }
    }

    false
}

fn normalize_yo_lower(prompt: &str) -> String {
    prompt.trim().to_lowercase().replace('ё', "е")
}

fn contains_any(haystack: &str, needles: &[&str]) -> bool {
    needles.iter().any(|needle| haystack.contains(needle))
}

/// Multi-window / full-display / external-monitor phrases (require full-display vision, not just
/// the active window).
const FULL_DISPLAY_CUES: &[&str] = &[
    "весь экран",
    "всем экране",
    "всего экрана",
    "всему экрану",
    "рабочий стол",
    "рабочем столе",
    "все окна",
    "второй монитор",
    "другой монитор",
    "full screen",
    "entire screen",
    "whole desktop",
    "all windows",
    "other monitor",
    "second display",
];

/// Screen / page / window / document scope phrases shared by cursor-scope exclusion and
/// truncated-index content escalation.
const SCREEN_AREA_CUES: &[&str] = &[
    "на экране",
    "с экрана",
    "страниц",
    "в окне",
    "этом окне",
    "активном окне",
    "в документе",
    "в статье",
    "на сайте",
    "on screen",
    "on the screen",
    "on my screen",
    "on the page",
    "this page",
    "this window",
    "this document",
];

/// Structural / positional region phrases shared by cursor-scope exclusion and reading/positional
/// active-window vision attachment.
const POSITIONAL_REGION_CUES: &[&str] = &[
    "абзац",
    "параграф",
    "внизу",
    "вверху",
    "наверху",
    "снизу",
    "сверху",
    "нижней части",
    "верхней части",
    "правой части",
    "левой части",
    "paragraph",
    "last line",
    "first line",
    "at the bottom",
    "at the top",
    "bottom of",
    "top of",
    "on the left",
    "on the right",
    "left side",
    "right side",
];

/// Returns `true` when the prompt refers to a wider screen/page/window/document area or a
/// structural/positional region rather than the exact point under the mouse cursor.
fn has_broad_screen_scope_marker(lower: &str) -> bool {
    const EXTRA_SCOPE_CUES: &[&str] = &[
        "экран",
        "последнем",
        "последней",
        "последнюю",
        "последнее",
        "последний",
        "последние",
        "последних",
        "первом",
        "первой",
        "первую",
        "первое",
        "первый",
        "первые",
        "первых",
        "справа",
        "слева",
        "в конце",
        "в начале",
        "по центру",
        "в центре",
        "at the end",
        "at the beginning",
    ];
    if contains_any(lower, FULL_DISPLAY_CUES)
        || contains_any(lower, SCREEN_AREA_CUES)
        || contains_any(lower, POSITIONAL_REGION_CUES)
        || contains_any(lower, EXTRA_SCOPE_CUES)
    {
        return true;
    }
    // Word-bounded English spatial tokens (avoiding collisions like "top" in "stop",
    // and excluding bare "right" so deictic "right here" stays cursor-focused).
    lower
        .split(|ch: char| !ch.is_alphanumeric())
        .any(|word| matches!(word, "bottom" | "top"))
}

/// Returns `true` when the user refers deictically to whatever sits under their pointer
/// (`"что это"`, `"что тут?"`, `"под курсором"`, `"what is this"`, `"right here"`),
/// excluding broader screen/page/window/positional queries.
pub fn is_deictic_cursor_query(prompt: &str) -> bool {
    let lower = normalize_yo_lower(prompt);
    const EXPLICIT_CURSOR_CUES: &[&str] = &[
        "под курсором",
        "under my cursor",
        "under the cursor",
    ];
    if EXPLICIT_CURSOR_CUES.iter().any(|c| lower.contains(c)) {
        return true;
    }
    const CUES: &[&str] = &[
        "что это",
        "что тут",
        "что здесь",
        "вот этот",
        "вот эта",
        "вот это",
        "сюда",
        "объясни это",
        "объясни этот",
        "what is this",
        "what's this",
        "right here",
        "this icon",
        "this button",
        "this chart",
    ];
    CUES.iter().any(|c| lower.contains(c)) && !has_broad_screen_scope_marker(&lower)
}

/// Finds the smallest-area `ScreenNode` containing `cursor` (logical coordinates).
pub fn find_hovered_node_id(nodes: &[ScreenNode], cursor: LogicalPoint) -> Option<usize> {
    nodes
        .iter()
        .filter(|n| n.rect.contains_point(cursor))
        .min_by(|a, b| a.rect.area().total_cmp(&b.rect.area()))
        .map(|n| n.id)
}

/// Selects up to `max_tags` (default 24) OCR-subtracted Set-of-Mark candidates: unlabeled
/// interactive `AX` controls (`NodeSource::Ax`) and compact visual icon candidates (`14–56pt`)
/// that do NOT already overlap an OCR text node (`IoU < 0.25`).
pub fn select_ocr_subtracted_som_candidates(
    nodes: &[ScreenNode],
    max_tags: usize,
) -> Vec<SomTag> {
    let ocr_rects: Vec<LogicalRect> = nodes
        .iter()
        .filter(|n| matches!(n.source, NodeSource::Ocr | NodeSource::Merged))
        .map(|n| n.rect)
        .collect();

    let mut out = Vec::new();
    for node in nodes {
        if node.source != NodeSource::Ax {
            continue;
        }
        let is_compact_icon = node.rect.width >= 14.0
            && node.rect.width <= 64.0
            && node.rect.height >= 14.0
            && node.rect.height <= 64.0;
        let has_alnum_label = !node.text.eq_ignore_ascii_case(&node.role)
            && node.text.chars().any(char::is_alphanumeric);
        let is_unlabeled_control = !has_alnum_label
            && (node.text.eq_ignore_ascii_case(&node.role)
                || node.text.chars().count() <= 2
                || is_compact_icon);
        if !is_unlabeled_control {
            continue;
        }
        let overlaps_ocr = ocr_rects.iter().any(|r| {
            r.iou(node.rect) >= 0.25 || r.contains_point(node.rect.center())
        });
        if overlaps_ocr {
            continue;
        }
        out.push(SomTag {
            id: out.len() + 1,
            rect: node.rect,
            label: node.text.clone(),
        });
        if out.len() >= max_tags.min(24) {
            break;
        }
    }
    out
}

/// Minimal 3×5 bitmap font glyphs for crisp Set-of-Mark numbered badges `[1]..[24]` stamped in RAM.
fn draw_som_badge(rgb: &mut [u8], img_w: u32, img_h: u32, x0: i32, y0: i32, tag_num: usize) {
    const DIGITS: [[u8; 5]; 10] = [
        [0b111, 0b101, 0b101, 0b101, 0b111], // 0
        [0b010, 0b110, 0b010, 0b010, 0b111], // 1
        [0b111, 0b001, 0b111, 0b100, 0b111], // 2
        [0b111, 0b001, 0b111, 0b001, 0b111], // 3
        [0b101, 0b101, 0b111, 0b001, 0b001], // 4
        [0b111, 0b100, 0b111, 0b001, 0b111], // 5
        [0b111, 0b100, 0b111, 0b101, 0b111], // 6
        [0b111, 0b001, 0b001, 0b010, 0b010], // 7
        [0b111, 0b101, 0b111, 0b101, 0b111], // 8
        [0b111, 0b101, 0b111, 0b001, 0b111], // 9
    ];
    let text = tag_num.to_string();
    let scale = 2i32;
    let char_w = 4 * scale;
    let badge_w = (text.len() as i32) * char_w + 6;
    let badge_h = 5 * scale + 6;
    let bx0 = x0.clamp(0, (img_w as i32 - badge_w).max(0));
    let by0 = y0.clamp(0, (img_h as i32 - badge_h).max(0));

    let set_px = |buf: &mut [u8], px: i32, py: i32, r: u8, g: u8, b: u8| {
        if px >= 0 && py >= 0 && (px as u32) < img_w && (py as u32) < img_h {
            let off = ((py as usize) * (img_w as usize) + (px as usize)) * 3;
            buf[off] = r;
            buf[off + 1] = g;
            buf[off + 2] = b;
        }
    };

    // High-contrast orange/amber pill background with crisp white border.
    for dy in 0..badge_h {
        for dx in 0..badge_w {
            let is_border = dx == 0 || dy == 0 || dx + 1 == badge_w || dy + 1 == badge_h;
            if is_border {
                set_px(rgb, bx0 + dx, by0 + dy, 255, 255, 255);
            } else {
                set_px(rgb, bx0 + dx, by0 + dy, 234, 88, 12);
            }
        }
    }
    for (ci, ch) in text.chars().enumerate() {
        let Some(d) = ch.to_digit(10) else { continue };
        let glyph = DIGITS[d as usize];
        let ox = bx0 + 3 + (ci as i32) * char_w;
        let oy = by0 + 3;
        for (row_idx, bits) in glyph.iter().enumerate() {
            for col in 0..3 {
                if (bits & (1 << (2 - col))) != 0 {
                    for sy in 0..scale {
                        for sx in 0..scale {
                            set_px(
                                rgb,
                                ox + col * scale + sx,
                                oy + (row_idx as i32) * scale + sy,
                                255,
                                255,
                                255,
                            );
                        }
                    }
                }
            }
        }
    }
}

/// Encodes a RAM crop of `frame` around `crop_logical` as JPEG base64 (max dimension `max_dim`),
/// optionally stamping OCR-subtracted Set-of-Mark numbered badges `[1]..[24]` over unlabeled controls.
pub fn encode_logical_crop_with_som_jpeg(
    frame: &LiveFrame,
    crop_logical: LogicalRect,
    max_dim: u32,
    som_tags: &[SomTag],
) -> Option<(String, u32, u32, ImageFrameGeometry)> {
    encode_logical_crop_with_som_jpeg_quality(
        frame,
        crop_logical,
        max_dim,
        crate::config::BrainConfig::DEFAULT_ROUND_ONE_CROP_JPEG_QUALITY,
        som_tags,
    )
}

pub fn encode_logical_crop_with_som_jpeg_quality(
    frame: &LiveFrame,
    crop_logical: LogicalRect,
    max_dim: u32,
    quality: u8,
    som_tags: &[SomTag],
) -> Option<(String, u32, u32, ImageFrameGeometry)> {
    let crop = render_logical_crop(frame, crop_logical, max_dim)?;
    let geom = crop.geometry;
    Some((
        crop.into_jpeg_with_quality(som_tags, quality)?,
        geom.image_width,
        geom.image_height,
        geom,
    ))
}

/// A cropped, downscaled screenshot before badges and JPEG. Rendering is the slow part and needs
/// no index, so it runs while the AX walk is still finding out which badges to draw.
pub struct RenderedCrop {
    rgb: image::RgbImage,
    pub geometry: ImageFrameGeometry,
}

/// Crops and downscales `frame` around `crop_logical` (max dimension `max_dim`).
pub fn render_logical_crop(
    frame: &LiveFrame,
    crop_logical: LogicalRect,
    max_dim: u32,
) -> Option<RenderedCrop> {
    let clamped = crop_logical.clamp_to(frame.display.bounds);
    if !clamped.is_valid() {
        return None;
    }
    let scale_x = f64::from(frame.width) / frame.display.bounds.width.max(1.0);
    let scale_y = f64::from(frame.height) / frame.display.bounds.height.max(1.0);
    let local = clamped.to_display_local(&frame.display);
    let x0 = (local.x * scale_x)
        .floor()
        .clamp(0.0, f64::from(frame.width.saturating_sub(1))) as u32;
    let y0 = (local.y * scale_y)
        .floor()
        .clamp(0.0, f64::from(frame.height.saturating_sub(1))) as u32;
    let cw = ((local.width * scale_x).ceil() as u32)
        .min(frame.width.saturating_sub(x0))
        .max(1);
    let ch = ((local.height * scale_y).ceil() as u32)
        .min(frame.height.saturating_sub(y0))
        .max(1);

    let mut rgb = Vec::with_capacity((cw as usize) * (ch as usize) * 3);
    let stride = (frame.width as usize) * 4;
    for y in y0..(y0 + ch) {
        let row_off = (y as usize) * stride;
        for x in x0..(x0 + cw) {
            let off = row_off + (x as usize) * 4;
            rgb.push(frame.bgra[off + 2]);
            rgb.push(frame.bgra[off + 1]);
            rgb.push(frame.bgra[off]);
        }
    }

    let img = image::RgbImage::from_raw(cw, ch, rgb)?;
    let dyn_img = image::DynamicImage::ImageRgb8(img);
    let resized = if cw > max_dim || ch > max_dim {
        dyn_img.resize(max_dim, max_dim, image::imageops::FilterType::Triangle)
    } else {
        dyn_img
    };
    let out_w = resized.width();
    let out_h = resized.height();
    let rgb = resized.into_rgb8();

    // Derive the exact logical rectangle corresponding to the cropped pixel region [x0..x0+cw, y0..y0+ch]
    // so Retina/fractional-scale/offset window crops invert back to global logical coordinates without drift.
    let actual_container = LogicalRect::new(
        frame.display.bounds.x + f64::from(x0) / scale_x,
        frame.display.bounds.y + f64::from(y0) / scale_y,
        f64::from(cw) / scale_x,
        f64::from(ch) / scale_y,
    );
    Some(RenderedCrop {
        rgb,
        geometry: ImageFrameGeometry {
            container: actual_container,
            image_width: out_w,
            image_height: out_h,
            display: frame.display,
        },
    })
}

impl RenderedCrop {
    /// Stamps compact Set-of-Mark badges on the tagged controls inside this crop and encodes it as
    /// base64 JPEG with the default quality (72).
    pub fn into_jpeg(self, som_tags: &[SomTag]) -> Option<String> {
        self.into_jpeg_with_quality(
            som_tags,
            crate::config::BrainConfig::DEFAULT_ROUND_ONE_CROP_JPEG_QUALITY,
        )
    }

    /// Stamps compact Set-of-Mark badges on the tagged controls inside this crop and encodes it as
    /// base64 JPEG with the given `quality` (clamped to 50..=95).
    pub fn into_jpeg_with_quality(mut self, som_tags: &[SomTag], quality: u8) -> Option<String> {
        use base64::Engine;
        let ImageFrameGeometry { container, image_width, image_height, .. } = self.geometry;
        let sx = f64::from(image_width) / container.width.max(1.0);
        let sy = f64::from(image_height) / container.height.max(1.0);
        for tag in som_tags {
            if !container.contains_point(tag.rect.center()) {
                continue;
            }
            let px = ((tag.rect.x - container.x) * sx).round() as i32;
            let py = ((tag.rect.y - container.y) * sy).round() as i32;
            draw_som_badge(self.rgb.as_mut(), image_width, image_height, px, py, tag.id);
        }
        let mut jpeg = Vec::with_capacity(64 * 1024);
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, quality.clamp(50, 95))
            .encode_image(&self.rgb)
            .ok()?;
        Some(base64::engine::general_purpose::STANDARD.encode(&jpeg))
    }
}

/// Returns `true` when the user explicitly asks about multiple windows, another display, or the
/// whole desktop (requiring full-display capture rather than a tight active-window crop).
pub fn requests_full_display_vision(prompt: &str) -> bool {
    contains_any(&normalize_yo_lower(prompt), FULL_DISPLAY_CUES)
}

fn is_screen_reading_or_positional_query(lower: &str) -> bool {
    const READING_CUES: &[&str] = &[
        // Russian — reading / text extraction & line/boundary positions
        "что написано",
        "что тут написано",
        "что здесь написано",
        "прочитай",
        "прочти",
        "зачитай",
        "о чем написано",
        "о чем там написано",
        "в конце страницы",
        "в начале страницы",
        "в конце экрана",
        "в начале экрана",
        "в конце документа",
        "в начале документа",
        "последняя строка",
        "последнюю строку",
        "последней строке",
        "первая строка",
        "первую строку",
        "первой строке",
        // English — reading / text extraction
        "what is written",
        "what's written",
        "whats written",
        "what does it say",
        "read this",
        "read the ",
    ];
    contains_any(lower, POSITIONAL_REGION_CUES) || contains_any(lower, READING_CUES)
}

fn is_non_reading_command_on_truncated_index(prompt: &str, lower: &str) -> bool {
    if crate::brain::turn_gate::prompt_switches_window(prompt) {
        return true;
    }
    if lower.contains("убери подсветку")
        || lower.contains("удали подсветку")
        || lower.contains("clear overlay")
        || lower.contains("clear highlight")
    {
        return true;
    }
    if !prompt.contains('?')
        && lower
            .split(|ch: char| !ch.is_alphanumeric())
            .any(|word| {
                matches!(
                    word,
                    "отправь" | "отправить" | "перешли" | "переслать" | "send" | "forward"
                )
            })
    {
        return true;
    }
    false
}

/// Crops a compact `300x300` logical pt RAM micro-crop centered on `cursor` for deictic non-text
/// queries ("что это", "тут", "this") when no OCR/AX text node sits under the pointer.
pub fn encode_cursor_micro_crop_jpeg(
    frame: &LiveFrame,
    cursor: LogicalPoint,
) -> Option<(String, u32, u32, ImageFrameGeometry)> {
    let crop = LogicalRect::new(cursor.x - 150.0, cursor.y - 150.0, 300.0, 300.0);
    encode_logical_crop_with_som_jpeg(frame, crop, 480, &[])
}

/// Text-First / Image-On-Demand gating policy (once `should_attach_screen_context` is true):
/// - Skips uploading heavy base64 screenshots when `ScreenIndex` already has `>= 8` nodes and
///   the user asks about text, errors, controls, navigation, or highlighting a known text node.
/// - Attaches a compact `300x300` RAM micro-crop centered on the cursor on deictic queries
///   (`это`, `тут`, `сюда`, `вот этот`, `this`, `here`) when no text sits under the cursor.
/// - Attaches a compressed JPEG crop from the one-shot RAM frame ONLY when:
///   1. `ScreenIndex` is sparse (`< 8` nodes),
///   2. The query asks about visual/non-text content (photos, charts, layouts, colors, icons), OR
///   3. The user asks to point out / highlight a control (`покажи / где / подсвети / where is`)
///      that does NOT text-match any live `ScreenIndex` node (e.g. an icon-only magnifying glass).
#[cfg(test)]
pub fn decide_visual_attachment(prompt: &str, index: &ScreenIndex) -> VisualAttachDecision {
    decide_visual_attachment_with_history(prompt, index, false)
}

#[cfg(test)]
pub fn decide_visual_attachment_with_history(
    prompt: &str,
    index: &ScreenIndex,
    prev_turn_used_screen: bool,
) -> VisualAttachDecision {
    decide_visual_attachment_with_truncation(
        prompt,
        index,
        prev_turn_used_screen,
        index.is_prompt_truncated(),
    )
}

pub fn decide_visual_attachment_with_truncation(
    prompt: &str,
    index: &ScreenIndex,
    prev_turn_used_screen: bool,
    index_truncated: bool,
) -> VisualAttachDecision {
    let lower = normalize_yo_lower(prompt);

    if is_keyboard_only_command(prompt)
        || is_meta_conversation_command(prompt)
        || (prev_turn_used_screen && is_short_affirmative_followup(prompt))
    {
        return VisualAttachDecision::TextOnly;
    }

    // 0. Vision-on-Action: ANY GUI interaction (typing, clicking, filling, submitting) or short
    //    affirmative follow-up right after a screen turn IMMEDIATELY attaches the tight <= 960px
    //    active-window JPEG alongside ScreenIndex on Round 1 so web contenteditable composers and
    //    custom controls are always visible without an extra capture_screen round!
    if needs_visual_target(prompt) {
        return VisualAttachDecision::AttachLatestCrop {
            reason: "vision_on_action",
        };
    }

    // 0b. Deictic cursor query ("что это", "что тут?", "под курсором", "what is this", "right here")
    //     over a non-text area (icon/chart/photo) -> fast compact 300x300 RAM micro-crop centered on the cursor!
    if is_deictic_cursor_query(prompt) && index.hovered_node_id.is_none() {
        if let Some(cur) = index.cursor {
            if index.display.bounds.contains_point(cur) {
                return VisualAttachDecision::AttachCursorMicroCrop { center: cur };
            }
        }
    }

    // 1. Sparse spatial DOM fallback (< 8 nodes -> likely image/canvas/video/game/photo viewer).
    if index.nodes.len() < TEXT_FIRST_MIN_NODES {
        return VisualAttachDecision::AttachLatestCrop {
            reason: "sparse_screen_index",
        };
    }

    // 2. Explicit visual/non-text cues (photos, charts, layouts, colors, icons, design review).
    const VISUAL_NON_TEXT_CUES: &[&str] = &[
        "photo",
        "picture",
        "image",
        "chart",
        "graph",
        "plot",
        "diagram",
        "color",
        "colour",
        "layout",
        "design",
        "style",
        "icon",
        "logo",
        "meme",
        "map",
        "how does this look",
        "how it looks",
        "what's in this picture",
        "фото",
        "картинк",
        "изображен",
        "график",
        "диаграмм",
        "цвет",
        "верстк",
        "дизайн",
        "иконк",
        "логотип",
        "карта",
        "как выглядит",
        "на снимке",
    ];
    if VISUAL_NON_TEXT_CUES.iter().any(|cue| lower.contains(cue)) {
        return VisualAttachDecision::AttachLatestCrop {
            reason: "visual_non_text_query",
        };
    }

    // 2b. Explicit full-display / multi-window requests always need pixels so the router can attach
    //     the full display frame rather than staying TextOnly on the active window's index.
    if requests_full_display_vision(prompt) {
        return VisualAttachDecision::AttachLatestCrop {
            reason: "full_display_query",
        };
    }

    // 3. Pointing/highlighting query whose target is NOT found in live OCR/AX nodes
    //    (e.g. "Покажи, где здесь поиск" when the browser only shows a magnifying-glass icon).
    if is_pointing_or_highlight_query(prompt) {
        return if pointing_query_matches_index(prompt, index) {
            VisualAttachDecision::TextOnly
        } else {
            VisualAttachDecision::AttachLatestCrop {
                reason: "pointing_unmatched_target",
            }
        };
    }

    // 4. Reading / positional queries ("что написано", "последний абзац", "внизу экрана")
    //    need real pixels of the active window on Round 1 instead of guessing from partial OCR.
    if is_screen_reading_or_positional_query(&lower) {
        return VisualAttachDecision::AttachLatestCrop {
            reason: "screen_reading_query",
        };
    }

    // 5. Truncated ScreenIndex (nodes omitted at 3,400B cap or text trimmed at 88 chars) must not
    //    stay blind TextOnly unless the command clearly does not inspect the current window.
    if index_truncated && !is_non_reading_command_on_truncated_index(prompt, &lower) {
        return VisualAttachDecision::AttachLatestCrop {
            reason: "truncated_screen_index",
        };
    }

    VisualAttachDecision::TextOnly
}

/// Turn-level visual attachment policy: on explicit user turns (`hotkey` / `typed` / wake-word),
/// attaches the active-window `round_one_crop` by default even when `ScreenIndex` is not truncated,
/// skipping vision only for keyboard-only commands, matched pointing queries, meta-commands
/// (`Повтори.`), or non-reading actions (window switch / send delegation).
pub fn decide_visual_attachment_for_turn(
    prompt: &str,
    index: &ScreenIndex,
    prev_turn_used_screen: bool,
    index_truncated: bool,
    attach_crop_by_default: bool,
) -> VisualAttachDecision {
    let base = decide_visual_attachment_with_truncation(
        prompt,
        index,
        prev_turn_used_screen,
        index_truncated,
    );
    if !matches!(base, VisualAttachDecision::TextOnly) || !attach_crop_by_default {
        return base;
    }
    let lower = normalize_yo_lower(prompt);
    if is_keyboard_only_command(prompt)
        || is_pointing_or_highlight_query(prompt)
        || is_meta_conversation_command(prompt)
        || is_non_reading_command_on_truncated_index(prompt, &lower)
    {
        return VisualAttachDecision::TextOnly;
    }
    VisualAttachDecision::AttachLatestCrop {
        reason: if index_truncated {
            "truncated_screen_index"
        } else {
            "explicit_turn_default"
        },
    }
}

/// How a post-action index was built.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndexReport {
    pub ocr_skipped: bool,
    /// Why Vision OCR ran (`"skipped"` when it did not).
    pub ocr_reason: &'static str,
}

/// The last click of the action the new index follows.
#[derive(Clone, Debug)]
pub struct ActedClick {
    pub point: LogicalPoint,
    /// The pixels under the click changed.
    pub repainted: bool,
    /// The screen before the click.
    pub before: LiveFrame,
}

/// `true` when the clicked control is gone from the screen while `el` still describes it: browsers
/// publish their AX tree after the pixels. Gone means its place showed something (a label, an edge)
/// before the click and is flat now; a plain colour tile was flat already, so it stays.
fn is_vanished_control(el: &InteractiveAxElement, frame: &LiveFrame, click: &ActedClick) -> bool {
    const FLAT: u8 = 10;
    let rect = LogicalRect::from(el.rect);
    if !click.repainted
        || !matches!(el.role.as_str(), "AXButton" | "AXLink" | "AXMenuItem" | "AXTab")
        || !rect.contains_point(click.point)
    {
        return false;
    }
    let is_flat = |frame: &LiveFrame| {
        let grid = crate::tools::sequence::luma_grid(frame, rect, 32, 16);
        let (low, high) = grid.iter().fold((u8::MAX, 0), |(l, h), &v| (l.min(v), h.max(v)));
        high.saturating_sub(low) <= FLAT
    };
    is_flat(frame) && !is_flat(&click.before)
}

fn has_ocr(nodes: &[ScreenNode]) -> bool {
    nodes.iter().any(|n| n.source != NodeSource::Ax)
}

/// `true` when a node or element carries a real name and not just its role ("button").
fn is_named_control(role: &str, label: &str) -> bool {
    let label = label.trim();
    label.chars().any(char::is_alphanumeric)
        && !label.eq_ignore_ascii_case(role.strip_prefix("AX").unwrap_or(role))
        && !label.eq_ignore_ascii_case(&compact_ax_role(role))
}

/// Decides whether a finished AX walk can stand alone as the post-action index. `Some(reason)`
/// means Vision OCR must run: the walk was cut short, the app content (the page in a browser, the
/// area under the title bar elsewhere) exposes no named control (canvas, game, plain text), or the
/// tree still shows exactly the controls from before the action, the clicked one included, i.e. it
/// may lag behind the pixels.
pub fn ax_needs_ocr(
    ax_out: &ax::InteractiveAxQueryResult,
    container: LogicalRect,
    previous: Option<&ScreenIndex>,
    click: Option<LogicalPoint>,
) -> Option<&'static str> {
    const TITLE_BAR: f64 = 52.0;
    if ax_out.truncated || ax_out.timed_out {
        return Some("ax_truncated");
    }
    if ax_out.changed_midway {
        return Some("ax_changed_midway");
    }
    let content = ax_out.web_area.map(LogicalRect::from).unwrap_or_else(|| {
        LogicalRect::new(
            container.x,
            container.y + TITLE_BAR,
            container.width,
            (container.height - TITLE_BAR).max(0.0),
        )
    });
    let mut named = ax_out
        .elements
        .iter()
        .filter(|el| is_named_control(&el.role, &el.label))
        .map(|el| (LogicalRect::from(el.rect), normalize_match_key(&el.label)))
        .filter(|(rect, _)| content.contains_point(rect.center()))
        .peekable();
    if named.peek().is_none() {
        return Some("ax_no_named_controls");
    }
    let clicked_control_left = click.zip(previous).is_some_and(|(point, prev)| {
        let was_control = prev.nodes.iter().any(|n| {
            n.source != NodeSource::Ocr && is_named_control(&n.role, &n.text) && n.rect.contains_point(point)
        });
        was_control && !ax_out.elements.iter().any(|el| {
            is_named_control(&el.role, &el.label) && LogicalRect::from(el.rect).contains_point(point)
        })
    });
    if clicked_control_left {
        return None;
    }
    let unmoved = previous.is_some_and(|prev| {
        named.all(|(rect, label)| {
            let center = rect.center();
            prev.nodes.iter().any(|node| {
                let old = node.rect.center();
                node.source != NodeSource::Ocr
                    && (old.x - center.x).abs() <= 2.0
                    && (old.y - center.y).abs() <= 2.0
                    && normalize_match_key(&node.text) == label
            })
        })
    });
    unmoved.then_some("ax_unchanged")
}

/// The frontmost app's window inside `display`, or `None` for the desktop and tiny windows.
fn front_window_rect(front_pid: i32, display: LogicalRect) -> Option<LogicalRect> {
    if front_pid <= 0 {
        return None;
    }
    crate::os::current()
        .window_bounds_for_pid(front_pid)
        .filter(ax::ScreenRect::is_valid)
        .map(LogicalRect::from)
        .map(|r| r.clamp_to(display))
        .filter(|r| r.width >= 60.0 && r.height >= 60.0)
}

fn front_app_excluding_self() -> (i32, String) {
    let own_pid = std::process::id() as i32;
    crate::os::current()
        .frontmost_app()
        .filter(|(pid, _)| *pid != own_pid)
        .unwrap_or((0, "Desktop".into()))
}

/// Crop for the screenshot of the frontmost window: what the index will call `window_rect`.
pub fn front_window_crop(frame: &LiveFrame) -> LogicalRect {
    front_window_rect(front_app_excluding_self().0, frame.display.bounds).unwrap_or(frame.display.bounds)
}

/// Builds a fresh `ScreenIndex` from a [`LiveFrame`] using parallel Vision OCR + AX enrichment.
pub async fn build_screen_index_from_frame(
    frame: LiveFrame,
    previous: Option<ScreenIndex>,
) -> Result<ScreenIndex> {
    build_screen_index(frame, previous, Some("full_index"), None).await.map(|(index, _)| index)
}

/// The pixels of `container` inside the display frame.
fn pixel_crop_of(container: LogicalRect, frame: &LiveFrame) -> PixelCropRect {
    let scale_x = f64::from(frame.width) / frame.display.bounds.width.max(1.0);
    let scale_y = f64::from(frame.height) / frame.display.bounds.height.max(1.0);
    let local = container.to_display_local(&frame.display);
    let x = (local.x * scale_x).floor().clamp(0.0, f64::from(frame.width.saturating_sub(1))) as u32;
    let y = (local.y * scale_y).floor().clamp(0.0, f64::from(frame.height.saturating_sub(1))) as u32;
    PixelCropRect {
        x,
        y,
        width: ((local.width * scale_x).ceil() as u32).min(frame.width.saturating_sub(x)).max(1),
        height: ((local.height * scale_y).ceil() as u32).min(frame.height.saturating_sub(y)).max(1),
    }
}

/// Blocking AX walk of the clickable controls of one app, with the window they are in. `None` when
/// the window moved meanwhile or the walk did not see the whole tree: a label that looks unique in
/// a part of the window may exist twice.
pub fn read_controls(pid: i32, display: LogicalRect) -> Option<(Vec<InteractiveAxElement>, LogicalRect)> {
    let window = front_window_rect(pid, display)?;
    let controls = complete_controls(ax::query_interactive_elements_budgeted(
        pid, 2 * AX_ENRICHMENT_BUDGET_MS, AX_MAX_DEPTH, 120, |_| true,
    ))?;
    (front_window_rect(pid, display) == Some(window)).then_some((controls, window))
}

fn complete_controls(walk: ax::InteractiveAxQueryResult) -> Option<Vec<InteractiveAxElement>> {
    (!walk.truncated && !walk.timed_out && !walk.changed_midway).then_some(walk.elements)
}

/// Blocking OCR of `container` for an index built without it. The result is added to that index as
/// separate nodes, so the ids the model has seen stay valid.
pub fn read_screen_text(container: LogicalRect, frame: &LiveFrame) -> Result<Vec<ScreenNode>> {
    if !frame.display.bounds.contains_point(container.center()) {
        anyhow::bail!("the captured display does not show this window");
    }
    let crop = pixel_crop_of(container, frame);
    let boxes = vision_ocr::ocr_bgra_boxes(&frame.bgra, frame.width, frame.height, Some(crop))?;
    // No cap: a "Delete" at the bottom of a dense page counts too, and the model never sees this list.
    Ok(merge_and_deduplicate_nodes(&boxes, &[], container, usize::MAX))
}

/// Builds a `ScreenIndex`. With `force_ocr = Some(reason)` Vision OCR runs in parallel with the AX
/// walk. With `None` the AX walk goes first and OCR runs only when [`ax_needs_ocr`] asks for it.
pub async fn build_screen_index(
    frame: LiveFrame,
    previous: Option<ScreenIndex>,
    force_ocr: Option<&'static str>,
    click: Option<ActedClick>,
) -> Result<(ScreenIndex, IndexReport)> {
    let (front_pid, front_app) = front_app_excluding_self();
    let live_window_rect = front_window_rect(front_pid, frame.display.bounds);

    let container = live_window_rect.unwrap_or(frame.display.bounds);

    // Compute exact backing-pixel crop rect for the active window inside the SCStream display frame.
    let pixel_crop = live_window_rect.map(|rect| pixel_crop_of(rect, &frame));

    let bgra = frame.bgra.clone();
    let fw = frame.width;
    let fh = frame.height;

    // Vision OCR (~80-160ms), AX enrichment (~25-60ms) and the rich context probes (cursor,
    // AXSelectedText, CGWindowList map, active browser URL) run off the async threads.
    let ocr = move || async move {
        tokio::task::spawn_blocking(move || {
            let started = Instant::now();
            let boxes = vision_ocr::ocr_bgra_boxes(&bgra, fw, fh, pixel_crop)?;
            Ok::<_, anyhow::Error>((boxes, started.elapsed().as_millis() as u64))
        })
        .await?
    };
    let walk_ax = move || async move {
        let task = tokio::task::spawn_blocking(move || {
            if front_pid > 0 {
                ax::query_interactive_elements_budgeted(
                    front_pid,
                    AX_ENRICHMENT_BUDGET_MS,
                    AX_MAX_DEPTH,
                    AX_MAX_ELEMENTS,
                    |_| true,
                )
            } else {
                ax::InteractiveAxQueryResult::default()
            }
        });
        match tokio::time::timeout(Duration::from_millis(160), task).await {
            Ok(Ok(res)) => res,
            Ok(Err(_)) => ax::InteractiveAxQueryResult { truncated: true, ..Default::default() },
            Err(_) => {
                tracing::warn!(pid = front_pid, "ScreenIndex AX enrichment hit 160ms hard cap");
                ax::InteractiveAxQueryResult {
                    elapsed_ms: 160,
                    timed_out: true,
                    truncated: true,
                    ..Default::default()
                }
            }
        }
    };
    let front_app_for_ctx = front_app.clone();
    let rich_ctx_task = tokio::task::spawn_blocking(move || {
        #[cfg(target_os = "macos")]
        let cursor = ax::macos_impl::current_cg_cursor_location()
            .map(|(x, y)| LogicalPoint::new(f64::from(x), f64::from(y)));
        #[cfg(not(target_os = "macos"))]
        let cursor: Option<LogicalPoint> = None;

        let selected_text = if front_pid > 0 {
            ax::focused_selected_text_for_pid(front_pid)
        } else {
            None
        };
        let active_url = if front_pid > 0 && ax::is_browser_app(&front_app_for_ctx) {
            #[cfg(target_os = "macos")]
            {
                ax::macos_impl::active_window_url(front_pid)
            }
            #[cfg(not(target_os = "macos"))]
            {
                None
            }
        } else {
            None
        };
        let open_windows = ax::compact_window_map();
        (cursor, selected_text, active_url, open_windows)
    });

    let rich_bounded = async move {
        match tokio::time::timeout(Duration::from_millis(120), rich_ctx_task).await {
            Ok(Ok(res)) => res,
            _ => {
                tracing::warn!(pid = front_pid, "ScreenIndex rich context probe hit 120ms hard cap");
                (None, None, None, Vec::new())
            }
        }
    };

    let ax_and_ocr = async {
        if let Some(reason) = force_ocr {
            let (ocr, ax_out) = tokio::join!(ocr(), walk_ax());
            return ocr.map(|ocr| (ocr, ax_out, reason));
        }
        let judge = |ax_out: &ax::InteractiveAxQueryResult| {
            if click.as_ref().is_some_and(|c| ax_out.elements.iter().any(|el| is_vanished_control(el, &frame, c))) {
                return Some("ax_unchanged");
            }
            ax_needs_ocr(ax_out, container, previous.as_ref(), click.as_ref().map(|c| c.point))
        };
        let mut ax_out = walk_ax().await;
        let mut reason = judge(&ax_out);
        // Browsers publish their AX tree a moment after the pixels: another look (~35 ms) is
        // cheaper than OCR and gives exact labels.
        for _ in 0..2 {
            if !matches!(reason, Some("ax_unchanged" | "ax_no_named_controls" | "ax_changed_midway")) {
                break;
            }
            let earlier_ms = ax_out.elapsed_ms;
            ax_out = walk_ax().await;
            ax_out.elapsed_ms += earlier_ms;
            reason = judge(&ax_out);
        }
        match reason {
            Some(reason) => ocr().await.map(|ocr| (ocr, ax_out, reason)),
            None => Ok(((Vec::new(), 0), ax_out, "skipped")),
        }
    };
    let (indexed, (cursor, selected_text, active_url, open_windows)) =
        tokio::join!(ax_and_ocr, rich_bounded);
    let ((ocr_boxes, ocr_elapsed_ms), mut ax_out, ocr_reason) = indexed?;
    if let Some(click) = &click {
        // Still in the tree, no longer on the screen: the model would click the same spot again.
        ax_out.elements.retain(|el| !is_vanished_control(el, &frame, click));
    }
    let report = IndexReport { ocr_skipped: ocr_reason == "skipped", ocr_reason };

    let window_title = ax_out.window_title.unwrap_or_default();
    let nodes = merge_and_deduplicate_nodes(&ocr_boxes, &ax_out.elements, container, MAX_INDEX_NODES);
    let screen_text = (!report.ocr_skipped)
        .then(|| merge_and_deduplicate_nodes(&ocr_boxes, &[], container, usize::MAX));
    let hovered_node_id = cursor.and_then(|c| find_hovered_node_id(&nodes, c));
    // Text read only for the safety check never reached the model: compare controls with controls.
    let previous = previous.map(|mut prev| {
        if !has_ocr(&nodes) && prev.nodes.iter().all(|n| n.source != NodeSource::Merged) {
            prev.nodes.retain(|n| n.source == NodeSource::Ax);
        }
        prev
    });
    let mut delta = compute_delta(previous.as_ref(), &front_app, &window_title, &nodes);
    if previous.as_ref().is_some_and(|prev| has_ocr(&prev.nodes) != has_ocr(&nodes)) {
        // One of the two indexes has no OCR text: the difference is the method, not the screen.
        delta.appeared.clear();
        delta.removed.clear();
    }

    Ok((ScreenIndex {
        captured_at: Instant::now(),
        app_name: front_app,
        pid: front_pid,
        window_title,
        display: frame.display,
        window_rect: container,
        frame_fingerprint: frame.fingerprint,
        nodes,
        ax_elapsed_ms: ax_out.elapsed_ms,
        ax_timed_out: ax_out.timed_out,
        ocr_elapsed_ms,
        delta,
        cursor,
        hovered_node_id,
        selected_text,
        active_url,
        screen_text,
        open_windows,
    }, report))
}

/// Runs a one-shot `SCScreenshotManager` capture + parallel Vision OCR & `<= 40ms` AX enrichment,
/// storing the resulting `(ScreenIndex, LiveFrame)` locally in RAM (`ScreenIndexStore`).
pub async fn prestage_one_shot(app: &tauri::AppHandle) -> Result<PreStagedScreen> {
    crate::privacy::guard_frontmost()?;
    use tauri::Manager;
    let store = app
        .try_state::<ScreenIndexStore>()
        .ok_or_else(|| anyhow::anyhow!("ScreenIndexStore not initialized"))?;

    let frame = tokio::task::spawn_blocking(live_capture::latest_or_capture).await??;
    let previous = store.latest();
    if let Some(mut prev) = previous.clone() {
        if prev.has_ocr_text()
            && prev.frame_fingerprint == frame.fingerprint
            && prev.captured_at.elapsed() <= Duration::from_millis(1200)
        {
            prev.captured_at = Instant::now();
            store.update(prev.clone(), Some(frame.clone()));
            return Ok(PreStagedScreen {
                index: prev,
                frame: Some(frame),
            });
        }
    }
    let index = build_screen_index_from_frame(frame.clone(), previous).await?;
    store.update(index.clone(), Some(frame.clone()));
    Ok(PreStagedScreen {
        index,
        frame: Some(frame),
    })
}

/// Returns a fresh Speech-Onset pre-staged `(ScreenIndex, LiveFrame)` (if within 3.5s) or runs
/// a fast one-shot `SCScreenshotManager` capture on demand (e.g. for typed HUD queries).
pub async fn get_or_capture_screen_context(app: &tauri::AppHandle) -> Result<PreStagedScreen> {
    crate::privacy::guard_frontmost()?;
    use tauri::Manager;
    if let Some(store) = app.try_state::<ScreenIndexStore>() {
        if let Some(fresh) = store.latest_fresh_staged(PRESTAGE_FRESH_MAX_AGE_MS) {
            return Ok(fresh);
        }
    }
    prestage_one_shot(app).await
}

/// Captures until a frame differs from the pre-action one, with no fixed sleep: each cold capture
/// takes ~110ms, so `ceiling` allows two or three. Used when no burst stream is running.
pub(crate) async fn poll_post_action_frame_with<F, Fut, C>(
    has_baseline: bool,
    ceiling: Duration,
    mut capture_once: F,
    mut has_changed: C,
) -> Result<(LiveFrame, u64, usize, bool)>
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = Result<LiveFrame>>,
    C: FnMut(&LiveFrame) -> bool,
{
    let started = Instant::now();
    let mut attempts = 1usize;
    let mut frame = capture_once().await?;
    let mut changed = !has_baseline || has_changed(&frame);

    while !changed && started.elapsed() < ceiling {
        attempts += 1;
        let Ok(retry) = capture_once().await else { break };
        changed = has_changed(&retry);
        frame = retry;
    }

    let capture_ms = started.elapsed().as_millis() as u64;
    Ok((frame, capture_ms, attempts, changed))
}

/// Captures a strictly post-action display frame after `ui_act` finishes, invalidating any
/// pre-action frame in `frame_ring` and verifying freshness against the pre-click frame.
pub async fn capture_post_action_frame(
    previous_fingerprint: Option<u64>,
    previous_window_grid: Option<(LogicalRect, Vec<u8>)>,
) -> Result<(LiveFrame, u64, usize, bool)> {
    crate::privacy::guard_frontmost()?;
    live_capture::frame_ring().invalidate_at(Instant::now());
    let prev_fp = previous_fingerprint.filter(|&fp| fp != 0);
    let has_baseline = prev_fp.is_some() || previous_window_grid.is_some();

    let (frame, capture_ms, attempts, changed) = poll_post_action_frame_with(
        has_baseline,
        live_capture::BURST_CHANGE_CEILING,
        || async {
            tokio::task::spawn_blocking(live_capture::capture_active_display_once).await?
        },
        |candidate| {
            if let Some((rect, ref prev_grid)) = previous_window_grid {
                let cur_grid = crate::tools::sequence::luma_grid_32x32(candidate, rect);
                if cur_grid != *prev_grid {
                    return true;
                }
            }
            prev_fp.is_some_and(|fp| candidate.fingerprint != fp)
        },
    )
    .await?;

    live_capture::frame_ring().offer(frame.clone(), Instant::now());
    Ok((frame, capture_ms, attempts, changed))
}

/// Returns the latest cached `ScreenIndex` snapshot if available.
pub fn latest_index_snapshot(app: &tauri::AppHandle) -> Result<ScreenIndex> {
    use tauri::Manager;
    let store = app
        .try_state::<ScreenIndexStore>()
        .ok_or_else(|| anyhow::anyhow!("ScreenIndexStore not initialized"))?;
    if let Some(idx) = store.latest() {
        return Ok(idx);
    }
    bail!("No ScreenIndex available yet.")
}

fn normalize_space(raw: &str) -> String {
    raw.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn normalize_match_key(raw: &str) -> String {
    raw.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    let mut chars = text.chars();
    let head: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{head}…")
    } else {
        head
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::os::ax::ScreenRect;

    fn sample_display() -> DisplayGeometry {
        DisplayGeometry::new(1, LogicalRect::new(0.0, 0.0, 1512.0, 982.0), 2.0, 982.0)
    }

    #[test]
    fn overlapping_controls_do_not_vouch_for_the_text_on_the_screen() {
        let element = |role: &str, width: f64, height: f64| InteractiveAxElement {
            role: role.into(), label: "Confirm".into(),
            rect: ax::ScreenRect { x: 100.0, y: 100.0, width, height },
        };
        let pair = [element("AXLink", 200.0, 60.0), element("AXButton", 180.0, 44.0)];
        let window = LogicalRect::new(0.0, 0.0, 800.0, 600.0);
        let nodes = merge_and_deduplicate_nodes(&[], &pair, window, MAX_INDEX_NODES);
        assert_eq!(nodes.len(), 1, "the pair merges");
        assert!(!has_ocr(&nodes), "a click still has to read the text first");
    }

    #[test]
    fn a_partial_controls_walk_is_not_used() {
        let walk = ax::InteractiveAxQueryResult::default;
        assert!(complete_controls(walk()).is_some());
        assert!(complete_controls(ax::InteractiveAxQueryResult { truncated: true, ..walk() }).is_none());
        assert!(complete_controls(ax::InteractiveAxQueryResult { timed_out: true, ..walk() }).is_none());
        assert!(complete_controls(ax::InteractiveAxQueryResult { changed_midway: true, ..walk() }).is_none());
    }

    #[test]
    fn merges_and_deduplicates_ocr_and_ax_nodes_and_preserves_icon_controls() {
        let container = LogicalRect::new(100.0, 50.0, 1000.0, 800.0);
        let ocr = vec![
            RawOcrBox {
                text: "Save Changes".into(),
                x_left: 0.10,
                y_top: 0.10,
                width: 0.12,
                height: 0.04,
            },
            RawOcrBox {
                text: "error: cannot find value `foo`".into(),
                x_left: 0.10,
                y_top: 0.40,
                width: 0.45,
                height: 0.03,
            },
        ];
        // AX button overlapping "Save Changes" (200, 130, 120x32) + an icon-only Settings gear button
        let ax_elems = vec![
            InteractiveAxElement {
                role: "AXButton".into(),
                label: "Save Changes".into(),
                rect: ScreenRect {
                    x: 198.0,
                    y: 128.0,
                    width: 124.0,
                    height: 34.0,
                },
            },
            InteractiveAxElement {
                role: "AXButton".into(),
                label: "Settings".into(),
                rect: ScreenRect {
                    x: 1040.0,
                    y: 62.0,
                    width: 28.0,
                    height: 28.0,
                },
            },
        ];

        let nodes = merge_and_deduplicate_nodes(&ocr, &ax_elems, container, 160);
        // Should deduplicate "Save Changes" into 1 Merged node + keep "Settings" AX icon + error OCR line = 3 nodes.
        assert_eq!(nodes.len(), 3);
        assert!(nodes[0].id >= 1);
        assert_eq!(nodes[1].id, nodes[0].id + 1);
        assert_eq!(nodes[2].id, nodes[0].id + 2);
        assert_eq!(nodes[0].text, "Settings");
        assert_eq!(nodes[0].source, NodeSource::Ax);
        assert_eq!(nodes[0].role, "button");

        let save = nodes.iter().find(|n| n.text == "Save Changes").unwrap();
        assert_eq!(save.source, NodeSource::Merged);
        assert_eq!(save.role, "button");

        let err = nodes.iter().find(|n| n.text.contains("cannot find value")).unwrap();
        assert_eq!(err.source, NodeSource::Ocr);
        assert_eq!(err.role, "text");
    }

    #[test]
    fn delta_diffing_detects_app_window_and_new_error_lines() {
        let disp = sample_display();
        let prev = ScreenIndex {
            captured_at: Instant::now(),
            app_name: "Terminal".into(),
            pid: 100,
            window_title: "zsh".into(),
            display: disp,
            window_rect: LogicalRect::new(0.0, 40.0, 1000.0, 700.0),
            frame_fingerprint: 111,
            nodes: vec![
                ScreenNode {
                    id: 1,
                    role: "text".into(),
                    text: "Compiling chief v0.1.0".into(),
                    rect: LogicalRect::new(20.0, 80.0, 300.0, 20.0),
                    source: NodeSource::Ocr,
                },
            ],
            ax_elapsed_ms: 10,
            ax_timed_out: false,
            ocr_elapsed_ms: 55,
            delta: ScreenDelta::default(),
            cursor: None,
            hovered_node_id: None,
            selected_text: None,
            active_url: None,
            screen_text: None,
            open_windows: Vec::new(),
        };

        let next_nodes = vec![
            ScreenNode {
                id: 1,
                role: "text".into(),
                text: "error[E0425]: cannot find value `x`".into(),
                rect: LogicalRect::new(20.0, 110.0, 420.0, 20.0),
                source: NodeSource::Ocr,
            },
        ];
        let delta = compute_delta(Some(&prev), "Terminal", "cargo test", &next_nodes);
        assert!(delta.app_changed.is_none());
        assert_eq!(delta.window_changed, Some(("zsh".into(), "cargo test".into())));
        assert_eq!(delta.appeared, vec!["error[E0425]: cannot find value `x`"]);
        assert_eq!(delta.removed, vec!["Compiling chief v0.1.0"]);
    }

    #[test]
    fn resolves_overlay_targets_by_node_id_fuzzy_text_and_rect_norm() {
        let disp = sample_display();
        let idx = ScreenIndex {
            captured_at: Instant::now(),
            app_name: "VS Code".into(),
            pid: 200,
            window_title: "main.rs".into(),
            display: disp,
            window_rect: LogicalRect::new(100.0, 50.0, 1000.0, 800.0),
            frame_fingerprint: 222,
            nodes: vec![
                ScreenNode {
                    id: 1,
                    role: "button".into(),
                    text: "Run and Debug".into(),
                    rect: LogicalRect::new(140.0, 90.0, 130.0, 28.0),
                    source: NodeSource::Merged,
                },
                ScreenNode {
                    id: 2,
                    role: "text".into(),
                    text: "error[E0308]: mismatched types".into(),
                    rect: LogicalRect::new(220.0, 400.0, 360.0, 22.0),
                    source: NodeSource::Ocr,
                },
            ],
            ax_elapsed_ms: 12,
            ax_timed_out: false,
            ocr_elapsed_ms: 60,
            delta: ScreenDelta::default(),
            cursor: None,
            hovered_node_id: None,
            selected_text: None,
            active_url: None,
            screen_text: None,
            open_windows: Vec::new(),
        };

        // 1. Exact node_id
        let by_id = idx.resolve_target(Some(2), None, None).unwrap();
        assert_eq!(by_id.node_id, Some(2));
        assert_eq!(by_id.rect, idx.nodes[1].rect);

        // 2. Fuzzy text_query
        let by_text = idx.resolve_target(None, Some("mismatched types"), None).unwrap();
        assert_eq!(by_text.node_id, Some(2));

        // 3. Normalized rect fallback
        let by_norm = idx
            .resolve_target(None, None, Some(NormalizedTopLeftRect::new(0.5, 0.25, 0.2, 0.1)))
            .unwrap();
        assert_eq!(by_norm.node_id, None);
        assert_eq!(by_norm.rect, LogicalRect::new(600.0, 250.0, 200.0, 80.0));
    }

    #[test]
    fn text_first_vs_image_on_demand_gating_rules() {
        let disp = sample_display();
        let make_index = |n: usize| ScreenIndex {
            captured_at: Instant::now(),
            app_name: "Chrome".into(),
            pid: 300,
            window_title: "GitHub".into(),
            display: disp,
            window_rect: LogicalRect::new(0.0, 0.0, 1512.0, 982.0),
            frame_fingerprint: 333,
            nodes: (1..=n)
                .map(|i| ScreenNode {
                    id: i,
                    role: "text".into(),
                    text: format!("Line {i}"),
                    rect: LogicalRect::new(20.0, (i as f64) * 24.0, 200.0, 18.0),
                    source: NodeSource::Ocr,
                })
                .collect(),
            ax_elapsed_ms: 8,
            ax_timed_out: false,
            ocr_elapsed_ms: 50,
            delta: ScreenDelta::default(),
            cursor: None,
            hovered_node_id: None,
            selected_text: None,
            active_url: None,
            screen_text: None,
            open_windows: Vec::new(),
        };

        let mut rich = make_index(20);
        rich.nodes[0].text = "Merge pull request".into();
        // Routine text/control/highlight questions stay TextOnly when node exists in ScreenIndex!
        assert_eq!(
            decide_visual_attachment("Подсвети кнопку Merge pull request", &rich),
            VisualAttachDecision::TextOnly
        );
        assert_eq!(
            decide_visual_attachment("What does this TypeScript error mean?", &rich),
            VisualAttachDecision::TextOnly
        );

        // Pointing query for an icon-only control NOT present in OCR/AX (e.g. magnifying glass
        // "поиск" in Dia browser) MUST automatically attach the live RAM screenshot!
        assert_eq!(
            decide_visual_attachment("Покажи, где здесь поиск", &rich),
            VisualAttachDecision::AttachLatestCrop {
                reason: "pointing_unmatched_target"
            }
        );

        // Once a matching "Search" node IS in ScreenIndex, "Покажи, где здесь поиск" stays TextOnly!
        let mut with_search = make_index(20);
        with_search.nodes[1].text = "Search".into();
        assert_eq!(
            decide_visual_attachment("Покажи, где здесь поиск", &with_search),
            VisualAttachDecision::TextOnly
        );

        // Visual non-text queries attach latest crop!
        assert_eq!(
            decide_visual_attachment("Посмотри на этот график, нормальный тренд?", &rich),
            VisualAttachDecision::AttachLatestCrop {
                reason: "visual_non_text_query"
            }
        );
        assert_eq!(
            decide_visual_attachment("How does the color and layout look?", &rich),
            VisualAttachDecision::AttachLatestCrop {
                reason: "visual_non_text_query"
            }
        );

        // Sparse index (< 8 nodes) attaches latest crop automatically!
        let sparse = make_index(3);
        assert_eq!(
            decide_visual_attachment("Что тут на экране?", &sparse),
            VisualAttachDecision::AttachLatestCrop {
                reason: "sparse_screen_index"
            }
        );
    }

    #[test]
    fn smart_screen_context_gating_attaches_for_screen_queries_and_skips_general_queries() {
        // Screen / pointing / UI action / deictic / frontmost-app queries MUST attach ScreenIndex.
        assert!(should_attach_screen_context("Покажи, где здесь поиск", Some("Dia")));
        assert!(should_attach_screen_context("Where is the Deploy button?", Some("Google Chrome")));
        assert!(should_attach_screen_context("Объясни это", Some("Visual Studio Code")));
        assert!(should_attach_screen_context("Что не так?", Some("Terminal")));
        assert!(should_attach_screen_context("Переведи", Some("Safari")));
        assert!(should_attach_screen_context("Прочитай последнее сообщение в телеграме", Some("Telegram")));
        assert!(should_attach_screen_context("Highlight the error in VS Code", Some("Code")));
        assert!(should_attach_screen_context("Посмотри на график тут", Some("Dia")));

        // General non-screen queries MUST NOT attach ScreenIndex (privacy + token savings).
        assert!(!should_attach_screen_context("Какая сегодня погода?", Some("Telegram")));
        assert!(!should_attach_screen_context("What's the weather in Warsaw?", Some("Dia")));
        assert!(!should_attach_screen_context("Поставь таймер на 5 минут", Some("Visual Studio Code")));
        assert!(!should_attach_screen_context("Сколько будет 17 умножить на 24?", Some("Terminal")));
        assert!(!should_attach_screen_context("Who wrote War and Peace?", Some("Safari")));
        assert!(!should_attach_screen_context("Напомни купить молоко завтра в 9", Some("Telegram")));
    }

    #[test]
    fn ocr_inside_reasonable_ax_control_container_expands_to_full_control_rect_and_ignores_oversized() {
        let container = LogicalRect::new(0.0, 0.0, 1440.0, 900.0);

        // Small OCR text "Search" (140, 66, 48x16) sitting cleanly inside a full AXSearchField pill
        // (110, 56, 260x36) -> merged node MUST expand to the full 260x36 pill rect!
        let ocr = vec![
            RawOcrBox {
                text: "Search".into(),
                x_left: 140.0 / 1440.0,
                y_top: 66.0 / 900.0,
                width: 48.0 / 1440.0,
                height: 16.0 / 900.0,
            },
            RawOcrBox {
                text: "Heading".into(),
                x_left: 500.0 / 1440.0,
                y_top: 200.0 / 900.0,
                width: 90.0 / 1440.0,
                height: 22.0 / 900.0,
            },
        ];

        let ax_elems = vec![
            InteractiveAxElement {
                role: "AXSearchField".into(),
                label: "Search".into(),
                rect: ScreenRect {
                    x: 110.0,
                    y: 56.0,
                    width: 260.0,
                    height: 36.0,
                },
            },
            // Oversized AXButton container (900x400 > 600x120 cap) MUST NOT swallow/expand the OCR rect!
            InteractiveAxElement {
                role: "AXButton".into(),
                label: "BigWrapper".into(),
                rect: ScreenRect {
                    x: 420.0,
                    y: 120.0,
                    width: 900.0,
                    height: 400.0,
                },
            },
        ];

        let nodes = merge_and_deduplicate_nodes(&ocr, &ax_elems, container, 160);
        let search = nodes.iter().find(|n| n.text == "Search").unwrap();
        assert_eq!(search.source, NodeSource::Merged);
        assert_eq!(search.role, "searchfield");
        assert_eq!(search.rect, LogicalRect::new(110.0, 56.0, 260.0, 36.0));

        // Oversized AX container was NOT used to expand "Heading"'s tight OCR box.
        let heading = nodes.iter().find(|n| n.text == "Heading").unwrap();
        assert!((heading.rect.width - 90.0).abs() < 1e-6);
        assert!((heading.rect.height - 22.0).abs() < 1e-6);
    }

    #[test]
    fn ax_budget_enforces_40ms_cap() {
        let res = ax::query_interactive_elements_budgeted(0, AX_ENRICHMENT_BUDGET_MS, AX_MAX_DEPTH, AX_MAX_ELEMENTS, |_| true);
        assert!(res.elapsed_ms <= AX_ENRICHMENT_BUDGET_MS);
        assert!(res.elements.is_empty());
    }

    #[test]
    fn vision_on_action_attaches_screen_and_crop_for_gui_actions_and_post_screen_affirmatives() {
        let idx = ScreenIndex {
            captured_at: Instant::now(),
            app_name: "Dia".into(),
            pid: 42,
            window_title: "Gemini".into(),
            display: sample_display(),
            window_rect: LogicalRect::new(0.0, 25.0, 1512.0, 957.0),
            frame_fingerprint: 1,
            nodes: (1..=20)
                .map(|id| ScreenNode {
                    id,
                    role: "text".into(),
                    text: format!("Node {id}"),
                    rect: LogicalRect::new(100.0, 100.0 + id as f64 * 25.0, 200.0, 20.0),
                    source: NodeSource::Ocr,
                })
                .collect(),
            ax_elapsed_ms: 10,
            ax_timed_out: false,
            ocr_elapsed_ms: 35,
            delta: ScreenDelta::default(),
            cursor: None,
            hovered_node_id: None,
            selected_text: None,
            active_url: Some("https://gemini.google.com/app".into()),
            screen_text: None,
            open_windows: vec![],
        };

        // GUI actions MUST attach screen context AND a tight window Vision crop on Round 1,
        // even when ScreenIndex has 20+ dense nodes (prevents blind AX-only misses on contenteditable).
        for prompt in [
            "Можешь напечатать сюда привет?",
            "Напиши сюда, что делать дальше",
            "Кликни по кнопке отправки",
            "Type hello in the prompt box",
        ] {
            assert!(
                should_attach_screen_context_with_history(prompt, Some("Dia"), false),
                "expected screen context for {prompt:?}"
            );
            assert!(
                matches!(
                    decide_visual_attachment_with_history(prompt, &idx, false),
                    VisualAttachDecision::AttachLatestCrop { .. }
                ),
                "expected AttachLatestCrop on Round 1 for GUI action {prompt:?}"
            );
        }

        assert!(should_attach_screen_context_with_history("Да.", Some("Dia"), true));
        assert_eq!(decide_visual_attachment_with_history("Да.", &idx, true), VisualAttachDecision::TextOnly);
        assert!(!should_attach_screen_context_with_history("Да.", Some("Dia"), false));

        for send in ["слушай, отправь ему документ после обеда", "Отправь отчёт Пете", "send it to Anna"] {
            assert!(should_attach_screen_context_with_history(send, Some("Dia"), false), "{send}");
            assert_eq!(decide_visual_attachment_with_history(send, &idx, false), VisualAttachDecision::TextOnly, "{send}");
        }
        for keyboard_only in ["отправь", "Отправь.", "нажми enter", "enter", "escape"] {
            assert_eq!(
                decide_visual_attachment_with_history(keyboard_only, &idx, true),
                VisualAttachDecision::TextOnly,
                "{keyboard_only}"
            );
            let mut sparse = idx.clone();
            sparse.nodes.truncate(2);
            assert_eq!(decide_visual_attachment_with_history(keyboard_only, &sparse, false), VisualAttachDecision::TextOnly);
        }
    }

    #[test]
    fn monotonic_node_ids_never_collide_across_snapshots() {
        let container = LogicalRect::new(0.0, 0.0, 800.0, 600.0);
        let ocr = vec![
            RawOcrBox {
                text: "Button 1".into(),
                x_left: 0.1,
                y_top: 0.1,
                width: 0.1,
                height: 0.06,
            },
            RawOcrBox {
                text: "Button 2".into(),
                x_left: 0.3,
                y_top: 0.1,
                width: 0.1,
                height: 0.06,
            },
        ];
        let snap1 = merge_and_deduplicate_nodes(&ocr, &[], container, 50);
        let snap2 = merge_and_deduplicate_nodes(&ocr, &[], container, 50);
        assert_eq!(snap1.len(), 2);
        assert_eq!(snap2.len(), 2);
        let max_id_1 = snap1.iter().map(|n| n.id).max().unwrap();
        let min_id_2 = snap2.iter().map(|n| n.id).min().unwrap();
        assert!(
            min_id_2 > max_id_1,
            "second snapshot node IDs ({min_id_2}) must strictly follow first ({max_id_1})"
        );

        let idx2 = ScreenIndex {
            captured_at: Instant::now(),
            app_name: "Chrome".into(),
            pid: 1,
            window_title: "CPM bench".into(),
            display: sample_display(),
            window_rect: container,
            frame_fingerprint: 2,
            nodes: snap2,
            ax_elapsed_ms: 5,
            ax_timed_out: false,
            ocr_elapsed_ms: 10,
            delta: ScreenDelta::default(),
            cursor: None,
            hovered_node_id: None,
            selected_text: None,
            active_url: None,
            screen_text: None,
            open_windows: Vec::new(),
        };
        for stale in &snap1 {
            assert!(
                idx2.node_by_id(stale.id).is_none(),
                "stale node_id {} must not exist in newer snapshot",
                stale.id
            );
        }
    }

    #[tokio::test]
    async fn post_action_frame_poll_exits_on_first_changed_frame_and_retries_while_stale() {
        let make_frame = |val: u8, fp: u64| LiveFrame {
            display: sample_display(),
            width: 32,
            height: 32,
            bgra: std::sync::Arc::new(vec![val; 32 * 32 * 4]),
            fingerprint: fp,
        };

        // Case 1: First capture already shows post-click pixels -> 1 attempt, no retry.
        let calls_fast = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let c1 = calls_fast.clone();
        let (frame, _ms, attempts, changed) = poll_post_action_frame_with(
            true,
            Duration::from_millis(250),
            move || {
                let n = c1.fetch_add(1, Ordering::SeqCst);
                let f = make_frame(200, 100 + n as u64);
                async move { Ok(f) }
            },
            |f| f.fingerprint != 42,
        )
        .await
        .unwrap();
        assert_eq!(attempts, 1);
        assert!(changed);
        assert_eq!(frame.fingerprint, 100);
        assert_eq!(calls_fast.load(Ordering::SeqCst), 1);

        // Case 2: First capture still matches pre-click fingerprint (42) -> captures again and gets fresh frame (99).
        let calls_retry = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let c2 = calls_retry.clone();
        let (frame, _ms, attempts, changed) = poll_post_action_frame_with(
            true,
            Duration::from_millis(250),
            move || {
                let n = c2.fetch_add(1, Ordering::SeqCst);
                let f = if n == 0 {
                    make_frame(50, 42)
                } else {
                    make_frame(220, 99)
                };
                async move { Ok(f) }
            },
            |f| f.fingerprint != 42,
        )
        .await
        .unwrap();
        assert_eq!(attempts, 2);
        assert!(changed);
        assert_eq!(frame.fingerprint, 99);
        assert_eq!(calls_retry.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn screen_index_store_never_reuses_frameless_consumed_snapshot() {
        let store = ScreenIndexStore::default();
        let idx = ScreenIndex {
            captured_at: Instant::now(),
            app_name: "Google Chrome".into(),
            pid: std::process::id() as i32,
            window_title: "CPM bench".into(),
            display: sample_display(),
            window_rect: LogicalRect::new(80.0, 60.0, 960.0, 725.0),
            frame_fingerprint: 7,
            nodes: Vec::new(),
            ax_elapsed_ms: 5,
            ax_timed_out: false,
            ocr_elapsed_ms: 10,
            delta: ScreenDelta::default(),
            cursor: None,
            hovered_node_id: None,
            selected_text: None,
            active_url: None,
            screen_text: None,
            open_windows: Vec::new(),
        };
        store.update(idx, None);
        assert!(
            store.latest_fresh_staged(PRESTAGE_FRESH_MAX_AGE_MS).is_none(),
            "frameless snapshot must not be served as a fresh pre-staged screen"
        );
    }

    #[test]
    fn som_never_stamps_numeric_badges_over_alphanumeric_labeled_buttons() {
        let nodes = vec![
            // Single-digit buttons missed by Vision OCR (source=Ax) must NOT get conflicting [1]/[2] SoM badges.
            ScreenNode {
                id: 10,
                role: "button".into(),
                text: "3".into(),
                rect: LogicalRect::new(234.0, 216.0, 72.0, 44.0),
                source: NodeSource::Ax,
            },
            ScreenNode {
                id: 11,
                role: "button".into(),
                text: "1".into(),
                rect: LogicalRect::new(711.0, 668.0, 72.0, 44.0),
                source: NodeSource::Ax,
            },
            // Labeled compact toolbar icon already present in ScreenIndex by name.
            ScreenNode {
                id: 12,
                role: "button".into(),
                text: "Back".into(),
                rect: LogicalRect::new(88.0, 110.0, 28.0, 28.0),
                source: NodeSource::Ax,
            },
            // Genuinely unlabeled icon control (generic role name) MUST still receive a SoM badge.
            ScreenNode {
                id: 13,
                role: "button".into(),
                text: "button".into(),
                rect: LogicalRect::new(300.0, 110.0, 24.0, 24.0),
                source: NodeSource::Ax,
            },
            // Symbol-only icon control ("+") MUST still receive a SoM badge.
            ScreenNode {
                id: 14,
                role: "button".into(),
                text: "+".into(),
                rect: LogicalRect::new(340.0, 110.0, 24.0, 24.0),
                source: NodeSource::Ax,
            },
        ];
        let som = select_ocr_subtracted_som_candidates(&nodes, 24);
        assert_eq!(som.len(), 2, "only unlabeled/symbol-only AX controls should get SoM tags");
        assert_eq!(som[0].label, "button");
        assert_eq!(som[1].label, "+");

        let idx = ScreenIndex {
            captured_at: Instant::now(),
            app_name: "Google Chrome".into(),
            pid: 1,
            window_title: "CPM bench".into(),
            display: sample_display(),
            window_rect: LogicalRect::new(80.0, 60.0, 960.0, 725.0),
            frame_fingerprint: 1,
            nodes,
            ax_elapsed_ms: 10,
            ax_timed_out: false,
            ocr_elapsed_ms: 20,
            delta: ScreenDelta::default(),
            cursor: None,
            hovered_node_id: None,
            selected_text: None,
            active_url: None,
            screen_text: None,
            open_windows: Vec::new(),
        };
        let prompt = idx.to_dense_prompt_text();
        assert!(prompt.contains("\"3\" [button] node_id=10 @(234,216 72x44)"), "{prompt}");
        assert!(prompt.contains("\"1\" [button] node_id=11 @(711,668 72x44)"), "{prompt}");
    }

    #[test]
    fn ocr_is_skipped_only_for_a_whole_fresh_ax_tree_with_named_page_controls() {
        let window = LogicalRect::new(0.0, 0.0, 1000.0, 800.0);
        let el = |role: &str, label: &str, x: f64, y: f64| InteractiveAxElement {
            role: role.into(),
            label: label.into(),
            rect: ax::ScreenRect { x, y, width: 72.0, height: 44.0 },
        };
        let page = |elements: Vec<InteractiveAxElement>| ax::InteractiveAxQueryResult {
            elements,
            web_area: Some(ax::ScreenRect { x: 0.0, y: 90.0, width: 1000.0, height: 710.0 }),
            ..Default::default()
        };
        let reload = || el("AXButton", "Reload", 60.0, 40.0);

        assert_eq!(ax_needs_ocr(&page(vec![reload(), el("AXButton", "1", 300.0, 300.0)]), window, None, None), None);

        let mut cut = page(vec![el("AXButton", "1", 300.0, 300.0)]);
        cut.truncated = true;
        assert_eq!(ax_needs_ocr(&cut, window, None, None), Some("ax_truncated"));

        assert_eq!(ax_needs_ocr(&page(vec![]), window, None, None), Some("ax_no_named_controls"), "empty tree");
        assert_eq!(
            ax_needs_ocr(&page(vec![reload()]), window, None, None),
            Some("ax_no_named_controls"),
            "a canvas page only has the browser's own toolbar"
        );
        assert_eq!(
            ax_needs_ocr(&page(vec![el("AXButton", "button", 300.0, 300.0)]), window, None, None),
            Some("ax_no_named_controls"),
            "a role is not a name"
        );
        let native_game = ax::InteractiveAxQueryResult {
            elements: vec![el("AXButton", "Close", 4.0, 0.0)],
            ..Default::default()
        };
        assert_eq!(ax_needs_ocr(&native_game, window, None, None), Some("ax_no_named_controls"), "title bar only");

        // The tree still shows the controls exactly where they were before the click.
        let before = page(vec![el("AXButton", "1", 300.0, 300.0)]);
        let previous = ScreenIndex {
            captured_at: Instant::now(),
            app_name: "Google Chrome".into(),
            pid: 1,
            window_title: String::new(),
            display: sample_display(),
            window_rect: window,
            frame_fingerprint: 1,
            nodes: merge_and_deduplicate_nodes(&[], &before.elements, window, 10),
            ax_elapsed_ms: 1,
            ax_timed_out: false,
            ocr_elapsed_ms: 0,
            delta: ScreenDelta::default(),
            cursor: None,
            hovered_node_id: None,
            selected_text: None,
            active_url: None,
            screen_text: None,
            open_windows: Vec::new(),
        };
        assert_eq!(ax_needs_ocr(&before, window, Some(&previous), None), Some("ax_unchanged"));
        let on = |x, y| Some(LogicalPoint::new(x, y));
        assert_eq!(ax_needs_ocr(&before, window, Some(&previous), on(310.0, 310.0)), Some("ax_unchanged"));
        assert_eq!(
            ax_needs_ocr(&before, window, Some(&previous), on(600.0, 600.0)),
            Some("ax_unchanged"),
            "nothing known was clicked, so nothing proves the tree is up to date"
        );
        let mut two = previous.clone();
        two.nodes = merge_and_deduplicate_nodes(
            &[],
            &[el("AXButton", "1", 300.0, 300.0), el("AXButton", "2", 580.0, 580.0)],
            window,
            10,
        );
        assert_eq!(
            ax_needs_ocr(&before, window, Some(&two), on(600.0, 600.0)),
            None,
            "the clicked control has left the tree, so the tree is up to date"
        );
        let mut rebuilt = page(vec![el("AXButton", "1", 500.0, 420.0)]);
        rebuilt.changed_midway = true;
        assert_eq!(ax_needs_ocr(&rebuilt, window, Some(&previous), None), Some("ax_changed_midway"));
        assert_eq!(ax_needs_ocr(&page(vec![el("AXButton", "1", 500.0, 420.0)]), window, Some(&previous), None), None);
    }

    #[test]
    fn badges_drawn_after_rendering_match_the_one_step_encoder() {
        let frame = LiveFrame {
            display: sample_display(),
            width: 720,
            height: 450,
            bgra: std::sync::Arc::new(vec![120; 720 * 450 * 4]),
            fingerprint: 1,
        };
        let crop = LogicalRect::new(100.0, 100.0, 600.0, 400.0);
        let tags = [SomTag { id: 3, rect: LogicalRect::new(200.0, 200.0, 24.0, 24.0), label: "button".into() }];
        let (one_step, ..) = encode_logical_crop_with_som_jpeg(&frame, crop, 256, &tags).unwrap();
        let rendered = || render_logical_crop(&frame, crop, 256).unwrap();
        assert_eq!(rendered().into_jpeg(&tags).unwrap(), one_step);
        assert_ne!(rendered().into_jpeg(&[]).unwrap(), one_step, "the badge is visible");
    }

    #[test]
    fn text_for_a_click_is_never_read_from_another_display() {
        let frame = LiveFrame {
            display: sample_display(), width: 72, height: 45,
            bgra: std::sync::Arc::new(vec![0; 72 * 45 * 4]), fingerprint: 1,
        };
        let elsewhere = LogicalRect::new(sample_display().bounds.x - 900.0, 100.0, 800.0, 600.0);
        assert!(read_screen_text(elsewhere, &frame).is_err());
    }

    #[test]
    fn a_clicked_button_that_left_the_screen_is_not_offered_again() {
        let shot = |button_visible: bool| {
            let mut bgra = vec![250u8; 720 * 450 * 4];
            if button_visible {
                for y in 110..130 {
                    bgra[(y * 720 + 110) * 4..(y * 720 + 140) * 4].fill(30);
                }
            }
            LiveFrame { display: sample_display(), width: 720, height: 450, bgra: std::sync::Arc::new(bgra), fingerprint: 1 }
        };
        let scale = sample_display().bounds.width / 720.0;
        let rect = ax::ScreenRect { x: 100.0 * scale, y: 100.0 * scale, width: 60.0 * scale, height: 40.0 * scale };
        let el = |role: &str| InteractiveAxElement { role: role.into(), label: "КЛИК".into(), rect };
        let click = |repainted| ActedClick {
            point: LogicalRect::from(rect).center(), repainted, before: shot(true),
        };

        assert!(is_vanished_control(&el("AXButton"), &shot(false), &click(true)));
        assert!(!is_vanished_control(&el("AXButton"), &shot(true), &click(true)), "still visible");
        assert!(!is_vanished_control(&el("AXButton"), &shot(false), &click(false)), "nothing repainted");
        let tile = ActedClick { before: shot(false), ..click(true) };
        assert!(!is_vanished_control(&el("AXButton"), &shot(false), &tile), "a flat colour tile is still there");
        assert!(!is_vanished_control(&el("AXTextField"), &shot(false), &click(true)), "an empty field is flat");
        let elsewhere = ActedClick { point: LogicalPoint::new(5.0, 5.0), ..click(true) };
        assert!(!is_vanished_control(&el("AXButton"), &shot(false), &elsewhere));
    }

    #[test]
    fn broad_screen_reading_and_truncated_index_attach_active_window_crop_not_cursor_micro_crop() {
        let disp = sample_display();
        let cursor = LogicalPoint::new(400.0, 300.0);
        let make_index = |nodes: Vec<ScreenNode>| ScreenIndex {
            captured_at: Instant::now(),
            app_name: "Dia".into(),
            pid: 512,
            window_title: "Article".into(),
            display: disp,
            window_rect: LogicalRect::new(0.0, 25.0, 1512.0, 957.0),
            frame_fingerprint: 777,
            nodes,
            ax_elapsed_ms: 12,
            ax_timed_out: false,
            ocr_elapsed_ms: 48,
            delta: ScreenDelta::default(),
            cursor: Some(cursor),
            hovered_node_id: None,
            selected_text: None,
            active_url: Some("https://example.com/article".into()),
            screen_text: None,
            open_windows: Vec::new(),
        };

        // Dense page exceeding the 3,400-byte prompt cap (omitted trailing nodes).
        let mut byte_truncated = make_index(
            (1..=100)
                .map(|i| ScreenNode {
                    id: i,
                    role: "text".into(),
                    text: format!("Paragraph line {i}: sample article sentence with enough words"),
                    rect: LogicalRect::new(40.0, (i as f64) * 18.0, 600.0, 16.0),
                    source: NodeSource::Ocr,
                })
                .collect(),
        );
        byte_truncated.nodes[0].text = "Merge pull request".into();
        let dense_bytes = byte_truncated.to_dense_prompt();
        assert!(dense_bytes.omitted_nodes > 0, "expected omitted nodes past 3400B cap");
        assert!(dense_bytes.is_truncated());

        // Short node count (>= 8) but a node exceeds the 88-char truncation limit.
        let mut char_truncated = make_index(
            (1..=12)
                .map(|i| ScreenNode {
                    id: i,
                    role: "text".into(),
                    text: format!("Line {i}"),
                    rect: LogicalRect::new(40.0, (i as f64) * 24.0, 400.0, 18.0),
                    source: NodeSource::Ocr,
                })
                .collect(),
        );
        char_truncated.nodes[11].text = "A".repeat(120);
        let dense_chars = char_truncated.to_dense_prompt();
        assert_eq!(dense_chars.omitted_nodes, 0);
        assert_eq!(dense_chars.truncated_nodes, 1);
        assert!(dense_chars.is_truncated());

        // Compact non-truncated index (>= 8 short nodes).
        let mut compact = make_index(
            (1..=12)
                .map(|i| ScreenNode {
                    id: i,
                    role: "text".into(),
                    text: format!("Line {i}"),
                    rect: LogicalRect::new(40.0, (i as f64) * 24.0, 200.0, 18.0),
                    source: NodeSource::Ocr,
                })
                .collect(),
        );
        compact.nodes[0].text = "Merge pull request".into();
        assert!(!compact.to_dense_prompt().is_truncated());

        // 1. Exact regression phrase: must attach active-window crop, NOT cursor micro-crop or TextOnly,
        //    and must stay on front_window (not full_display).
        let exact_ru = "Что тут написано в последнем абзаце на экране ?";
        assert!(!is_deictic_cursor_query(exact_ru));
        assert!(!requests_full_display_vision(exact_ru));
        assert!(matches!(
            decide_visual_attachment(exact_ru, &byte_truncated),
            VisualAttachDecision::AttachLatestCrop { .. }
        ));
        assert!(matches!(
            decide_visual_attachment(exact_ru, &compact),
            VisualAttachDecision::AttachLatestCrop { reason: "screen_reading_query" }
        ));

        // 2. English page/paragraph equivalents also attach active-window crop (not micro-crop / TextOnly).
        for en_prompt in [
            "What is written in the last paragraph on this page?",
            "What is this in the last paragraph on this page?",
            "Read the last paragraph on this page",
        ] {
            assert!(!is_deictic_cursor_query(en_prompt), "{en_prompt}");
            assert!(!requests_full_display_vision(en_prompt), "{en_prompt}");
            assert!(
                matches!(
                    decide_visual_attachment(en_prompt, &byte_truncated),
                    VisualAttachDecision::AttachLatestCrop { .. }
                ),
                "expected AttachLatestCrop for {en_prompt:?}"
            );
        }

        // 3. Truncated ScreenIndex escalates screen/page content queries from blind TextOnly to AttachLatestCrop,
        //    while non-truncated compact index keeps them TextOnly.
        assert_eq!(
            decide_visual_attachment("Что на экране?", &compact),
            VisualAttachDecision::TextOnly
        );
        assert_eq!(
            decide_visual_attachment("Что на экране?", &byte_truncated),
            VisualAttachDecision::AttachLatestCrop { reason: "truncated_screen_index" }
        );
        assert_eq!(
            decide_visual_attachment("What does this TypeScript error mean?", &compact),
            VisualAttachDecision::TextOnly
        );
        assert_eq!(
            decide_visual_attachment("What does this TypeScript error mean?", &char_truncated),
            VisualAttachDecision::AttachLatestCrop { reason: "truncated_screen_index" }
        );

        // 4. True cursor deictic queries (without broad scope markers) still get AttachCursorMicroCrop.
        for cursor_prompt in [
            "что тут написано?",
            "что тут?",
            "что под курсором?",
            "что это за кнопка?",
            "What is right here?",
        ] {
            assert!(is_deictic_cursor_query(cursor_prompt), "{cursor_prompt}");
            assert_eq!(
                decide_visual_attachment(cursor_prompt, &byte_truncated),
                VisualAttachDecision::AttachCursorMicroCrop { center: cursor },
                "expected AttachCursorMicroCrop for {cursor_prompt:?}"
            );
        }

        // 5. Explicit full-display / multi-window requests trigger full_display vision + AttachLatestCrop.
        for full_prompt in ["что на всём экране?", "что на всем экране?", "show me all windows"] {
            assert!(requests_full_display_vision(full_prompt), "{full_prompt}");
            assert_eq!(
                decide_visual_attachment(full_prompt, &compact),
                VisualAttachDecision::AttachLatestCrop { reason: "full_display_query" },
                "expected full_display_query AttachLatestCrop for {full_prompt:?}"
            );
        }

        // 6. Fast action / Telegram / Notes / non-truncated TextOnly invariants remain unaffected.
        for text_only in [
            "Подсвети кнопку Merge pull request",
            "Отправь отчёт Пете",
            "слушай, отправь ему документ после обеда",
            "send it to Anna",
            "Открой Notes",
            "отправь",
            "нажми enter",
        ] {
            assert_eq!(
                decide_visual_attachment_with_history(text_only, &compact, false),
                VisualAttachDecision::TextOnly,
                "compact TextOnly regression for {text_only:?}"
            );
            assert_eq!(
                decide_visual_attachment_with_history(text_only, &byte_truncated, false),
                VisualAttachDecision::TextOnly,
                "truncated TextOnly regression for {text_only:?}"
            );
        }
        assert_eq!(
            decide_visual_attachment_with_history("Да.", &byte_truncated, true),
            VisualAttachDecision::TextOnly
        );
        assert_eq!(
            decide_visual_attachment_with_history("Напиши привет в Telegram", &compact, false),
            VisualAttachDecision::AttachLatestCrop { reason: "vision_on_action" }
        );

        // 7. Regression: dense truncated browser form (Dia invoice / NBP rate check) must not stay
        //    blind TextOnly on natural inspection/verification follow-ups.
        for form_query in [
            "Всё тут правильно запомнил я.",
            "Всё тут правильно заполнил я?",
            "Ну, например, э-э-э, курс правильный ?",
            "Валюты, да.",
            "Курс NBP на этот день.",
            "Так ты видишь .",
        ] {
            assert_eq!(
                decide_visual_attachment_with_history(form_query, &byte_truncated, true),
                VisualAttachDecision::AttachLatestCrop { reason: "truncated_screen_index" },
                "truncated ScreenIndex stayed blind TextOnly for {form_query:?}"
            );
        }
        assert!(should_attach_screen_context("Так ты видишь .", Some("Dia")));
    }

    #[test]
    fn screen_dialogue_continuity_keeps_followups_grounded_without_leaking_unrelated_queries() {
        // Explicit cold PTT/typed turns (no magic keywords like "тут"/"экран") default to
        // screen-aware so natural inspection requests work on Turn 1.
        for cold_explicit in [
            "Э-э-э, посмотри курс и сравни, правильно ли я его за-заполнил на этот день .",
            "Проверь сумму НДС.",
            "Всё правильно в этой фактуре?",
            "Какая дата выставления стоит?",
        ] {
            assert!(
                should_attach_screen_context_in_dialogue(cold_explicit, Some("Dia"), false, false, true),
                "explicit invocation must attach screen on Turn 1 for {cold_explicit:?}"
            );
            assert!(
                !should_attach_screen_context_in_dialogue(cold_explicit, Some("Dia"), false, false, false),
                "passive AlwaysOn without cues must not attach screen for {cold_explicit:?}"
            );
        }
        assert!(
            !should_attach_screen_context_in_dialogue("Да.", Some("Dia"), false, false, true),
            "cold bare affirmative still skips screen"
        );
        assert!(
            !should_attach_screen_context_in_dialogue(
                "То, что он написал в посте, это правда ?",
                Some("Dia"),
                false,
                false,
                false
            ),
            "passive AlwaysOn side-talk stays Screen-Off"
        );

        for followup in [
            "Ну, например, э-э-э, курс правильный ?",
            "Валюты, да.",
            "Курс NBP на этот день.",
            "А итоговая сумма сходится?",
        ] {
            assert!(
                should_attach_screen_context_in_dialogue(followup, Some("Dia"), true, true, false),
                "active screen dialogue should stay grounded even in passive mode for {followup:?}"
            );
            assert!(
                !should_attach_screen_context_in_dialogue(followup, Some("Dia"), true, false, false),
                "app switch or expired dialogue in passive mode must not attach screen for {followup:?}"
            );
            assert!(
                !should_attach_screen_context_in_dialogue(followup, Some("Dia"), false, false, false),
                "cold passive turn without cues must not attach screen for {followup:?}"
            );
        }

        for non_screen in [
            "Какая сегодня погода?",
            "Поставь таймер на 5 минут",
            "Сколько секунд в часе?",
            "Сколько будет 17 умножить на 24?",
            "Напомни купить молоко завтра в 9",
            "What's the weather in Warsaw?",
            "Who wrote War and Peace?",
            "Что в календаре на сегодня?",
            "Какая сегодня дата ?",
            "Какое сегодня число?",
            "What date is it today?",
        ] {
            assert!(
                !should_attach_screen_context_in_dialogue(non_screen, Some("Dia"), true, true, true),
                "standalone non-screen query must not attach screen: {non_screen:?}"
            );
        }
    }

    #[test]
    fn explicit_hotkey_turns_attach_round_one_crop_by_default_and_skip_meta_commands() {
        let disp = sample_display();
        let win = LogicalRect::new(0.0, 0.0, 1440.0, 900.0);
        let compact = ScreenIndex {
            captured_at: Instant::now(),
            app_name: "Dia".into(),
            pid: 42,
            window_title: "ifirma.pl - Przychod uniwersalny VAT".into(),
            display: disp,
            window_rect: win,
            frame_fingerprint: 1,
            nodes: (1..=10)
                .map(|id| ScreenNode {
                    id,
                    role: "text".into(),
                    text: format!("Kurs NBP {id}"),
                    rect: LogicalRect::new(40.0, 60.0 + (id as f64) * 28.0, 220.0, 22.0),
                    source: NodeSource::Ocr,
                })
                .collect(),
            ax_elapsed_ms: 8,
            ax_timed_out: false,
            ocr_elapsed_ms: 45,
            delta: ScreenDelta::default(),
            cursor: Some(LogicalPoint { x: 100.0, y: 100.0 }),
            hovered_node_id: Some(1),
            selected_text: None,
            active_url: Some("https://www.ifirma.pl/app".into()),
            screen_text: None,
            open_windows: Vec::new(),
        };
        assert!(!compact.is_prompt_truncated());

        // Real log phrases attach both ScreenIndex and round_one_crop on explicit turns even when
        // ScreenIndex is compact (non-truncated).
        for prompt in [
            "курс правильный?",
            "Валюты, да.",
            "Курс NBP на этот день.",
            "Так ты видишь.",
        ] {
            assert!(
                should_attach_screen_context_in_dialogue(prompt, Some("Dia"), false, false, true),
                "explicit turn must attach ScreenIndex for {prompt:?}"
            );
            assert!(
                matches!(
                    decide_visual_attachment_for_turn(prompt, &compact, false, false, true),
                    VisualAttachDecision::AttachLatestCrop { .. }
                ),
                "explicit turn must attach round_one_crop for {prompt:?}"
            );
            assert!(
                matches!(
                    decide_visual_attachment_for_turn(prompt, &compact, true, true, true),
                    VisualAttachDecision::AttachLatestCrop { .. }
                ),
                "truncated follow-up must attach round_one_crop for {prompt:?}"
            );
        }

        // Short meta-commands that do not need the screen skip both ScreenIndex and round_one_crop.
        for meta in ["Повтори.", "повтори.", "Повтори ещё раз", "Что ты сказал?", "Repeat"] {
            assert!(is_meta_conversation_command(meta), "{meta:?}");
            assert!(
                !should_attach_screen_context_in_dialogue(meta, Some("Dia"), true, true, true),
                "meta-command must not attach ScreenIndex: {meta:?}"
            );
            assert_eq!(
                decide_visual_attachment_for_turn(meta, &compact, true, true, true),
                VisualAttachDecision::TextOnly,
                "meta-command must not attach crop: {meta:?}"
            );
        }

        // Configurable crop dimensions and JPEG quality (960/q72 default vs 1280/q82 test override).
        let frame = LiveFrame {
            display: disp,
            width: 2880,
            height: 1800,
            bgra: std::sync::Arc::new(vec![128u8; 2880 * 1800 * 4]),
            fingerprint: 7,
        };
        let (_, w960, h960, _) =
            encode_logical_crop_with_som_jpeg_quality(&frame, win, 960, 72, &[]).unwrap();
        let (_, w1280, h1280, _) =
            encode_logical_crop_with_som_jpeg_quality(&frame, win, 1280, 82, &[]).unwrap();
        assert_eq!(w960.max(h960), 960);
        assert_eq!(w1280.max(h1280), 1280);
    }

    #[test]
    fn local_time_query_matches_system_clock_questions_and_excludes_meetings_or_other_cities() {
        for local_time in [
            "Сколько времени?",
            "Сколько сейчас времени?",
            "Который час?",
            "Подскажи время",
            "Время на маке",
            "What time is it?",
            "What's the time?",
            "Current time",
        ] {
            assert!(
                is_local_time_query(local_time),
                "expected local time match for {local_time:?}"
            );
        }
        for other in [
            "Во сколько встреча сегодня?",
            "Сколько времени до созвона?",
            "Сколько времени в Токио?",
            "Который час в Нью-Йорке?",
            "What time is it in London?",
            "What time is my standup?",
            "Текущее время по UTC",
            "Поставь таймер на 5 минут",
        ] {
            assert!(
                !is_local_time_query(other),
                "must keep normal route for {other:?}"
            );
        }

        // Narrow top-right menu-bar strip OCR maps matched time back to global logical coordinates.
        let strip = LogicalRect::new(1152.0, 0.0, 360.0, 44.0);
        let boxes = vec![
            RawOcrBox {
                text: "Wi-Fi".into(),
                x_left: 0.10,
                y_top: 0.15,
                width: 0.15,
                height: 0.55,
            },
            RawOcrBox {
                text: "Вт 23 дек. 17:40".into(),
                x_left: 0.58,
                y_top: 0.12,
                width: 0.36,
                height: 0.58,
            },
        ];
        let matched = match_clock_ocr_box(&boxes, strip, "17:40", "5:40").expect("clock box");
        // Tightened onto the "17:40" digits at the right side of "Вт 23 дек. 17:40" (1449..1490).
        assert!(matched.x > 1440.0 && matched.y < 10.0 && matched.width >= 32.0 && matched.width <= 60.0);
        assert!(match_clock_ocr_box(&boxes, strip, "18:05", "6:05").is_none());
    }
}
