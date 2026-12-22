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
#[cfg(test)]
const GLIDE_FRAME_MS: u64 = 16;

tokio::task_local! {
    pub static HEADLESS_TURN: bool;
}

#[cfg(test)]
pub fn effective_glide_ms(configured_ms: u64, headless: bool) -> u64 {
    if headless { 0 } else { configured_ms }
}

#[cfg(test)]
fn ease_out_cubic(t: f64) -> f64 {
    1.0 - (1.0 - t.clamp(0.0, 1.0)).powi(3)
}

#[cfg(test)]
pub fn glide_path(from: LogicalPoint, to: LogicalPoint, duration_ms: u64) -> Vec<LogicalPoint> {
    let distance = (to.x - from.x).hypot(to.y - from.y);
    if duration_ms == 0 || distance < 1.0 {
        return Vec::new();
    }
    let frames = duration_ms.div_ceil(GLIDE_FRAME_MS).max(2);
    (1..=frames)
        .map(|i| {
            let k = ease_out_cubic(i as f64 / frames as f64);
            LogicalPoint::new(from.x + (to.x - from.x) * k, from.y + (to.y - from.y) * k)
        })
        .collect()
}

#[cfg(test)]
async fn glide_cursor(
    path: &[LogicalPoint],
    frame: Duration,
    ready: impl Fn() -> Result<()>,
    mut move_to: impl FnMut(LogicalPoint),
) -> Result<()> {
    for point in path {
        ready()?;
        move_to(*point);
        tokio::time::sleep(frame).await;
    }
    ready()
}

// ---------------------------------------------------------------- LastActionJournal

#[derive(Clone, Copy, Debug)]
enum UndoStrategy {
    CommandZ,
}

#[derive(Clone, Debug)]
struct ActionJournalEntry {
    target_pid: i32,
    app_name: String,
    before: ax::FocusedTextEdit,
    after: ax::FocusedTextEdit,
    strategy: UndoStrategy,
    recorded_at: Instant,
}

const UNDO_TTL: Duration = Duration::from_secs(600);
const UNDO_MIN_EDIT_AGE: Duration = Duration::from_millis(400);

fn undo_settle_wait(edit_age: Duration) -> Duration {
    UNDO_MIN_EDIT_AGE.saturating_sub(edit_age)
}

#[derive(Default)]
struct LastActionJournal(Option<ActionJournalEntry>);

impl LastActionJournal {
    fn record_verified_edit(
        &mut self,
        target_pid: i32,
        app_name: &str,
        before: Option<ax::FocusedTextEdit>,
        after: Option<ax::FocusedTextEdit>,
        key: &str,
        pasted: Option<&str>,
    ) -> Result<()> {
        verify_text_effect(before.as_ref(), after.as_ref(), key, pasted)?;
        if let (Some(before), Some(after)) = (before, after) {
            if target_pid > 0 && before.value != after.value {
                self.0 = Some(ActionJournalEntry {
                    target_pid,
                    app_name: app_name.into(),
                    before,
                    after,
                    strategy: UndoStrategy::CommandZ,
                    recorded_at: Instant::now(),
                });
            }
        }
        Ok(())
    }

    fn forget_unundoable_edit(&mut self) {
        self.0 = None;
    }

    fn recent(&mut self, now: Instant) -> Option<&ActionJournalEntry> {
        if self.0.as_ref().is_some_and(|entry| now.duration_since(entry.recorded_at) >= UNDO_TTL) {
            self.0 = None;
        }
        self.0.as_ref()
    }
}

fn action_journal() -> &'static Mutex<LastActionJournal> {
    static JOURNAL: OnceLock<Mutex<LastActionJournal>> = OnceLock::new();
    JOURNAL.get_or_init(|| Mutex::new(LastActionJournal::default()))
}

/// A content-free identity for the last edit used by debug eval telemetry.
#[cfg(all(debug_assertions, target_os = "macos"))]
pub(crate) fn journal_entry_stamp() -> Option<Instant> {
    action_journal()
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .0
        .as_ref()
        .map(|entry| entry.recorded_at)
}

/// Undo the most recent verified text edit, only in its original field.
pub fn undo_last_action() -> Result<String> {
    let mut journal = action_journal().lock().unwrap_or_else(|e| e.into_inner());
    let Some(entry) = journal.recent(Instant::now()) else {
        return Ok("Нечего откатывать.".into());
    };
    let pid = entry.target_pid;
    std::thread::sleep(undo_settle_wait(entry.recorded_at.elapsed()));
    let active_pid = || crate::os::current().frontmost_app().map(|(pid, _)| pid);
    if active_pid() != Some(pid) {
        crate::os::current().activate_pid(pid)?;
        for _ in 0..4 {
            if active_pid() == Some(pid) {
                break;
            }
            std::thread::sleep(Duration::from_millis(4));
        }
    }
    let Some(focused) = ax::focused_text_edit(pid).filter(|field| {
        field.same_editor(&entry.after) && field.value == entry.after.value
    }) else {
        return Ok("Не удалось откатить: поле изменилось или потеряло фокус.".into());
    };
    if active_pid() != Some(pid) {
        return Ok("Не удалось откатить: приложение потеряло фокус.".into());
    }
    match entry.strategy {
        UndoStrategy::CommandZ => ax::post_ansi_hotkey("cmd+z")?,
    }
    for _ in 0..4 {
        if ax::focused_text_edit(pid).is_some_and(|field| {
            field.same_editor(&focused)
                && field.value.trim_end_matches(['\r', '\n'])
                    == entry.before.value.trim_end_matches(['\r', '\n'])
        }) {
            tracing::info!(target_pid = pid, app = %entry.app_name, "Undid last automated edit via ANSI Cmd+Z");
            journal.0 = None;
            return Ok("Откатил последнее действие.".into());
        }
        std::thread::sleep(Duration::from_millis(3));
    }
    Ok("Не удалось подтвердить откат.".into())
}

// ---------------------------------------------------------------- Step schema

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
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
            UiStep::Drag { from, to, .. } => format!("drag({} to {})", from.describe(), to.describe()),
            UiStep::Hover { target } => format!("hover({})", target.describe()),
            UiStep::ScrollAt { delta_x, delta_y, .. } => format!("scroll_at({delta_x},{delta_y})"),
            UiStep::Hotkey { keys } => format!("hotkey({keys})"),
            UiStep::TypeText { text } => {
                format!("type_text(\"{}\")", clip_label(text))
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

/// Nodes named exactly `label`. The index shows long labels cut, with an ellipsis at the end: that
/// form matches by its start, only when nothing has the exact name.
fn label_matches<'a>(label: &str, index: &'a ScreenIndex) -> Vec<&'a ScreenNode> {
    let key = |text: &str| text.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase();
    let wanted = key(label);
    if wanted.is_empty() {
        return Vec::new();
    }
    let exact: Vec<&ScreenNode> = index.nodes.iter().filter(|n| key(&n.text) == wanted).collect();
    let cut = wanted.strip_suffix('…').map(str::trim_end).filter(|start| start.chars().count() >= 20);
    match cut {
        Some(start) if exact.is_empty() => {
            index.nodes.iter().filter(|n| key(&n.text).starts_with(start)).collect()
        }
        _ => exact,
    }
}

/// `true` when some `click_labels` entry names nothing in the index. An ambiguous label is not
/// missing: looking again must never turn it into a guess.
pub fn has_missing_label(input: &serde_json::Value, index: &ScreenIndex) -> bool {
    let found: Vec<usize> = input["click_labels"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|label| label.as_str())
        .map(|label| label_matches(label, index).len())
        .collect();
    found.contains(&0)
}

/// Turns `click_labels: ["1", "2"]` into the `click_nodes` form. Copying a label off the screen is
/// more reliable for the model than looking up its node id. Every label must match exactly one
/// control (or, failing that, exactly one piece of text), so nothing is clicked on a guess.
/// `None` when the call has no `click_labels`.
pub fn resolve_click_labels(
    input: &serde_json::Value,
    index: Option<&ScreenIndex>,
) -> Result<Option<serde_json::Value>> {
    let labels = match input.get("click_labels") {
        None | Some(serde_json::Value::Null) => return Ok(None),
        Some(labels) if labels.as_array().is_some_and(Vec::is_empty) => return Ok(None),
        Some(labels) => labels,
    };
    let has = |field: &str| input[field].as_array().is_some_and(|items| !items.is_empty());
    if has("click_nodes") || has("steps") {
        bail!("Pass only one of click_labels, click_nodes and steps to ui_act");
    }
    let labels: Vec<String> = serde_json::from_value(labels.clone())
        .context("ui_act click_labels must be an array of strings")?;
    let index = index.context("click_labels needs a current [Live ScreenIndex]")?;
    let ids = labels
        .iter()
        .map(|label| {
            let same = label_matches(label, index);
            let controls: Vec<&ScreenNode> = same
                .iter()
                .copied()
                .filter(|n| n.source != crate::tools::screen_index::NodeSource::Ocr)
                .collect();
            match if controls.is_empty() { &same[..] } else { &controls[..] } {
                [only] => Ok(only.id),
                [] => bail!("click_labels \"{label}\" was not found in the active ScreenIndex; use steps with node_id or x/y"),
                many => bail!("click_labels \"{label}\" matches {} controls; use steps with node_id", many.len()),
            }
        })
        .collect::<Result<Vec<usize>>>()?;
    let mut resolved = input.clone();
    if let Some(fields) = resolved.as_object_mut() {
        fields.remove("click_labels");
        fields.insert("click_nodes".into(), json!(ids));
    }
    Ok(Some(resolved))
}

/// Steps of one `ui_act` call from either form: `steps`, or the compact `click_nodes: [id, ...]`.
/// The model is offered `click_labels` only: given ids, it lists them in index order, not in the
/// asked order (live run 23:41, 49% accuracy). `click_nodes` is what labels resolve to.
/// Repeated neighbouring ids collapse into one click. Both forms at once are refused, because the
/// intended order would be a guess.
pub fn steps_from_input(input: &serde_json::Value) -> Result<Vec<UiStep>> {
    let given = |field: &str| {
        input.get(field).filter(|v| !v.is_null() && v.as_array().is_none_or(|items| !items.is_empty()))
    };
    match (given("click_nodes"), given("steps")) {
        (Some(_), Some(_)) => bail!("Pass either click_labels or steps to ui_act, not both"),
        (Some(ids), None) => {
            let mut ids: Vec<usize> = serde_json::from_value(ids.clone())
                .context("ui_act click_nodes must be an array of integer node_id values")?;
            if ids.len() > MAX_SEQUENCE_STEPS {
                bail!("ui_act click_nodes takes at most {MAX_SEQUENCE_STEPS} ids");
            }
            ids.dedup();
            Ok(ids
                .into_iter()
                .map(|id| UiStep::Click {
                    target: StepTarget { node_id: Some(id), ..StepTarget::default() },
                })
                .collect())
        }
        (None, Some(steps)) => {
            serde_json::from_value(steps.clone()).context("Invalid ui_act steps payload")
        }
        (None, None) => bail!("ui_act requires click_labels or steps"),
    }
}

#[derive(Clone, Debug)]
pub struct ResolvedStepPoint {
    pub point: LogicalPoint,
    pub expected_node: Option<ScreenNode>,
    pub raw_image_point: Option<ImagePoint>,
    pub crop_container: Option<LogicalRect>,
}

/// Returns `true` when two consecutive single clicks inside a `ui_act` batch resolve to the same
/// logical screen pixel (within `<= 2.0 pt`) with no mutating action in between.
/// Explicit `double_click` steps are never deduplicated.
pub fn is_duplicate_consecutive_click(
    prev_click: Option<LogicalPoint>,
    next_point: LogicalPoint,
    is_double: bool,
    intervening_mutating_step: bool,
) -> bool {
    if is_double || intervening_mutating_step {
        return false;
    }
    prev_click.is_some_and(|prev| {
        (prev.x - next_point.x).abs() <= 2.0 && (prev.y - next_point.y).abs() <= 2.0
    })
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
                raw_image_point: None,
                crop_container: attached_frame.map(|f| f.container),
            });
        }
        bail!("Set-of-Mark tag [{tag_id}] was not found in the active snapshot");
    }

    if let (Some(id), Some(idx)) = (target.node_id, index) {
        if let Some(node) = idx.node_by_id(id) {
            return Ok(ResolvedStepPoint {
                point: node.rect.center(),
                expected_node: Some(node.clone()),
                raw_image_point: None,
                crop_container: None,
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
                raw_image_point: None,
                crop_container: None,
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
        return Ok(ResolvedStepPoint {
            point,
            expected_node: None,
            raw_image_point: Some(ip),
            crop_container: Some(frame.container),
        });
    }

    if let Some(norm) = target.rect_norm {
        let base = attached_frame.map(|frame| frame.container).or_else(|| {
            index.map(|idx| {
                if idx.window_rect.is_valid() { idx.window_rect } else { idx.display.bounds }
            })
        }).context("No screen context for rect_norm")?;
        let rect = norm.to_logical_in(base);
        if rect.is_valid() {
            return Ok(ResolvedStepPoint {
                point: rect.center(),
                expected_node: None,
                raw_image_point: None,
                crop_container: Some(base),
            });
        }
    }

    if let (Some(x), Some(y)) = (target.x, target.y) {
        if x.is_finite() && y.is_finite() {
            return Ok(ResolvedStepPoint {
                point: LogicalPoint::new(x, y),
                expected_node: None,
                raw_image_point: None,
                crop_container: None,
            });
        }
    }

    if let Some(id) = target.node_id {
        bail!("node_id {id} was not found in the active ScreenIndex");
    }
    if let Some(q) = target.text_query.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        bail!("text_query \"{q}\" was not found in the active ScreenIndex");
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

fn is_messaging_send_label(text: &str) -> bool {
    let low = text.trim().to_lowercase();
    if low.is_empty() {
        return false;
    }
    low == "send"
        || low == "отправить"
        || low == "отправь"
        || low.contains("send message")
        || low.contains("отправить сообщение")
}

fn is_editable_screen_role(role: &str) -> bool {
    let low = role.trim().to_lowercase();
    matches!(
        low.as_str(),
        "input" | "searchfield" | "textarea" | "textfield" | "axtextarea" | "axtextfield" | "axsearchfield" | "axcombobox"
    )
}

pub(crate) fn is_browser(app_name: &str) -> bool {
    matches!(
        app_name.trim().to_lowercase().as_str(),
        "safari" | "google chrome" | "chromium" | "arc" | "brave browser" | "dia" | "microsoft edge" | "firefox"
            | "vivaldi" | "opera" | "orion" | "zen" | "zen browser" | "ego lite"
    )
}

fn is_plain_search_text(text: &str) -> bool {
    let lower = text.trim().to_lowercase();
    let before_path = lower.split([' ', '/', '?', '#']).next().unwrap_or_default();
    let has_scheme = before_path.contains(':');
    let web_address = lower.starts_with("https://") || lower.starts_with("http://");
    !text.contains(['\n', '\r']) && text.chars().count() <= 200 && (!has_scheme || web_address)
}

pub(crate) fn search_entry_steps(
    steps: &[UiStep],
    index: Option<&ScreenIndex>,
    som_tags: &[SomTag],
    attached_frame: Option<&ImageFrameGeometry>,
) -> Vec<usize> {
    let Some(index) = index.filter(|i| !crate::audio::always_on::is_messaging_or_mail_app(&i.app_name))
    else {
        return Vec::new();
    };
    #[derive(Clone, Copy, PartialEq)]
    enum Field {
        Other,
        Search,
        KnownOnceFocused,
    }
    let in_browser = is_browser(&index.app_name);
    let mut field = Field::KnownOnceFocused;
    let mut typed = false;
    let mut search_steps = Vec::new();
    for (at, step) in steps.iter().enumerate() {
        let key = match step {
            UiStep::Hotkey { keys } => keys.trim().to_ascii_lowercase(),
            _ => String::new(),
        };
        let part_of_search = field != Field::Other
            && match step {
                UiStep::TypeText { text } => !text.trim().is_empty() && is_plain_search_text(text),
                UiStep::Hotkey { .. } if key == "cmd+a" => true,
                UiStep::Hotkey { .. } => {
                    field == Field::Search && typed && matches!(key.as_str(), "return" | "enter")
                }
                _ => false,
            };
        if part_of_search {
            typed |= matches!(step, UiStep::TypeText { .. });
            if matches!(key.as_str(), "return" | "enter") {
                field = Field::Other;
            }
            search_steps.push(at);
            continue;
        }
        if matches!(step, UiStep::WaitSettled { .. }) {
            continue;
        }
        typed = false;
        field = match step {
            UiStep::Click { target } => {
                let known_search_field =
                    resolve_step_target_with_frame(target, Some(index), som_tags, attached_frame)
                        .ok()
                        .and_then(|resolved| resolved.expected_node)
                        .is_some_and(|node| node.role == "searchfield");
                if known_search_field { Field::Search } else { Field::KnownOnceFocused }
            }
            UiStep::Hotkey { .. } if in_browser && matches!(key.as_str(), "cmd+l" | "cmd+t") => Field::Search,
            _ => Field::Other,
        };
    }
    search_steps
}

pub(crate) fn steps_shape(
    steps: &[UiStep],
    index: Option<&ScreenIndex>,
    som_tags: &[SomTag],
    attached_frame: Option<&ImageFrameGeometry>,
) -> String {
    let role = |target: &StepTarget| {
        resolve_step_target_with_frame(target, index, som_tags, attached_frame)
            .ok()
            .and_then(|resolved| resolved.expected_node)
            .map_or_else(|| "unknown".to_owned(), |node| node.role)
    };
    let shapes = steps.iter().map(|step| match step {
        UiStep::Click { target } => format!("click {}", role(target)),
        UiStep::DoubleClick { target } => format!("double_click {}", role(target)),
        UiStep::Drag { from, .. } => format!("drag {}", role(from)),
        UiStep::Hover { .. } => "hover".into(),
        UiStep::ScrollAt { .. } => "scroll".into(),
        UiStep::Hotkey { keys } => format!("hotkey {keys}"),
        UiStep::TypeText { .. } => "type_text".into(),
        UiStep::AxMenuInvoke { .. } => "menu".into(),
        UiStep::WaitSettled { .. } => "wait".into(),
    });
    format!("{}: {}", index.map_or("no app", |i| i.app_name.as_str()), shapes.collect::<Vec<_>>().join(" > "))
}

pub(crate) fn classify_beyond_search(
    steps: &[UiStep],
    search_steps: &[usize],
    index: Option<&ScreenIndex>,
    som_tags: &[SomTag],
    attached_frame: Option<&ImageFrameGeometry>,
    user_requested_text_entry: bool,
    user_requested_submit: bool,
) -> Result<ActionClass> {
    let others: Vec<UiStep> = steps
        .iter()
        .enumerate()
        .filter(|(at, _)| !search_steps.contains(at))
        .map(|(_, step)| step.clone())
        .collect();
    if others.is_empty() && !steps.is_empty() && steps.len() <= MAX_SEQUENCE_STEPS {
        return Ok(ActionClass::ReadNavigation);
    }
    let judged = if steps.len() > MAX_SEQUENCE_STEPS { steps } else { &others };
    classify_sequence_safety_with_frame(
        judged,
        index,
        som_tags,
        attached_frame,
        user_requested_text_entry,
        user_requested_submit,
    )
}

pub(crate) const SEARCH_FOCUS_LOST: &str = "The search field does not hold the focus, so nothing was typed or sent there. \
     Look at the screen again; the next typing will ask the user first.";

#[cfg(any(test, target_os = "macos"))]
async fn require_search_focus(needed: bool, is_search_entry: impl FnMut() -> bool) -> Result<()> {
    if needed && !poll_until(TYPING_FOCUS_WAIT_MS, FOCUS_POLL_MS, is_search_entry).await {
        bail!(SEARCH_FOCUS_LOST);
    }
    Ok(())
}

pub fn classify_sequence_safety_with_frame(
    steps: &[UiStep],
    index: Option<&ScreenIndex>,
    som_tags: &[SomTag],
    attached_frame: Option<&ImageFrameGeometry>,
    user_requested_text_entry: bool,
    user_requested_submit: bool,
) -> Result<ActionClass> {
    if steps.is_empty() || steps.len() > MAX_SEQUENCE_STEPS {
        bail!("ui_act requires between 1 and {MAX_SEQUENCE_STEPS} steps");
    }

    let is_messaging = index.is_some_and(|i| ax::is_messaging_app(&i.app_name));
    let win_rect = index.map(|i| i.window_rect).filter(|r| r.is_valid());
    let mut class = ActionClass::ReadNavigation;
    let direct_text_entry = user_requested_text_entry && index.is_some() && !is_messaging;
    let direct_messaging_draft = user_requested_text_entry && index.is_some() && is_messaging;

    let check_messaging_point = |pt: LogicalPoint, is_scroll: bool, allow_composer_focus: bool, expected_node: Option<&ScreenNode>| -> Result<bool> {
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
        let rel_y_frac = rel_y / win.height.max(1.0);
        if is_scroll {
            if rel_x < 0.55 {
                bail!("Blocked scroll_at in messaging app: scroll target must stay in right message pane (x >= 55% of window width)");
            }
            return Ok(true);
        }
        if rel_x >= 0.45 {
            let is_editable_target = expected_node.is_some_and(|n| is_editable_screen_role(&n.role));
            let in_composer_band = rel_y_frac >= 0.72 && rel_x < 0.90;
            if allow_composer_focus && (is_editable_target || in_composer_band) {
                return Ok(true);
            }
            bail!("Blocked click/drag in messaging app message history / composer pane (rel_x={:.0}% >= 45%): zero clicks inside message history or composer are allowed", rel_x * 100.0);
        }
        if rel_x < 0.45 && rel_y < 90.0 {
            return Ok(true); // top-left search bar
        }
        Ok(rel_x < 0.40) // safe left-sidebar chat navigation
    };

    for (step_idx, step) in steps.iter().enumerate() {
        let followed_by_type_text = matches!(steps.get(step_idx + 1), Some(UiStep::TypeText { .. }));
        match step {
            UiStep::WaitSettled { .. } => {}
            UiStep::Hover { target } => {
                let _ = resolve_step_target_with_frame(target, index, som_tags, attached_frame)?;
            }
            UiStep::ScrollAt { target, .. } => {
                let resolved =
                    resolve_step_target_with_frame(target, index, som_tags, attached_frame)?;
                let _ = check_messaging_point(resolved.point, true, false, resolved.expected_node.as_ref())?;
            }
            UiStep::Click { target } | UiStep::DoubleClick { target } => {
                let is_single_click = matches!(step, UiStep::Click { .. });
                let resolved =
                    resolve_step_target_with_frame(target, index, som_tags, attached_frame)?;
                let risky_label = resolved.expected_node.as_ref()
                    .is_some_and(|node| is_destructive_ui_label(&node.text) || (is_messaging && is_messaging_send_label(&node.text)))
                    || target.text_query.as_deref().is_some_and(|q| is_destructive_ui_label(q) || (is_messaging && is_messaging_send_label(q)))
                    || index.is_some_and(|idx| idx.texts_at(resolved.point).any(|text| {
                        is_destructive_ui_label(text) || (is_messaging && is_messaging_send_label(text))
                    }));
                if is_messaging && !user_requested_submit && risky_label && target.text_query.as_deref().is_some_and(is_messaging_send_label) {
                    bail!("Blocked clicking Send in messaging app without an explicit send command");
                }
                let allow_composer_focus = is_single_click
                    && direct_messaging_draft
                    && followed_by_type_text
                    && !risky_label;
                let is_safe_sidebar_or_composer = check_messaging_point(
                    resolved.point,
                    false,
                    allow_composer_focus,
                    resolved.expected_node.as_ref(),
                )?;
                if risky_label || (is_messaging && !is_safe_sidebar_or_composer) || index.is_none() {
                    class = ActionClass::MutatingExternal;
                }
            }
            UiStep::Drag { from, to, .. } => {
                let r_from =
                    resolve_step_target_with_frame(from, index, som_tags, attached_frame)?;
                let r_to = resolve_step_target_with_frame(to, index, som_tags, attached_frame)?;
                let _ = check_messaging_point(r_from.point, false, false, r_from.expected_node.as_ref())?;
                let _ = check_messaging_point(r_to.point, false, false, r_to.expected_node.as_ref())?;
                class = ActionClass::MutatingExternal;
            }
            UiStep::Hotkey { keys } => {
                let _ = ax::parse_ansi_hotkey(keys)?;
                let norm = keys.trim().to_ascii_lowercase();
                if is_messaging && norm == "cmd+k" {
                    bail!("Blocked Cmd+K in messaging app (hyperlink shortcut in Telegram)");
                }
                let is_submit_key = matches!(norm.as_str(), "return" | "enter" | "cmd+return" | "cmd+enter");
                if is_messaging && is_submit_key && !user_requested_submit {
                    bail!("Blocked Return/Enter in messaging app without an explicit send command");
                }
                let safe_read_hotkey = matches!(
                    norm.as_str(),
                    "escape" | "esc" | "cmd+f" | "cmd+c" | "pageup" | "pagedown" | "home" | "end" | "tab"
                );
                let safe_browser_navigation = !is_messaging && matches!(norm.as_str(), "cmd+t" | "cmd+l");
                // Return sends in most apps: only a user who said so (send, enter) skips the card,
                // and messaging apps NEVER skip confirmation for Return/Enter.
                let safe_non_messaging_submit = direct_text_entry
                    && (matches!(norm.as_str(), "cmd+a" | "cmd+v")
                        || (user_requested_submit && is_submit_key));
                if !safe_read_hotkey && !safe_browser_navigation && !safe_non_messaging_submit {
                    class = ActionClass::MutatingExternal;
                }
            }
            UiStep::TypeText { text } => {
                if text.trim().is_empty() {
                    bail!("type_text step cannot be empty");
                }
                if !direct_text_entry && !direct_messaging_draft {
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
    luma_grid(frame, crop_logical, 32, 32)
}

pub(crate) fn luma_grid(frame: &LiveFrame, crop_logical: LogicalRect, cols: u32, rows: u32) -> Vec<u8> {
    let clamped = crop_logical.clamp_to(frame.display.bounds);
    let scale_x = f64::from(frame.width) / frame.display.bounds.width.max(1.0);
    let scale_y = f64::from(frame.height) / frame.display.bounds.height.max(1.0);
    let local = clamped.to_display_local(&frame.display);
    let x0 = (local.x * scale_x).floor().clamp(0.0, f64::from(frame.width.saturating_sub(1))) as u32;
    let y0 = (local.y * scale_y).floor().clamp(0.0, f64::from(frame.height.saturating_sub(1))) as u32;
    let cw = ((local.width * scale_x).ceil() as u32).min(frame.width.saturating_sub(x0)).max(1);
    let ch = ((local.height * scale_y).ceil() as u32).min(frame.height.saturating_sub(y0)).max(1);

    let mut grid = Vec::with_capacity((cols * rows) as usize);
    let stride = (frame.width as usize) * 4;
    for gy in 0..rows {
        let py = y0 + (gy * ch) / rows;
        let row_off = (py as usize) * stride;
        for gx in 0..cols {
            let px = x0 + (gx * cw) / cols;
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
    (changed_cells(a, b) as f64) / (n as f64)
}

pub(crate) fn changed_cells(a: &[u8], b: &[u8]) -> usize {
    a.iter().zip(b.iter()).filter(|(x, y)| x.abs_diff(**y) > 6).count()
}

/// The 64×64 logical-pt neighbourhood of a click.
pub(crate) fn patch_around(pt: LogicalPoint) -> LogicalRect {
    LogicalRect::new(pt.x - 32.0, pt.y - 32.0, 64.0, 64.0)
}

/// Fast FNV-1a hash of a 64×64 logical-pt micro-crop centered on `pt` (used by Local Effect Guard).
pub fn patch_64x64_hash(frame: &LiveFrame, pt: LogicalPoint) -> u64 {
    let crop = patch_around(pt).clamp_to(frame.display.bounds);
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

/// Arrow, Home/End and Page keys, with any modifiers: they move the caret and never edit text.
fn is_caret_navigation(keys: &str) -> bool {
    keys.split('+').next_back().is_some_and(|key| {
        matches!(
            key.trim().to_ascii_lowercase().as_str(),
            "up" | "down" | "left" | "right" | "uparrow" | "downarrow" | "leftarrow" | "rightarrow"
                | "home" | "end" | "pageup" | "pagedown"
        )
    })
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

/// Runs fast in-memory `SCScreenshotManager` polls with short early-exit intervals until
/// consecutive frames have `< 0.8%` changed cells on a 32×32 luma grid.
pub async fn wait_ui_settled(win_rect: LogicalRect, timeout_ms: u64) -> (bool, u64) {
    let started = Instant::now();
    let deadline = started + Duration::from_millis(timeout_ms.clamp(60, 2000));
    let mut prev_grid: Option<Vec<u8>> = live_capture::frame_ring()
        .fresh_frame(started)
        .filter(|(_, age_ms)| *age_ms <= 40)
        .map(|(frame, _)| luma_grid_32x32(&frame, win_rect));
    let mut polls = usize::from(prev_grid.is_some());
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
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            break;
        }
        tokio::time::sleep(remaining.min(Duration::from_millis(20))).await;
    }
    (false, started.elapsed().as_millis() as u64)
}

/// Runs a cursor-preserving synthetic click at `(pt.x, pt.y)` (saves the user's real pointer,
/// posts tagged CoreGraphics mouse events, and immediately restores the user's cursor).
#[cfg(target_os = "macos")]
fn post_tagged_click(pt: LogicalPoint, double_click: bool) -> Result<()> {
    crate::os::live_capture::frame_ring().invalidate_at(Instant::now());
    ax::macos_impl::post_tagged_click_preserving_cursor(pt.x, pt.y, double_click)
}

#[cfg(target_os = "macos")]
fn post_tagged_drag(from: LogicalPoint, to: LogicalPoint, duration_ms: u64) -> Result<()> {
    crate::os::live_capture::frame_ring().invalidate_at(Instant::now());
    ax::macos_impl::post_tagged_drag_preserving_cursor((from.x, from.y), (to.x, to.y), duration_ms)
}

// ---------------------------------------------------------------- Execution Engine

#[derive(Debug)]
pub struct UiActBlocked {
    reason: String,
    dropped_reason: &'static str,
    completed_steps: usize,
    /// Labels of the steps that ran, as in the success summary.
    completed: Vec<String>,
    /// Label of the step that may or may not have taken effect.
    unconfirmed: Option<String>,
    unconfirmed_step: Option<serde_json::Value>,
    unexecuted_steps: Vec<serde_json::Value>,
}

impl UiActBlocked {
    pub fn before(input: &serde_json::Value, reason: impl Into<String>) -> Self {
        Self {
            reason: reason.into(),
            dropped_reason: "precheck",
            completed_steps: 0,
            completed: Vec::new(),
            unconfirmed: None,
            unconfirmed_step: None,
            unexecuted_steps: [("click_labels", "text_query"), ("click_nodes", "node_id")]
                .iter()
                .find_map(|(field, target)| {
                    let items = input[*field].as_array().filter(|items| !items.is_empty())?;
                    Some(items.iter().map(|v| json!({"op": "click", "target": {*target: v}})).collect())
                })
                .unwrap_or_else(|| input["steps"].as_array().cloned().unwrap_or_default()),
        }
    }

    pub(crate) fn during(steps: &[UiStep], completed_steps: usize, attempted: bool, reason: String) -> Self {
        let remaining = &steps[completed_steps..];
        Self {
            reason,
            dropped_reason: "step_error",
            completed_steps,
            completed: Vec::new(),
            unconfirmed: attempted.then(|| remaining[0].short_label()),
            unconfirmed_step: attempted.then(|| json!(remaining[0])),
            unexecuted_steps: remaining[usize::from(attempted)..].iter().map(|step| json!(step)).collect(),
        }
    }

    /// Names the steps by what was on the screen: node ids mean nothing once the index is replaced.
    pub(crate) fn labelled(mut self, completed: Vec<String>, unconfirmed: Option<String>) -> Self {
        self.completed = completed;
        self.unconfirmed = unconfirmed.or(self.unconfirmed);
        self
    }

    /// Adds the steps that ran before a pause to the report of the resumed rest.
    pub(crate) fn add_earlier_steps(&mut self, earlier: Vec<String>) {
        self.completed_steps += earlier.len();
        self.completed.splice(0..0, earlier);
    }

    fn dropped(mut self, reason: &'static str) -> Self {
        self.dropped_reason = reason;
        self
    }

    pub fn payload(&self) -> serde_json::Value {
        json!({
            "ok": false,
            "blocked": true,
            "reason": self.reason,
            "dropped_reason": self.dropped_reason,
            "completed_steps": self.completed_steps,
            "completed": self.completed,
            "unconfirmed": self.unconfirmed,
            "unconfirmed_step": self.unconfirmed_step,
            "unexecuted_steps": self.unexecuted_steps,
        })
    }
}

impl std::fmt::Display for UiActBlocked {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.reason)
    }
}

impl std::error::Error for UiActBlocked {}

pub struct SequenceRunOutcome {
    pub output: Result<Output, UiActBlocked>,
    pub paused_by_speech: bool,
    pub paused_by_pointer: bool,
    pub target_pid: i32,
    pub settle_ms: u64,
    /// Where the last click landed, so the post-action wait can watch that spot repaint.
    pub last_click: Option<LogicalPoint>,
}

impl SequenceRunOutcome {
    /// The model and the loop digest read only the last result, so a resumed batch has to name the
    /// steps that ran before the pause as well.
    pub(crate) fn add_earlier_steps(&mut self, earlier: Vec<String>) {
        if earlier.is_empty() {
            return;
        }
        match &mut self.output {
            Ok(output) => {
                if let Some(text) = output.content[0]["text"].as_str() {
                    output.content[0]["text"] =
                        json!(text.replacen("ms): ", &format!("ms): {} -> ", earlier.join(" -> ")), 1));
                }
            }
            Err(blocked) => blocked.add_earlier_steps(earlier),
        }
    }
}

/// Keeps both ends, where names that look alike usually differ ("Invoice 1001", "Invoice 1002").
/// ` -> ` separates steps in the summary, so it must not appear inside a label.
fn clip_label(text: &str) -> String {
    let text = text.replace(" -> ", " > ");
    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= 60 {
        return text;
    }
    let (head, tail) = (&chars[..40], &chars[chars.len() - 19..]);
    head.iter().chain(['…'].iter()).chain(tail).collect()
}

/// A step by what was on the screen: the label outlives the node id, which the next index retires.
pub(crate) fn step_label(step: &UiStep, index: Option<&ScreenIndex>) -> String {
    let name = |target: &StepTarget| match target.node_id.and_then(|id| index?.node_by_id(id)) {
        Some(node) => format!("{} \"{}\"", target.describe(), clip_label(&node.text)),
        None => target.describe(),
    };
    match step {
        UiStep::Click { target } => format!("click({})", name(target)),
        UiStep::DoubleClick { target } => format!("double_click({})", name(target)),
        UiStep::Hover { target } => format!("hover({})", name(target)),
        UiStep::Drag { from, to, .. } => format!("drag({} to {})", name(from), name(to)),
        _ => step.short_label(),
    }
}

/// `true` when this `ui_act` call clicks something but the index has no visible text yet. An AX name
/// is no proof of what a control shows: `<button aria-label="Confirm">Delete</button>`. Also when a
/// step names its target by `text_query`: that can be plain text, which only the pixels have.
pub fn needs_screen_text(input: &serde_json::Value, index: &ScreenIndex) -> bool {
    if index.has_ocr_text() {
        return false;
    }
    let Ok(by_label) = resolve_click_labels(input, Some(index)) else { return true };
    steps_from_input(by_label.as_ref().unwrap_or(input)).is_ok_and(|steps| {
        let by_text = |target: &StepTarget| target.text_query.as_deref().is_some_and(|q| !q.trim().is_empty());
        steps.iter().any(|step| match step {
            UiStep::Click { .. } | UiStep::DoubleClick { .. } => true,
            UiStep::Hover { target } | UiStep::ScrollAt { target, .. } => by_text(target),
            UiStep::Drag { from, to, .. } => by_text(from) || by_text(to),
            _ => false,
        })
    })
}

/// Destructive texts visible where a step clicks and missing from that step's own label, for the
/// approval card.
pub(crate) fn risky_texts(
    steps: &[UiStep],
    index: Option<&ScreenIndex>,
    som_tags: &[SomTag],
    attached_frame: Option<&ImageFrameGeometry>,
) -> Vec<String> {
    let mut found: Vec<String> = Vec::new();
    for step in steps {
        let (UiStep::Click { target } | UiStep::DoubleClick { target }, Some(idx)) = (step, index) else {
            continue;
        };
        let Ok(at) = resolve_step_target_with_frame(target, index, som_tags, attached_frame) else { continue };
        for text in idx.texts_at(at.point).filter(|text| is_destructive_ui_label(text)) {
            let text = clip_label(text);
            if !found.contains(&text) && !step_label(step, index).contains(&text) {
                found.push(text);
            }
        }
    }
    found
}

pub fn pauses_turn(reason: Option<crate::os::pointer_guard::AbortReason>) -> bool {
    reason == Some(crate::os::pointer_guard::AbortReason::UserPointerTakeover)
}

/// Why a batch stopped early, for the `ui_act blocked` log and the tool result.
fn batch_drop_reason(
    cancelled: bool,
    pointer: Option<crate::os::pointer_guard::AbortReason>,
    app_changed: bool,
    speech: bool,
) -> &'static str {
    use crate::os::pointer_guard::AbortReason;
    match pointer {
        _ if cancelled => "cancelled",
        Some(AbortReason::UserPointerTakeover) => "user_pointer",
        Some(AbortReason::DoubleEscape) => "double_escape",
        None if app_changed => "window_changed",
        None if speech => "user_speech",
        None => "step_error",
    }
}

/// Synthetic input a stopped batch must let go of, so no key or button stays held.
#[derive(Debug, Default, PartialEq, Eq)]
struct HeldInput {
    modifiers: bool,
    left_button: bool,
}

fn held_input_after_block(steps: &[UiStep], failed_idx: usize, attempted: bool) -> HeldInput {
    let dispatched = &steps[..failed_idx + usize::from(attempted)];
    HeldInput {
        modifiers: dispatched.iter().any(|step| matches!(step, UiStep::Hotkey { .. } | UiStep::TypeText { .. })),
        left_button: attempted && matches!(steps[failed_idx], UiStep::Drag { .. }),
    }
}

#[cfg(target_os = "macos")]
fn release_held_input(held: &HeldInput) {
    use enigo::{Button, Direction, Key, Keyboard, Mouse};
    if *held == HeldInput::default() {
        return;
    }
    let (modifiers, left_button) = (held.modifiers, held.left_button);
    let _ = crate::os::desktop::with_input(move |input| {
        if left_button {
            let _ = input.0.button(Button::Left, Direction::Release);
        }
        if modifiers {
            for key in [Key::Meta, Key::Shift, Key::Alt, Key::Control] {
                let _ = input.0.key(key, Direction::Release);
            }
        }
        Ok(())
    });
}

/// What has keyboard focus before `type_text` pastes.
#[derive(Clone, Debug, PartialEq, Eq)]
enum TypingFocus {
    Editable,
    /// Accessibility names a control that cannot take text (a list row, a button, the window).
    NotEditable(String),
    /// No usable Accessibility answer (canvas, some Electron views): the screen check decides.
    Unknown,
}

const TYPING_FOCUS_WAIT_MS: u64 = 300;

fn is_non_text_role(role: &str) -> bool {
    matches!(
        role,
        "AXTable" | "AXOutline" | "AXList" | "AXRow" | "AXCell" | "AXButton" | "AXWindow"
            | "AXStaticText" | "AXImage" | "AXCheckBox" | "AXRadioButton" | "AXMenuItem"
            | "AXPopUpButton" | "AXToolbar" | "AXSplitGroup" | "AXApplication"
    )
}

/// An app that was just activated (or a click that is still moving focus) can report the old
/// focus for a moment; wait briefly for an editable field before refusing to type.
#[cfg(any(test, target_os = "macos"))]
async fn wait_for_typing_focus(
    mut read: impl FnMut() -> TypingFocus,
    timeout_ms: u64,
    check_ready: impl Fn() -> Result<()>,
) -> Result<TypingFocus> {
    let deadline = Instant::now() + Duration::from_millis(timeout_ms);
    loop {
        check_ready()?;
        let focus = read();
        if !matches!(focus, TypingFocus::NotEditable(_)) || Instant::now() >= deadline {
            return Ok(focus);
        }
        tokio::time::sleep(Duration::from_millis(30)).await;
    }
}

/// Polls `ready` every `interval_ms` and returns `true` as soon as it holds, or `false` once
/// `cap_ms` passed: a fixed settle sleep becomes a ceiling instead of a constant cost.
#[cfg(any(test, target_os = "macos"))]
async fn poll_until(cap_ms: u64, interval_ms: u64, mut ready: impl FnMut() -> bool) -> bool {
    let deadline = Instant::now() + Duration::from_millis(cap_ms);
    loop {
        if ready() {
            return true;
        }
        let now = Instant::now();
        if now >= deadline {
            return false;
        }
        tokio::time::sleep(Duration::from_millis(interval_ms).min(deadline - now)).await;
    }
}

#[cfg(target_os = "macos")]
fn typing_focus(pid: i32) -> TypingFocus {
    if ax::focused_text_edit(pid).is_some() {
        return TypingFocus::Editable;
    }
    match crate::os::current().focused_element_for_pid(pid) {
        Some(field) if is_non_text_role(&field.role) => TypingFocus::NotEditable(field.role),
        _ => TypingFocus::Unknown,
    }
}

#[cfg(target_os = "macos")]
fn observed_edit_key(keys: &str) -> Option<&'static str> {
    let spec = ax::parse_ansi_hotkey(keys).ok()?;
    if matches!(spec.keycode, 0x33 | 0x75) {
        return Some("delete");
    }
    ["cmd+a", "cmd+v", "cmd+x", "cmd+z"].into_iter()
        .find(|key| ax::parse_ansi_hotkey(key).is_ok_and(|candidate| candidate == spec))
}

fn verify_text_effect(
    before: Option<&ax::FocusedTextEdit>,
    after: Option<&ax::FocusedTextEdit>,
    key: &str,
    pasted: Option<&str>,
) -> Result<()> {
    let (Some(before), Some(after)) = (before, after) else {
        bail!("The focused edit could not be verified in Accessibility.");
    };
    if !before.same_editor(after) {
        bail!("The focused field changed during the edit.");
    }
    let effect_confirmed = if key == "cmd+a" {
        after.has_full_selection()
    } else {
        before.value != after.value && pasted.is_none_or(|text| after.value.contains(text))
    };
    if !effect_confirmed {
        bail!("The field showed no expected effect from {key}. The input may have been blocked.");
    }
    Ok(())
}

#[cfg(any(test, target_os = "macos"))]
async fn wait_for_text_effect(
    before: Option<&ax::FocusedTextEdit>,
    key: &str,
    pasted: Option<&str>,
    mut read_focused: impl FnMut() -> Option<ax::FocusedTextEdit>,
    check_ready: impl Fn() -> Result<()>,
) -> Result<Option<ax::FocusedTextEdit>> {
    // The Chromium renderer and its AX tree can update after the key event returns.
    let deadline = Instant::now() + Duration::from_millis(AX_TEXT_EFFECT_WAIT_MS);
    loop {
        check_ready()?;
        let after = read_focused();
        match verify_text_effect(before, after.as_ref(), key, pasted) {
            Ok(()) => return Ok(after),
            Err(error) if Instant::now() >= deadline => return Err(error),
            Err(_) => tokio::time::sleep(Duration::from_millis(15)).await,
        }
    }
}

const CLICK_TO_TYPE_SETTLE_MS: u64 = 70;
const AX_TEXT_EFFECT_WAIT_MS: u64 = 350;
const TYPED_POLL_MS: u64 = 25;
const FOCUS_POLL_MS: u64 = 20;
const HOTKEY_EFFECT_WAIT_MS: u64 = 90;
/// AX gets this long to confirm a paste before pixels may: an AX-confirmed edit is journaled for
/// undo, a screen-confirmed one is not.
// ponytail: an editor whose AX lags pixels by more than this loses its undo journal entry.
const SCREEN_AFTER_AX_GRACE_MS: u64 = 80;
const TYPED_TEXT_SAMPLE_PT: f64 = 2.0;
const TYPED_TEXT_MIN_CHANGED_SAMPLES: usize = 24;
const TYPED_TEXT_INPUT_MAX_HEIGHT: f64 = 240.0;
const TYPED_TEXT_BAND_HALF_HEIGHT: f64 = 40.0;
const TYPED_TEXT_WAIT_MS: u64 = 500;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TypedVia {
    Accessibility,
    Screen,
}

fn pre_type_gate(focused_is_secure: bool) -> Result<()> {
    if focused_is_secure {
        bail!("{}", crate::privacy::Block::SecureField.message());
    }
    Ok(())
}

fn typed_text_observed(
    text: &str,
    value_before: Option<&str>,
    value_after: Option<&str>,
    changed_samples: usize,
) -> Option<TypedVia> {
    let wanted = text.trim();
    let value_shows_new_text = value_after.is_some_and(|after| {
        !wanted.is_empty() && after.contains(wanted) && value_before != Some(after)
    });
    if value_shows_new_text {
        Some(TypedVia::Accessibility)
    } else if changed_samples >= TYPED_TEXT_MIN_CHANGED_SAMPLES {
        Some(TypedVia::Screen)
    } else {
        None
    }
}

#[cfg(any(test, target_os = "macos"))]
async fn wait_for_typed_text(
    text: &str,
    value_before: Option<&str>,
    mut observe: impl FnMut() -> (Option<String>, usize),
    check_ready: impl Fn() -> Result<()>,
) -> Result<TypedVia> {
    let deadline = Instant::now() + Duration::from_millis(TYPED_TEXT_WAIT_MS);
    loop {
        check_ready()?;
        let (value_after, changed_samples) = observe();
        if let Some(via) = typed_text_observed(text, value_before, value_after.as_deref(), changed_samples) {
            return Ok(via);
        }
        if Instant::now() >= deadline {
            bail!(
                "The text was pasted, but neither Accessibility nor the screen shows it in the field. \
                 Capture the window again before retyping, so the text is not entered twice."
            );
        }
        tokio::time::sleep(Duration::from_millis(TYPED_POLL_MS)).await;
    }
}

/// Confirms a paste: Accessibility first, then a visible change in the input area for editors
/// whose `AXValue` lags or never updates (Notes, SwiftUI and web editors), so a paste that did
/// land is not reported as blocked and does not escalate the turn.
#[cfg(any(test, target_os = "macos"))]
async fn wait_for_typed_effect(
    before: Option<&ax::FocusedTextEdit>,
    text: &str,
    value_before: Option<&str>,
    mut read_focused: impl FnMut() -> Option<ax::FocusedTextEdit>,
    observe: impl FnMut() -> (Option<String>, usize),
    check_ready: impl Fn() -> Result<()>,
) -> Result<(TypedVia, Option<ax::FocusedTextEdit>)> {
    let Some(before) = before else {
        return wait_for_typed_text(text, value_before, observe, check_ready).await.map(|via| (via, None));
    };
    // One loop for both checks, so an editor with a stale AXValue (Notes) is confirmed by pixels
    // within a few polls instead of after the whole AX wait.
    let mut observe = observe;
    let started = Instant::now();
    let deadline = started + Duration::from_millis(AX_TEXT_EFFECT_WAIT_MS + TYPED_TEXT_WAIT_MS);
    loop {
        check_ready()?;
        let after = read_focused();
        let ax_error = match verify_text_effect(Some(before), after.as_ref(), "type_text", Some(text)) {
            Ok(()) => return Ok((TypedVia::Accessibility, after)),
            Err(error) => error,
        };
        // Focus moved to another field: pixels prove nothing.
        let same_editor = after.as_ref().is_none_or(|after| before.same_editor(after));
        if same_editor && started.elapsed() >= Duration::from_millis(SCREEN_AFTER_AX_GRACE_MS) {
            let (value_after, changed) = observe();
            if let Some(via) = typed_text_observed(text, value_before, value_after.as_deref(), changed) {
                return Ok((via, None));
            }
        }
        if Instant::now() >= deadline {
            return Err(ax_error);
        }
        tokio::time::sleep(Duration::from_millis(TYPED_POLL_MS)).await;
    }
}

#[cfg(any(test, target_os = "macos"))]
fn typed_text_crop(focused_rect: Option<LogicalRect>, anchor: LogicalPoint, win_rect: LogicalRect) -> LogicalRect {
    let field = focused_rect.filter(|rect| rect.width >= 40.0);
    if let Some(rect) = field.filter(|rect| rect.height > TYPED_TEXT_INPUT_MAX_HEIGHT) {
        // A tall editor (a Notes body) puts the caret anywhere in it, not next to the click.
        // ponytail: an animated region inside the editor would also count as a change.
        let (x, y) = (rect.x.max(win_rect.x), rect.y.max(win_rect.y));
        let clipped = LogicalRect::new(x, y, rect.right().min(win_rect.right()) - x, rect.bottom().min(win_rect.bottom()) - y);
        if clipped.is_valid() {
            return clipped;
        }
    }
    field
        .filter(|rect| rect.height <= TYPED_TEXT_INPUT_MAX_HEIGHT)
        .unwrap_or_else(|| {
            LogicalRect::new(
                win_rect.x,
                anchor.y - TYPED_TEXT_BAND_HALF_HEIGHT,
                win_rect.width,
                TYPED_TEXT_BAND_HALF_HEIGHT * 2.0,
            )
        })
}

#[cfg(target_os = "macos")]
fn typed_text_grid(crop: LogicalRect) -> Option<Vec<u8>> {
    let frame = live_capture::capture_active_display_once().ok()?;
    let cols = (crop.width / TYPED_TEXT_SAMPLE_PT).ceil().clamp(1.0, 1024.0) as u32;
    let rows = (crop.height / TYPED_TEXT_SAMPLE_PT).ceil().clamp(1.0, 256.0) as u32;
    Some(luma_grid(&frame, crop, cols, rows))
}

#[cfg(target_os = "macos")]
fn focused_value(pid: i32) -> Option<String> {
    crate::os::current().focused_element_for_pid(pid).and_then(|field| field.value)
}

#[cfg(any(test, target_os = "macos"))]
fn typed_text_summary(typed_via: &[TypedVia]) -> &'static str {
    if typed_via.contains(&TypedVia::Screen) {
        " The field does not expose its text to Accessibility, so typed text was confirmed by a visible change in the input area."
    } else if typed_via.is_empty() {
        ""
    } else {
        " Typed text was verified in the focused field via Accessibility."
    }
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
    unasked_search_steps_from_end: &[usize],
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
            unasked_search_steps_from_end,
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
        let direct_focused_draft_only = !steps.is_empty()
            && steps.iter().all(|step| match step {
                UiStep::TypeText { .. } => true,
                UiStep::Hotkey { keys } => matches!(keys.trim().to_ascii_lowercase().as_str(), "escape" | "esc"),
                _ => false,
            });
        if index.is_none()
            && !direct_focused_draft_only
            && frontmost.as_ref().is_some_and(|(_, app)| ax::is_messaging_app(app))
        {
            return Err(UiActBlocked::during(
                &steps, 0, false, "Capture the messaging window before using ui_act.".into(),
            ).into());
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
            .or_else(|| frontmost.as_ref().map(|(_, name)| name.clone()))
            .unwrap_or_else(|| "Desktop".into());

        let messaging = ax::is_messaging_app(&target_app);
        let in_browser = is_browser(&target_app);
        let pointer_guard = crate::os::pointer_guard::PointerGuardHandle::acquire(true);
        let mut completed_log: Vec<String> = Vec::with_capacity(total_steps);
        let mut total_settle_ms: u64 = 0;
        let mut last_click: Option<LogicalPoint> = None;
        let mut mutated_since_last_click = false;
        let mut typed_via: Vec<TypedVia> = Vec::new();
        let mut step_ms: Vec<u64> = Vec::with_capacity(total_steps);

        let speech_frozen = || speech_freeze_flag.is_some_and(|f| f.load(Ordering::Acquire));
        let check_ready = || -> Result<()> {
            if cancel.load(Ordering::SeqCst) {
                bail!("Turn stopped");
            }
            pointer_guard.check()?;
            if crate::os::current().frontmost_app().map(|(pid, _)| pid) != Some(target_pid) {
                bail!("The active app changed after capture. Capture it again before using ui_act.");
            }
            crate::privacy::guard_frontmost()?;
            if speech_frozen() {
                bail!("User speech paused ui_act.");
            }
            Ok(())
        };

        let _ = action_class;
        for (step_idx, step) in steps.iter().enumerate() {
            let mut attempted = false;
            let step_started = Instant::now();
            let step_result: Result<()> = async {
                check_ready()?;

                let next_is_type_text = matches!(steps.get(step_idx + 1), Some(UiStep::TypeText { .. }));
                let label = step_label(step, index.as_ref());
                let unasked_search = unasked_search_steps_from_end.contains(&(total_steps - step_idx));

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
                                    bail!(
                                        "Target shifted at ({:.0},{:.0}): expected “{}”, found “{observed_label}”.",
                                        pt.x, pt.y, expected_clone.text
                                    );
                                }
                            }
                        }

                        // 1b. Deterministic dedup guard: never click the exact same logical pixel
                        //     twice in a row without an intervening mutating step (unless double_click).
                        if is_duplicate_consecutive_click(
                            last_click,
                            resolved.point,
                            is_double,
                            mutated_since_last_click,
                        ) {
                            tracing::info!(
                                step = step_idx + 1,
                                op = "click",
                                target = %target.describe(),
                                screen_x = resolved.point.x.round() as i32,
                                screen_y = resolved.point.y.round() as i32,
                                raw_img_x = resolved.raw_image_point.map(|p| p.x.round() as i32),
                                raw_img_y = resolved.raw_image_point.map(|p| p.y.round() as i32),
                                dispatch = "dedup_skipped",
                                "ui_act step"
                            );
                            completed_log.push(format!("click_dedup_skipped({})", target.describe()));
                            return Ok(());
                        }

                        // 2. Non-blocking virtual agent cursor (glides asynchronously with pulse;
                        //    zero reticle dwell pause so fast_path and ui_act stay instant).
                        if let Some(app_h) = app {
                            let _ = overlay::show_cursor(app_h, resolved.point, true);
                        }

                        let pt = resolved.point;
                        check_ready()?;
                        attempted = true;
                        let dispatch = tokio::task::spawn_blocking(move || -> Result<&'static str> {
                            // Priority 1: Zero physical mouse movement via Accessibility
                            // (AXPress for buttons/links/tabs; AXFocused for editable fields).
                            if !is_double {
                                if ax::ax_press_at_point(pt.x, pt.y) {
                                    return Ok("ax_press");
                                }
                                if ax::ax_focus_editable_at_point(pt.x, pt.y) {
                                    return Ok("ax_focus");
                                }
                            }
                            // Priority 2: Fallback synthetic click + instant physical cursor restore.
                            post_tagged_click(pt, is_double)?;
                            Ok(if is_double { "cg_double_click" } else { "cg_click" })
                        })
                        .await??;
                        tracing::info!(
                            step = step_idx + 1,
                            op = if is_double { "double_click" } else { "click" },
                            target = %target.describe(),
                            screen_x = pt.x.round() as i32,
                            screen_y = pt.y.round() as i32,
                            raw_img_x = resolved.raw_image_point.map(|p| p.x.round() as i32),
                            raw_img_y = resolved.raw_image_point.map(|p| p.y.round() as i32),
                            crop_x = resolved.crop_container.map(|c| c.x.round() as i32),
                            crop_y = resolved.crop_container.map(|c| c.y.round() as i32),
                            crop_w = resolved.crop_container.map(|c| c.width.round() as i32),
                            crop_h = resolved.crop_container.map(|c| c.height.round() as i32),
                            dispatch,
                            "ui_act step"
                        );
                        last_click = Some(pt);
                        mutated_since_last_click = is_double;
                        if next_is_type_text {
                            // Done once the clicked field holds the focus; the old fixed settle is the cap.
                            poll_until(CLICK_TO_TYPE_SETTLE_MS, FOCUS_POLL_MS, || {
                                ax::focused_text_edit(target_pid)
                                    .is_some_and(|edit| LogicalRect::from(edit.rect).contains_point(pt))
                            }).await;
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
                            let _ = overlay::show_cursor(app_h, r_from.point, true);
                        }
                        let dur = duration_ms.unwrap_or(280);
                        let pf = r_from.point;
                        let pt = r_to.point;
                        check_ready()?;
                        attempted = true;
                        if let Some(app_h) = app {
                            let _ = overlay::show_cursor(app_h, pt, false);
                        }
                        tokio::task::spawn_blocking(move || post_tagged_drag(pf, pt, dur)).await??;
                        tracing::info!(
                            step = step_idx + 1,
                            op = "drag",
                            from_x = pf.x.round() as i32,
                            from_y = pf.y.round() as i32,
                            screen_x = pt.x.round() as i32,
                            screen_y = pt.y.round() as i32,
                            "ui_act step"
                        );
                        mutated_since_last_click = true;
                        completed_log.push(label);
                    }

                    UiStep::Hover { target } => {
                        let resolved = resolve_step_target_with_frame(
                            target,
                            index.as_ref(),
                            &som_tags,
                            attached_frame.as_ref(),
                        )?;
                        check_ready()?;
                        attempted = true;
                        if let Some(app_h) = app {
                            let _ = overlay::show_cursor(app_h, resolved.point, false);
                        }
                        tracing::info!(
                            step = step_idx + 1,
                            op = "hover",
                            target = %target.describe(),
                            screen_x = resolved.point.x.round() as i32,
                            screen_y = resolved.point.y.round() as i32,
                            raw_img_x = resolved.raw_image_point.map(|p| p.x.round() as i32),
                            raw_img_y = resolved.raw_image_point.map(|p| p.y.round() as i32),
                            "ui_act step"
                        );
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
                        if let Some(app_h) = app {
                            let _ = overlay::show_cursor(app_h, resolved.point, false);
                        }
                        let coords = (
                            resolved.point.x.round() as i32,
                            resolved.point.y.round() as i32,
                        );
                        let dx = *delta_x;
                        let dy = *delta_y;
                        check_ready()?;
                        attempted = true;
                        tokio::task::spawn_blocking(move || -> Result<()> {
                            ax::macos_impl::post_tagged_scroll_preserving_cursor(target_pid, coords, dx, dy)
                        })
                        .await??;
                        tracing::info!(
                            step = step_idx + 1,
                            op = "scroll_at",
                            target = %target.describe(),
                            screen_x = coords.0,
                            screen_y = coords.1,
                            delta_x = dx,
                            delta_y = dy,
                            "ui_act step"
                        );
                        mutated_since_last_click = true;
                        completed_log.push(label);
                    }

                    UiStep::Hotkey { keys } => {
                        // A caret move inside a focused text field is often a visual no-op (already
                        // at the end), so it cannot be judged by a screen diff (live run 18:05:14).
                        let caret_move = is_caret_navigation(keys)
                            && ax::focused_text_edit(target_pid).is_some();
                        let before_probe = if next_is_type_text && !caret_move {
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
                        let edit_key = observed_edit_key(keys);
                        let before_edit = edit_key.and_then(|_| ax::focused_text_edit(target_pid));
                        if edit_key.is_some() && before_edit.is_none() {
                            bail!("The edit shortcut requires a verifiable focused text field.");
                        }
                        require_search_focus(unasked_search, || ax::focus_is_search_entry(target_pid, in_browser)).await?;
                        check_ready()?;
                        attempted = true;
                        let keys_to_post = keys.clone();
                        tokio::task::spawn_blocking(move || ax::post_ansi_hotkey(&keys_to_post)).await??;
                        if let Some(combo) = edit_key {
                            let after = wait_for_text_effect(
                                before_edit.as_ref(), combo, None,
                                || ax::focused_text_edit(target_pid), check_ready,
                            ).await?;
                            if combo != "cmd+z" {
                                action_journal().lock().unwrap_or_else(|e| e.into_inner())
                                    .record_verified_edit(target_pid, &target_app, before_edit, after, combo, None)?;
                            }
                        }
                        if let Some(before) = before_probe {
                            // Probe every 30 ms and stop at the first change; 90 ms stays the ceiling.
                            let center = win_rect.center();
                            let started = Instant::now();
                            let mut probed = false;
                            let effect = loop {
                                tokio::time::sleep(Duration::from_millis(30)).await;
                                if let Some(after) = tokio::task::spawn_blocking(move || {
                                    capture_effect_probe(target_pid, win_rect, center)
                                }).await.ok().flatten() {
                                    probed = true;
                                    if detect_local_effect(&before, &after) {
                                        break true;
                                    }
                                }
                                if started.elapsed() >= Duration::from_millis(HOTKEY_EFFECT_WAIT_MS) {
                                    break false;
                                }
                            };
                            if probed && !effect {
                                bail!("The shortcut produced no detectable focus or UI change before typing.");
                            }
                        }
                        mutated_since_last_click = true;
                        completed_log.push(label);
                    }

                    UiStep::TypeText { text } => {
                        let t_focus = Instant::now();
                        let after_click = step_idx > 0 && matches!(
                            steps[step_idx - 1], UiStep::Click { .. } | UiStep::DoubleClick { .. }
                        );
                        if let TypingFocus::NotEditable(role) = wait_for_typing_focus(
                            || typing_focus(target_pid), TYPING_FOCUS_WAIT_MS, &check_ready,
                        ).await? {
                            bail!(
                                "No editable field has focus in {target_app} (focus is on {role}), so nothing was typed. \
                                 Click the text field first: send click -> type_text in one ui_act."
                            );
                        }
                        pre_type_gate(ax::focused_is_secure(target_pid))?;
                        let before = ax::focused_text_edit(target_pid);
                        let focused_rect = before.as_ref().map(|edit| LogicalRect::from(edit.rect)).or_else(|| {
                            crate::os::current()
                                .focused_element_for_pid(target_pid)
                                .and_then(|field| field.rect)
                                .map(LogicalRect::from)
                        });
                        if let Some(app_h) = app {
                            let cursor_pt = last_click
                                .filter(|_| after_click)
                                .or_else(|| focused_rect.map(LogicalRect::center))
                                .unwrap_or_else(|| win_rect.center());
                            let _ = overlay::show_cursor(app_h, cursor_pt, false);
                        }
                        let anchor = last_click
                            .filter(|_| after_click)
                            .or_else(|| ax::macos_impl::current_cg_cursor_location()
                                .map(|(x, y)| LogicalPoint::new(f64::from(x), f64::from(y))))
                            .unwrap_or_else(|| win_rect.center());
                        let crop = typed_text_crop(focused_rect, anchor, win_rect);
                        let value_before = match &before {
                            Some(edit) => Some(edit.value.clone()),
                            None => focused_value(target_pid),
                        };
                        let focus_ms = t_focus.elapsed().as_millis() as u64;
                        let t_grid = Instant::now();
                        let grid_before = tokio::task::spawn_blocking(move || typed_text_grid(crop))
                            .await.ok().flatten();
                        let grid_ms = t_grid.elapsed().as_millis() as u64;
                        require_search_focus(unasked_search, || ax::focus_is_search_entry(target_pid, in_browser)).await?;
                        check_ready()?;
                        attempted = true;
                        let payload = text.clone();
                        // Restores the user's clipboard when the step ends: after the paste is
                        // confirmed, or at once if the paste or its check fails. Skipped if anyone
                        // copied in between.
                        let mut clipboard = ax::PasteboardRestore::default();
                        let t_paste = Instant::now();
                        tokio::task::spawn_blocking(move || {
                            if crate::os::current().frontmost_app().map(|(pid, _)| pid) != Some(target_pid) {
                                bail!("The active app changed before typing");
                            }
                            if messaging {
                                let has_editable_focus = ax::focused_text_edit(target_pid).is_some()
                                    || crate::os::current()
                                        .focused_element_for_pid(target_pid)
                                        .as_ref()
                                        .is_some_and(|field| {
                                            crate::brain::input_fast_path::is_editable_role(&field.role)
                                                || ax::is_verified_search_input(field, win_rect.into(), true)
                                        });
                                if !has_editable_focus {
                                    bail!("No editable input field is focused in the messaging app");
                                }
                            }
                            ax::pasteboard_type_text(&payload)
                        }).await??;
                        let paste_ms = t_paste.elapsed().as_millis() as u64;
                        let t_verify = Instant::now();
                        let (via, after) = wait_for_typed_effect(
                            before.as_ref(), text, value_before.as_deref(),
                            || ax::focused_text_edit(target_pid),
                            || {
                                let changed = grid_before.as_ref().zip(typed_text_grid(crop))
                                    .map_or(0, |(before, after)| changed_cells(before, &after));
                                (focused_value(target_pid), changed)
                            },
                            &check_ready,
                        ).await?;
                        clipboard.confirmed = true;
                        drop(clipboard);
                        tracing::info!(
                            focus_ms, grid_ms, paste_ms,
                            verify_ms = t_verify.elapsed().as_millis() as u64,
                            ?via, "type_text breakdown"
                        );
                        let mut journal = action_journal().lock().unwrap_or_else(|e| e.into_inner());
                        if after.is_some() {
                            journal.record_verified_edit(target_pid, &target_app, before, after, "type_text", Some(text))?;
                        } else {
                            journal.forget_unundoable_edit();
                        }
                        drop(journal);
                        typed_via.push(via);
                        crate::brain::input_fast_path::note_text_typed(
                            target_pid, text, ax::focused_text_edit(target_pid),
                        );
                        mutated_since_last_click = true;
                        completed_log.push(label);
                    }

                    UiStep::AxMenuInvoke { path } => {
                        let path_owned = path.clone();
                        check_ready()?;
                        attempted = true;
                        let matched =
                            tokio::task::spawn_blocking(move || ax::ax_menu_invoke(target_pid, &path_owned))
                                .await??;
                        mutated_since_last_click = true;
                        completed_log.push(format!("ax_menu_invoke({matched})"));
                    }

                    UiStep::WaitSettled { timeout_ms } => {
                        let (settled, elapsed) =
                            wait_ui_settled(win_rect, timeout_ms.unwrap_or(350)).await;
                        total_settle_ms += elapsed;
                        completed_log.push(format!(
                            "wait_settled({},{elapsed}ms)",
                            if settled { "ok" } else { "timeout" }
                        ));
                    }
                }
                Ok(())
            }.await;
            step_ms.push(step_started.elapsed().as_millis() as u64);
            if let Err(error) = step_result {
                let reason = format!("{error:#}");
                release_held_input(&held_input_after_block(&steps, step_idx, attempted));
                let dropped_reason = batch_drop_reason(
                    cancel.load(Ordering::SeqCst),
                    crate::os::pointer_guard::tripped_reason(),
                    crate::os::current().frontmost_app().map(|(pid, _)| pid) != Some(target_pid),
                    speech_frozen(),
                );
                tracing::info!(step = step_idx + 1, attempted, ?step_ms, dropped_reason, %reason, "ui_act blocked");
                let unconfirmed = attempted.then(|| step_label(step, index.as_ref()));
                return Ok(SequenceRunOutcome {
                    output: Err(UiActBlocked::during(&steps, step_idx, attempted, reason)
                        .labelled(completed_log, unconfirmed)
                        .dropped(dropped_reason)),
                    paused_by_speech: speech_frozen(),
                    paused_by_pointer: pauses_turn(crate::os::pointer_guard::tripped_reason()),
                    target_pid,
                    settle_ms: total_settle_ms,
                    last_click,
                });
            }
        }

        drop(pointer_guard);
        crate::os::live_capture::frame_ring().invalidate_at(Instant::now());
        let summary = completed_log.join(" -> ");

        let elapsed_ms = started.elapsed().as_millis() as u64;
        tracing::info!(
            app = %target_app,
            steps_completed = completed_log.len(),
            total_steps,
            settle_ms = total_settle_ms,
            elapsed_ms,
            ?step_ms,
            "ui_act completed"
        );

        let verification = typed_text_summary(&typed_via);
        Ok(SequenceRunOutcome {
            output: Ok(Output::text(format!(
                "ui_act completed {}/{total_steps} step(s) in {target_app} ({elapsed_ms}ms): {summary}.{verification}",
                completed_log.len()
            ))),
            paused_by_speech: false,
            paused_by_pointer: false,
            target_pid,
            settle_ms: total_settle_ms,
            last_click,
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
pub(crate) fn replay_verified_undo_edit(rect: ax::ScreenRect, text: &str) -> (i32, String, String) {
    let before = ax::FocusedTextEdit {
        role: "AXTextArea".into(),
        rect,
        value: String::new(),
        selection: None,
    };
    let after = ax::FocusedTextEdit { value: text.into(), ..before.clone() };
    let mut journal = LastActionJournal::default();
    journal.record_verified_edit(1, "Dia", Some(before), Some(after), "type_text", Some(text)).unwrap();
    let entry = journal.recent(Instant::now()).expect("verified edit available for undo");
    assert!(matches!(entry.strategy, UndoStrategy::CommandZ));
    (entry.target_pid, entry.before.value.clone(), entry.after.value.clone())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::screen_index::{NodeSource, ScreenDelta};

    #[test]
    fn only_pointer_takeover_pauses_while_double_esc_aborts() {
        use crate::os::pointer_guard::AbortReason;
        assert!(pauses_turn(Some(AbortReason::UserPointerTakeover)));
        assert!(!pauses_turn(Some(AbortReason::DoubleEscape)));
        assert!(!pauses_turn(None));
    }

    fn editor(value: &str, selection: Option<&str>) -> ax::FocusedTextEdit {
        ax::FocusedTextEdit {
            role: "AXTextArea".into(),
            rect: ax::ScreenRect { x: 734.0, y: 1018.0, width: 401.0, height: 24.0 },
            value: value.into(),
            selection: selection.map(str::to_owned),
        }
    }

    #[test]
    fn glide_path_eases_out_and_lands_exactly_on_target() {
        let from = LogicalPoint::new(100.0, 200.0);
        let to = LogicalPoint::new(500.0, 600.0);
        let path = glide_path(from, to, 160);
        assert_eq!(path.len(), 10, "160 ms at 16 ms frames");
        assert_eq!(*path.last().unwrap(), to);
        let progress: Vec<f64> = path.iter().map(|p| (p.x - from.x) / (to.x - from.x)).collect();
        assert!(progress.windows(2).all(|w| w[1] > w[0]), "monotonic toward target");
        let steps: Vec<f64> = progress.windows(2).map(|w| w[1] - w[0]).collect();
        assert!(steps.windows(2).all(|w| w[1] < w[0]), "ease-out: every frame moves less than the last");
        assert!(progress[0] > 0.25, "first frame covers more than linear 1/10, got {}", progress[0]);
        for p in &path {
            assert!(((p.y - from.y) - (p.x - from.x)).abs() < 1e-9, "stays on the straight line");
        }
    }

    #[test]
    fn zero_duration_or_on_target_glide_is_bypassed() {
        let a = LogicalPoint::new(10.0, 10.0);
        assert!(glide_path(a, LogicalPoint::new(900.0, 40.0), 0).is_empty());
        assert!(glide_path(a, LogicalPoint::new(10.4, 10.3), 160).is_empty());
        assert_eq!(effective_glide_ms(160, true), 0, "headless eval turns teleport");
        assert_eq!(effective_glide_ms(160, false), 160);
    }

    #[tokio::test]
    async fn zero_duration_glide_never_moves_the_cursor() {
        let moves = std::cell::Cell::new(0);
        glide_cursor(&[], Duration::ZERO, || Ok(()), |_| moves.set(moves.get() + 1))
            .await
            .unwrap();
        assert_eq!(moves.get(), 0);
    }

    #[tokio::test]
    async fn interrupt_halts_glide_mid_flight_before_the_click() {
        let path = glide_path(LogicalPoint::new(0.0, 0.0), LogicalPoint::new(800.0, 0.0), 160);
        let cancel = AtomicBool::new(false);
        let moved = std::cell::RefCell::new(Vec::new());
        let ready = || -> Result<()> {
            if cancel.load(Ordering::SeqCst) {
                bail!("Turn stopped");
            }
            Ok(())
        };
        let err = glide_cursor(&path, Duration::ZERO, ready, |p| {
            moved.borrow_mut().push(p);
            if moved.borrow().len() == 3 {
                cancel.store(true, Ordering::SeqCst); // Esc / barge-in lands during frame 3
            }
        })
        .await
        .unwrap_err();
        assert_eq!(err.to_string(), "Turn stopped");
        assert_eq!(moved.borrow().len(), 3, "no frame is posted after the interrupt");
        assert!(moved.borrow().last().unwrap().x < 800.0, "cursor stopped short of the target");

        let frozen = AtomicBool::new(true);
        let count = std::cell::Cell::new(0);
        let res = glide_cursor(
            &path,
            Duration::ZERO,
            || if frozen.load(Ordering::SeqCst) { bail!("User speech paused ui_act.") } else { Ok(()) },
            |_| count.set(count.get() + 1),
        )
        .await;
        assert!(res.is_err());
        assert_eq!(count.get(), 0);
    }

    #[test]
    fn verified_type_text_journals_the_target_and_undo_strategy_until_expiry() {
        let mut journal = LastActionJournal::default();
        assert!(journal.recent(Instant::now()).is_none());
        let before = editor("Ask Gemini", None);
        let after = editor("что делать дальше", None);
        let step = UiStep::TypeText { text: after.value.clone() };
        let UiStep::TypeText { text } = &step else { unreachable!() };
        journal.record_verified_edit(4242, "Dia", Some(before.clone()), Some(after.clone()), "type_text", Some(text)).unwrap();
        let entry = journal.recent(Instant::now()).unwrap();
        assert_eq!(entry.target_pid, 4242);
        assert!(matches!(entry.strategy, UndoStrategy::CommandZ));
        assert_eq!(entry.before, before);
        assert_eq!(entry.after, after);
        let expiry = entry.recorded_at + UNDO_TTL;
        assert!(journal.recent(expiry).is_none());
    }

    #[tokio::test]
    async fn paste_verification_waits_for_the_accessibility_tree_to_update() {
        let before = editor("Ask Gemini", None);
        let after = editor("что делать дальше", None);
        let mut snapshots = [before.clone(), before.clone(), after.clone()].into_iter();
        let observed = wait_for_text_effect(
            Some(&before), "type_text", Some(&after.value),
            || snapshots.next(), || Ok(()),
        ).await.unwrap();
        assert_eq!(observed, Some(after));
    }

    #[test]
    fn intercepted_edit_keys_fail_verification_and_report_exact_remaining_steps() {
        let draft = "что делать дальше";
        let initial = editor(draft, None);
        let selected = editor(draft, Some(draft));
        let steps = [
            UiStep::Hotkey { keys: "Cmd+A".into() },
            UiStep::Hotkey { keys: "Backspace".into() },
        ];
        let error = verify_text_effect(Some(&initial), Some(&initial), "cmd+a", None).unwrap_err();
        let payload = UiActBlocked::during(&steps, 0, true, error.to_string()).payload();
        assert_eq!(payload["ok"], false);
        assert_eq!(payload["blocked"], true);
        assert_eq!(payload["unconfirmed_step"], json!(steps[0]));
        assert_eq!(payload["unexecuted_steps"], json!([steps[1]]));
        assert_eq!(payload["completed_steps"], 0);
        assert!(payload["reason"].as_str().unwrap().contains("no expected effect"));
        assert!(verify_text_effect(Some(&initial), Some(&selected), "cmd+a", None).is_ok());
        assert!(verify_text_effect(Some(&selected), Some(&selected), "backspace", None).is_err());
        assert!(verify_text_effect(Some(&selected), Some(&editor("", None)), "backspace", None).is_ok());
        let blocked_before_dispatch = UiActBlocked::during(&steps, 0, false, "Focus changed.".into()).payload();
        assert!(blocked_before_dispatch["unconfirmed_step"].is_null());
        assert_eq!(blocked_before_dispatch["unexecuted_steps"], json!(steps));
    }

    fn chatgpt_input() -> LogicalRect {
        LogicalRect::new(420.0, 860.0, 680.0, 44.0)
    }

    #[tokio::test]
    async fn click_then_type_succeeds_when_click_changes_no_pixels_and_ax_hides_the_role() {
        let window = LogicalRect::new(300.0, 80.0, 900.0, 860.0);
        let click = LogicalPoint::new(760.0, 882.0);
        let probe = LocalEffectProbe {
            patch_hash: 7,
            window_grid: vec![200; 1024],
            focused_sig: Some("AXGroup::".into()),
        };
        assert!(!detect_local_effect(&probe, &probe.clone()), "focusing a clean input changes no pixels");
        assert!(pre_type_gate(false).is_ok(), "a non-secure AXGroup focus must not block typing");

        let crop = typed_text_crop(None, click, window);
        assert_eq!(crop, LogicalRect::new(300.0, 842.0, 900.0, 80.0));
        assert!(crop.contains_point(click));

        let mut screen = [(None, 0), (None, 3), (None, 41)].into_iter();
        let via = wait_for_typed_text("привет", None, || screen.next().unwrap(), || Ok(())).await.unwrap();
        assert_eq!(via, TypedVia::Screen);
        assert!(typed_text_summary(&[via]).contains("visible change in the input area"));
    }

    #[tokio::test]
    async fn direct_type_into_swiftui_focus_runs_and_confirms_through_the_ax_value() {
        assert!(pre_type_gate(false).is_ok());
        assert_eq!(typed_text_crop(Some(chatgpt_input()), LogicalPoint::new(10.0, 10.0), chatgpt_input()), chatgpt_input());
        let mut values = [Some("Ask anything".to_string()), Some("Привет".to_string())].into_iter();
        let via = wait_for_typed_text(
            "Привет", Some("Ask anything"),
            || (values.next().flatten(), 0), || Ok(()),
        ).await.unwrap();
        assert_eq!(via, TypedVia::Accessibility);
        assert_eq!(typed_text_observed("Привет", Some("Привет"), Some("Привет"), 0), None,
            "text already in the field is not evidence of this paste");
    }

    #[tokio::test]
    async fn typing_that_leaves_no_trace_fails_after_the_paste_instead_of_claiming_success() {
        let error = wait_for_typed_text("привет", None, || (None, 8), || Ok(())).await.unwrap_err();
        assert!(error.to_string().contains("before retyping"));
        let steps = [UiStep::TypeText { text: "привет".into() }];
        let payload = UiActBlocked::during(&steps, 0, true, error.to_string()).payload();
        assert_eq!(payload["unconfirmed_step"], json!(steps[0]));
    }

    #[test]
    fn secure_fields_and_privacy_shield_apps_still_block_before_typing() {
        let error = pre_type_gate(true).unwrap_err();
        assert_eq!(error.to_string(), crate::privacy::Block::SecureField.message());
        let steps = [
            UiStep::Click {
                target: StepTarget {
                    node_id: Some(3),
                    som_tag: None,
                    text_query: None,
                    image_point: None,
                    x: None,
                    y: None,
                    rect_norm: None,
                },
            },
            UiStep::TypeText { text: "hunter2".into() },
        ];
        let payload = UiActBlocked::during(&steps, 1, false, error.to_string()).payload();
        assert!(payload["unconfirmed_step"].is_null(), "attempted=false: nothing was typed");
        assert_eq!(payload["unexecuted_steps"], json!([steps[1]]));
        assert!(crate::privacy::is_secure_ax("AXSecureTextField", ""));
        for (bundle_id, app_name) in [("com.1password.1password", "1Password"), ("com.apple.keychainaccess", "Keychain Access")] {
            let target = crate::privacy::Target { bundle_id, app_name };
            assert_eq!(crate::privacy::app_verdict(target, &[]), Some(crate::privacy::Block::SensitiveApp));
        }
    }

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
            screen_text: None,
            open_windows: Vec::new(),
        }
    }

    #[tokio::test]
    async fn unasked_search_typing_stops_when_the_focus_is_elsewhere() {
        let error = require_search_focus(true, || false).await.unwrap_err();
        assert_eq!(error.to_string(), SEARCH_FOCUS_LOST);
        let mut reads = 0;
        require_search_focus(true, || { reads += 1; reads == 3 }).await.expect("a late focus is fine");
        require_search_focus(false, || false).await.expect("steps the user saw on a card are not checked");
    }

    #[test]
    fn the_logged_shape_of_a_card_names_the_field_and_never_the_text() {
        let field = ScreenNode {
            id: 1,
            role: "input".into(),
            text: "Private chat".into(),
            rect: LogicalRect::new(400.0, 100.0, 200.0, 30.0),
            source: NodeSource::Ax,
        };
        let steps: Vec<UiStep> = serde_json::from_value(json!([
            {"op": "click", "target": {"node_id": 1}},
            {"op": "type_text", "text": "my secret"},
            {"op": "hotkey", "keys": "Return"},
        ]))
        .unwrap();
        let shape = steps_shape(&steps, Some(&make_index("Dia", vec![field])), &[], None);
        assert_eq!(shape, "Dia: click input > type_text > hotkey Return");
    }

    #[test]
    fn search_entry_needs_no_card_in_a_long_task_and_everything_else_still_does() {
        let field = |role: &str, y: f64| ScreenNode {
            id: y as usize,
            role: role.into(),
            text: format!("{role} {y}"),
            rect: LogicalRect::new(400.0, y, 200.0, 30.0),
            source: NodeSource::Ax,
        };
        let nodes = || vec![field("searchfield", 100.0), field("input", 300.0), field("textarea", 500.0)];
        let class = |app: &str, steps: serde_json::Value| {
            let index = make_index(app, nodes());
            let steps: Vec<UiStep> = serde_json::from_value(steps).unwrap();
            let search = search_entry_steps(&steps, Some(&index), &[], None);
            classify_beyond_search(&steps, &search, Some(&index), &[], None, false, false)
        };
        let click = |id: usize| json!({"op": "click", "target": {"node_id": id}});
        let typed = |text: &str| json!({"op": "type_text", "text": text});
        let key = |keys: &str| json!({"op": "hotkey", "keys": keys});
        let point = json!({"op": "click", "target": {"x": 50.0, "y": 50.0}});
        let safe = Some(ActionClass::ReadNavigation);

        for steps in [
            json!([click(100), typed("coffee"), key("Return")]),
            json!([click(100), key("cmd+a"), typed("coffee")]),
            json!([key("cmd+l"), typed("https://example.com/shop"), key("Return")]),
            json!([key("cmd+t"), {"op": "wait_settled"}, typed("coffee"), key("Return")]),
        ] {
            assert_eq!(class("Google Chrome", steps.clone()).ok(), safe, "{steps}");
        }
        for steps in [
            json!([point, {"op": "wait_settled"}, typed("coffee"), {"op": "wait_settled"}]),
            json!([click(300), key("cmd+a"), typed("coffee")]),
            json!([click(500), typed("coffee")]),
            json!([typed("coffee")]),
        ] {
            assert_eq!(class("Google Chrome", steps.clone()).ok(), safe, "{steps}");
            let parsed: Vec<UiStep> = serde_json::from_value(steps.clone()).unwrap();
            let checked = search_entry_steps(&parsed, Some(&make_index("Google Chrome", nodes())), &[], None);
            let typing = parsed.iter().position(|step| matches!(step, UiStep::TypeText { .. })).unwrap();
            assert!(checked.contains(&typing), "the focus decides right before typing: {steps}");
        }
        for steps in [
            json!([typed("coffee"), key("Return")]),
            json!([click(300), typed("coffee"), key("Return")]),
            json!([click(500), typed("coffee"), key("Return")]),
            json!([point, typed("coffee"), key("Return")]),
            json!([key("tab"), typed("coffee")]),
            json!([{"op": "drag", "from": {"node_id": 100}, "to": {"node_id": 300}}, typed("coffee")]),
            json!([point, typed("coffee\nsend")]),
            json!([click(100), key("Return")]),
            json!([click(100), typed("coffee"), key("Return"), key("Return")]),
            json!([click(100), typed("coffee"), key("Return"), typed("more")]),
            json!([click(100), typed("coffee"), key("delete")]),
            json!([click(100), typed("coffee\nsend")]),
            json!([click(100), typed("coffee"), click(300), typed("pay"), key("Return")]),
            json!([key("cmd+l"), typed("javascript:alert(1)"), key("Return")]),
        ] {
            assert_ne!(class("Google Chrome", steps.clone()).ok(), safe, "{steps}");
        }
        assert!(class("Google Chrome", json!([])).is_err());
        assert!(class("Google Chrome", json!(vec![typed("coffee"); MAX_SEQUENCE_STEPS + 1])).is_err());
        assert_ne!(class("Notes", json!([key("cmd+l"), typed("x")])).ok(), safe, "no address bar there");
        for app in ["Telegram", "Slack", "Mail", "Microsoft Outlook"] {
            assert_ne!(class(app, json!([click(100), typed("hi"), key("Return")])).ok(), safe, "{app}");
            assert_ne!(class(app, json!([click(300), typed("hi")])).ok(), safe, "{app}");
            assert_ne!(class(app, json!([typed("hi")])).ok(), safe, "{app}");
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
        assert_eq!(ax::parse_ansi_hotkey("cmd+End").unwrap(), ax::parse_ansi_hotkey("cmd+down").unwrap(), "Cmd+End moves the caret on macOS");
        assert_eq!(ax::parse_ansi_hotkey("cmd+Home").unwrap(), ax::parse_ansi_hotkey("cmd+up").unwrap());
        assert_ne!(ax::parse_ansi_hotkey("End").unwrap(), ax::parse_ansi_hotkey("down").unwrap(), "plain End is left alone");
        assert!(is_caret_navigation("cmd+End") && is_caret_navigation("Down") && is_caret_navigation("shift+cmd+left"));
        assert!(!is_caret_navigation("cmd+v") && !is_caret_navigation("return") && !is_caret_navigation("cmd+k"));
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
            classify_sequence_safety_with_frame(&sidebar_steps, Some(&tg), &[], None, false, false).unwrap(),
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
        assert!(classify_sequence_safety_with_frame(&pane_steps, Some(&tg), &[], None, false, false).is_err());

        // 3. Cmd+K in Telegram MUST be strictly rejected!
        let cmd_k_steps = vec![UiStep::Hotkey { keys: "Cmd+K".into() }];
        assert!(classify_sequence_safety_with_frame(&cmd_k_steps, Some(&tg), &[], None, false, false).is_err());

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
            classify_sequence_safety_with_frame(&drag_steps, Some(&ide), &[], None, false, false).unwrap(),
            ActionClass::MutatingExternal
        );
    }

    #[test]
    fn undo_waits_until_a_fresh_edit_reaches_the_web_editor_history() {
        assert_eq!(undo_settle_wait(Duration::ZERO), Duration::from_millis(400));
        assert_eq!(undo_settle_wait(Duration::from_millis(190)), Duration::from_millis(210));
        assert_eq!(undo_settle_wait(Duration::from_secs(2)), Duration::ZERO);
    }

    #[test]
    fn requested_chains_run_without_a_card_but_risky_steps_and_messaging_still_ask() {
        let dia = make_index("Dia", vec![]);
        let tg = make_index("Telegram", vec![]);
        let hotkey = |keys: &str| UiStep::Hotkey { keys: keys.into() };
        let typed = UiStep::TypeText { text: "проверка".into() };
        let chain = vec![hotkey("Cmd+T"), hotkey("Cmd+L"), typed.clone(), hotkey("Cmd+C")];
        assert_eq!(
            classify_sequence_safety_with_frame(&chain, Some(&dia), &[], None, true, true).unwrap(),
            ActionClass::ReadNavigation
        );
        assert_eq!(
            classify_sequence_safety_with_frame(&[hotkey("Cmd+V")], Some(&dia), &[], None, true, true).unwrap(),
            ActionClass::ReadNavigation
        );
        assert_eq!(
            classify_sequence_safety_with_frame(&chain, Some(&dia), &[], None, false, false).unwrap(),
            ActionClass::MutatingExternal,
            "typing nobody asked for still shows a card"
        );
        for risky in [hotkey("Cmd+W"), hotkey("Cmd+Backspace"), hotkey("Cmd+Q")] {
            assert_eq!(
                classify_sequence_safety_with_frame(&[risky], Some(&dia), &[], None, true, true).unwrap(),
                ActionClass::MutatingExternal
            );
        }
        for in_telegram in [vec![hotkey("Cmd+V")], vec![hotkey("Cmd+T")], vec![hotkey("Return")]] {
            assert_eq!(
                classify_sequence_safety_with_frame(&in_telegram, Some(&tg), &[], None, true, true).unwrap(),
                ActionClass::MutatingExternal,
                "Telegram keeps its card for {in_telegram:?}"
            );
        }
        // User-requested draft typing in Telegram runs smoothly without pressing Return.
        assert_eq!(
            classify_sequence_safety_with_frame(std::slice::from_ref(&typed), Some(&tg), &[], None, true, false).unwrap(),
            ActionClass::ReadNavigation,
            "requested draft typing in Telegram runs without card"
        );
        // Unrequested typing in Telegram still asks.
        assert_eq!(
            classify_sequence_safety_with_frame(std::slice::from_ref(&typed), Some(&tg), &[], None, false, false).unwrap(),
            ActionClass::MutatingExternal,
            "unrequested typing in Telegram still requires confirmation"
        );
        // Return/Enter in Telegram WITHOUT explicit send command is strictly blocked (fail-closed)!
        for submit_key in ["Return", "Enter", "Cmd+Return"] {
            assert!(
                classify_sequence_safety_with_frame(
                    &[typed.clone(), hotkey(submit_key)],
                    Some(&tg),
                    &[],
                    None,
                    true,
                    false,
                )
                .is_err(),
                "Telegram must hard-block {submit_key} when user did not ask to send"
            );
        }
        // Clicking Telegram composer (bottom band) + typing works when user asked to type.
        let composer_click_type = vec![
            UiStep::Click {
                target: StepTarget {
                    x: Some(700.0),
                    y: Some(740.0), // win is (100, 40, 1200, 800) -> rel_x = 0.50, rel_y = 0.875
                    ..Default::default()
                },
            },
            UiStep::TypeText { text: "привет".into() },
        ];
        assert_eq!(
            classify_sequence_safety_with_frame(&composer_click_type, Some(&tg), &[], None, true, false).unwrap(),
            ActionClass::ReadNavigation,
            "focusing Telegram composer + typing draft runs cleanly"
        );
        // Clicking Telegram message history (upper/middle right pane) + typing is STILL blocked!
        let history_click_type = vec![
            UiStep::Click {
                target: StepTarget {
                    x: Some(700.0),
                    y: Some(400.0), // rel_y = 0.45 (message bubbles)
                    ..Default::default()
                },
            },
            UiStep::TypeText { text: "привет".into() },
        ];
        assert!(
            classify_sequence_safety_with_frame(&history_click_type, Some(&tg), &[], None, true, false).is_err(),
            "clicking message history in Telegram remains blocked even before type_text"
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

    fn notes_body(value: &str) -> ax::FocusedTextEdit {
        ax::FocusedTextEdit {
            role: "AXTextArea".into(),
            rect: ax::ScreenRect { x: 560.0, y: 120.0, width: 820.0, height: 640.0 },
            value: value.into(),
            selection: None,
        }
    }

    #[tokio::test]
    async fn blind_ax_value_is_confirmed_by_pixels_so_the_turn_does_not_escalate() {
        // Notes keeps the old AXValue after the paste; the editor itself shows the text.
        let before = notes_body("Shopping");
        let mut pixels = [0usize, 60].into_iter();
        let (via, after) = wait_for_typed_effect(
            Some(&before), "привет", Some(&before.value),
            || Some(before.clone()),
            || (Some(before.value.clone()), pixels.next().unwrap_or(60)),
            || Ok(()),
        ).await.unwrap();
        assert_eq!(via, TypedVia::Screen);
        assert!(after.is_none(), "a screen-confirmed paste is not journaled as an AX-verified edit");

        let window = LogicalRect::new(300.0, 80.0, 1100.0, 760.0);
        assert_eq!(
            typed_text_crop(Some(LogicalRect::from(before.rect)), LogicalPoint::new(900.0, 700.0), window),
            LogicalRect::new(560.0, 120.0, 820.0, 640.0),
            "a tall editor is watched whole, wherever the caret lands"
        );
    }

    #[tokio::test]
    async fn poll_until_returns_at_the_first_ready_read_not_at_the_cap() {
        let started = Instant::now();
        let mut reads = 0;
        assert!(poll_until(2_000, 20, || { reads += 1; reads == 3 }).await);
        assert_eq!(reads, 3);
        assert!(started.elapsed() < Duration::from_millis(200), "exited after two polls, not the 2 s cap");

        let started = Instant::now();
        assert!(!poll_until(60, 20, || false).await, "never ready: false at the cap");
        assert!(started.elapsed() >= Duration::from_millis(60));
    }

    #[tokio::test]
    async fn a_stale_ax_paste_is_confirmed_by_pixels_soon_after_the_grace_not_after_the_ax_wait() {
        let before = notes_body("Shopping");
        let started = Instant::now();
        let (via, _) = wait_for_typed_effect(
            Some(&before), "привет", Some(&before.value),
            || Some(before.clone()), || (None, 60), || Ok(()),
        ).await.unwrap();
        assert_eq!(via, TypedVia::Screen);
        let elapsed = started.elapsed();
        assert!(elapsed >= Duration::from_millis(SCREEN_AFTER_AX_GRACE_MS), "AX keeps its grace for the undo journal");
        assert!(elapsed < Duration::from_millis(AX_TEXT_EFFECT_WAIT_MS), "no longer waits out the AX phase: {elapsed:?}");

        let mut ax = [None, None, Some(notes_body("Shopping привет"))].into_iter();
        let started = Instant::now();
        let (via, after) = wait_for_typed_effect(
            Some(&before), "привет", Some(&before.value),
            || ax.next().flatten().or_else(|| Some(notes_body("Shopping привет"))), || (None, 0), || Ok(()),
        ).await.unwrap();
        assert_eq!(via, TypedVia::Accessibility);
        assert!(after.is_some(), "AX-confirmed edits stay journaled for undo");
        assert!(started.elapsed() < Duration::from_millis(SCREEN_AFTER_AX_GRACE_MS), "AX confirms on the third poll");
    }

    #[tokio::test]
    async fn blind_ax_value_with_no_visible_change_still_blocks() {
        let before = notes_body("Shopping");
        let error = wait_for_typed_effect(
            Some(&before), "привет", Some(&before.value),
            || Some(before.clone()), || (None, 3), || Ok(()),
        ).await.unwrap_err();
        assert!(error.to_string().contains("no expected effect"));

        let other = ax::FocusedTextEdit { rect: ax::ScreenRect { x: 40.0, y: 60.0, width: 200.0, height: 22.0 }, ..notes_body("") };
        let error = wait_for_typed_effect(
            Some(&before), "привет", Some(&before.value),
            || Some(other.clone()), || (None, 500), || Ok(()),
        ).await.unwrap_err();
        assert!(error.to_string().contains("focused field changed"), "focus moved to another field: pixels prove nothing");
    }

    #[tokio::test]
    async fn typing_waits_for_activation_and_refuses_a_focus_that_takes_no_text() {
        let mut activating = [
            TypingFocus::NotEditable("AXOutline".into()),
            TypingFocus::NotEditable("AXOutline".into()),
            TypingFocus::Editable,
        ].into_iter();
        let focus = wait_for_typing_focus(|| activating.next().unwrap(), 1_000, || Ok(())).await.unwrap();
        assert_eq!(focus, TypingFocus::Editable);

        let started = Instant::now();
        let focus = wait_for_typing_focus(|| TypingFocus::NotEditable("AXOutline".into()), 90, || Ok(())).await.unwrap();
        assert_eq!(focus, TypingFocus::NotEditable("AXOutline".into()));
        assert!(started.elapsed() >= Duration::from_millis(90));

        let reads = std::cell::Cell::new(0);
        let focus = wait_for_typing_focus(|| { reads.set(reads.get() + 1); TypingFocus::Unknown }, 1_000, || Ok(())).await.unwrap();
        assert_eq!((focus, reads.get()), (TypingFocus::Unknown, 1), "no AX answer: go straight to the screen check");

        assert!(is_non_text_role("AXOutline") && is_non_text_role("AXRow") && is_non_text_role("AXWindow"));
        assert!(!is_non_text_role("AXGroup") && !is_non_text_role("AXWebArea"), "web and Electron editors keep typing");
    }

    #[test]
    fn first_failure_stops_the_batch_and_releases_held_keys_and_buttons() {
        let target = StepTarget { x: Some(10.0), y: Some(10.0), ..StepTarget::default() };
        let steps = vec![
            UiStep::Click { target: target.clone() },
            UiStep::TypeText { text: "привет".into() },
            UiStep::Hotkey { keys: "Return".into() },
        ];
        let payload = UiActBlocked::during(&steps, 1, true, "boom".into()).payload();
        assert_eq!(payload["completed_steps"], 1);
        assert_eq!(payload["unconfirmed_step"], json!(steps[1]));
        assert_eq!(payload["unexecuted_steps"], json!([steps[2]]), "Return after the failed paste never runs");
        assert_eq!(payload["dropped_reason"], "step_error");
        assert_eq!(held_input_after_block(&steps, 1, true), HeldInput { modifiers: true, left_button: false });
        assert_eq!(held_input_after_block(&steps, 0, true), HeldInput::default(), "a click leaves nothing held");
        assert_eq!(held_input_after_block(&steps, 1, false), HeldInput::default(), "nothing typed yet");

        let drag = vec![UiStep::Drag { from: target.clone(), to: target, duration_ms: None }];
        assert_eq!(held_input_after_block(&drag, 0, true), HeldInput { modifiers: false, left_button: true });
    }

    #[tokio::test]
    async fn pointer_takeover_or_window_change_drops_the_rest_with_a_reason() {
        use crate::os::pointer_guard::AbortReason;
        assert_eq!(batch_drop_reason(false, Some(AbortReason::UserPointerTakeover), false, false), "user_pointer");
        assert_eq!(batch_drop_reason(false, Some(AbortReason::UserPointerTakeover), true, true), "user_pointer");
        assert_eq!(batch_drop_reason(false, None, true, false), "window_changed");
        assert_eq!(batch_drop_reason(false, None, false, true), "user_speech");
        assert_eq!(batch_drop_reason(true, Some(AbortReason::DoubleEscape), true, false), "cancelled");
        assert_eq!(batch_drop_reason(false, None, false, false), "step_error");

        let steps = [UiStep::TypeText { text: "привет".into() }, UiStep::Hotkey { keys: "Return".into() }];
        let payload = UiActBlocked::during(&steps, 0, false, AbortReason::UserPointerTakeover.message().into())
            .dropped("user_pointer").payload();
        assert_eq!(payload["dropped_reason"], "user_pointer");
        assert!(payload["unconfirmed_step"].is_null());
        assert_eq!(payload["unexecuted_steps"], json!(steps));

        // The guard trips while waiting for focus: nothing is read or typed after it.
        let tripped = std::cell::Cell::new(false);
        let error = wait_for_typing_focus(
            || { tripped.set(true); TypingFocus::NotEditable("AXOutline".into()) },
            1_000,
            || if tripped.get() { bail!("{}", AbortReason::UserPointerTakeover.message()) } else { Ok(()) },
        ).await.unwrap_err();
        assert!(error.to_string().contains("moved the pointer"));
    }

    #[test]
    fn return_after_typing_needs_the_user_to_ask_for_send() {
        let notes = make_index("Notes", vec![]);
        let steps = [UiStep::TypeText { text: "привет".into() }, UiStep::Hotkey { keys: "Return".into() }];
        assert_eq!(
            classify_sequence_safety_with_frame(&steps, Some(&notes), &[], None, true, false).unwrap(),
            ActionClass::MutatingExternal
        );
        assert_eq!(
            classify_sequence_safety_with_frame(&steps, Some(&notes), &[], None, true, true).unwrap(),
            ActionClass::ReadNavigation
        );
        use crate::tools::screen_index::requests_submit;
        assert!(!requests_submit("напиши там привет"));
        assert!(!requests_submit("type hello"));
        for not_asked in ["напиши ответ, но не отправляй", "type send me the file", "напиши «отправь отчёт»",
            "type hi but don't send", "type hello, no enter", "напиши слово ввод", "напиши «привет и отправь»"] {
            assert!(!requests_submit(not_asked), "{not_asked:?}");
        }
        for asked in ["напиши привет и отправь", "напечатай привет и нажми энтер", "type hi and press enter", "type hi, send it"] {
            assert!(requests_submit(asked), "{asked:?}");
        }
    }

    #[test]
    fn deduplicates_identical_consecutive_clicks_but_preserves_double_click_and_mutated_reclicks() {
        let p1 = LogicalPoint::new(440.0, 252.0);
        // Exact same pixel or within <= 2pt jitter without an intervening mutating action -> deduplicated.
        assert!(is_duplicate_consecutive_click(Some(p1), LogicalPoint::new(440.0, 252.0), false, false));
        assert!(is_duplicate_consecutive_click(Some(p1), LogicalPoint::new(441.5, 250.5), false, false));
        // Explicit double_click is never suppressed.
        assert!(!is_duplicate_consecutive_click(Some(p1), p1, true, false));
        // Different target pixel is never suppressed.
        assert!(!is_duplicate_consecutive_click(Some(p1), LogicalPoint::new(563.0, 236.0), false, false));
        // Same pixel after an intervening mutating step (e.g. typing/hotkey/scroll) is allowed.
        assert!(!is_duplicate_consecutive_click(Some(p1), p1, false, true));
        // First click in a batch has no previous click.
        assert!(!is_duplicate_consecutive_click(None, p1, false, false));
    }

    #[test]
    fn round_one_crop_maps_image_pixels_to_screen_coords_with_offset_and_hidpi() {
        use crate::os::coords::DisplayGeometry;
        use crate::os::live_capture::LiveFrame;
        use crate::tools::screen_index::encode_logical_crop_with_som_jpeg;

        // Secondary HiDPI display offset at x=1512, y=0, logical 1920x1080 @ 2.0x (3840x2160 physical).
        // Simulate 1/4 size buffer (960x540 -> 0.5 px/pt or 1920x1080 @ 2x logical 960x540).
        let display = DisplayGeometry::new(2, LogicalRect::new(1512.0, 40.0, 960.0, 540.0), 2.0, 982.0);
        let frame = LiveFrame {
            width: 1920,
            height: 1080,
            bgra: std::sync::Arc::new(vec![180; 1920 * 1080 * 4]),
            display,
            fingerprint: 0,
        };
        // Active window offset inside the secondary display: (1612, 100) size 720x374 -> scaled <= 960.
        let win_rect = LogicalRect::new(1612.0, 100.0, 720.0, 374.0);
        let (_b64, img_w, img_h, geom) =
            encode_logical_crop_with_som_jpeg(&frame, win_rect, 960, &[]).expect("encoded crop");
        assert_eq!(img_w, 960);
        assert!(img_h > 490 && img_h <= 505, "expected ~499px crop height, got {img_h}");

        // Center of the cropped screenshot must map back to the exact logical center of win_rect.
        let target = StepTarget {
            x: Some(f64::from(img_w) * 0.5),
            y: Some(f64::from(img_h) * 0.5),
            ..StepTarget::default()
        };
        let resolved = resolve_step_target_with_frame(&target, None, &[], Some(&geom)).unwrap();
        assert!((resolved.point.x - (1612.0 + 360.0)).abs() < 1.0, "x={}", resolved.point.x);
        assert!((resolved.point.y - (100.0 + 187.0)).abs() < 1.0, "y={}", resolved.point.y);
        assert!(resolved.raw_image_point.is_some());
        assert_eq!(resolved.crop_container, Some(geom.container));
    }

    #[test]
    fn missing_node_id_or_text_query_reports_specific_lookup_error() {
        let missing_id = StepTarget {
            node_id: Some(999),
            ..StepTarget::default()
        };
        let err = resolve_step_target_with_frame(&missing_id, None, &[], None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("node_id 999 was not found"), "{err}");

        let missing_text = StepTarget {
            text_query: Some("4".into()),
            ..StepTarget::default()
        };
        let err = resolve_step_target_with_frame(&missing_text, None, &[], None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("text_query \"4\" was not found"), "{err}");
    }

    #[test]
    fn click_nodes_is_the_same_batch_as_steps_and_collapses_repeats() {
        let compact = steps_from_input(&json!({"click_nodes": [4, 4, 7, 4]})).unwrap();
        let verbose = steps_from_input(&json!({"steps": [
            {"op": "click", "target": {"node_id": 4}},
            {"op": "click", "target": {"node_id": 7}},
            {"op": "click", "target": {"node_id": 4}},
        ]}))
        .unwrap();
        assert_eq!(json!(compact), json!(verbose));

        for bad in [
            json!({}),
            json!({"click_nodes": []}),
            json!({"click_nodes": ["4"]}),
            json!({"click_nodes": [-1]}),
            json!({"click_nodes": 4}),
            json!({"click_nodes": [1, 2, 3, 4, 5, 6, 7]}),
            json!({"click_nodes": [4], "steps": [{"op": "hotkey", "keys": "Return"}]}),
        ] {
            assert!(steps_from_input(&bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_loop_click_is_judged_by_the_visible_text_not_by_the_ax_name() {
        let node = |id: usize, role: &str, text: &str, rect: (f64, f64, f64, f64), source| ScreenNode {
            id, role: role.into(), text: text.into(), rect: LogicalRect::new(rect.0, rect.1, rect.2, rect.3), source,
        };
        let mut index = make_index("Google Chrome", vec![
            node(1, "button", "Next", (100.0, 300.0, 80.0, 28.0), NodeSource::Ax),
            node(2, "button", "button", (200.0, 300.0, 80.0, 28.0), NodeSource::Ax),
            node(3, "button", "Confirm", (300.0, 300.0, 80.0, 28.0), NodeSource::Ax),
        ]);
        for click in [
            json!({"click_nodes": [1]}),
            json!({"click_labels": ["Next"]}),
            json!({"click_labels": ["Not in the tree"]}),
            json!({"steps": [{"op": "double_click", "target": {"x": 700.0, "y": 310.0}}]}),
        ] {
            assert!(needs_screen_text(&click, &index), "{click}");
        }
        assert!(!needs_screen_text(&json!({"steps": [{"op": "hotkey", "keys": "pagedown"}]}), &index));

        let by_text = json!({"text_query": "Invoice 1001"});
        for step in [
            json!({"op": "hover", "target": by_text}),
            json!({"op": "scroll_at", "target": by_text, "delta_y": 3}),
            json!({"op": "drag", "from": by_text, "to": {"node_id": 1}}),
            json!({"op": "drag", "from": {"node_id": 1}, "to": by_text}),
        ] {
            assert!(needs_screen_text(&json!({"steps": [step]}), &index), "{step}");
        }
        assert!(!needs_screen_text(&json!({"steps": [{"op": "hover", "target": {"node_id": 1}}]}), &index));

        // What the background OCR adds: "Delete" on the unnamed button and on "Confirm".
        index.nodes.extend([
            node(4, "text", "Next", (120.0, 306.0, 40.0, 16.0), NodeSource::Ocr),
            node(5, "text", "Delete", (218.0, 306.0, 45.0, 16.0), NodeSource::Ocr),
            node(6, "text", "Удалить", (318.0, 306.0, 45.0, 16.0), NodeSource::Ocr),
        ]);
        assert!(!needs_screen_text(&json!({"click_nodes": [1]}), &index));
        let class = |input: serde_json::Value| {
            let input = resolve_click_labels(&input, Some(&index)).unwrap().unwrap_or(input);
            let steps = steps_from_input(&input).unwrap();
            classify_sequence_safety_with_frame(&steps, Some(&index), &[], None, false, false).unwrap()
        };
        let at = |x: f64, y: f64| json!({"steps": [{"op": "click", "target": {"x": x, "y": y}}]});
        assert_eq!(class(json!({"click_labels": ["Next"]})), ActionClass::ReadNavigation);
        for risky in [
            json!({"click_nodes": [2]}),
            json!({"click_nodes": [3]}),
            json!({"click_nodes": [1, 3]}),
            json!({"click_labels": ["Confirm"]}),
            json!({"steps": [{"op": "double_click", "target": {"node_id": 3}}]}),
            at(205.0, 303.0), // the padding of the button, outside the text
            at(305.0, 325.0),
        ] {
            assert_eq!(class(risky.clone()), ActionClass::MutatingExternal, "{risky}");
        }
        assert_eq!(class(at(290.0, 310.0)), ActionClass::ReadNavigation, "between the buttons");

        // A tall button whose name is part of the visible text is protected as a whole.
        let tall = make_index("Google Chrome", vec![
            node(9, "button", "File", (100.0, 500.0, 200.0, 80.0), NodeSource::Ax),
            node(10, "text", "Delete file", (160.0, 532.0, 80.0, 16.0), NodeSource::Ocr),
        ]);
        let steps = steps_from_input(&at(110.0, 505.0)).unwrap();
        assert_eq!(
            classify_sequence_safety_with_frame(&steps, Some(&tall), &[], None, false, false).unwrap(),
            ActionClass::MutatingExternal
        );

        // A chat row exposed as one big button: its preview line is not the name of the action.
        let row = make_index("Google Chrome", vec![
            node(7, "button", "Open conversation", (100.0, 400.0, 320.0, 72.0), NodeSource::Merged),
            node(8, "text", "please delete the old file", (110.0, 448.0, 180.0, 14.0), NodeSource::Ocr),
        ]);
        let steps = steps_from_input(&json!({"click_nodes": [7]})).unwrap();
        assert_eq!(
            classify_sequence_safety_with_frame(&steps, Some(&row), &[], None, false, false).unwrap(),
            ActionClass::ReadNavigation
        );
    }

    #[test]
    fn a_missing_label_is_looked_up_again_and_judged_by_the_new_text() {
        let node = |id: usize, text: &str, x: f64, source| ScreenNode {
            id, role: "button".into(), text: text.into(), rect: LogicalRect::new(x, 300.0, 72.0, 44.0), source,
        };
        // First command after launch: Chrome had no tree yet and OCR read "3" as a Cyrillic letter.
        let old = make_index("Google Chrome", vec![node(1, "З", 100.0, NodeSource::Merged)]);
        let call = json!({"click_labels": ["3"]});
        assert!(has_missing_label(&call, &old));
        let element = |label: &str, x: f64| ax::InteractiveAxElement {
            role: "AXButton".into(), label: label.into(),
            rect: ax::ScreenRect { x, y: 300.0, width: 72.0, height: 44.0 },
        };
        let mut index = old.with_controls(&[element("3", 100.0), element("Confirm", 300.0)], old.window_rect);
        assert!(!index.has_ocr_text(), "text of the older screen must not vouch for new controls");
        index.nodes.push(node(9001, "Удалить", 300.0, NodeSource::Ocr));
        let class = |input: serde_json::Value| {
            let input = resolve_click_labels(&input, Some(&index)).unwrap().unwrap();
            let steps = steps_from_input(&input).unwrap();
            classify_sequence_safety_with_frame(&steps, Some(&index), &[], None, false, false).unwrap()
        };
        assert_eq!(class(call), ActionClass::ReadNavigation);
        assert_eq!(class(json!({"click_labels": ["Confirm"]})), ActionClass::MutatingExternal);

        let twice = make_index("Finder", vec![node(1, "Open", 100.0, NodeSource::Ax), node(2, "Open", 300.0, NodeSource::Ax)]);
        assert!(!has_missing_label(&json!({"click_labels": ["Open"]}), &twice), "ambiguous is not missing");
        assert!(!has_missing_label(&json!({"steps": [{"op": "wait_ms", "ms": 1}]}), &twice));
    }

    #[test]
    fn text_replaced_or_cut_in_the_index_still_asks_before_a_click() {
        use crate::tools::screen_index::merge_and_deduplicate_nodes;
        let window = LogicalRect::new(100.0, 50.0, 1200.0, 800.0);
        let line = |text: &str, x: f64, y: f64, width: f64, height: f64| crate::os::vision_ocr::RawOcrBox {
            text: text.into(),
            x_left: (x - 100.0) / 1200.0,
            y_top: (y - 50.0) / 800.0,
            width: width / 1200.0,
            height: height / 800.0,
        };
        let button = ax::InteractiveAxElement {
            role: "AXButton".into(), label: "Confirm action".into(),
            rect: ax::ScreenRect { x: 300.0, y: 300.0, width: 80.0, height: 28.0 },
        };
        let mut boxes: Vec<_> = (0..200).map(|n| line("row", 700.0, 60.0 + f64::from(n) * 3.0, 40.0, 2.0)).collect();
        boxes.push(line("Delete", 317.0, 306.0, 45.0, 16.0));
        boxes.push(line("Delete", 317.0, 800.0, 45.0, 16.0));
        let mut index = make_index("Google Chrome", merge_and_deduplicate_nodes(&boxes, &[button], window, 160));
        assert!(index.nodes.iter().all(|n| n.text != "Delete"), "one replaced by the AX name, one cut");
        let named = index.nodes.iter().find(|n| n.text == "Confirm action").unwrap().id;
        index.screen_text = Some(merge_and_deduplicate_nodes(&boxes, &[], window, usize::MAX));

        let class = |step: serde_json::Value| {
            let steps = steps_from_input(&json!({"steps": [step]})).unwrap();
            classify_sequence_safety_with_frame(&steps, Some(&index), &[], None, false, false).unwrap()
        };
        assert_eq!(class(json!({"op": "click", "target": {"node_id": named}})), ActionClass::MutatingExternal);
        assert!(index.texts_at(LogicalPoint::new(340.0, 808.0)).any(|text| text == "Delete"));

        index.nodes.retain(|n| n.source == NodeSource::Ax);
        assert!(!needs_screen_text(&json!({"click_nodes": [named]}), &index), "the text is already read");
        index.screen_text = None;
        assert!(needs_screen_text(&json!({"steps": [{"op": "click", "target": {"x": 1, "y": 1}}]}), &index));
    }

    #[test]
    fn step_labels_name_every_target_and_keep_lookalikes_apart() {
        let index = make_index("Finder", vec![
            ScreenNode { id: 7, role: "row".into(), text: "a -> b.txt".into(), rect: LogicalRect::new(1.0, 1.0, 9.0, 9.0), source: NodeSource::Ax },
            ScreenNode { id: 8, role: "row".into(), text: "Done".into(), rect: LogicalRect::new(1.0, 20.0, 9.0, 9.0), source: NodeSource::Ax },
        ]);
        let label = |step: serde_json::Value| step_label(&serde_json::from_value(step).unwrap(), Some(&index));
        assert_eq!(label(json!({"op": "double_click", "target": {"node_id": 7}})), "double_click(#7 \"a > b.txt\")");
        assert_eq!(
            label(json!({"op": "drag", "from": {"node_id": 7}, "to": {"node_id": 8}})),
            "drag(#7 \"a > b.txt\" to #8 \"Done\")"
        );
        let typed = |n: u32| label(json!({"op": "type_text", "text": format!("Invoice for customer number {n}")}));
        assert_ne!(typed(1001), typed(1002));
        let long = |n: u32| clip_label(&format!("{} {n}", "word ".repeat(30)));
        assert_ne!(long(1), long(2));
        assert_eq!(long(1).chars().count(), 60);
    }

    #[test]
    fn click_labels_resolve_to_exactly_one_control_or_refuse_the_batch() {
        let node = |id: usize, role: &str, text: &str, source| ScreenNode {
            id,
            role: role.into(),
            text: text.into(),
            rect: LogicalRect::new(100.0 + id as f64 * 60.0, 300.0, 50.0, 30.0),
            source,
        };
        let index = make_index("Google Chrome", vec![
            node(11, "button", "5", NodeSource::Ax),
            node(12, "text", "t 5.9 s", NodeSource::Ocr),
            node(13, "button", "1", NodeSource::Ax),
            node(14, "text", "5", NodeSource::Ocr),
            node(15, "button", "Open", NodeSource::Ax),
            node(16, "button", "open", NodeSource::Ax),
            node(17, "text", "Only  Text", NodeSource::Ocr),
        ]);
        let ids = |labels: serde_json::Value| {
            resolve_click_labels(&json!({"click_labels": labels, "done": false}), Some(&index))
                .map(|v| v.unwrap()["click_nodes"].clone())
        };
        assert_eq!(ids(json!(["1", "5"])).unwrap(), json!([13, 11]), "the order of the call, not of the list");
        assert_eq!(ids(json!(["only text"])).unwrap(), json!([17]));
        for bad in [json!(["1", "7"]), json!(["Open"]), json!([""]), json!([1]), json!("1"), json!(["5."])] {
            assert!(ids(bad.clone()).is_err(), "{bad}");
        }
        let long = "Quarterly report for the northern region, final version".to_owned();
        let mails = make_index("Mail", vec![node(21, "button", &long, NodeSource::Ax)]);
        let cut = json!({"click_labels": ["Quarterly report for the north…"]});
        assert_eq!(resolve_click_labels(&cut, Some(&mails)).unwrap().unwrap()["click_nodes"], json!([21]));
        assert!(resolve_click_labels(&json!({"click_labels": ["Q…"]}), Some(&mails)).is_err());
        let menu = make_index("Photos", vec![
            node(31, "button", "Export selected photos…", NodeSource::Ax),
            node(32, "button", "Export selected photos to iCloud", NodeSource::Ax),
        ]);
        let exact = json!({"click_labels": ["Export selected photos…"]});
        assert_eq!(resolve_click_labels(&exact, Some(&menu)).unwrap().unwrap()["click_nodes"], json!([31]));
        assert!(resolve_click_labels(&json!({"click_labels": ["1"]}), None).is_err(), "no index, no click");
        assert!(resolve_click_labels(&json!({"click_labels": ["1"], "click_nodes": [13]}), Some(&index)).is_err());
        assert!(resolve_click_labels(&json!({"click_nodes": [13]}), Some(&index)).unwrap().is_none());
    }
}
