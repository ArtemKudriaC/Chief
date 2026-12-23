//! HUD protocol: every UI update is a typed `ChiefEvent` emitted on `chief:event`.
//! Cards are structured data rendered by `ui/app.js` — never LLM-generated HTML.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;
use tokio::sync::oneshot::Sender;
use tauri::{AppHandle, Emitter, LogicalSize, Manager, PhysicalPosition, Runtime, WebviewWindow};

use crate::state::Phase;

pub const EVENT: &str = "chief:event";
pub const TRANSCRIPT_PARTIAL_EVENT: &str = "chief:transcript-partial";
pub const AUDIO_LEVEL_EVENT: &str = "chief:audio-level";
pub const TEXT_INPUT_EVENT: &str = "chief:text-input";
pub const REGION_EVENT: &str = "chief:region";
pub const HUD_LABEL: &str = "hud";
pub const SHADOW_PAD: f64 = 8.0;
pub const COMPACT_HEIGHT: f64 = 36.0 + SHADOW_PAD * 2.0;
pub const PILL_WIDTH: f64 = 92.0;
/// Comfortable uncollapsed assistant text height threshold (logical px, ~15–18 rendered lines)
/// below which `Show more` is NEVER shown after streaming finishes.
pub const ASSISTANT_COLLAPSE_THRESHOLD_PX: f64 = 440.0;
/// Maximum fraction of the active display height the HUD window may occupy.
pub const HUD_MAX_DISPLAY_HEIGHT_RATIO: f64 = 0.55;

// ---------------------------------------------------------------- protocol

#[derive(Debug, Clone, Serialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ChiefEvent {
    State { phase: Phase, label: &'static str },
    /// User transcript (partial while hearing, `is_final` once STT settles).
    Transcript { text: String, is_final: bool },
    /// Streaming assistant text; `reset` starts a new turn.
    Assistant { delta: String, reset: bool },
    /// Ephemeral pre-tool status text displayed in the HUD header while tools run (empty clears).
    Progress { text: String },
    /// Clickable citation URLs rendered in a compact footer row below the reply.
    Sources { urls: Vec<String> },
    Card { card: Box<Card> },
    /// Updates live voice-confirmation state/hint on an existing confirm card.
    ConfirmStatus {
        id: String,
        listening: bool,
        #[serde(skip_serializing_if = "Option::is_none")]
        hint: Option<String>,
    },
    DismissCard { id: String },
    ClearCards,
    /// Clears non-confirm cards from the previous turn while keeping active confirmations.
    ClearStaleCards,
    /// Legacy mic RMS level 0..1 (live levels emit on `chief:audio-level`).
    #[allow(dead_code)]
    Level { rms: f32 },
    VoiceCapture { active: bool },
    /// Subtle breathing mic indicator during the post-answer conversational follow-up window.
    FollowUp { active: bool },
    /// Subtle indicator when a hold-to-talk whisper turn triggers silent HUD-only replies.
    WhisperMode { active: bool },
    /// Subtle indicator when Chief captured the active window or screen for the current turn.
    ScreenCaptured {
        active: bool,
        #[serde(skip_serializing_if = "Option::is_none")]
        label: Option<String>,
    },
    Mic { enabled: bool },
    /// Always-On top-orb visual state (`"off" | "listening" | "paused"`).
    AlwaysOn {
        state: &'static str,
        #[serde(skip_serializing_if = "Option::is_none")]
        reason: Option<&'static str>,
    },
    Spend { today_cents: f64 },
    DismissCaption,
    Notice { text: String },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CardSource {
    pub label: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Card {
    pub id: String,
    #[serde(default)]
    pub collapsed: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<CardSource>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub refresh_prompt: Option<String>,
    #[serde(flatten)]
    pub body: CardBody,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CardBody {
    List {
        title: String,
        badge: Option<String>,
        rows: Vec<ListRow>,
        actions: Vec<Action>,
    },
    Detail {
        title: String,
        subtitle: Option<String>,
        body: String,
        section: Option<Section>,
        actions: Vec<Action>,
    },
    Agenda {
        title: String,
        badge: Option<String>,
        groups: Vec<AgendaGroup>,
    },
    Confirm {
        title: String,
        summary: String,
        /// Optional command / payload preview shown monospace.
        detail: Option<String>,
        /// Optional expandable preview (e.g., script source or playbook markdown).
        #[serde(skip_serializing_if = "Option::is_none")]
        section: Option<Box<Section>>,
        primary: Action,
        secondary: Action,
    },
    Weather(Box<WeatherCard>),
    MessageList(Box<MessageListCard>),
    MessageDetail(Box<MessageDetailCard>),
    Article(Box<ArticleCard>),
    Custom(Box<CustomCard>),
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CardLinkAction {
    pub label: String,
    #[serde(default)]
    pub style: ActionStyle,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WeatherCard {
    pub title: String,
    pub location: String,
    pub condition: String,
    /// Backdrop category: clear_day, clear_night, cloudy, rain, snow, storm, fog
    pub sky: String,
    pub is_day: bool,
    pub temp_c: f64,
    pub feels_like_c: f64,
    pub high_c: f64,
    pub low_c: f64,
    pub wind_kmh: f64,
    pub humidity_pct: Option<u8>,
    pub hourly: Vec<WeatherHour>,
    pub daily: Vec<WeatherDay>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WeatherHour {
    pub label: String,
    pub temp_c: f64,
    pub precip_pct: u8,
    pub sky: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WeatherDay {
    pub label: String,
    pub low_c: f64,
    pub high_c: f64,
    pub precip_pct: u8,
    pub sky: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MessageListCard {
    pub title: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub badge: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub app: Option<String>,
    pub items: Vec<MessageItem>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MessageItem {
    pub sender: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub subject: Option<String>,
    pub preview: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timestamp: Option<String>,
    #[serde(default)]
    pub unread: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MessageDetailCard {
    pub title: String,
    pub sender: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sender_meta: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timestamp: Option<String>,
    pub subject: String,
    pub body: String,
    #[serde(default)]
    pub actions: Vec<CardLinkAction>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ArticleCard {
    pub title: String,
    pub headline: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub published: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub read_time: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    #[serde(default)]
    pub takeaways: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub excerpt: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CustomCard {
    pub title: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub subtitle: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub badge: Option<String>,
    #[serde(default)]
    pub metrics: Vec<MetricTile>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chart: Option<MiniChart>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub table: Option<CardTable>,
    #[serde(default)]
    pub sections: Vec<CustomSection>,
    #[serde(default)]
    pub actions: Vec<CardLinkAction>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MetricTile {
    pub label: String,
    pub value: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub delta: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tone: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MiniChart {
    /// `"bars"` or `"sparkline"`
    pub kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    pub values: Vec<f64>,
    #[serde(default)]
    pub labels: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CardTable {
    pub headers: Vec<String>,
    pub rows: Vec<Vec<String>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CustomSection {
    pub label: String,
    #[serde(default)]
    pub open: bool,
    #[serde(default)]
    pub bullets: Vec<String>,
    #[serde(default)]
    pub kv: Vec<(String, String)>,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct ListRow {
    pub title: String,
    pub meta: Option<String>,
    pub action: Option<Action>,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Section {
    pub label: String,
    pub body: String,
    pub format: SectionFormat,
}

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SectionFormat {
    #[allow(dead_code)] // Used for prose sections supplied by Phase 2 tools.
    Text,
    Log,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct AgendaGroup {
    pub label: String,
    pub slots: Vec<AgendaSlot>,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct AgendaSlot {
    pub time: String,
    pub title: String,
    pub meta: Option<String>,
    pub action: Option<Action>,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Action {
    pub id: String,
    pub label: String,
    pub style: ActionStyle,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ActionStyle {
    Primary,
    #[default]
    Secondary,
    Danger,
}

impl Action {
    pub fn new(id: &str, label: &str, style: ActionStyle) -> Self {
        Self { id: id.into(), label: label.into(), style }
    }
}

pub const CONFIRM_YES: &str = "confirm.yes";
pub const CONFIRM_NO: &str = "confirm.no";

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

pub fn new_card_id(prefix: &str) -> String {
    format!("{prefix}-{}", NEXT_ID.fetch_add(1, Ordering::Relaxed))
}

static CAPTION_VISIBLE: AtomicBool = AtomicBool::new(false);

pub fn set_caption_visible(visible: bool) {
    CAPTION_VISIBLE.store(visible, Ordering::Release);
}

pub fn caption_visible() -> bool {
    CAPTION_VISIBLE.load(Ordering::Acquire)
}

pub fn emit<R: Runtime>(app: &AppHandle<R>, ev: ChiefEvent) {
    match &ev {
        ChiefEvent::Assistant { delta, reset } => {
            crate::os::overlay::stream_reply(app, delta.clone(), *reset);
        }
        ChiefEvent::DismissCaption => {
            crate::os::overlay::clear_reply(app);
        }
        ChiefEvent::State { phase, .. } => {
            if *phase == Phase::Listening {
                crate::os::overlay::clear_reply(app);
            } else if *phase == Phase::Idle {
                crate::os::overlay::hide_cursor(app);
            }
        }
        ChiefEvent::ConfirmStatus { id, listening, hint } => {
            crate::os::confirm_panel::update_status(app, id, *listening, hint.clone());
        }
        _ => {}
    }
    if let Err(e) = app.emit_to(HUD_LABEL, EVENT, &ev) {
        tracing::warn!("emit failed: {e}");
    }
}

/// Emits a streaming assistant delta routed either to a specific anchored element annotation
/// (`anchor_id = Some(id)`, never duplicating in the top-center floating overlay) or to the
/// regular floating overlay (`anchor_id = None`). Always notifies the HUD pill state channel.
pub fn emit_assistant_for_anchor<R: Runtime>(
    app: &AppHandle<R>,
    delta: String,
    reset: bool,
    anchor_id: Option<&str>,
) {
    if let Some(id) = anchor_id {
        let _ = crate::os::overlay::stream_anchored_reply(app, id, delta.clone(), reset);
    } else {
        crate::os::overlay::stream_reply(app, delta.clone(), reset);
    }
    let ev = ChiefEvent::Assistant { delta, reset };
    if let Err(e) = app.emit_to(HUD_LABEL, EVENT, &ev) {
        tracing::warn!("emit failed: {e}");
    }
}

/// Emits `ChiefEvent::Assistant` only to the HUD window (used when an anchored reply already
/// rendered its complete text directly in `begin_anchored_reply`).
pub fn emit_assistant_hud_only<R: Runtime>(app: &AppHandle<R>, delta: String, reset: bool) {
    let ev = ChiefEvent::Assistant { delta, reset };
    if let Err(e) = app.emit_to(HUD_LABEL, EVENT, &ev) {
        tracing::warn!("emit failed: {e}");
    }
}

pub fn emit_state<R: Runtime>(app: &AppHandle<R>, phase: Phase) {
    emit(app, ChiefEvent::State { phase, label: phase.label() });
}

#[derive(Serialize)]
struct PartialTranscriptPayload {
    text: String,
}

#[derive(Serialize)]
struct AudioLevelPayload {
    level: f32,
}

pub fn emit_partial_transcript<R: Runtime>(app: &AppHandle<R>, text: String) {
    if let Err(e) = app.emit_to(
        HUD_LABEL,
        TRANSCRIPT_PARTIAL_EVENT,
        &PartialTranscriptPayload { text },
    ) {
        tracing::warn!("emit partial transcript failed: {e}");
    }
}

#[derive(Serialize)]
struct TextInputPayload {
    open: bool,
}

#[derive(Serialize)]
struct RegionPayload {
    id: Option<String>,
    thumbnail: Option<String>,
    width: Option<u32>,
    height: Option<u32>,
}

pub fn emit_text_input<R: Runtime>(app: &AppHandle<R>, open: bool) {
    if let Err(e) = app.emit_to(HUD_LABEL, TEXT_INPUT_EVENT, &TextInputPayload { open }) {
        tracing::warn!("emit text input failed: {e}");
    }
}

pub fn emit_region<R: Runtime>(
    app: &AppHandle<R>,
    preview: Option<(String, String, u32, u32)>,
) {
    let payload = match preview {
        Some((id, thumbnail, width, height)) => RegionPayload {
            id: Some(id),
            thumbnail: Some(thumbnail),
            width: Some(width),
            height: Some(height),
        },
        None => RegionPayload {
            id: None,
            thumbnail: None,
            width: None,
            height: None,
        },
    };
    if let Err(e) = app.emit_to(HUD_LABEL, REGION_EVENT, &payload) {
        tracing::warn!("emit region failed: {e}");
    }
}

pub fn emit_audio_level<R: Runtime>(app: &AppHandle<R>, level: f32) {
    let level = if level.is_finite() {
        level.clamp(0.0, 1.0)
    } else {
        0.0
    };
    if let Err(e) = app.emit_to(HUD_LABEL, AUDIO_LEVEL_EVENT, &AudioLevelPayload { level }) {
        tracing::warn!("emit audio level failed: {e}");
    }
}

// ---------------------------------------------------------------- confirmations

/// Pending confirmations. Card buttons and voice ("yes"/"да") both resolve
/// through `resolve` / `resolve_latest`, so there is exactly one code path.
#[derive(Default)]
pub struct Confirmations {
    pending: Mutex<Vec<(String, Sender<bool>)>>,
}

impl Confirmations {
    pub fn register(&self, card_id: String, tx: Sender<bool>) {
        self.lock().push((card_id, tx));
    }

    /// Resolves a specific confirm card. Returns false if it was not pending.
    pub fn resolve(&self, card_id: &str, approved: bool) -> bool {
        let mut p = self.lock();
        match p.iter().position(|(id, _)| id == card_id) {
            Some(i) => {
                let (_, tx) = p.remove(i);
                let _ = tx.send(approved);
                true
            }
            None => false,
        }
    }

    pub fn latest_id(&self) -> Option<String> {
        self.lock().last().map(|(id, _)| id.clone())
    }

    pub fn is_pending(&self, card_id: &str) -> bool {
        self.lock().iter().any(|(id, _)| id == card_id)
    }

    pub fn any_pending(&self) -> bool {
        !self.lock().is_empty()
    }

    /// Resolves the most recent pending confirmation (CLI path).
    pub fn resolve_latest(&self, approved: bool) -> Option<String> {
        let (id, tx) = self.lock().pop()?;
        let _ = tx.send(approved);
        Some(id)
    }

    /// Rejects everything (kill-switch). Returns resolved card ids.
    pub fn reject_all(&self) -> Vec<String> {
        self.lock()
            .drain(..)
            .map(|(id, tx)| {
                let _ = tx.send(false);
                id
            })
            .collect()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Vec<(String, Sender<bool>)>> {
        self.pending.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// Generic (non-confirm) card action handlers, keyed by card id. Phase 2 tools
/// register closures here; Phase 1 only logs.
#[derive(Default)]
pub struct CardActions {
    #[allow(clippy::type_complexity)]
    handlers: Mutex<HashMap<String, Box<dyn Fn(&str) + Send + Sync>>>,
}

impl CardActions {
    #[allow(dead_code)] // registered by tools in Phase 2
    pub fn register(&self, card_id: String, f: impl Fn(&str) + Send + Sync + 'static) {
        self.handlers.lock().unwrap_or_else(|e| e.into_inner()).insert(card_id, Box::new(f));
    }

    pub fn dispatch(&self, card_id: &str, action_id: &str) -> bool {
        let h = self.handlers.lock().unwrap_or_else(|e| e.into_inner());
        match h.get(card_id) {
            Some(f) => {
                f(action_id);
                true
            }
            None => false,
        }
    }

    pub fn forget(&self, card_id: &str) {
        self.handlers.lock().unwrap_or_else(|e| e.into_inner()).remove(card_id);
    }
}

// ---------------------------------------------------------------- window geometry

/// Computes the maximum comfortable HUD window height (in logical points), clamped to
/// `<= 55%` of the active display height and the available work area below `margin_top`.
pub fn compute_hud_height_cap(
    display_height_pt: f64,
    work_area_height_pt: f64,
    margin_top: f64,
) -> f64 {
    let display_limit = display_height_pt * HUD_MAX_DISPLAY_HEIGHT_RATIO;
    let work_area_limit = work_area_height_pt - margin_top;
    display_limit
        .min(work_area_limit)
        .floor()
        .max(COMPACT_HEIGHT)
}

/// Pure testable decision mirroring `ui/app.js`'s rendered-height `Show More` policy:
/// - Never collapses or shows `Show More` while a response is actively streaming.
/// - After completion, keeps short & medium answers (`<= 440px` rendered height, or `<= 260px`
///   when cards are shown below, capped by `display_height_pt * 0.55`) fully expanded with no toggle.
/// - Shows `Show More` ONLY for genuinely long multi-paragraph outputs exceeding that threshold.
#[cfg_attr(not(test), allow(dead_code))]
pub fn should_collapse_assistant_reply(
    rendered_height_px: f64,
    is_streaming: bool,
    has_cards: bool,
    display_height_pt: f64,
) -> (bool, f64) {
    let base_cap = if has_cards {
        260.0
    } else {
        ASSISTANT_COLLAPSE_THRESHOLD_PX
    };
    let display_cap = (display_height_pt * HUD_MAX_DISPLAY_HEIGHT_RATIO - 110.0).max(200.0);
    let threshold = base_cap.min(display_cap);
    if is_streaming || !rendered_height_px.is_finite() {
        return (false, threshold);
    }
    (rendered_height_px > threshold + 6.0, threshold)
}

pub fn window_width(expanded: bool, caption_width: f64) -> f64 {
    (if expanded { caption_width } else { PILL_WIDTH }) + SHADOW_PAD * 2.0
}

pub fn pill_origin(
    work_x: i32,
    work_y: i32,
    work_width_px: u32,
    window_width_pt: f64,
    margin_top: f64,
    scale: f64,
) -> (i32, i32) {
    let width_px = (window_width_pt * scale).round() as i32;
    let x = work_x + (work_width_px as i32 - width_px) / 2;
    let y = work_y + ((margin_top - SHADOW_PAD).max(0.0) * scale).round() as i32;
    (x, y)
}

pub fn place<R: Runtime>(
    win: &WebviewWindow<R>,
    width: f64,
    height: f64,
    margin_top: f64,
) -> Option<f64> {
    let monitor = win.current_monitor().ok().flatten().or_else(|| win.primary_monitor().ok().flatten())?;
    let scale = monitor.scale_factor();
    let work_area = monitor.work_area();
    let max_height = compute_hud_height_cap(
        monitor.size().height as f64 / scale,
        work_area.size.height as f64 / scale,
        margin_top,
    );
    // Add a small 4pt safety cushion so bottom line descenders/padding are never clipped.
    let padded = if height > COMPACT_HEIGHT + 1.0 {
        height + 4.0
    } else {
        height
    };
    let height = padded.ceil().clamp(COMPACT_HEIGHT, max_height);

    let _ = win.set_size(LogicalSize::new(width, height));
    let (x, y) = pill_origin(
        work_area.position.x,
        work_area.position.y,
        work_area.size.width,
        width,
        margin_top,
        scale,
    );
    let _ = win.set_position(PhysicalPosition::new(x, y));
    Some(max_height)
}

pub fn hud<R: Runtime>(app: &AppHandle<R>) -> Option<WebviewWindow<R>> {
    app.get_webview_window(HUD_LABEL)
}

// ---------------------------------------------------------------- debug samples

/// Sample turn + one card of each type, for visual QA (debug shortcut / tray).
pub fn sample_events() -> Vec<ChiefEvent> {
    use ActionStyle::*;
    vec![
        ChiefEvent::ClearCards,
        ChiefEvent::Transcript { text: "Что у меня сегодня? Any PRs waiting for review?".into(), is_final: true },
        ChiefEvent::Assistant {
            delta: "Design sync через 12 минут. Два pull request ждут ревью."
                .into(),
            reset: true,
        },
        ChiefEvent::Card {
            card: Box::new(Card {
                id: new_card_id("agenda"),
                collapsed: false,
                source: Some(CardSource { label: "Calendar".into(), url: None }),
                refresh_prompt: None,
                body: CardBody::Agenda {
                    title: "Today".into(),
                    badge: Some("3".into()),
                    groups: vec![
                        AgendaGroup {
                            label: "Morning".into(),
                            slots: vec![AgendaSlot {
                                time: "10:00".into(),
                                title: "Design sync".into(),
                                meta: Some("Google Meet · 30 min".into()),
                                action: Some(Action::new("join", "Join call", Primary)),
                            }],
                        },
                        AgendaGroup {
                            label: "Afternoon".into(),
                            slots: vec![
                                AgendaSlot {
                                    time: "14:30".into(),
                                    title: "1:1 with Maria".into(),
                                    meta: Some("Zoom · 25 min".into()),
                                    action: Some(Action::new("join", "Join call", Secondary)),
                                },
                                AgendaSlot {
                                    time: "17:00".into(),
                                    title: "Release decision".into(),
                                    meta: Some("Room 4B".into()),
                                    action: None,
                                },
                            ],
                        },
                    ],
                },
            }),
        },
        ChiefEvent::Card {
            card: Box::new(Card {
                id: new_card_id("list"),
                collapsed: false,
                source: None,
                refresh_prompt: None,
                body: CardBody::List {
                    title: "Review requests".into(),
                    badge: Some("2".into()),
                    rows: vec![
                        ListRow {
                            title: "chief#14 · Streaming TTS backpressure".into(),
                            meta: Some("+212 −40 · 2h ago".into()),
                            action: Some(Action::new("open", "Open PR", Secondary)),
                        },
                        ListRow {
                            title: "ai-core#88 · Weekly retro command".into(),
                            meta: Some("+96 −3 · yesterday".into()),
                            action: Some(Action::new("open", "Open PR", Secondary)),
                        },
                    ],
                    actions: vec![
                        Action::new("open_all", "Open both PRs", Primary),
                        Action::new("later", "Later", Secondary),
                    ],
                },
            }),
        },
        ChiefEvent::Card {
            card: Box::new(Card {
                id: new_card_id("detail"),
                collapsed: true,
                source: None,
                refresh_prompt: None,
                body: CardBody::Detail {
                    title: "Build failed on main".into(),
                    subtitle: Some("CI · 4 min ago".into()),
                    body: "error[E0599]: no method named `emit_to` found for reference `&App` in the current scope."
                        .into(),
                    section: Some(Section {
                        label: "Full log".into(),
                        format: SectionFormat::Log,
                        body: "   Compiling chief v0.1.0\n error[E0599]: no method named `emit_to`\n  --> src/hud.rs:42:9\n   |\n42 |     app.emit_to(\"hud\", EVENT, &ev)\n   |         ^^^^^^^ method not found"
                            .into(),
                    }),
                    actions: vec![
                        Action::new("rerun", "Rerun build", Primary),
                        Action::new("copy", "Copy error", Secondary),
                    ],
                },
            }),
        },
        ChiefEvent::Card {
            card: Box::new(Card {
                id: new_card_id("confirm"),
                collapsed: false,
                source: None,
                refresh_prompt: None,
                body: CardBody::Confirm {
                    title: "Clean up merged branches".into(),
                    summary: "These local branches in Chief are already merged into main.".into(),
                    detail: Some("git branch -d feat/hud-layout fix/tray-label docs/setup test/card-actions".into()),
                    section: None,
                    primary: Action::new(CONFIRM_YES, "Delete 4 branches", Danger),
                    secondary: Action::new(CONFIRM_NO, "Cancel", Secondary),
                },
            }),
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn state_event_shape() {
        let v = serde_json::to_value(ChiefEvent::State { phase: Phase::Listening, label: Phase::Listening.label() })
            .unwrap();
        assert_eq!(v, json!({"type": "state", "phase": "listening", "label": "Hearing you"}));
        let stale = serde_json::to_value(ChiefEvent::ClearStaleCards).unwrap();
        assert_eq!(stale, json!({"type": "clear_stale_cards"}));
        let cs = serde_json::to_value(ChiefEvent::ConfirmStatus {
            id: "confirm-1".into(),
            listening: true,
            hint: None,
        })
        .unwrap();
        assert_eq!(cs, json!({"type": "confirm_status", "id": "confirm-1", "listening": true}));
        let sc = serde_json::to_value(ChiefEvent::ScreenCaptured {
            active: true,
            label: Some("Chrome".into()),
        })
        .unwrap();
        assert_eq!(sc, json!({"type": "screen_captured", "active": true, "label": "Chrome"}));
    }

    #[test]
    fn card_is_flattened_with_kind_tag() {
        let card = Card {
            id: "c1".into(),
            collapsed: false,
            source: None,
            refresh_prompt: None,
            body: CardBody::Confirm {
                title: "t".into(),
                summary: "s".into(),
                detail: None,
                section: None,
                primary: Action::new(CONFIRM_YES, "Yes", ActionStyle::Danger),
                secondary: Action::new(CONFIRM_NO, "No", ActionStyle::Secondary),
            },
        };
        let v = serde_json::to_value(ChiefEvent::Card { card: Box::new(card) }).unwrap();
        assert_eq!(v["type"], "card");
        assert_eq!(v["card"]["id"], "c1");
        assert_eq!(v["card"]["kind"], "confirm");
        assert_eq!(v["card"]["primary"]["style"], "danger");
    }

    #[test]
    fn samples_cover_all_four_card_kinds() {
        let kinds: std::collections::BTreeSet<String> = sample_events()
            .into_iter()
            .filter_map(|e| match e {
                ChiefEvent::Card { card } => Some(serde_json::to_value(card).unwrap()["kind"].as_str()?.to_owned()),
                _ => None,
            })
            .collect();
        assert_eq!(kinds.into_iter().collect::<Vec<_>>(), ["agenda", "confirm", "detail", "list"]);
    }

    #[test]
    fn confirmations_resolve_by_id_latest_and_all() {
        let c = Confirmations::default();
        let (t1, r1) = tokio::sync::oneshot::channel();
        let (t2, r2) = tokio::sync::oneshot::channel();
        let (t3, r3) = tokio::sync::oneshot::channel();
        c.register("a".into(), t1);
        c.register("b".into(), t2);
        c.register("c".into(), t3);
        assert!(c.resolve("a", true));
        assert!(!c.resolve("a", true), "already resolved");
        assert!(r1.blocking_recv().unwrap());
        assert_eq!(c.resolve_latest(true).as_deref(), Some("c"));
        assert!(r3.blocking_recv().unwrap());
        assert_eq!(c.reject_all(), vec!["b".to_string()]);
        assert!(!r2.blocking_recv().unwrap());
    }

    #[test]
    fn card_actions_dispatch() {
        let a = CardActions::default();
        let hits = std::sync::Arc::new(Mutex::new(Vec::new()));
        let h = hits.clone();
        a.register("x".into(), move |act| h.lock().unwrap().push(act.to_string()));
        assert!(a.dispatch("x", "open"));
        assert!(!a.dispatch("y", "open"));
        a.forget("x");
        assert!(!a.dispatch("x", "open"));
        assert_eq!(*hits.lock().unwrap(), vec!["open"]);
    }

    #[test]
    fn pill_is_centered_under_the_menu_bar_and_widens_for_captions() {
        assert_eq!(window_width(false, 400.0), PILL_WIDTH + 16.0);
        assert_eq!(window_width(true, 400.0), 416.0);
        let (x, y) = pill_origin(0, 48, 3024, window_width(false, 400.0), 10.0, 2.0);
        let compact_px = ((PILL_WIDTH + 16.0) * 2.0).round() as i32;
        assert_eq!(x, (3024 - compact_px) / 2);
        assert_eq!(x + compact_px / 2, 3024 / 2, "window center sits on the display center");
        assert_eq!(y, 48 + 4, "10pt gap minus the 8pt shadow margin");
        let (x2, y2) = pill_origin(-1920, 25, 1920, 416.0, 0.0, 1.0);
        assert_eq!((x2, y2), (-1920 + 752, 25));
    }

    #[test]
    fn hud_height_cap_clamps_to_55_percent_of_display() {
        // 14" MacBook Pro logical height 982pt: 55% = 540.1 -> 540pt
        assert_eq!(compute_hud_height_cap(982.0, 945.0, 12.0), 540.0);
        // Large 1440pt display: 55% = 792pt
        assert_eq!(compute_hud_height_cap(1440.0, 1410.0, 12.0), 792.0);
        // Tight work area wins if smaller than 55%
        assert_eq!(compute_hud_height_cap(1000.0, 420.0, 20.0), 400.0);
    }

    #[test]
    fn assistant_reply_never_collapses_while_streaming_or_under_440px() {
        // Streaming never collapses regardless of height.
        let (collapsed, _) = should_collapse_assistant_reply(620.0, true, false, 1080.0);
        assert!(!collapsed, "streaming text must never be hidden behind Show More");

        // Normal 6–15 line replies (~120..440px) never collapse after streaming ends.
        assert!(!should_collapse_assistant_reply(180.0, false, false, 1080.0).0);
        assert!(!should_collapse_assistant_reply(440.0, false, false, 1080.0).0);

        // Truly long multi-paragraph output (> 446px) collapses cleanly on a 1080pt display.
        let (collapsed, threshold) = should_collapse_assistant_reply(560.0, false, false, 1080.0);
        assert!(collapsed);
        assert_eq!(threshold, ASSISTANT_COLLAPSE_THRESHOLD_PX);

        // When cards are present, threshold tightens to 260px so cards stay visible.
        assert!(!should_collapse_assistant_reply(220.0, false, true, 1080.0).0);
        assert!(should_collapse_assistant_reply(320.0, false, true, 1080.0).0);
    }
}
