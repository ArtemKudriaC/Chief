//! HUD protocol: every UI update is a typed `ChiefEvent` emitted on `chief:event`.
//! Cards are structured data rendered by `ui/app.js` — never LLM-generated HTML.

use serde::Serialize;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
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
pub const COMPACT_HEIGHT: f64 = 54.0;

// ---------------------------------------------------------------- protocol

#[derive(Debug, Clone, Serialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ChiefEvent {
    State { phase: Phase, label: &'static str },
    /// User transcript (partial while hearing, `is_final` once STT settles).
    Transcript { text: String, is_final: bool },
    /// Streaming assistant text; `reset` starts a new turn.
    Assistant { delta: String, reset: bool },
    /// Clickable citation URLs rendered in a compact footer row below the reply.
    Sources { urls: Vec<String> },
    Card { card: Card },
    DismissCard { id: String },
    ClearCards,
    /// Legacy mic RMS level 0..1 (live levels emit on `chief:audio-level`).
    #[allow(dead_code)]
    Level { rms: f32 },
    VoiceCapture { active: bool },
    Mic { enabled: bool },
    Spend { today_cents: f64 },
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Card {
    pub id: String,
    #[serde(default)]
    pub collapsed: bool,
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

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ActionStyle {
    Primary,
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

pub fn emit<R: Runtime>(app: &AppHandle<R>, ev: ChiefEvent) {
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

/// Pins the HUD to the work area's top-right and returns the display height cap in points.
pub fn place<R: Runtime>(
    win: &WebviewWindow<R>,
    width: f64,
    height: f64,
    margin_top: f64,
    margin_right: f64,
) -> Option<f64> {
    let monitor = win.current_monitor().ok().flatten().or_else(|| win.primary_monitor().ok().flatten())?;
    let scale = monitor.scale_factor();
    let work_area = monitor.work_area();
    let display_limit = monitor.size().height as f64 / scale * 0.7;
    let work_area_limit = work_area.size.height as f64 / scale - margin_top;
    let max_height = display_limit.min(work_area_limit).floor().max(COMPACT_HEIGHT);
    let height = height.ceil().clamp(COMPACT_HEIGHT, max_height);

    let _ = win.set_size(LogicalSize::new(width, height));
    let x = work_area.position.x + work_area.size.width as i32 - ((width + margin_right) * scale).round() as i32;
    let y = work_area.position.y + (margin_top * scale).round() as i32;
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
            card: Card {
                id: new_card_id("agenda"),
                collapsed: false,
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
            },
        },
        ChiefEvent::Card {
            card: Card {
                id: new_card_id("list"),
                collapsed: false,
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
            },
        },
        ChiefEvent::Card {
            card: Card {
                id: new_card_id("detail"),
                collapsed: true,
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
            },
        },
        ChiefEvent::Card {
            card: Card {
                id: new_card_id("confirm"),
                collapsed: false,
                body: CardBody::Confirm {
                    title: "Clean up merged branches".into(),
                    summary: "These local branches in Chief are already merged into main.".into(),
                    detail: Some("git branch -d feat/hud-layout fix/tray-label docs/setup test/card-actions".into()),
                    section: None,
                    primary: Action::new(CONFIRM_YES, "Delete 4 branches", Danger),
                    secondary: Action::new(CONFIRM_NO, "Cancel", Secondary),
                },
            },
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
    }

    #[test]
    fn card_is_flattened_with_kind_tag() {
        let card = Card {
            id: "c1".into(),
            collapsed: false,
            body: CardBody::Confirm {
                title: "t".into(),
                summary: "s".into(),
                detail: None,
                section: None,
                primary: Action::new(CONFIRM_YES, "Yes", ActionStyle::Danger),
                secondary: Action::new(CONFIRM_NO, "No", ActionStyle::Secondary),
            },
        };
        let v = serde_json::to_value(ChiefEvent::Card { card }).unwrap();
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
}
