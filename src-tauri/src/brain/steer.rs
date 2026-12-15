//! Speech-Onset Freeze, Partial-STT Local Reflexes (`< 40ms`, `0` tokens), Speculative Early
//! Dispatch classification, and Steerable Execution (`Job::Steer`) for mid-task GUI corrections.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};
use tauri::{AppHandle, Manager};

use crate::hud::{self, ChiefEvent};
use crate::os::{ax, overlay};
use crate::state::AppState;
use crate::tools::{screen_index, sequence};

/// High-priority short commands intercepted directly from partial `sherpa-onnx` / STT tokens
/// in `< 40ms` with `0` cloud tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PartialReflex {
    /// `"стоп"` / `"стой"` / `"отмена"` / `"stop"` / `"cancel"` -> immediate `Job::Abort` + clear overlay.
    Abort,
    /// `"убери рамку"` / `"убери подсветку"` / `"clear"` -> immediate `overlay_clear`.
    ClearOverlay,
    /// `"жми туда"` / `"нажми туда"` / `"кликни"` / `"click it"` when exactly ONE highlight is active.
    ClickHighlighted,
    /// `"откати"` / `"верни назад"` / `"undo"` -> physical ANSI `Cmd+Z` to `LastActionJournal.target_pid`.
    UndoLastAction,
}

/// Steering signal delivered to an active `ui_act_sequence` turn paused by Speech-Onset Freeze.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SteerDecision {
    Correction { instruction: String },
    UnrelatedAbort,
}

/// Minimum stability window (`>= 80ms`) and consecutive frame count (`2`) before a reversible
/// Partial-STT Fast-Path command commits during speech.
pub const PARTIAL_FAST_PATH_STABILITY_MS: u64 = 80;
/// Short VAD pause (`170ms`) before launching a cancellable speculative fast-tier Anthropic request.
pub const SPECULATIVE_PAUSE_MS: u64 = 170;

/// Debouncer ensuring a Partial-STT Fast-Path command only fires after 2 consecutive identical
/// partial matches spanning at least `80ms`.
#[derive(Default, Debug)]
pub struct PartialFastPathDebouncer {
    pending_key: Option<String>,
    first_seen: Option<Instant>,
    count: usize,
    committed_key: Option<String>,
}

impl PartialFastPathDebouncer {
    /// Records an observed partial Fast-Path key at timestamp `now`.
    /// Returns `true` exactly once when 2+ consecutive identical keys span `>= 80ms`.
    pub fn observe(&mut self, key: &str, now: Instant) -> bool {
        if self.committed_key.as_deref() == Some(key) {
            return false;
        }
        if self.pending_key.as_deref() == Some(key) {
            self.count += 1;
            let elapsed = self
                .first_seen
                .map(|t| now.saturating_duration_since(t))
                .unwrap_or_default();
            if self.count >= 2 && elapsed >= Duration::from_millis(PARTIAL_FAST_PATH_STABILITY_MS) {
                self.committed_key = Some(key.to_owned());
                return true;
            }
            false
        } else {
            self.pending_key = Some(key.to_owned());
            self.first_seen = Some(now);
            self.count = 1;
            false
        }
    }

    pub fn reset(&mut self) {
        self.pending_key = None;
        self.first_seen = None;
        self.count = 0;
        self.committed_key = None;
    }
}

/// Record of a reversible read-only Fast-Path action already committed during partial STT,
/// preventing double-execution when the final VAD transcript arrives while still allowing
/// multi-step continuations (`"Переключись в Telegram и просканируй Wishes"`) to run in Claude.
#[derive(Clone, Debug)]
pub struct CommittedPartialFastPath {
    pub plan_key: String,
    pub partial_text: String,
    pub reply: String,
    pub committed_at: Instant,
}

/// Output of a speculative Round-1 Anthropic prefetch (held cleanly with zero mutating side effects
/// until final transcript confirms identical).
pub struct SpeculativePrefetchOutcome {
    pub reply: crate::brain::anthropic::StreamReply,
    pub model: crate::brain::Model,
    pub screen_index_attached: bool,
    pub live_index: Option<screen_index::ScreenIndex>,
    pub attached_image_frame: Option<crate::os::coords::ImageFrameGeometry>,
    pub ephemeral_ram_frame: Option<crate::os::live_capture::LiveFrame>,
    pub som_tags: Vec<screen_index::SomTag>,
    pub user_message: serde_json::Value,
    pub api_ttft_ms: u64,
}

struct ActiveSpeculation {
    partial_text: String,
    started_at: Instant,
    cancel: Arc<AtomicBool>,
    rx: tokio::sync::oneshot::Receiver<Result<SpeculativePrefetchOutcome, String>>,
}

/// Result of checking any in-flight speculative turn when the final transcript arrives.
pub enum SpeculativeTake {
    None,
    Matched {
        started_at: Instant,
        cancel: Arc<AtomicBool>,
        rx: tokio::sync::oneshot::Receiver<Result<SpeculativePrefetchOutcome, String>>,
    },
    Diverged,
}

struct SteerRuntime {
    sequence_running: AtomicBool,
    sequence_frozen: AtomicBool,
    last_reflex_at: Mutex<Option<Instant>>,
    steer_waiter: Mutex<Option<tokio::sync::oneshot::Sender<SteerDecision>>>,
    partial_debouncer: Mutex<PartialFastPathDebouncer>,
    committed_partial: Mutex<Option<CommittedPartialFastPath>>,
    partial_seq: AtomicU64,
    last_partial_norm: Mutex<String>,
    active_speculation: Mutex<Option<ActiveSpeculation>>,
}

impl Default for SteerRuntime {
    fn default() -> Self {
        Self {
            sequence_running: AtomicBool::new(false),
            sequence_frozen: AtomicBool::new(false),
            last_reflex_at: Mutex::new(None),
            steer_waiter: Mutex::new(None),
            partial_debouncer: Mutex::new(PartialFastPathDebouncer::default()),
            committed_partial: Mutex::new(None),
            partial_seq: AtomicU64::new(0),
            last_partial_norm: Mutex::new(String::new()),
            active_speculation: Mutex::new(None),
        }
    }
}

fn steer_runtime() -> &'static SteerRuntime {
    static RT: OnceLock<SteerRuntime> = OnceLock::new();
    RT.get_or_init(SteerRuntime::default)
}

/// RAII guard marking an active `ui_act_sequence` execution so VAD speech onset can freeze it
/// instantaneously (`Paused · Listening`) before the next atomic step.
pub struct SequenceFreezeGuard;

impl SequenceFreezeGuard {
    pub fn enter() -> Self {
        let rt = steer_runtime();
        rt.sequence_frozen.store(false, Ordering::Release);
        rt.sequence_running.store(true, Ordering::Release);
        Self
    }

    pub fn freeze_flag(&self) -> &'static AtomicBool {
        &steer_runtime().sequence_frozen
    }
}

impl Drop for SequenceFreezeGuard {
    fn drop(&mut self) {
        let rt = steer_runtime();
        rt.sequence_running.store(false, Ordering::Release);
        rt.sequence_frozen.store(false, Ordering::Release);
    }
}

/// Called instantaneously from VAD speech onset: if a `ui_act_sequence` is running, freezes it
/// before the next atomic step and emits `Paused · Listening` so zero stray clicks fire during
/// the VAD silence tail.
pub fn freeze_active_sequence_on_speech_onset(app: &AppHandle) -> bool {
    let rt = steer_runtime();
    if !rt.sequence_running.load(Ordering::Acquire) {
        return false;
    }
    if !rt.sequence_frozen.swap(true, Ordering::AcqRel) {
        tracing::info!("Speech-Onset Freeze paused active ui_act_sequence before next atomic step");
        hud::emit(
            app,
            ChiefEvent::Progress {
                text: "Paused · Listening".into(),
            },
        );
    }
    true
}

/// Registers a one-shot receiver for `Job::Steer` while a paused `ui_act_sequence` waits for the
/// user's mid-task voice correction.
pub fn register_steer_waiter() -> tokio::sync::oneshot::Receiver<SteerDecision> {
    let (tx, rx) = tokio::sync::oneshot::channel();
    *steer_runtime()
        .steer_waiter
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = Some(tx);
    rx
}

/// Clears any stale `Job::Steer` waiter.
pub fn clear_steer_waiter() {
    *steer_runtime()
        .steer_waiter
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = None;
}

/// Attempts to route a finalized user utterance as `Job::Steer` into a currently paused
/// `ui_act_sequence` turn.
/// - If the utterance is a mid-task correction (`"правее"`, `"не это, возьми ниже"`, `"сначала..."`),
///   delivers `SteerDecision::Correction` and returns `true` (caller skips starting a fresh turn!).
/// - If unrelated, delivers `SteerDecision::UnrelatedAbort` and returns `false` so a fresh turn runs.
pub fn try_deliver_steer(utterance: &str) -> bool {
    let waiter = steer_runtime()
        .steer_waiter
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take();
    let Some(tx) = waiter else {
        return false;
    };
    if is_steer_correction_utterance(utterance) {
        tracing::info!(utterance = %utterance, "Delivered Job::Steer correction to paused sequence");
        let _ = tx.send(SteerDecision::Correction {
            instruction: utterance.trim().to_owned(),
        });
        true
    } else {
        let _ = tx.send(SteerDecision::UnrelatedAbort);
        false
    }
}

/// Pure classifier detecting mid-task steering corrections vs. unrelated new requests.
pub fn is_steer_correction_utterance(text: &str) -> bool {
    let norm = text
        .trim()
        .trim_matches(|c: char| matches!(c, '.' | '!' | '?' | ','))
        .to_lowercase();
    if norm.is_empty() {
        return false;
    }
    const STEER_CUES: &[&str] = &[
        "правее",
        "левее",
        "ниже",
        "выше",
        "не это",
        "не туда",
        "не ту",
        "не тот",
        "возьми ниже",
        "возьми выше",
        "сначала",
        "другую",
        "другой",
        "вместо этого",
        "подожди",
        "нажми соседн",
        "чуть ",
        "right",
        "left",
        "lower",
        "higher",
        "not that",
        "instead",
        "wait",
        "first ",
        "try the other",
        "move ",
        "click the other",
    ];
    STEER_CUES.iter().any(|c| norm.contains(c))
}

/// Formats the `<user_steer>` injection message fed back into the active Claude tool loop.
pub fn build_steer_injection_message(
    paused_report: &str,
    user_steer: &str,
    fresh_screen_context: Option<&str>,
) -> String {
    let mut out = format!(
        "<user_steer>\nPaused sequence status:\n{paused_report}\n\nUser mid-task correction: {user_steer}\nAdapt immediately from the current screen state without repeating already-completed steps."
    );
    if let Some(ctx) = fresh_screen_context.map(str::trim).filter(|c| !c.is_empty()) {
        out.push_str("\n\nFresh screen state:\n");
        out.push_str(ctx);
    }
    out.push_str("\n</user_steer>");
    out
}

/// Pure, `< 1ms`, zero-token classifier for partial-STT local reflexes.
pub fn classify_partial_reflex(
    partial_text: &str,
    has_single_highlight: bool,
) -> Option<PartialReflex> {
    let norm = partial_text
        .trim()
        .trim_matches(|c: char| matches!(c, '.' | '!' | '?' | ',' | '…'))
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase();
    if norm.is_empty() || norm.split_whitespace().count() > 4 {
        return None;
    }

    const ABORT_CMDS: &[&str] = &[
        "стоп",
        "стой",
        "отмена",
        "хватит",
        "прекрати",
        "stop",
        "cancel",
        "abort",
    ];
    if ABORT_CMDS.contains(&norm.as_str()) {
        return Some(PartialReflex::Abort);
    }

    const CLEAR_CMDS: &[&str] = &[
        "убери рамку",
        "убери подсветку",
        "очисти экран",
        "clear",
        "clear overlay",
        "clear highlight",
    ];
    if CLEAR_CMDS.contains(&norm.as_str()) {
        return Some(PartialReflex::ClearOverlay);
    }

    const UNDO_CMDS: &[&str] = &[
        "откати",
        "откат",
        "верни назад",
        "отмени действие",
        "undo",
    ];
    if UNDO_CMDS.contains(&norm.as_str()) {
        return Some(PartialReflex::UndoLastAction);
    }

    if has_single_highlight {
        const CLICK_HL_CMDS: &[&str] = &[
            "жми туда",
            "нажми туда",
            "кликни",
            "кликни туда",
            "ткни туда",
            "click it",
            "click there",
            "press it",
        ];
        if CLICK_HL_CMDS.contains(&norm.as_str()) {
            return Some(PartialReflex::ClickHighlighted);
        }
    }

    None
}

/// Executes a matched partial-STT reflex locally in `< 40ms` (`0` cloud tokens).
/// Debounced per 900ms so repeated partial refreshes of the same word fire only once.
pub fn handle_partial_transcript_reflex(app: &AppHandle, partial_text: &str) -> bool {
    let single_hl = overlay::single_active_highlight();
    let Some(reflex) = classify_partial_reflex(partial_text, single_hl.is_some()) else {
        return false;
    };

    // Debounce to prevent firing twice on consecutive partial refreshes of the same utterance.
    {
        let mut last = steer_runtime()
            .last_reflex_at
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if last.is_some_and(|t| t.elapsed() < Duration::from_millis(900)) {
            return false;
        }
        *last = Some(Instant::now());
    }

    match reflex {
        PartialReflex::Abort => {
            tracing::info!(partial = %partial_text, "Partial-STT reflex: Abort (<40ms, 0 tokens)");
            overlay::clear_overlay(app);
            clear_steer_waiter();
            clear_partial_and_speculation_state();
            if let Some(state) = app.try_state::<AppState>() {
                state.interrupt_turn("partial_reflex");
            }
            hud::emit(
                app,
                ChiefEvent::Progress {
                    text: "Stopped".into(),
                },
            );
            true
        }
        PartialReflex::ClearOverlay => {
            tracing::info!(partial = %partial_text, "Partial-STT reflex: ClearOverlay (<40ms, 0 tokens)");
            overlay::clear_overlay(app);
            true
        }
        PartialReflex::ClickHighlighted => {
            let Some(hl) = single_hl else {
                return false;
            };
            // Preserve strict messaging-app safety: never click inside message history (>= 45%).
            let latest_idx = app
                .try_state::<screen_index::ScreenIndexStore>()
                .and_then(|s| s.latest());
            if let Some(ref idx) = latest_idx {
                if ax::is_messaging_app(&idx.app_name) && idx.window_rect.is_valid() {
                    let center = hl.rect.center();
                    let rel_x = (center.x - idx.window_rect.x) / idx.window_rect.width.max(1.0);
                    if idx.window_rect.contains_point(center) && rel_x >= 0.45 {
                        tracing::warn!(
                            rel_x,
                            "Partial-STT reflex ClickHighlighted blocked by messaging-app message-pane guardrail"
                        );
                        return false;
                    }
                }
            }
            let center = hl.rect.center();
            tracing::info!(
                partial = %partial_text,
                x = center.x.round(),
                y = center.y.round(),
                "Partial-STT reflex: ClickHighlighted (<40ms, 0 tokens)"
            );
            overlay::clear_overlay(app);
            std::thread::spawn(move || {
                if !ax::ax_press_at_point(center.x, center.y) {
                    #[cfg(target_os = "macos")]
                    {
                        use crate::os::desktop::with_input;
                        use enigo::{Button, Coordinate, Direction, Mouse};
                        let pt = (center.x.round() as i32, center.y.round() as i32);
                        crate::tools::gui::record_programmatic_move_start(pt);
                        let _ = with_input(move |input| {
                            let _ = input.0.move_mouse(pt.0, pt.1, Coordinate::Abs);
                            let _ = input.0.button(Button::Left, Direction::Click);
                            Ok(())
                        });
                        crate::tools::gui::record_programmatic_move_finish(pt);
                    }
                }
            });
            true
        }
        PartialReflex::UndoLastAction => {
            tracing::info!(partial = %partial_text, "Partial-STT reflex: UndoLastAction (<40ms, 0 tokens)");
            let app_clone = app.clone();
            std::thread::spawn(move || {
                if let Ok(msg) = sequence::undo_last_action() {
                    hud::emit(&app_clone, ChiefEvent::Progress { text: msg });
                }
            });
            true
        }
    }
}

/// Pure gate determining whether a partial STT transcript at a brief VAD pause (`>= 160ms`)
/// is syntactically complete enough for speculative fast-tier dispatch.
pub fn should_speculatively_dispatch(partial_text: &str, pause_ms: u64) -> bool {
    if pause_ms < 160 {
        return false;
    }
    let norm = partial_text.trim().to_lowercase();
    let words: Vec<&str> = norm.split_whitespace().collect();
    if words.len() < 2 || words.len() > 14 {
        return false;
    }
    // Never dispatch if the utterance ends on a dangling preposition/conjunction/article.
    const DANGLING_ENDINGS: &[&str] = &[
        "в", "на", "к", "с", "и", "или", "а", "но", "из", "от", "до", "для", "про", "что", "как",
        "где", "the", "a", "an", "to", "in", "on", "at", "for", "and", "or", "of", "with", "from",
    ];
    let last = words
        .last()
        .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()))
        .unwrap_or("");
    !(last.is_empty() || DANGLING_ENDINGS.contains(&last))
}

fn normalize_utterance_words(text: &str) -> Vec<String> {
    text.trim()
        .to_lowercase()
        .split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()).to_owned())
        .filter(|w| !w.is_empty())
        .collect()
}

/// Pure gate determining whether a finalized VAD transcript was already completely satisfied by
/// an earlier `partial_fast_path_committed` action (`true` => skip duplicate execution), OR
/// whether the user continued into a multi-step command (`"Переключись в Telegram и просканируй Wishes"`,
/// `false` => forward the full command smoothly to Claude).
pub fn should_skip_final_after_partial_commit(
    committed: &CommittedPartialFastPath,
    final_transcript: &str,
    now: Instant,
) -> bool {
    if now.saturating_duration_since(committed.committed_at) > Duration::from_secs(6) {
        return false;
    }
    let final_low = format!(" {} ", final_transcript.trim().to_lowercase());
    const CONTINUATION_CUES: &[&str] = &[
        " и ",
        " потом ",
        " затем ",
        " чтобы ",
        " просканируй",
        " собери",
        " сохрани",
        " прокрути",
        " пролистай",
        " прочитай",
        " найди ",
        " напиши",
        " отправь",
        " удали",
        " открой канал",
        " открой чат",
        " and ",
        " then ",
        " scan ",
        " scroll ",
        " read ",
        " click ",
        " collect ",
        " save ",
        " find ",
        " send ",
    ];
    if CONTINUATION_CUES.iter().any(|cue| final_low.contains(cue)) {
        return false;
    }

    let partial_words = normalize_utterance_words(&committed.partial_text);
    let final_words = normalize_utterance_words(final_transcript);
    if partial_words.is_empty() || final_words.is_empty() {
        return false;
    }
    // If the user added > 2 extra words, treat it as a longer follow-up/continuation.
    if final_words.len() > partial_words.len() + 2 {
        return false;
    }

    // Check that the leading verb/intent matches and the last partial token is either identical,
    // a prefix of the final token (`телегр` -> `телеграм`), or an RU/EN app alias of the same target.
    let prefix_len = partial_words.len().min(final_words.len());
    let mut matched_words = 0usize;
    for i in 0..prefix_len {
        let pw = &partial_words[i];
        let fw = &final_words[i];
        let is_alias_tail = i == prefix_len - 1
            && committed.plan_key.starts_with("switch_app:")
            && (committed.plan_key.contains(fw.as_str())
                || (fw == "telegram" && pw.starts_with("телег"))
                || (fw.starts_with("телег") && pw == "telegram"));
        if pw == fw || fw.starts_with(pw.as_str()) || pw.starts_with(fw.as_str()) || is_alias_tail {
            matched_words += 1;
        }
    }
    matched_words * 2 >= partial_words.len().max(final_words.len())
}

/// Strict Safety Hold invariant for speculative early dispatch:
/// - Before `final_confirmed == true`, NO click, type, `ui_act_sequence`, or mutating tool may execute.
/// - Pure read-only visual overlay tools (`overlay_highlight`, `overlay_callout`, `overlay_clear`)
///   are allowed to render immediately upon final confirmation without waiting for a second round.
#[cfg_attr(not(test), allow(dead_code))]
pub fn speculative_tool_allowed_before_final(
    tool_name: &str,
    action_class: crate::tools::ActionClass,
    final_confirmed: bool,
) -> bool {
    if final_confirmed {
        return true;
    }
    let _ = (tool_name, action_class);
    // Strict Safety Hold: zero tool side effects fire while the user is still speaking;
    // overlays execute immediately upon final transcript match, and mutating/click/type tools
    // remain gated until final confirmation.
    false
}

/// Returns `true` ONLY for pure read-only visual overlay tools eligible for immediate render
/// upon speculative final-transcript match.
#[cfg_attr(not(test), allow(dead_code))]
pub fn is_speculative_immediate_overlay_tool(tool_name: &str) -> bool {
    matches!(
        tool_name,
        "overlay_highlight" | "overlay_callout" | "overlay_clear"
    )
}

/// Pure matcher verifying whether a finalized VAD transcript matches the speculative partial
/// closely enough to reuse the in-flight Round-1 response without divergence.
pub fn speculative_transcript_matches_final(
    speculative_partial: &str,
    final_transcript: &str,
) -> bool {
    let p_words = normalize_utterance_words(speculative_partial);
    let f_words = normalize_utterance_words(final_transcript);
    if p_words.is_empty() || f_words.is_empty() {
        return false;
    }
    if p_words == f_words {
        return true;
    }
    // Reject if final utterance added new words/clauses or shrank materially.
    if f_words.len() != p_words.len() {
        return false;
    }
    let matching = p_words
        .iter()
        .zip(f_words.iter())
        .filter(|(pw, fw)| {
            pw == fw
                || (pw.chars().count() >= 4
                    && (fw.starts_with(pw.as_str()) || pw.starts_with(fw.as_str())))
        })
        .count();
    matching == p_words.len()
}

/// Clears debouncer and any stale committed partial Fast-Path / speculation state on abort.
pub fn clear_partial_and_speculation_state() {
    let rt = steer_runtime();
    rt.partial_debouncer
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .reset();
    *rt.committed_partial
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = None;
    rt.partial_seq.fetch_add(1, Ordering::AcqRel);
    rt.last_partial_norm
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clear();
    cancel_active_speculation("cleared");
}

/// Cancels any active speculative prefetch immediately via its atomic cancellation token.
pub fn cancel_active_speculation(reason: &str) {
    let active = steer_runtime()
        .active_speculation
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take();
    if let Some(spec) = active {
        spec.cancel.store(true, Ordering::Release);
        tracing::info!(
            speculative_hit = false,
            speculative_saved_ms = 0u64,
            reason,
            partial = %spec.partial_text,
            "Cancelled in-flight speculative turn"
        );
    }
}

/// Registers an in-flight speculative Round-1 prefetch task.
pub fn register_speculative_turn(
    partial_text: String,
    started_at: Instant,
    cancel: Arc<AtomicBool>,
    rx: tokio::sync::oneshot::Receiver<Result<SpeculativePrefetchOutcome, String>>,
) {
    let prev = steer_runtime()
        .active_speculation
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .replace(ActiveSpeculation {
            partial_text,
            started_at,
            cancel,
            rx,
        });
    if let Some(old) = prev {
        old.cancel.store(true, Ordering::Release);
    }
}

/// Consumes a matching `partial_fast_path_committed` entry when the final transcript arrives
/// (skipping duplicate execution), or clears it and returns `None` when the user continued into
/// a multi-step command.
pub fn consume_matching_partial_fast_path(final_transcript: &str) -> Option<String> {
    let rt = steer_runtime();
    rt.partial_debouncer
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .reset();
    let committed = rt
        .committed_partial
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take()?;
    if should_skip_final_after_partial_commit(&committed, final_transcript, Instant::now()) {
        tracing::info!(
            partial_fast_path_committed = true,
            plan_key = %committed.plan_key,
            final_transcript = %final_transcript,
            "Skipping duplicate final turn after Partial-STT Fast-Path commit"
        );
        Some(committed.reply)
    } else {
        tracing::info!(
            partial_fast_path_committed = true,
            plan_key = %committed.plan_key,
            final_transcript = %final_transcript,
            "Partial-STT Fast-Path followed by multi-step continuation; forwarding full transcript to Claude"
        );
        None
    }
}

/// Checks whether an in-flight speculative turn matches `final_transcript`; cancels immediately on
/// divergence.
pub fn take_speculative_turn(final_transcript: &str) -> SpeculativeTake {
    let rt = steer_runtime();
    rt.partial_seq.fetch_add(1, Ordering::AcqRel);
    let active = rt
        .active_speculation
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take();
    let Some(spec) = active else {
        return SpeculativeTake::None;
    };
    if speculative_transcript_matches_final(&spec.partial_text, final_transcript) {
        SpeculativeTake::Matched {
            started_at: spec.started_at,
            cancel: spec.cancel,
            rx: spec.rx,
        }
    } else {
        spec.cancel.store(true, Ordering::Release);
        tracing::info!(
            speculative_hit = false,
            speculative_saved_ms = 0u64,
            reason = "diverged",
            speculative_partial = %spec.partial_text,
            final_transcript = %final_transcript,
            "Speculative turn diverged from final transcript; cancelled"
        );
        SpeculativeTake::Diverged
    }
}

/// Non-blocking observer called from partial STT updates:
/// 1. Attempts safe reversible Partial-STT Fast-Path (`2` identical consecutive matches `>= 80ms`).
/// 2. Otherwise manages `speculative_dispatch` (cancels on resumed speech; launches cancellable
///    fast-tier Round-1 prefetch after a `170ms` stable pause).
pub fn observe_partial_for_fast_path_and_speculation(app: &AppHandle, partial_text: &str) {
    let norm = partial_text.trim().to_owned();
    if norm.is_empty() {
        return;
    }
    let rt = steer_runtime();

    // 1. Safe reversible Partial-STT Fast-Path (2 consecutive identical frames, >= 80ms).
    let cached_idx = app
        .try_state::<screen_index::ScreenIndexStore>()
        .and_then(|s| s.latest_fresh_staged(screen_index::PRESTAGE_FRESH_MAX_AGE_MS))
        .map(|s| s.index);
    let open_wins = if cached_idx
        .as_ref()
        .is_some_and(|i| !i.open_windows.is_empty())
    {
        Vec::new()
    } else {
        ax::compact_window_map()
    };
    let running_apps = ax::running_regular_apps();
    if let Some(plan) = crate::brain::fast_path::match_partial_fast_path_safe(
        &norm,
        cached_idx.as_ref(),
        &open_wins,
        &running_apps,
    ) {
        let key = plan.dedup_key();
        let should_commit = rt
            .partial_debouncer
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .observe(&key, Instant::now());
        if should_commit {
            cancel_active_speculation("partial_fast_path_committed");
            let app_c = app.clone();
            let partial_owned = norm.clone();
            let key_c = key.clone();
            tauri::async_runtime::spawn(async move {
                let t0 = Instant::now();
                if let Ok(Some(reply)) =
                    crate::brain::fast_path::execute_fast_path(plan, &app_c).await
                {
                    let fast_path_ms = t0.elapsed().as_millis() as u64;
                    tracing::info!(
                        partial_fast_path_committed = true,
                        fast_path_ms,
                        plan_key = %key_c,
                        partial = %partial_owned,
                        "Partial-STT Fast-Path committed before silence tail (0 tokens)"
                    );
                    *steer_runtime()
                        .committed_partial
                        .lock()
                        .unwrap_or_else(|e| e.into_inner()) = Some(CommittedPartialFastPath {
                        plan_key: key_c,
                        partial_text: partial_owned,
                        reply: reply.clone(),
                        committed_at: Instant::now(),
                    });
                    hud::emit(
                        &app_c,
                        ChiefEvent::Assistant {
                            delta: reply,
                            reset: false,
                        },
                    );
                }
            });
            return;
        }
        // Still waiting for the 2nd stable partial frame — don't launch speculation on top of it.
        return;
    } else {
        rt.partial_debouncer
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .reset();
    }

    // 2. Speculative Early Dispatch (only when enabled in config & no partial Fast-Path committed).
    let speculative_enabled = app
        .try_state::<crate::config::LiveConfig>()
        .map(|c| c.get().brain.speculative_dispatch)
        .unwrap_or(true);
    if !speculative_enabled {
        return;
    }
    if rt
        .committed_partial
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .is_some()
    {
        return;
    }

    // If user resumed speaking (partial text changed), cancel any stale in-flight speculation.
    let changed = {
        let mut last = rt
            .last_partial_norm
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if *last != norm {
            *last = norm.clone();
            true
        } else {
            false
        }
    };
    if !changed {
        return;
    }
    cancel_active_speculation("resumed_speech");
    let seq = rt.partial_seq.fetch_add(1, Ordering::AcqRel) + 1;

    if !should_speculatively_dispatch(&norm, SPECULATIVE_PAUSE_MS) {
        return;
    }

    // Arm a lightweight 170ms pause timer; if no new words arrive during the pause, fire a
    // cancellable fast-tier Round-1 prefetch (strictly holding all tool side effects until final).
    let app_c = app.clone();
    let partial_owned = norm;
    tauri::async_runtime::spawn(async move {
        tokio::time::sleep(Duration::from_millis(SPECULATIVE_PAUSE_MS)).await;
        let rt = steer_runtime();
        if rt.partial_seq.load(Ordering::Acquire) != seq {
            return;
        }
        if rt
            .committed_partial
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
        {
            return;
        }
        if let Some(state) = app_c.try_state::<AppState>() {
            if state.cancel.load(Ordering::Acquire) {
                return;
            }
        }
        if let Some(brain) = app_c.try_state::<crate::brain::Brain>() {
            brain.launch_speculative_prefetch(&app_c, partial_owned);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partial_stt_reflexes_classify_abort_clear_click_and_undo_with_zero_tokens() {
        assert_eq!(classify_partial_reflex("Стоп!", false), Some(PartialReflex::Abort));
        assert_eq!(classify_partial_reflex("cancel", false), Some(PartialReflex::Abort));
        assert_eq!(
            classify_partial_reflex("Убери рамку", false),
            Some(PartialReflex::ClearOverlay)
        );
        assert_eq!(
            classify_partial_reflex("Откати", false),
            Some(PartialReflex::UndoLastAction)
        );
        assert_eq!(
            classify_partial_reflex("undo", false),
            Some(PartialReflex::UndoLastAction)
        );

        // "Жми туда" / "click it" ONLY activates when exactly ONE highlight is visible!
        assert_eq!(classify_partial_reflex("Жми туда", false), None);
        assert_eq!(
            classify_partial_reflex("Жми туда", true),
            Some(PartialReflex::ClickHighlighted)
        );
        assert_eq!(
            classify_partial_reflex("click it", true),
            Some(PartialReflex::ClickHighlighted)
        );

        // Ordinary longer sentences never false-trigger reflexes.
        assert_eq!(
            classify_partial_reflex("Останови видео на ютубе пожалуйста", true),
            None
        );
    }

    #[test]
    fn steer_classifier_distinguishes_mid_task_corrections_from_unrelated_topics() {
        assert!(is_steer_correction_utterance("Правее возьми"));
        assert!(is_steer_correction_utterance("Не это, возьми ниже"));
        assert!(is_steer_correction_utterance("Not that one, click lower"));
        assert!(!is_steer_correction_utterance("Какая завтра погода в Варшаве?"));
        assert!(!is_steer_correction_utterance("What time is my standup?"));

        let injected = build_steer_injection_message(
            "Completed: click(#1)\nRemaining: type_text(\"foo\")",
            "не это, возьми ниже",
            Some("[Live ScreenIndex] App: Dia"),
        );
        assert!(injected.contains("<user_steer>"));
        assert!(injected.contains("не это, возьми ниже"));
        assert!(injected.contains("[Live ScreenIndex] App: Dia"));
    }

    #[test]
    fn speculative_dispatch_rejects_dangling_phrases_and_short_pauses() {
        assert!(!should_speculatively_dispatch("Покажи поиск", 100));
        assert!(!should_speculatively_dispatch("Переключись в", 200));
        assert!(!should_speculatively_dispatch("Show me the", 200));
        assert!(should_speculatively_dispatch("Где тут поиск", 180));
        assert!(should_speculatively_dispatch("Highlight export button", 170));
    }

    #[test]
    fn sequence_freeze_guard_toggles_flag_and_resets_on_drop() {
        let guard = SequenceFreezeGuard::enter();
        assert!(!guard.freeze_flag().load(Ordering::Acquire));
        steer_runtime().sequence_frozen.store(true, Ordering::Release);
        assert!(guard.freeze_flag().load(Ordering::Acquire));
        drop(guard);
        assert!(!steer_runtime().sequence_running.load(Ordering::Acquire));
        assert!(!steer_runtime().sequence_frozen.load(Ordering::Acquire));
    }

    #[test]
    fn partial_fast_path_debouncer_requires_two_frames_and_80ms_stability() {
        let mut deb = PartialFastPathDebouncer::default();
        let t0 = Instant::now();
        // Frame 1: never commits immediately.
        assert!(!deb.observe("switch_app:101:telegram", t0));
        // Frame 2 at 40ms (< 80ms): still waiting for stability.
        assert!(!deb.observe("switch_app:101:telegram", t0 + Duration::from_millis(40)));
        // Frame 3 at 85ms (>= 80ms): commits exactly once!
        assert!(deb.observe("switch_app:101:telegram", t0 + Duration::from_millis(85)));
        // Frame 4 same key: does NOT double-commit!
        assert!(!deb.observe("switch_app:101:telegram", t0 + Duration::from_millis(140)));
        // Different key resets cleanly.
        assert!(!deb.observe("highlight:7", t0 + Duration::from_millis(200)));
        assert!(deb.observe("highlight:7", t0 + Duration::from_millis(290)));
    }

    #[test]
    fn partial_fast_path_commit_skips_duplicate_final_but_forwards_multi_step_continuations() {
        let now = Instant::now();
        let committed = CommittedPartialFastPath {
            plan_key: "switch_app:500:telegram".into(),
            partial_text: "переключись в телегр".into(),
            reply: "Переключил на Telegram.".into(),
            committed_at: now,
        };
        // Exact/completed single-clause final skips duplicate execution.
        assert!(should_skip_final_after_partial_commit(
            &committed,
            "Переключись в Telegram.",
            now + Duration::from_millis(450),
        ));
        assert!(should_skip_final_after_partial_commit(
            &committed,
            "Переключись в телеграм",
            now + Duration::from_millis(450),
        ));
        // Multi-step continuation MUST NOT be skipped — must forward smoothly to Claude!
        assert!(!should_skip_final_after_partial_commit(
            &committed,
            "Переключись в Telegram и просканируй Wishes",
            now + Duration::from_millis(900),
        ));
        assert!(!should_skip_final_after_partial_commit(
            &committed,
            "Switch to Telegram and open Wishes channel",
            now + Duration::from_millis(900),
        ));
    }

    #[test]
    fn speculative_safety_hold_and_divergence_cancellation_are_strict() {
        use crate::tools::ActionClass;

        // Before final confirmation, ZERO mutating or click/type tools may execute.
        assert!(!speculative_tool_allowed_before_final(
            "ui_act_sequence",
            ActionClass::MutatingExternal,
            false
        ));
        assert!(!speculative_tool_allowed_before_final(
            "desktop_click",
            ActionClass::MutatingExternal,
            false
        ));
        assert!(!speculative_tool_allowed_before_final(
            "desktop_type_text",
            ActionClass::MutatingExternal,
            false
        ));
        // Once final transcript confirms identical, execution proceeds normally.
        assert!(speculative_tool_allowed_before_final(
            "ui_act_sequence",
            ActionClass::MutatingExternal,
            true
        ));
        assert!(is_speculative_immediate_overlay_tool("overlay_highlight"));
        assert!(is_speculative_immediate_overlay_tool("overlay_callout"));
        assert!(!is_speculative_immediate_overlay_tool("ui_act_sequence"));

        // Transcript matching vs divergence.
        assert!(speculative_transcript_matches_final(
            "Где тут поиск",
            "Где тут поиск?"
        ));
        assert!(!speculative_transcript_matches_final(
            "Где тут поиск",
            "Где тут поиск и открой настройки"
        ));
        assert!(!speculative_transcript_matches_final(
            "Где тут поиск",
            "Где тут экспорт?"
        ));

        // Divergence immediately trips CancellationToken!
        let cancel = Arc::new(AtomicBool::new(false));
        let (_tx, rx) = tokio::sync::oneshot::channel();
        register_speculative_turn(
            "Где тут поиск".into(),
            Instant::now(),
            cancel.clone(),
            rx,
        );
        let take = take_speculative_turn("Где тут экспорт?");
        assert!(matches!(take, SpeculativeTake::Diverged));
        assert!(cancel.load(Ordering::Acquire));
    }
}
