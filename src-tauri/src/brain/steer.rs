//! Speech-Onset Freeze, Partial-STT Local Reflexes (`< 40ms`, `0` tokens), Speculative Early
//! Dispatch classification, and Steerable Execution (`Job::Steer`) for mid-task GUI corrections.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};
use tauri::{AppHandle, Manager};

use crate::hud::{self, ChiefEvent};
use crate::os::{ax, overlay};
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
    Resume,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BargeInCommand {
    Stop,
    Undo,
    Steer,
    Noise,
    NewTurn,
}

pub fn classify_barge_in_transcript(text: &str) -> BargeInCommand {
    let raw = text.trim();
    if raw.is_empty()
        || (raw.starts_with('[') && raw.ends_with(']'))
        || (raw.starts_with('(') && raw.ends_with(')'))
    {
        return BargeInCommand::Noise;
    }
    let norm = raw
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase();
    let core = norm
        .trim_matches(|c: char| matches!(c, '.' | '!' | '?' | ',' | '…' | '"' | '«' | '»'))
        .to_owned();
    if matches!(
        core.as_str(),
        "стоп"
            | "стой"
            | "отмена"
            | "хватит"
            | "прекрати"
            | "остановись"
            | "stop"
            | "cancel"
            | "abort"
    ) {
        return BargeInCommand::Stop;
    }
    if super::fast_path::is_undo_command(&core)
        || core.starts_with("откати")
        || core.starts_with("верни назад")
        || core.starts_with("undo")
    {
        return BargeInCommand::Undo;
    }
    if is_steer_correction_utterance(text) || is_resume_utterance(text) {
        return BargeInCommand::Steer;
    }
    BargeInCommand::NewTurn
}

pub const POINTER_PAUSE_LABEL: &str = "Пауза. Скажи «продолжи», Esc отменит.";
pub const POINTER_PAUSE_TIMEOUT: Duration = Duration::from_secs(60);
pub const WINDOW_CHANGED_LABEL: &str = "Окно изменилось, не продолжаю.";
pub const PAUSE_EXPIRED_LABEL: &str = "Пауза истекла, остановил.";
pub const NO_FRESH_FRAME_LABEL: &str = "Не удалось заново снять экран, остановил.";

pub fn is_resume_utterance(text: &str) -> bool {
    let norm = text
        .trim()
        .trim_matches(|c: char| matches!(c, '.' | '!' | '?' | ',' | '…' | '"' | '«' | '»'))
        .to_lowercase();
    matches!(
        norm.as_str(),
        "продолжи" | "продолжай" | "продолжаем" | "дальше" | "continue" | "resume" | "go on"
    )
}

pub fn try_deliver_resume(utterance: &str) -> bool {
    if !is_resume_utterance(utterance) {
        return false;
    }
    let rt = steer_runtime();
    let waiter = rt.steer_waiter.lock().unwrap_or_else(|e| e.into_inner()).take();
    let Some(tx) = waiter else {
        return false;
    };
    rt.sequence_paused.store(false, Ordering::Release);
    tracing::info!("Delivered resume to a paused sequence");
    tx.send(SteerDecision::Resume).is_ok()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PointerResume {
    Continue,
    WindowChanged,
    Cancelled,
}

pub fn pointer_resume_decision(
    decision: Option<&SteerDecision>,
    paused_pid: i32,
    front_pid: Option<i32>,
    paused_generation: u64,
    generation_now: u64,
) -> PointerResume {
    match decision {
        Some(SteerDecision::Resume) if generation_now == paused_generation => {
            if front_pid == Some(paused_pid) {
                PointerResume::Continue
            } else {
                PointerResume::WindowChanged
            }
        }
        _ => PointerResume::Cancelled,
    }
}

pub fn build_pointer_resume_message(paused_report: &str, fresh_screen_context: Option<&str>) -> Option<String> {
    let fresh = fresh_screen_context.map(str::trim).filter(|c| !c.is_empty())?;
    Some(format!(
        "<user_resume>\nThe user moved the pointer, Chief paused, and the user said to continue in the same window.\nPaused sequence status:\n{paused_report}\n\nCompleted steps are done: never repeat them. The unconfirmed step may or may not have happened: check the fresh screen before redoing it. Run only the steps still pending.\n\nFresh screen state:\n{fresh}\n</user_resume>"
    ))
}

/// Minimum stability window (`>= 80ms`) and consecutive frame count (`2`) before a reversible
/// Partial-STT Fast-Path command commits during speech.
pub const PARTIAL_FAST_PATH_STABILITY_MS: u64 = 80;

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

struct SteerRuntime {
    sequence_running: AtomicBool,
    sequence_frozen: AtomicBool,
    sequence_paused: AtomicBool,
    last_reflex_at: Mutex<Option<Instant>>,
    steer_waiter: Mutex<Option<tokio::sync::oneshot::Sender<SteerDecision>>>,
    pending_decision: Mutex<Option<SteerDecision>>,
    partial_debouncer: Mutex<PartialFastPathDebouncer>,
    committed_partial: Mutex<Option<CommittedPartialFastPath>>,
}

impl Default for SteerRuntime {
    fn default() -> Self {
        Self {
            sequence_running: AtomicBool::new(false),
            sequence_frozen: AtomicBool::new(false),
            sequence_paused: AtomicBool::new(false),
            last_reflex_at: Mutex::new(None),
            steer_waiter: Mutex::new(None),
            pending_decision: Mutex::new(None),
            partial_debouncer: Mutex::new(PartialFastPathDebouncer::default()),
            committed_partial: Mutex::new(None),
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
        rt.sequence_paused.store(false, Ordering::Release);
        *rt.pending_decision
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = None;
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
fn freeze_sequence_core() -> Option<bool> {
    let rt = steer_runtime();
    if !rt.sequence_running.load(Ordering::Acquire) {
        return None;
    }
    rt.sequence_paused.store(true, Ordering::Release);
    Some(!rt.sequence_frozen.swap(true, Ordering::AcqRel))
}

pub fn freeze_active_sequence_on_speech_onset(app: &AppHandle) -> bool {
    match freeze_sequence_core() {
        None => false,
        Some(true) => {
            tracing::info!(
                "Speech-Onset Freeze paused active ui_act_sequence before next atomic step"
            );
            hud::emit(
                app,
                ChiefEvent::Progress {
                    text: "Paused · Listening".into(),
                },
            );
            true
        }
        Some(false) => true,
    }
}

pub fn unfreeze_after_false_positive(app: Option<&AppHandle>) -> bool {
    let rt = steer_runtime();
    let was_frozen = rt.sequence_frozen.swap(false, Ordering::AcqRel);
    let was_paused = rt.sequence_paused.swap(false, Ordering::AcqRel);
    if !was_frozen && !was_paused {
        return false;
    }
    delivery_or_queue(SteerDecision::Resume);
    tracing::info!("Speech barge-in noise false-positive: unfroze and resumed paused work");
    if let Some(app) = app {
        hud::emit(
            app,
            ChiefEvent::Progress {
                text: String::new(),
            },
        );
    }
    true
}

fn delivery_or_queue(decision: SteerDecision) {
    let rt = steer_runtime();
    let waiter = rt
        .steer_waiter
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take();
    if let Some(tx) = waiter {
        let _ = tx.send(decision);
    } else {
        *rt.pending_decision
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(decision);
    }
}

/// Registers a one-shot receiver for `Job::Steer` while a paused `ui_act_sequence` waits for the
/// user's mid-task voice correction.
pub fn register_steer_waiter() -> tokio::sync::oneshot::Receiver<SteerDecision> {
    let rt = steer_runtime();
    let (tx, rx) = tokio::sync::oneshot::channel();
    let pending = rt
        .pending_decision
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take();
    if let Some(decision) = pending {
        let _ = tx.send(decision);
    } else {
        *rt.steer_waiter.lock().unwrap_or_else(|e| e.into_inner()) = Some(tx);
    }
    rx
}

/// Clears any stale `Job::Steer` waiter.
pub fn clear_steer_waiter() {
    let rt = steer_runtime();
    *rt.steer_waiter.lock().unwrap_or_else(|e| e.into_inner()) = None;
    *rt.pending_decision
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = None;
    rt.sequence_paused.store(false, Ordering::Release);
}

/// Attempts to route a finalized user utterance as `Job::Steer` into a currently paused
/// `ui_act_sequence` turn.
/// - If the utterance is a mid-task correction (`"правее"`, `"не это, возьми ниже"`, `"сначала..."`),
///   delivers `SteerDecision::Correction` and returns `true` (caller skips starting a fresh turn!).
/// - If unrelated, delivers `SteerDecision::UnrelatedAbort` and returns `false` so a fresh turn runs.
pub fn try_deliver_steer(utterance: &str) -> bool {
    if is_resume_utterance(utterance) {
        return try_deliver_resume(utterance);
    }
    let rt = steer_runtime();
    let waiter = rt
        .steer_waiter
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take();
    if is_steer_correction_utterance(utterance) {
        let decision = SteerDecision::Correction {
            instruction: utterance.trim().to_owned(),
        };
        if let Some(tx) = waiter {
            rt.sequence_paused.store(false, Ordering::Release);
            tracing::info!(utterance = %utterance, "Delivered Job::Steer correction to paused sequence");
            let _ = tx.send(decision);
            return true;
        }
        if rt.sequence_paused.load(Ordering::Acquire) {
            *rt.pending_decision
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = Some(decision);
            tracing::info!(utterance = %utterance, "Queued Job::Steer correction for paused sequence");
            return true;
        }
        return false;
    }
    if let Some(tx) = waiter {
        rt.sequence_paused.store(false, Ordering::Release);
        let _ = tx.send(SteerDecision::UnrelatedAbort);
    }
    false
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
        "другое",
        "другая",
        "другие",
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

    if super::fast_path::is_undo_command(&norm) {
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

pub fn is_short_reflex_command(partial_text: &str) -> bool {
    let has_highlight = overlay::single_active_highlight().is_some();
    matches!(
        classify_partial_reflex(partial_text, has_highlight),
        Some(
            PartialReflex::Abort
                | PartialReflex::ClearOverlay
                | PartialReflex::UndoLastAction
        )
    )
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
            clear_partial_fast_path_state();
            if let Some(audio) = app.try_state::<crate::audio::RuntimeAudio>() {
                audio.halt_playback();
            }
            crate::interrupt_turn(app, "partial_reflex");
            hud::emit(
                app,
                ChiefEvent::Progress {
                    text: "Остановлено.".into(),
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

/// Clears debouncer and any stale committed partial Fast-Path state on abort.
pub fn clear_partial_fast_path_state() {
    let rt = steer_runtime();
    rt.partial_debouncer
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .reset();
    *rt.committed_partial
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = None;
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
            final_transcript = %super::router::truncate_log_transcript(final_transcript),
            "Skipping duplicate final turn after Partial-STT Fast-Path commit"
        );
        Some(committed.reply)
    } else {
        tracing::info!(
            partial_fast_path_committed = true,
            plan_key = %committed.plan_key,
            final_transcript = %super::router::truncate_log_transcript(final_transcript),
            "Partial-STT Fast-Path followed by multi-step continuation; forwarding full transcript to Claude"
        );
        None
    }
}

/// Non-blocking observer called from partial STT updates:
/// attempts safe reversible Partial-STT Fast-Path (`2` identical consecutive matches `>= 80ms`).
pub fn observe_partial_for_fast_path(app: &AppHandle, partial_text: &str) {
    let norm = partial_text.trim().to_owned();
    if norm.is_empty() {
        return;
    }
    let rt = steer_runtime();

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
        }
    } else {
        rt.partial_debouncer
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .reset();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resume_words_route_to_the_paused_turn_not_a_new_one() {
        for text in ["Продолжи", "продолжай.", "Дальше!", "continue", "Resume"] {
            assert!(is_resume_utterance(text), "{text}");
            assert_eq!(classify_barge_in_transcript(text), BargeInCommand::Steer, "{text}");
        }
        for text in ["продолжи писать письмо Саше", "стоп", "открой Telegram"] {
            assert!(!is_resume_utterance(text), "{text}");
        }
        assert_eq!(classify_barge_in_transcript("стоп"), BargeInCommand::Stop);
    }

    #[test]
    fn resume_is_delivered_only_to_a_waiting_paused_turn() {
        clear_steer_waiter();
        assert!(!try_deliver_resume("продолжи"));
        let mut rx = register_steer_waiter();
        assert!(!try_deliver_resume("открой Telegram"));
        assert!(try_deliver_steer("продолжи"));
        assert_eq!(rx.try_recv(), Ok(SteerDecision::Resume));
        clear_steer_waiter();
    }

    #[test]
    fn pointer_resume_needs_resume_same_window_and_no_stop_since_pause() {
        let resume = SteerDecision::Resume;
        assert_eq!(pointer_resume_decision(Some(&resume), 42, Some(42), 7, 7), PointerResume::Continue);
        assert_eq!(pointer_resume_decision(Some(&resume), 42, Some(99), 7, 7), PointerResume::WindowChanged);
        assert_eq!(pointer_resume_decision(Some(&resume), 42, None, 7, 7), PointerResume::WindowChanged);
        assert_eq!(pointer_resume_decision(Some(&resume), 42, Some(42), 7, 8), PointerResume::Cancelled);
        assert_eq!(pointer_resume_decision(None, 42, Some(42), 7, 7), PointerResume::Cancelled);
        assert_eq!(
            pointer_resume_decision(Some(&SteerDecision::UnrelatedAbort), 42, Some(42), 7, 7),
            PointerResume::Cancelled
        );
    }

    #[test]
    fn resume_message_keeps_completed_steps_and_requires_a_fresh_frame() {
        let report = r#"{"ok":false,"blocked":true,"completed_steps":2,"unconfirmed_step":{"op":"click"},"unexecuted_steps":[{"op":"type_text","text":"hi"}]}"#;
        assert_eq!(build_pointer_resume_message(report, None), None);
        assert_eq!(build_pointer_resume_message(report, Some("  ")), None);
        let message = build_pointer_resume_message(report, Some("[1] AXButton Send")).unwrap();
        assert!(message.contains(r#""completed_steps":2"#));
        assert!(message.contains("never repeat them"));
        assert!(message.contains("Run only the steps still pending"));
        assert!(message.ends_with("[1] AXButton Send\n</user_resume>"));
        assert!(!POINTER_PAUSE_LABEL.contains('\u{2014}'));
    }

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
        assert!(is_steer_correction_utterance("Нет, в другое окно"));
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
    fn barge_in_transcript_classifies_stop_undo_steer_noise_and_new_turn() {
        assert_eq!(classify_barge_in_transcript("стоп"), BargeInCommand::Stop);
        assert_eq!(classify_barge_in_transcript("Стой!"), BargeInCommand::Stop);
        assert_eq!(classify_barge_in_transcript("отмена"), BargeInCommand::Stop);
        assert_eq!(classify_barge_in_transcript("хватит"), BargeInCommand::Stop);
        assert_eq!(classify_barge_in_transcript("откати"), BargeInCommand::Undo);
        assert_eq!(
            classify_barge_in_transcript("Откати последнее действие."),
            BargeInCommand::Undo
        );
        assert_eq!(
            classify_barge_in_transcript("нет, в другое окно"),
            BargeInCommand::Steer
        );
        assert_eq!(classify_barge_in_transcript(""), BargeInCommand::Noise);
        assert_eq!(classify_barge_in_transcript("[BLANK_AUDIO]"), BargeInCommand::Noise);
        assert_eq!(
            classify_barge_in_transcript("Какая завтра погода?"),
            BargeInCommand::NewTurn
        );
    }

    #[test]
    fn speech_onset_freeze_resolves_noise_by_resuming_and_steers_corrections_after_freeze() {
        let guard = SequenceFreezeGuard::enter();
        assert_eq!(freeze_sequence_core(), Some(true));
        assert!(steer_runtime().sequence_frozen.load(Ordering::Acquire));
        assert!(unfreeze_after_false_positive(None));
        assert!(!steer_runtime().sequence_frozen.load(Ordering::Acquire));
        let mut rx = register_steer_waiter();
        assert_eq!(rx.try_recv(), Ok(SteerDecision::Resume));
        clear_steer_waiter();
        drop(guard);

        let guard = SequenceFreezeGuard::enter();
        assert_eq!(freeze_sequence_core(), Some(true));
        let mut rx = register_steer_waiter();
        assert!(try_deliver_steer("нет, в другое окно"));
        assert_eq!(
            rx.try_recv(),
            Ok(SteerDecision::Correction {
                instruction: "нет, в другое окно".into()
            })
        );
        assert!(!try_deliver_steer("нет, в другое окно"));
        drop(guard);
        clear_steer_waiter();
    }
}
