//! Always-On continuous listening controller: zero-cost silence gate, local VAD proximity
//! threshold, deterministic macOS active-call auto-pause, ambient budget guard, two-layer
//! `side_talk` / `conversation_mode` filtering, and 3-turn 45s ambient context ring buffer.

use serde::Serialize;
use std::collections::VecDeque;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::brain::turn_gate::{self, Classification};

/// Default local VAD proximity floor in dBFS. Distant room voices quieter than this are
/// dropped locally before opening ElevenLabs WebSocket or starting `live_capture`.
pub const DEFAULT_ALWAYS_ON_MIN_RMS_DB: f32 = -46.0;

/// Ambient budget guard window (5 minutes).
pub const AMBIENT_BUDGET_WINDOW: Duration = Duration::from_secs(300);
/// Maximum cumulative STT audio (seconds) of pure `side_talk` within `AMBIENT_BUDGET_WINDOW`
/// before Always-On automatically enters sleep mode (`ambient_budget_guard`).
pub const AMBIENT_BUDGET_MAX_SIDE_TALK_SECS: f64 = 180.0;

/// Window in which >= 2 filtered `side_talk` utterances trigger `conversation_mode`.
pub const CONVERSATION_MODE_TRIGGER_WINDOW: Duration = Duration::from_secs(20);
/// Minimum filtered `side_talk` utterances in `CONVERSATION_MODE_TRIGGER_WINDOW` to enter
/// `conversation_mode`.
pub const CONVERSATION_MODE_TRIGGER_COUNT: usize = 2;
/// Silence duration after which `conversation_mode` automatically resets (25–30 s).
pub const CONVERSATION_MODE_SILENCE_RESET: Duration = Duration::from_secs(28);

/// Maximum recent utterances held in the Layer-2 ambient ring buffer.
pub const AMBIENT_CTX_MAX_TURNS: usize = 3;
/// TTL for entries in the Layer-2 ambient ring buffer.
pub const AMBIENT_CTX_TTL: Duration = Duration::from_secs(45);
/// Approximate 80-token budget (~320 chars) for the dynamic `[ambient_context]` block.
pub const AMBIENT_CTX_MAX_CHARS: usize = 320;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum InputSource {
    #[default]
    Hotkey,
    AlwaysOn,
    Typed,
}

impl InputSource {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Hotkey => "hotkey",
            Self::AlwaysOn => "always_on",
            Self::Typed => "typed",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AlwaysOnState {
    #[default]
    Off,
    Listening,
    PausedCall,
    PausedBudget,
}

impl AlwaysOnState {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Listening => "listening",
            Self::PausedCall => "paused_call",
            Self::PausedBudget => "paused_budget",
        }
    }

    pub fn ui_state(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Listening => "listening",
            Self::PausedCall | Self::PausedBudget => "paused",
        }
    }

    pub fn paused_reason(self) -> &'static str {
        match self {
            Self::PausedCall => "active_call",
            Self::PausedBudget => "ambient_budget_guard",
            Self::Off | Self::Listening => "none",
        }
    }

    pub fn is_listening(self) -> bool {
        self == Self::Listening
    }
}

/// Pure resource-gating rule for Always-On silence:
/// neither ElevenLabs cloud STT nor the 2 fps `live_capture` ring may run during Always-On
/// silence; both activate strictly once local VAD confirms `speech_detected`.
pub fn should_activate_cloud_and_capture(always_on_listening: bool, speech_detected: bool) -> bool {
    always_on_listening && speech_detected
}

/// Converts linear RMS (`0.0..=1.0`) to dBFS.
pub fn rms_to_dbfs(rms: f32) -> f32 {
    if !rms.is_finite() || rms <= 1e-6 {
        -120.0
    } else {
        20.0 * rms.log10()
    }
}

/// Local VAD proximity gate for Always-On: returns `(passed, rms_db)`.
/// Distant / quiet room speech below `min_rms_db` is dropped locally before opening cloud STT.
pub fn passes_proximity_gate(rms: f32, min_rms_db: f32) -> (bool, f32) {
    let db = rms_to_dbfs(rms);
    (db >= min_rms_db, db)
}

/// Returns `true` if `text` explicitly addresses Chief by wake word (`"Chief"` / `"Шеф"` / `"Чиф"`).
pub fn has_explicit_wake_word(text: &str) -> bool {
    text.to_lowercase()
        .split(|ch: char| !ch.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(|w| w.replace('ё', "е"))
        .any(|w| matches!(w.as_str(), "chief" | "чиф" | "шеф"))
}

/// Short conversational filler / interjection words dropped at Layer 1 (0 ms, $0) in Always-On
/// whenever no confirmation card or assistant question is pending.
const ALWAYS_ON_FILLER_WORDS: &[&str] = &[
    // Russian
    "привет", "пока", "да", "нет", "ок", "окей", "ладно", "смотри", "погоди", "подожди", "ага",
    "угу", "ну", "слушай", "слышь", "короче", "кстати", "сейчас", "минуту", "минутку", "секунду",
    "хм", "эй", "алло", "давай", "хорошо", "понятно", "понял", "поняла", "ясно", "спасибо",
    "пожалуйста", "извини", "прости", "точно", "верно", "правда", "серьезно", "ого", "вау", "ой",
    "блин", "вот", "так", "все", "типа", "значит", "кажется", "наверное", "может",
    // English
    "hi", "hello", "hey", "bye", "yes", "yeah", "yep", "no", "nope", "ok", "okay", "sure", "fine",
    "alright", "look", "wait", "hold", "listen", "uh", "um", "hmm", "wow", "oh", "well", "right",
    "thanks", "thank", "you", "sorry", "excuse", "me", "cool", "nice", "great", "got", "it",
    "really", "actually", "literally", "basically",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layer1Verdict {
    Pass {
        explicit_wake: bool,
        conversation_mode: bool,
    },
    Drop {
        layer: &'static str,
        conversation_mode: bool,
    },
}

/// Pure, deterministic Layer-1 `side_talk` + `conversation_mode` filter for Always-On.
#[derive(Clone, Debug, Default)]
pub struct ConversationFilter {
    recent_side_talks: VecDeque<Instant>,
    conversation_mode: bool,
    last_activity_at: Option<Instant>,
}

impl ConversationFilter {
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn is_conversation_mode(&self, now: Instant) -> bool {
        if !self.conversation_mode {
            return false;
        }
        self.last_activity_at.is_some_and(|at| {
            now.saturating_duration_since(at) < CONVERSATION_MODE_SILENCE_RESET
        })
    }

    /// Resets `conversation_mode` immediately (e.g. when the user presses the hotkey or toggles off).
    pub fn reset(&mut self) {
        self.recent_side_talks.clear();
        self.conversation_mode = false;
        self.last_activity_at = None;
    }

    fn refresh_silence_timeout(&mut self, now: Instant) {
        if self.conversation_mode
            && self.last_activity_at.is_some_and(|at| {
                now.saturating_duration_since(at) >= CONVERSATION_MODE_SILENCE_RESET
            })
        {
            self.conversation_mode = false;
            self.recent_side_talks.clear();
        }
    }

    fn note_side_talk(&mut self, now: Instant) {
        self.last_activity_at = Some(now);
        while self.recent_side_talks.front().is_some_and(|&at| {
            now.saturating_duration_since(at) > CONVERSATION_MODE_TRIGGER_WINDOW
        }) {
            self.recent_side_talks.pop_front();
        }
        self.recent_side_talks.push_back(now);
        if self.recent_side_talks.len() >= CONVERSATION_MODE_TRIGGER_COUNT {
            self.conversation_mode = true;
        }
    }

    /// Evaluates a transcript arriving from `InputSource::AlwaysOn` at Layer 1 (0 ms, $0).
    pub fn evaluate(
        &mut self,
        text: &str,
        confirm_pending: bool,
        awaiting_answer: bool,
        now: Instant,
    ) -> Layer1Verdict {
        self.refresh_silence_timeout(now);

        let explicit_wake = has_explicit_wake_word(text);
        let words: Vec<String> = text
            .to_lowercase()
            .split(|ch: char| !ch.is_alphanumeric())
            .filter(|w| !w.is_empty())
            .map(|w| w.replace('ё', "е"))
            .collect();

        if words.is_empty() {
            return Layer1Verdict::Drop {
                layer: "layer1_empty",
                conversation_mode: self.conversation_mode,
            };
        }

        // Confirmation answers always pass when a confirm popover is open.
        if confirm_pending {
            return Layer1Verdict::Pass {
                explicit_wake,
                conversation_mode: self.conversation_mode,
            };
        }

        // Inside `conversation_mode`: ONLY explicit wake word ("Chief" / "Шеф" / "Чиф") passes.
        if self.conversation_mode {
            if explicit_wake {
                self.last_activity_at = Some(now);
                return Layer1Verdict::Pass {
                    explicit_wake: true,
                    conversation_mode: true,
                };
            }
            self.note_side_talk(now);
            return Layer1Verdict::Drop {
                layer: "layer1_conversation_mode",
                conversation_mode: true,
            };
        }

        // Short conversational phrases / interjections when no assistant question is pending.
        if !explicit_wake
            && !awaiting_answer
            && words.len() <= 3
            && words
                .iter()
                .all(|w| ALWAYS_ON_FILLER_WORDS.contains(&w.as_str()))
        {
            self.note_side_talk(now);
            return Layer1Verdict::Drop {
                layer: "layer1_interjection",
                conversation_mode: self.conversation_mode,
            };
        }

        // Existing deterministic turn_gate classification (e.g. "слушай, отправь ему завтра").
        let gate = turn_gate::classify(text, true, awaiting_answer);
        if gate != Classification::Action && !explicit_wake {
            self.note_side_talk(now);
            return Layer1Verdict::Drop {
                layer: "layer1_turn_gate",
                conversation_mode: self.conversation_mode,
            };
        }

        self.last_activity_at = Some(now);
        Layer1Verdict::Pass {
            explicit_wake,
            conversation_mode: self.conversation_mode,
        }
    }

    /// Called when Layer 2 (Haiku) returned `NO_ACTION` on an `AlwaysOn` utterance so that
    /// model-detected side-talk also advances `conversation_mode`.
    pub fn record_model_side_talk(&mut self, now: Instant) -> bool {
        self.refresh_silence_timeout(now);
        self.note_side_talk(now);
        self.conversation_mode
    }
}

/// Sliding 5-minute budget guard preventing runaway STT costs during long room conversations.
#[derive(Clone, Debug, Default)]
pub struct AmbientBudgetGuard {
    entries: VecDeque<(Instant, f64, bool)>, // (timestamp, audio_secs, is_side_talk)
}

impl AmbientBudgetGuard {
    pub fn reset(&mut self) {
        self.entries.clear();
    }

    fn prune(&mut self, now: Instant) {
        while self
            .entries
            .front()
            .is_some_and(|(at, _, _)| now.saturating_duration_since(*at) > AMBIENT_BUDGET_WINDOW)
        {
            self.entries.pop_front();
        }
    }

    /// Records one Always-On STT utterance (`audio_secs`, `is_side_talk`).
    /// Returns `true` when the guard trips (> 3 min total STT audio over the last 5 min with
    /// zero real commands).
    pub fn record(&mut self, audio_secs: f64, is_side_talk: bool, now: Instant) -> bool {
        self.prune(now);
        self.entries.push_back((now, audio_secs.max(0.0), is_side_talk));
        let total_secs: f64 = self.entries.iter().map(|(_, s, _)| *s).sum();
        let real_commands = self.entries.iter().filter(|(_, _, side)| !*side).count();
        real_commands == 0 && total_secs > AMBIENT_BUDGET_MAX_SIDE_TALK_SECS
    }
}

#[derive(Clone, Debug)]
struct AmbientUtterance {
    text: String,
    is_side_talk: bool,
    at: Instant,
}

/// Lightweight Layer-2 ring buffer keeping the last 3 recognized utterances (including
/// `side_talk`) within a 45 s TTL and ~80-token budget. Injected ONLY into the dynamic user
/// message block (never touches the static cache prefix before the cache breakpoint).
#[derive(Clone, Debug, Default)]
pub struct AmbientRingBuffer {
    items: VecDeque<AmbientUtterance>,
}

impl AmbientRingBuffer {
    pub fn clear(&mut self) {
        self.items.clear();
    }

    fn prune(&mut self, now: Instant) {
        while self
            .items
            .front()
            .is_some_and(|item| now.saturating_duration_since(item.at) > AMBIENT_CTX_TTL)
        {
            self.items.pop_front();
        }
    }

    pub fn push(&mut self, text: &str, is_side_talk: bool, now: Instant) {
        self.prune(now);
        let clean: String = text
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .chars()
            .take(96)
            .collect();
        if clean.is_empty() {
            return;
        }
        while self.items.len() >= AMBIENT_CTX_MAX_TURNS {
            self.items.pop_front();
        }
        self.items.push_back(AmbientUtterance {
            text: clean,
            is_side_talk,
            at: now,
        });
    }

    /// Returns `(Some(formatted_block), count)` for dynamic user-message injection, capped at
    /// ~80 tokens (`AMBIENT_CTX_MAX_CHARS`).
    pub fn dynamic_context_block(&mut self, now: Instant) -> (Option<String>, usize) {
        self.prune(now);
        if self.items.is_empty() {
            return (None, 0);
        }
        let mut lines = Vec::with_capacity(self.items.len() + 1);
        lines.push("[ambient_context] Recent room speech (oldest first, may be conversation with another person):".to_owned());
        let mut used_chars = lines[0].chars().count();
        let mut included = 0usize;
        for item in &self.items {
            let age = now.saturating_duration_since(item.at).as_secs();
            let tag = if item.is_side_talk { "side_talk" } else { "utterance" };
            let line = format!("- -{age}s ({tag}): {}", item.text);
            let len = line.chars().count() + 1;
            if used_chars + len > AMBIENT_CTX_MAX_CHARS && included > 0 {
                break;
            }
            used_chars += len;
            lines.push(line);
            included += 1;
        }
        if included == 0 {
            (None, 0)
        } else {
            (Some(lines.join("\n")), included)
        }
    }
}

/// Fail-closed Always-On safety helper: returns `true` for messaging and email apps where
/// `InputSource::AlwaysOn` without an explicit wake word MUST always require confirmation.
pub fn is_messaging_or_mail_app(app_name: &str) -> bool {
    if crate::os::ax::is_messaging_app(app_name) {
        return true;
    }
    let lower = app_name.to_ascii_lowercase();
    [
        "mail",
        "spark",
        "outlook",
        "thunderbird",
        "superhuman",
        "mimestream",
        "airmail",
        "canary mail",
        "gmail",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
}

/// Returns `true` when an action from `source` must fail-closed to a confirmation card
/// (irreversible actions or typing in messaging/mail from `AlwaysOn` without explicit wake word).
pub fn always_on_requires_confirmation(
    source: InputSource,
    explicit_wake_word: bool,
    target_app: Option<&str>,
    is_irreversible_or_mutating: bool,
) -> bool {
    if source != InputSource::AlwaysOn || explicit_wake_word {
        return false;
    }
    is_irreversible_or_mutating || target_app.is_some_and(is_messaging_or_mail_app)
}

/// Dynamic execution hint appended AFTER the static prompt cache breakpoint on `AlwaysOn` turns.
pub const ALWAYS_ON_EXECUTION_HINT: &str = "Input source: Always-On ambient microphone (no hotkey). If there is ANY ambiguity that the speaker is talking to someone else or continuing the ambient conversation above, call NO tools and reply exactly NO_ACTION.";

/// Stateful coordinator shared across audio capture and router turns.
#[derive(Debug, Default)]
pub struct AlwaysOnRuntime {
    pub state: AlwaysOnState,
    pub filter: ConversationFilter,
    pub budget_guard: AmbientBudgetGuard,
    pub ambient_ctx: AmbientRingBuffer,
}

impl AlwaysOnRuntime {
    pub fn set_enabled(&mut self, enabled: bool) -> AlwaysOnState {
        if enabled {
            self.budget_guard.reset();
            self.filter.reset();
            self.state = AlwaysOnState::Listening;
        } else {
            self.filter.reset();
            self.ambient_ctx.clear();
            self.state = AlwaysOnState::Off;
        }
        self.state
    }

    /// Updates Always-On state when active call detection flips.
    /// Returns `Some(new_state)` only when the state actually changed.
    pub fn on_call_status(&mut self, call_active: bool) -> Option<AlwaysOnState> {
        match (self.state, call_active) {
            (AlwaysOnState::Listening, true) => {
                self.state = AlwaysOnState::PausedCall;
                self.ambient_ctx.clear();
                self.filter.reset();
                Some(self.state)
            }
            (AlwaysOnState::PausedCall, false) => {
                self.state = AlwaysOnState::Listening;
                Some(self.state)
            }
            _ => None,
        }
    }

    pub fn pause_for_budget(&mut self) -> bool {
        if self.state == AlwaysOnState::Listening {
            self.state = AlwaysOnState::PausedBudget;
            self.ambient_ctx.clear();
            self.filter.reset();
            true
        } else {
            false
        }
    }
}

pub fn shared_runtime() -> &'static Mutex<AlwaysOnRuntime> {
    static RT: OnceLock<Mutex<AlwaysOnRuntime>> = OnceLock::new();
    RT.get_or_init(|| Mutex::new(AlwaysOnRuntime::default()))
}

/// Deterministic macOS active-call detector requiring ZERO new OS permissions:
/// 1. Queries CoreAudio `kAudioHardwarePropertyProcessObjectList` (macOS 14.2+) to check if any
///    other process (`pid != std::process::id()`) currently has `kAudioProcessPropertyIsRunningInput == 1`
///    (detects Meet/Zoom/FaceTime/Teams/Slack/Discord/Telegram calls in any app or browser).
/// 2. Falls back to checking known active call helper daemons (`CptHost` for Zoom active meeting).
pub fn detect_active_call() -> bool {
    #[cfg(target_os = "macos")]
    {
        macos_call::is_other_process_using_mic() || macos_call::has_active_call_daemon()
    }
    #[cfg(not(target_os = "macos"))]
    {
        false
    }
}

#[cfg(target_os = "macos")]
mod macos_call {
    use objc2_core_audio::{
        kAudioObjectPropertyElementMain, kAudioObjectPropertyScopeGlobal,
        kAudioObjectSystemObject, AudioObjectGetPropertyData, AudioObjectGetPropertyDataSize,
        AudioObjectPropertyAddress,
    };
    use std::ffi::c_void;
    use std::ptr::NonNull;

    // FourCC CoreAudio process object selectors (macOS 14.2+, zero TCC prompts).
    const K_AUDIO_HARDWARE_PROPERTY_PROCESS_OBJECT_LIST: u32 = u32::from_be_bytes(*b"prs#");
    const K_AUDIO_PROCESS_PROPERTY_PID: u32 = u32::from_be_bytes(*b"ppid");
    const K_AUDIO_PROCESS_PROPERTY_IS_RUNNING_INPUT: u32 = u32::from_be_bytes(*b"prin");

    pub fn is_other_process_using_mic() -> bool {
        let own_pid = std::process::id() as i32;
        let list_addr = AudioObjectPropertyAddress {
            mSelector: K_AUDIO_HARDWARE_PROPERTY_PROCESS_OBJECT_LIST,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain,
        };
        let mut bytes: u32 = 0;
        let status = unsafe {
            AudioObjectGetPropertyDataSize(
                kAudioObjectSystemObject as u32,
                NonNull::from(&list_addr),
                0,
                std::ptr::null(),
                NonNull::from(&mut bytes),
            )
        };
        if status != 0 || bytes < size_of::<u32>() as u32 {
            return false;
        }
        let count = (bytes as usize) / size_of::<u32>();
        let mut objects = vec![0u32; count];
        let mut out_bytes = bytes;
        let status = unsafe {
            AudioObjectGetPropertyData(
                kAudioObjectSystemObject as u32,
                NonNull::from(&list_addr),
                0,
                std::ptr::null(),
                NonNull::from(&mut out_bytes),
                NonNull::new(objects.as_mut_ptr().cast::<c_void>()).expect("non-null vec"),
            )
        };
        if status != 0 {
            return false;
        }
        let actual = (out_bytes as usize) / size_of::<u32>();
        let pid_addr = AudioObjectPropertyAddress {
            mSelector: K_AUDIO_PROCESS_PROPERTY_PID,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain,
        };
        let input_addr = AudioObjectPropertyAddress {
            mSelector: K_AUDIO_PROCESS_PROPERTY_IS_RUNNING_INPUT,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain,
        };
        for &obj_id in &objects[..actual.min(objects.len())] {
            let mut running_input: u32 = 0;
            let mut sz = size_of::<u32>() as u32;
            let st = unsafe {
                AudioObjectGetPropertyData(
                    obj_id,
                    NonNull::from(&input_addr),
                    0,
                    std::ptr::null(),
                    NonNull::from(&mut sz),
                    NonNull::from(&mut running_input).cast(),
                )
            };
            if st != 0 || running_input == 0 {
                continue;
            }
            let mut pid: i32 = 0;
            let mut pid_sz = size_of::<i32>() as u32;
            let pst = unsafe {
                AudioObjectGetPropertyData(
                    obj_id,
                    NonNull::from(&pid_addr),
                    0,
                    std::ptr::null(),
                    NonNull::from(&mut pid_sz),
                    NonNull::from(&mut pid).cast(),
                )
            };
            if pst == 0 && pid > 0 && pid != own_pid {
                return true;
            }
        }
        false
    }

    pub fn has_active_call_daemon() -> bool {
        // Zoom spawns `CptHost` strictly during an active meeting.
        crate::os::ax::running_regular_apps().iter().any(|app| {
            let low = app.app_name.to_ascii_lowercase();
            low == "cpthost"
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silence_keeps_cloud_stt_and_live_capture_inactive_in_always_on() {
        assert!(!should_activate_cloud_and_capture(false, false));
        assert!(!should_activate_cloud_and_capture(false, true));
        assert!(!should_activate_cloud_and_capture(true, false));
        assert!(should_activate_cloud_and_capture(true, true));
    }

    #[test]
    fn proximity_gate_drops_quiet_room_speech_locally_before_cloud_socket() {
        // -52 dBFS (~0.0025 linear) is quieter than -46 dBFS -> dropped locally.
        let (passed_quiet, db_quiet) = passes_proximity_gate(0.0025, DEFAULT_ALWAYS_ON_MIN_RMS_DB);
        assert!(!passed_quiet, "distant voice ({db_quiet:.1} dB) must be dropped locally");
        // -42.9 dBFS (~0.00716 linear, quiet normal speech on MacBook Pro mic) -> passes at -46.0 dBFS.
        let quiet_user_rms = 10.0_f32.powf(-42.9 / 20.0);
        let (passed_soft, db_soft) = passes_proximity_gate(quiet_user_rms, DEFAULT_ALWAYS_ON_MIN_RMS_DB);
        assert!(passed_soft, "user voice at {db_soft:.1} dB must pass -46.0 dBFS gate");
        // -24 dBFS (~0.063 linear) is close user speech -> passes.
        let (passed_close, db_close) = passes_proximity_gate(0.063, DEFAULT_ALWAYS_ON_MIN_RMS_DB);
        assert!(passed_close, "near-field voice ({db_close:.1} dB) must pass");
    }

    #[test]
    fn conversation_mode_enters_after_two_side_talks_and_resets_after_silence_timeout() {
        let mut filter = ConversationFilter::default();
        let t0 = Instant::now();

        // 1st short conversational utterance -> dropped at Layer 1, not yet conversation_mode.
        assert_eq!(
            filter.evaluate("смотри", false, false, t0),
            Layer1Verdict::Drop {
                layer: "layer1_interjection",
                conversation_mode: false,
            }
        );

        // 2nd side_talk within 20s -> enters conversation_mode!
        assert_eq!(
            filter.evaluate("слушай, отправь ему завтра", false, false, t0 + Duration::from_secs(6)),
            Layer1Verdict::Drop {
                layer: "layer1_turn_gate",
                conversation_mode: true,
            }
        );
        assert!(filter.is_conversation_mode(t0 + Duration::from_secs(10)));

        // Inside conversation_mode, even a normal command WITHOUT wake word is quietly dropped.
        assert_eq!(
            filter.evaluate("открой телеграм", false, false, t0 + Duration::from_secs(12)),
            Layer1Verdict::Drop {
                layer: "layer1_conversation_mode",
                conversation_mode: true,
            }
        );

        // Explicit wake word ("Шеф" / "Chief") passes immediately even in conversation_mode!
        assert_eq!(
            filter.evaluate("Шеф, открой телеграм", false, false, t0 + Duration::from_secs(14)),
            Layer1Verdict::Pass {
                explicit_wake: true,
                conversation_mode: true,
            }
        );

        // After 28s of silence, conversation_mode automatically resets.
        let after_silence = t0 + Duration::from_secs(14) + CONVERSATION_MODE_SILENCE_RESET;
        assert!(!filter.is_conversation_mode(after_silence));
        assert_eq!(
            filter.evaluate("открой телеграм", false, false, after_silence),
            Layer1Verdict::Pass {
                explicit_wake: false,
                conversation_mode: false,
            }
        );
    }

    #[test]
    fn ambient_ring_buffer_keeps_last_three_respects_ttl_and_leaves_static_cache_prefix_untouched() {
        let mut ring = AmbientRingBuffer::default();
        let t0 = Instant::now();
        ring.push("привет, как дела", true, t0);
        ring.push("слушай, посмотри контракт", true, t0 + Duration::from_secs(5));
        ring.push("да, давай потом обсудим", true, t0 + Duration::from_secs(10));
        ring.push("скинь ему файл позже", true, t0 + Duration::from_secs(15));

        let (block, count) = ring.dynamic_context_block(t0 + Duration::from_secs(20));
        let block = block.expect("fresh ambient context");
        assert_eq!(count, 3, "only last 3 utterances kept");
        assert!(!block.contains("привет, как дела"), "oldest evicted");
        assert!(block.contains("скинь ему файл позже"));

        // Verify injecting ambient_context into dynamic request parts NEVER touches static prefix!
        let dir = tempfile::tempdir().unwrap();
        let registry = crate::tools::Registry::new(dir.path()).unwrap();
        let tools = registry.definitions_for_model(crate::brain::Model::Haiku, true).0;
        let plain = crate::brain::request_body_with_options(
            crate::brain::Model::Haiku,
            &[serde_json::json!({"role": "user", "content": "скинь ему файл"})],
            tools.clone(),
            "## Preferences\n- City: Wroclaw",
            false,
            None,
            false,
        );
        let with_ambient = crate::brain::request_body_with_options(
            crate::brain::Model::Haiku,
            &[serde_json::json!({"role": "user", "content": format!("{block}\n\nскинь ему файл")})],
            tools,
            "## Preferences\n- City: Wroclaw",
            false,
            Some(ALWAYS_ON_EXECUTION_HINT),
            false,
        );
        assert_eq!(
            serde_json::to_string(&plain["system"][0]).unwrap(),
            serde_json::to_string(&with_ambient["system"][0]).unwrap(),
            "static system cache prefix must stay byte-identical"
        );
        assert_eq!(
            serde_json::to_string(&plain["tools"]).unwrap(),
            serde_json::to_string(&with_ambient["tools"]).unwrap(),
            "cached tools prefix must stay byte-identical"
        );

        // After 45s TTL, all entries expire cleanly.
        let (expired, exp_count) = ring.dynamic_context_block(t0 + Duration::from_secs(65));
        assert!(expired.is_none() && exp_count == 0);
    }

    #[test]
    fn active_call_autopause_and_ambient_budget_guard_transition_cleanly() {
        let mut rt = AlwaysOnRuntime::default();
        assert_eq!(rt.state, AlwaysOnState::Off);
        assert_eq!(rt.set_enabled(true), AlwaysOnState::Listening);

        // Call begins -> PausedCall, resumes automatically when call ends.
        assert_eq!(rt.on_call_status(true), Some(AlwaysOnState::PausedCall));
        assert_eq!(rt.state.paused_reason(), "active_call");
        assert_eq!(rt.on_call_status(true), None, "idempotent");
        assert_eq!(rt.on_call_status(false), Some(AlwaysOnState::Listening));
        assert_eq!(rt.state.paused_reason(), "none");

        // Ambient budget guard: > 180s of pure side_talk within 5 minutes pauses Always-On.
        let t0 = Instant::now();
        assert!(!rt.budget_guard.record(70.0, true, t0));
        assert!(!rt.budget_guard.record(70.0, true, t0 + Duration::from_secs(60)));
        assert!(
            rt.budget_guard.record(50.0, true, t0 + Duration::from_secs(120)),
            "190s of pure side_talk inside 5m window must trip ambient_budget_guard"
        );
        assert!(rt.pause_for_budget());
        assert_eq!(rt.state, AlwaysOnState::PausedBudget);
        assert_eq!(rt.state.paused_reason(), "ambient_budget_guard");

        // A single real command inside the 5-minute window prevents false budget guard trips.
        let mut guard2 = AmbientBudgetGuard::default();
        assert!(!guard2.record(100.0, true, t0));
        assert!(!guard2.record(10.0, false, t0 + Duration::from_secs(30)));
        assert!(!guard2.record(100.0, true, t0 + Duration::from_secs(60)));
    }

    #[test]
    fn always_on_fail_closed_requires_confirmation_for_messaging_mail_and_mutating_without_wake() {
        assert!(always_on_requires_confirmation(
            InputSource::AlwaysOn,
            false,
            Some("Telegram"),
            false
        ));
        assert!(always_on_requires_confirmation(
            InputSource::AlwaysOn,
            false,
            Some("Mail"),
            false
        ));
        assert!(always_on_requires_confirmation(
            InputSource::AlwaysOn,
            false,
            Some("Notes"),
            true
        ));
        // With explicit wake word or via Hotkey, normal safety policy applies.
        assert!(!always_on_requires_confirmation(
            InputSource::AlwaysOn,
            true,
            Some("Telegram"),
            false
        ));
        assert!(!always_on_requires_confirmation(
            InputSource::Hotkey,
            false,
            Some("Telegram"),
            false
        ));
    }
}
