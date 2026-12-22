//! Assistant state machine: idle, listening, thinking, acting and speaking.
//!
//! Shared runtime flags (cancel token, mic toggle, spend) live here too, so
//! the UI, tray, shortcuts and (later) audio/brain threads use one source of truth.

use serde::Serialize;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use tokio::sync::Notify;

use crate::config::Config;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    Idle,
    Listening,
    Thinking,
    Acting,
    Speaking,
}

impl Phase {
    /// Label shown in the HUD header and tray.
    pub fn label(self) -> &'static str {
        match self {
            Phase::Idle => "Idle",
            Phase::Listening => "Hearing you",
            Phase::Thinking => "Thinking",
            Phase::Acting => "Acting",
            Phase::Speaking => "Speaking",
        }
    }

    /// Allowed transitions. Any phase may drop to Idle (stop / kill-switch / error).
    /// Speaking or acting may return to Listening on barge-in.
    pub fn can_go(self, next: Phase) -> bool {
        use Phase::*;
        matches!(
            (self, next),
            (_, Idle)
                | (Idle, Listening)
                | (Idle, Thinking)
                | (Listening, Thinking)
                | (Thinking, Speaking)
                | (Thinking, Acting)
                | (Acting, Thinking)
                | (Acting, Speaking)
                | (Acting, Listening)
                | (Speaking, Thinking)
                | (Speaking, Acting)
                | (Speaking, Listening)
        ) || self == next
    }
}

/// Lightweight per-turn cancellation token shared across LLM streaming, tool waits, and TTS.
#[derive(Clone, Default)]
pub struct CancellationToken(Arc<(AtomicBool, Notify)>);

impl CancellationToken {
    pub fn new() -> Self {
        Self(Arc::new((AtomicBool::new(false), Notify::new())))
    }

    pub fn cancel(&self) {
        self.0 .0.store(true, Ordering::SeqCst);
        self.0 .1.notify_waiters();
    }

    pub fn is_cancelled(&self) -> bool {
        self.0 .0.load(Ordering::SeqCst)
    }

    pub async fn cancelled(&self) {
        let notified = self.0 .1.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        if !self.is_cancelled() {
            notified.await;
        }
    }

    fn same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

pub struct AppState {
    phase: Mutex<Phase>,
    pub turn: Arc<tokio::sync::Mutex<()>>,
    active_turn_token: Mutex<Option<CancellationToken>>,
    last_interrupt_reason: Mutex<Option<String>>,
    stop_generation: AtomicU64,
    stopped: Notify,
    /// Shared kill-switch: Stop button, wake word, TTS thread and GUI loop all observe it.
    pub cancel: Arc<AtomicBool>,
    pub mic_enabled: AtomicBool,
    voice_turn_active: AtomicBool,
    /// True while an open follow-up window is silently waiting for speech onset.
    /// Keeps `live_capture`'s 2 fps frame sampler stopped until the user actually speaks.
    followup_waiting: AtomicBool,
    /// Today's Anthropic spend in hundredths of a cent (fed by brain/budget.rs in Phase 2).
    spend_today_centi_cents: AtomicU64,
    pub config: Config,
}

impl AppState {
    pub fn new(config: Config) -> Self {
        Self {
            phase: Mutex::new(Phase::Idle),
            turn: Arc::new(tokio::sync::Mutex::new(())),
            active_turn_token: Mutex::new(None),
            last_interrupt_reason: Mutex::new(None),
            stop_generation: AtomicU64::new(0),
            stopped: Notify::new(),
            cancel: Arc::new(AtomicBool::new(false)),
            mic_enabled: AtomicBool::new(config.audio.enabled),
            voice_turn_active: AtomicBool::new(false),
            followup_waiting: AtomicBool::new(false),
            spend_today_centi_cents: AtomicU64::new(0),
            config,
        }
    }

    pub fn install_turn_token(&self) -> CancellationToken {
        let token = CancellationToken::new();
        *self
            .active_turn_token
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(token.clone());
        token
    }

    pub fn clear_turn_token(&self, token: &CancellationToken) {
        let mut slot = self
            .active_turn_token
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if slot.as_ref().is_some_and(|cur| cur.same(token)) {
            *slot = None;
        }
    }

    /// Cancels the active per-turn token and global cancel flag immediately.
    pub fn interrupt_turn(&self, reason: &str) -> u64 {
        tracing::info!(reason, "Interrupting active Chief turn");
        *self
            .last_interrupt_reason
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(reason.to_owned());
        if let Some(token) = self
            .active_turn_token
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
        {
            token.cancel();
        }
        self.cancel_all()
    }

    pub fn take_interrupt_reason(&self) -> Option<String> {
        self.last_interrupt_reason
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
    }

    pub fn phase(&self) -> Phase {
        *self.phase.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Attempts a transition; returns the new phase on success.
    pub fn transition(&self, next: Phase) -> Result<Phase, Phase> {
        let mut cur = self.phase.lock().unwrap_or_else(|e| e.into_inner());
        if cur.can_go(next) {
            if *cur == Phase::Idle && next != Phase::Idle {
                self.cancel.store(false, Ordering::SeqCst);
            }
            if next != Phase::Listening {
                self.followup_waiting.store(false, Ordering::Release);
            }
            *cur = next;
            Ok(next)
        } else {
            Err(*cur)
        }
    }

    pub fn transition_in_turn(&self, next: Phase) -> Result<Phase, Phase> {
        let mut current = self.phase.lock().unwrap_or_else(|e| e.into_inner());
        if self.cancel.load(Ordering::SeqCst) || !current.can_go(next) {
            return Err(*current);
        }
        if next != Phase::Listening {
            self.followup_waiting.store(false, Ordering::Release);
        }
        *current = next;
        Ok(next)
    }

    /// Fires the kill-switch and forces Idle.
    pub fn set_voice_turn_active(&self, active: bool) {
        self.voice_turn_active.store(active, Ordering::Release);
    }

    pub fn voice_turn_active(&self) -> bool {
        self.voice_turn_active.load(Ordering::Acquire)
    }

    pub fn set_followup_waiting(&self, waiting: bool) {
        self.followup_waiting.store(waiting, Ordering::Release);
    }

    pub fn followup_waiting(&self) -> bool {
        self.followup_waiting.load(Ordering::Acquire)
    }

    pub fn cancel_all(&self) -> u64 {
        let mut phase = self.phase.lock().unwrap_or_else(|e| e.into_inner());
        self.cancel.store(true, Ordering::SeqCst);
        self.voice_turn_active.store(false, Ordering::Release);
        self.followup_waiting.store(false, Ordering::Release);
        if let Some(token) = self
            .active_turn_token
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
        {
            token.cancel();
        }
        *phase = Phase::Idle;
        let generation = self.stop_generation.fetch_add(1, Ordering::SeqCst) + 1;
        self.stopped.notify_waiters();
        generation
    }

    pub fn stop_generation(&self) -> u64 {
        self.stop_generation.load(Ordering::SeqCst)
    }

    pub fn begin_capture(&self, generation: u64) -> bool {
        let mut phase = self.phase.lock().unwrap_or_else(|e| e.into_inner());
        if *phase != Phase::Idle || !self.mic_enabled() || self.stop_generation() != generation {
            return false;
        }
        self.cancel.store(false, Ordering::SeqCst);
        *phase = Phase::Listening;
        true
    }

    pub fn set_mic_enabled(&self, enabled: bool) {
        self.mic_enabled.store(enabled, Ordering::SeqCst);
    }

    pub async fn wait_for_stop(&self) {
        let stopped = self.stopped.notified();
        tokio::pin!(stopped);
        stopped.as_mut().enable();
        if !self.cancel.load(Ordering::SeqCst) {
            stopped.await;
        }
    }

    pub fn toggle_mic(&self) -> bool {
        !self.mic_enabled.fetch_xor(true, Ordering::SeqCst)
    }

    pub fn mic_enabled(&self) -> bool {
        self.mic_enabled.load(Ordering::SeqCst)
    }

    pub fn spend_today_cents(&self) -> f64 {
        self.spend_today_centi_cents.load(Ordering::Relaxed) as f64 / 100.0
    }

    pub fn set_spend_today_cents(&self, cents: f64) {
        self.spend_today_centi_cents.store((cents * 100.0).round() as u64, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn happy_path_and_barge_in() {
        let s = AppState::new(Config::default());
        for p in [
            Phase::Listening,
            Phase::Thinking,
            Phase::Acting,
            Phase::Speaking,
            Phase::Listening,
        ] {
            assert_eq!(s.transition(p), Ok(p));
        }
    }

    #[test]
    fn illegal_transition_is_rejected() {
        let s = AppState::new(Config::default());
        assert_eq!(s.transition(Phase::Speaking), Err(Phase::Idle));
        assert_eq!(s.phase(), Phase::Idle);
    }

    #[test]
    fn cancel_forces_idle_and_new_turn_clears_token() {
        let s = AppState::new(Config::default());
        s.transition(Phase::Listening).unwrap();
        s.cancel_all();
        assert!(s.cancel.load(Ordering::SeqCst));
        assert_eq!(s.phase(), Phase::Idle);
        s.transition(Phase::Listening).unwrap();
        assert!(!s.cancel.load(Ordering::SeqCst));
    }

    #[test]
    fn keyboard_interrupt_cancels_active_turn_token_and_forces_idle_within_15ms() {
        let s = AppState::new(Config::default());
        s.transition(Phase::Listening).unwrap();
        s.transition(Phase::Thinking).unwrap();
        s.transition(Phase::Speaking).unwrap();
        let token = s.install_turn_token();
        s.set_voice_turn_active(true);
        let started = std::time::Instant::now();
        let generation = s.interrupt_turn("keyboard_interrupt");
        assert!(
            started.elapsed() < std::time::Duration::from_millis(15),
            "keyboard interrupt must cancel within 15ms"
        );
        assert_eq!(generation, 1);
        assert!(token.is_cancelled(), "active router turn token must be cancelled");
        assert!(s.cancel.load(Ordering::SeqCst));
        assert_eq!(s.phase(), Phase::Idle);
        assert!(!s.voice_turn_active());
        assert_eq!(s.take_interrupt_reason().as_deref(), Some("keyboard_interrupt"));
    }

    #[test]
    fn mic_toggle_and_spend() {
        let s = AppState::new(Config::default());
        assert!(!s.toggle_mic());
        assert!(s.toggle_mic());
        s.set_spend_today_cents(1.25);
        s.set_spend_today_cents(1.75);
        assert!((s.spend_today_cents() - 1.75).abs() < 1e-9);
    }
}
