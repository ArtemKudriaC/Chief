//! Assistant state machine: idle, listening, thinking, acting and speaking.
//!
//! Shared runtime flags (cancel token, mic toggle, spend) live here too, so
//! the UI, tray, shortcuts and (later) audio/brain threads use one source of truth.

use serde::Serialize;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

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
                | (Speaking, Listening)
        ) || self == next
    }
}

pub struct AppState {
    phase: Mutex<Phase>,
    /// Shared kill-switch: Stop button, wake word, TTS thread and GUI loop all observe it.
    pub cancel: Arc<AtomicBool>,
    pub mic_enabled: AtomicBool,
    /// Today's Anthropic spend in hundredths of a cent (fed by brain/budget.rs in Phase 2).
    spend_today_centi_cents: AtomicU64,
    pub config: Config,
}

impl AppState {
    pub fn new(config: Config) -> Self {
        Self {
            phase: Mutex::new(Phase::Idle),
            cancel: Arc::new(AtomicBool::new(false)),
            mic_enabled: AtomicBool::new(true),
            spend_today_centi_cents: AtomicU64::new(0),
            config,
        }
    }

    pub fn phase(&self) -> Phase {
        *self.phase.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Attempts a transition; returns the new phase on success.
    pub fn transition(&self, next: Phase) -> Result<Phase, Phase> {
        let mut cur = self.phase.lock().unwrap_or_else(|e| e.into_inner());
        if cur.can_go(next) {
            *cur = next;
            if next != Phase::Idle {
                self.cancel.store(false, Ordering::SeqCst);
            }
            Ok(next)
        } else {
            Err(*cur)
        }
    }

    /// Fires the kill-switch and forces Idle.
    pub fn cancel_all(&self) {
        self.cancel.store(true, Ordering::SeqCst);
        *self.phase.lock().unwrap_or_else(|e| e.into_inner()) = Phase::Idle;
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

    #[allow(dead_code)] // wired by brain/budget.rs in Phase 2
    pub fn add_spend_cents(&self, cents: f64) {
        let add = (cents * 100.0).round().max(0.0) as u64;
        self.spend_today_centi_cents.fetch_add(add, Ordering::Relaxed);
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
    fn mic_toggle_and_spend() {
        let s = AppState::new(Config::default());
        assert!(!s.toggle_mic());
        assert!(s.toggle_mic());
        s.add_spend_cents(1.25);
        s.add_spend_cents(0.5);
        assert!((s.spend_today_cents() - 1.75).abs() < 1e-9);
    }
}
