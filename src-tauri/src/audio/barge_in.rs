//! Full-duplex voice barge-in gate: 500ms pre-roll ring buffer, 120ms duck onset,
//! 300ms sustained speech hard-cut, and automatic restore on brief coughs/noise spikes.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use super::capture::{rms, RATE};

pub const PREROLL_MS: u32 = 1000;
pub const DUCK_ONSET_MS: u32 = 96;
pub const CUT_ONSET_MS: u32 = 128;
pub const RESTORE_SILENCE_MS: u32 = 300;
pub const DEFAULT_MIN_RMS: f32 = 0.015;
pub const TAIL_PREROLL_MS: u32 = 800;
pub const TAIL_QUIET_TTS_RMS: f32 = 0.002;
pub const TAIL_SETTLE_MS: u32 = 150;
pub const TAIL_SPEECH_RMS: f32 = 0.004;
pub const TAIL_MIN_SPEECH_MS: u32 = 64;
pub const TAIL_FRESH: Duration = Duration::from_millis(1000);

fn ms_to_samples(ms: u32) -> usize {
    (RATE as u64 * u64::from(ms) / 1000) as usize
}

#[derive(Debug, PartialEq)]
pub enum BargeInAction {
    None,
    /// Continuous speech reached ~120ms: smoothly duck TTS playback to ~20%.
    Duck,
    /// Speech stopped before ~300ms (brief noise/cough): restore TTS to 100%.
    Restore,
    /// Sustained speech reached >=300ms: hard-cut TTS and prepend ~500ms pre-roll to STT.
    Trigger(Vec<f32>),
}

pub struct BargeInGate {
    preroll: VecDeque<f32>,
    preroll_cap: usize,
    duck_samples: usize,
    cut_samples: usize,
    restore_silence_samples: usize,
    min_rms: f32,
    speech_samples: usize,
    quiet_samples: usize,
    ducked: bool,
}

impl Default for BargeInGate {
    fn default() -> Self {
        Self::new(DEFAULT_MIN_RMS)
    }
}

impl BargeInGate {
    pub fn new(min_rms: f32) -> Self {
        let preroll_cap = ms_to_samples(PREROLL_MS);
        Self {
            preroll: VecDeque::with_capacity(preroll_cap),
            preroll_cap,
            duck_samples: ms_to_samples(DUCK_ONSET_MS),
            cut_samples: ms_to_samples(CUT_ONSET_MS),
            restore_silence_samples: ms_to_samples(RESTORE_SILENCE_MS),
            min_rms: min_rms.max(0.0),
            speech_samples: 0,
            quiet_samples: 0,
            ducked: false,
        }
    }

    pub fn reset(&mut self) {
        self.preroll.clear();
        self.speech_samples = 0;
        self.quiet_samples = 0;
        self.ducked = false;
    }

    pub fn is_ducked(&self) -> bool {
        self.ducked
    }

    pub fn threshold(&self) -> f32 {
        self.min_rms
    }

    pub fn push(&mut self, frame: &[f32], vad_detected: bool) -> BargeInAction {
        let excess = (self.preroll.len() + frame.len()).saturating_sub(self.preroll_cap);
        self.preroll.drain(..excess.min(self.preroll.len()));
        self.preroll.extend(frame.iter().copied());

        let threshold = self.threshold();
        let speech = vad_detected && rms(frame) >= threshold;
        if speech {
            self.speech_samples += frame.len();
            self.quiet_samples = 0;
            if self.speech_samples >= self.cut_samples {
                let audio: Vec<f32> = self.preroll.drain(..).collect();
                self.speech_samples = 0;
                self.quiet_samples = 0;
                self.ducked = false;
                return BargeInAction::Trigger(audio);
            }
            if !self.ducked && self.speech_samples >= self.duck_samples {
                self.ducked = true;
                return BargeInAction::Duck;
            }
            return BargeInAction::None;
        }

        if self.speech_samples > 0 {
            self.quiet_samples += frame.len();
            if self.quiet_samples >= self.restore_silence_samples {
                let was_ducked = self.ducked;
                self.speech_samples = 0;
                self.quiet_samples = 0;
                self.ducked = false;
                if was_ducked {
                    return BargeInAction::Restore;
                }
            }
        }
        BargeInAction::None
    }
}

#[derive(Default)]
pub struct TtsTail {
    frames: VecDeque<(Vec<f32>, bool)>,
    samples: usize,
    quiet_samples: usize,
    speech_samples: usize,
    last_push: Option<Instant>,
}

impl TtsTail {
    pub fn push(&mut self, aec_frame: &[f32], vad_detected: bool, tts_rms: f32, now: Instant) {
        if tts_rms > DEFAULT_MIN_RMS {
            *self = Self::default();
            return;
        }
        self.last_push = Some(now);
        self.quiet_samples = if tts_rms < TAIL_QUIET_TTS_RMS {
            self.quiet_samples + aec_frame.len()
        } else {
            0
        };
        let speech = vad_detected
            && rms(aec_frame) >= TAIL_SPEECH_RMS
            && self.quiet_samples >= ms_to_samples(TAIL_SETTLE_MS);
        if speech {
            self.speech_samples += aec_frame.len();
        }
        self.samples += aec_frame.len();
        self.frames.push_back((aec_frame.to_vec(), speech));
        while self.samples > ms_to_samples(TAIL_PREROLL_MS) {
            let Some((old, was_speech)) = self.frames.pop_front() else { break };
            self.samples -= old.len();
            if was_speech {
                self.speech_samples -= old.len();
            }
        }
    }

    pub fn take_speech(&mut self, now: Instant) -> Option<Vec<f32>> {
        let tail = std::mem::take(self);
        let fresh = tail.last_push.is_some_and(|at| now.saturating_duration_since(at) <= TAIL_FRESH);
        (fresh && tail.speech_samples >= ms_to_samples(TAIL_MIN_SPEECH_MS))
            .then(|| tail.frames.into_iter().flat_map(|(frame, _)| frame).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::kws_vad::{SpeechTracker, Utterance, DEFAULT_GRACE_MS};

    const BLOCK: usize = 512;

    fn tail_with_tts_then_user(user_level: f32, user_vad: bool, quiet_blocks_before_user: usize) -> TtsTail {
        let now = Instant::now();
        let mut tail = TtsTail::default();
        for _ in 0..20 {
            tail.push(&[0.3; BLOCK], true, 0.12, now);
        }
        for _ in 0..quiet_blocks_before_user {
            tail.push(&[0.0002; BLOCK], false, 0.0004, now);
        }
        for _ in 0..10 {
            tail.push(&[user_level; BLOCK], user_vad, 0.0003, now);
        }
        tail
    }

    #[test]
    fn speech_on_the_tts_tail_is_prepended_to_the_follow_up_utterance() {
        let mut tail = tail_with_tts_then_user(0.011, true, 5);
        let preroll = tail.take_speech(Instant::now()).expect("user speech on the quiet TTS tail is kept");
        assert!(preroll.len() <= ms_to_samples(TAIL_PREROLL_MS));
        assert!(!preroll.contains(&0.3), "loud TTS frames never enter the follow-up audio");
        let first_word = preroll.iter().position(|&s| s == 0.011).unwrap();
        assert!(preroll[..first_word].iter().all(|&s| s == 0.0002));

        let mut tracker = SpeechTracker::new(700, DEFAULT_GRACE_MS);
        tracker.reset_with_grace(7000);
        tracker.seed_followup_preroll(&preroll);
        for _ in 0..10 {
            let _ = tracker.push(&[0.05; BLOCK], true, false);
        }
        let audio = (0..40)
            .find_map(|_| match tracker.push(&[0.0; BLOCK], false, false) {
                Utterance::Speech(audio) => Some(audio),
                _ => None,
            })
            .expect("follow-up utterance finishes after the normal hangover");
        assert_eq!(&audio[..preroll.len()], &preroll[..], "the opening syllables come first");
        assert_eq!(audio[preroll.len()], 0.05);
    }

    #[test]
    fn follow_up_keeps_its_own_hangover_after_a_tail_seed() {
        let mut tracker = SpeechTracker::new(700, DEFAULT_GRACE_MS);
        tracker.seed_followup_preroll(&[0.011; BLOCK * 4]);
        let done_after = (1..=40)
            .find(|_| matches!(tracker.push(&[0.0; BLOCK], false, false), Utterance::Speech(_)))
            .unwrap();
        assert!(done_after * 32 >= 700, "a pause mid-command must not end it at the 280ms barge-in hangover");
    }

    #[test]
    fn tts_echo_and_noise_on_the_tail_never_seed_a_follow_up() {
        let echo_during_tts = {
            let mut tail = TtsTail::default();
            for _ in 0..20 {
                tail.push(&[0.02; BLOCK], true, 0.09, Instant::now());
            }
            tail
        };
        for (case, mut tail) in [
            ("echo while TTS is loud", echo_during_tts),
            ("faint AEC residual", tail_with_tts_then_user(0.0003, true, 5)),
            ("noise without voice", tail_with_tts_then_user(0.011, false, 5)),
            ("speech inside the 150ms after TTS", {
                let now = Instant::now();
                let mut tail = TtsTail::default();
                tail.push(&[0.3; BLOCK], true, 0.12, now);
                tail.push(&[0.011; BLOCK], true, 0.0003, now);
                tail.push(&[0.011; BLOCK], true, 0.0003, now);
                tail
            }),
        ] {
            assert_eq!(tail.take_speech(Instant::now()), None, "{case}");
        }
    }

    #[test]
    fn a_stale_tail_is_dropped_and_take_empties_it() {
        let mut stale = tail_with_tts_then_user(0.011, true, 5);
        assert_eq!(stale.take_speech(Instant::now() + TAIL_FRESH + Duration::from_millis(1)), None);
        let mut fresh = tail_with_tts_then_user(0.011, true, 5);
        assert!(fresh.take_speech(Instant::now()).is_some());
        assert_eq!(fresh.take_speech(Instant::now()), None, "one tail seeds at most one follow-up");
    }

    #[test]
    fn brief_noise_ducks_at_96ms_then_restores_without_cutting() {
        let mut gate = BargeInGate::default();
        let speech = vec![0.08_f32; 512]; // 32ms per block
        let quiet = vec![0.0_f32; 512];

        // First 3 blocks = 96ms (<120ms): no duck yet
        for _ in 0..2 {
            assert_eq!(gate.push(&speech, true), BargeInAction::None);
            assert!(!gate.is_ducked());
        }
        // 4th block = 128ms (>=120ms): smoothly duck TTS
        assert_eq!(gate.push(&speech, true), BargeInAction::Duck);
        assert!(gate.is_ducked());

        // 2 more blocks = 192ms (<240ms): stay ducked, do not cut
        for _ in 0..9 {
            assert_eq!(gate.push(&quiet, false), BargeInAction::None);
        }
        assert_eq!(gate.push(&quiet, false), BargeInAction::Restore);
        assert!(!gate.is_ducked());
    }

    #[test]
    fn sustained_speech_cuts_at_128ms_and_prepends_1000ms_preroll() {
        let mut gate = BargeInGate::default();
        let lead = vec![0.005_f32; 512]; // quiet lead-in (tagged 0.005)
        let speech = vec![0.09_f32; 512]; // 32ms per block

        // Fill 800ms lead-in before speech starts so the 1000ms ring buffer starts with lead-in.
        for _ in 0..25 {
            assert_eq!(gate.push(&lead, false), BargeInAction::None);
        }

        let mut ducked = false;
        let mut triggered = None;
        for _ in 0..10 {
            match gate.push(&speech, true) {
                BargeInAction::None => {}
                BargeInAction::Duck => ducked = true,
                BargeInAction::Restore => panic!("must not restore during sustained speech"),
                BargeInAction::Trigger(preroll) => {
                    triggered = Some(preroll);
                    break;
                }
            }
        }
        assert!(ducked, "must duck before hard cut");
        let preroll = triggered.expect("must trigger hard cut at 128ms");
        assert!(preroll.len() <= ms_to_samples(PREROLL_MS));
        assert!(preroll.len() >= ms_to_samples(800));
        // Beginning of 1000ms ring buffer retains pre-speech lead-in so first word ("Стоп") isn't clipped.
        assert_eq!(preroll[0], 0.005_f32);
        assert_eq!(*preroll.last().unwrap(), 0.09_f32);
        assert!(!gate.is_ducked());
    }

    #[test]
    fn low_energy_residual_echo_never_triggers_barge_in() {
        let mut gate = BargeInGate::default();
        let faint_echo = vec![0.006_f32; 512]; // below DEFAULT_MIN_RMS (0.015)
        for _ in 0..20 {
            assert_eq!(gate.push(&faint_echo, true), BargeInAction::None);
        }
        assert!(!gate.is_ducked());
    }

    #[test]
    fn post_aec_residual_echo_stays_closed_while_user_speech_opens() {
        let mut gate = BargeInGate::default();
        for _ in 0..40 {
            let residual_echo = vec![0.008_f32; 512];
            assert_eq!(
                gate.push(&residual_echo, true),
                BargeInAction::None,
                "AEC residual echo below threshold must never trigger barge-in"
            );
        }
        assert!(!gate.is_ducked());

        let mut trigger_at = None;
        for idx in 0..8 {
            let speech = vec![0.08_f32; 512];
            if let BargeInAction::Trigger(preroll) = gate.push(&speech, true) {
                trigger_at = Some((idx + 1) * 32);
                assert_eq!(preroll.len(), ms_to_samples(PREROLL_MS));
                break;
            }
        }
        let ms = trigger_at.expect("post-AEC user speech above threshold must trigger barge-in");
        assert!(
            (120..=160).contains(&ms),
            "barge-in onset must fire within ~120-160ms, got {ms}ms"
        );
    }
}
