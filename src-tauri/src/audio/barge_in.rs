//! Full-duplex voice barge-in gate: 500ms pre-roll ring buffer, 120ms duck onset,
//! 300ms sustained speech hard-cut, and automatic restore on brief coughs/noise spikes.

use std::collections::VecDeque;

use super::capture::{rms, RATE};

pub const PREROLL_MS: u32 = 1000;
pub const DUCK_ONSET_MS: u32 = 96;
pub const CUT_ONSET_MS: u32 = 128;
pub const RESTORE_SILENCE_MS: u32 = 300;
/// Residual-echo energy gate on top of Silero VAD during active TTS playback.
pub const DEFAULT_MIN_RMS: f32 = 0.015;
pub const DEFAULT_ECHO_MARGIN: f32 = 0.55;
pub const ECHO_ENVELOPE_RELEASE: f32 = 0.90;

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
    echo_margin: f32,
    echo_envelope: f32,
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
            echo_margin: DEFAULT_ECHO_MARGIN,
            echo_envelope: 0.0,
            speech_samples: 0,
            quiet_samples: 0,
            ducked: false,
        }
    }

    pub fn reset(&mut self) {
        self.preroll.clear();
        self.echo_envelope = 0.0;
        self.speech_samples = 0;
        self.quiet_samples = 0;
        self.ducked = false;
    }

    pub fn is_ducked(&self) -> bool {
        self.ducked
    }

    pub fn echo_threshold(&self, tts_output_rms: f32) -> f32 {
        let echo = if tts_output_rms.is_finite() {
            tts_output_rms.max(0.0)
        } else {
            0.0
        };
        self.min_rms
            .max(self.echo_envelope.max(echo) * self.echo_margin)
    }

    /// Processes a 16 kHz AEC-cleaned mic frame along with Silero VAD's detection decision.
    #[cfg(test)]
    pub fn push(&mut self, frame: &[f32], vad_detected: bool) -> BargeInAction {
        self.push_with_echo(frame, vad_detected, 0.0)
    }

    pub fn push_with_echo(
        &mut self,
        frame: &[f32],
        vad_detected: bool,
        tts_output_rms: f32,
    ) -> BargeInAction {
        let excess = (self.preroll.len() + frame.len()).saturating_sub(self.preroll_cap);
        self.preroll.drain(..excess.min(self.preroll.len()));
        self.preroll.extend(frame.iter().copied());

        let threshold = self.echo_threshold(tts_output_rms);
        self.echo_envelope = (self.echo_envelope * ECHO_ENVELOPE_RELEASE)
            .max(if tts_output_rms.is_finite() {
                tts_output_rms.max(0.0)
            } else {
                0.0
            });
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

#[cfg(test)]
mod tests {
    use super::*;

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
    fn echo_alone_stays_closed_without_voice_processing_while_user_speech_opens() {
        let mut gate = BargeInGate::default();
        let tts_output_rms = 0.20_f32;
        assert!((gate.echo_threshold(tts_output_rms) - 0.11).abs() < 1e-6);
        for _ in 0..40 {
            let bleed = vec![0.08_f32; 512];
            assert_eq!(
                gate.push_with_echo(&bleed, true, tts_output_rms),
                BargeInAction::None
            );
        }
        assert!(!gate.is_ducked());

        let mut trigger_at = None;
        for idx in 0..8 {
            let speech = vec![0.16_f32; 512];
            if let BargeInAction::Trigger(preroll) =
                gate.push_with_echo(&speech, true, tts_output_rms)
            {
                trigger_at = Some((idx + 1) * 32);
                assert_eq!(preroll.len(), ms_to_samples(PREROLL_MS));
                break;
            }
        }
        let ms = trigger_at.expect("user speech above echo envelope must trigger barge-in");
        assert!(
            (120..=160).contains(&ms),
            "barge-in onset must fire within ~120-160ms, got {ms}ms"
        );
    }
}
