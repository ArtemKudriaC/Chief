use anyhow::{Context, Result};
use sherpa_onnx::{
    KeywordSpotter, KeywordSpotterConfig, OnlineStream, SileroVadModelConfig, VadModelConfig,
    VoiceActivityDetector,
};
use std::collections::VecDeque;
use std::path::Path;

use super::capture::{rms, RATE};
use crate::models::{model_path, Models, KWS, VAD};

// SentencePiece encoding of HEY CHIEF with the pinned GigaSpeech model.
const KEYWORD: &str = "▁HE Y ▁CHI E F @HEY_CHIEF";
const PREROLL: usize = RATE as usize * 7 / 10;
const QUIET_LIMIT: usize = RATE as usize * 4 / 5;
const WAKE_ENERGY: f32 = 0.0025;
pub const DEFAULT_GRACE_MS: u32 = 2500;
pub const FOLLOWUP_GRACE_MS: u32 = 7000;
pub const PRE_SPEECH_MS: u32 = 300;
pub const BARGE_IN_HANGOVER_MS: u32 = 280;
const MIN_SPEECH_MS: u32 = 120;
const VAD_THRESHOLD: f32 = 0.35;
const TRAILING_PAD_MS: u32 = 250;
const MAX_CAPTURE: usize = RATE as usize * 24;

pub struct Wake {
    model: KeywordSpotter,
    stream: OnlineStream,
    recent: VecDeque<f32>,
    fed: usize,
    quiet_samples: usize,
    noise_floor: f32,
    onset_blocks: u8,
}

impl Wake {
    pub fn open(models: &Models) -> Result<Self> {
        let path = |file: &str| model_path(models.file(Path::new(KWS).join(file))?);
        let mut config = KeywordSpotterConfig {
            keywords_buf: Some(KEYWORD.into()),
            max_active_paths: 4,
            ..Default::default()
        };
        config.model_config.tokens = Some(path("tokens.txt")?);
        config.model_config.transducer.encoder =
            Some(path("encoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx")?);
        config.model_config.transducer.decoder =
            Some(path("decoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx")?);
        config.model_config.transducer.joiner =
            Some(path("joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx")?);
        let model =
            KeywordSpotter::create(&config).context("Could not load Zipformer wake model")?;
        let stream = model.create_stream();
        Ok(Self {
            model,
            stream,
            recent: VecDeque::with_capacity(PREROLL),
            fed: 0,
            quiet_samples: 0,
            noise_floor: WAKE_ENERGY / 2.0,
            onset_blocks: 0,
        })
    }

    pub fn reset(&mut self) {
        self.stream = self.model.create_stream();
        self.recent.clear();
        self.fed = 0;
        self.quiet_samples = 0;
        self.onset_blocks = 0;
    }

    pub fn accept(&mut self, frame: &[f32]) -> Option<Vec<f32>> {
        let excess = (self.recent.len() + frame.len()).saturating_sub(PREROLL);
        self.recent.drain(..excess.min(self.recent.len()));
        self.recent.extend(frame.iter().copied());
        let energy = rms(frame);
        let quiet = energy < (self.noise_floor * 2.0).clamp(WAKE_ENERGY, 0.025);
        let adaptation = if energy < self.noise_floor {
            0.08
        } else {
            0.012
        };
        self.noise_floor += adaptation * (energy - self.noise_floor);
        if self.fed == 0 {
            self.onset_blocks = if quiet { 0 } else { self.onset_blocks + 1 };
            if self.onset_blocks < 2 {
                return None;
            }
            // Replay the pre-roll so a soft first syllable is still decoded.
            self.fed = self.recent.len();
            self.quiet_samples = 0;
            self.stream
                .accept_waveform(RATE as i32, self.recent.make_contiguous());
        } else {
            self.fed += frame.len();
            self.quiet_samples = if quiet {
                self.quiet_samples + frame.len()
            } else {
                0
            };
            self.stream.accept_waveform(RATE as i32, frame);
        }
        while self.model.is_ready(&self.stream) {
            self.model.decode(&self.stream);
            let Some(result) = self.model.get_result(&self.stream) else {
                continue;
            };
            if result.keyword != "HEY_CHIEF" {
                continue;
            }
            // Recover speech which arrived before the decoder reported the wake.
            let end = result
                .timestamps
                .last()
                .map(|last| ((result.start_time + last + 0.06) * RATE as f32) as usize)
                .unwrap_or(self.fed);
            let keep = self.fed.saturating_sub(end).min(self.recent.len());
            let start = self.recent.len() - keep;
            let tail = self.recent.drain(start..).collect();
            self.reset();
            return Some(tail);
        }
        // Rotate the feature stream while carrying over recent audio.
        if self.quiet_samples >= QUIET_LIMIT {
            self.stream = self.model.create_stream();
            self.fed = 0;
            self.onset_blocks = 0;
        } else if self.fed >= RATE as usize * 300 {
            self.stream = self.model.create_stream();
            self.fed = self.recent.len();
            self.stream
                .accept_waveform(RATE as i32, self.recent.make_contiguous());
        }
        None
    }
}

fn ms_to_samples(ms: u32) -> usize {
    (RATE as u64 * u64::from(ms) / 1000) as usize
}

/// Pure-Rust utterance framing state: 300ms pre-speech ring pad, configurable
/// silence hangover (`min_silence_duration_ms`), and initial wait-for-speech grace window.
pub struct SpeechTracker {
    pre_roll: VecDeque<f32>,
    pre_roll_cap: usize,
    speech_buf: Vec<f32>,
    /// Samples recorded since speech onset (bounded by `MAX_CAPTURE`).
    frames: usize,
    /// Silence samples waited before speech onset (bounded by `grace_samples`).
    wait_samples: usize,
    speech_started: bool,
    silence_after_speech: usize,
    min_silence_samples: usize,
    grace_samples: usize,
}

impl SpeechTracker {
    pub fn new(min_silence_duration_ms: u32, grace_ms: u32) -> Self {
        // Retain 300ms pre-speech pad plus Silero's 160ms min_speech_duration onset window
        // so the very start of the first word is never clipped.
        let pre_roll_cap = ms_to_samples(PRE_SPEECH_MS + MIN_SPEECH_MS);
        Self {
            pre_roll: VecDeque::with_capacity(pre_roll_cap),
            pre_roll_cap,
            speech_buf: Vec::new(),
            frames: 0,
            wait_samples: 0,
            speech_started: false,
            silence_after_speech: 0,
            min_silence_samples: ms_to_samples(min_silence_duration_ms.clamp(250, 4000)),
            grace_samples: ms_to_samples(grace_ms),
        }
    }

    pub fn reset_with_grace(&mut self, grace_ms: u32) {
        self.pre_roll.clear();
        self.speech_buf.clear();
        self.frames = 0;
        self.wait_samples = 0;
        self.speech_started = false;
        self.silence_after_speech = 0;
        self.grace_samples = ms_to_samples(grace_ms);
    }

    #[cfg(test)]
    pub fn reset_with_hangover(&mut self, grace_ms: u32, hangover_ms: u32) {
        self.min_silence_samples = ms_to_samples(hangover_ms.clamp(250, 4000));
        self.reset_with_grace(grace_ms);
    }

    /// Seeds the speech buffer with a barge-in pre-roll (~500ms) so the first syllable
    /// of an interruption is never clipped when continuing live capture.
    pub fn seed_preroll(&mut self, preroll: &[f32]) {
        self.seed_followup_preroll(preroll);
        self.grace_samples = ms_to_samples(DEFAULT_GRACE_MS);
        self.min_silence_samples = ms_to_samples(BARGE_IN_HANGOVER_MS);
    }

    pub fn seed_followup_preroll(&mut self, preroll: &[f32]) {
        self.pre_roll.clear();
        self.speech_buf.clear();
        self.speech_buf.extend_from_slice(preroll);
        self.frames = preroll.len();
        self.wait_samples = 0;
        self.speech_started = true;
        self.silence_after_speech = 0;
    }

    pub fn speech_started(&self) -> bool {
        self.speech_started
    }

    /// Accumulated speech PCM (excluding trailing hangover silence beyond 250ms) for live partials.
    pub fn live_samples(&self) -> &[f32] {
        &self.speech_buf
    }

    pub fn finish_now(&mut self) -> Utterance {
        if !self.speech_started {
            self.pre_roll.clear();
            self.speech_buf.clear();
            return Utterance::Empty;
        }
        self.speech_started = false;
        self.frames = 0;
        self.wait_samples = 0;
        self.pre_roll.clear();
        let mut audio = std::mem::take(&mut self.speech_buf);
        let trailing_pad = ms_to_samples(TRAILING_PAD_MS);
        let trim = self.silence_after_speech.saturating_sub(trailing_pad);
        if trim > 0 && audio.len() > trim {
            audio.truncate(audio.len() - trim);
        }
        self.silence_after_speech = 0;
        if audio.is_empty() {
            Utterance::Empty
        } else {
            Utterance::Speech(audio)
        }
    }

    /// Continuous Always-On push: never expires with `Utterance::Empty` during silence; keeps the
    /// local 420ms pre-roll ring warm and emits `Utterance::Speech` only after real speech ends.
    pub fn push_continuous(&mut self, frame: &[f32], vad_detected: bool, vad_segment_ready: bool) -> Utterance {
        if !self.speech_started {
            if vad_detected {
                self.speech_started = true;
                self.frames = self.pre_roll.len() + frame.len();
                self.silence_after_speech = 0;
                self.speech_buf.reserve(self.pre_roll.len() + frame.len());
                self.speech_buf.extend(self.pre_roll.drain(..));
                self.speech_buf.extend_from_slice(frame);
            } else {
                let excess = (self.pre_roll.len() + frame.len()).saturating_sub(self.pre_roll_cap);
                self.pre_roll.drain(..excess.min(self.pre_roll.len()));
                self.pre_roll.extend(frame.iter().copied());
            }
            return Utterance::Waiting;
        }
        self.frames += frame.len();
        self.speech_buf.extend_from_slice(frame);
        if vad_detected {
            self.silence_after_speech = 0;
        } else {
            self.silence_after_speech += frame.len();
        }
        let capped = self.frames >= MAX_CAPTURE;
        let hangover_elapsed = self.silence_after_speech >= self.min_silence_samples;
        if vad_segment_ready || hangover_elapsed || capped {
            let mut audio = std::mem::take(&mut self.speech_buf);
            self.speech_started = false;
            self.frames = 0;
            let trailing_pad = ms_to_samples(TRAILING_PAD_MS);
            let trim = self.silence_after_speech.saturating_sub(trailing_pad);
            if trim > 0 && audio.len() > trim {
                audio.truncate(audio.len() - trim);
            }
            self.silence_after_speech = 0;
            return Utterance::Speech(audio);
        }
        Utterance::Waiting
    }

    pub fn push(&mut self, frame: &[f32], vad_detected: bool, vad_segment_ready: bool) -> Utterance {
        if !self.speech_started {
            if vad_detected {
                self.speech_started = true;
                self.wait_samples = 0;
                self.frames = self.pre_roll.len() + frame.len();
                self.silence_after_speech = 0;
                self.speech_buf.reserve(self.pre_roll.len() + frame.len());
                self.speech_buf.extend(self.pre_roll.drain(..));
                self.speech_buf.extend_from_slice(frame);
            } else {
                self.wait_samples += frame.len();
                let excess = (self.pre_roll.len() + frame.len()).saturating_sub(self.pre_roll_cap);
                self.pre_roll.drain(..excess.min(self.pre_roll.len()));
                self.pre_roll.extend(frame.iter().copied());
                if self.wait_samples >= self.grace_samples {
                    return Utterance::Empty;
                }
                return Utterance::Waiting;
            }
        } else {
            self.frames += frame.len();
            self.speech_buf.extend_from_slice(frame);
            if vad_detected {
                self.silence_after_speech = 0;
            } else {
                self.silence_after_speech += frame.len();
            }
        }

        let capped = self.frames >= MAX_CAPTURE;
        let hangover_elapsed = self.silence_after_speech >= self.min_silence_samples;
        if vad_segment_ready || hangover_elapsed || capped {
            let mut audio = std::mem::take(&mut self.speech_buf);
            // Trim excess trailing silence while keeping a ~250ms natural tail pad.
            let trailing_pad = ms_to_samples(TRAILING_PAD_MS);
            let trim = self.silence_after_speech.saturating_sub(trailing_pad);
            if trim > 0 && audio.len() > trim {
                audio.truncate(audio.len() - trim);
            }
            return Utterance::Speech(audio);
        }
        Utterance::Waiting
    }
}

pub const MIN_VOICED_MS: u32 = 380;

pub fn voiced_ms(models: &Models, samples: &[f32]) -> Result<u32> {
    let config = VadModelConfig {
        silero_vad: SileroVadModelConfig {
            model: Some(model_path(models.file(VAD)?)?),
            threshold: VAD_THRESHOLD,
            min_silence_duration: 0.1,
            min_speech_duration: MIN_SPEECH_MS as f32 / 1000.0,
            window_size: 512,
            max_speech_duration: 30.0,
        },
        sample_rate: RATE as i32,
        num_threads: 1,
        provider: Some("cpu".into()),
        ..Default::default()
    };
    let vad = VoiceActivityDetector::create(&config, 30.0).context("Could not load Silero VAD")?;
    let mut voiced = 0usize;
    let mut drain = |vad: &VoiceActivityDetector| {
        while let Some(segment) = vad.front() {
            voiced += segment.samples().len();
            vad.pop();
        }
    };
    for chunk in samples.chunks(512) {
        vad.accept_waveform(chunk);
        drain(&vad);
    }
    vad.flush();
    drain(&vad);
    Ok((voiced as u64 * 1000 / u64::from(RATE)) as u32)
}

pub struct Endpoint {
    vad: VoiceActivityDetector,
    tracker: SpeechTracker,
}

#[derive(Debug, PartialEq)]
pub enum Utterance {
    Waiting,
    Empty,
    Speech(Vec<f32>),
}

impl Endpoint {
    pub fn open(models: &Models, min_silence_duration_ms: u32) -> Result<Self> {
        let model = Some(model_path(models.file(VAD)?)?);
        let min_silence_ms = min_silence_duration_ms.clamp(300, 4000);
        let config = VadModelConfig {
            silero_vad: SileroVadModelConfig {
                model,
                threshold: VAD_THRESHOLD,
                min_silence_duration: min_silence_ms as f32 / 1000.0,
                min_speech_duration: MIN_SPEECH_MS as f32 / 1000.0,
                window_size: 512,
                max_speech_duration: 22.0,
            },
            sample_rate: RATE as i32,
            num_threads: 1,
            provider: Some("cpu".into()),
            ..Default::default()
        };
        let vad =
            VoiceActivityDetector::create(&config, 25.0).context("Could not load Silero VAD")?;
        Ok(Self {
            vad,
            tracker: SpeechTracker::new(min_silence_ms, DEFAULT_GRACE_MS),
        })
    }

    pub fn reset(&mut self) {
        self.reset_with_grace(DEFAULT_GRACE_MS);
    }

    pub fn reset_with_grace(&mut self, grace_ms: u32) {
        self.vad.reset();
        self.tracker.reset_with_grace(grace_ms);
    }

    pub fn seed_preroll(&mut self, preroll: &[f32]) {
        self.vad.reset();
        self.tracker.seed_preroll(preroll);
    }

    pub fn seed_followup_preroll(&mut self, preroll: &[f32]) {
        self.vad.reset();
        self.tracker.seed_followup_preroll(preroll);
    }

    pub fn finish_now(&mut self) -> Utterance {
        self.vad.reset();
        self.tracker.finish_now()
    }

    /// Lightweight VAD-only check used on AEC-cleaned mic frames during active TTS playback.
    pub fn detect_barge_in(&mut self, frame: &[f32]) -> bool {
        self.vad.accept_waveform(frame);
        let detected = self.vad.detected();
        while self.vad.front().is_some() {
            self.vad.pop();
        }
        detected
    }

    pub fn speech_started(&self) -> bool {
        self.tracker.speech_started()
    }

    pub fn live_samples(&self) -> &[f32] {
        self.tracker.live_samples()
    }

    pub fn accept(&mut self, frame: &[f32]) -> Utterance {
        self.accept_inner(frame, false)
    }

    /// Continuous Always-On VAD push: never expires with `Utterance::Empty` during silence.
    pub fn accept_continuous(&mut self, frame: &[f32]) -> Utterance {
        self.accept_inner(frame, true)
    }

    fn accept_inner(&mut self, frame: &[f32], continuous: bool) -> Utterance {
        let boosted = boost_quiet_frame_for_vad(frame);
        self.vad.accept_waveform(&boosted);
        let detected = self.vad.detected();
        let capped = self.tracker.speech_started && self.tracker.frames + frame.len() >= MAX_CAPTURE;
        if capped {
            self.vad.flush();
        }
        let mut segment_ready = false;
        let mut fallback_segment = None;
        if let Some(segment) = self.vad.front() {
            segment_ready = true;
            fallback_segment = Some(segment.samples().to_vec());
            self.vad.pop();
        }
        let outcome = if continuous {
            self.tracker.push_continuous(frame, detected, segment_ready)
        } else {
            self.tracker.push(frame, detected, segment_ready)
        };
        if matches!(outcome, Utterance::Waiting | Utterance::Empty) {
            if let Some(audio) = fallback_segment {
                if !audio.is_empty() {
                    return Utterance::Speech(audio);
                }
            }
        }
        outcome
    }
}

/// Gently boosts quiet desktop-mic speech frames (up to 3x) strictly on the Silero VAD
/// input during silent-speaker Listening/FollowUp so normal conversational volume triggers
/// reliably without amplifying dead room noise or affecting barge-in echo rejection.
fn boost_quiet_frame_for_vad(frame: &[f32]) -> Vec<f32> {
    const VAD_BOOST_MIN_RMS: f32 = 0.0008;
    const VAD_BOOST_PEAK_CEILING: f32 = 0.15;
    const VAD_BOOST_TARGET_PEAK: f32 = 0.35;
    const VAD_BOOST_MAX_GAIN: f32 = 3.0;

    let level = rms(frame);
    let peak = frame
        .iter()
        .copied()
        .filter(|s| s.is_finite())
        .map(f32::abs)
        .fold(0.0_f32, f32::max);
    let gain = if level > VAD_BOOST_MIN_RMS && peak > 1e-4 && peak < VAD_BOOST_PEAK_CEILING {
        (VAD_BOOST_TARGET_PEAK / peak).min(VAD_BOOST_MAX_GAIN)
    } else {
        1.0
    };
    if (gain - 1.0).abs() < 1e-3 {
        return frame.to_vec();
    }
    frame
        .iter()
        .map(|&s| if s.is_finite() { (s * gain).clamp(-0.95, 0.95) } else { 0.0 })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_non_speech_bursts_never_reach_whisper() {
        let models = Models::from_config();
        if models.file(VAD).is_err() {
            return;
        }
        let click: Vec<f32> = (0..RATE as usize / 10)
            .map(|i| if i % 7 == 0 { 0.6 } else { -0.3 })
            .chain(std::iter::repeat_n(0.0, RATE as usize))
            .collect();
        let breath: Vec<f32> = (0..RATE as usize * 3 / 10)
            .map(|i| ((i as f32 * 12.9898).sin() * 43758.547).fract() * 0.08)
            .chain(std::iter::repeat_n(0.0, RATE as usize / 2))
            .collect();
        for burst in [click, breath] {
            let voiced = voiced_ms(&models, &burst).unwrap();
            assert!(voiced < MIN_VOICED_MS, "burst counted as {voiced} ms of speech");
        }
        let fixture = crate::config::Config::chief_dir().join("voice_fixtures/01_mixed_commands.wav");
        if let Ok((rate, speech)) = crate::audio::stt::read_wav_mono(&fixture) {
            let mut resampler = crate::audio::capture::Resampler::new(rate, RATE);
            let mut pcm = Vec::new();
            for sample in speech {
                resampler.push(sample, |value| pcm.push(value));
            }
            assert!(voiced_ms(&models, &pcm).unwrap() >= MIN_VOICED_MS);
        }
    }

    #[test]
    fn vad_hangover_preserves_mid_sentence_pause_and_ends_after_1100ms() {
        let mut tracker = SpeechTracker::new(1100, DEFAULT_GRACE_MS);
        let block = vec![0.1_f32; 512]; // 32ms per block
        let quiet = vec![0.0_f32; 512];

        // 400ms pre-speech lead-in (tagged with marker value 0.05)
        let preroll = vec![0.05_f32; 512];
        for _ in 0..15 {
            assert_eq!(tracker.push(&preroll, false, false), Utterance::Waiting);
        }

        // First word (320ms)
        for _ in 0..10 {
            assert_eq!(tracker.push(&block, true, false), Utterance::Waiting);
        }
        assert!(tracker.speech_started());

        // 800ms pause between words (25 * 32ms = 800ms) must NOT cut off at 1100ms hangover
        for _ in 0..25 {
            assert_eq!(tracker.push(&quiet, false, false), Utterance::Waiting);
        }

        // Second word resumes and resets silence hangover
        for _ in 0..10 {
            assert_eq!(tracker.push(&block, true, false), Utterance::Waiting);
        }

        // Trailing silence: still waiting at 1056ms (33 * 32ms), finishes at 1120ms (35 * 32ms)
        for _ in 0..34 {
            assert_eq!(tracker.push(&quiet, false, false), Utterance::Waiting);
        }
        let Utterance::Speech(audio) = tracker.push(&quiet, false, false) else {
            panic!("expected utterance completion after 1100ms silence hangover");
        };
        // Pre-speech ring buffer preserved at start of audio
        assert_eq!(audio[0], 0.05_f32);
        assert!(audio.len() > ms_to_samples(PRE_SPEECH_MS + 600));
    }

    #[test]
    fn initial_grace_window_respects_2500ms_default_and_7000ms_followup() {
        let quiet = vec![0.0_f32; 512]; // 32ms per block

        // Default 2500ms grace (2500 / 32 = 78.125 -> 79 blocks)
        let mut tracker = SpeechTracker::new(1100, DEFAULT_GRACE_MS);
        for _ in 0..78 {
            assert_eq!(tracker.push(&quiet, false, false), Utterance::Waiting);
        }
        assert_eq!(tracker.push(&quiet, false, false), Utterance::Empty);

        // Follow-up 7000ms grace (7000 / 32 = 218.75 -> 219 blocks)
        tracker.reset_with_grace(FOLLOWUP_GRACE_MS);
        for _ in 0..218 {
            assert_eq!(tracker.push(&quiet, false, false), Utterance::Waiting);
        }
        assert_eq!(tracker.push(&quiet, false, false), Utterance::Empty);
    }

    #[test]
    fn vad_pre_gain_boosts_soft_voice_without_amplifying_near_silence() {
        let dead_room = vec![0.0003_f32; 512];
        assert!((boost_quiet_frame_for_vad(&dead_room)[0] - 0.0003).abs() < 1e-6);

        let soft_voice = vec![0.04_f32; 512];
        let boosted = boost_quiet_frame_for_vad(&soft_voice);
        assert!((boosted[0] - 0.12).abs() < 1e-4, "expected 3x boost, got {}", boosted[0]);

        let normal_voice = vec![0.25_f32; 512];
        assert!((boost_quiet_frame_for_vad(&normal_voice)[0] - 0.25).abs() < 1e-6);
    }

    #[test]
    fn pre_roll_ring_keeps_300ms_before_vad_onset_and_finish_now_bypasses_hangover() {
        let mut tracker = SpeechTracker::new(700, DEFAULT_GRACE_MS);
        let marker = vec![0.04_f32; 512];
        let quiet = vec![0.0_f32; 512];
        let speech = vec![0.2_f32; 512];
        let marker_frames = (RATE as usize * 300 / 1000) / 512;
        for _ in 0..marker_frames {
            assert_eq!(tracker.push(&marker, false, false), Utterance::Waiting);
        }
        for _ in 0..3 {
            assert_eq!(tracker.push(&quiet, false, false), Utterance::Waiting);
        }
        for _ in 0..6 {
            assert_eq!(tracker.push(&speech, true, false), Utterance::Waiting);
        }
        assert!(tracker.speech_started());
        let Utterance::Speech(audio) = tracker.finish_now() else {
            panic!("finish_now must emit captured speech immediately");
        };
        let start = audio.iter().position(|&s| s == 0.04).expect("300ms pre-roll kept");
        assert!(start < 512, "pre-roll must begin before VAD onset, got {start}");
        assert!(audio.len() >= marker_frames * 512);
    }

    #[test]
    fn hangover_default_700ms_completes_mid_sentence_pause_without_early_cut() {
        let mut tracker = SpeechTracker::new(700, DEFAULT_GRACE_MS);
        let block = vec![0.1_f32; 512];
        let quiet = vec![0.0_f32; 512];
        for _ in 0..10 {
            let _ = tracker.push(&block, true, false);
        }
        for _ in 0..15 {
            assert_eq!(tracker.push(&quiet, false, false), Utterance::Waiting);
        }
        for _ in 0..10 {
            let _ = tracker.push(&block, true, false);
        }
        let quiet_needed = (RATE as usize * 700 / 1000) / 512;
        for _ in 0..quiet_needed.saturating_sub(2) {
            assert_eq!(tracker.push(&quiet, false, false), Utterance::Waiting);
        }
        for _ in 0..4 {
            if matches!(tracker.push(&quiet, false, false), Utterance::Speech(_)) {
                return;
            }
        }
        panic!("700ms silence hangover must finish the utterance");
    }

    #[test]
    fn barge_in_hangover_finishes_in_280ms_while_idle_hangover_waits_700ms() {
        let block = vec![0.1_f32; 512];
        let quiet = vec![0.0_f32; 512];

        let mut idle = SpeechTracker::new(700, DEFAULT_GRACE_MS);
        for _ in 0..10 {
            let _ = idle.push(&block, true, false);
        }
        let mut barge = SpeechTracker::new(700, DEFAULT_GRACE_MS);
        barge.reset_with_hangover(DEFAULT_GRACE_MS, BARGE_IN_HANGOVER_MS);
        barge.seed_preroll(&block);
        for _ in 0..10 {
            let _ = barge.push(&block, true, false);
        }
        let mut idle_done_at = None;
        let mut barge_done_at = None;
        for block_idx in 1..=30 {
            let i = idle.push(&quiet, false, false);
            let b = barge.push(&quiet, false, false);
            if idle_done_at.is_none() && matches!(i, Utterance::Speech(_)) {
                idle_done_at = Some(block_idx * 32);
            }
            if barge_done_at.is_none() && matches!(b, Utterance::Speech(_)) {
                barge_done_at = Some(block_idx * 32);
            }
        }
        let idle_ms = idle_done_at.expect("idle hangover must finish the utterance");
        let barge_ms = barge_done_at.expect("barge-in hangover must finish the utterance");
        assert!(
            (250..=300).contains(&barge_ms),
            "barge-in hangover must be ~250-300ms, got {barge_ms}ms"
        );
        assert!(idle_ms >= 700, "idle hangover must stay ~700ms, got {idle_ms}ms");
        assert!(barge_ms < idle_ms);
    }

    #[test]
    fn long_silence_before_speech_does_not_consume_max_capture_budget() {
        let mut tracker = SpeechTracker::new(700, 600_000);
        let quiet = vec![0.0_f32; 512]; // 32ms per block
        let preroll = vec![0.03_f32; 512];
        let speech = vec![0.15_f32; 512];

        // 60s of silence (> MAX_CAPTURE = 24s) must stay Waiting in an open 600s session.
        let blocks_60s = (RATE as usize * 60) / 512;
        for _ in 0..blocks_60s {
            assert_eq!(tracker.push(&quiet, false, false), Utterance::Waiting);
        }
        assert!(!tracker.speech_started());

        // Tag the last pre-roll frame before speech onset.
        assert_eq!(tracker.push(&preroll, false, false), Utterance::Waiting);

        // 10s of continuous speech after 60s silence must NOT be prematurely cut by MAX_CAPTURE.
        let blocks_10s = (RATE as usize * 10) / 512;
        for _ in 0..blocks_10s {
            assert_eq!(tracker.push(&speech, true, false), Utterance::Waiting);
        }
        assert!(tracker.speech_started());

        // 700ms trailing silence finishes the full ~10s utterance with pre-roll intact.
        let mut emitted = None;
        for _ in 0..30 {
            if let Utterance::Speech(audio) = tracker.push(&quiet, false, false) {
                emitted = Some(audio);
                break;
            }
        }
        let audio = emitted.expect("10s utterance after 60s silence must complete cleanly");
        assert!(audio.len() >= RATE as usize * 10, "got {} samples", audio.len());
        assert!(
            audio.iter().take(512 * 15).any(|&s| (s - 0.03).abs() < 1e-6),
            "pre-roll marker must survive long silence"
        );

        // Safety fuse: 600s of pure silence still expires cleanly with Utterance::Empty.
        tracker.reset_with_grace(600_000);
        let blocks_600s = (RATE as usize * 600).div_ceil(512);
        let mut expired = false;
        for _ in 0..=blocks_600s {
            if tracker.push(&quiet, false, false) == Utterance::Empty {
                expired = true;
                break;
            }
        }
        assert!(expired, "600s safety fuse must close an abandoned silent session");
    }
}
