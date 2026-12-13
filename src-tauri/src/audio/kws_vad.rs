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
const WAKE_ENERGY: f32 = 0.004;
const FIRST_SPEECH: usize = RATE as usize * 5;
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
        let quiet = energy < (self.noise_floor * 2.4).clamp(WAKE_ENERGY, 0.035);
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

pub struct Endpoint {
    vad: VoiceActivityDetector,
    frames: usize,
    heard: bool,
}

pub enum Utterance {
    Waiting,
    Empty,
    Speech(Vec<f32>),
}

impl Endpoint {
    pub fn open(models: &Models) -> Result<Self> {
        let model = Some(model_path(models.file(VAD)?)?);
        let config = VadModelConfig {
            silero_vad: SileroVadModelConfig {
                model,
                threshold: 0.5,
                min_silence_duration: 0.55,
                min_speech_duration: 0.16,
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
            frames: 0,
            heard: false,
        })
    }

    pub fn reset(&mut self) {
        self.vad.reset();
        self.frames = 0;
        self.heard = false;
    }

    pub fn accept(&mut self, frame: &[f32]) -> Utterance {
        self.frames += frame.len();
        self.vad.accept_waveform(frame);
        self.heard |= self.vad.detected();
        let capped = self.frames >= MAX_CAPTURE;
        if capped {
            self.vad.flush();
        }
        if let Some(segment) = self.vad.front() {
            let audio = segment.samples().to_vec();
            self.vad.pop();
            return Utterance::Speech(audio);
        }
        if capped || (!self.heard && self.frames >= FIRST_SPEECH) {
            Utterance::Empty
        } else {
            Utterance::Waiting
        }
    }
}
