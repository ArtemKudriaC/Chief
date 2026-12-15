use std::collections::VecDeque;
use std::sync::Arc;

use anyhow::{Context, Result};
use webrtc_audio_processing::config::{EchoCanceller, HighPassFilter};
use webrtc_audio_processing::{Config, Processor};

use super::capture::{Resampler, FRAME, RATE};

pub const AEC_FRAME_SAMPLES: usize = RATE as usize / 100;

pub fn new_processor() -> Result<Arc<Processor>> {
    let processor = Processor::new(RATE)
        .map_err(|error| anyhow::anyhow!("{error}"))
        .context("Could not initialize WebRTC AEC3")?;
    processor.set_config(Config {
        high_pass_filter: Some(HighPassFilter::default()),
        echo_canceller: Some(EchoCanceller::Full {
            stream_delay_ms: None,
        }),
        ..Default::default()
    });
    Ok(Arc::new(processor))
}

pub struct RenderFeed {
    processor: Arc<Processor>,
    resampler: Resampler,
    block: [f32; AEC_FRAME_SAMPLES],
    used: usize,
}

impl RenderFeed {
    pub fn new(processor: Arc<Processor>, source_rate: u32) -> Self {
        Self {
            processor,
            resampler: Resampler::new(source_rate, RATE),
            block: [0.0; AEC_FRAME_SAMPLES],
            used: 0,
        }
    }

    #[inline]
    pub fn push(&mut self, sample: f32) {
        let Self {
            processor,
            resampler,
            block,
            used,
        } = self;
        resampler.push(sample, |converted| {
            block[*used] = converted;
            *used += 1;
            if *used == AEC_FRAME_SAMPLES {
                *used = 0;
                let channels = [block.as_mut_slice()];
                let _ = processor.process_render_frame(channels);
            }
        });
    }
}

pub struct CaptureAec {
    processor: Arc<Processor>,
    pending_in: Vec<f32>,
    pending_out: VecDeque<f32>,
}

impl CaptureAec {
    pub fn new(processor: Arc<Processor>) -> Self {
        let mut pending_out = VecDeque::with_capacity(FRAME * 2);
        pending_out.extend(std::iter::repeat_n(0.0_f32, AEC_FRAME_SAMPLES));
        Self {
            processor,
            pending_in: Vec::with_capacity(FRAME + AEC_FRAME_SAMPLES),
            pending_out,
        }
    }

    pub fn clear_buffers(&mut self) {
        self.pending_in.clear();
        self.pending_out.clear();
        self.pending_out
            .extend(std::iter::repeat_n(0.0_f32, AEC_FRAME_SAMPLES));
    }

    pub fn process(&mut self, frame: &[f32]) -> Vec<f32> {
        self.pending_in.extend_from_slice(frame);
        let mut offset = 0;
        while self.pending_in.len() - offset >= AEC_FRAME_SAMPLES {
            let mut block = [0.0_f32; AEC_FRAME_SAMPLES];
            block.copy_from_slice(&self.pending_in[offset..offset + AEC_FRAME_SAMPLES]);
            offset += AEC_FRAME_SAMPLES;
            let channels = [block.as_mut_slice()];
            if self.processor.process_capture_frame(channels).is_ok() {
                self.pending_out.extend(block.iter().copied());
            } else {
                self.pending_out
                    .extend(std::iter::repeat_n(0.0_f32, AEC_FRAME_SAMPLES));
            }
        }
        self.pending_in.drain(..offset);
        let mut out = Vec::with_capacity(frame.len());
        for _ in 0..frame.len() {
            out.push(self.pending_out.pop_front().unwrap_or(0.0));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::capture::rms;

    #[test]
    fn aec3_subtracts_speaker_render_echo_from_capture_residual() {
        let processor = new_processor().expect("AEC3 processor");
        let mut render = RenderFeed::new(processor.clone(), RATE);
        let mut capture = CaptureAec::new(processor);
        let mut echo_only_rms = Vec::new();
        let mut residual_rms = Vec::new();
        for block in 0..75 {
            let mut mic = vec![0.0_f32; FRAME];
            for (i, sample) in mic.iter_mut().enumerate() {
                let t = (block * FRAME + i) as f32 / RATE as f32;
                let speaker = 0.25 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
                    + 0.15 * (2.0 * std::f32::consts::PI * 880.0 * t).sin();
                render.push(speaker);
                *sample = speaker * 0.4;
            }
            echo_only_rms.push(rms(&mic));
            let residual = capture.process(&mic);
            residual_rms.push(rms(&residual));
        }
        let input_tail: f32 =
            echo_only_rms[45..].iter().sum::<f32>() / echo_only_rms[45..].len() as f32;
        let residual_tail: f32 =
            residual_rms[45..].iter().sum::<f32>() / residual_rms[45..].len() as f32;
        assert!(
            residual_tail < input_tail * 0.35,
            "AEC3 must suppress delayed speaker echo: input={input_tail:.4} residual={residual_tail:.4}"
        );
    }
}
