use anyhow::{bail, Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{Device, FromSample, SampleFormat, SizedSample, Stream, StreamConfig};
use crossbeam_channel::Sender;
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc,
};

pub const RATE: u32 = 16_000;
pub const FRAME: usize = 512;

pub struct Frame {
    pub sequence: u64,
    pub samples: [f32; FRAME],
}

pub fn start(
    preferred: &str,
    frames: Sender<Frame>,
    errors: Sender<String>,
    sequence: Arc<AtomicU64>,
) -> Result<Stream> {
    let host = cpal::default_host();
    let device = select_device(&host, preferred)?;
    let description = device.description()?;
    let supported = device.default_input_config()?;
    let config = supported.config();
    if config.channels == 0 || config.sample_rate == 0 {
        bail!("The input device returned an invalid format");
    }
    let stream = match supported.sample_format() {
        SampleFormat::F32 => input::<f32>(&device, config, frames, errors, sequence)?,
        SampleFormat::F64 => input::<f64>(&device, config, frames, errors, sequence)?,
        SampleFormat::I16 => input::<i16>(&device, config, frames, errors, sequence)?,
        SampleFormat::I32 => input::<i32>(&device, config, frames, errors, sequence)?,
        SampleFormat::U16 => input::<u16>(&device, config, frames, errors, sequence)?,
        format => bail!("Unsupported microphone sample format {format}"),
    };
    stream.play()?;
    tracing::info!(
        device = description.name(),
        rate = config.sample_rate,
        "Chief microphone active"
    );
    Ok(stream)
}

fn select_device(host: &cpal::Host, preferred: &str) -> Result<Device> {
    let mut builtin = None;
    for device in host.input_devices()? {
        let Ok(description) = device.description() else {
            continue;
        };
        #[cfg(target_os = "macos")]
        let (safe, built_in) = crate::os::microphone_transport(&device);
        #[cfg(not(target_os = "macos"))]
        let (safe, built_in) = (
            true,
            description.interface_type() == cpal::InterfaceType::BuiltIn,
        );

        if safe && description.name().eq_ignore_ascii_case(preferred.trim()) {
            return Ok(device);
        }
        if safe && built_in && builtin.is_none() {
            builtin = Some(device);
        }
    }
    #[cfg(target_os = "macos")]
    return builtin.context(
        "No supported built-in input. Configure a wired microphone in audio.preferred_input.",
    );
    #[cfg(not(target_os = "macos"))]
    builtin
        .or_else(|| host.default_input_device())
        .context("No microphone was found")
}

fn input<T>(
    device: &Device,
    config: StreamConfig,
    frames: Sender<Frame>,
    errors: Sender<String>,
    sequence: Arc<AtomicU64>,
) -> Result<Stream>
where
    T: SizedSample,
    f32: FromSample<T>,
{
    let channels = usize::from(config.channels);
    let mut resample = Resampler::new(config.sample_rate, RATE);
    let mut block = [0.0; FRAME];
    let mut used = 0;
    Ok(device.build_input_stream(
        config,
        move |samples: &[T], _| {
            for frame in samples.chunks_exact(channels) {
                let mono = frame
                    .iter()
                    .map(|sample| sample.to_sample::<f32>())
                    .sum::<f32>()
                    / channels as f32;
                resample.push(mono, |sample| {
                    block[used] = sample;
                    used += 1;
                    if used == FRAME {
                        used = 0;
                        let sequence = sequence.fetch_add(1, Ordering::Relaxed);
                        let _ = frames.try_send(Frame {
                            sequence,
                            samples: block,
                        });
                    }
                });
            }
        },
        move |error| {
            let _ = errors.try_send(error.to_string());
        },
        None,
    )?)
}

/// Integrates source frames into destination intervals without allocations.
/// Retains partial intervals across callback boundaries.
pub struct Resampler {
    source: u32,
    target: u32,
    filled: u32,
    sum: f32,
}

impl Resampler {
    pub fn new(source: u32, target: u32) -> Self {
        Self {
            source,
            target,
            filled: 0,
            sum: 0.0,
        }
    }

    pub fn push(&mut self, sample: f32, mut emit: impl FnMut(f32)) {
        let mut available = self.target;
        let sample = if sample.is_finite() {
            sample.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        while available > 0 {
            let width = available.min(self.source - self.filled);
            self.sum += sample * width as f32;
            self.filled += width;
            available -= width;
            if self.filled == self.source {
                emit(self.sum / self.source as f32);
                self.sum = 0.0;
                self.filled = 0;
            }
        }
    }
}

pub fn rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    (samples.iter().map(|sample| sample * sample).sum::<f32>() / samples.len() as f32).sqrt()
}

/// Converts raw PCM RMS into a smoothed, noise-gated perceptual level in `0.0..=1.0`.
#[derive(Debug, Clone)]
pub struct RmsMeter {
    noise_floor: f32,
    ceiling: f32,
    smoothed: f32,
}

impl Default for RmsMeter {
    fn default() -> Self {
        Self::new(0.008, 0.22)
    }
}

impl RmsMeter {
    pub fn new(noise_floor: f32, ceiling: f32) -> Self {
        Self {
            noise_floor: noise_floor.max(0.0),
            ceiling: ceiling.max(noise_floor + 0.01),
            smoothed: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.smoothed = 0.0;
    }

    pub fn update_samples(&mut self, samples: &[f32]) -> f32 {
        self.update_rms(rms(samples))
    }

    pub fn update_rms(&mut self, raw_rms: f32) -> f32 {
        let raw = if raw_rms.is_finite() {
            raw_rms.max(0.0)
        } else {
            0.0
        };
        let target = if raw <= self.noise_floor {
            0.0
        } else {
            let normalized = ((raw - self.noise_floor) / (self.ceiling - self.noise_floor))
                .clamp(0.0, 1.0);
            // Perceptual sqrt curve lifts normal conversational speech cleanly while preserving headroom.
            normalized.sqrt()
        };
        let alpha = if target > self.smoothed { 0.55 } else { 0.28 };
        self.smoothed += alpha * (target - self.smoothed);
        if target == 0.0 && self.smoothed < 0.015 {
            self.smoothed = 0.0;
        }
        self.smoothed.clamp(0.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resampling_keeps_exact_time_across_callback_boundaries() {
        let mut resample = Resampler::new(44_100, RATE);
        let mut output = Vec::new();
        for _ in 0..44_100 {
            resample.push(0.5, |value| output.push(value));
        }
        assert_eq!(output.len(), RATE as usize);
        assert!(output.iter().all(|value| *value == 0.5));
    }

    #[test]
    fn rms_meter_gates_noise_floor_normalizes_and_decays_to_flat_zero() {
        let mut meter = RmsMeter::default();
        // Silence and sub-floor hum stay flat at 0.0
        assert_eq!(meter.update_rms(0.0), 0.0);
        assert_eq!(meter.update_rms(0.005), 0.0);
        assert_eq!(meter.update_rms(f32::NAN), 0.0);

        // Normal speech lifts quickly with perceptual sqrt curve
        let mid = meter.update_rms(0.08);
        assert!(mid > 0.25 && mid < 0.85, "mid speech level was {mid}");

        // Loud peak stays bounded at <= 1.0
        for _ in 0..10 {
            let loud = meter.update_rms(0.9);
            assert!(loud <= 1.0);
        }
        assert!(meter.update_rms(0.9) > 0.95);

        // Returns cleanly to 0.0 after silence
        for _ in 0..25 {
            meter.update_rms(0.001);
        }
        assert_eq!(meter.update_rms(0.0), 0.0);
    }
}
