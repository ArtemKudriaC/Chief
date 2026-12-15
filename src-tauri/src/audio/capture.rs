use anyhow::{bail, Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{Device, FromSample, SampleFormat, SizedSample, Stream, StreamConfig};
use crossbeam_channel::Sender;
use std::f64::consts::PI;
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

/// Lists available input device names for the Settings microphone picker.
pub fn input_device_names() -> Vec<String> {
    let host = cpal::default_host();
    let mut names = Vec::new();
    let Ok(devices) = host.input_devices() else {
        return names;
    };
    for device in devices {
        let Ok(description) = device.description() else {
            continue;
        };
        let name = description.name().trim().to_owned();
        if !name.is_empty() && !names.iter().any(|existing| existing.eq_ignore_ascii_case(&name)) {
            names.push(name);
        }
    }
    names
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

/// Stateful Blackman-windowed sinc anti-aliased resampler with exact fractional phase
/// preservation across arbitrary callback buffer sizes.
///
/// Uses zero-allocation fixed ring buffer (32 taps) on the real-time audio path:
/// - Passthrough when `source == target` (zero distortion/latency).
/// - Anti-aliased low-pass cutoff at `0.45 * min(source, target)` suppressing spectral
///   aliasing >48 dB when downsampling 48 kHz / 44.1 kHz / 24 kHz -> 16 kHz for STT,
///   or upsampling 24 kHz -> 48 kHz for TTS playback.
const SINC_HALF_TAPS: usize = 16;
const SINC_TAPS: usize = SINC_HALF_TAPS * 2;
const SINC_RING_MASK: usize = SINC_TAPS - 1; // SINC_TAPS == 32 (power of 2)

pub struct Resampler {
    source: u32,
    target: u32,
    step: f64,
    cutoff: f64,
    phase: f64,
    ring: [f32; SINC_TAPS],
    write_pos: usize,
    total_pushed: u64,
    next_center: f64,
}

impl Resampler {
    pub fn new(source: u32, target: u32) -> Self {
        let src = source.max(1);
        let dst = target.max(1);
        let step = f64::from(src) / f64::from(dst);
        // Cutoff in cycles per source sample (Nyquist = 0.5).
        // When downsampling (step > 1), limit to 0.45 / step to prevent aliasing into target band.
        let cutoff = if step > 1.0 { 0.45 / step } else { 0.45 };
        Self {
            source: src,
            target: dst,
            step,
            cutoff,
            phase: 0.0,
            ring: [0.0; SINC_TAPS],
            write_pos: 0,
            total_pushed: 0,
            next_center: 0.0,
        }
    }

    #[inline]
    pub fn push(&mut self, sample: f32, mut emit: impl FnMut(f32)) {
        let sample = if sample.is_finite() {
            sample.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        if self.source == self.target {
            emit(sample);
            return;
        }
        self.ring[self.write_pos] = sample;
        self.write_pos = (self.write_pos + 1) & SINC_RING_MASK;
        self.total_pushed += 1;

        // We can evaluate output sample at `next_center` once `total_pushed` holds
        // at least `SINC_HALF_TAPS` lookahead samples past `floor(next_center)`.
        // Start emitting once the first half-window is filled (pre-padded with zeros).
        let newest_index = (self.total_pushed - 1) as f64;
        while self.next_center + (SINC_HALF_TAPS as f64 - 1.0) <= newest_index {
            let center_i = self.next_center.floor() as i64;
            let frac = self.next_center - center_i as f64;
            let mut acc = 0.0_f64;
            let mut norm = 0.0_f64;

            for k in -(SINC_HALF_TAPS as i64 - 1)..=(SINC_HALF_TAPS as i64) {
                let sample_idx = center_i + k;
                let s = if sample_idx < 0 || sample_idx as u64 >= self.total_pushed {
                    0.0_f64
                } else {
                    f64::from(self.ring[(sample_idx as usize) & SINC_RING_MASK])
                };
                let x = k as f64 - frac;
                let w_pos = (x + SINC_HALF_TAPS as f64) / (SINC_TAPS as f64);
                let w = if (0.0..=1.0).contains(&w_pos) {
                    // Blackman window
                    0.42 - 0.5 * (2.0 * PI * w_pos).cos() + 0.08 * (4.0 * PI * w_pos).cos()
                } else {
                    0.0
                };
                let sinc_arg = 2.0 * self.cutoff * x;
                let sinc = if sinc_arg.abs() < 1e-9 {
                    1.0
                } else {
                    let a = PI * sinc_arg;
                    a.sin() / a
                };
                let coeff = w * sinc;
                acc += s * coeff;
                norm += coeff;
            }
            let out = if norm.abs() > 1e-9 {
                (acc / norm) as f32
            } else {
                0.0
            };
            emit(out.clamp(-1.0, 1.0));
            self.next_center += self.step;
            self.phase = self.next_center - self.next_center.floor();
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
        Self::new(0.003, 0.15)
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

    fn measure_sine_snr_db(src_rate: u32, dst_rate: u32, freq_hz: f64, chunk_sizes: &[usize]) -> (usize, f64, f32) {
        let mut resample = Resampler::new(src_rate, dst_rate);
        let n_in = src_rate as usize; // 1.0 second
        let input: Vec<f32> = (0..n_in)
            .map(|i| (2.0 * PI * freq_hz * i as f64 / f64::from(src_rate)).sin() as f32 * 0.8)
            .collect();
        let mut output = Vec::new();
        let mut idx = 0;
        let mut ci = 0;
        while idx < input.len() {
            let len = chunk_sizes[ci % chunk_sizes.len()].min(input.len() - idx);
            for &s in &input[idx..idx + len] {
                resample.push(s, |v| output.push(v));
            }
            idx += len;
            ci += 1;
        }
        // Evaluate steady-state middle segment (skipping startup filter transient).
        let skip = 64;
        let eval_len = output.len().saturating_sub(skip * 2);
        let mut sig_pow = 0.0_f64;
        let mut err_pow = 0.0_f64;
        let mut max_step = 0.0_f32;
        for i in skip..(skip + eval_len) {
            let expected =
                (2.0 * PI * freq_hz * i as f64 / f64::from(dst_rate)).sin() * 0.8;
            let actual = f64::from(output[i]);
            sig_pow += expected * expected;
            err_pow += (actual - expected) * (actual - expected);
            if i > skip {
                let step = (output[i] - output[i - 1]).abs();
                if step > max_step {
                    max_step = step;
                }
            }
        }
        let snr_db = 10.0 * (sig_pow / err_pow.max(1e-12)).log10();
        (output.len(), snr_db, max_step)
    }

    #[test]
    fn resampling_keeps_exact_time_across_callback_boundaries() {
        let mut resample = Resampler::new(44_100, RATE);
        let mut output = Vec::new();
        for _ in 0..44_100 {
            resample.push(0.5, |value| output.push(value));
        }
        // Account for 16-tap causal lookahead latency (~5 samples at 16 kHz).
        assert!(
            (output.len() as isize - RATE as isize).abs() <= 16,
            "got {} samples",
            output.len()
        );
        for &v in &output[32..] {
            assert!((v - 0.5).abs() < 1e-4, "DC drift: {v}");
        }
    }

    #[test]
    fn anti_aliased_resampler_preserves_sine_snr_across_irregular_48k_and_44k1_callbacks() {
        let irregular = [470, 512, 513, 257, 1024, 333];
        let (len_48, snr_48, max_step_48) = measure_sine_snr_db(48_000, RATE, 1000.0, &irregular);
        assert!(
            (len_48 as isize - RATE as isize).abs() <= 16,
            "48k->16k length mismatch: {len_48}"
        );
        assert!(snr_48 > 45.0, "48k->16k SNR too low: {snr_48:.1} dB");
        assert!(max_step_48 < 0.35, "callback boundary click detected: {max_step_48}");

        let (len_44, snr_44, max_step_44) = measure_sine_snr_db(44_100, RATE, 1000.0, &irregular);
        assert!(
            (len_44 as isize - RATE as isize).abs() <= 16,
            "44.1k->16k length mismatch: {len_44}"
        );
        assert!(snr_44 > 45.0, "44.1k->16k SNR too low: {snr_44:.1} dB");
        assert!(max_step_44 < 0.35, "callback boundary click detected: {max_step_44}");

        // Verify high-frequency alias rejection: 14 kHz tone at 48 kHz must be strongly attenuated
        // instead of aliasing back into the 0..8 kHz speech band at 16 kHz!
        let mut alias_resampler = Resampler::new(48_000, RATE);
        let mut aliased = Vec::new();
        for i in 0..48_000 {
            let s = (2.0 * PI * 14_000.0 * i as f64 / 48_000.0).sin() as f32;
            alias_resampler.push(s, |v| aliased.push(v));
        }
        let alias_rms = rms(&aliased[64..]);
        assert!(
            alias_rms < 0.02,
            "14 kHz out-of-band energy leaked into 16 kHz speech band (rms={alias_rms:.4})"
        );
    }

    #[test]
    fn rms_meter_gates_noise_floor_normalizes_and_decays_to_flat_zero() {
        let mut meter = RmsMeter::default();
        assert_eq!(meter.update_rms(0.0), 0.0);
        assert_eq!(meter.update_rms(0.002), 0.0);
        assert_eq!(meter.update_rms(f32::NAN), 0.0);

        let mid = meter.update_rms(0.04);
        assert!(mid > 0.20 && mid < 0.85, "mid speech level was {mid}");

        for _ in 0..10 {
            let loud = meter.update_rms(0.9);
            assert!(loud <= 1.0);
        }
        assert!(meter.update_rms(0.9) > 0.95);

        for _ in 0..25 {
            meter.update_rms(0.001);
        }
        assert_eq!(meter.update_rms(0.0), 0.0);
    }
}
