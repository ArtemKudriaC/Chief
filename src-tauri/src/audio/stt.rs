use anyhow::{Context, Result};
use std::{
    ffi::c_void,
    fs::File,
    io::Write,
    path::Path,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

use super::capture::{rms, RATE};

const TARGET_PEAK: f32 = 0.70;
const QUIET_PEAK_THRESHOLD: f32 = 0.30;
const MIN_SPEECH_RMS: f32 = 0.0015;
const MAX_GAIN: f32 = 8.0;

pub struct Whisper(WhisperContext);

impl Whisper {
    pub fn open(path: &Path) -> Result<Self> {
        whisper_rs::install_logging_hooks();
        let mut parameters = WhisperContextParameters::default();
        parameters.use_gpu(cfg!(target_os = "macos"));
        Ok(Self(
            WhisperContext::new_with_params(path, parameters)
                .context("Could not load Whisper model")?,
        ))
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn transcribe(
        &self,
        samples: &[f32],
        initial_prompt: &str,
        cancel: Arc<AtomicBool>,
    ) -> Result<String> {
        let prepared = prepare_stt_pcm(samples);
        let _ = maybe_dump_stt_wav(&prepared);
        self.decode(&prepared, initial_prompt, cancel, false)
    }

    pub fn transcribe_prepared(
        &self,
        prepared: &[f32],
        initial_prompt: &str,
        cancel: Arc<AtomicBool>,
    ) -> Result<String> {
        self.decode(prepared, initial_prompt, cancel, false)
    }

    pub fn transcribe_partial(
        &self,
        samples: &[f32],
        initial_prompt: &str,
        cancel: Arc<AtomicBool>,
    ) -> Result<String> {
        let prepared = prepare_stt_pcm(samples);
        self.decode(&prepared, initial_prompt, cancel, true)
    }

    fn decode(
        &self,
        samples: &[f32],
        initial_prompt: &str,
        cancel: Arc<AtomicBool>,
        single_segment: bool,
    ) -> Result<String> {
        let mut state = self
            .0
            .create_state()
            .context("Could not allocate Whisper inference state")?;
        let prompt: String = initial_prompt
            .chars()
            .filter(|ch| *ch != '\0')
            .take(512)
            .collect();
        let tokens = self
            .0
            .tokenize(&prompt, 2048)
            .context("Could not tokenize the Whisper initial prompt")?;
        let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
        params.set_language(None);
        params.set_translate(false);
        params.set_no_context(true);
        params.set_no_timestamps(true);
        params.set_single_segment(single_segment);
        params.set_suppress_blank(true);
        params.set_print_special(false);
        params.set_print_progress(false);
        params.set_print_realtime(false);
        params.set_print_timestamps(false);
        params.set_n_threads(4);
        if !tokens.is_empty() {
            params.set_tokens(&tokens);
        }
        // The whisper-rs 0.16 safe closure adapter passes a type-erased allocation
        // to a concrete-type trampoline. Pass a live AtomicBool to a matching
        // callback instead. Whisper invokes it only during synchronous full().
        unsafe {
            params.set_abort_callback(Some(abort));
            params.set_abort_callback_user_data(Arc::as_ptr(&cancel).cast_mut().cast());
        }
        state
            .full(params, samples)
            .context("Whisper transcription failed")?;
        let mut transcript = String::new();
        for segment in state.as_iter() {
            transcript.push_str(&segment.to_str_lossy()?);
        }
        Ok(transcript.trim().to_owned())
    }
}

/// Applies safe peak-limited gain normalization before STT when hardware AEC attenuates
/// quiet speech, without boosting pure silence or clipping loud peaks.
pub fn prepare_stt_pcm(samples: &[f32]) -> Vec<f32> {
    if samples.is_empty() {
        return Vec::new();
    }
    let level_rms = rms(samples);
    let peak = samples
        .iter()
        .copied()
        .filter(|s| s.is_finite())
        .map(f32::abs)
        .fold(0.0_f32, f32::max);
    let gain = if level_rms > MIN_SPEECH_RMS && peak > 1e-4 && peak < QUIET_PEAK_THRESHOLD {
        (TARGET_PEAK / peak).min(MAX_GAIN)
    } else {
        1.0
    };
    samples
        .iter()
        .map(|&s| {
            if s.is_finite() {
                (s * gain).clamp(-0.98, 0.98)
            } else {
                0.0
            }
        })
        .collect()
}

/// Writes a standard 16 kHz mono 16-bit PCM WAV file for audio-quality verification.
pub fn write_wav_16k_mono(path: &Path, samples: &[f32]) -> Result<()> {
    let mut file = File::create(path)?;
    let num_samples = samples.len() as u32;
    let data_bytes = num_samples.saturating_mul(2);
    let riff_size = 36u32.saturating_add(data_bytes);
    let byte_rate = RATE * 2;

    file.write_all(b"RIFF")?;
    file.write_all(&riff_size.to_le_bytes())?;
    file.write_all(b"WAVE")?;
    file.write_all(b"fmt ")?;
    file.write_all(&16u32.to_le_bytes())?; // PCM chunk size
    file.write_all(&1u16.to_le_bytes())?; // PCM format
    file.write_all(&1u16.to_le_bytes())?; // Mono
    file.write_all(&RATE.to_le_bytes())?;
    file.write_all(&byte_rate.to_le_bytes())?;
    file.write_all(&2u16.to_le_bytes())?; // Block align
    file.write_all(&16u16.to_le_bytes())?; // Bits per sample
    file.write_all(b"data")?;
    file.write_all(&data_bytes.to_le_bytes())?;

    let mut pcm_bytes = Vec::with_capacity(data_bytes as usize);
    for &s in samples {
        let clamped = if s.is_finite() {
            s.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let i16_sample = (clamped * 32767.0).round() as i16;
        pcm_bytes.extend_from_slice(&i16_sample.to_le_bytes());
    }
    file.write_all(&pcm_bytes)?;
    Ok(())
}

pub fn maybe_dump_stt_wav(samples: &[f32]) -> bool {
    if std::env::var_os("CHIEF_DUMP_STT_WAV").is_some_and(|v| v == "1" || v == "true") {
        let path = Path::new("/tmp/chief-stt-last.wav");
        if let Err(error) = write_wav_16k_mono(path, samples) {
            tracing::warn!(%error, "Could not dump /tmp/chief-stt-last.wav");
            false
        } else {
            tracing::info!(
                samples = samples.len(),
                rms = format!("{:.4}", rms(samples)),
                path = %path.display(),
                "Dumped STT 16 kHz mono WAV"
            );
            true
        }
    } else {
        false
    }
}

unsafe extern "C" fn abort(data: *mut c_void) -> bool {
    // The Arc in transcribe owns this AtomicBool until full() returns.
    unsafe { (&*data.cast::<AtomicBool>()).load(Ordering::Acquire) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prepare_stt_pcm_boosts_quiet_speech_safely_and_leaves_silence_alone() {
        // Pure near-silence stays unboosted.
        let silence = vec![0.0004_f32; 512];
        let out_silence = prepare_stt_pcm(&silence);
        assert!((out_silence[0] - 0.0004).abs() < 1e-6);

        // Quiet speech attenuated by VPIO (peak 0.05) gets safely boosted toward 0.70 (max 8x -> 0.40).
        let quiet_speech = vec![0.05_f32; 512];
        let out_quiet = prepare_stt_pcm(&quiet_speech);
        assert!((out_quiet[0] - 0.40).abs() < 1e-3, "got {}", out_quiet[0]);

        // Normal speech (peak 0.55) stays unchanged.
        let normal = vec![0.55_f32; 512];
        let out_normal = prepare_stt_pcm(&normal);
        assert!((out_normal[0] - 0.55).abs() < 1e-6);
    }

    #[test]
    fn writes_valid_16khz_mono_wav_header_and_payload() {
        let tmp = tempfile::NamedTempFile::new().unwrap();
        let samples = vec![0.0_f32, 0.5, -0.5, 1.0];
        write_wav_16k_mono(tmp.path(), &samples).unwrap();
        let bytes = std::fs::read(tmp.path()).unwrap();
        assert_eq!(&bytes[0..4], b"RIFF");
        assert_eq!(&bytes[8..12], b"WAVE");
        assert_eq!(&bytes[36..40], b"data");
        assert_eq!(bytes.len(), 44 + samples.len() * 2);
    }
}
