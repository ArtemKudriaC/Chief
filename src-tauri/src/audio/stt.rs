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
use std::path::PathBuf;
use std::sync::atomic::AtomicU64;
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

use super::capture::{rms, RATE};
use crate::models::{model_path, Models, KWS};

const TARGET_PEAK: f32 = 0.70;
const QUIET_PEAK_THRESHOLD: f32 = 0.30;
const MIN_SPEECH_RMS: f32 = 0.0008;
const MAX_GAIN: f32 = 12.0;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecodeSettings {
    pub language: Option<&'static str>,
    pub temperature: f32,
    pub temperature_inc: f32,
    pub no_speech_thold: f32,
    pub suppress_blank: bool,
}

pub fn decode_settings(language: &str) -> DecodeSettings {
    DecodeSettings {
        language: whisper_language(language),
        temperature: 0.0,
        temperature_inc: 0.0,
        no_speech_thold: 0.6,
        suppress_blank: true,
    }
}

pub fn whisper_language(setting: &str) -> Option<&'static str> {
    match setting.trim().to_ascii_lowercase().as_str() {
        "auto" => None,
        _ => Some("ru"),
    }
}

pub struct Whisper {
    context: WhisperContext,
    settings: DecodeSettings,
}

impl Whisper {
    pub fn open(path: &Path, language: &str) -> Result<Self> {
        whisper_rs::install_logging_hooks();
        let mut parameters = WhisperContextParameters::default();
        parameters.use_gpu(cfg!(target_os = "macos"));
        Ok(Self {
            context: WhisperContext::new_with_params(path, parameters)
                .context("Could not load Whisper model")?,
            settings: decode_settings(language),
        })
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
            .context
            .create_state()
            .context("Could not allocate Whisper inference state")?;
        let prompt: String = initial_prompt
            .chars()
            .filter(|ch| *ch != '\0')
            .take(768)
            .collect();
        let tokens = self
            .context
            .tokenize(&prompt, 2048)
            .context("Could not tokenize the Whisper initial prompt")?;
        let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
        params.set_language(self.settings.language);
        params.set_temperature(self.settings.temperature);
        params.set_temperature_inc(self.settings.temperature_inc);
        params.set_no_speech_thold(self.settings.no_speech_thold);
        params.set_translate(false);
        params.set_no_context(true);
        params.set_no_timestamps(true);
        params.set_single_segment(single_segment);
        params.set_suppress_blank(self.settings.suppress_blank);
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

pub struct SherpaFallback {
    recognizer: sherpa_onnx::OnlineRecognizer,
    supports_hotwords: bool,
}

impl SherpaFallback {
    pub fn open(models: &Models) -> Result<Self> {
        let path = |file: &str| model_path(models.file(Path::new(KWS).join(file))?);
        let mut config = sherpa_onnx::OnlineRecognizerConfig::default();
        config.model_config.transducer.encoder =
            Some(path("encoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx")?);
        config.model_config.transducer.decoder =
            Some(path("decoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx")?);
        config.model_config.transducer.joiner =
            Some(path("joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx")?);
        config.model_config.tokens = Some(path("tokens.txt")?);
        config.model_config.num_threads = 2;
        config.decoding_method = Some("modified_beam_search".into());
        config.max_active_paths = 4;
        let recognizer = sherpa_onnx::OnlineRecognizer::create(&config)
            .context("Could not load sherpa-onnx fallback recognizer")?;
        Ok(Self {
            recognizer,
            supports_hotwords: false,
        })
    }

    pub fn transcribe(&self, samples: &[f32], hotwords: &str) -> String {
        let stream = super::hotwords::create_stream_with_dynamic_hotwords(
            &self.recognizer,
            hotwords,
            self.supports_hotwords,
        );
        stream.accept_waveform(RATE as i32, samples);
        stream.input_finished();
        while self.recognizer.is_ready(&stream) {
            self.recognizer.decode(&stream);
        }
        self.recognizer
            .get_result(&stream)
            .map(|result| result.text.trim().to_owned())
            .unwrap_or_default()
    }
}

static NEXT_UTTERANCE: AtomicU64 = AtomicU64::new(0);

pub fn save_utterance_wav(dir: &Path, samples: &[f32]) -> Result<PathBuf> {
    std::fs::create_dir_all(dir)?;
    let millis = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    let seq = NEXT_UTTERANCE.fetch_add(1, Ordering::Relaxed) % 1000;
    let path = dir.join(format!("utterance-{millis:013}-{seq:03}.wav"));
    write_wav_16k_mono(&path, samples)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600))?;
    }
    let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| {
            path.extension().is_some_and(|ext| ext == "wav")
                && path
                    .file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.starts_with("utterance-"))
        })
        .collect();
    entries.sort();
    while entries.len() > 10 {
        let oldest = entries.remove(0);
        let _ = std::fs::remove_file(oldest);
    }
    Ok(path)
}

pub fn save_last_utterance(samples: &[f32]) -> Result<PathBuf> {
    save_utterance_wav(
        &crate::config::Config::chief_dir().join("last_utterances"),
        samples,
    )
}

#[cfg(test)]
pub fn read_wav_mono(path: &Path) -> Result<(u32, Vec<f32>)> {
    let bytes = std::fs::read(path)?;
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        anyhow::bail!("Invalid WAV file");
    }
    let mut pos = 12usize;
    let mut sample_rate = RATE;
    let mut channels = 1u16;
    let mut data: Option<&[u8]> = None;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let len = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let body_start = pos + 8;
        let end = (body_start + len).min(bytes.len());
        if id == b"fmt " && len >= 16 {
            channels = u16::from_le_bytes([bytes[body_start + 2], bytes[body_start + 3]]);
            sample_rate = u32::from_le_bytes(
                bytes[body_start + 4..body_start + 8].try_into().unwrap(),
            );
        } else if id == b"data" {
            data = Some(&bytes[body_start..end]);
        }
        pos = body_start + len + (len & 1);
    }
    let data = data.context("Missing WAV data chunk")?;
    let channel_count = usize::from(channels.max(1));
    let frame_bytes = 2 * channel_count;
    let mut samples = Vec::with_capacity(data.len() / frame_bytes.max(1));
    for frame in data.chunks_exact(frame_bytes) {
        let mut sum = 0f32;
        for channel in 0..channel_count {
            let offset = channel * 2;
            sum += f32::from(i16::from_le_bytes([frame[offset], frame[offset + 1]])) / 32768.0;
        }
        samples.push(sum / channel_count as f32);
    }
    Ok((sample_rate, samples))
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

        // Quiet speech (peak 0.05) gets safely boosted toward 0.70 (max 12x -> 0.60).
        let quiet_speech = vec![0.05_f32; 512];
        let out_quiet = prepare_stt_pcm(&quiet_speech);
        assert!((out_quiet[0] - 0.60).abs() < 1e-3, "got {}", out_quiet[0]);

        // Normal speech (peak 0.55) stays unchanged.
        let normal = vec![0.55_f32; 512];
        let out_normal = prepare_stt_pcm(&normal);
        assert!((out_normal[0] - 0.55).abs() < 1e-6);
    }

    #[test]
    fn whisper_decodes_russian_deterministically_unless_auto() {
        for setting in ["ru", "RU", " ru ", "", "en"] {
            assert_eq!(
                decode_settings(setting),
                DecodeSettings {
                    language: Some("ru"),
                    temperature: 0.0,
                    temperature_inc: 0.0,
                    no_speech_thold: 0.6,
                    suppress_blank: true,
                }
            );
        }
        assert_eq!(decode_settings("auto").language, None);
        assert_eq!(decode_settings("auto").temperature_inc, 0.0);
    }

    #[test]
    fn peak_normalization_is_linear_and_never_clips() {
        let quiet: Vec<f32> = (0..4800)
            .map(|i| (i as f32 * 0.05).sin() * 0.06)
            .collect();
        let prepared = prepare_stt_pcm(&quiet);
        let gain = prepared[1] / quiet[1];
        for (raw, out) in quiet.iter().zip(&prepared) {
            assert!((out - raw * gain).abs() < 1e-6);
        }
        let peak = prepared.iter().fold(0.0_f32, |m, s| m.max(s.abs()));
        assert!(peak <= TARGET_PEAK + 1e-4 && peak > 0.6, "peak {peak}");
        let loud: Vec<f32> = quiet.iter().map(|s| s * 12.0).collect();
        assert_eq!(prepare_stt_pcm(&loud), loud);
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

    #[test]
    fn saves_only_last_ten_private_utterance_wavs() {
        let dir = tempfile::tempdir().unwrap();
        let samples: Vec<f32> = (0..1600).map(|i| (i as f32 / 1600.0).sin() * 0.2).collect();
        let mut last = PathBuf::new();
        for _ in 0..12 {
            last = save_utterance_wav(dir.path(), &samples).unwrap();
        }
        let files: Vec<PathBuf> = std::fs::read_dir(dir.path())
            .unwrap()
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .collect();
        assert_eq!(files.len(), 10);
        assert!(files.iter().any(|path| path == &last));
        assert!(files.iter().all(|path| path.exists()));
        let (rate, decoded) = read_wav_mono(&last).unwrap();
        assert_eq!(rate, RATE);
        assert_eq!(decoded.len(), samples.len());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&last).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }
    }

    #[test]
    fn wav_fixture_replays_through_sherpa_fallback_when_installed() {
        let models = Models::from_config();
        let Ok(fallback) = SherpaFallback::open(&models) else {
            return;
        };
        let tmp = tempfile::NamedTempFile::new().unwrap();
        let samples = vec![0.0_f32; RATE as usize / 4];
        write_wav_16k_mono(tmp.path(), &samples).unwrap();
        let (rate, decoded) = read_wav_mono(tmp.path()).unwrap();
        assert_eq!(rate, RATE);
        let text = fallback.transcribe(&decoded, "Dia\nTelegram");
        assert!(text.len() < 1024);
    }
}
