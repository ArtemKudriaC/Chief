use anyhow::{bail, Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, SampleFormat, SizedSample, Stream, StreamConfig};
use crossbeam_channel::{Receiver, RecvTimeoutError, Sender};
use pulldown_cmark::{Event, Parser, Tag, TagEnd};
use sherpa_onnx::{
    GenerationConfig, OfflineTts, OfflineTtsConfig, OfflineTtsModelConfig,
    OfflineTtsVitsModelConfig,
};
use std::collections::VecDeque;
use std::future::Future;
use std::pin::Pin;
use std::sync::{
    atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering},
    Arc, Mutex,
};
use std::time::{Duration, Instant};
use tauri::AppHandle;
use tokio::sync::oneshot;

use super::capture::{Resampler, RmsMeter, FRAME};
use super::duplex::{VpioCallbacks, VpioUnit};
use super::edge_tts::{self, DEFAULT_TTFB_TIMEOUT, EDGE_SAMPLE_RATE};
use crate::{
    config::{AudioConfig, TtsProvider as TtsProviderKind},
    hud,
    models::Models,
    state::CancellationToken,
};

pub const TEST_SAMPLE_PHRASE: &str =
    "Во Вроцлаве сейчас ноль градусов. Сообщение в Telegram отправлено.";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Language {
    Russian,
    English,
}

pub(crate) fn language(text: &str) -> Language {
    if text.chars().any(|ch| {
        matches!(ch,
            '\u{0400}'..='\u{052f}' | '\u{1c80}'..='\u{1c8f}' | '\u{2de0}'..='\u{2dff}' |
            '\u{a640}'..='\u{a69f}' | '\u{fe2e}'..='\u{fe2f}' | '\u{1e030}'..='\u{1e08f}'
        )
    }) {
        Language::Russian
    } else {
        Language::English
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum VoiceRoute {
    Off,
    Edge { voice: String, fallback_piper: String },
    Piper { voice: String },
}

pub(crate) fn select_voice_route(config: &AudioConfig, text: &str) -> VoiceRoute {
    let lang = language(text);
    let piper_id = match lang {
        Language::Russian => config.russian_voice.clone(),
        Language::English => config.english_voice.clone(),
    };
    match config.tts_provider {
        TtsProviderKind::Off => VoiceRoute::Off,
        TtsProviderKind::Piper => VoiceRoute::Piper { voice: piper_id },
        TtsProviderKind::Edge => {
            let voice = match lang {
                Language::Russian => config.tts_voice_ru.trim(),
                Language::English => config.tts_voice_en.trim(),
            };
            let voice = if voice.is_empty() {
                match lang {
                    Language::Russian => "ru-RU-DmitryNeural",
                    Language::English => "en-US-AndrewMultilingualNeural",
                }
                .to_owned()
            } else {
                voice.to_owned()
            };
            VoiceRoute::Edge {
                voice,
                fallback_piper: piper_id,
            }
        }
    }
}

/// Uniform decoded mono f32 PCM returned by any pluggable `TtsProvider`.
#[derive(Debug, Clone)]
pub struct PcmAudio {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}

/// Pluggable async TTS provider trait so Edge Neural, Piper, or future local engines
/// (e.g., Kitten TTS / ZONOS3) drop in cleanly without touching router or playback logic.
pub trait TtsProvider: Send + Sync {
    fn synthesize<'a>(
        &'a self,
        text: &'a str,
        lang: Language,
        rate: f32,
        cancel: CancellationToken,
    ) -> Pin<Box<dyn Future<Output = Result<PcmAudio>> + Send + 'a>>;
}

pub struct EdgeTtsProvider {
    pub voice_ru: String,
    pub voice_en: String,
    pub ttfb_timeout: Duration,
}

impl EdgeTtsProvider {
    pub fn from_config(config: &AudioConfig) -> Self {
        Self {
            voice_ru: if config.tts_voice_ru.trim().is_empty() {
                "ru-RU-DmitryNeural".into()
            } else {
                config.tts_voice_ru.trim().to_owned()
            },
            voice_en: if config.tts_voice_en.trim().is_empty() {
                "en-US-AndrewMultilingualNeural".into()
            } else {
                config.tts_voice_en.trim().to_owned()
            },
            ttfb_timeout: DEFAULT_TTFB_TIMEOUT,
        }
    }
}

impl TtsProvider for EdgeTtsProvider {
    fn synthesize<'a>(
        &'a self,
        text: &'a str,
        lang: Language,
        rate: f32,
        cancel: CancellationToken,
    ) -> Pin<Box<dyn Future<Output = Result<PcmAudio>> + Send + 'a>> {
        let voice = match lang {
            Language::Russian => self.voice_ru.clone(),
            Language::English => self.voice_en.clone(),
        };
        let timeout = self.ttfb_timeout;
        let text = text.to_owned();
        Box::pin(async move {
            let flag = Arc::new(AtomicBool::new(cancel.is_cancelled()));
            let flag_watch = flag.clone();
            let cancel_watch = cancel.clone();
            let watcher = tokio::spawn(async move {
                cancel_watch.cancelled().await;
                flag_watch.store(true, Ordering::Release);
            });
            let mut samples = Vec::new();
            let result = edge_tts::stream_pcm(&text, &voice, rate, flag.clone(), timeout, |pcm| {
                if cancel.is_cancelled() {
                    flag.store(true, Ordering::Release);
                    return false;
                }
                samples.extend_from_slice(pcm);
                true
            })
            .await;
            watcher.abort();
            result?;
            Ok(PcmAudio {
                samples,
                sample_rate: EDGE_SAMPLE_RATE,
            })
        })
    }
}

/// Computes exact spoken text at mid-speech interruption using per-sentence sample counts
/// and `played_samples`, snapping cleanly to a word boundary inside the active sentence.
pub fn spoken_text_from_sentences(
    sentences: &[(String, u64)],
    played_samples: u64,
) -> Option<String> {
    if sentences.is_empty() {
        return None;
    }
    let total: u64 = sentences.iter().map(|(_, n)| *n).sum();
    if total == 0 {
        return None;
    }
    if played_samples >= total.saturating_sub(total / 25) {
        let full = sentences
            .iter()
            .map(|(s, _)| s.trim())
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join(" ");
        return Some(full);
    }
    if played_samples == 0 {
        return Some("[interrupted by user]".into());
    }
    let mut parts = Vec::new();
    let mut cursor = 0u64;
    for (text, len) in sentences {
        let end = cursor.saturating_add(*len);
        if played_samples >= end {
            parts.push(text.trim().to_owned());
            cursor = end;
        } else if played_samples > cursor && *len > 0 {
            let frac = (played_samples - cursor) as f32 / *len as f32;
            let trimmed = text.trim();
            let target_chars = ((trimmed.chars().count() as f32) * frac).round() as usize;
            if target_chars > 0 {
                let cut_byte = trimmed
                    .char_indices()
                    .nth(target_chars)
                    .map(|(i, _)| i)
                    .unwrap_or(trimmed.len());
                let prefix = &trimmed[..cut_byte];
                let snapped = if cut_byte < trimmed.len()
                    && !trimmed[cut_byte..].starts_with(char::is_whitespace)
                {
                    match prefix.rfind(char::is_whitespace) {
                        Some(ws) if ws > 0 => &prefix[..ws],
                        _ => prefix,
                    }
                } else {
                    prefix
                };
                let clean = snapped
                    .trim_end()
                    .trim_end_matches([',', ';', ':', '-', '—', '–'])
                    .trim_end();
                if !clean.is_empty() {
                    parts.push(clean.to_owned());
                }
            }
            break;
        } else {
            break;
        }
    }
    let spoken = parts.join(" ");
    if spoken.is_empty() {
        Some("[interrupted by user]".into())
    } else {
        Some(format!("{spoken} [interrupted by user]"))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EdgeOutcome {
    SpokeEdge,
    FellBackToPiper,
    SilentDegrade,
    Cancelled,
}

/// Pure testable decision flow for Edge TTS -> optional Piper offline fallback -> silent degrade.
pub(crate) fn execute_edge_with_fallback<Ctx, E, P>(
    ctx: &mut Ctx,
    cancelled: &AtomicBool,
    piper_installed: bool,
    mut run_edge: E,
    mut run_piper: P,
) -> Result<EdgeOutcome>
where
    E: FnMut(&mut Ctx) -> Result<()>,
    P: FnMut(&mut Ctx) -> Result<()>,
{
    if cancelled.load(Ordering::Acquire) {
        return Ok(EdgeOutcome::Cancelled);
    }
    match run_edge(ctx) {
        Ok(()) => {
            if cancelled.load(Ordering::Acquire) {
                Ok(EdgeOutcome::Cancelled)
            } else {
                Ok(EdgeOutcome::SpokeEdge)
            }
        }
        Err(edge_err) => {
            if cancelled.load(Ordering::Acquire) {
                return Ok(EdgeOutcome::Cancelled);
            }
            tracing::warn!(error = %format!("{edge_err:#}"), "Edge TTS failed; trying offline fallback");
            if piper_installed {
                run_piper(ctx)?;
                Ok(EdgeOutcome::FellBackToPiper)
            } else {
                Ok(EdgeOutcome::SilentDegrade)
            }
        }
    }
}

fn strip_sources_footer(markdown: &str) -> &str {
    for marker in [
        "\n\nSources\n",
        "\nSources\n",
        "\n\n**Sources**\n",
        "\n**Sources**\n",
        "\n\nИсточники\n",
        "\nИсточники\n",
        "\n\nИсточники:\n",
        "\nИсточники:\n",
    ] {
        if let Some((head, _)) = markdown.split_once(marker) {
            return head;
        }
    }
    let trimmed = markdown.trim_start();
    if trimmed.starts_with("Sources\nhttp") || trimmed.starts_with("Источники\nhttp") {
        return "";
    }
    markdown
}

pub(crate) fn speech_text(markdown: &str) -> String {
    let body = strip_sources_footer(markdown);
    let mut text = String::new();
    let mut code = false;
    for event in Parser::new(body) {
        match event {
            Event::Start(Tag::CodeBlock(_)) => code = true,
            Event::End(TagEnd::CodeBlock) => {
                code = false;
                text.push(' ');
            }
            Event::Text(part) | Event::Code(part) if !code => text.push_str(&part),
            Event::SoftBreak | Event::HardBreak | Event::End(TagEnd::Paragraph | TagEnd::Item) => {
                text.push(' ')
            }
            _ => {}
        }
    }
    // Also strip any stray unclosed markdown markers, bullets, and raw URLs.
    let cleaned_text = text.replace(['\0', '`', '*', '~', '#', '•'], " ");
    let mut words = Vec::new();
    for raw in cleaned_text.split_whitespace() {
        let lower = raw.to_ascii_lowercase();
        if lower.starts_with("http://")
            || lower.starts_with("https://")
            || lower.starts_with("www.")
        {
            continue;
        }
        let cleaned = raw.trim_matches('_');
        if matches!(cleaned, "-" | "–" | "—" | "•") || cleaned.is_empty() {
            continue;
        }
        words.push(cleaned);
    }
    words.join(" ")
}

trait TtsEngine {
    fn sample_rate(&self) -> u32;
    fn synthesize(
        &self,
        text: &str,
        chunk: impl FnMut(&[f32], f32) -> bool + Send + 'static,
    ) -> Result<()>;
}

struct Piper(OfflineTts);

impl Piper {
    fn open(models: &Models, id: &str) -> Result<Self> {
        let (model, tokens, data_dir) = models.piper(id)?;
        let config = OfflineTtsConfig {
            model: OfflineTtsModelConfig {
                vits: OfflineTtsVitsModelConfig {
                    model: Some(model),
                    tokens: Some(tokens),
                    data_dir: Some(data_dir),
                    ..Default::default()
                },
                num_threads: 2,
                ..Default::default()
            },
            max_num_sentences: 1,
            silence_scale: 0.8,
            ..Default::default()
        };
        Ok(Self(OfflineTts::create(&config).with_context(|| {
            format!("Could not load Piper voice {id}")
        })?))
    }
}

impl TtsEngine for Piper {
    fn sample_rate(&self) -> u32 {
        self.0.sample_rate() as u32
    }

    fn synthesize(
        &self,
        text: &str,
        chunk: impl FnMut(&[f32], f32) -> bool + Send + 'static,
    ) -> Result<()> {
        let streamed = Arc::new(AtomicBool::new(false));
        let flag = streamed.clone();
        let callback = Arc::new(Mutex::new(chunk));
        let feed = callback.clone();
        let result = self
            .0
            .generate_with_config(
                text,
                &GenerationConfig::default(),
                Some(move |samples: &[f32], progress| {
                    flag.store(true, Ordering::Relaxed);
                    (feed.lock().unwrap_or_else(|e| e.into_inner()))(samples, progress)
                }),
            )
            .context("Piper could not synthesize the sentence")?;
        if !streamed.load(Ordering::Relaxed) {
            (callback.lock().unwrap_or_else(|e| e.into_inner()))(result.samples(), 1.0);
        }
        Ok(())
    }
}

#[derive(Clone)]
struct Ticket {
    stopped: Arc<AtomicBool>,
    cancel: Arc<AtomicBool>,
    token: CancellationToken,
    queued_samples: Arc<AtomicU64>,
    played_samples: Arc<AtomicU64>,
    spoken_sentences: Arc<Mutex<Vec<(String, u64)>>>,
    app: AppHandle,
}

impl Ticket {
    fn cancelled(&self) -> bool {
        self.stopped.load(Ordering::Acquire)
            || self.cancel.load(Ordering::Acquire)
            || self.token.is_cancelled()
    }

    fn same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.stopped, &other.stopped)
    }

    fn record_sentence(&self, text: &str, samples: u64) {
        if samples == 0 || text.trim().is_empty() {
            return;
        }
        self.spoken_sentences
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((text.trim().to_owned(), samples));
    }
}

enum Job {
    Speak(Ticket, String),
    Finish(Ticket, oneshot::Sender<()>),
    Abort(Ticket),
}

#[derive(Clone)]
pub struct Playback {
    sender: Sender<Job>,
    target_gain: Arc<AtomicU32>,
    aec_active: Arc<AtomicBool>,
}

impl Playback {
    pub fn spawn(
        models: Models,
        config: AudioConfig,
        barge_in_tx: Option<Sender<[f32; FRAME]>>,
    ) -> Result<Self> {
        let (sender, receiver) = crossbeam_channel::unbounded();
        let target_gain = Arc::new(AtomicU32::new(1.0_f32.to_bits()));
        let aec_active = Arc::new(AtomicBool::new(false));
        let gain_bg = target_gain.clone();
        let aec_bg = aec_active.clone();
        std::thread::Builder::new()
            .name("chief-tts".into())
            .spawn(move || playback(receiver, models, config, gain_bg, aec_bg, barge_in_tx))?;
        Ok(Self {
            sender,
            target_gain,
            aec_active,
        })
    }

    /// Smoothly ducks TTS playback to ~20% during tentative barge-in speech, or restores 100%.
    pub fn set_duck(&self, ducked: bool) {
        let gain = if ducked { 0.20_f32 } else { 1.0_f32 };
        self.target_gain.store(gain.to_bits(), Ordering::Relaxed);
    }

    pub fn is_aec_active(&self) -> bool {
        self.aec_active.load(Ordering::Acquire)
    }

    pub fn turn(&self, app: AppHandle, cancel: Arc<AtomicBool>) -> SpeechTurn {
        self.set_duck(false);
        SpeechTurn {
            sender: self.sender.clone(),
            target_gain: self.target_gain.clone(),
            ticket: Ticket {
                stopped: Arc::new(AtomicBool::new(false)),
                cancel,
                token: CancellationToken::new(),
                queued_samples: Arc::new(AtomicU64::new(0)),
                played_samples: Arc::new(AtomicU64::new(0)),
                spoken_sentences: Arc::new(Mutex::new(Vec::new())),
                app,
            },
        }
    }
}

pub struct SpeechTurn {
    sender: Sender<Job>,
    target_gain: Arc<AtomicU32>,
    ticket: Ticket,
}

impl SpeechTurn {
    pub fn sentence(&self, text: &str) {
        if !self.ticket.cancelled() {
            let text = speech_text(text);
            if text.chars().any(char::is_alphanumeric) {
                let _ = self.sender.send(Job::Speak(self.ticket.clone(), text));
            }
        }
    }

    pub async fn finish(&self) {
        let (sender, receiver) = oneshot::channel();
        if self
            .sender
            .send(Job::Finish(self.ticket.clone(), sender))
            .is_ok()
        {
            let _ = receiver.await;
        }
    }

    /// Stops any currently playing output buffer for this turn without marking the turn aborted.
    pub fn stop_playback(&self) {
        let _ = self.sender.send(Job::Abort(self.ticket.clone()));
    }

    /// Immediately silences and flushes active TTS playback (<20ms) on barge-in interruption.
    pub fn interrupt_now(&self) {
        self.ticket.stopped.store(true, Ordering::Release);
        self.ticket.token.cancel();
        self.target_gain
            .store(0.0_f32.to_bits(), Ordering::Relaxed);
        let _ = self.sender.send(Job::Abort(self.ticket.clone()));
    }

    /// Returns the fraction of queued TTS audio that actually played out to speakers (`0.0..=1.0`).
    pub fn spoken_ratio(&self) -> f32 {
        let queued = self.ticket.queued_samples.load(Ordering::Acquire);
        let played = self.ticket.played_samples.load(Ordering::Acquire);
        if queued == 0 {
            0.0
        } else {
            (played as f32 / queued as f32).clamp(0.0, 1.0)
        }
    }

    /// Returns exact word-boundary spoken text across queued sentences when interrupted mid-speech.
    pub fn spoken_text_at_interrupt(&self) -> Option<String> {
        let played = self.ticket.played_samples.load(Ordering::Acquire);
        let sentences = self
            .ticket
            .spoken_sentences
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        spoken_text_from_sentences(&sentences, played)
    }
}

impl Drop for SpeechTurn {
    fn drop(&mut self) {
        self.ticket.stopped.store(true, Ordering::Release);
        self.ticket.token.cancel();
        let _ = self.sender.send(Job::Abort(self.ticket.clone()));
    }
}

type Samples = Arc<Mutex<VecDeque<f32>>>;

#[allow(dead_code)] // Holds active RAII audio output stream until Output drops.
enum OutputStream {
    Vpio(VpioUnit),
    Cpal(Stream),
}

struct Output {
    _stream: OutputStream,
    ticket: Ticket,
    samples: Samples,
    level: Arc<AtomicU32>,
    meter: Mutex<RmsMeter>,
    failed: Arc<AtomicBool>,
    rate: u32,
    aec_active: Arc<AtomicBool>,
    target_gain: Arc<AtomicU32>,
}

impl Drop for Output {
    fn drop(&mut self) {
        self.aec_active.store(false, Ordering::Release);
        self.target_gain
            .store(1.0_f32.to_bits(), Ordering::Relaxed);
        hud::emit_audio_level(&self.ticket.app, 0.0);
    }
}

impl Output {
    fn open(
        ticket: Ticket,
        target_gain: Arc<AtomicU32>,
        aec_active: Arc<AtomicBool>,
        barge_in_tx: Option<Sender<[f32; FRAME]>>,
    ) -> Result<Self> {
        let samples = Samples::default();
        let level = Arc::new(AtomicU32::new(0));
        let failed = Arc::new(AtomicBool::new(false));
        target_gain.store(1.0_f32.to_bits(), Ordering::Relaxed);

        if let Some(tx) = barge_in_tx {
            match VpioUnit::open(VpioCallbacks {
                samples: samples.clone(),
                stopped: ticket.stopped.clone(),
                cancel: ticket.cancel.clone(),
                target_gain: target_gain.clone(),
                level: level.clone(),
                played_samples: ticket.played_samples.clone(),
                barge_in_tx: Some(tx),
            }) {
                Ok(vpio) => {
                    let rate = vpio.sample_rate();
                    aec_active.store(true, Ordering::Release);
                    return Ok(Self {
                        _stream: OutputStream::Vpio(vpio),
                        ticket,
                        samples,
                        level,
                        meter: Mutex::new(RmsMeter::default()),
                        failed,
                        rate,
                        aec_active,
                        target_gain,
                    });
                }
                Err(error) => {
                    tracing::warn!(%error, "VoiceProcessingIO unavailable; falling back to standard output");
                }
            }
        }

        let device = cpal::default_host()
            .default_output_device()
            .context("No playback device")?;
        let supported = device.default_output_config()?;
        let config = supported.config();
        if config.sample_rate == 0 || config.channels == 0 {
            bail!("The playback device returned an invalid format");
        }
        let params = OutputCallback {
            ticket: ticket.clone(),
            samples: samples.clone(),
            level: level.clone(),
            target_gain: target_gain.clone(),
            failed: failed.clone(),
        };
        let stream = match supported.sample_format() {
            SampleFormat::F32 => output_stream::<f32>(&device, config, params)?,
            SampleFormat::F64 => output_stream::<f64>(&device, config, params)?,
            SampleFormat::I16 => output_stream::<i16>(&device, config, params)?,
            SampleFormat::I32 => output_stream::<i32>(&device, config, params)?,
            SampleFormat::U16 => output_stream::<u16>(&device, config, params)?,
            format => bail!("Unsupported output sample format {format}"),
        };
        stream.play()?;
        Ok(Self {
            _stream: OutputStream::Cpal(stream),
            ticket,
            samples,
            level,
            meter: Mutex::new(RmsMeter::default()),
            failed,
            rate: config.sample_rate,
            aec_active,
            target_gain,
        })
    }

    fn report_level(&self) {
        let rms = f32::from_bits(self.level.load(Ordering::Relaxed));
        let normalized = self
            .meter
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .update_rms(rms);
        hud::emit_audio_level(&self.ticket.app, normalized);
    }

    fn wait_below(&self, frames: usize) {
        let mut previous = usize::MAX;
        let mut progress = Instant::now();
        while !self.ticket.cancelled() && !self.failed.load(Ordering::Acquire) {
            let queued = self.samples.lock().unwrap_or_else(|e| e.into_inner()).len();
            if queued < previous {
                progress = Instant::now();
                previous = queued;
            } else if progress.elapsed() > Duration::from_secs(2) {
                self.failed.store(true, Ordering::Release);
                break;
            }
            if queued <= frames {
                break;
            }
            self.report_level();
            std::thread::sleep(Duration::from_millis(32));
        }
    }

    fn queue(&self, voice: &Piper, text: &str) -> Result<()> {
        self.wait_below(self.rate as usize * 2);
        if self.ticket.cancelled() || self.failed.load(Ordering::Acquire) {
            return Ok(());
        }
        let ticket = self.ticket.clone();
        let samples = self.samples.clone();
        let rate = voice.sample_rate();
        if rate == 0 {
            bail!("The voice returned an invalid sample rate");
        }
        let mut resampler = Resampler::new(rate, self.rate);
        let added = Arc::new(AtomicU64::new(0));
        let added_cb = added.clone();
        voice.synthesize(text, move |block, _| {
            if ticket.cancelled() {
                return false;
            }
            let mut converted = Vec::new();
            for sample in block {
                resampler.push(*sample, |sample| converted.push(sample));
            }
            if ticket.cancelled() {
                return false;
            }
            let count = converted.len() as u64;
            added_cb.fetch_add(count, Ordering::Relaxed);
            ticket.queued_samples.fetch_add(count, Ordering::Relaxed);
            samples
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .extend(converted);
            true
        })?;
        self.ticket
            .record_sentence(text, added.load(Ordering::Relaxed));
        Ok(())
    }

    fn queue_pcm(&self, pcm: &PcmAudio, text: &str) -> Result<()> {
        self.wait_below(self.rate as usize * 3);
        if self.ticket.cancelled() || self.failed.load(Ordering::Acquire) {
            return Ok(());
        }
        if pcm.sample_rate == 0 || pcm.samples.is_empty() {
            return Ok(());
        }
        let mut resampler = Resampler::new(pcm.sample_rate, self.rate);
        let mut converted = Vec::with_capacity(pcm.samples.len() * 2);
        for &s in &pcm.samples {
            resampler.push(s, |out| converted.push(out));
        }
        if self.ticket.cancelled() {
            return Ok(());
        }
        let count = converted.len() as u64;
        self.ticket
            .queued_samples
            .fetch_add(count, Ordering::Relaxed);
        self.ticket.record_sentence(text, count);
        self.samples
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .extend(converted);
        self.report_level();
        Ok(())
    }

    fn queue_edge(
        &self,
        rt: &tokio::runtime::Runtime,
        voice: &str,
        rate: f32,
        text: &str,
    ) -> Result<()> {
        self.wait_below(self.rate as usize * 2);
        if self.ticket.cancelled() || self.failed.load(Ordering::Acquire) {
            return Ok(());
        }
        let ticket = self.ticket.clone();
        let samples = self.samples.clone();
        let failed = self.failed.clone();
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_watch = cancel.clone();
        let ticket_watch = ticket.clone();
        let mut resampler = Resampler::new(EDGE_SAMPLE_RATE, self.rate);

        rt.block_on(async {
            // Mirror SpeechTurn stop/cancel into Edge's cancellation flag immediately.
            let watcher = tokio::spawn(async move {
                while !cancel_watch.load(Ordering::Acquire) {
                    if ticket_watch.cancelled() {
                        cancel_watch.store(true, Ordering::Release);
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
            });
            let res = edge_tts::stream_pcm(
                text,
                voice,
                rate,
                cancel.clone(),
                DEFAULT_TTFB_TIMEOUT,
                |block| {
                    if ticket.cancelled() || failed.load(Ordering::Acquire) {
                        cancel.store(true, Ordering::Release);
                        return false;
                    }
                    let mut converted = Vec::with_capacity(block.len() * 2);
                    for &sample in block {
                        resampler.push(sample, |s| converted.push(s));
                    }
                    if ticket.cancelled() {
                        cancel.store(true, Ordering::Release);
                        return false;
                    }
                    ticket
                        .queued_samples
                        .fetch_add(converted.len() as u64, Ordering::Relaxed);
                    samples
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .extend(converted);
                    self.report_level();
                    true
                },
            )
            .await;
            cancel.store(true, Ordering::Release);
            watcher.abort();
            res.map(|_| ())
        })
    }
}

#[derive(Clone)]
struct OutputCallback {
    ticket: Ticket,
    samples: Samples,
    level: Arc<AtomicU32>,
    target_gain: Arc<AtomicU32>,
    failed: Arc<AtomicBool>,
}

fn output_stream<T>(
    device: &cpal::Device,
    config: StreamConfig,
    callback: OutputCallback,
) -> Result<Stream>
where
    T: SizedSample + FromSample<f32>,
{
    let channels = usize::from(config.channels);
    let failed = callback.failed.clone();
    let mut cur_gain = 1.0f32;
    Ok(device.build_output_stream(
        config,
        move |output: &mut [T], _| {
            let mut energy = 0.0;
            let mut samples = callback.samples.try_lock().ok();
            let stopped = callback.ticket.cancelled();
            let target_gain = if stopped {
                0.0
            } else {
                f32::from_bits(callback.target_gain.load(Ordering::Relaxed)).clamp(0.0, 1.0)
            };
            let mut played = 0u64;
            for frame in output.chunks_mut(channels) {
                cur_gain += (target_gain - cur_gain) * 0.004;
                let raw = if stopped {
                    0.0
                } else if let Some(s) = samples.as_mut().and_then(|q| q.pop_front()) {
                    played += 1;
                    s
                } else {
                    0.0
                };
                let sample = raw * cur_gain;
                energy += sample * sample;
                frame.fill(T::from_sample(sample));
            }
            if played > 0 {
                callback
                    .ticket
                    .played_samples
                    .fetch_add(played, Ordering::Relaxed);
            }
            let rms = (energy / (output.len() / channels).max(1) as f32).sqrt();
            callback.level.store(rms.to_bits(), Ordering::Relaxed);
        },
        move |error| {
            failed.store(true, Ordering::Release);
            tracing::warn!(%error, "Chief playback device lost");
        },
        None,
    )?)
}

struct PendingSynth {
    ticket: Ticket,
    text: String,
    fallback_piper: String,
    handle: tokio::task::JoinHandle<Result<PcmAudio>>,
}

fn playback(
    receiver: Receiver<Job>,
    models: Models,
    config: AudioConfig,
    target_gain: Arc<AtomicU32>,
    aec_active: Arc<AtomicBool>,
    barge_in_tx: Option<Sender<[f32; FRAME]>>,
) {
    let mut output: Option<Output> = None;
    let mut english: Option<Piper> = None;
    let mut russian: Option<Piper> = None;
    let mut report_at = Instant::now();
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .ok();
    let edge_provider = Arc::new(EdgeTtsProvider::from_config(&config));
    // Pipelined lookahead queue: sentence N+1 synthesizes concurrently while sentence N plays.
    let mut pending: VecDeque<PendingSynth> = VecDeque::new();

    let drain_ready = |pending: &mut VecDeque<PendingSynth>,
                       output: &mut Option<Output>,
                       english: &mut Option<Piper>,
                       russian: &mut Option<Piper>,
                       wait_all_for: Option<&Ticket>| {
        let Some(rt_ref) = rt.as_ref() else {
            return;
        };
        loop {
            // Advance background tokio tasks briefly so concurrent syntheses make progress.
            rt_ref.block_on(async { tokio::task::yield_now().await });
            let Some(front) = pending.front() else {
                break;
            };
            let must_wait = wait_all_for.is_some_and(|t| front.ticket.same(t));
            if !must_wait && !front.handle.is_finished() {
                break;
            }
            let item = pending.pop_front().expect("checked non-empty");
            if item.ticket.cancelled() {
                item.handle.abort();
                continue;
            }
            let synth = rt_ref.block_on(item.handle);
            if item.ticket.cancelled() {
                continue;
            }
            let ensure_out = |out: &mut Option<Output>, ticket: &Ticket| -> Result<()> {
                if !out.as_ref().is_some_and(|active| {
                    active.ticket.same(ticket) && !active.failed.load(Ordering::Acquire)
                }) {
                    let tx = if config.voice_barge_in {
                        barge_in_tx.clone()
                    } else {
                        None
                    };
                    *out = Some(Output::open(
                        ticket.clone(),
                        target_gain.clone(),
                        aec_active.clone(),
                        tx,
                    )?);
                }
                Ok(())
            };
            let piper_ready = !config
                .inactive_models
                .iter()
                .any(|entry| entry == &item.fallback_piper)
                && models.piper(&item.fallback_piper).is_ok();
            let mut synth_slot = Some(synth);
            let mut ctx = (&mut *output, &mut *english, &mut *russian);
            let outcome = execute_edge_with_fallback(
                &mut ctx,
                &item.ticket.cancel,
                piper_ready,
                |(out, _, _)| {
                    let pcm = match synth_slot.take() {
                        Some(Ok(Ok(pcm))) => pcm,
                        Some(Ok(Err(err))) => return Err(err),
                        Some(Err(join_err)) => return Err(join_err.into()),
                        None => bail!("Missing synthesis result"),
                    };
                    ensure_out(out, &item.ticket)?;
                    if let Some(active) = out.as_ref() {
                        active.queue_pcm(&pcm, &item.text)?;
                    }
                    Ok(())
                },
                |(out, en, ru)| {
                    let voice = match language(&item.text) {
                        Language::Russian => &mut **ru,
                        Language::English => &mut **en,
                    };
                    if voice.is_none() {
                        *voice = Some(Piper::open(&models, &item.fallback_piper)?);
                    }
                    ensure_out(out, &item.ticket)?;
                    if let Some(active) = out.as_ref() {
                        active.queue(
                            voice.as_ref().context("Missing Piper voice")?,
                            &item.text,
                        )?;
                    }
                    Ok(())
                },
            );
            if let Err(error) = outcome {
                tracing::warn!(%error, "TTS playback fallback failed");
            }
        }
    };

    loop {
        let active_poll = output.is_some() || !pending.is_empty();
        let job = if active_poll {
            match receiver.recv_timeout(Duration::from_millis(25)) {
                Ok(job) => job,
                Err(RecvTimeoutError::Disconnected) => return,
                Err(RecvTimeoutError::Timeout) => {
                    drain_ready(&mut pending, &mut output, &mut english, &mut russian, None);
                    if let Some(active) = &output {
                        if active.ticket.cancelled() || active.failed.load(Ordering::Acquire) {
                            output = None;
                        } else {
                            active.report_level();
                        }
                    }
                    continue;
                }
            }
        } else {
            let Ok(job) = receiver.recv() else { return };
            job
        };
        match job {
            Job::Speak(ticket, text) if !ticket.cancelled() => {
                let run = || -> Result<()> {
                    let route = select_voice_route(&config, &text);
                    if route == VoiceRoute::Off {
                        return Ok(());
                    }

                    let ensure_output = |out: &mut Option<Output>, ticket: &Ticket| -> Result<()> {
                        if !out.as_ref().is_some_and(|active| {
                            active.ticket.same(ticket) && !active.failed.load(Ordering::Acquire)
                        }) {
                            let tx = if config.voice_barge_in {
                                barge_in_tx.clone()
                            } else {
                                None
                            };
                            *out = Some(Output::open(
                                ticket.clone(),
                                target_gain.clone(),
                                aec_active.clone(),
                                tx,
                            )?);
                        }
                        Ok(())
                    };

                    let mut speak_piper = |out: &mut Option<Output>,
                                           en: &mut Option<Piper>,
                                           ru: &mut Option<Piper>,
                                           id: &str|
                     -> Result<()> {
                        if config.inactive_models.iter().any(|entry| entry == id) {
                            bail!("This voice is inactive");
                        }
                        let voice = match language(&text) {
                            Language::Russian => ru,
                            Language::English => en,
                        };
                        if voice.is_none() {
                            *voice = Some(Piper::open(&models, id)?);
                        }
                        if ticket.cancelled() {
                            return Ok(());
                        }
                        ensure_output(out, &ticket)?;
                        let active = out.as_ref().context("Missing output stream")?;
                        active.queue(voice.as_ref().context("Missing Piper voice")?, &text)?;
                        if report_at.elapsed() >= Duration::from_millis(40) {
                            active.report_level();
                            report_at = Instant::now();
                        }
                        Ok(())
                    };

                    match route {
                        VoiceRoute::Off => Ok(()),
                        VoiceRoute::Piper { voice } => {
                            speak_piper(&mut output, &mut english, &mut russian, &voice)
                        }
                        VoiceRoute::Edge { fallback_piper, .. } => {
                            let rt_ref = rt.as_ref().context("Async TTS runtime unavailable")?;
                            // Cap concurrent lookahead to 2 sentences so memory stays bounded.
                            while pending.len() >= 2 {
                                drain_ready(
                                    &mut pending,
                                    &mut output,
                                    &mut english,
                                    &mut russian,
                                    Some(&ticket),
                                );
                                if pending.len() >= 2 {
                                    break;
                                }
                            }
                            let provider = edge_provider.clone();
                            let synth_text = text.clone();
                            let lang = language(&synth_text);
                            let rate = config.tts_rate;
                            let synth_ticket = ticket.clone();
                            let handle = rt_ref.spawn(async move {
                                let token = CancellationToken::new();
                                let token_watch = token.clone();
                                let watch_ticket = synth_ticket.clone();
                                let watcher = tokio::spawn(async move {
                                    while !token_watch.is_cancelled() {
                                        if watch_ticket.cancelled() {
                                            token_watch.cancel();
                                            break;
                                        }
                                        tokio::time::sleep(Duration::from_millis(20)).await;
                                    }
                                });
                                let res = provider
                                    .synthesize(&synth_text, lang, rate, token.clone())
                                    .await;
                                token.cancel();
                                watcher.abort();
                                res
                            });
                            pending.push_back(PendingSynth {
                                ticket,
                                text,
                                fallback_piper,
                                handle,
                            });
                            drain_ready(&mut pending, &mut output, &mut english, &mut russian, None);
                            Ok(())
                        }
                    }
                };
                if let Err(error) = run() {
                    tracing::warn!(%error, "Chief could not speak");
                }
            }
            Job::Finish(ticket, complete) => {
                drain_ready(
                    &mut pending,
                    &mut output,
                    &mut english,
                    &mut russian,
                    Some(&ticket),
                );
                if output
                    .as_ref()
                    .is_some_and(|active| active.ticket.same(&ticket))
                {
                    if let Some(active) = output.take() {
                        active.wait_below(0);
                        // Let the final submitted device buffer play.
                        if !ticket.cancelled() {
                            std::thread::sleep(Duration::from_millis(35));
                        }
                    }
                }
                let _ = complete.send(());
            }
            Job::Abort(ticket) => {
                let mut kept = VecDeque::new();
                while let Some(item) = pending.pop_front() {
                    if item.ticket.same(&ticket) {
                        item.handle.abort();
                    } else {
                        kept.push_back(item);
                    }
                }
                pending = kept;
                if output
                    .as_ref()
                    .is_some_and(|active| active.ticket.same(&ticket))
                {
                    output = None;
                }
            }
            Job::Speak(_, _) => {}
        }
    }
}

pub(super) async fn preview(app: AppHandle, config: AudioConfig, text: &str) -> Result<()> {
    let text = text.to_owned();
    let stopped = Arc::new(AtomicBool::new(false));
    let target_gain = Arc::new(AtomicU32::new(1.0_f32.to_bits()));
    let aec_active = Arc::new(AtomicBool::new(false));
    let ticket = Ticket {
        app,
        stopped: stopped.clone(),
        cancel: Arc::new(AtomicBool::new(false)),
        token: CancellationToken::new(),
        queued_samples: Arc::new(AtomicU64::new(0)),
        played_samples: Arc::new(AtomicU64::new(0)),
        spoken_sentences: Arc::new(Mutex::new(Vec::new())),
    };
    let task = tokio::task::spawn_blocking(move || -> Result<()> {
        let route = select_voice_route(&config, &text);
        match route {
            VoiceRoute::Off => bail!("Voice output is turned off"),
            VoiceRoute::Piper { voice } => {
                let piper = Piper::open(&Models::from_config(), &voice)?;
                let output = Output::open(ticket, target_gain, aec_active, None)?;
                output.queue(&piper, &text)?;
                output.wait_below(0);
                if output.failed.load(Ordering::Acquire) {
                    bail!("Playback device did not finish the voice sample");
                }
                std::thread::sleep(Duration::from_millis(35));
                Ok(())
            }
            VoiceRoute::Edge {
                voice,
                fallback_piper,
            } => {
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()?;
                let output = Output::open(ticket, target_gain, aec_active, None)?;
                match output.queue_edge(&rt, &voice, config.tts_rate, &text) {
                    Ok(()) => {
                        output.wait_below(0);
                        if output.failed.load(Ordering::Acquire) {
                            bail!("Playback device did not finish the voice sample");
                        }
                        std::thread::sleep(Duration::from_millis(35));
                        Ok(())
                    }
                    Err(edge_err) => {
                        let models = Models::from_config();
                        if models.piper(&fallback_piper).is_ok() {
                            tracing::warn!(%edge_err, "Edge TTS preview fell back to Piper");
                            let piper = Piper::open(&models, &fallback_piper)?;
                            output.queue(&piper, &text)?;
                            output.wait_below(0);
                            std::thread::sleep(Duration::from_millis(35));
                            Ok(())
                        } else {
                            Err(edge_err)
                        }
                    }
                }
            }
        }
    });
    match tokio::time::timeout(Duration::from_secs(30), task).await {
        Ok(result) => result?,
        Err(_) => {
            stopped.store(true, Ordering::Release);
            bail!("Voice test timed out");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Runs the real ONNX engines and Whisper with locally installed weights.
    #[test]
    #[ignore = "run scripts/fetch-models.sh first"]
    fn downloaded_models_recognize_wake_and_transcribe_two_languages() {
        let _ = tracing_subscriber::fmt()
            .with_test_writer()
            .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
            .try_init();
        use crate::audio::{
            capture::RATE,
            kws_vad::{Endpoint, Utterance, Wake},
            stt::Whisper,
        };
        use crate::models::{ENGLISH_VOICE, RUSSIAN_VOICE, WHISPER};

        fn samples(voice: &Piper, text: &str) -> Vec<f32> {
            let rendered = Samples::default();
            let queue = rendered.clone();
            let mut resampler = Resampler::new(voice.sample_rate(), RATE);
            voice
                .synthesize(text, move |block, _| {
                    let mut output = queue.lock().unwrap();
                    for &sample in block {
                        resampler.push(sample, |sample| output.push_back(sample));
                    }
                    true
                })
                .unwrap();
            let samples = std::mem::take(&mut *rendered.lock().unwrap());
            assert!(!samples.is_empty());
            samples.into()
        }

        let models = Models::from_config();
        let english = Piper::open(&models, ENGLISH_VOICE).unwrap();
        let russian = Piper::open(&models, RUSSIAN_VOICE).unwrap();
        let whisper = Whisper::open(&models.file(WHISPER).unwrap()).unwrap();
        let mut wake = Wake::open(&models).unwrap();
        let mut endpoint = Endpoint::open(&models, 1100).unwrap();
        let silence = vec![0.0; RATE as usize];
        let keyword = samples(&english, "Hey Chief!");
        let noise = samples(&english, "Please open the editor.");
        assert!(noise
            .iter()
            .chain(&silence)
            .copied()
            .collect::<Vec<_>>()
            .chunks(512)
            .all(|block| wake.accept(block).is_none()));
        wake.reset();

        let prompt = AudioConfig::default().initial_prompt;
        for (command, voice, result_language) in [
            (
                "Open the terminal and check git status.",
                &english,
                Language::English,
            ),
            (
                "Открой терминал и проверь состояние проекта.",
                &russian,
                Language::Russian,
            ),
        ] {
            let mut audio = vec![0.0; RATE as usize / 5];
            audio.extend(&keyword);
            audio.extend(vec![0.0; RATE as usize / 2]);
            audio.extend(samples(voice, command));
            audio.extend(&silence);

            let mut heard_wake = false;
            let mut speech = None;
            for block in audio.chunks(512) {
                if !heard_wake {
                    if let Some(tail) = wake.accept(block) {
                        heard_wake = true;
                        endpoint.reset();
                        let _ = endpoint.accept(&tail);
                    }
                } else if let Utterance::Speech(samples) = endpoint.accept(block) {
                    speech = Some(samples);
                    break;
                }
            }
            assert!(heard_wake, "wake not recognized before {command}");
            let speech = speech.expect("Silero segmented the command");
            let transcript = whisper
                .transcribe(&speech, &prompt, Arc::new(AtomicBool::new(false)))
                .unwrap();
            eprintln!("Transcribed {transcript}");
            assert_eq!(language(&transcript), result_language);
            let lower = transcript.to_lowercase();
            assert!(lower.contains("terminal") || lower.contains("терминал"));
            wake.reset();
            endpoint.reset();
        }
        let mut mixed = samples(&russian, "Открой терминал и проверь команду");
        mixed.extend(vec![0.0; RATE as usize / 10]);
        mixed.extend(samples(&english, "git status."));
        let transcript = whisper
            .transcribe(&mixed, &prompt, Arc::new(AtomicBool::new(false)))
            .unwrap();
        eprintln!("Transcribed mixed speech: {transcript}");
        assert_eq!(language(&transcript), Language::Russian);
        assert!(transcript.to_lowercase().contains("git"));
    }

    #[test]
    fn selects_one_voice_after_markdown_normalization() {
        let russian = speech_text("**Открой** `Cargo.toml`, please.");
        let english = speech_text("Open [the settings](https://example.test/настройки).");
        assert_eq!(russian, "Открой Cargo.toml, please.");
        assert_eq!(language(&russian), Language::Russian);
        assert_eq!(english, "Open the settings.");
        assert_eq!(language(&english), Language::English);
    }

    #[test]
    fn speech_text_strips_lists_markdown_urls_and_sources_footer() {
        let reply = "**Погода в Варшаве:**\n- Температура: *+18°C*\n- Ветер: `3 м/с` (см. https://yandex.ru/pogoda/warsaw)\n\nSources\nhttps://yandex.ru/pogoda/warsaw\nhttps://weather.com/warsaw";
        let spoken = speech_text(reply);
        assert!(!spoken.contains('*'));
        assert!(!spoken.contains('`'));
        assert!(!spoken.contains("https://"));
        assert!(!spoken.contains("yandex.ru"));
        assert!(!spoken.contains("Sources"));
        assert!(spoken.contains("Погода в Варшаве:"));
        assert!(spoken.contains("Температура: +18°C"));
    }

    #[test]
    fn routes_tts_provider_and_language_voices_cleanly() {
        let mut cfg = AudioConfig::default();
        assert_eq!(cfg.tts_provider, TtsProviderKind::Edge);
        assert_eq!(
            select_voice_route(&cfg, "Во Вроцлаве сейчас ноль градусов."),
            VoiceRoute::Edge {
                voice: "ru-RU-DmitryNeural".into(),
                fallback_piper: crate::models::RUSSIAN_VOICE.into(),
            }
        );

        cfg.tts_voice_ru = "ru-RU-DmitryNeural".into();
        cfg.tts_voice_en = "en-US-AriaNeural".into();
        assert_eq!(
            select_voice_route(&cfg, "Сообщение в Telegram отправлено."),
            VoiceRoute::Edge {
                voice: "ru-RU-DmitryNeural".into(),
                fallback_piper: crate::models::RUSSIAN_VOICE.into(),
            }
        );
        assert_eq!(
            select_voice_route(&cfg, "Message sent in Telegram."),
            VoiceRoute::Edge {
                voice: "en-US-AriaNeural".into(),
                fallback_piper: crate::models::ENGLISH_VOICE.into(),
            }
        );

        cfg.tts_provider = TtsProviderKind::Piper;
        assert_eq!(
            select_voice_route(&cfg, "Привет"),
            VoiceRoute::Piper {
                voice: crate::models::RUSSIAN_VOICE.into(),
            }
        );

        cfg.tts_provider = TtsProviderKind::Off;
        assert_eq!(select_voice_route(&cfg, "Hello"), VoiceRoute::Off);
    }

    #[test]
    fn tracks_exact_per_sentence_spoken_progress_on_mid_speech_interrupt() {
        let sentences = vec![
            ("Первое предложение готово.".into(), 48_000),
            ("Второе предложение про погоду во Вроцлаве сегодня.".into(), 96_000),
            ("Третье предложение не успело прозвучать.".into(), 48_000),
        ];
        // Interrupted halfway through sentence 2 (48_000 + 48_000 = 96_000 samples played)
        let spoken = spoken_text_from_sentences(&sentences, 96_000).unwrap();
        assert!(spoken.starts_with("Первое предложение готово."));
        assert!(spoken.contains("Второе предложение"));
        assert!(!spoken.contains("Третье"));
        assert!(spoken.ends_with(" [interrupted by user]"));

        // Interrupted before any audio played
        assert_eq!(
            spoken_text_from_sentences(&sentences, 0).as_deref(),
            Some("[interrupted by user]")
        );
    }

    #[tokio::test]
    async fn pluggable_tts_provider_respects_cancellation_token() {
        let provider = EdgeTtsProvider::from_config(&AudioConfig::default());
        let token = CancellationToken::new();
        token.cancel();
        let pcm = provider
            .synthesize("Hello", Language::English, 1.1, token)
            .await
            .unwrap();
        assert!(pcm.samples.is_empty());
    }

    #[test]
    fn edge_failure_falls_back_to_piper_only_when_installed_and_respects_cancel() {
        let cancel = AtomicBool::new(false);
        let mut piper_calls = 0usize;

        // Offline Edge error with Piper installed -> falls back to Piper cleanly.
        let outcome = execute_edge_with_fallback(
            &mut piper_calls,
            &cancel,
            true,
            |_| bail!("timeout"),
            |calls| {
                *calls += 1;
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(outcome, EdgeOutcome::FellBackToPiper);
        assert_eq!(piper_calls, 1);

        // Offline Edge error WITHOUT Piper installed -> degrades silently without error.
        let outcome = execute_edge_with_fallback(
            &mut piper_calls,
            &cancel,
            false,
            |_| bail!("offline"),
            |calls| {
                *calls += 1;
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(outcome, EdgeOutcome::SilentDegrade);
        assert_eq!(piper_calls, 1);

        // Barge-in cancel prevents fallback and aborts cleanly.
        cancel.store(true, Ordering::Release);
        let outcome = execute_edge_with_fallback(
            &mut piper_calls,
            &cancel,
            true,
            |_| bail!("aborted"),
            |calls| {
                *calls += 1;
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(outcome, EdgeOutcome::Cancelled);
        assert_eq!(piper_calls, 1);
    }
}
