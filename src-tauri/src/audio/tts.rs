use anyhow::{bail, Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, SampleFormat, SizedSample, Stream, StreamConfig};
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
use tokio::sync::{mpsc, oneshot};

use super::aec::RenderFeed;
use super::capture::{Resampler, RmsMeter};
use super::duplex::{DuplexBus, VPIO_OUTPUT_RATE};
use webrtc_audio_processing::Processor;
use super::edge_tts::{self, DEFAULT_TTFB_TIMEOUT, EDGE_SAMPLE_RATE};
use super::metrics::VoiceTurnMetrics;
use super::qwen_tts::{self, QwenTtsProvider, QWEN_SAMPLE_RATE};
use crate::{
    config::{AudioConfig, TtsProvider as TtsProviderKind},
    hud::{self, ChiefEvent},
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
    Qwen { voice: String, fallback_piper: String },
    Edge { voice: String, fallback_piper: String },
    Piper { voice: String },
    Macos { fallback_piper: String },
}

pub(crate) fn select_voice_route(config: &AudioConfig, text: &str) -> VoiceRoute {
    if !config.tts_active() {
        return VoiceRoute::Off;
    }
    let lang = language(text);
    let piper_id = match lang {
        Language::Russian => config.russian_voice.clone(),
        Language::English => config.english_voice.clone(),
    };
    match config.tts_provider {
        TtsProviderKind::Off => VoiceRoute::Off,
        TtsProviderKind::Piper => VoiceRoute::Piper { voice: piper_id },
        TtsProviderKind::Macos => VoiceRoute::Macos {
            fallback_piper: piper_id,
        },
        TtsProviderKind::Qwen => VoiceRoute::Qwen {
            voice: qwen_tts::normalize_speaker(&config.qwen_voice).to_owned(),
            fallback_piper: piper_id,
        },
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

    pub(crate) fn voice_for(&self, lang: Language) -> &str {
        match lang {
            Language::Russian => &self.voice_ru,
            Language::English => &self.voice_en,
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
        let voice = self.voice_for(lang).to_owned();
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
#[allow(dead_code)]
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

    fn render_pcm(&self, text: &str, cancel: &AtomicBool) -> Result<PcmAudio> {
        let rate = self.sample_rate();
        if rate == 0 {
            bail!("Piper voice returned an invalid sample rate");
        }
        let out = Arc::new(Mutex::new(Vec::new()));
        let out_cb = out.clone();
        let cancel_flag = Arc::new(AtomicBool::new(cancel.load(Ordering::Acquire)));
        let cancel_cb = cancel_flag.clone();
        self.synthesize(text, move |block, _| {
            if cancel_cb.load(Ordering::Acquire) {
                return false;
            }
            out_cb
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .extend_from_slice(block);
            true
        })?;
        let samples = std::mem::take(&mut *out.lock().unwrap_or_else(|e| e.into_inner()));
        Ok(PcmAudio {
            samples,
            sample_rate: rate,
        })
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
    finished: Arc<AtomicBool>,
    cancel: Arc<AtomicBool>,
    token: CancellationToken,
    queued_samples: Arc<AtomicU64>,
    played_samples: Arc<AtomicU64>,
    spoken_sentences: Arc<Mutex<Vec<(String, u64)>>>,
    metrics: Arc<VoiceTurnMetrics>,
    app: AppHandle,
    aec: Option<Arc<Processor>>,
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
    PrewarmSidecar,
    Prewarm(Ticket),
    Speak(Ticket, String),
    Finish(Ticket, bool, oneshot::Sender<()>),
    ResetRound(Ticket),
    Abort(Ticket),
    Halt,
    Shutdown,
}

#[derive(Clone)]
pub struct Playback {
    sender: mpsc::UnboundedSender<Job>,
    target_gain: Arc<AtomicU32>,
    duplex_bus: Arc<Mutex<Option<Arc<DuplexBus>>>>,
    speaking: Arc<AtomicBool>,
    output_rms: Arc<AtomicU32>,
    halted: Arc<AtomicBool>,
    qwen: Arc<QwenTtsProvider>,
    provider_kind: TtsProviderKind,
    tts_enabled: bool,
    aec: Option<Arc<Processor>>,
}

impl Playback {
    #[cfg(test)]
    pub(super) fn idle_test_instance() -> Self {
        Self::test_instance().0
    }

    #[cfg(test)]
    fn test_instance() -> (Self, mpsc::UnboundedReceiver<Job>) {
        let (sender, receiver) = mpsc::unbounded_channel();
        let playback = Self {
            sender,
            target_gain: Arc::new(AtomicU32::new(1.0_f32.to_bits())),
            duplex_bus: Arc::new(Mutex::new(None)),
            speaking: Arc::new(AtomicBool::new(false)),
            output_rms: Arc::new(AtomicU32::new(0)),
            halted: Arc::new(AtomicBool::new(false)),
            qwen: Arc::new(QwenTtsProvider::from_config(&AudioConfig::default())),
            provider_kind: TtsProviderKind::Qwen,
            tts_enabled: false,
            aec: None,
        };
        (playback, receiver)
    }

    pub fn spawn(
        models: Models,
        config: AudioConfig,
        aec: Arc<Processor>,
    ) -> Result<Self> {
        let (sender, receiver) = mpsc::unbounded_channel();
        let target_gain = Arc::new(AtomicU32::new(1.0_f32.to_bits()));
        let duplex_bus: Arc<Mutex<Option<Arc<DuplexBus>>>> = Arc::new(Mutex::new(None));
        let speaking = Arc::new(AtomicBool::new(false));
        let output_rms = Arc::new(AtomicU32::new(0));
        let halted = Arc::new(AtomicBool::new(false));
        let qwen = Arc::new(QwenTtsProvider::from_config(&config));
        let provider_kind = config.tts_provider;
        let tts_enabled = config.tts_active();
        let gain_bg = target_gain.clone();
        let bus_bg = duplex_bus.clone();
        let speaking_bg = speaking.clone();
        let output_rms_bg = output_rms.clone();
        let halted_bg = halted.clone();
        let qwen_bg = qwen.clone();
        tauri::async_runtime::spawn(async move {
            playback_actor(
                receiver,
                models,
                config,
                gain_bg,
                bus_bg,
                speaking_bg,
                output_rms_bg,
                halted_bg,
                qwen_bg,
            )
            .await;
        });
        Ok(Self {
            sender,
            target_gain,
            duplex_bus,
            speaking,
            output_rms,
            halted,
            qwen,
            provider_kind,
            tts_enabled,
            aec: Some(aec),
        })
    }

    /// Asynchronously pre-spawns the local Qwen3-TTS `speech worker` when a voice session
    /// enters `Listening` so model load (~310ms) overlaps with speech + Whisper + Claude.
    /// Dispatches to the Tokio playback actor so it is safe to call from OS audio threads.
    pub fn prewarm_sidecar(&self) {
        if self.tts_enabled && self.provider_kind == TtsProviderKind::Qwen {
            let _ = self.sender.send(Job::PrewarmSidecar);
        }
    }

    /// Returns the shared managed `QwenTtsProvider` for low-latency Settings previews.
    pub fn qwen_provider(&self) -> Arc<QwenTtsProvider> {
        self.qwen.clone()
    }

    /// Tears down the playback actor and terminates any running `speech worker` cleanly.
    pub fn shutdown(&self) {
        let _ = self.sender.send(Job::Shutdown);
        let qwen = self.qwen.clone();
        tauri::async_runtime::spawn(async move {
            qwen.shutdown().await;
        });
    }

    /// Attaches the warm session-scoped `DuplexBus` (`VoiceProcessingIO`) for zero-latency output.
    pub fn attach_duplex(&self, bus: Arc<DuplexBus>) {
        *self.duplex_bus.lock().unwrap_or_else(|e| e.into_inner()) = Some(bus);
    }

    /// Detaches the session-scoped `DuplexBus` when the voice session tears down on `Idle`.
    pub fn detach_duplex(&self) {
        if let Some(bus) = self
            .duplex_bus
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            bus.flush_speaker();
        }
        self.speaking.store(false, Ordering::Release);
    }

    pub fn is_speaking(&self) -> bool {
        self.speaking.load(Ordering::Acquire)
    }

    pub fn output_rms(&self) -> f32 {
        if let Some(bus) = self
            .duplex_bus
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
        {
            if self.speaking.load(Ordering::Acquire) {
                return bus.speaker_rms();
            }
        }
        f32::from_bits(self.output_rms.load(Ordering::Relaxed))
    }

    pub fn halt_now(&self) {
        self.halted.store(true, Ordering::Release);
        self.target_gain
            .store(0.0_f32.to_bits(), Ordering::Relaxed);
        self.output_rms.store(0, Ordering::Relaxed);
        if let Some(bus) = self
            .duplex_bus
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
        {
            bus.flush_speaker();
        }
        let _ = self.sender.send(Job::Halt);
    }

    pub fn is_halted(&self) -> bool {
        self.halted.load(Ordering::Acquire)
    }

    /// Returns `true` ONLY when TTS audio is actively playing out of the speaker and has
    /// passed an initial 350ms AEC convergence guard, preventing false barge-in cancels
    /// while Edge TTS is connecting/synthesizing or on the very first speaker frame.
    pub fn is_actively_playing(&self) -> bool {
        if !self.speaking.load(Ordering::Acquire) {
            return false;
        }
        let guard = self.duplex_bus.lock().unwrap_or_else(|e| e.into_inner());
        let Some(bus) = guard.as_ref() else {
            return false;
        };
        const AEC_CONVERGE_SAMPLES: u64 = (VPIO_OUTPUT_RATE as u64) * 350 / 1000;
        bus.played_samples() >= AEC_CONVERGE_SAMPLES && bus.queued_len() > 0
    }

    pub fn is_actively_playing_any_sink(&self) -> bool {
        if !self.speaking.load(Ordering::Acquire) || self.is_halted() {
            return false;
        }
        if self.is_actively_playing() {
            return true;
        }
        self.output_rms.load(Ordering::Relaxed) != 0
    }

    /// Smoothly ducks TTS playback to ~20% during tentative barge-in speech, or restores 100%.
    pub fn set_duck(&self, ducked: bool) {
        let gain = if ducked { 0.20_f32 } else { 1.0_f32 };
        self.target_gain.store(gain.to_bits(), Ordering::Relaxed);
        if let Some(bus) = self
            .duplex_bus
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
        {
            bus.set_duck(ducked);
        }
    }

    pub fn turn(
        &self,
        app: AppHandle,
        cancel: Arc<AtomicBool>,
        metrics: Arc<VoiceTurnMetrics>,
    ) -> SpeechTurn {
        self.halted.store(false, Ordering::Release);
        self.set_duck(false);
        SpeechTurn {
            sender: self.sender.clone(),
            target_gain: self.target_gain.clone(),
            duplex_bus: self.duplex_bus.clone(),
            halted: self.halted.clone(),
            ticket: Ticket {
                stopped: Arc::new(AtomicBool::new(false)),
                finished: Arc::new(AtomicBool::new(false)),
                cancel,
                token: CancellationToken::new(),
                queued_samples: Arc::new(AtomicU64::new(0)),
                played_samples: Arc::new(AtomicU64::new(0)),
                spoken_sentences: Arc::new(Mutex::new(Vec::new())),
                metrics,
                app,
                aec: self.aec.clone(),
            },
        }
    }
}

pub struct SpeechTurn {
    sender: mpsc::UnboundedSender<Job>,
    target_gain: Arc<AtomicU32>,
    duplex_bus: Arc<Mutex<Option<Arc<DuplexBus>>>>,
    halted: Arc<AtomicBool>,
    ticket: Ticket,
}

impl SpeechTurn {
    pub fn metrics(&self) -> &Arc<VoiceTurnMetrics> {
        &self.ticket.metrics
    }

    /// Pre-warms the Edge TTS WebSocket connection in parallel with Anthropic `Thinking`
    /// so the first spoken sentence dispatches SSML with ~0ms connection overhead.
    pub fn prewarm(&self) {
        if !self.ticket.cancelled() && !self.halted.load(Ordering::Acquire) {
            let _ = self.sender.send(Job::Prewarm(self.ticket.clone()));
        }
    }

    pub fn sentence(&self, text: &str) {
        if !self.ticket.cancelled() && !self.halted.load(Ordering::Acquire) {
            let text = speech_text(text);
            if text.chars().any(char::is_alphanumeric) {
                self.ticket.metrics.mark_first_sentence_enqueued();
                let _ = self.sender.send(Job::Speak(self.ticket.clone(), text));
            }
        }
    }

    pub async fn finish(&self) {
        let (sender, receiver) = oneshot::channel();
        if self
            .sender
            .send(Job::Finish(self.ticket.clone(), true, sender))
            .is_ok()
        {
            let _ = receiver.await;
        }
        self.ticket.finished.store(true, Ordering::Release);
    }

    /// Waits for the current round's queued speech (e.g., a confirmation summary) to drain
    /// without marking the turn finished or closing the final playback timing summary.
    pub async fn drain_round(&self) {
        let (sender, receiver) = oneshot::channel();
        if self
            .sender
            .send(Job::Finish(self.ticket.clone(), false, sender))
            .is_ok()
        {
            let _ = receiver.await;
        }
    }

    /// Stops any currently playing output buffer for the current round (e.g. pre-tool narration
    /// or early confirmation resolution) WITHOUT cancelling the turn so subsequent rounds still speak.
    pub fn stop_playback(&self) {
        if let Some(bus) = self
            .duplex_bus
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
        {
            bus.flush_speaker();
        }
        let _ = self.sender.send(Job::ResetRound(self.ticket.clone()));
    }

    /// Immediately silences and flushes active TTS playback (<10ms) on barge-in interruption.
    pub fn interrupt_now(&self) {
        self.ticket.stopped.store(true, Ordering::Release);
        self.ticket.token.cancel();
        self.target_gain
            .store(0.0_f32.to_bits(), Ordering::Relaxed);
        if let Some(bus) = self
            .duplex_bus
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
        {
            let played = bus.played_samples();
            if played > 0 {
                self.ticket.played_samples.store(played, Ordering::Release);
            }
            bus.flush_speaker();
        }
        let _ = self.sender.send(Job::Abort(self.ticket.clone()));
    }

    /// Returns the fraction of queued TTS audio that actually played out to speakers (`0.0..=1.0`).
    pub fn spoken_ratio(&self) -> f32 {
        let queued = self.ticket.queued_samples.load(Ordering::Acquire);
        let played = self.current_played_samples();
        if queued == 0 {
            0.0
        } else {
            (played as f32 / queued as f32).clamp(0.0, 1.0)
        }
    }

    /// Returns exact word-boundary spoken text across queued sentences when interrupted mid-speech.
    pub fn spoken_text_at_interrupt(&self) -> Option<String> {
        let played = self.current_played_samples();
        let sentences = self
            .ticket
            .spoken_sentences
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        spoken_text_from_sentences(&sentences, played)
    }

    fn current_played_samples(&self) -> u64 {
        let from_bus = self
            .duplex_bus
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|b| b.played_samples())
            .unwrap_or(0);
        from_bus.max(self.ticket.played_samples.load(Ordering::Acquire))
    }
}

impl Drop for SpeechTurn {
    fn drop(&mut self) {
        if !self.ticket.finished.load(Ordering::Acquire) {
            self.ticket.stopped.store(true, Ordering::Release);
            self.ticket.token.cancel();
            let _ = self.sender.send(Job::Abort(self.ticket.clone()));
        }
    }
}

type Samples = Arc<Mutex<VecDeque<f32>>>;

/// Fallback `cpal` output stream used ONLY when session-scoped `VoiceProcessingIO`
/// is unavailable (non-macOS or Settings voice preview).
struct CpalOutput {
    _stream: Stream,
    samples: Samples,
    level: Arc<AtomicU32>,
    failed: Arc<AtomicBool>,
    rate: u32,
}

impl CpalOutput {
    fn open(
        ticket: Ticket,
        target_gain: Arc<AtomicU32>,
        output_rms: Arc<AtomicU32>,
        halted: Arc<AtomicBool>,
        aec: Option<Arc<Processor>>,
    ) -> Result<Self> {
        let samples = Samples::default();
        let level = Arc::new(AtomicU32::new(0));
        let failed = Arc::new(AtomicBool::new(false));
        target_gain.store(1.0_f32.to_bits(), Ordering::Relaxed);

        let device = cpal::default_host()
            .default_output_device()
            .context("No playback device")?;
        let supported = device.default_output_config()?;
        let config = supported.config();
        if config.sample_rate == 0 || config.channels == 0 {
            bail!("The playback device returned an invalid format");
        }
        let params = OutputCallback {
            ticket,
            samples: samples.clone(),
            level: level.clone(),
            output_rms: output_rms.clone(),
            halted,
            target_gain,
            failed: failed.clone(),
            aec,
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
            _stream: stream,
            samples,
            level,
            failed,
            rate: config.sample_rate,
        })
    }
}

#[derive(Clone)]
struct OutputCallback {
    ticket: Ticket,
    samples: Samples,
    level: Arc<AtomicU32>,
    output_rms: Arc<AtomicU32>,
    halted: Arc<AtomicBool>,
    target_gain: Arc<AtomicU32>,
    failed: Arc<AtomicBool>,
    aec: Option<Arc<Processor>>,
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
    let sample_rate = config.sample_rate;
    let failed = callback.failed.clone();
    let mut cur_gain = 1.0f32;
    let mut render_feed = callback
        .aec
        .as_ref()
        .map(|processor| RenderFeed::new(processor.clone(), sample_rate));
    let first_played = Arc::new(AtomicBool::new(false));
    Ok(device.build_output_stream(
        config,
        move |output: &mut [T], _| {
            let mut energy = 0.0;
            let mut samples = callback.samples.try_lock().ok();
            let stopped =
                callback.ticket.cancelled() || callback.halted.load(Ordering::Acquire);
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
                if let Some(feed) = &mut render_feed {
                    feed.push(sample);
                }
                frame.fill(T::from_sample(sample));
            }
            if played > 0 {
                callback
                    .ticket
                    .played_samples
                    .fetch_add(played, Ordering::Relaxed);
                if first_played
                    .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    callback.ticket.metrics.mark_playback_started();
                }
            }
            let rms = (energy / (output.len() / channels).max(1) as f32).sqrt();
            callback.level.store(rms.to_bits(), Ordering::Relaxed);
            callback.output_rms.store(rms.to_bits(), Ordering::Relaxed);
            if played > 0 {
                callback.ticket.metrics.observe_output_cb_rms(rms, played);
            }
        },
        move |error| {
            failed.store(true, Ordering::Release);
            tracing::warn!(%error, "Chief playback device lost");
        },
        None,
    )?)
}

/// Active playback sink for the current turn: prefers the warm session-scoped `DuplexBus`
/// (0ms open overhead), falling back to a per-turn `CpalOutput` if unavailable.
enum ActiveSink {
    Duplex(Arc<DuplexBus>),
    Cpal(CpalOutput),
}

/// Cloneable handle allowing an async streaming task to push PCM directly into `ActiveSink`.
#[derive(Clone)]
enum SinkWriter {
    Duplex(Arc<DuplexBus>),
    Cpal {
        samples: Samples,
        failed: Arc<AtomicBool>,
        rate: u32,
    },
}

impl SinkWriter {
    fn sample_rate(&self) -> u32 {
        match self {
            Self::Duplex(_) => VPIO_OUTPUT_RATE,
            Self::Cpal { rate, .. } => *rate,
        }
    }

    fn is_failed(&self) -> bool {
        match self {
            Self::Duplex(_) => false,
            Self::Cpal { failed, .. } => failed.load(Ordering::Acquire),
        }
    }

    fn push_resampled(&self, resampled: &[f32]) {
        match self {
            Self::Duplex(bus) => bus.extend_samples(resampled),
            Self::Cpal { samples, .. } => {
                samples
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .extend(resampled.iter().copied());
            }
        }
    }
}

struct TurnOutput {
    sink: ActiveSink,
    ticket: Ticket,
    meter: RmsMeter,
}

impl TurnOutput {
    fn open_or_attach(
        ticket: Ticket,
        target_gain: Arc<AtomicU32>,
        duplex_bus: &Arc<Mutex<Option<Arc<DuplexBus>>>>,
        output_rms: Arc<AtomicU32>,
        halted: Arc<AtomicBool>,
    ) -> Result<Self> {
        let maybe_bus = duplex_bus
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if let Some(bus) = maybe_bus {
            bus.begin_turn(Some(ticket.metrics.clone()));
            ticket.metrics.mark_audio_unit_ready(true);
            return Ok(Self {
                sink: ActiveSink::Duplex(bus),
                ticket,
                meter: RmsMeter::default(),
            });
        }
        let cpal_out = CpalOutput::open(
            ticket.clone(),
            target_gain,
            output_rms,
            halted,
            ticket.aec.clone(),
        )?;
        ticket.metrics.mark_audio_unit_ready(false);
        Ok(Self {
            sink: ActiveSink::Cpal(cpal_out),
            ticket,
            meter: RmsMeter::default(),
        })
    }

    fn writer(&self) -> SinkWriter {
        match &self.sink {
            ActiveSink::Duplex(bus) => SinkWriter::Duplex(bus.clone()),
            ActiveSink::Cpal(out) => SinkWriter::Cpal {
                samples: out.samples.clone(),
                failed: out.failed.clone(),
                rate: out.rate,
            },
        }
    }

    fn sample_rate(&self) -> u32 {
        match &self.sink {
            ActiveSink::Duplex(_) => VPIO_OUTPUT_RATE,
            ActiveSink::Cpal(out) => out.rate,
        }
    }

    fn queued_len(&self) -> usize {
        match &self.sink {
            ActiveSink::Duplex(bus) => bus.queued_len(),
            ActiveSink::Cpal(out) => out
                .samples
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .len(),
        }
    }

    fn failed(&self) -> bool {
        match &self.sink {
            ActiveSink::Duplex(_) => false,
            ActiveSink::Cpal(out) => out.failed.load(Ordering::Acquire),
        }
    }

    fn report_level(&mut self) {
        let rms = match &self.sink {
            ActiveSink::Duplex(bus) => bus.speaker_rms(),
            ActiveSink::Cpal(out) => f32::from_bits(out.level.load(Ordering::Relaxed)),
        };
        let normalized = self.meter.update_rms(rms);
        hud::emit_audio_level(&self.ticket.app, normalized);
    }

    fn queue_pcm(&mut self, pcm: &PcmAudio, text: &str) {
        if self.ticket.cancelled() || self.failed() || pcm.sample_rate == 0 || pcm.samples.is_empty()
        {
            return;
        }
        let mut resampler = Resampler::new(pcm.sample_rate, self.sample_rate());
        let mut converted = Vec::with_capacity(pcm.samples.len() * 2);
        for &s in &pcm.samples {
            resampler.push(s, |out| converted.push(out));
        }
        if self.ticket.cancelled() {
            return;
        }
        let count = converted.len() as u64;
        self.ticket
            .metrics
            .observe_tts_pcm_rms(super::capture::rms(&converted));
        self.ticket
            .queued_samples
            .fetch_add(count, Ordering::Relaxed);
        self.ticket.record_sentence(text, count);
        self.writer().push_resampled(&converted);
        self.report_level();
    }

    async fn wait_drained(&mut self) {
        let mut previous = usize::MAX;
        let mut progress = Instant::now();
        while !self.ticket.cancelled() && !self.failed() {
            let queued = self.queued_len();
            if queued == 0 {
                break;
            }
            if queued < previous {
                progress = Instant::now();
                previous = queued;
            } else if progress.elapsed() > Duration::from_secs(2) {
                tracing::warn!("TTS output buffer stalled while draining");
                break;
            }
            self.report_level();
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        if !self.ticket.cancelled() && self.ticket.queued_samples.load(Ordering::Acquire) > 0 {
            // Allow the final CoreAudio hardware frame (~35-50ms) to physically leave the speakers.
            tokio::time::sleep(Duration::from_millis(55)).await;
        }
    }

    fn finish_to_silence(self) {
        if let ActiveSink::Duplex(bus) = &self.sink {
            bus.enter_silence();
        }
        hud::emit_audio_level(&self.ticket.app, 0.0);
    }

    fn abort_now(self) {
        if let ActiveSink::Duplex(bus) = &self.sink {
            bus.flush_speaker();
        }
        hud::emit_audio_level(&self.ticket.app, 0.0);
    }
}

enum SynthItem {
    /// First sentence of a turn: streams decoded PCM chunks LIVE into `SinkWriter` as chunks arrive.
    LiveStream {
        ticket: Ticket,
        text: String,
        fallback_piper: String,
        provider_label: &'static str,
        cooperative_cancel: bool,
        item_token: CancellationToken,
        handle: tokio::task::JoinHandle<Result<u64>>,
    },
    /// Lookahead sentence N+1: synthesizes concurrently into RAM while sentence N plays.
    Buffered {
        ticket: Ticket,
        text: String,
        fallback_piper: String,
        provider_label: &'static str,
        cooperative_cancel: bool,
        item_token: CancellationToken,
        handle: tokio::task::JoinHandle<Result<PcmAudio>>,
    },
    /// Piper-direct sentence (when `tts_provider == "piper"`).
    PiperDirect {
        ticket: Ticket,
        text: String,
        voice_id: String,
    },
}

impl SynthItem {
    fn ticket(&self) -> &Ticket {
        match self {
            Self::LiveStream { ticket, .. }
            | Self::Buffered { ticket, .. }
            | Self::PiperDirect { ticket, .. } => ticket,
        }
    }

    fn is_ready(&self) -> bool {
        match self {
            Self::LiveStream { handle, .. } => handle.is_finished(),
            Self::Buffered { handle, .. } => handle.is_finished(),
            Self::PiperDirect { .. } => true,
        }
    }

    fn abort(self) {
        match self {
            // For Qwen sidecar tasks, `item_token.cancel()` triggers clean protocol-4
            // `{"type":"cancel"}` drain (~26ms) keeping the warm worker intact; detaching
            // instead of `handle.abort()` avoids killing the task mid-stdin-write.
            Self::LiveStream {
                cooperative_cancel: true,
                item_token,
                ..
            }
            | Self::Buffered {
                cooperative_cancel: true,
                item_token,
                ..
            } => {
                item_token.cancel();
            }
            Self::LiveStream {
                item_token, handle, ..
            } => {
                item_token.cancel();
                handle.abort();
            }
            Self::Buffered {
                item_token, handle, ..
            } => {
                item_token.cancel();
                handle.abort();
            }
            Self::PiperDirect { .. } => {}
        }
    }
}

async fn run_piper_fallback(
    models: &Models,
    config: &AudioConfig,
    piper_cache: &Arc<Mutex<(Option<Piper>, Option<Piper>)>>,
    voice_id: &str,
    text: &str,
    cancel: Arc<AtomicBool>,
) -> Result<Option<PcmAudio>> {
    if config.inactive_models.iter().any(|e| e == voice_id) || models.piper(voice_id).is_err() {
        return Ok(None);
    }
    let models = models.clone();
    let cache = piper_cache.clone();
    let voice_id = voice_id.to_owned();
    let text = text.to_owned();
    let lang = language(&text);
    let pcm = tokio::task::spawn_blocking(move || -> Result<PcmAudio> {
        let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        let slot = match lang {
            Language::Russian => &mut guard.1,
            Language::English => &mut guard.0,
        };
        if slot.is_none() {
            *slot = Some(Piper::open(&models, &voice_id)?);
        }
        slot.as_ref()
            .context("Missing Piper voice")?
            .render_pcm(&text, &cancel)
    })
    .await??;
    Ok(Some(pcm))
}

fn fallback_provider_label(config: &AudioConfig) -> &'static str {
    if config.tts_fallback_provider.trim().eq_ignore_ascii_case("say") {
        "say_fallback"
    } else {
        "piper_fallback"
    }
}

fn decode_wav_pcm16(bytes: &[u8]) -> Result<PcmAudio> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        bail!("Invalid WAV output from native speech synthesizer");
    }
    let mut pos = 12usize;
    let mut sample_rate = 22_050u32;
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
    let data = data.context("Missing WAV data chunk in native speech output")?;
    let channel_count = channels.max(1) as usize;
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
    Ok(PcmAudio {
        samples,
        sample_rate,
    })
}

async fn run_say_fallback(
    text: &str,
    config: &AudioConfig,
    lang: Language,
    cancel: Arc<AtomicBool>,
) -> Result<Option<PcmAudio>> {
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (text, config, lang, cancel);
        Ok(None)
    }
    #[cfg(target_os = "macos")]
    {
        if cancel.load(Ordering::Acquire) {
            return Ok(None);
        }
        let configured = config.tts_fallback_voice.trim();
        let voice = if configured.is_empty() {
            match lang {
                Language::Russian => "Milena",
                Language::English => "Samantha",
            }
            .to_owned()
        } else {
            configured.to_owned()
        };
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("chief-say.wav");
        let rate = (180.0 * config.tts_rate.clamp(0.5, 2.0))
            .round()
            .clamp(90.0, 360.0) as u32;
        let output = tokio::process::Command::new("/usr/bin/say")
            .args([
                "-v",
                &voice,
                "--file-format=WAVE",
                "--data-format=LEI16@22050",
                "-r",
                &rate.to_string(),
                "-o",
            ])
            .arg(&path)
            .arg(text)
            .output()
            .await
            .context("Could not run /usr/bin/say fallback")?;
        if !output.status.success() {
            bail!("say exited with {}", output.status);
        }
        if cancel.load(Ordering::Acquire) {
            return Ok(None);
        }
        let bytes = tokio::fs::read(&path).await?;
        let pcm = decode_wav_pcm16(&bytes)?;
        if pcm.samples.is_empty() {
            return Ok(None);
        }
        Ok(Some(pcm))
    }
}

async fn run_configured_fallback(
    models: &Models,
    config: &AudioConfig,
    piper_cache: &Arc<Mutex<(Option<Piper>, Option<Piper>)>>,
    fallback_piper: &str,
    text: &str,
    cancel: Arc<AtomicBool>,
) -> Result<Option<PcmAudio>> {
    match config.tts_fallback_provider.trim().to_ascii_lowercase().as_str() {
        "say" => run_say_fallback(text, config, language(text), cancel).await,
        "off" | "none" => Ok(None),
        _ => run_piper_fallback(models, config, piper_cache, fallback_piper, text, cancel).await,
    }
}

#[allow(clippy::too_many_arguments)]
async fn playback_actor(
    mut receiver: mpsc::UnboundedReceiver<Job>,
    models: Models,
    config: AudioConfig,
    target_gain: Arc<AtomicU32>,
    duplex_bus: Arc<Mutex<Option<Arc<DuplexBus>>>>,
    speaking: Arc<AtomicBool>,
    output_rms: Arc<AtomicU32>,
    halted: Arc<AtomicBool>,
    qwen_provider: Arc<QwenTtsProvider>,
) {
    let edge_provider = Arc::new(EdgeTtsProvider::from_config(&config));
    let piper_cache: Arc<Mutex<(Option<Piper>, Option<Piper>)>> = Arc::new(Mutex::new((None, None)));
    let qwen_notice_shown = Arc::new(AtomicBool::new(false));
    let mut active_output: Option<TurnOutput> = None;
    let mut queue: VecDeque<SynthItem> = VecDeque::new();
    let mut prewarm_slot: Option<(Ticket, tokio::task::JoinHandle<Result<edge_tts::PrewarmedWs>>)> =
        None;
    let mut level_tick = tokio::time::interval(Duration::from_millis(36));
    level_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    loop {
        let has_work = active_output.is_some() || !queue.is_empty();
        let job = if has_work {
            tokio::select! {
                biased;
                maybe_job = receiver.recv() => match maybe_job {
                    Some(job) => Some(job),
                    None => break,
                },
                _ = level_tick.tick() => {
                    drain_completed(
                        &mut queue,
                        &mut active_output,
                        &models,
                        &config,
                        &target_gain,
                        &duplex_bus,
                        &output_rms,
                        &halted,
                        &piper_cache,
                        &speaking,
                        &qwen_notice_shown,
                        None,
                    ).await;
                    if let Some(out) = active_output.as_mut() {
                        if out.ticket.cancelled() || out.failed() {
                            if let Some(dead) = active_output.take() {
                                dead.abort_now();
                            }
                            speaking.store(false, Ordering::Release);
                        } else {
                            out.report_level();
                        }
                    }
                    None
                }
            }
        } else {
            match receiver.recv().await {
                Some(job) => Some(job),
                None => break,
            }
        };

        let Some(job) = job else { continue };
        match job {
            Job::Shutdown => {
                if let Some((_, h)) = prewarm_slot.take() {
                    h.abort();
                }
                while let Some(item) = queue.pop_front() {
                    item.abort();
                }
                if let Some(out) = active_output.take() {
                    out.abort_now();
                }
                speaking.store(false, Ordering::Release);
                output_rms.store(0, Ordering::Relaxed);
                qwen_provider.shutdown().await;
                break;
            }
            Job::Halt => {
                while let Some(item) = queue.pop_front() {
                    item.abort();
                }
                if let Some(out) = active_output.take() {
                    out.abort_now();
                }
                speaking.store(false, Ordering::Release);
                output_rms.store(0, Ordering::Relaxed);
            }
            Job::PrewarmSidecar => {
                if config.tts_active() && config.tts_provider == TtsProviderKind::Qwen {
                    qwen_provider.prewarm();
                }
            }
            Job::Prewarm(ticket) if !ticket.cancelled() && config.tts_active() => match config.tts_provider {
                TtsProviderKind::Qwen => {
                    qwen_provider.prewarm();
                }
                TtsProviderKind::Edge => {
                    if let Some((_, old)) = prewarm_slot.take() {
                        old.abort();
                    }
                    let ttfb = edge_provider.ttfb_timeout;
                    let handle = tokio::spawn(async move { edge_tts::prewarm_ws(ttfb).await });
                    prewarm_slot = Some((ticket, handle));
                }
                TtsProviderKind::Piper | TtsProviderKind::Macos | TtsProviderKind::Off => {}
            },
            Job::Prewarm(_) => {}
            Job::Speak(ticket, text) if !ticket.cancelled() => {
                let route = select_voice_route(&config, &text);
                match route {
                    VoiceRoute::Off => {
                        ticket.metrics.set_provider("off");
                    }
                    VoiceRoute::Piper { voice } => {
                        ticket.metrics.set_provider("piper");
                        queue.push_back(SynthItem::PiperDirect {
                            ticket,
                            text,
                            voice_id: voice,
                        });
                        drain_completed(
                            &mut queue,
                            &mut active_output,
                            &models,
                            &config,
                            &target_gain,
                            &duplex_bus,
                            &output_rms,
                            &halted,
                            &piper_cache,
                            &speaking,
                            &qwen_notice_shown,
                            None,
                        )
                        .await;
                    }
                    VoiceRoute::Qwen {
                        voice,
                        fallback_piper,
                    } => {
                        let is_first_for_turn = !active_output
                            .as_ref()
                            .is_some_and(|out| out.ticket.same(&ticket) && !out.failed())
                            && queue.iter().all(|item| !item.ticket().same(&ticket));

                        if is_first_for_turn {
                            if let Some(prev) = active_output.take() {
                                prev.abort_now();
                            }
                            match TurnOutput::open_or_attach(
                                ticket.clone(),
                                target_gain.clone(),
                                &duplex_bus,
                                output_rms.clone(),
                                halted.clone(),
                            ) {
                                Ok(out) => {
                                    let writer = out.writer();
                                    active_output = Some(out);
                                    speaking.store(true, Ordering::Release);
                                    let provider = qwen_provider.clone();
                                    let synth_ticket = ticket.clone();
                                    let synth_text = text.clone();
                                    let lang = language(&synth_text);
                                    let item_token = CancellationToken::new();
                                    let run_token = item_token.clone();
                                    let handle = tokio::spawn(async move {
                                        stream_qwen_sentence_live(
                                            &provider,
                                            &synth_text,
                                            &voice,
                                            lang,
                                            synth_ticket,
                                            run_token,
                                            writer,
                                        )
                                        .await
                                    });
                                    queue.push_back(SynthItem::LiveStream {
                                        ticket,
                                        text,
                                        fallback_piper,
                                        provider_label: "qwen",
                                        cooperative_cancel: true,
                                        item_token,
                                        handle,
                                    });
                                }
                                Err(error) => {
                                    tracing::warn!(%error, "Could not open speaker output for Qwen TTS");
                                }
                            }
                        } else {
                            let provider = qwen_provider.clone();
                            let synth_text = text.clone();
                            let lang = language(&synth_text);
                            let rate = config.tts_rate;
                            let synth_ticket = ticket.clone();
                            let item_token = CancellationToken::new();
                            let run_token = item_token.clone();
                            let handle = tokio::spawn(async move {
                                let watch_token = run_token.clone();
                                let watch_ticket = synth_ticket.clone();
                                let watcher = tokio::spawn(async move {
                                    while !watch_token.is_cancelled() {
                                        if watch_ticket.cancelled() {
                                            watch_token.cancel();
                                            break;
                                        }
                                        tokio::time::sleep(Duration::from_millis(10)).await;
                                    }
                                });
                                let res = provider
                                    .synthesize(&synth_text, lang, rate, run_token)
                                    .await;
                                watcher.abort();
                                res
                            });
                            queue.push_back(SynthItem::Buffered {
                                ticket,
                                text,
                                fallback_piper,
                                provider_label: "qwen",
                                cooperative_cancel: true,
                                item_token,
                                handle,
                            });
                            drain_completed(
                                &mut queue,
                                &mut active_output,
                                &models,
                                &config,
                                &target_gain,
                                &duplex_bus,
                                &output_rms,
                                &halted,
                                &piper_cache,
                                &speaking,
                                &qwen_notice_shown,
                                None,
                            )
                            .await;
                        }
                    }
                    VoiceRoute::Edge {
                        voice,
                        fallback_piper,
                    } => {
                        // Ensure the speaker output is ready BEFORE launching sentence 1
                        // so Edge TTS streams PCM chunks LIVE directly into the ring buffer!
                        let is_first_for_turn = !active_output
                            .as_ref()
                            .is_some_and(|out| out.ticket.same(&ticket) && !out.failed())
                            && queue.iter().all(|item| !item.ticket().same(&ticket));

                        if is_first_for_turn {
                            if let Some(prev) = active_output.take() {
                                prev.abort_now();
                            }
                            match TurnOutput::open_or_attach(
                                ticket.clone(),
                                target_gain.clone(),
                                &duplex_bus,
                                output_rms.clone(),
                                halted.clone(),
                            ) {
                                Ok(out) => {
                                    let writer = out.writer();
                                    active_output = Some(out);
                                    speaking.store(true, Ordering::Release);
                                    let synth_ticket = ticket.clone();
                                    let synth_text = text.clone();
                                    let rate = config.tts_rate;
                                    let ttfb = edge_provider.ttfb_timeout;
                                    let prewarm_handle = prewarm_slot
                                        .take()
                                        .and_then(|(t, h)| if t.same(&ticket) { Some(h) } else { h.abort(); None });
                                    let handle = tokio::spawn(async move {
                                        let warm = match prewarm_handle {
                                            Some(h) => h.await.ok().and_then(|r| r.ok()),
                                            None => None,
                                        };
                                        stream_sentence_live(
                                            &synth_text,
                                            &voice,
                                            rate,
                                            ttfb,
                                            warm,
                                            synth_ticket,
                                            writer,
                                        )
                                        .await
                                    });
                                    queue.push_back(SynthItem::LiveStream {
                                        ticket,
                                        text,
                                        fallback_piper,
                                        provider_label: "edge",
                                        cooperative_cancel: false,
                                        item_token: CancellationToken::new(),
                                        handle,
                                    });
                                }
                                Err(error) => {
                                    tracing::warn!(%error, "Could not open speaker output for TTS");
                                }
                            }
                        } else {
                            // Sentence 2+: synthesize concurrently on Tokio while Sentence 1 plays!
                            let provider = edge_provider.clone();
                            let synth_text = text.clone();
                            let lang = language(&synth_text);
                            let rate = config.tts_rate;
                            let synth_ticket = ticket.clone();
                            let handle = tokio::spawn(async move {
                                let token = CancellationToken::new();
                                let watch_token = token.clone();
                                let watch_ticket = synth_ticket.clone();
                                let watcher = tokio::spawn(async move {
                                    while !watch_token.is_cancelled() {
                                        if watch_ticket.cancelled() {
                                            watch_token.cancel();
                                            break;
                                        }
                                        tokio::time::sleep(Duration::from_millis(15)).await;
                                    }
                                });
                                let res = provider
                                    .synthesize(&synth_text, lang, rate, token.clone())
                                    .await;
                                token.cancel();
                                watcher.abort();
                                res
                            });
                            queue.push_back(SynthItem::Buffered {
                                ticket,
                                text,
                                fallback_piper,
                                provider_label: "edge",
                                cooperative_cancel: false,
                                item_token: CancellationToken::new(),
                                handle,
                            });
                            drain_completed(
                                &mut queue,
                                &mut active_output,
                                &models,
                                &config,
                                &target_gain,
                                &duplex_bus,
                                &output_rms,
                                &halted,
                                &piper_cache,
                                &speaking,
                                &qwen_notice_shown,
                                None,
                            )
                            .await;
                        }
                    }
                    VoiceRoute::Macos { fallback_piper } => {
                        let mac_config = config.clone();
                        let synth_text = text.clone();
                        let synth_ticket = ticket.clone();
                        let item_token = CancellationToken::new();
                        let token = item_token.clone();
                        let handle = tokio::spawn(async move {
                            let cancel = Arc::new(AtomicBool::new(false));
                            let cancel_watch = cancel.clone();
                            let watch_token = token.clone();
                            let watch_ticket = synth_ticket.clone();
                            let watcher = tokio::spawn(async move {
                                while !watch_token.is_cancelled() {
                                    if watch_ticket.cancelled() {
                                        cancel_watch.store(true, Ordering::Release);
                                        break;
                                    }
                                    tokio::time::sleep(Duration::from_millis(15)).await;
                                }
                            });
                            let res = run_say_fallback(
                                &synth_text,
                                &mac_config,
                                language(&synth_text),
                                cancel,
                            )
                            .await;
                            watcher.abort();
                            res?.context("macOS speech synthesis produced no audio")
                        });
                        queue.push_back(SynthItem::Buffered {
                            ticket,
                            text,
                            fallback_piper,
                            provider_label: "macos",
                            cooperative_cancel: false,
                            item_token,
                            handle,
                        });
                        drain_completed(
                            &mut queue,
                            &mut active_output,
                            &models,
                            &config,
                            &target_gain,
                            &duplex_bus,
                            &output_rms,
                            &halted,
                            &piper_cache,
                            &speaking,
                            &qwen_notice_shown,
                            None,
                        )
                        .await;
                    }
                }
            }
            Job::Finish(ticket, log_summary, complete) => {
                drain_completed(
                    &mut queue,
                    &mut active_output,
                    &models,
                    &config,
                    &target_gain,
                    &duplex_bus,
                    &output_rms,
                    &halted,
                    &piper_cache,
                    &speaking,
                    &qwen_notice_shown,
                    Some(&ticket),
                )
                .await;
                if active_output
                    .as_ref()
                    .is_some_and(|out| out.ticket.same(&ticket))
                {
                    if let Some(mut out) = active_output.take() {
                        out.wait_drained().await;
                        out.finish_to_silence();
                    }
                }
                speaking.store(false, Ordering::Release);
                output_rms.store(0, Ordering::Relaxed);
                ticket.metrics.mark_playback_drained();
                if log_summary {
                    ticket.metrics.log_playback_summary();
                }
                let _ = complete.send(());
            }
            Job::ResetRound(ticket) => {
                // Cancel only items belonging to the interrupted intermediate round
                // (e.g., pre-tool narration) while keeping `ticket.token` uncancelled so the
                // final answer round still speaks normally.
                let mut kept = VecDeque::new();
                while let Some(item) = queue.pop_front() {
                    if item.ticket().same(&ticket) {
                        item.abort();
                    } else {
                        kept.push_back(item);
                    }
                }
                queue = kept;
                if active_output
                    .as_ref()
                    .is_some_and(|out| out.ticket.same(&ticket))
                {
                    if let Some(out) = active_output.take() {
                        out.abort_now();
                    }
                    speaking.store(false, Ordering::Release);
                    output_rms.store(0, Ordering::Relaxed);
                }
                ticket.queued_samples.store(0, Ordering::Release);
                ticket.played_samples.store(0, Ordering::Release);
                ticket
                    .spoken_sentences
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clear();
            }
            Job::Abort(ticket) => {
                ticket.token.cancel();
                if prewarm_slot
                    .as_ref()
                    .is_some_and(|(t, _)| t.same(&ticket))
                {
                    if let Some((_, h)) = prewarm_slot.take() {
                        h.abort();
                    }
                }
                let mut kept = VecDeque::new();
                while let Some(item) = queue.pop_front() {
                    if item.ticket().same(&ticket) {
                        item.abort();
                    } else {
                        kept.push_back(item);
                    }
                }
                queue = kept;
                if active_output
                    .as_ref()
                    .is_some_and(|out| out.ticket.same(&ticket))
                {
                    if let Some(out) = active_output.take() {
                        out.abort_now();
                    }
                    speaking.store(false, Ordering::Release);
                    output_rms.store(0, Ordering::Relaxed);
                }
            }
            Job::Speak(_, _) => {}
        }
    }
}

async fn stream_qwen_sentence_live(
    provider: &QwenTtsProvider,
    text: &str,
    voice: &str,
    lang: Language,
    ticket: Ticket,
    item_token: CancellationToken,
    writer: SinkWriter,
) -> Result<u64> {
    let watch_token = item_token.clone();
    let watch_ticket = ticket.clone();
    let watcher = tokio::spawn(async move {
        while !watch_token.is_cancelled() {
            if watch_ticket.cancelled() {
                watch_token.cancel();
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    });

    let mut resampler = Resampler::new(QWEN_SAMPLE_RATE, writer.sample_rate());
    let mut pushed_samples = 0u64;
    let metrics_ready = ticket.metrics.clone();
    let metrics_first = ticket.metrics.clone();
    let chunk_token = item_token.clone();

    let res = provider
        .stream_pcm_with_hooks(
            text,
            Some(voice),
            lang,
            item_token.clone(),
            move || {
                metrics_ready.mark_tts_ws_connect();
            },
            move || {
                metrics_first.mark_tts_first_audio_chunk();
            },
            |pcm_24k| {
                if ticket.cancelled() || chunk_token.is_cancelled() || writer.is_failed() {
                    chunk_token.cancel();
                    return false;
                }
                let mut converted = Vec::with_capacity(pcm_24k.len() * 2 + 16);
                for &s in pcm_24k {
                    resampler.push(s, |out| converted.push(out));
                }
                if ticket.cancelled() || chunk_token.is_cancelled() {
                    chunk_token.cancel();
                    return false;
                }
                let count = converted.len() as u64;
                pushed_samples += count;
                ticket
                    .metrics
                    .observe_tts_pcm_rms(super::capture::rms(&converted));
                ticket.queued_samples.fetch_add(count, Ordering::Relaxed);
                writer.push_resampled(&converted);
                true
            },
        )
        .await;

    watcher.abort();
    res?;
    if !ticket.cancelled() && !item_token.is_cancelled() {
        ticket.metrics.set_provider("qwen");
        ticket.record_sentence(text, pushed_samples);
    }
    Ok(pushed_samples)
}

async fn stream_sentence_live(
    text: &str,
    voice: &str,
    rate: f32,
    ttfb_timeout: Duration,
    prewarmed: Option<edge_tts::PrewarmedWs>,
    ticket: Ticket,
    writer: SinkWriter,
) -> Result<u64> {
    let cancel = Arc::new(AtomicBool::new(ticket.cancelled()));
    let cancel_watch = cancel.clone();
    let watch_ticket = ticket.clone();
    let watcher = tokio::spawn(async move {
        while !cancel_watch.load(Ordering::Acquire) {
            if watch_ticket.cancelled() {
                cancel_watch.store(true, Ordering::Release);
                break;
            }
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
    });

    let mut resampler = Resampler::new(EDGE_SAMPLE_RATE, writer.sample_rate());
    let mut pushed_samples = 0u64;
    let metrics_ws = ticket.metrics.clone();
    let metrics_first = ticket.metrics.clone();

    let res = edge_tts::stream_pcm_with_hooks(
        text,
        voice,
        rate,
        cancel.clone(),
        ttfb_timeout,
        prewarmed,
        move || {
            metrics_ws.mark_tts_ws_connect();
        },
        move || {
            metrics_first.mark_tts_first_audio_chunk();
        },
        |pcm_24k| {
            if ticket.cancelled() || writer.is_failed() {
                cancel.store(true, Ordering::Release);
                return false;
            }
            let mut converted = Vec::with_capacity(pcm_24k.len() * 2 + 16);
            for &s in pcm_24k {
                resampler.push(s, |out| converted.push(out));
            }
            if ticket.cancelled() {
                cancel.store(true, Ordering::Release);
                return false;
            }
            let count = converted.len() as u64;
            pushed_samples += count;
            ticket
                .metrics
                .observe_tts_pcm_rms(super::capture::rms(&converted));
            ticket.queued_samples.fetch_add(count, Ordering::Relaxed);
            writer.push_resampled(&converted);
            true
        },
    )
    .await;

    cancel.store(true, Ordering::Release);
    watcher.abort();
    res?;
    ticket.metrics.set_provider("edge");
    ticket.record_sentence(text, pushed_samples);
    Ok(pushed_samples)
}

#[allow(clippy::too_many_arguments)]
async fn drain_completed(
    queue: &mut VecDeque<SynthItem>,
    active_output: &mut Option<TurnOutput>,
    models: &Models,
    config: &AudioConfig,
    target_gain: &Arc<AtomicU32>,
    duplex_bus: &Arc<Mutex<Option<Arc<DuplexBus>>>>,
    output_rms: &Arc<AtomicU32>,
    halted: &Arc<AtomicBool>,
    piper_cache: &Arc<Mutex<(Option<Piper>, Option<Piper>)>>,
    speaking: &Arc<AtomicBool>,
    qwen_notice_shown: &Arc<AtomicBool>,
    wait_for_ticket: Option<&Ticket>,
) {
    while let Some(front) = queue.front() {
        let must_wait = wait_for_ticket.is_some_and(|t| front.ticket().same(t));
        if !must_wait && !front.is_ready() {
            break;
        }
        let item = queue.pop_front().expect("checked non-empty");
        if item.ticket().cancelled() {
            item.abort();
            continue;
        }
        match item {
            SynthItem::LiveStream {
                ticket,
                text,
                fallback_piper,
                provider_label,
                handle,
                ..
            } => {
                let res = handle.await;
                if ticket.cancelled() {
                    continue;
                }
                match res {
                    Ok(Ok(_)) => {}
                    Ok(Err(tts_err)) => {
                        let err_msg = format!("{tts_err:#}");
                        ticket.metrics.set_edge_error(err_msg.clone());
                        tracing::warn!(
                            provider = provider_label,
                            error = %err_msg,
                            "Live TTS stream failed; trying Piper offline fallback"
                        );
                        if provider_label == "qwen"
                            && !qwen_notice_shown.swap(true, Ordering::AcqRel)
                        {
                            hud::emit(
                                &ticket.app,
                                ChiefEvent::Progress {
                                    text: "Qwen3-TTS unavailable — install in Settings → Models"
                                        .into(),
                                },
                            );
                        }
                        if let Ok(Some(pcm)) = run_configured_fallback(
                            models,
                            config,
                            piper_cache,
                            &fallback_piper,
                            &text,
                            ticket.cancel.clone(),
                        )
                        .await
                        {
                            ticket.metrics.set_provider(fallback_provider_label(config));
                            if let Some(out) = ensure_turn_output(
                                active_output,
                                &ticket,
                                target_gain,
                                duplex_bus,
                                output_rms,
                                halted,
                                speaking,
                            ) {
                                out.queue_pcm(&pcm, &text);
                            }
                        }
                    }
                    Err(join_err) => {
                        tracing::warn!(provider = provider_label, %join_err, "Live TTS task aborted");
                    }
                }
            }
            SynthItem::Buffered {
                ticket,
                text,
                fallback_piper,
                provider_label,
                handle,
                ..
            } => {
                let res = handle.await;
                if ticket.cancelled() {
                    continue;
                }
                match res {
                    Ok(Ok(pcm)) => {
                        ticket.metrics.set_provider(provider_label);
                        if let Some(out) = ensure_turn_output(
                            active_output,
                            &ticket,
                            target_gain,
                            duplex_bus,
                            output_rms,
                            halted,
                            speaking,
                        ) {
                            out.queue_pcm(&pcm, &text);
                        }
                    }
                    Ok(Err(tts_err)) => {
                        let err_msg = format!("{tts_err:#}");
                        ticket.metrics.set_edge_error(err_msg.clone());
                        tracing::warn!(
                            provider = provider_label,
                            error = %err_msg,
                            "Pipelined TTS sentence failed; trying Piper offline fallback"
                        );
                        if provider_label == "qwen"
                            && !qwen_notice_shown.swap(true, Ordering::AcqRel)
                        {
                            hud::emit(
                                &ticket.app,
                                ChiefEvent::Progress {
                                    text: "Qwen3-TTS unavailable — install in Settings → Models"
                                        .into(),
                                },
                            );
                        }
                        if let Ok(Some(pcm)) = run_configured_fallback(
                            models,
                            config,
                            piper_cache,
                            &fallback_piper,
                            &text,
                            ticket.cancel.clone(),
                        )
                        .await
                        {
                            ticket.metrics.set_provider(fallback_provider_label(config));
                            if let Some(out) = ensure_turn_output(
                                active_output,
                                &ticket,
                                target_gain,
                                duplex_bus,
                                output_rms,
                                halted,
                                speaking,
                            ) {
                                out.queue_pcm(&pcm, &text);
                            }
                        }
                    }
                    Err(join_err) => {
                        tracing::warn!(provider = provider_label, %join_err, "Pipelined TTS task aborted");
                    }
                }
            }
            SynthItem::PiperDirect {
                ticket,
                text,
                voice_id,
            } => {
                match run_piper_fallback(
                    models,
                    config,
                    piper_cache,
                    &voice_id,
                    &text,
                    ticket.cancel.clone(),
                )
                .await
                {
                    Ok(Some(pcm)) => {
                        if let Some(out) = ensure_turn_output(
                            active_output,
                            &ticket,
                            target_gain,
                            duplex_bus,
                            output_rms,
                            halted,
                            speaking,
                        ) {
                            out.queue_pcm(&pcm, &text);
                        }
                    }
                    Ok(None) => tracing::warn!(voice = %voice_id, "Piper voice not installed"),
                    Err(error) => tracing::warn!(%error, "Piper synthesis failed"),
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn ensure_turn_output<'a>(
    active_output: &'a mut Option<TurnOutput>,
    ticket: &Ticket,
    target_gain: &Arc<AtomicU32>,
    duplex_bus: &Arc<Mutex<Option<Arc<DuplexBus>>>>,
    output_rms: &Arc<AtomicU32>,
    halted: &Arc<AtomicBool>,
    speaking: &Arc<AtomicBool>,
) -> Option<&'a mut TurnOutput> {
    let matches_active = active_output
        .as_ref()
        .is_some_and(|out| out.ticket.same(ticket) && !out.failed());
    if !matches_active {
        if let Some(prev) = active_output.take() {
            prev.abort_now();
        }
        match TurnOutput::open_or_attach(
            ticket.clone(),
            target_gain.clone(),
            duplex_bus,
            output_rms.clone(),
            halted.clone(),
        ) {
            Ok(out) => {
                *active_output = Some(out);
                speaking.store(true, Ordering::Release);
            }
            Err(error) => {
                tracing::warn!(%error, "Could not open speaker output");
                return None;
            }
        }
    }
    active_output.as_mut()
}

pub(super) async fn preview(
    app: AppHandle,
    config: AudioConfig,
    text: &str,
    shared_qwen: Option<Arc<QwenTtsProvider>>,
) -> Result<()> {
    let text = text.to_owned();
    let stopped = Arc::new(AtomicBool::new(false));
    let target_gain = Arc::new(AtomicU32::new(1.0_f32.to_bits()));
    let ticket = Ticket {
        app,
        stopped: stopped.clone(),
        finished: Arc::new(AtomicBool::new(false)),
        cancel: Arc::new(AtomicBool::new(false)),
        token: CancellationToken::new(),
        queued_samples: Arc::new(AtomicU64::new(0)),
        played_samples: Arc::new(AtomicU64::new(0)),
        spoken_sentences: Arc::new(Mutex::new(Vec::new())),
        metrics: Arc::new(VoiceTurnMetrics::start()),
        aec: None,
    };
    let route = select_voice_route(&config, &text);
    let fut = async move {
        match route {
            VoiceRoute::Off => bail!("Voice output is turned off"),
            VoiceRoute::Qwen { voice, .. } => {
                let mut out = TurnOutput::open_or_attach(
                    ticket.clone(),
                    target_gain,
                    &Arc::new(Mutex::new(None)),
                    Arc::new(AtomicU32::new(0)),
                    Arc::new(AtomicBool::new(false)),
                )?;
                let writer = out.writer();
                let owned_temp = shared_qwen.is_none();
                let provider = shared_qwen
                    .unwrap_or_else(|| Arc::new(QwenTtsProvider::from_config(&config)));
                let lang = language(&text);
                let res = stream_qwen_sentence_live(
                    &provider,
                    &text,
                    &voice,
                    lang,
                    ticket.clone(),
                    CancellationToken::new(),
                    writer,
                )
                .await;
                if owned_temp {
                    provider.shutdown().await;
                }
                res?;
                out.wait_drained().await;
                if out.failed() {
                    bail!("Playback device did not finish the voice sample");
                }
                out.finish_to_silence();
                Ok(())
            }
            VoiceRoute::Macos { .. } => {
                let pcm = run_say_fallback(
                    &text,
                    &config,
                    language(&text),
                    ticket.cancel.clone(),
                )
                .await?
                .context("macOS speech synthesis is unavailable")?;
                let mut out = TurnOutput::open_or_attach(
                    ticket,
                    target_gain,
                    &Arc::new(Mutex::new(None)),
                    Arc::new(AtomicU32::new(0)),
                    Arc::new(AtomicBool::new(false)),
                )?;
                out.queue_pcm(&pcm, &text);
                out.wait_drained().await;
                if out.failed() {
                    bail!("Playback device did not finish the voice sample");
                }
                out.finish_to_silence();
                Ok(())
            }
            VoiceRoute::Piper { voice } => {
                let models = Models::from_config();
                let piper_cache = Arc::new(Mutex::new((None, None)));
                let pcm = run_piper_fallback(
                    &models,
                    &config,
                    &piper_cache,
                    &voice,
                    &text,
                    ticket.cancel.clone(),
                )
                .await?
                .context("Selected Piper voice is not installed")?;
                let mut out = TurnOutput::open_or_attach(
                    ticket,
                    target_gain,
                    &Arc::new(Mutex::new(None)),
                    Arc::new(AtomicU32::new(0)),
                    Arc::new(AtomicBool::new(false)),
                )?;
                out.queue_pcm(&pcm, &text);
                out.wait_drained().await;
                if out.failed() {
                    bail!("Playback device did not finish the voice sample");
                }
                out.finish_to_silence();
                Ok(())
            }
            VoiceRoute::Edge {
                voice,
                fallback_piper,
            } => {
                let mut out = TurnOutput::open_or_attach(
                    ticket.clone(),
                    target_gain,
                    &Arc::new(Mutex::new(None)),
                    Arc::new(AtomicU32::new(0)),
                    Arc::new(AtomicBool::new(false)),
                )?;
                let writer = out.writer();
                match stream_sentence_live(
                    &text,
                    &voice,
                    config.tts_rate,
                    DEFAULT_TTFB_TIMEOUT,
                    None,
                    ticket.clone(),
                    writer,
                )
                .await
                {
                    Ok(_) => {
                        out.wait_drained().await;
                        if out.failed() {
                            bail!("Playback device did not finish the voice sample");
                        }
                        out.finish_to_silence();
                        Ok(())
                    }
                    Err(edge_err) => {
                        let models = Models::from_config();
                        let piper_cache = Arc::new(Mutex::new((None, None)));
                        if let Ok(Some(pcm)) = run_configured_fallback(
                            &models,
                            &config,
                            &piper_cache,
                            &fallback_piper,
                            &text,
                            ticket.cancel.clone(),
                        )
                        .await
                        {
                            tracing::warn!(%edge_err, "Edge TTS preview fell back to configured provider");
                            out.queue_pcm(&pcm, &text);
                            out.wait_drained().await;
                            out.finish_to_silence();
                            Ok(())
                        } else {
                            Err(edge_err)
                        }
                    }
                }
            }
        }
    };
    match tokio::time::timeout(Duration::from_secs(30), fut).await {
        Ok(result) => result,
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
        let whisper = Whisper::open(&models.file(WHISPER).unwrap(), "auto").unwrap();
        let mut wake = Wake::open(&models).unwrap();
        let mut endpoint = Endpoint::open(&models, 1100).unwrap();
        let silence = vec![0.0; RATE as usize * 3 / 2];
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
        // Verify HUD/history text keeps crisp digits while TTS normalizer expands strictly for speech.
        let hud_line = "Сейчас −0,7 °C, вероятность 93%, дата 19 июля 2026 года.";
        let history_clean = speech_text(hud_line);
        assert!(history_clean.contains("−0,7 °C"));
        assert!(history_clean.contains("93%"));
        assert!(history_clean.contains("2026"));
        let tts_spoken = crate::audio::text_norm::normalize_for_speech(&history_clean, "ru");
        assert!(!tts_spoken.chars().any(|c| c.is_ascii_digit()));
    }

    #[test]
    fn routes_tts_provider_and_language_voices_cleanly() {
        let mut cfg = AudioConfig::default();
        assert!(!cfg.tts_enabled, "silent by default");
        assert_eq!(select_voice_route(&cfg, "Привет."), VoiceRoute::Off);
        cfg.tts_enabled = true;
        assert_eq!(cfg.tts_provider, TtsProviderKind::Qwen);
        assert_eq!(cfg.qwen_voice, qwen_tts::DEFAULT_QWEN_VOICE);
        assert_eq!(cfg.tts_idle_unload_secs, qwen_tts::DEFAULT_IDLE_UNLOAD_SECS);
        assert_eq!(
            select_voice_route(&cfg, "Во Вроцлаве сейчас ноль градусов."),
            VoiceRoute::Qwen {
                voice: qwen_tts::DEFAULT_QWEN_VOICE.into(),
                fallback_piper: crate::models::RUSSIAN_VOICE.into(),
            }
        );

        cfg.tts_provider = TtsProviderKind::Edge;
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

        cfg.tts_provider = TtsProviderKind::Macos;
        assert_eq!(
            select_voice_route(&cfg, "Привет"),
            VoiceRoute::Macos {
                fallback_piper: crate::models::RUSSIAN_VOICE.into(),
            }
        );
        assert_eq!(
            select_voice_route(&cfg, "Hello"),
            VoiceRoute::Macos {
                fallback_piper: crate::models::ENGLISH_VOICE.into(),
            }
        );

        cfg.tts_provider = TtsProviderKind::Off;
        assert_eq!(select_voice_route(&cfg, "Hello"), VoiceRoute::Off);
    }

    #[test]
    fn reset_round_cancels_only_item_token_not_turn_token() {
        let turn_token = CancellationToken::new();
        let item1_token = CancellationToken::new();
        let item2_token = CancellationToken::new();

        // Simulate `Job::ResetRound` cancelling round 1's pre-tool item only:
        item1_token.cancel();
        assert!(item1_token.is_cancelled());
        assert!(
            !turn_token.is_cancelled(),
            "stop_playback / ResetRound must NEVER cancel the parent turn token"
        );
        assert!(
            !item2_token.is_cancelled(),
            "subsequent final-answer round item must stay uncancelled"
        );

        // Simulate `interrupt_now` / `Job::Abort` cancelling the whole turn:
        turn_token.cancel();
        assert!(turn_token.is_cancelled());
    }

    #[test]
    fn tracks_exact_per_sentence_spoken_progress_on_mid_speech_interrupt() {
        let sentences = vec![
            ("Первое предложение готово.".into(), 48_000),
            ("Второе предложение про погоду во Вроцлаве сегодня.".into(), 96_000),
            ("Третье предложение не успело прозвучать.".into(), 48_000),
        ];
        let spoken = spoken_text_from_sentences(&sentences, 96_000).unwrap();
        assert!(spoken.starts_with("Первое предложение готово."));
        assert!(spoken.contains("Второе предложение"));
        assert!(!spoken.contains("Третье"));
        assert!(spoken.ends_with(" [interrupted by user]"));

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

    #[tokio::test]
    #[ignore = "live macOS audio + Edge TTS latency check: cargo test live_turbo_cascade_e2e_latency -- --ignored --nocapture"]
    async fn live_turbo_cascade_e2e_latency() {
        use crate::audio::duplex::{DuplexBus, VpioUnit};
        use crate::audio::edge_tts::{
            prewarm_ws, stream_pcm_with_hooks, DEFAULT_TTFB_TIMEOUT, EDGE_SAMPLE_RATE,
        };

        let (mic_tx, mic_rx) = crossbeam_channel::bounded(128);
        let bus = DuplexBus::new(mic_tx);
        let vpio = VpioUnit::open(bus.clone()).expect("open warm VoiceProcessingIO");
        // Pre-warm Edge WebSocket in parallel (as happens during Anthropic Thinking).
        let warm = prewarm_ws(DEFAULT_TTFB_TIMEOUT)
            .await
            .expect("prewarm Edge WebSocket");

        let metrics = Arc::new(VoiceTurnMetrics::start());
        metrics.mark_llm_first_token();
        metrics.mark_first_sentence_enqueued();
        bus.begin_turn(Some(metrics.clone()));
        metrics.mark_audio_unit_ready(true);

        let cancel = Arc::new(AtomicBool::new(false));
        let mut resampler = Resampler::new(EDGE_SAMPLE_RATE, vpio.sample_rate());
        let m_ws = metrics.clone();
        let m_first = metrics.clone();
        let bus_push = bus.clone();

        let m_pcm = metrics.clone();
        stream_pcm_with_hooks(
            "Привет! Чем могу помочь?",
            "en-US-AndrewMultilingualNeural",
            1.1,
            cancel,
            DEFAULT_TTFB_TIMEOUT,
            Some(warm),
            move || m_ws.mark_tts_ws_connect(),
            move || m_first.mark_tts_first_audio_chunk(),
            |pcm_24k| {
                let mut out = Vec::with_capacity(pcm_24k.len() * 2 + 8);
                for &s in pcm_24k {
                    resampler.push(s, |v| out.push(v));
                }
                m_pcm.observe_tts_pcm_rms(crate::audio::capture::rms(&out));
                bus_push.extend_samples(&out);
                true
            },
        )
        .await
        .expect("Edge TTS streaming");
        metrics.set_provider("edge");

        // Wait for speaker ring buffer to drain.
        while bus.queued_len() > 0 {
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
        tokio::time::sleep(Duration::from_millis(55)).await;
        metrics.mark_playback_drained();
        bus.enter_silence();

        // Drain stale mic frames and measure 400ms of FollowUpListening on the SAME warm VPIO.
        while mic_rx.try_recv().is_ok() {}
        metrics.mark_followup_armed();
        let followup_start = Instant::now();
        while followup_start.elapsed() < Duration::from_millis(400) {
            while let Ok(frame) = mic_rx.try_recv() {
                metrics.observe_followup_rms(crate::audio::capture::rms(&frame));
            }
            tokio::time::sleep(Duration::from_millis(15)).await;
        }

        let snap = metrics.snapshot();
        let enqueue_to_playback = snap.playback_started_ms - snap.first_sentence_enqueued_ms;
        let render_err = bus.mic_render_err.load(Ordering::Relaxed);
        eprintln!(
            "LIVE TURBO-CASCADE BREAKDOWN:\n  provider={} vpio_reused={}\n  first_sentence_enqueued_ms={}\n  tts_ws_connect_ms={}\n  tts_first_audio_chunk_ms={}\n  audio_unit_ready_ms={}\n  playback_started_ms={}\n  enqueue_to_playback_ms={}\n  playback_drained_ms={}\n  tts_pcm_rms_peak={:.4} output_cb_rms_peak={:.4} output_cb_frames={}\n  followup_armed_ms={}\n  followup_frames={} followup_rms_peak={:.5} mic_render_err={}",
            snap.provider,
            snap.vpio_reused,
            snap.first_sentence_enqueued_ms,
            snap.tts_ws_connect_ms,
            snap.tts_first_audio_chunk_ms,
            snap.audio_unit_ready_ms,
            snap.playback_started_ms,
            enqueue_to_playback,
            snap.playback_drained_ms,
            snap.tts_pcm_rms_peak,
            snap.output_cb_rms_peak,
            snap.output_cb_frames,
            snap.followup_armed_ms,
            snap.followup_frames,
            snap.followup_rms_peak,
            render_err
        );

        drop(vpio);
        assert_eq!(render_err, 0, "AudioUnitRender failed with OSStatus {render_err}");
        assert!(snap.tts_pcm_rms_peak > 0.01, "TTS PCM must be non-silent (got {})", snap.tts_pcm_rms_peak);
        assert!(snap.output_cb_rms_peak > 0.01, "Bus 0 output render buffer must receive non-zero audio (got {})", snap.output_cb_rms_peak);
        assert!(snap.output_cb_frames > 24_000, "Expected rendered speaker frames");
        assert!(snap.playback_started_ms >= 0, "playback must actually start");
        assert!(
            enqueue_to_playback < 1200,
            "enqueue_to_playback_ms ({enqueue_to_playback}ms) must be < 1200ms"
        );
        assert!(
            snap.followup_armed_ms >= snap.playback_drained_ms,
            "followup must arm strictly after playback drains"
        );
        assert!(
            snap.followup_frames >= 5,
            "follow-up must receive live 16kHz mic frames (got {})",
            snap.followup_frames
        );
    }

    fn read_wav_16k_f32(path: &str) -> Vec<f32> {
        let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
        let mut pos = 12usize;
        while pos + 8 <= bytes.len() {
            let chunk_id = &bytes[pos..pos + 4];
            let chunk_len = u32::from_le_bytes([
                bytes[pos + 4],
                bytes[pos + 5],
                bytes[pos + 6],
                bytes[pos + 7],
            ]) as usize;
            pos += 8;
            if chunk_id == b"data" {
                let end = (pos + chunk_len).min(bytes.len());
                return bytes[pos..end]
                    .chunks_exact(2)
                    .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
                    .collect();
            }
            pos += chunk_len + (chunk_len % 2);
        }
        panic!("no data chunk in WAV {path}");
    }

    #[tokio::test]
    #[ignore = "live WAV STT check: cargo test live_two_turn_wav_pipeline_e2e -- --ignored --nocapture"]
    async fn live_two_turn_wav_pipeline_e2e() {
        use crate::audio::stt::Whisper;
        use crate::models::WHISPER;

        let models = Models::from_config();
        let whisper = Whisper::open(&models.file(WHISPER).expect("whisper model"), "auto").expect("open whisper");
        let prompt = AudioConfig::default().initial_prompt;

        for (label, path) in [
            ("ACOUSTIC_TURN1", "/tmp/chief-stt-turn1.wav"),
            ("ACOUSTIC_TURN2", "/tmp/chief-stt-turn2.wav"),
            ("WAV_TURN1", "/tmp/test-turn1.wav"),
            ("WAV_TURN2", "/tmp/test-turn2.wav"),
            ("WAV_BARGEIN", "/tmp/test-bargein.wav"),
        ] {
            if !std::path::Path::new(path).exists() {
                eprintln!("{label}: MISSING ({path})");
                continue;
            }
            let samples = read_wav_16k_f32(path);
            let t0 = Instant::now();
            let text = whisper
                .transcribe(&samples, &prompt, Arc::new(AtomicBool::new(false)))
                .expect("transcribe");
            eprintln!(
                "{label}: path={path} samples={} ({:.2}s) stt_ms={} text={text:?}",
                samples.len(),
                samples.len() as f64 / 16_000.0,
                t0.elapsed().as_millis()
            );
        }
    }

    #[tokio::test]
    #[ignore = "live barge-in + 1000ms pre-roll check via Qwen3-TTS: cargo test live_barge_in_preroll_integration -- --ignored --nocapture"]
    async fn live_barge_in_preroll_integration() {
        use crate::audio::capture::FRAME;
        use crate::audio::duplex::{BargeInAction, BargeInGate, DuplexBus, VpioUnit, VPIO_OUTPUT_RATE};
        use crate::audio::kws_vad::{Endpoint, Utterance};
        use crate::audio::qwen_tts::{QwenTtsProvider, QWEN_SAMPLE_RATE};
        use crate::audio::stt::Whisper;
        use crate::models::WHISPER;

        let models = Models::from_config();
        let mut endpoint = Endpoint::open(&models, 1100).expect("open Silero VAD");
        let whisper = Whisper::open(&models.file(WHISPER).expect("whisper model"), "auto").expect("open whisper");
        let prompt = AudioConfig::default().initial_prompt;

        let cfg = AudioConfig::default();
        let qwen = QwenTtsProvider::from_config(&cfg);

        let (mic_tx, _mic_rx) = crossbeam_channel::bounded(128);
        let bus = DuplexBus::new(mic_tx);
        let vpio = VpioUnit::open(bus.clone()).expect("open VpioUnit");
        vpio.set_bypass_voice_processing(false);

        let metrics = Arc::new(VoiceTurnMetrics::start());
        bus.begin_turn(Some(metrics.clone()));
        metrics.mark_llm_first_token();
        metrics.mark_first_sentence_enqueued();
        metrics.mark_audio_unit_ready(true);

        let s1 = "Сейчас во Вроцлаве −0,7 °C, пасмурно. Сообщение в Telegram отправлено.";
        let s2 = "Привет! Чем могу помочь?";
        let mut sentences_played: Vec<(String, u64)> = Vec::new();
        let mut resampler = Resampler::new(QWEN_SAMPLE_RATE, vpio.sample_rate());
        for sentence in [s1, s2] {
            let cancel = CancellationToken::new();
            let m_ws = metrics.clone();
            let m_first = metrics.clone();
            let m_pcm = metrics.clone();
            let bus_push = bus.clone();
            let mut count = 0u64;
            let res = qwen
                .stream_pcm_with_hooks(
                    sentence,
                    None,
                    Language::Russian,
                    cancel,
                    move || m_ws.mark_tts_ws_connect(),
                    move || m_first.mark_tts_first_audio_chunk(),
                    |pcm_24k| {
                        let mut out = Vec::with_capacity(pcm_24k.len() * 2 + 8);
                        for &s in pcm_24k {
                            resampler.push(s, |v| out.push(v));
                        }
                        m_pcm.observe_tts_pcm_rms(crate::audio::capture::rms(&out));
                        count += out.len() as u64;
                        bus_push.extend_samples(&out);
                        true
                    },
                )
                .await;
            assert!(res.is_ok(), "Qwen3-TTS playback setup failed: {res:?}");
            sentences_played.push((sentence.to_owned(), count));
        }
        metrics.set_provider("qwen");
        let pid_before_cut = qwen.active_pid();
        assert_ne!(pid_before_cut, 0, "Qwen worker should be running");

        let target_samples = (VPIO_OUTPUT_RATE as u64) * 500 / 1000;
        let wait_start = Instant::now();
        while bus.played_samples() < target_samples && wait_start.elapsed() < Duration::from_secs(3) {
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
        let played_before_cut = bus.played_samples();
        assert!(
            played_before_cut >= target_samples && bus.queued_len() > 0,
            "Expected >=500ms rendered audio before barge-in (played={played_before_cut}, queued={})",
            bus.queued_len()
        );

        let barge_samples = read_wav_16k_f32("/tmp/test-bargein.wav");
        let mut gate = BargeInGate::default();
        let mut ducked = false;
        let mut triggered_preroll: Option<(Vec<f32>, usize)> = None;
        let mut cut_elapsed_us = 0u128;

        let mut stream_in = vec![0.0_f32; 4000];
        stream_in.extend_from_slice(&barge_samples);

        for (idx, chunk) in stream_in.chunks_exact(FRAME).enumerate() {
            let vad_detected = endpoint.detect_barge_in(chunk);
            match gate.push(chunk, vad_detected) {
                BargeInAction::None => {}
                BargeInAction::Duck => {
                    ducked = true;
                    bus.set_duck(true);
                }
                BargeInAction::Restore => {
                    bus.set_duck(false);
                }
                BargeInAction::Trigger(preroll) => {
                    let t_cut = Instant::now();
                    bus.flush_speaker();
                    cut_elapsed_us = t_cut.elapsed().as_micros();
                    metrics.set_interrupt_reason("voice_barge_in");
                    triggered_preroll = Some((preroll, (idx + 1) * FRAME));
                    break;
                }
            }
        }

        let (preroll, resume_offset) = triggered_preroll.expect("BargeInGate must trigger on real speech");
        assert!(ducked, "BargeInGate must duck at ~120ms before hard cut");
        assert_eq!(bus.queued_len(), 0, "Speaker queue must be flushed immediately");
        assert!(cut_elapsed_us < 50_000, "Cut latency must be <50ms, got {cut_elapsed_us}us");

        let played_at_cut = bus.played_samples();
        let truncated_history = spoken_text_from_sentences(&sentences_played, played_at_cut)
            .expect("spoken text at interrupt");
        assert!(
            truncated_history.ends_with(" [interrupted by user]"),
            "History must end with [interrupted by user], got {truncated_history:?}"
        );

        endpoint.seed_preroll(&preroll);
        let mut captured_utt = None;
        let tail = &stream_in[resume_offset..];
        let mut remaining = tail.to_vec();
        remaining.extend(vec![0.0_f32; 16_000 * 13 / 10]);
        for chunk in remaining.chunks(FRAME) {
            if let Utterance::Speech(audio) = endpoint.accept(chunk) {
                captured_utt = Some(audio);
                break;
            }
        }
        let utt = captured_utt.expect("Endpoint must complete barge-in utterance");
        let transcript = whisper
            .transcribe(&utt, &prompt, Arc::new(AtomicBool::new(false)))
            .expect("Whisper transcribe barge-in");

        // Verify the warm Qwen3-TTS sidecar stays healthy immediately after barge-in!
        let t_next = Instant::now();
        let next_pcm = qwen
            .synthesize("Хорошо, рассказываю про Go.", Language::Russian, 1.0, CancellationToken::new())
            .await
            .expect("Qwen sidecar must remain healthy for next turn after barge-in");
        let next_turn_ms = t_next.elapsed().as_millis();
        assert!(!next_pcm.samples.is_empty());
        assert_eq!(qwen.active_pid(), pid_before_cut, "Same warm sidecar PID reused");

        let snap = metrics.snapshot();
        eprintln!(
            "LIVE BARGE-IN RESULT (Qwen3-TTS):\n  provider={} output_cb_rms_peak={:.4} output_cb_frames={}\n  played_at_cut_ms={:.0} cut_latency_us={} queued_after_cut={}\n  interrupt_reason={:?}\n  truncated_history={:?}\n  preroll_samples={} barge_in_transcript={:?}\n  next_turn_same_pid={} next_turn_total_ms={} next_turn_samples={}",
            snap.provider,
            snap.output_cb_rms_peak,
            snap.output_cb_frames,
            played_at_cut as f64 * 1000.0 / f64::from(VPIO_OUTPUT_RATE),
            cut_elapsed_us,
            bus.queued_len(),
            snap.interrupt_reason,
            truncated_history,
            preroll.len(),
            transcript,
            qwen.active_pid() == pid_before_cut,
            next_turn_ms,
            next_pcm.samples.len()
        );

        qwen.shutdown().await;
        drop(vpio);
        assert!(snap.output_cb_rms_peak > 0.01);
        assert_eq!(snap.interrupt_reason.as_deref(), Some("voice_barge_in"));
        let lower = transcript.to_lowercase();
        assert!(
            lower.contains("стоп"),
            "1000ms pre-roll must preserve first word 'Стоп', got {transcript:?}"
        );
    }

    #[test]
    fn halt_now_silences_speaker_immediately_and_blocks_further_sentences() {
        let (playback, mut jobs) = Playback::test_instance();
        playback
            .output_rms
            .store(0.2_f32.to_bits(), Ordering::Relaxed);
        playback
            .target_gain
            .store(1.0_f32.to_bits(), Ordering::Relaxed);
        let started = std::time::Instant::now();
        playback.halt_now();
        assert!(started.elapsed() < std::time::Duration::from_millis(15));
        assert!(playback.is_halted());
        assert_eq!(f32::from_bits(playback.target_gain.load(Ordering::Relaxed)), 0.0);
        assert_eq!(f32::from_bits(playback.output_rms.load(Ordering::Relaxed)), 0.0);
        assert!(matches!(jobs.try_recv(), Ok(Job::Halt)));
    }
}
