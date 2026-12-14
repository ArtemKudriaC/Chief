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
use std::sync::{
    atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering},
    Arc, Mutex,
};
use std::time::{Duration, Instant};
use tauri::AppHandle;
use tokio::sync::oneshot;

use super::capture::{Resampler, RmsMeter, FRAME};
use super::edge_tts::{self, DEFAULT_TTFB_TIMEOUT, EDGE_SAMPLE_RATE};
use super::vpio::{VpioCallbacks, VpioUnit};
use crate::{
    config::{AudioConfig, TtsProvider},
    hud,
    models::Models,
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
        TtsProvider::Off => VoiceRoute::Off,
        TtsProvider::Piper => VoiceRoute::Piper { voice: piper_id },
        TtsProvider::Edge => {
            let voice = match lang {
                Language::Russian => config.tts_voice_ru.trim(),
                Language::English => config.tts_voice_en.trim(),
            };
            let voice = if voice.is_empty() {
                "en-US-AndrewMultilingualNeural".to_owned()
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
    queued_samples: Arc<AtomicU64>,
    played_samples: Arc<AtomicU64>,
    app: AppHandle,
}

impl Ticket {
    fn cancelled(&self) -> bool {
        self.stopped.load(Ordering::Acquire) || self.cancel.load(Ordering::Acquire)
    }

    fn same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.stopped, &other.stopped)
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
                queued_samples: Arc::new(AtomicU64::new(0)),
                played_samples: Arc::new(AtomicU64::new(0)),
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

    /// Immediately silences and flushes active TTS playback (<30ms) on barge-in interruption.
    pub fn interrupt_now(&self) {
        self.ticket.stopped.store(true, Ordering::Release);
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
}

impl Drop for SpeechTurn {
    fn drop(&mut self) {
        self.ticket.stopped.store(true, Ordering::Release);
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
            ticket
                .queued_samples
                .fetch_add(converted.len() as u64, Ordering::Relaxed);
            samples
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .extend(converted);
            true
        })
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
    loop {
        let job = if output.is_some() {
            match receiver.recv_timeout(Duration::from_millis(40)) {
                Ok(job) => job,
                Err(RecvTimeoutError::Disconnected) => return,
                Err(RecvTimeoutError::Timeout) => {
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
                let mut run = || -> Result<()> {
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
                        VoiceRoute::Edge {
                            voice,
                            fallback_piper,
                        } => {
                            let piper_ready = !config
                                .inactive_models
                                .iter()
                                .any(|entry| entry == &fallback_piper)
                                && models.piper(&fallback_piper).is_ok();
                            let _ = execute_edge_with_fallback(
                                &mut output,
                                &ticket.cancel,
                                piper_ready,
                                |out| {
                                    let rt = rt.as_ref().context("Async TTS runtime unavailable")?;
                                    ensure_output(out, &ticket)?;
                                    let active = out.as_ref().context("Missing output stream")?;
                                    active.queue_edge(rt, &voice, config.tts_rate, &text)
                                },
                                |out| speak_piper(out, &mut english, &mut russian, &fallback_piper),
                            )?;
                            Ok(())
                        }
                    }
                };
                if let Err(error) = run() {
                    tracing::warn!(%error, "Chief could not speak");
                }
            }
            Job::Finish(ticket, complete) => {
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
        queued_samples: Arc::new(AtomicU64::new(0)),
        played_samples: Arc::new(AtomicU64::new(0)),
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
        assert_eq!(cfg.tts_provider, TtsProvider::Edge);
        assert_eq!(
            select_voice_route(&cfg, "Во Вроцлаве сейчас ноль градусов."),
            VoiceRoute::Edge {
                voice: "en-US-AndrewMultilingualNeural".into(),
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

        cfg.tts_provider = TtsProvider::Piper;
        assert_eq!(
            select_voice_route(&cfg, "Привет"),
            VoiceRoute::Piper {
                voice: crate::models::RUSSIAN_VOICE.into(),
            }
        );

        cfg.tts_provider = TtsProvider::Off;
        assert_eq!(select_voice_route(&cfg, "Hello"), VoiceRoute::Off);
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
