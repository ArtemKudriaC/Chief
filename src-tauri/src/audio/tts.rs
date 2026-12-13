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
    atomic::{AtomicBool, AtomicU32, Ordering},
    Arc, Mutex,
};
use std::time::{Duration, Instant};
use tauri::AppHandle;
use tokio::sync::oneshot;

use super::capture::{Resampler, RmsMeter};
use crate::{
    config::AudioConfig,
    hud,
    models::Models,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Language {
    Russian,
    English,
}

fn language(text: &str) -> Language {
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
pub struct Playback(Sender<Job>);

impl Playback {
    pub fn spawn(models: Models, config: AudioConfig) -> Result<Self> {
        let (sender, receiver) = crossbeam_channel::unbounded();
        std::thread::Builder::new()
            .name("chief-tts".into())
            .spawn(move || playback(receiver, models, config))?;
        Ok(Self(sender))
    }

    pub fn turn(&self, app: AppHandle, cancel: Arc<AtomicBool>) -> SpeechTurn {
        SpeechTurn {
            sender: self.0.clone(),
            ticket: Ticket {
                stopped: Arc::new(AtomicBool::new(false)),
                cancel,
                app,
            },
        }
    }
}

pub struct SpeechTurn {
    sender: Sender<Job>,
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
}

impl Drop for SpeechTurn {
    fn drop(&mut self) {
        self.ticket.stopped.store(true, Ordering::Release);
        let _ = self.sender.send(Job::Abort(self.ticket.clone()));
    }
}

type Samples = Arc<Mutex<VecDeque<f32>>>;

struct Output {
    _stream: Stream,
    ticket: Ticket,
    samples: Samples,
    level: Arc<AtomicU32>,
    meter: Mutex<RmsMeter>,
    failed: Arc<AtomicBool>,
    rate: u32,
}

impl Drop for Output {
    fn drop(&mut self) {
        hud::emit_audio_level(&self.ticket.app, 0.0);
    }
}

impl Output {
    fn open(ticket: Ticket) -> Result<Self> {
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
            samples: Samples::default(),
            level: Arc::new(AtomicU32::new(0)),
            failed: Arc::new(AtomicBool::new(false)),
        };
        let stream = match supported.sample_format() {
            SampleFormat::F32 => output_stream::<f32>(&device, config, params.clone())?,
            SampleFormat::F64 => output_stream::<f64>(&device, config, params.clone())?,
            SampleFormat::I16 => output_stream::<i16>(&device, config, params.clone())?,
            SampleFormat::I32 => output_stream::<i32>(&device, config, params.clone())?,
            SampleFormat::U16 => output_stream::<u16>(&device, config, params.clone())?,
            format => bail!("Unsupported output sample format {format}"),
        };
        stream.play()?;
        Ok(Self {
            _stream: stream,
            ticket,
            samples: params.samples,
            level: params.level,
            meter: Mutex::new(RmsMeter::default()),
            failed: params.failed,
            rate: config.sample_rate,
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
            samples
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .extend(converted);
            true
        })
    }
}

#[derive(Clone)]
struct OutputCallback {
    ticket: Ticket,
    samples: Samples,
    level: Arc<AtomicU32>,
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
    Ok(device.build_output_stream(
        config,
        move |output: &mut [T], _| {
            let mut energy = 0.0;
            let mut samples = callback.samples.try_lock().ok();
            let stopped = callback.ticket.cancelled();
            for frame in output.chunks_mut(channels) {
                let sample = if stopped {
                    0.0
                } else {
                    samples
                        .as_mut()
                        .and_then(|samples| samples.pop_front())
                        .unwrap_or_default()
                };
                energy += sample * sample;
                frame.fill(T::from_sample(sample));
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

fn playback(receiver: Receiver<Job>, models: Models, config: AudioConfig) {
    let mut output: Option<Output> = None;
    let mut english = None;
    let mut russian = None;
    let mut report_at = Instant::now();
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
                let run = || -> Result<()> {
                    let (voice, id) = match language(&text) {
                        Language::Russian => (&mut russian, &config.russian_voice),
                        Language::English => (&mut english, &config.english_voice),
                    };
                    if config.inactive_models.iter().any(|entry| entry == id) {
                        bail!("This voice is inactive");
                    }
                    if voice.is_none() {
                        *voice = Some(Piper::open(&models, id)?);
                    }
                    if ticket.cancelled() {
                        return Ok(());
                    }
                    if !output.as_ref().is_some_and(|active| {
                        active.ticket.same(&ticket) && !active.failed.load(Ordering::Acquire)
                    }) {
                        output = Some(Output::open(ticket)?);
                    }
                    let active = output.as_ref().context("Missing output stream")?;
                    active.queue(voice.as_ref().context("Missing Piper voice")?, &text)?;
                    if report_at.elapsed() >= Duration::from_millis(40) {
                        active.report_level();
                        report_at = Instant::now();
                    }
                    Ok(())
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

pub(super) async fn preview(app: AppHandle, config: AudioConfig, text: &'static str) -> Result<()> {
    let stopped = Arc::new(AtomicBool::new(false));
    let ticket = Ticket {
        app,
        stopped: stopped.clone(),
        cancel: Arc::new(AtomicBool::new(false)),
    };
    let task = tokio::task::spawn_blocking(move || -> Result<()> {
        let voice_id = match language(text) {
            Language::Russian => &config.russian_voice,
            Language::English => &config.english_voice,
        };
        let voice = Piper::open(&Models::from_config(), voice_id)?;
        let output = Output::open(ticket)?;
        output.queue(&voice, text)?;
        output.wait_below(0);
        if output.failed.load(Ordering::Acquire) {
            bail!("Playback device did not finish the voice sample");
        }
        std::thread::sleep(Duration::from_millis(35));
        Ok(())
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
}
