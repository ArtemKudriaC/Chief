mod aec;
pub mod always_on;
mod barge_in;
pub mod capture;
pub mod duplex;
pub mod edge_tts;
pub mod hotwords;
mod kws_vad;
pub mod metrics;
pub mod model_manager;
pub mod qwen_tts;
pub mod sentence_stream;
mod stt;
mod stt_cloud;
pub use stt_cloud::stt_cost_with_keyterms_usd;
pub mod text_norm;
pub mod tts;
mod vpio;

use anyhow::Result;
use crossbeam_channel::{Receiver, Sender, TrySendError};
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    Arc, Mutex,
};
use std::time::{Duration, Instant};
use tauri::{AppHandle, Manager};
use tokio::sync::OwnedMutexGuard;

use crate::{
    brain::Brain,
    config::AudioConfig,
    hud::{self, ChiefEvent, Confirmations},
    models::{whisper_model_path, Models, KWS, VAD, WHISPER},
    state::{AppState, Phase},
};

use capture::{RmsMeter, FRAME};
use duplex::{BargeInAction, BargeInGate, DuplexBus, TtsTail, VpioUnit};
use kws_vad::{Endpoint, Utterance, Wake, DEFAULT_GRACE_MS, FOLLOWUP_GRACE_MS};
use metrics::VoiceTurnMetrics;
use tts::Playback;

const SHORT_TAP_MAX: Duration = Duration::from_millis(450);
pub const MIN_PTT_RMS: f32 = 0.0005;
pub const DEFAULT_WHISPER_MODE_RMS_THRESHOLD: f32 = 0.0045;
const WHISPER_FRAME_SAMPLES: usize = (capture::RATE as usize) * 20 / 1000; // 20ms at 16 kHz = 320 samples

const LEVEL_INTERVAL: Duration = Duration::from_millis(36); // ~28 Hz while active
const PARTIAL_MIN_SAMPLES: usize = capture::RATE as usize * 6 / 10; // > 0.6s speech
const PARTIAL_INTERVAL: Duration = Duration::from_millis(500);
const PARTIAL_MAX_SAMPLES: usize = capture::RATE as usize * 15;
const CONFIRM_WHISPER_PROMPT: &str =
    "Да, нет, отправляй, отмена, подтверждаю, давай, ок, стоп, yes, no, cancel, confirm, send, stop.";
const BARGE_IN_WHISPER_PROMPT: &str =
    "Стоп, стой, отмена, хватит, откати, верни назад, нет, в другое окно, stop, cancel, undo.";

enum Control {
    Mic,
    SetAlwaysOn(bool),
    Push(bool),
    FollowUp {
        grace_ms: u32,
        metrics: Option<Arc<VoiceTurnMetrics>>,
        deadline: Option<Instant>,
        expected_generation: Option<u64>,
    },
    BargeInListen,
    /// A HUD mic click while Chief is already listening: send what was said, or close the
    /// empty window. Never mutes the microphone.
    EndCapture,
    CancelFollowUp,
    EndVoiceSession,
    ConfirmListen {
        id: String,
        grace_ms: u32,
    },
    ToggleConfirmListen {
        id: String,
        grace_ms: u32,
    },
    StopConfirmListen(String),
}

struct Audio {
    mic: Sender<Control>,
    playback: Playback,
}

pub struct RuntimeAudio {
    current: Mutex<Option<Audio>>,
    wanted: AtomicBool,
}

impl RuntimeAudio {
    pub fn new(enabled: bool) -> Self {
        Self {
            current: Mutex::new(None),
            wanted: AtomicBool::new(enabled),
        }
    }

    pub fn reload(&self, app: &AppHandle, config: AudioConfig) -> Result<()> {
        if self.mic().is_some() && app.state::<AppState>().phase() != Phase::Idle {
            crate::kill_switch(app);
        }
        let mut current = self.current.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(prev) = current.take() {
            prev.playback.shutdown();
        }
        let available = [KWS, VAD, WHISPER]
            .into_iter()
            .all(|id| !config.inactive_models.iter().any(|entry| entry == id));
        publish_mic(
            app,
            config.enabled && available && self.wanted.load(Ordering::Acquire),
        );
        if config.enabled && available {
            *current = Some(Audio::start(app.clone(), config)?);
        }
        Ok(())
    }

    /// Returns the managed `QwenTtsProvider` if the audio pipeline is running.
    pub fn qwen_provider(&self) -> Option<Arc<qwen_tts::QwenTtsProvider>> {
        self.current
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|a| a.playback.qwen_provider())
    }

    /// Cleanly terminates active audio capture and any running local TTS sidecar.
    pub fn shutdown(&self) {
        if let Some(prev) = self
            .current
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            prev.playback.shutdown();
        }
        qwen_tts::shutdown_all_sync();
    }

    pub fn toggle(&self, app: &AppHandle) {
        self.toggle_with(
            || {
                let enabled = app.state::<AppState>().toggle_mic();
                tracing::info!(enabled, phase = ?app.state::<AppState>().phase(), "mic_toggled");
                publish_mic(app, enabled);
                enabled
            },
            || {
                if app.state::<AppState>().phase() == Phase::Listening {
                    crate::kill_switch(app);
                }
            },
        );
    }

    fn toggle_with(&self, flip: impl FnOnce() -> bool, on_mute: impl FnOnce()) {
        let Some(mic) = self.mic() else { return };
        let enabled = flip();
        self.wanted.store(enabled, Ordering::Release);
        if !enabled {
            on_mute();
        }
        let _ = mic.send(Control::Mic);
    }

    fn mic(&self) -> Option<Sender<Control>> {
        self.current
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|audio| audio.mic.clone())
    }

    pub fn toggle_always_on(&self, app: &AppHandle) {
        let next = {
            let mut rt = always_on::shared_runtime()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let enable = rt.state != always_on::AlwaysOnState::Listening;
            rt.set_enabled(enable)
        };
        let enabled = next == always_on::AlwaysOnState::Listening;
        if enabled && !app.state::<AppState>().mic_enabled() {
            self.toggle(app);
        }
        let _ = app
            .state::<crate::config::LiveConfig>()
            .edit(|cfg| cfg.audio.always_on = enabled);
        publish_always_on(app, next);
        if let Some(mic) = self.mic() {
            let _ = mic.send(Control::SetAlwaysOn(enabled));
        }
    }

    pub fn push_to_talk(&self, pressed: bool) {
        if let Some(audio) = &*self.current.lock().unwrap_or_else(|e| e.into_inner()) {
            let _ = audio.mic.send(Control::Push(pressed));
        }
    }

    /// Triggers an automatic follow-up listening window without requiring the wake word.
    pub fn follow_up(&self) {
        self.follow_up_with_grace(FOLLOWUP_GRACE_MS, None);
    }

    /// Triggers a bounded follow-up listening window of `grace_ms` milliseconds.
    pub fn follow_up_with_grace(&self, grace_ms: u32, metrics: Option<Arc<VoiceTurnMetrics>>) {
        if let Some(audio) = &*self.current.lock().unwrap_or_else(|e| e.into_inner()) {
            let _ = audio.mic.send(Control::FollowUp {
                grace_ms,
                metrics,
                deadline: None,
                expected_generation: None,
            });
        } else if let Some(m) = metrics {
            m.log_followup_end("error");
        }
    }

    pub fn halt_playback(&self) {
        if let Some(audio) = &*self.current.lock().unwrap_or_else(|e| e.into_inner()) {
            audio.playback.halt_now();
        }
    }

    /// Interrupts any active turn/TTS and immediately enters VAD listening mode.
    pub fn barge_in_listen(&self) {
        if let Some(audio) = &*self.current.lock().unwrap_or_else(|e| e.into_inner()) {
            let _ = audio.mic.send(Control::BargeInListen);
        }
    }

    /// Ends the open listening window: submits speech already heard, otherwise returns to Idle.
    pub fn end_capture(&self) {
        if let Some(audio) = &*self.current.lock().unwrap_or_else(|e| e.into_inner()) {
            let _ = audio.mic.send(Control::EndCapture);
        }
    }

    /// Cancels an active post-answer follow-up window (e.g. on Escape) and returns to Idle.
    pub fn cancel_followup(&self) {
        if let Some(audio) = &*self.current.lock().unwrap_or_else(|e| e.into_inner()) {
            let _ = audio.mic.send(Control::CancelFollowUp);
        }
    }

    /// Tears down the session-scoped `VoiceProcessingIO` unit when a voice session returns to Idle.
    pub fn end_voice_session(&self) {
        if let Some(audio) = &*self.current.lock().unwrap_or_else(|e| e.into_inner()) {
            let _ = audio.mic.send(Control::EndVoiceSession);
        }
    }

    /// Opens a single bounded VAD listening window routed directly to a pending confirmation card.
    pub fn listen_confirm(&self, id: String, grace_ms: u32) {
        if let Some(audio) = &*self.current.lock().unwrap_or_else(|e| e.into_inner()) {
            let _ = audio.mic.send(Control::ConfirmListen { id, grace_ms });
        }
    }

    /// Starts or stops voice confirmation listening for the given pending confirmation card.
    pub fn toggle_confirm_listen(&self, id: String, grace_ms: u32) {
        if let Some(audio) = &*self.current.lock().unwrap_or_else(|e| e.into_inner()) {
            let _ = audio.mic.send(Control::ToggleConfirmListen { id, grace_ms });
        }
    }

    /// Immediately cancels any active voice capture belonging to `id` (e.g. on button click or CLI resolution).
    pub fn stop_confirm_listen(&self, id: String) {
        if let Some(audio) = &*self.current.lock().unwrap_or_else(|e| e.into_inner()) {
            let _ = audio.mic.send(Control::StopConfirmListen(id));
        }
    }
}

pub async fn test_voice(app: AppHandle, config: AudioConfig, text: &str) -> Result<()> {
    let shared_qwen = app
        .try_state::<RuntimeAudio>()
        .and_then(|audio| audio.qwen_provider());
    tts::preview(app, config, text, shared_qwen).await
}

impl Audio {
    pub fn start(app: AppHandle, config: AudioConfig) -> Result<Self> {
        let models = Models::from_config();
        let aec_processor = aec::new_processor()?;
        let playback = Playback::spawn(models.clone(), config.clone(), aec_processor.clone())?;
        let audio_playback = playback.clone();
        let (mic, settings) = crossbeam_channel::unbounded();
        let (utterances, speech) = crossbeam_channel::bounded(1);
        let (partials_tx, partials_rx) = crossbeam_channel::bounded(1);
        let partial_in_flight = Arc::new(AtomicBool::new(false));
        let partial_generation = Arc::new(AtomicU64::new(0));
        let reflex_finish = Arc::new(AtomicBool::new(false));
        let worker_reflex_finish = reflex_finish.clone();
        let capture_reflex_finish = reflex_finish.clone();
        let barge_in_busy = Arc::new(AtomicBool::new(false));
        let worker_barge_in_busy = barge_in_busy.clone();
        let capture_barge_in_busy = barge_in_busy.clone();
        let worker_app = app.clone();
        let worker_models = models.clone();
        let prompt = config.initial_prompt.clone();
        let worker_language = config.language.clone();
        let worker_live_partials = config.live_partials_on();
        let worker_whisper_model = config.whisper_model_path.clone();
        let worker_asr_backend = config.asr_backend.clone();
        let worker_in_flight = partial_in_flight.clone();
        let worker_generation = partial_generation.clone();
        let worker_mic = mic.clone();
        let capture_playback = playback.clone();
        let cloud = stt_cloud::CloudStt::from_config(&config.stt_provider, &config.stt_keyterms).map(Arc::new);
        tracing::info!(
            stt_provider = cloud.as_ref().map_or("local", |c| c.provider()),
            keyterms = cloud.as_ref().is_some_and(|c| c.keyterms_active()),
            live_partials = config.live_partials_on(),
            configured = %config.stt_provider,
            "stt_provider_selected"
        );
        if let Some(cloud) = &cloud {
            cloud.set_over_soft_cap(crate::brain::ledger_over_soft_cap());
        }
        let worker_cloud = cloud.clone();
        std::thread::Builder::new()
            .name("chief-stt".into())
            .spawn(move || {
                transcribe(
                    worker_app,
                    worker_models,
                    worker_whisper_model,
                    worker_asr_backend,
                    prompt,
                    worker_language,
                    worker_live_partials,
                    speech,
                    partials_rx,
                    worker_in_flight,
                    worker_generation,
                    playback,
                    worker_mic,
                    worker_reflex_finish,
                    worker_barge_in_busy,
                    worker_cloud,
                )
            })?;
        std::thread::Builder::new()
            .name("chief-capture".into())
            .spawn(move || {
                capture_loop(
                    app,
                    models,
                    config,
                    settings,
                    utterances,
                    partials_tx,
                    partial_in_flight,
                    partial_generation,
                    capture_playback,
                    capture_reflex_finish,
                    capture_barge_in_busy,
                    aec_processor,
                    cloud,
                )
            })?;
        Ok(Self {
            mic,
            playback: audio_playback,
        })
    }
}

enum Target {
    Turn(OwnedMutexGuard<()>),
    Confirmation(String),
    BargeIn,
}

#[derive(Clone, Copy)]
struct CaptureMeta {
    source: &'static str,
    hw_rate: u32,
    channels: u32,
    format_flags: u32,
}

struct Recording {
    target: Target,
    samples: Vec<f32>,
    meta: CaptureMeta,
    whisper_mode: bool,
    ptt_active_rms: f32,
    input_source: always_on::InputSource,
    /// Remaining deadline of an open follow-up session, if this utterance started inside one.
    followup_deadline: Option<Instant>,
    /// `AppState::stop_generation()` at capture time, so an explicit Stop/Esc/Cancel during STT
    /// prevents the worker from re-arming the follow-up window.
    stop_generation: u64,
}

/// Computes active-speech RMS over the top 50% loudest 20ms frames in a raw capture buffer,
/// ignoring leading/trailing silence so pauses before or after a whisper never skew RMS downward.
pub(crate) fn ptt_active_rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    if samples.len() < WHISPER_FRAME_SAMPLES {
        return capture::rms(samples);
    }
    let mut frame_energies: Vec<f32> = samples
        .chunks(WHISPER_FRAME_SAMPLES)
        .filter(|chunk| chunk.len() >= WHISPER_FRAME_SAMPLES / 2)
        .map(|chunk| {
            let sum_sq: f32 = chunk.iter().map(|&s| s * s).sum();
            sum_sq / chunk.len() as f32
        })
        .collect();
    if frame_energies.is_empty() {
        return capture::rms(samples);
    }
    frame_energies.sort_by(|a, b| b.total_cmp(a));
    let top_n = frame_energies.len().div_ceil(2).max(1);
    let mean_sq: f32 = frame_energies[..top_n].iter().sum::<f32>() / top_n as f32;
    mean_sq.sqrt()
}

/// Evaluates whether a hold-to-talk (PTT) capture should switch to silent whisper mode.
/// Non-PTT turns (short-tap VAD, "Hey Chief", hands-free follow-up) always return `false`.
pub(crate) fn detect_ptt_whisper_mode(
    raw_samples: &[f32],
    is_ptt_hold: bool,
    threshold: f32,
) -> (bool, f32) {
    let active_rms = ptt_active_rms(raw_samples);
    if !is_ptt_hold || !threshold.is_finite() || threshold <= 0.0 {
        return (false, active_rms);
    }
    let is_whisper = active_rms >= MIN_PTT_RMS && active_rms < threshold;
    (is_whisper, active_rms)
}

struct PartialRequest {
    generation: u64,
    samples: Vec<f32>,
    cancel: Arc<AtomicBool>,
}

/// Coordinates at-most-one in-flight partial transcription with coalescing and instant abort.
struct PartialGate {
    in_flight: Arc<AtomicBool>,
    generation: Arc<AtomicU64>,
    active_cancel: Option<Arc<AtomicBool>>,
    last_dispatched: Option<Instant>,
    cloud: Option<Arc<stt_cloud::CloudStt>>,
}

impl PartialGate {
    fn new(in_flight: Arc<AtomicBool>, generation: Arc<AtomicU64>) -> Self {
        Self {
            in_flight,
            generation,
            active_cancel: None,
            last_dispatched: None,
            cloud: None,
        }
    }

    /// Aborts any in-flight partial decode and advances the generation so stale results are dropped.
    /// Abandons the open cloud session and starts a new partial generation, returning the
    /// seconds the abandoned session already streamed.
    fn restart_cloud(&mut self) -> f64 {
        let billed = self.cloud.as_ref().map_or(0.0, |cloud| cloud.abandon());
        self.reset_and_abort();
        billed
    }

    fn reset_and_abort(&mut self) {
        if let Some(cancel) = self.active_cancel.take() {
            cancel.store(true, Ordering::Release);
        }
        self.generation.fetch_add(1, Ordering::AcqRel);
        self.last_dispatched = None;
    }

    fn try_claim(&mut self, samples_len: usize, now: Instant) -> Option<(u64, Arc<AtomicBool>)> {
        if samples_len <= PARTIAL_MIN_SAMPLES {
            return None;
        }
        if let Some(last) = self.last_dispatched {
            if now.duration_since(last) < PARTIAL_INTERVAL {
                return None;
            }
        }
        if self
            .in_flight
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return None;
        }
        let gen = self.generation.load(Ordering::Acquire);
        let cancel = Arc::new(AtomicBool::new(false));
        self.active_cancel = Some(cancel.clone());
        self.last_dispatched = Some(now);
        Some((gen, cancel))
    }

    fn release_claim(&self) {
        self.in_flight.store(false, Ordering::Release);
    }
}

struct InFlightGuard(Arc<AtomicBool>);

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// Pure testable state machine for the `Speaking -> FollowUpListening -> SpeechStart` transition.
/// Ensures barge-in suppression/ducking flags are cleared on entry to `FollowUpListening` and that
/// speech triggers a seamless second turn while silence returns to `Idle`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FollowUpStep {
    Waiting,
    SpeechStarted,
    UtteranceReady,
    TimedOut,
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct FollowUpSession {
    tracker: kws_vad::SpeechTracker,
    active: bool,
    announced_speech: bool,
}

#[cfg_attr(not(test), allow(dead_code))]
impl FollowUpSession {
    pub(crate) fn arm(min_silence_ms: u32, grace_ms: u32) -> Self {
        Self {
            tracker: kws_vad::SpeechTracker::new(min_silence_ms, grace_ms),
            active: true,
            announced_speech: false,
        }
    }

    pub(crate) fn is_active(&self) -> bool {
        self.active
    }

    pub(crate) fn feed(&mut self, frame: &[f32], vad_detected: bool) -> FollowUpStep {
        if !self.active {
            return FollowUpStep::TimedOut;
        }
        match self.tracker.push(frame, vad_detected, false) {
            Utterance::Waiting => {
                if !self.announced_speech && self.tracker.speech_started() {
                    self.announced_speech = true;
                    FollowUpStep::SpeechStarted
                } else {
                    FollowUpStep::Waiting
                }
            }
            Utterance::Speech(_) => {
                self.active = false;
                FollowUpStep::UtteranceReady
            }
            Utterance::Empty => {
                self.active = false;
                FollowUpStep::TimedOut
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BargeInOnsetPlan {
    pub halt_tts: bool,
    pub freeze_ui: bool,
    pub hangover_ms: u32,
}

pub(crate) fn barge_in_onset_plan(phase: Phase) -> Option<BargeInOnsetPlan> {
    match phase {
        Phase::Speaking | Phase::Thinking | Phase::Acting => Some(BargeInOnsetPlan {
            halt_tts: true,
            freeze_ui: true,
            hangover_ms: kws_vad::BARGE_IN_HANGOVER_MS,
        }),
        Phase::Idle | Phase::Listening => None,
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn barge_in_listen_active(
    voice_barge_in: bool,
    has_target: bool,
    barge_in_busy: bool,
    confirmation_pending: bool,
    voice_turn_active: bool,
    playback_speaking: bool,
    phase: Phase,
) -> bool {
    voice_barge_in
        && !has_target
        && !barge_in_busy
        && !confirmation_pending
        && (playback_speaking
            || (voice_turn_active
                && matches!(phase, Phase::Speaking | Phase::Thinking | Phase::Acting)))
}

const BARGE_IN_LOG_INTERVAL: Duration = Duration::from_millis(120);
const AEC_WARMUP: Duration = Duration::from_millis(350);

fn round4(value: f32) -> f32 {
    (value * 10_000.0).round() / 10_000.0
}

#[allow(clippy::too_many_arguments)]
fn log_barge_in_eval(
    last_log: &mut Instant,
    phase: Phase,
    mic_rms: f32,
    residual_rms: f32,
    tts_rms: f32,
    threshold: f32,
    vad: bool,
    triggered: bool,
    force: bool,
) {
    if !force && last_log.elapsed() < BARGE_IN_LOG_INTERVAL {
        return;
    }
    *last_log = Instant::now();
    tracing::info!(
        phase = ?phase,
        mic_rms = round4(mic_rms),
        aec_residual_rms = round4(residual_rms),
        tts_rms = round4(tts_rms),
        threshold = round4(threshold),
        vad,
        triggered,
        "barge_in_eval"
    );
}

#[allow(clippy::too_many_arguments)]
fn capture_loop(
    app: AppHandle,
    models: Models,
    config: AudioConfig,
    settings: Receiver<Control>,
    utterances: Sender<Recording>,
    partials: Sender<PartialRequest>,
    partial_in_flight: Arc<AtomicBool>,
    partial_generation: Arc<AtomicU64>,
    playback: Playback,
    reflex_finish: Arc<AtomicBool>,
    barge_in_busy: Arc<AtomicBool>,
    aec_processor: Arc<webrtc_audio_processing::Processor>,
    cloud: Option<Arc<stt_cloud::CloudStt>>,
) {
    let state = app.state::<AppState>();
    let mut capture_aec = aec::CaptureAec::new(aec_processor);
    let mut barge_log_at = Instant::now() - BARGE_IN_LOG_INTERVAL;
    let mut aec_audio_since: Option<Instant> = None;
    let (frames_tx, frames_rx) = crossbeam_channel::bounded(32);
    let (vpio_mic_tx, vpio_mic_rx) = crossbeam_channel::bounded::<[f32; FRAME]>(64);
    let (errors_tx, errors_rx) = crossbeam_channel::bounded(1);
    let sequence = Arc::new(AtomicU64::new(0));
    let mut detectors = None;
    let mut cpal_stream = None;
    let mut duplex: Option<VpioUnit> = None;
    let mut vpio_bypassed = true;
    let mut target = None;
    let mut held = None::<Vec<f32>>;
    let mut push_started_at: Option<Instant> = None;
    let mut push_toggles_followup = false;
    let mut in_followup = false;
    let mut followup_deadline: Option<Instant> = None;
    let mut utterance_followup_deadline: Option<Instant> = None;
    let mut followup_metrics: Option<Arc<VoiceTurnMetrics>> = None;
    let mut last_sequence: Option<u64> = None;
    let mut level_at = Instant::now() - LEVEL_INTERVAL;
    let mut rms_meter = RmsMeter::default();
    let mut partial_gate = PartialGate::new(partial_in_flight, partial_generation);
    let silence_ms = if cloud.is_some() {
        config.stt_silence_ms
    } else {
        config.min_silence_duration_ms
    };
    partial_gate.cloud = cloud;
    let mut barge_in_gate = BargeInGate::default();
    let mut tts_tail = TtsTail::default();
    let mut always_on_enabled = config.always_on;
    let mut always_on_active_utterance = false;
    let mut last_call_poll = Instant::now() - Duration::from_secs(10);
    {
        let mut rt = always_on::shared_runtime()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let st = rt.set_enabled(always_on_enabled);
        publish_always_on(&app, st);
    }

    let ensure_duplex = |duplex: &mut Option<VpioUnit>,
                         cpal_stream: &mut Option<cpal::Stream>,
                         playback: &Playback,
                         vpio_mic_tx: &Sender<[f32; FRAME]>,
                         vpio_mic_rx: &Receiver<[f32; FRAME]>,
                         frames_rx: &Receiver<capture::Frame>| {
        if !config.voice_processing || duplex.is_some() {
            return;
        }
        // Drop the idle cpal input stream BEFORE opening VoiceProcessingIO so CoreAudio HAL
        // never runs two competing input clients or fires spurious disconnect errors.
        *cpal_stream = None;
        while frames_rx.try_recv().is_ok() {}
        while vpio_mic_rx.try_recv().is_ok() {}
        let bus = DuplexBus::new(vpio_mic_tx.clone());
        match VpioUnit::open(bus.clone()) {
            Ok(unit) => {
                playback.attach_duplex(bus);
                *duplex = Some(unit);
            }
            Err(error) => {
                tracing::warn!(%error, "VoiceProcessingIO session unavailable; falling back to cpal");
            }
        }
    };

    let teardown_duplex = |duplex: &mut Option<VpioUnit>,
                           playback: &Playback,
                           barge_in_gate: &mut BargeInGate,
                           vpio_mic_rx: &Receiver<[f32; FRAME]>| {
        barge_in_gate.reset();
        playback.set_duck(false);
        if duplex.is_some() {
            playback.detach_duplex();
            *duplex = None;
            while vpio_mic_rx.try_recv().is_ok() {}
        }
    };

    loop {
        // Ensure detectors are loaded and idle cpal wake-word stream is running ONLY when
        // no session-scoped VoiceProcessingIO unit is active.
        if state.mic_enabled() && duplex.is_none() && cpal_stream.is_none() {
            let mut open = || -> Result<_> {
                if detectors.is_none() {
                    detectors = Some((
                        Wake::open(&models)?,
                        Endpoint::open(&models, silence_ms)?,
                    ));
                }
                capture::start(
                    &config.preferred_input,
                    frames_tx.clone(),
                    errors_tx.clone(),
                    sequence.clone(),
                )
            };
            match open() {
                Ok(input) => {
                    cpal_stream = Some(input);
                    last_sequence = None;
                }
                Err(error) => {
                    tracing::warn!(error = %format!("{error:#}"), "Chief microphone unavailable");
                    publish_mic(&app, false);
                }
            }
        }

        crossbeam_channel::select_biased! {
            recv(settings) -> change => {
                match change {
                    Err(_) => {
                        if let Some(m) = followup_metrics.take() {
                            m.log_followup_end("cancelled");
                        }
                        partial_gate.reset_and_abort();
                        if matches!(target, Some(Target::BargeIn)) {
                            barge_in_busy.store(false, Ordering::Release);
                        }
                        finish_capture(&app, target.take(), &mut rms_meter);
                        teardown_duplex(&mut duplex, &playback, &mut barge_in_gate, &vpio_mic_rx);
                        return;
                    }
                    Ok(Control::SetAlwaysOn(enabled)) => {
                        always_on_enabled = enabled;
                        always_on_active_utterance = false;
                        if let Some((wake, endpoint)) = &mut detectors {
                            wake.reset();
                            endpoint.reset();
                        }
                    }
                    Ok(Control::Push(true)) if held.is_none() && state.mic_enabled() && (duplex.is_some() || cpal_stream.is_some()) => {
                        // Hotkey always has high priority and clears Always-On conversation_mode.
                        always_on_active_utterance = false;
                        {
                            let mut rt = always_on::shared_runtime()
                                .lock()
                                .unwrap_or_else(|e| e.into_inner());
                            rt.filter.reset();
                        }
                        let silent_followup = in_followup
                            && matches!(target, Some(Target::Turn(_)))
                            && !detectors.as_ref().is_some_and(|(_, ep)| ep.speech_started());
                        if silent_followup {
                            // Short tap closes the open follow-up session cleanly (zero flash/chime/WS);
                            // holding past SHORT_TAP_MAX seamlessly promotes to walkie-talkie PTT.
                            held = Some(Vec::new());
                            push_started_at = Some(Instant::now());
                            push_toggles_followup = true;
                            continue;
                        }
                        if in_followup {
                            in_followup = false;
                            followup_deadline = None;
                            utterance_followup_deadline = None;
                            state.set_followup_waiting(false);
                            if let Some(m) = followup_metrics.take() {
                                m.log_followup_end("cancelled");
                            }
                            hud::emit(&app, ChiefEvent::FollowUp { active: false });
                        } else {
                            followup_deadline = None;
                            utterance_followup_deadline = None;
                        }
                        barge_in_gate.reset();
                        playback.set_duck(false);
                        partial_gate.reset_and_abort();
                        if matches!(target, Some(Target::BargeIn)) {
                            barge_in_busy.store(false, Ordering::Release);
                        }
                        finish_capture(&app, target.take(), &mut rms_meter);
                        // Isolate VpioUnit strictly to Speaking: tear down if active and
                        // capture the new utterance on clean full-gain cpal.
                        if duplex.is_some() {
                            teardown_duplex(&mut duplex, &playback, &mut barge_in_gate, &vpio_mic_rx);
                            if cpal_stream.is_none() {
                                match capture::start(
                                    &config.preferred_input,
                                    frames_tx.clone(),
                                    errors_tx.clone(),
                                    sequence.clone(),
                                ) {
                                    Ok(input) => cpal_stream = Some(input),
                                    Err(error) => {
                                        tracing::warn!(error = %format!("{error:#}"), "Could not reopen cpal mic after barge-in");
                                        publish_mic(&app, false);
                                        continue;
                                    }
                                }
                            }
                        }
                        while frames_rx.try_recv().is_ok() {}
                        while vpio_mic_rx.try_recv().is_ok() {}
                        last_sequence = None;
                        target = begin_capture(&app, "hotkey_barge_in");
                        if target.is_some() {
                            // Defer Qwen3-TTS prewarm until short-tap VAD or non-whisper PTT
                            // release so whispered PTT turns never spawn the TTS sidecar.
                            held = Some(Vec::new());
                            push_started_at = Some(Instant::now());
                            rms_meter.reset();
                            level_at = Instant::now() - LEVEL_INTERVAL;
                        }
                        if let Some((wake, endpoint)) = &mut detectors {
                            wake.reset();
                            endpoint.reset();
                        }
                    }
                    Ok(Control::Push(false)) => {
                        let was_short_tap = push_started_at
                            .take()
                            .is_some_and(|t| t.elapsed() < SHORT_TAP_MAX);
                        let toggled_followup = std::mem::take(&mut push_toggles_followup);
                        if let Some(samples) = held.take() {
                            match followup_push_release_action(toggled_followup, was_short_tap) {
                                FollowUpPushRelease::CloseSession => {
                                    tracing::info!(reason = "hotkey_toggle_off", "capture_window_closed");
                                    if in_followup {
                                        in_followup = false;
                                        followup_deadline = None;
                                        utterance_followup_deadline = None;
                                        state.set_followup_waiting(false);
                                        if let Some(m) = followup_metrics.take() {
                                            m.log_followup_end("cancelled");
                                        }
                                        hud::emit(&app, ChiefEvent::FollowUp { active: false });
                                    }
                                    partial_gate.reset_and_abort();
                                    finish_capture(&app, target.take(), &mut rms_meter);
                                    teardown_duplex(&mut duplex, &playback, &mut barge_in_gate, &vpio_mic_rx);
                                    if let Some((wake, endpoint)) = &mut detectors {
                                        wake.reset();
                                        endpoint.reset();
                                    }
                                }
                                FollowUpPushRelease::StartHandsFreeVad
                                    if target.is_some()
                                        && !state.cancel.load(Ordering::Acquire)
                                        && state.mic_enabled() =>
                                {
                                    // Short tap on Option+Space: stay in hands-free VAD listening mode
                                    // (no walkie-talkie hold required) and prewarm TTS sidecar if enabled.
                                    if config.tts_active() {
                                        playback.prewarm_sidecar();
                                    }
                                    // The cloud session streamed the held buffer from the key press; the VAD
                                    // recording starts later, so `finish` would never reuse it and the phrase
                                    // would go out twice. Drop it (billed) and stream again from speech onset.
                                    let billed = partial_gate.restart_cloud();
                                    if billed > 0.0 {
                                        bill_cloud_seconds(&app, partial_gate.cloud.as_deref(), billed);
                                    }
                                    if let Some((wake, endpoint)) = &mut detectors {
                                        wake.reset();
                                        endpoint.reset_with_grace(DEFAULT_GRACE_MS);
                                        for chunk in samples.chunks(FRAME) {
                                            let _ = endpoint.accept(chunk);
                                        }
                                    }
                                }
                                _ => {
                                    if in_followup {
                                        in_followup = false;
                                        followup_deadline = None;
                                        utterance_followup_deadline = None;
                                        state.set_followup_waiting(false);
                                        if let Some(m) = followup_metrics.take() {
                                            m.log_followup_end("cancelled");
                                        }
                                        hud::emit(&app, ChiefEvent::FollowUp { active: false });
                                    }
                                    partial_gate.reset_and_abort();
                                    let (whisper_mode, active_rms) = detect_ptt_whisper_mode(
                                        &samples,
                                        true,
                                        config.whisper_mode_rms_threshold,
                                    );
                                    if samples.len() >= capture::RATE as usize / 6
                                        && active_rms >= MIN_PTT_RMS
                                        && !state.cancel.load(Ordering::Acquire)
                                        && state.mic_enabled()
                                    {
                                        let is_turn = matches!(target, Some(Target::Turn(_)));
                                        let meta = capture_meta(duplex.as_ref());
                                        if is_turn && !whisper_mode && config.tts_active() {
                                            playback.prewarm_sidecar();
                                        }
                                        submit_recording(
                                            &app,
                                            &utterances,
                                            target.take(),
                                            samples,
                                            meta,
                                            whisper_mode,
                                            active_rms,
                                            always_on::InputSource::Hotkey,
                                            None,
                                            &mut rms_meter,
                                        );
                                        barge_in_gate.reset();
                                        if let Some((wake, endpoint)) = &mut detectors {
                                            wake.reset();
                                            endpoint.reset();
                                        }
                                        if is_turn && !whisper_mode && config.tts_active() {
                                            ensure_duplex(
                                                &mut duplex,
                                                &mut cpal_stream,
                                                &playback,
                                                &vpio_mic_tx,
                                                &vpio_mic_rx,
                                                &frames_rx,
                                            );
                                            vpio_bypassed = true;
                                        }
                                    } else {
                                        finish_capture(&app, target.take(), &mut rms_meter);
                                        teardown_duplex(&mut duplex, &playback, &mut barge_in_gate, &vpio_mic_rx);
                                    }
                                }
                            }
                        }
                    }
                    Ok(Control::FollowUp {
                        grace_ms,
                        metrics,
                        deadline,
                        expected_generation,
                    }) => {
                        let gen_ok = expected_generation
                            .is_none_or(|expected| state.stop_generation() == expected);
                        let (effective_grace_ms, effective_deadline) = match deadline {
                            Some(existing) => {
                                let rem = existing.saturating_duration_since(Instant::now()).as_millis();
                                (rem.min(u128::from(u32::MAX)) as u32, existing)
                            }
                            None => (
                                grace_ms,
                                Instant::now() + Duration::from_millis(u64::from(grace_ms)),
                            ),
                        };
                        let can_arm = held.is_none()
                            && target.is_none()
                            && state.mic_enabled()
                            && !state.cancel.load(Ordering::Acquire)
                            && gen_ok
                            && effective_grace_ms > 0
                            && (duplex.is_some() || cpal_stream.is_some());
                        if !can_arm {
                            if let Some(m) = metrics {
                                m.log_followup_end("cancelled");
                            }
                            if target.is_none() && held.is_none() && !playback.is_speaking() {
                                teardown_duplex(&mut duplex, &playback, &mut barge_in_gate, &vpio_mic_rx);
                            }
                            continue;
                        }
                        if let (Some(_), Some((_, endpoint))) = (&duplex, &mut detectors) {
                            while let Ok(aec_frame) = vpio_mic_rx.try_recv() {
                                let vad = endpoint.detect_barge_in(&aec_frame);
                                tts_tail.push(&aec_frame, vad, 0.0, Instant::now());
                            }
                        }
                        let tail_preroll = tts_tail.take_speech(Instant::now());
                        // Isolate VpioUnit strictly to Speaking: tear down VpioUnit immediately
                        // after playback_drained and switch FollowUpListening to clean full-gain cpal!
                        teardown_duplex(&mut duplex, &playback, &mut barge_in_gate, &vpio_mic_rx);
                        if cpal_stream.is_none() {
                            match capture::start(
                                &config.preferred_input,
                                frames_tx.clone(),
                                errors_tx.clone(),
                                sequence.clone(),
                            ) {
                                Ok(input) => cpal_stream = Some(input),
                                Err(error) => {
                                    tracing::warn!(error = %format!("{error:#}"), "Could not reopen cpal mic for follow-up");
                                    if let Some(m) = metrics {
                                        m.log_followup_end("error");
                                    }
                                    publish_mic(&app, false);
                                    continue;
                                }
                            }
                        }
                        barge_in_gate.reset();
                        playback.set_duck(false);
                        partial_gate.reset_and_abort();
                        while frames_rx.try_recv().is_ok() {}
                        while vpio_mic_rx.try_recv().is_ok() {}
                        last_sequence = None;
                        target = begin_capture(&app, "follow_up");
                        if target.is_some() {
                            in_followup = true;
                            followup_deadline = Some(effective_deadline);
                            utterance_followup_deadline = None;
                            tracing::info!(
                                grace_ms = effective_grace_ms,
                                reopened = deadline.is_some(),
                                "followup_window_opened"
                            );
                            if let Some(m) = &metrics {
                                m.mark_followup_armed();
                            }
                            followup_metrics = metrics;
                            hud::emit(&app, ChiefEvent::FollowUp { active: true });
                            rms_meter.reset();
                            level_at = Instant::now() - LEVEL_INTERVAL;
                            if let Some((wake, endpoint)) = &mut detectors {
                                wake.reset();
                                endpoint.reset_with_grace(effective_grace_ms);
                                if let Some(preroll) = &tail_preroll {
                                    tracing::info!(preroll_samples = preroll.len(), "Follow-up keeps speech from the TTS tail");
                                    endpoint.seed_followup_preroll(preroll);
                                }
                            }
                        } else if let Some(m) = metrics {
                            m.log_followup_end("error");
                        }
                    }
                    Ok(Control::BargeInListen) if held.is_none() && state.mic_enabled() && (duplex.is_some() || cpal_stream.is_some()) => {
                        if in_followup {
                            in_followup = false;
                            if let Some(m) = followup_metrics.take() {
                                m.log_followup_end("cancelled");
                            }
                            hud::emit(&app, ChiefEvent::FollowUp { active: false });
                        }
                        barge_in_gate.reset();
                        playback.set_duck(false);
                        partial_gate.reset_and_abort();
                        if matches!(target, Some(Target::BargeIn)) {
                            barge_in_busy.store(false, Ordering::Release);
                        }
                        finish_capture(&app, target.take(), &mut rms_meter);
                        if duplex.is_some() {
                            teardown_duplex(&mut duplex, &playback, &mut barge_in_gate, &vpio_mic_rx);
                            if cpal_stream.is_none() {
                                match capture::start(
                                    &config.preferred_input,
                                    frames_tx.clone(),
                                    errors_tx.clone(),
                                    sequence.clone(),
                                ) {
                                    Ok(input) => cpal_stream = Some(input),
                                    Err(error) => {
                                        tracing::warn!(error = %format!("{error:#}"), "Could not reopen cpal mic for HUD barge-in");
                                        publish_mic(&app, false);
                                        continue;
                                    }
                                }
                            }
                        }
                        while frames_rx.try_recv().is_ok() {}
                        while vpio_mic_rx.try_recv().is_ok() {}
                        last_sequence = None;
                        target = begin_capture(&app, "hud_mic_barge_in");
                        if target.is_some() {
                            let grace_ms = hud_barge_in_grace_ms(config.voice_followup_secs);
                            tracing::info!(grace_ms, "capture_window_opened reason=hud_mic_barge_in");
                            rms_meter.reset();
                            level_at = Instant::now() - LEVEL_INTERVAL;
                            if let Some((wake, endpoint)) = &mut detectors {
                                wake.reset();
                                endpoint.reset_with_grace(grace_ms);
                            }
                        }
                    }
                    Ok(Control::EndCapture) => {
                        let speech_started = detectors.as_ref().is_some_and(|(_, endpoint)| endpoint.speech_started());
                        match end_capture_action(target.as_ref().map(target_kind), speech_started) {
                            EndCaptureAction::Submit => reflex_finish.store(true, Ordering::Release),
                            EndCaptureAction::Close => {
                                tracing::info!(reason = "mic_click", "capture_window_closed");
                                if in_followup {
                                    in_followup = false;
                                    if let Some(m) = followup_metrics.take() {
                                        m.log_followup_end("cancelled");
                                    }
                                    hud::emit(&app, ChiefEvent::FollowUp { active: false });
                                }
                                partial_gate.reset_and_abort();
                                finish_capture(&app, target.take(), &mut rms_meter);
                                if let Some((wake, endpoint)) = &mut detectors {
                                    wake.reset();
                                    endpoint.reset();
                                }
                            }
                            EndCaptureAction::Ignore => {}
                        }
                    }
                    Ok(Control::CancelFollowUp) if in_followup => {
                        in_followup = false;
                        followup_deadline = None;
                        utterance_followup_deadline = None;
                        push_toggles_followup = false;
                        held = None;
                        state.set_followup_waiting(false);
                        if let Some(m) = followup_metrics.take() {
                            m.log_followup_end("cancelled");
                        }
                        hud::emit(&app, ChiefEvent::FollowUp { active: false });
                        partial_gate.reset_and_abort();
                        finish_capture(&app, target.take(), &mut rms_meter);
                        teardown_duplex(&mut duplex, &playback, &mut barge_in_gate, &vpio_mic_rx);
                        if let Some((wake, endpoint)) = &mut detectors {
                            wake.reset();
                            endpoint.reset();
                        }
                    }
                    Ok(Control::EndVoiceSession) => {
                        if in_followup {
                            in_followup = false;
                            followup_deadline = None;
                            utterance_followup_deadline = None;
                            state.set_followup_waiting(false);
                            if let Some(m) = followup_metrics.take() {
                                m.log_followup_end("cancelled");
                            }
                            hud::emit(&app, ChiefEvent::FollowUp { active: false });
                        } else {
                            followup_deadline = None;
                            utterance_followup_deadline = None;
                        }
                        if target.is_none() && held.is_none() && !playback.is_speaking() {
                            teardown_duplex(&mut duplex, &playback, &mut barge_in_gate, &vpio_mic_rx);
                        }
                    }
                    Ok(Control::ConfirmListen { id, grace_ms })
                        if held.is_none()
                            && target.is_none()
                            && state.mic_enabled()
                            && app.state::<Confirmations>().is_pending(&id) =>
                    {
                        teardown_duplex(&mut duplex, &playback, &mut barge_in_gate, &vpio_mic_rx);
                        if cpal_stream.is_none() {
                            match capture::start(
                                &config.preferred_input,
                                frames_tx.clone(),
                                errors_tx.clone(),
                                sequence.clone(),
                            ) {
                                Ok(input) => cpal_stream = Some(input),
                                Err(error) => {
                                    tracing::warn!(error = %format!("{error:#}"), "Could not reopen cpal mic for confirm listen");
                                    publish_mic(&app, false);
                                    continue;
                                }
                            }
                        }
                        barge_in_gate.reset();
                        playback.set_duck(false);
                        while frames_rx.try_recv().is_ok() {}
                        while vpio_mic_rx.try_recv().is_ok() {}
                        last_sequence = None;
                        partial_gate.reset_and_abort();
                        target = Some(Target::Confirmation(id.clone()));
                        rms_meter.reset();
                        level_at = Instant::now() - LEVEL_INTERVAL;
                        if let Some((wake, endpoint)) = &mut detectors {
                            wake.reset();
                            endpoint.reset_with_grace(grace_ms);
                        }
                        hud::emit(&app, ChiefEvent::VoiceCapture { active: true });
                        hud::emit(
                            &app,
                            ChiefEvent::ConfirmStatus {
                                id,
                                listening: true,
                                hint: None,
                            },
                        );
                        crate::os::cue(false);
                    }
                    Ok(Control::ToggleConfirmListen { id, grace_ms }) => {
                        if should_abort_confirm_target(target.as_ref(), &id) {
                            held = None;
                            partial_gate.reset_and_abort();
                            finish_capture(&app, target.take(), &mut rms_meter);
                            if let Some((wake, endpoint)) = &mut detectors {
                                wake.reset();
                                endpoint.reset();
                            }
                        } else if held.is_none()
                            && target.is_none()
                            && state.mic_enabled()
                            && app.state::<Confirmations>().is_pending(&id)
                        {
                            teardown_duplex(&mut duplex, &playback, &mut barge_in_gate, &vpio_mic_rx);
                            if cpal_stream.is_none() {
                                match capture::start(
                                    &config.preferred_input,
                                    frames_tx.clone(),
                                    errors_tx.clone(),
                                    sequence.clone(),
                                ) {
                                    Ok(input) => cpal_stream = Some(input),
                                    Err(error) => {
                                        tracing::warn!(error = %format!("{error:#}"), "Could not reopen cpal mic for confirm listen");
                                        publish_mic(&app, false);
                                        continue;
                                    }
                                }
                            }
                            barge_in_gate.reset();
                            playback.set_duck(false);
                            while frames_rx.try_recv().is_ok() {}
                            while vpio_mic_rx.try_recv().is_ok() {}
                            last_sequence = None;
                            partial_gate.reset_and_abort();
                            target = Some(Target::Confirmation(id.clone()));
                            rms_meter.reset();
                            level_at = Instant::now() - LEVEL_INTERVAL;
                            if let Some((wake, endpoint)) = &mut detectors {
                                wake.reset();
                                endpoint.reset_with_grace(grace_ms);
                            }
                            hud::emit(&app, ChiefEvent::VoiceCapture { active: true });
                            hud::emit(
                                &app,
                                ChiefEvent::ConfirmStatus {
                                    id,
                                    listening: true,
                                    hint: None,
                                },
                            );
                            crate::os::cue(false);
                        }
                    }
                    Ok(Control::StopConfirmListen(id))
                        if should_abort_confirm_target(target.as_ref(), &id) =>
                    {
                        held = None;
                        partial_gate.reset_and_abort();
                        finish_capture(&app, target.take(), &mut rms_meter);
                        if let Some((wake, endpoint)) = &mut detectors {
                            wake.reset();
                            endpoint.reset();
                        }
                    }
                    _ => {}
                }
                if !state.mic_enabled() {
                    if in_followup {
                        in_followup = false;
                        state.set_followup_waiting(false);
                        if let Some(m) = followup_metrics.take() {
                            m.log_followup_end("cancelled");
                        }
                        hud::emit(&app, ChiefEvent::FollowUp { active: false });
                    }
                    push_toggles_followup = false;
                    held = None;
                    cpal_stream = None;
                    while frames_rx.try_recv().is_ok() {}
                    while errors_rx.try_recv().is_ok() {}
                    last_sequence = None;
                    partial_gate.reset_and_abort();
                    if matches!(target, Some(Target::BargeIn)) {
                        barge_in_busy.store(false, Ordering::Release);
                    }
                    finish_capture(&app, target.take(), &mut rms_meter);
                    teardown_duplex(&mut duplex, &playback, &mut barge_in_gate, &vpio_mic_rx);
                    if let Some((wake, endpoint)) = &mut detectors {
                        wake.reset();
                        endpoint.reset();
                    }
                }
            }
            recv(errors_rx) -> error => {
                if let Ok(error) = error {
                    // Ignore stale cpal error if session-scoped VoiceProcessingIO already owns mic.
                    if duplex.is_some() {
                        continue;
                    }
                    tracing::warn!(%error, "Chief microphone disconnected");
                    cpal_stream = None;
                    push_toggles_followup = false;
                    held = None;
                    last_sequence = None;
                    while frames_rx.try_recv().is_ok() {}
                    partial_gate.reset_and_abort();
                    if matches!(target, Some(Target::BargeIn)) {
                        barge_in_busy.store(false, Ordering::Release);
                    }
                    finish_capture(&app, target.take(), &mut rms_meter);
                    if let Some((wake, endpoint)) = &mut detectors {
                        wake.reset();
                        endpoint.reset();
                    }
                    publish_mic(&app, false);
                }
            }
            recv(vpio_mic_rx) -> aec_frame => {
                let Ok(aec_frame) = aec_frame else { continue };
                let Some(unit) = duplex.as_ref() else { continue };
                if !state.mic_enabled() {
                    continue;
                }
                // Bypass VoiceProcessing during pure Listening/FollowUp for cleaner STT;
                // enable hardware AEC only while TTS is actively Speaking.
                let want_bypass = !playback.is_speaking();
                if want_bypass != vpio_bypassed {
                    unit.set_bypass_voice_processing(want_bypass);
                    vpio_bypassed = want_bypass;
                }
                let Some((wake, endpoint)) = &mut detectors else { continue };

                // Abort active capture if kill-switch fired or confirmation card resolved.
                if target.is_some() && state.cancel.load(Ordering::Acquire) {
                    if matches!(target, Some(Target::BargeIn)) {
                        barge_in_busy.store(false, Ordering::Release);
                        crate::brain::steer::unfreeze_after_false_positive(Some(&app));
                    }
                    if in_followup {
                        in_followup = false;
                        followup_deadline = None;
                        utterance_followup_deadline = None;
                        if let Some(m) = followup_metrics.take() {
                            m.log_followup_end("cancelled");
                        }
                        hud::emit(&app, ChiefEvent::FollowUp { active: false });
                    } else {
                        followup_deadline = None;
                        utterance_followup_deadline = None;
                    }
                    partial_gate.reset_and_abort();
                    finish_capture(&app, target.take(), &mut rms_meter);
                    push_toggles_followup = false;
                    held = None;
                    wake.reset();
                    endpoint.reset();
                    teardown_duplex(&mut duplex, &playback, &mut barge_in_gate, &vpio_mic_rx);
                    continue;
                }
                if matches!(
                    &target,
                    Some(Target::Confirmation(id)) if !app.state::<Confirmations>().is_pending(id)
                ) {
                    held = None;
                    partial_gate.reset_and_abort();
                    finish_capture(&app, target.take(), &mut rms_meter);
                    endpoint.reset();
                    wake.reset();
                    continue;
                }

                // 1. Active held PTT capture.
                if let Some(samples) = &mut held {
                    samples.extend_from_slice(&aec_frame);
                    if push_toggles_followup && held_streams_to_cloud(push_started_at) {
                        push_toggles_followup = false;
                        in_followup = false;
                        state.set_followup_waiting(false);
                        if let Some(m) = followup_metrics.take() {
                            m.log_followup_end("cancelled");
                        }
                        hud::emit(&app, ChiefEvent::FollowUp { active: false });
                        hud::emit_state(&app, Phase::Listening);
                        crate::os::live_capture::start_frame_sampler(&app);
                        rms_meter.reset();
                        level_at = Instant::now() - LEVEL_INTERVAL;
                    }
                    if !push_toggles_followup {
                        emit_level_throttled(&app, &mut rms_meter, &aec_frame, &mut level_at);
                    }
                    if matches!(target, Some(Target::Turn(_))) && held_streams_to_cloud(push_started_at) {
                        maybe_dispatch_partial(&mut partial_gate, &partials, samples);
                    }
                    if samples.len() >= capture::RATE as usize * 24 {
                        partial_gate.reset_and_abort();
                        let meta = capture_meta(duplex.as_ref());
                        let taken = std::mem::take(samples);
                        let (whisper_mode, active_rms) = detect_ptt_whisper_mode(
                            &taken,
                            true,
                            config.whisper_mode_rms_threshold,
                        );
                        if !whisper_mode && config.tts_active() {
                            playback.prewarm_sidecar();
                        }
                        submit_recording(
                            &app,
                            &utterances,
                            target.take(),
                            taken,
                            meta,
                            whisper_mode,
                            active_rms,
                            always_on::InputSource::Hotkey,
                            None,
                            &mut rms_meter,
                        );
                        held = None;
                    }
                    continue;
                }

                // 2. Active VAD capture: Listening, FollowUpListening, or ConfirmListen.
                if target.is_some() {
                    if in_followup {
                        if let Some(m) = &followup_metrics {
                            m.observe_followup_rms(capture::rms(&aec_frame));
                        }
                    }
                    let outcome = endpoint.accept(&aec_frame);
                    if in_followup && endpoint.speech_started() {
                        in_followup = false;
                        utterance_followup_deadline = followup_deadline;
                        state.set_followup_waiting(false);
                        if let Some(m) = followup_metrics.take() {
                            m.log_followup_end("speech_detected");
                        }
                        crate::os::live_capture::start_frame_sampler(&app);
                        hud::emit(&app, ChiefEvent::FollowUp { active: false });
                        hud::emit_state(&app, Phase::Listening);
                        crate::os::cue(false);
                    }
                    if should_emit_audio_level(in_followup, endpoint.speech_started()) {
                        emit_level_throttled(&app, &mut rms_meter, &aec_frame, &mut level_at);
                    }
                    if matches!(outcome, Utterance::Waiting) && endpoint.speech_started() {
                        if matches!(target, Some(Target::Turn(_))) {
                            crate::os::live_capture::trigger_speech_onset_prestage(&app);
                            maybe_dispatch_partial(
                                &mut partial_gate,
                                &partials,
                                endpoint.live_samples(),
                            );
                        } else if matches!(target, Some(Target::BargeIn)) {
                            if let Some(cloud) = &partial_gate.cloud {
                                cloud.feed(
                                    partial_gate.generation.load(Ordering::Acquire),
                                    endpoint.live_samples(),
                                );
                            }
                        }
                    }
                    let outcome = if reflex_finish.swap(false, Ordering::AcqRel)
                        && matches!(target, Some(Target::Turn(_)))
                        && endpoint.speech_started()
                    {
                        endpoint.finish_now()
                    } else {
                        outcome
                    };
                    match outcome {
                        Utterance::Waiting => {}
                        Utterance::Empty => {
                            tracing::info!(reason = "no_speech", "capture_window_expired");
                            let was_confirm = matches!(target, Some(Target::Confirmation(_)));
                            let was_barge_in = matches!(target, Some(Target::BargeIn));
                            if was_barge_in {
                                barge_in_busy.store(false, Ordering::Release);
                            }
                            if in_followup {
                                in_followup = false;
                                if let Some(m) = followup_metrics.take() {
                                    m.log_followup_end("timeout");
                                }
                                hud::emit(&app, ChiefEvent::FollowUp { active: false });
                            }
                            followup_deadline = None;
                            utterance_followup_deadline = None;
                            partial_gate.reset_and_abort();
                            finish_capture(&app, target.take(), &mut rms_meter);
                            wake.reset();
                            if was_barge_in {
                                crate::brain::steer::unfreeze_after_false_positive(Some(&app));
                            }
                            if !was_confirm {
                                teardown_duplex(&mut duplex, &playback, &mut barge_in_gate, &vpio_mic_rx);
                            }
                        }
                        Utterance::Speech(samples) => {
                            let was_in_followup = in_followup;
                            if in_followup {
                                in_followup = false;
                                if let Some(m) = followup_metrics.take() {
                                    m.log_followup_end("speech_detected");
                                }
                                hud::emit(&app, ChiefEvent::FollowUp { active: false });
                            }
                            let rec_deadline = utterance_followup_deadline
                                .take()
                                .or(if was_in_followup { followup_deadline } else { None });
                            followup_deadline = None;
                            partial_gate.reset_and_abort();
                            let meta = capture_meta(duplex.as_ref());
                            let active_rms = ptt_active_rms(&samples);
                            if config.tts_active() {
                                playback.prewarm_sidecar();
                            }
                            submit_recording(
                                &app,
                                &utterances,
                                target.take(),
                                samples,
                                meta,
                                false,
                                active_rms,
                                always_on::InputSource::Hotkey,
                                rec_deadline,
                                &mut rms_meter,
                            );
                            barge_in_gate.reset();
                            wake.reset();
                            endpoint.reset();
                        }
                    }
                    continue;
                }

                // 3. Hands-free voice barge-in ONLY while TTS audio is actively playing out
                // of the speaker past the 350ms AEC convergence window.
                let vpio_phase = state.phase();
                let vpio_speaking = playback.is_speaking() || playback.is_actively_playing();
                let vpio_barge_active = !state.cancel.load(Ordering::Acquire)
                    && barge_in_listen_active(
                        config.voice_barge_in,
                        false,
                        barge_in_busy.load(Ordering::Acquire),
                        app.state::<Confirmations>().latest_id().is_some(),
                        state.voice_turn_active(),
                        vpio_speaking,
                        vpio_phase,
                    );
                let tts_rms = playback.output_rms();
                let vad_detected = (vpio_barge_active || vpio_speaking) && endpoint.detect_barge_in(&aec_frame);
                if vpio_speaking {
                    tts_tail.push(&aec_frame, vad_detected, tts_rms, Instant::now());
                }
                if vpio_barge_active {
                    let residual_rms = capture::rms(&aec_frame);
                    let threshold = barge_in_gate.threshold();
                    let action = barge_in_gate.push(&aec_frame, vad_detected);
                    let triggered = matches!(action, BargeInAction::Trigger(_));
                    log_barge_in_eval(
                        &mut barge_log_at,
                        vpio_phase,
                        residual_rms,
                        residual_rms,
                        tts_rms,
                        threshold,
                        vad_detected,
                        triggered,
                        triggered || !matches!(action, BargeInAction::None),
                    );
                    match action {
                        BargeInAction::None => {}
                        BargeInAction::Duck => {
                            playback.set_duck(true);
                        }
                        BargeInAction::Restore => {
                            playback.set_duck(false);
                        }
                        BargeInAction::Trigger(preroll) => {
                            let phase = state.phase();
                            if let Some(plan) = barge_in_onset_plan(phase) {
                                tracing::info!(
                                    phase = ?phase,
                                    preroll_samples = preroll.len(),
                                    "Hands-free voice barge-in triggered"
                                );
                                playback.set_duck(false);
                                if plan.halt_tts {
                                    playback.halt_now();
                                }
                                if plan.freeze_ui {
                                    crate::os::live_capture::trigger_speech_onset_prestage(&app);
                                }
                                partial_gate.reset_and_abort();
                                while vpio_mic_rx.try_recv().is_ok() {}
                                target = begin_barge_in_capture(&app);
                                if target.is_some() {
                                    barge_in_busy.store(true, Ordering::Release);
                                    rms_meter.reset();
                                    level_at = Instant::now() - LEVEL_INTERVAL;
                                    wake.reset();
                                    endpoint.seed_preroll(&preroll);
                                    // Tear down VpioUnit immediately on barge-in cut and continue
                                    // capturing the rest of the user's utterance on clean cpal.
                                    teardown_duplex(&mut duplex, &playback, &mut barge_in_gate, &vpio_mic_rx);
                                    if cpal_stream.is_none() {
                                        match capture::start(
                                            &config.preferred_input,
                                            frames_tx.clone(),
                                            errors_tx.clone(),
                                            sequence.clone(),
                                        ) {
                                            Ok(input) => {
                                                cpal_stream = Some(input);
                                                last_sequence = None;
                                            }
                                            Err(error) => {
                                                tracing::warn!(error = %format!("{error:#}"), "Could not reopen cpal mic after voice barge-in");
                                                finish_capture(&app, target.take(), &mut rms_meter);
                                                publish_mic(&app, false);
                                            }
                                        }
                                    }
                                } else {
                                    crate::brain::steer::unfreeze_after_false_positive(Some(&app));
                                }
                            }
                        }
                    }
                } else if barge_in_gate.is_ducked() {
                    barge_in_gate.reset();
                    playback.set_duck(false);
                }
            }
            recv(frames_rx) -> frame => {
                let Ok(frame) = frame else { return };
                if !state.mic_enabled() || cpal_stream.is_none() || duplex.is_some() {
                    continue;
                }
                let Some((wake, endpoint)) = &mut detectors else { continue };
                tracing::trace!(target: "chief::audio::capture", rms = capture::rms(&frame.samples), "Microphone frame");
                // Only reset wake-word detector on dropped idle frames; never abort an active follow-up!
                if last_sequence.is_some_and(|last| last.wrapping_add(1) != frame.sequence) && target.is_none() {
                    wake.reset();
                }
                last_sequence = Some(frame.sequence);
                if target.is_some() && state.cancel.load(Ordering::Acquire) {
                    if matches!(target, Some(Target::BargeIn)) {
                        barge_in_busy.store(false, Ordering::Release);
                        crate::brain::steer::unfreeze_after_false_positive(Some(&app));
                    }
                    if in_followup {
                        in_followup = false;
                        if let Some(m) = followup_metrics.take() {
                            m.log_followup_end("cancelled");
                        }
                        hud::emit(&app, ChiefEvent::FollowUp { active: false });
                    }
                    followup_deadline = None;
                    utterance_followup_deadline = None;
                    partial_gate.reset_and_abort();
                    finish_capture(&app, target.take(), &mut rms_meter);
                    push_toggles_followup = false;
                    held = None;
                    wake.reset();
                    endpoint.reset();
                    continue;
                }

                if matches!(
                    &target,
                    Some(Target::Confirmation(id)) if !app.state::<Confirmations>().is_pending(id)
                ) {
                    held = None;
                    partial_gate.reset_and_abort();
                    finish_capture(&app, target.take(), &mut rms_meter);
                    endpoint.reset();
                    wake.reset();
                    continue;
                }

                if let Some(samples) = &mut held {
                    samples.extend_from_slice(&frame.samples);
                    if push_toggles_followup && held_streams_to_cloud(push_started_at) {
                        push_toggles_followup = false;
                        in_followup = false;
                        state.set_followup_waiting(false);
                        if let Some(m) = followup_metrics.take() {
                            m.log_followup_end("cancelled");
                        }
                        hud::emit(&app, ChiefEvent::FollowUp { active: false });
                        hud::emit_state(&app, Phase::Listening);
                        crate::os::live_capture::start_frame_sampler(&app);
                        rms_meter.reset();
                        level_at = Instant::now() - LEVEL_INTERVAL;
                    }
                    if !push_toggles_followup {
                        emit_level_throttled(&app, &mut rms_meter, &frame.samples, &mut level_at);
                    }
                    if matches!(target, Some(Target::Turn(_))) && held_streams_to_cloud(push_started_at) {
                        maybe_dispatch_partial(&mut partial_gate, &partials, samples);
                    }
                    if samples.len() >= capture::RATE as usize * 24 {
                        partial_gate.reset_and_abort();
                        let meta = capture_meta(duplex.as_ref());
                        let taken = std::mem::take(samples);
                        let (whisper_mode, active_rms) = detect_ptt_whisper_mode(
                            &taken,
                            true,
                            config.whisper_mode_rms_threshold,
                        );
                        if !whisper_mode && config.tts_active() {
                            playback.prewarm_sidecar();
                        }
                        submit_recording(
                            &app,
                            &utterances,
                            target.take(),
                            taken,
                            meta,
                            whisper_mode,
                            active_rms,
                            always_on::InputSource::Hotkey,
                            None,
                            &mut rms_meter,
                        );
                        held = None;
                    }
                    continue;
                }

                let barge_phase = state.phase();
                let barge_speaking = playback.is_speaking()
                    || playback.is_actively_playing_any_sink()
                    || state.voice_turn_active()
                        && matches!(
                            barge_phase,
                            Phase::Speaking | Phase::Thinking | Phase::Acting
                        );
                let barge_active = !state.cancel.load(Ordering::Acquire)
                    && held.is_none()
                    && barge_in_listen_active(
                        config.voice_barge_in,
                        false,
                        barge_in_busy.load(Ordering::Acquire),
                        app.state::<Confirmations>().latest_id().is_some(),
                        state.voice_turn_active(),
                        barge_speaking,
                        barge_phase,
                    );
                let event = if target.is_some() {
                    if in_followup {
                        if let Some(m) = &followup_metrics {
                            m.observe_followup_rms(capture::rms(&frame.samples));
                        }
                    }
                    let outcome = endpoint.accept(&frame.samples);
                    if in_followup && endpoint.speech_started() {
                        in_followup = false;
                        utterance_followup_deadline = followup_deadline;
                        state.set_followup_waiting(false);
                        if let Some(m) = followup_metrics.take() {
                            m.log_followup_end("speech_detected");
                        }
                        crate::os::live_capture::start_frame_sampler(&app);
                        hud::emit(&app, ChiefEvent::FollowUp { active: false });
                        hud::emit_state(&app, Phase::Listening);
                        crate::os::cue(false);
                    }
                    if should_emit_audio_level(in_followup, endpoint.speech_started()) {
                        emit_level_throttled(&app, &mut rms_meter, &frame.samples, &mut level_at);
                    }
                    if matches!(outcome, Utterance::Waiting) && endpoint.speech_started() {
                        if matches!(target, Some(Target::Turn(_))) {
                            crate::os::live_capture::trigger_speech_onset_prestage(&app);
                            maybe_dispatch_partial(
                                &mut partial_gate,
                                &partials,
                                endpoint.live_samples(),
                            );
                        } else if matches!(target, Some(Target::BargeIn)) {
                            if let Some(cloud) = &partial_gate.cloud {
                                cloud.feed(
                                    partial_gate.generation.load(Ordering::Acquire),
                                    endpoint.live_samples(),
                                );
                            }
                        }
                    }
                    outcome
                } else if barge_active {
                    let phase = barge_phase;
                    let mic_rms = capture::rms(&frame.samples);
                    let residual = capture_aec.process(&frame.samples);
                    let residual_rms = capture::rms(&residual);
                    let tts_rms = playback.output_rms();
                    let threshold = barge_in_gate.threshold();
                    let now = Instant::now();
                    if !playback.is_speaking() {
                        aec_audio_since = None;
                    } else if aec_audio_since.is_none() && tts_rms >= 0.005 {
                        aec_audio_since = Some(now);
                    }
                    let aec_warming = aec_audio_since
                        .is_some_and(|started| now.duration_since(started) < AEC_WARMUP);
                    let vad_detected = endpoint.detect_barge_in(&residual);
                    if playback.is_speaking() {
                        tts_tail.push(&residual, vad_detected && !aec_warming, tts_rms, now);
                    }
                    let action = barge_in_gate.push(&residual, vad_detected && !aec_warming);
                    let triggered = matches!(action, BargeInAction::Trigger(_));
                    log_barge_in_eval(
                        &mut barge_log_at,
                        phase,
                        mic_rms,
                        residual_rms,
                        tts_rms,
                        threshold,
                        vad_detected,
                        triggered,
                        triggered || !matches!(action, BargeInAction::None),
                    );
                    match action {
                        BargeInAction::None => {}
                        BargeInAction::Duck => playback.set_duck(true),
                        BargeInAction::Restore => playback.set_duck(false),
                        BargeInAction::Trigger(preroll) => {
                            if let Some(plan) = barge_in_onset_plan(phase) {
                                playback.set_duck(false);
                                if plan.halt_tts {
                                    playback.halt_now();
                                }
                                capture_aec.clear_buffers();
                                aec_audio_since = None;
                                if plan.freeze_ui {
                                    crate::os::live_capture::trigger_speech_onset_prestage(&app);
                                }
                                tracing::info!(
                                    phase = ?phase,
                                    hangover_ms = plan.hangover_ms,
                                    preroll_samples = preroll.len(),
                                    "Speech-Onset Freeze barge-in triggered"
                                );
                                partial_gate.reset_and_abort();
                                barge_in_gate.reset();
                                target = begin_barge_in_capture(&app);
                                if target.is_some() {
                                    barge_in_busy.store(true, Ordering::Release);
                                    rms_meter.reset();
                                    level_at = Instant::now() - LEVEL_INTERVAL;
                                    wake.reset();
                                    endpoint.seed_preroll(&preroll);
                                } else {
                                    crate::brain::steer::unfreeze_after_false_positive(Some(&app));
                                }
                            }
                        }
                    }
                    continue;
                } else if poll_always_on_listening(&app, always_on_enabled, &mut last_call_poll) {
                    // Continuous Always-On local VAD in silence:
                    // ElevenLabs WS stays closed ($0) and `live_capture` 2fps ring does NOT run
                    // until Silero VAD confirms `speech_detected` AND passes the proximity floor!
                    let was_speaking = endpoint.speech_started();
                    let outcome = endpoint.accept_continuous(&frame.samples);
                    if !was_speaking && endpoint.speech_started() {
                        let onset_rms = ptt_active_rms(endpoint.live_samples());
                        let (near_enough, rms_db) =
                            always_on::passes_proximity_gate(onset_rms, config.always_on_min_rms_db);
                        if !near_enough {
                            tracing::info!(
                                input_source = "always_on",
                                always_on_state = "listening",
                                vad_proximity_dropped = true,
                                rms_db = format!("{rms_db:.1}"),
                                min_rms_db = format!("{:.1}", config.always_on_min_rms_db),
                                "Always-On proximity gate dropped quiet/distant speech locally"
                            );
                            endpoint.reset();
                            continue;
                        }
                        if always_on::should_activate_cloud_and_capture(true, true) {
                            target = begin_capture(&app, "always_on");
                            if target.is_some() {
                                always_on_active_utterance = true;
                                rms_meter.reset();
                                level_at = Instant::now() - LEVEL_INTERVAL;
                                crate::os::live_capture::trigger_speech_onset_prestage(&app);
                                maybe_dispatch_partial(&mut partial_gate, &partials, endpoint.live_samples());
                            } else {
                                endpoint.reset();
                            }
                        }
                        continue;
                    }
                    match outcome {
                        Utterance::Speech(samples) => {
                            let active_rms = ptt_active_rms(&samples);
                            let (near_enough, rms_db) =
                                always_on::passes_proximity_gate(active_rms, config.always_on_min_rms_db);
                            if !near_enough {
                                tracing::info!(
                                    input_source = "always_on",
                                    always_on_state = "listening",
                                    vad_proximity_dropped = true,
                                    rms_db = format!("{rms_db:.1}"),
                                    min_rms_db = format!("{:.1}", config.always_on_min_rms_db),
                                    "Always-On proximity gate dropped quiet utterance locally"
                                );
                                partial_gate.reset_and_abort();
                                continue;
                            }
                            if let Some(guard_target) = begin_capture(&app, "always_on") {
                                let meta = capture_meta(None);
                                submit_recording(
                                    &app,
                                    &utterances,
                                    Some(guard_target),
                                    samples,
                                    meta,
                                    false,
                                    active_rms,
                                    always_on::InputSource::AlwaysOn,
                                    None,
                                    &mut rms_meter,
                                );
                            }
                            continue;
                        }
                        _ => continue,
                    }
                } else if let Some(tail) = wake.accept(&frame.samples) {
                    tracing::debug!("Chief wake word detected");
                    partial_gate.reset_and_abort();
                    // Keep capturing on the already-open cpal stream for 0ms first-word latency;
                    // VpioUnit opens seamlessly in parallel with STT + Anthropic once speech ends.
                    target = begin_capture(&app, "wake_word");
                    if target.is_none() {
                        continue;
                    }
                    rms_meter.reset();
                    level_at = Instant::now() - LEVEL_INTERVAL;
                    endpoint.reset_with_grace(DEFAULT_GRACE_MS);
                    endpoint.accept(&tail)
                } else {
                    continue;
                };

                let event = if reflex_finish.swap(false, Ordering::AcqRel)
                    && matches!(target, Some(Target::Turn(_)))
                    && endpoint.speech_started()
                {
                    endpoint.finish_now()
                } else {
                    event
                };
                match event {
                    Utterance::Waiting => {}
                    Utterance::Empty => {
                        tracing::info!(reason = "no_speech", "capture_window_expired");
                        let was_barge_in = matches!(target, Some(Target::BargeIn));
                        if was_barge_in {
                            barge_in_busy.store(false, Ordering::Release);
                        }
                        if in_followup {
                            in_followup = false;
                            if let Some(m) = followup_metrics.take() {
                                m.log_followup_end("timeout");
                            }
                            hud::emit(&app, ChiefEvent::FollowUp { active: false });
                        }
                        followup_deadline = None;
                        utterance_followup_deadline = None;
                        partial_gate.reset_and_abort();
                        finish_capture(&app, target.take(), &mut rms_meter);
                        wake.reset();
                        if was_barge_in {
                            crate::brain::steer::unfreeze_after_false_positive(Some(&app));
                        }
                    }
                    Utterance::Speech(samples) => {
                        let was_in_followup = in_followup;
                        if in_followup {
                            in_followup = false;
                            if let Some(m) = followup_metrics.take() {
                                m.log_followup_end("speech_detected");
                            }
                            hud::emit(&app, ChiefEvent::FollowUp { active: false });
                        }
                        let is_turn = matches!(target, Some(Target::Turn(_)));
                        let source = if std::mem::take(&mut always_on_active_utterance) {
                            always_on::InputSource::AlwaysOn
                        } else {
                            always_on::InputSource::Hotkey
                        };
                        let rec_deadline = if source == always_on::InputSource::Hotkey {
                            utterance_followup_deadline
                                .take()
                                .or(if was_in_followup { followup_deadline } else { None })
                        } else {
                            utterance_followup_deadline = None;
                            None
                        };
                        followup_deadline = None;
                        partial_gate.reset_and_abort();
                        let meta = capture_meta(None);
                        let active_rms = ptt_active_rms(&samples);
                        if source == always_on::InputSource::AlwaysOn {
                            let (near_enough, rms_db) =
                                always_on::passes_proximity_gate(active_rms, config.always_on_min_rms_db);
                            if !near_enough {
                                tracing::info!(
                                    input_source = "always_on",
                                    always_on_state = "listening",
                                    vad_proximity_dropped = true,
                                    rms_db = format!("{rms_db:.1}"),
                                    min_rms_db = format!("{:.1}", config.always_on_min_rms_db),
                                    "Always-On proximity gate dropped quiet speech before STT"
                                );
                                bill_abandoned_cloud(&app, partial_gate.cloud.as_deref());
                                finish_capture(&app, target.take(), &mut rms_meter);
                                wake.reset();
                                endpoint.reset();
                                continue;
                            }
                        }
                        if is_turn && config.tts_active() {
                            playback.prewarm_sidecar();
                        }
                        submit_recording(
                            &app,
                            &utterances,
                            target.take(),
                            samples,
                            meta,
                            false,
                            active_rms,
                            source,
                            rec_deadline,
                            &mut rms_meter,
                        );
                        barge_in_gate.reset();
                        wake.reset();
                        endpoint.reset();
                        if is_turn && config.tts_active() {
                            // Open session-scoped VoiceProcessingIO NOW while Whisper + Anthropic
                            // run (~700-900ms overlap) so Speaking and FollowUp have 0ms open lag!
                            ensure_duplex(
                                &mut duplex,
                                &mut cpal_stream,
                                &playback,
                                &vpio_mic_tx,
                                &vpio_mic_rx,
                                &frames_rx,
                            );
                            vpio_bypassed = true;
                        }
                    }
                }
            }
        }
    }
}

fn emit_level_throttled(
    app: &AppHandle,
    meter: &mut RmsMeter,
    samples: &[f32],
    last_emit: &mut Instant,
) {
    let level = meter.update_samples(samples);
    if last_emit.elapsed() >= LEVEL_INTERVAL {
        hud::emit_audio_level(app, level);
        *last_emit = Instant::now();
    }
}

fn maybe_dispatch_partial(
    gate: &mut PartialGate,
    partials: &Sender<PartialRequest>,
    samples: &[f32],
) {
    if let Some(cloud) = &gate.cloud {
        cloud.feed(gate.generation.load(Ordering::Acquire), samples);
    }
    let Some((generation, cancel)) = gate.try_claim(samples.len(), Instant::now()) else {
        return;
    };
    let slice = if samples.len() > PARTIAL_MAX_SAMPLES {
        &samples[samples.len() - PARTIAL_MAX_SAMPLES..]
    } else {
        samples
    };
    let req = PartialRequest {
        generation,
        samples: slice.to_vec(),
        cancel,
    };
    if partials.try_send(req).is_err() {
        gate.release_claim();
    }
}

fn should_abort_confirm_target(target: Option<&Target>, id: &str) -> bool {
    matches!(target, Some(Target::Confirmation(current)) if current == id)
}

fn capture_meta(duplex: Option<&VpioUnit>) -> CaptureMeta {
    if let Some(unit) = duplex {
        let (hw_rate, channels, format_flags) = unit.input_format_info();
        CaptureMeta {
            source: "vpio",
            hw_rate,
            channels,
            format_flags,
        }
    } else {
        CaptureMeta {
            source: "cpal",
            hw_rate: 48_000,
            channels: 1,
            format_flags: 0x9,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn submit_recording(
    app: &AppHandle,
    utterances: &Sender<Recording>,
    target: Option<Target>,
    samples: Vec<f32>,
    meta: CaptureMeta,
    whisper_mode: bool,
    ptt_active_rms: f32,
    input_source: always_on::InputSource,
    followup_deadline: Option<Instant>,
    rms_meter: &mut RmsMeter,
) {
    let state = app.state::<AppState>();
    state.set_followup_waiting(false);
    let stop_generation = state.stop_generation();
    if let Some(target) = target {
        rms_meter.reset();
        hud::emit_audio_level(app, 0.0);
        hud::emit(app, ChiefEvent::VoiceCapture { active: false });
        if let Target::Confirmation(id) = &target {
            hud::emit(
                app,
                ChiefEvent::ConfirmStatus {
                    id: id.clone(),
                    listening: false,
                    hint: None,
                },
            );
        }
        if let Err(TrySendError::Full(recording) | TrySendError::Disconnected(recording)) =
            utterances.try_send(Recording {
                target,
                samples,
                meta,
                whisper_mode,
                ptt_active_rms,
                input_source,
                followup_deadline,
                stop_generation,
            })
        {
            finish_capture(app, Some(recording.target), rms_meter);
        }
    }
}

pub(crate) fn publish_always_on(app: &AppHandle, st: always_on::AlwaysOnState) {
    tracing::info!(
        always_on_state = st.as_str(),
        always_on_paused_reason = st.paused_reason(),
        "Always-On state updated"
    );
    hud::emit(
        app,
        ChiefEvent::AlwaysOn {
            state: st.ui_state(),
            reason: (st.paused_reason() != "none").then(|| st.paused_reason()),
        },
    );
}

fn poll_always_on_listening(
    app: &AppHandle,
    always_on_enabled: bool,
    last_call_poll: &mut Instant,
) -> bool {
    if !always_on_enabled {
        return false;
    }
    if last_call_poll.elapsed() >= Duration::from_secs(2) {
        *last_call_poll = Instant::now();
        let call_active = always_on::detect_active_call();
        let changed = always_on::shared_runtime()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .on_call_status(call_active);
        if let Some(new_state) = changed {
            publish_always_on(app, new_state);
        }
    }
    app.state::<AppState>().phase() == Phase::Idle
        && !app.state::<Confirmations>().any_pending()
        && always_on::shared_runtime()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .state
            .is_listening()
}

fn begin_barge_in_capture(app: &AppHandle) -> Option<Target> {
    let state = app.state::<AppState>();
    if !state.mic_enabled() {
        return None;
    }
    crate::show_hud(app);
    hud::emit(app, ChiefEvent::VoiceCapture { active: true });
    crate::os::cue(false);
    Some(Target::BargeIn)
}

fn begin_capture(app: &AppHandle, reason: &str) -> Option<Target> {
    let state = app.state::<AppState>();
    if !state.mic_enabled() {
        return None;
    }
    let target = if let Some(id) = app.state::<Confirmations>().latest_id() {
        hud::emit(
            app,
            ChiefEvent::ConfirmStatus {
                id: id.clone(),
                listening: true,
                hint: None,
            },
        );
        Target::Confirmation(id)
    } else {
        let generation = state.stop_generation();
        let (guard, generation) = match state.turn.clone().try_lock_owned() {
            Ok(guard) => (guard, generation),
            Err(_) => {
                let generation = crate::interrupt_turn(app, reason);
                // Bounded: an interrupted turn that never lets go must not freeze the mic loop.
                match lock_turn_within(&state.turn, TURN_RELEASE_WAIT) {
                    Some(guard) => (guard, generation),
                    None => {
                        tracing::warn!(reason, wait_ms = TURN_RELEASE_WAIT.as_millis() as u64, "capture_refused cause=turn_still_running");
                        return None;
                    }
                }
            }
        };
        let is_followup = reason == "follow_up";
        state.set_followup_waiting(is_followup);
        if !state.begin_capture(generation) {
            state.set_followup_waiting(false);
            tracing::info!(reason, phase = ?state.phase(), "capture_refused cause=state_changed");
            return None;
        }
        // In silent follow-up waiting, defer the 2 fps screen sampler until actual speech onset
        // so long open sessions consume zero screen-capture CPU/GPU and zero cloud STT cost.
        if !is_followup {
            crate::os::live_capture::start_frame_sampler(app);
        }
        crate::show_hud(app);
        if !is_followup {
            hud::emit_state(app, Phase::Listening);
        }
        Target::Turn(guard)
    };
    hud::emit(app, ChiefEvent::VoiceCapture { active: true });
    if reason != "follow_up" {
        crate::os::cue(false);
    }
    Some(target)
}

const TURN_RELEASE_WAIT: Duration = Duration::from_secs(3);

/// A held hotkey streams to the cloud only once it outlasts a short tap: a tap hands the audio
/// to the VAD endpoint, which streams from speech onset, so a socket opened at the key press
/// would only be abandoned. The held buffer keeps the pre-roll, so nothing is lost.
fn held_streams_to_cloud(push_started_at: Option<Instant>) -> bool {
    push_started_at.is_some_and(|started| started.elapsed() >= SHORT_TAP_MAX)
}

fn lock_turn_within(
    turn: &Arc<tokio::sync::Mutex<()>>,
    wait: Duration,
) -> Option<tokio::sync::OwnedMutexGuard<()>> {
    let deadline = Instant::now() + wait;
    loop {
        if let Ok(guard) = turn.clone().try_lock_owned() {
            return Some(guard);
        }
        if Instant::now() >= deadline {
            return None;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// A HUD mic click opens a window the user asked for on purpose, so it gets the follow-up
/// window's length rather than the 2.5 s wake-word grace.
fn hud_barge_in_grace_ms(followup_secs: u64) -> u32 {
    (followup_secs.clamp(5, 30) * 1000) as u32
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TargetKind {
    Turn,
    Confirmation,
    BargeIn,
}

fn target_kind(target: &Target) -> TargetKind {
    match target {
        Target::Turn(_) => TargetKind::Turn,
        Target::Confirmation(_) => TargetKind::Confirmation,
        Target::BargeIn => TargetKind::BargeIn,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EndCaptureAction {
    Submit,
    Close,
    Ignore,
}

fn end_capture_action(target: Option<TargetKind>, speech_started: bool) -> EndCaptureAction {
    match (target, speech_started) {
        (Some(TargetKind::Turn), true) => EndCaptureAction::Submit,
        (Some(TargetKind::Turn | TargetKind::Confirmation), false) => EndCaptureAction::Close,
        _ => EndCaptureAction::Ignore,
    }
}

/// Suppresses 28 Hz HUD audio-level IPC while an open follow-up session is silently waiting.
pub(crate) fn should_emit_audio_level(in_followup: bool, speech_started: bool) -> bool {
    !in_followup || speech_started
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FollowUpPushRelease {
    CloseSession,
    SubmitPtt,
    StartHandsFreeVad,
}

pub(crate) fn followup_push_release_action(
    started_in_silent_followup: bool,
    was_short_tap: bool,
) -> FollowUpPushRelease {
    match (started_in_silent_followup, was_short_tap) {
        (true, true) => FollowUpPushRelease::CloseSession,
        (false, true) => FollowUpPushRelease::StartHandsFreeVad,
        (_, false) => FollowUpPushRelease::SubmitPtt,
    }
}

fn finish_capture(app: &AppHandle, target: Option<Target>, rms_meter: &mut RmsMeter) {
    app.state::<AppState>().set_followup_waiting(false);
    if let Some(target) = target {
        rms_meter.reset();
        hud::emit_audio_level(app, 0.0);
        hud::emit(app, ChiefEvent::VoiceCapture { active: false });
        if let Target::Confirmation(id) = &target {
            hud::emit(
                app,
                ChiefEvent::ConfirmStatus {
                    id: id.clone(),
                    listening: false,
                    hint: None,
                },
            );
        }
        let state = app.state::<AppState>();
        if matches!(target, Target::Turn(_))
            && state.phase() == Phase::Listening
            && state.transition_in_turn(Phase::Idle).is_ok()
        {
            hud::emit_state(app, Phase::Idle);
            crate::tray::refresh(app);
        }
    }
}

fn publish_mic(app: &AppHandle, enabled: bool) {
    app.state::<AppState>().set_mic_enabled(enabled);
    hud::emit(app, ChiefEvent::Mic { enabled });
    crate::tray::refresh(app);
}

const MAX_CONSECUTIVE_STT_ERRORS: u32 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SttDropReason {
    ShortBurst,
    EmptyTranscript,
    SttError,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FollowUpReopenDecision {
    Reopen { remaining_ms: u32 },
    Close(&'static str),
}

/// Pure decision for whether an open follow-up session should re-arm after a non-actionable
/// utterance (cough / sigh / short burst / transient STT error) without extending the safety fuse.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decide_followup_reopen(
    followup_deadline: Option<Instant>,
    now: Instant,
    reason: SttDropReason,
    consecutive_stt_errors: &mut u32,
    cancelled: bool,
    mic_enabled: bool,
    generation_matches: bool,
    configured_followup_secs: u64,
) -> FollowUpReopenDecision {
    if cancelled || !mic_enabled || !generation_matches {
        *consecutive_stt_errors = 0;
        return FollowUpReopenDecision::Close("cancelled");
    }
    if configured_followup_secs == 0 {
        *consecutive_stt_errors = 0;
        return FollowUpReopenDecision::Close("disabled");
    }
    let Some(deadline) = followup_deadline else {
        *consecutive_stt_errors = 0;
        return FollowUpReopenDecision::Close("not_in_followup");
    };
    match reason {
        SttDropReason::SttError => {
            *consecutive_stt_errors = consecutive_stt_errors.saturating_add(1);
            if *consecutive_stt_errors >= MAX_CONSECUTIVE_STT_ERRORS {
                *consecutive_stt_errors = 0;
                return FollowUpReopenDecision::Close("stt_error_limit");
            }
        }
        SttDropReason::ShortBurst | SttDropReason::EmptyTranscript => {
            *consecutive_stt_errors = 0;
        }
    }
    let remaining_ms = deadline.saturating_duration_since(now).as_millis();
    if remaining_ms == 0 {
        *consecutive_stt_errors = 0;
        return FollowUpReopenDecision::Close("deadline_expired");
    }
    let capped = remaining_ms.min(u128::from(u32::MAX)) as u32;
    FollowUpReopenDecision::Reopen { remaining_ms: capped }
}

fn finish_or_reopen_followup(
    app: &AppHandle,
    mic_ctrl: &Sender<Control>,
    recording: Recording,
    reason: SttDropReason,
    consecutive_stt_errors: &mut u32,
) {
    let mut dummy_meter = RmsMeter::default();
    let is_confirm = matches!(recording.target, Target::Confirmation(_));
    let is_turn = matches!(recording.target, Target::Turn(_));
    let state = app.state::<AppState>();
    let configured_secs = app
        .state::<crate::config::LiveConfig>()
        .get()
        .audio
        .voice_followup_secs;
    let decision = if is_turn {
        decide_followup_reopen(
            recording.followup_deadline,
            Instant::now(),
            reason,
            consecutive_stt_errors,
            state.cancel.load(Ordering::Acquire),
            state.mic_enabled(),
            state.stop_generation() == recording.stop_generation,
            configured_secs,
        )
    } else {
        FollowUpReopenDecision::Close("non_turn")
    };
    // Releases Turn mutex and returns AppState to Idle (stopping any active 2 fps live_capture).
    finish_capture(app, Some(recording.target), &mut dummy_meter);
    match decision {
        FollowUpReopenDecision::Reopen { remaining_ms } => {
            if let Some(deadline) = recording.followup_deadline {
                tracing::info!(
                    reason = ?reason,
                    remaining_ms,
                    "Reopening open follow-up session after non-actionable utterance"
                );
                let _ = mic_ctrl.send(Control::FollowUp {
                    grace_ms: remaining_ms,
                    metrics: None,
                    deadline: Some(deadline),
                    expected_generation: Some(recording.stop_generation),
                });
            }
        }
        FollowUpReopenDecision::Close(why) => {
            if why == "stt_error_limit" {
                tracing::warn!(
                    max_errors = MAX_CONSECUTIVE_STT_ERRORS,
                    "Closing open follow-up session after repeated STT errors"
                );
            }
            if !is_confirm {
                let _ = mic_ctrl.send(Control::EndVoiceSession);
            }
        }
    }
}

enum SttWork {
    Final(Recording),
    Partial(PartialRequest),
}

#[allow(clippy::too_many_arguments)]
fn transcribe(
    app: AppHandle,
    models: Models,
    whisper_model: Option<String>,
    asr_backend: String,
    prompt: String,
    language: String,
    live_partials: bool,
    recordings: Receiver<Recording>,
    partials: Receiver<PartialRequest>,
    partial_in_flight: Arc<AtomicBool>,
    partial_generation: Arc<AtomicU64>,
    playback: Playback,
    mic_ctrl: Sender<Control>,
    reflex_finish: Arc<AtomicBool>,
    barge_in_busy: Arc<AtomicBool>,
    cloud: Option<Arc<stt_cloud::CloudStt>>,
) {
    let mut whisper = None;
    let mut consecutive_stt_errors: u32 = 0;
    loop {
        let work = if whisper.is_some() {
            crossbeam_channel::select_biased! {
                recv(recordings) -> msg => match msg {
                    Ok(rec) => SttWork::Final(rec),
                    Err(_) => return,
                },
                recv(partials) -> msg => match msg {
                    Ok(part) => SttWork::Partial(part),
                    Err(_) => return,
                },
                default(Duration::from_secs(20)) => {
                    whisper = None;
                    continue;
                }
            }
        } else {
            crossbeam_channel::select_biased! {
                recv(recordings) -> msg => match msg {
                    Ok(rec) => SttWork::Final(rec),
                    Err(_) => return,
                },
                recv(partials) -> msg => match msg {
                    Ok(part) => SttWork::Partial(part),
                    Err(_) => return,
                },
            }
        };

        let state = app.state::<AppState>();
        match work {
            SttWork::Partial(req) => {
                let _guard = InFlightGuard(partial_in_flight.clone());
                if !live_partials
                    || req.cancel.load(Ordering::Acquire)
                    || state.cancel.load(Ordering::Acquire)
                    || !state.mic_enabled()
                    || partial_generation.load(Ordering::Acquire) != req.generation
                {
                    continue;
                }
                if asr_backend == "sherpa-onnx" {
                    continue;
                }
                if whisper.is_none() {
                    match whisper_model_path(&models, whisper_model.as_deref())
                        .and_then(|path| stt::Whisper::open(&path, &language))
                    {
                        Ok(w) => whisper = Some(w),
                        Err(error) => {
                            tracing::debug!(%error, "Whisper unavailable for partial");
                            continue;
                        }
                    }
                }
                if req.cancel.load(Ordering::Acquire)
                    || partial_generation.load(Ordering::Acquire) != req.generation
                {
                    continue;
                }
                let whisper_ref = whisper.as_ref().expect("Whisper initialized");
                let dynamic_prompt = build_whisper_prompt(&prompt);
                if let Ok(raw) =
                    whisper_ref.transcribe_partial(&req.samples, &dynamic_prompt, req.cancel.clone())
                {
                    if req.cancel.load(Ordering::Acquire)
                        || state.cancel.load(Ordering::Acquire)
                        || partial_generation.load(Ordering::Acquire) != req.generation
                    {
                        continue;
                    }
                    let cleaned = clean_partial(&raw);
                    if !cleaned.is_empty() {
                        tracing::info!(partial_transcript = %cleaned, "stt_partial_transcript");
                        hud::emit_partial_transcript(&app, cleaned.to_owned());
                        let short_reflex = crate::brain::steer::is_short_reflex_command(cleaned);
                        if !crate::brain::steer::handle_partial_transcript_reflex(&app, cleaned) {
                            crate::brain::steer::observe_partial_for_fast_path(&app, cleaned);
                        }
                        if short_reflex {
                            reflex_finish.store(true, Ordering::Release);
                        }
                    }
                }
            }
            SttWork::Final(recording) => {
                let mut dummy_meter = RmsMeter::default();
                let is_confirm = matches!(recording.target, Target::Confirmation(_));
                let is_barge_in = matches!(recording.target, Target::BargeIn);
                if state.cancel.load(Ordering::Acquire) || !state.mic_enabled() {
                    consecutive_stt_errors = 0;
                    bill_abandoned_cloud(&app, cloud.as_deref());
                    if is_barge_in {
                        barge_in_busy.store(false, Ordering::Release);
                        crate::brain::steer::unfreeze_after_false_positive(Some(&app));
                    }
                    finish_capture(&app, Some(recording.target), &mut dummy_meter);
                    let _ = mic_ctrl.send(Control::EndVoiceSession);
                    continue;
                }
                let dynamic_prompt;
                let decode_prompt = if is_confirm {
                    CONFIRM_WHISPER_PROMPT
                } else if is_barge_in {
                    dynamic_prompt = format!("{prompt}. {BARGE_IN_WHISPER_PROMPT}");
                    &dynamic_prompt
                } else {
                    dynamic_prompt = build_whisper_prompt(&prompt);
                    &dynamic_prompt
                };
                let prepared_samples = stt::prepare_stt_pcm(&recording.samples);
                if matches!(recording.target, Target::Turn(_)) {
                    if let Ok(voiced) = kws_vad::voiced_ms(&models, &prepared_samples) {
                        if voiced < kws_vad::MIN_VOICED_MS {
                            tracing::info!(voiced_ms = voiced, "stt_rejected_short_burst");
                            bill_abandoned_cloud(&app, cloud.as_deref());
                            finish_or_reopen_followup(
                                &app,
                                &mic_ctrl,
                                recording,
                                SttDropReason::ShortBurst,
                                &mut consecutive_stt_errors,
                            );
                            continue;
                        }
                    }
                }
                let saved = stt::save_last_utterance(&prepared_samples)
                    .inspect_err(|error| tracing::warn!(%error, "Could not rotate last utterance WAV"))
                    .is_ok();
                let wav_dumped = stt::maybe_dump_stt_wav(&prepared_samples) || saved;
                let _ = reflex_finish.swap(false, Ordering::AcqRel);
                metrics::log_stt_capture_stats(
                    recording.meta.source,
                    recording.meta.hw_rate,
                    recording.meta.channels,
                    recording.meta.format_flags,
                    &prepared_samples,
                    recording
                        .samples
                        .iter()
                        .fold(0.0_f32, |peak, sample| peak.max(sample.abs())),
                    wav_dumped,
                    recording.whisper_mode,
                    recording.ptt_active_rms,
                );
                let mut run = || -> Result<String> {
                    if asr_backend == "sherpa-onnx" {
                        let fallback = stt::SherpaFallback::open(&models)?;
                        return Ok(fallback.transcribe(
                            &prepared_samples,
                            &hotwords::live_hotwords_payload(),
                        ));
                    }
                    if whisper.is_none() {
                        match whisper_model_path(&models, whisper_model.as_deref())
                            .and_then(|path| stt::Whisper::open(&path, &language))
                        {
                            Ok(w) => whisper = Some(w),
                            Err(error) => {
                                tracing::warn!(%error, "Whisper unavailable; falling back to sherpa-onnx");
                                let fallback = stt::SherpaFallback::open(&models)?;
                                return Ok(fallback.transcribe(
                                    &prepared_samples,
                                    &hotwords::live_hotwords_payload(),
                                ));
                            }
                        }
                    }
                    let whisper = whisper.as_ref().expect("Whisper initialized");
                    whisper.transcribe_prepared(&prepared_samples, decode_prompt, state.cancel.clone())
                };
                let stt_started = Instant::now();
                let brain = app.try_state::<Brain>();
                let cloud_attempt = match (&cloud, &recording.target) {
                    (Some(cloud), Target::Turn(_) | Target::BargeIn) => {
                        if let Some(brain) = &brain {
                            cloud.set_over_soft_cap(brain.over_soft_cap_blocking());
                        }
                        Some(cloud.finish(&recording.samples))
                    }
                    (Some(cloud), _) => {
                        cloud.abort();
                        None
                    }
                    _ => None,
                };
                let billed_sec = match &cloud_attempt {
                    Some(Ok(heard)) => heard.audio_sec,
                    Some(Err(billed)) => *billed,
                    None => 0.0,
                };
                let (stt_provider, result, stt_audio_sec) = match (&cloud, cloud_attempt) {
                    (Some(cloud), Some(Ok(heard))) => (cloud.provider(), Ok(heard.text), heard.audio_sec),
                    _ => (
                        if asr_backend == "sherpa-onnx" { "sherpa-onnx" } else { "local" },
                        run(),
                        prepared_samples.len() as f64 / f64::from(capture::RATE),
                    ),
                };
                let stt_final_ms = stt_started.elapsed().as_millis() as u64;
                let cost_usd = match (&brain, &cloud) {
                    (Some(brain), Some(cloud)) if billed_sec > 0.0 => {
                        match brain.record_stt_blocking(cloud.provider(), billed_sec, cloud.keyterms_active()) {
                            Ok(charge) => {
                                cloud.set_over_soft_cap(charge.over_soft_cap);
                                charge.cost_usd
                            }
                            Err(error) => {
                                tracing::warn!(%error, "Could not record STT spend");
                                0.0
                            }
                        }
                    }
                    _ => 0.0,
                };
                let text = match result {
                    Ok(text) if !state.cancel.load(Ordering::Acquire) && state.mic_enabled() => {
                        text
                    }
                    Err(error) if !state.cancel.load(Ordering::Acquire) => {
                        tracing::warn!(%error, "Chief could not transcribe the utterance");
                        if is_barge_in {
                            barge_in_busy.store(false, Ordering::Release);
                            crate::brain::steer::unfreeze_after_false_positive(Some(&app));
                        }
                        finish_or_reopen_followup(
                            &app,
                            &mic_ctrl,
                            recording,
                            SttDropReason::SttError,
                            &mut consecutive_stt_errors,
                        );
                        continue;
                    }
                    _ => {
                        consecutive_stt_errors = 0;
                        if is_barge_in {
                            barge_in_busy.store(false, Ordering::Release);
                            crate::brain::steer::unfreeze_after_false_positive(Some(&app));
                        }
                        finish_capture(&app, Some(recording.target), &mut dummy_meter);
                        if !is_confirm {
                            let _ = mic_ctrl.send(Control::EndVoiceSession);
                        }
                        continue;
                    }
                };
                let raw_transcript = text.clone();
                let had_explicit_wake = always_on::has_explicit_wake_word(&raw_transcript);
                let text = if is_confirm {
                    clean_partial(&text)
                } else {
                    strip_wake_prefix(&text)
                };
                metrics::log_stt_final(stt_provider, stt_final_ms, stt_audio_sec, cost_usd, text);
                if text.is_empty() {
                    if is_barge_in {
                        barge_in_busy.store(false, Ordering::Release);
                        crate::brain::steer::unfreeze_after_false_positive(Some(&app));
                    }
                    finish_or_reopen_followup(
                        &app,
                        &mic_ctrl,
                        recording,
                        SttDropReason::EmptyTranscript,
                        &mut consecutive_stt_errors,
                    );
                    continue;
                }
                consecutive_stt_errors = 0;
                match recording.target {
                    Target::Confirmation(id) => {
                        Brain::resolve_voice(&app, &id, text);
                    }
                    Target::BargeIn => {
                        barge_in_busy.store(false, Ordering::Release);
                        resolve_barge_in_transcript(&app, &playback, text);
                        let _ = mic_ctrl.send(Control::EndVoiceSession);
                    }
                    Target::Turn(guard) => {
                        let input_source = recording.input_source;
                        let mut conversation_mode = false;
                        if input_source == always_on::InputSource::AlwaysOn {
                            let now = Instant::now();
                            let confirm_pending = app.state::<Confirmations>().any_pending();
                            let awaiting_answer = app.state::<Brain>().awaiting_answer_now();
                            let (verdict, budget_tripped, ao_state) = {
                                let mut rt = always_on::shared_runtime()
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner());
                                let verdict = rt.filter.evaluate(
                                    &raw_transcript,
                                    confirm_pending,
                                    awaiting_answer,
                                    now,
                                );
                                let mut tripped = false;
                                if matches!(verdict, always_on::Layer1Verdict::Drop { .. }) {
                                    rt.ambient_ctx.push(&raw_transcript, true, now);
                                    if rt.budget_guard.record(stt_audio_sec, true, now) {
                                        tripped = rt.pause_for_budget();
                                    }
                                }
                                (verdict, tripped, rt.state)
                            };
                            if budget_tripped {
                                publish_always_on(&app, ao_state);
                                hud::emit(
                                    &app,
                                    ChiefEvent::Notice {
                                        text: "Always-On на паузе: много фоновой речи.".into(),
                                    },
                                );
                            }
                            match verdict {
                                always_on::Layer1Verdict::Drop {
                                    layer,
                                    conversation_mode: conv_mode,
                                } => {
                                    tracing::info!(
                                        input_source = input_source.as_str(),
                                        always_on_state = ao_state.as_str(),
                                        always_on_paused_reason = ao_state.paused_reason(),
                                        vad_proximity_dropped = false,
                                        conversation_mode = conv_mode,
                                        side_talk_layer = layer,
                                        ambient_ctx_turns = 0usize,
                                        "Always-On Layer-1 side_talk filtered silently"
                                    );
                                    finish_capture(&app, Some(Target::Turn(guard)), &mut dummy_meter);
                                    let _ = mic_ctrl.send(Control::EndVoiceSession);
                                    continue;
                                }
                                always_on::Layer1Verdict::Pass {
                                    conversation_mode: conv_mode,
                                    ..
                                } => {
                                    conversation_mode = conv_mode;
                                }
                            }
                        }
                        let whisper_mode = recording.whisper_mode;
                        let tts_enabled = app
                            .state::<crate::config::LiveConfig>()
                            .get()
                            .tts_enabled();
                        let voice = if whisper_mode || !tts_enabled {
                            None
                        } else {
                            crate::os::cue(true);
                            let metrics = Arc::new(VoiceTurnMetrics::start());
                            Some(playback.turn(app.clone(), state.cancel.clone(), metrics))
                        };
                        let app = app.clone();
                        let text = text.to_owned();
                        tauri::async_runtime::spawn(async move {
                            if let Err(error) = app
                                .state::<Brain>()
                                .submit_voice_with_source(
                                    &app,
                                    text,
                                    guard,
                                    voice,
                                    whisper_mode,
                                    input_source,
                                    had_explicit_wake,
                                    conversation_mode,
                                    stt_audio_sec,
                                )
                                .await
                            {
                                tracing::debug!(%error, "Chief voice turn finished with an error");
                            }
                        });
                    }
                }
            }
        }
    }
}

fn bill_abandoned_cloud(app: &AppHandle, cloud: Option<&stt_cloud::CloudStt>) {
    let billed = cloud.map_or(0.0, |c| c.abandon());
    bill_cloud_seconds(app, cloud, billed);
}

fn bill_cloud_seconds(app: &AppHandle, cloud: Option<&stt_cloud::CloudStt>, billed: f64) {
    let Some(cloud) = cloud else { return };
    if billed <= 0.0 {
        return;
    }
    if let Some(brain) = app.try_state::<Brain>() {
        match brain.record_stt_blocking(cloud.provider(), billed, cloud.keyterms_active()) {
            Ok(charge) => cloud.set_over_soft_cap(charge.over_soft_cap),
            Err(error) => tracing::warn!(%error, "Could not record STT spend"),
        }
    }
}

pub(crate) fn merge_barge_in_continuation(prefix: &str, tail: &str) -> String {
    let head = prefix.trim();
    let cont = tail.trim();
    if head.is_empty() {
        return cont.to_owned();
    }
    if cont.is_empty() {
        return head.to_owned();
    }
    if cont.to_lowercase().starts_with(&head.to_lowercase()) {
        return cont.to_owned();
    }
    format!("{head} {cont}")
}

fn dispatch_barge_in_turn(app: &AppHandle, playback: &Playback, text: &str) {
    let merged_from = app
        .state::<AppState>()
        .take_mergeable_thinking_prompt(Instant::now());
    let (reason, prompt) = match merged_from {
        Some(prev_prompt) => {
            let combined = merge_barge_in_continuation(&prev_prompt, text);
            tracing::info!(
                prev_prompt = %prev_prompt,
                tail = %text,
                merged_prompt = %combined,
                "voice_barge_in_thinking_merged"
            );
            ("voice_barge_in_merge", combined)
        }
        None => ("voice_barge_in", text.to_owned()),
    };
    playback.halt_now();
    crate::interrupt_turn(app, reason);
    start_voice_turn_from_text(app, prompt, playback.clone());
}

fn resolve_barge_in_transcript(app: &AppHandle, playback: &Playback, text: &str) {
    use crate::brain::steer::{classify_barge_in_transcript, BargeInCommand};
    match classify_barge_in_transcript(text) {
        BargeInCommand::Stop => {
            tracing::info!(utterance = %text, "Voice barge-in stop resolved");
            playback.halt_now();
            crate::os::overlay::clear_overlay(app);
            crate::brain::steer::clear_steer_waiter();
            crate::brain::steer::clear_partial_fast_path_state();
            crate::interrupt_turn(app, "voice_stop");
            hud::emit(
                app,
                ChiefEvent::Progress {
                    text: "Остановлено.".into(),
                },
            );
        }
        BargeInCommand::Undo => {
            tracing::info!(utterance = %text, "Voice barge-in undo resolved");
            playback.halt_now();
            crate::interrupt_turn(app, "voice_undo");
            let message = match crate::tools::sequence::undo_last_action() {
                Ok(message) => message,
                Err(error) => format!("Не удалось откатить: {error:#}"),
            };
            hud::emit(app, ChiefEvent::Progress { text: message });
        }
        BargeInCommand::Noise => {
            crate::brain::steer::unfreeze_after_false_positive(Some(app));
        }
        BargeInCommand::Steer => {
            if crate::brain::steer::try_deliver_steer(text) {
                tracing::info!(utterance = %text, "Voice barge-in text delivered as Job::Steer");
                let label = if crate::brain::steer::is_resume_utterance(text) {
                    "Продолжаю."
                } else {
                    "Принял корректировку."
                };
                hud::emit(app, ChiefEvent::Progress { text: label.into() });
            } else {
                dispatch_barge_in_turn(app, playback, text);
            }
        }
        BargeInCommand::NewTurn => {
            dispatch_barge_in_turn(app, playback, text);
        }
    }
}

fn start_voice_turn_from_text(app: &AppHandle, text: String, playback: Playback) {
    let app = app.clone();
    tauri::async_runtime::spawn(async move {
        let state = app.state::<AppState>();
        if !state.mic_enabled() {
            return;
        }
        let guard = state.turn.clone().lock_owned().await;
        let generation = state.stop_generation();
        if !state.begin_capture(generation) {
            return;
        }
        let tts_enabled = app
            .state::<crate::config::LiveConfig>()
            .get()
            .tts_enabled();
        let voice = if tts_enabled {
            let metrics = Arc::new(VoiceTurnMetrics::start());
            Some(playback.turn(app.clone(), state.cancel.clone(), metrics))
        } else {
            None
        };
        if let Err(error) = app
            .state::<Brain>()
            .submit_voice(&app, text, guard, voice, false)
            .await
        {
            tracing::debug!(%error, "Barge-in follow-up voice turn failed");
        }
    });
}

fn build_whisper_prompt(base: &str) -> String {
    let hint = hotwords::stt_prompt_hint();
    if hint.is_empty() {
        return base.to_owned();
    }
    let trimmed = base.trim_end();
    if trimmed.is_empty() {
        hint
    } else if trimmed.ends_with(['.', '!', '?']) {
        format!("{trimmed} {hint}.")
    } else {
        format!("{trimmed}. {hint}.")
    }
}

fn clean_partial(raw: &str) -> &str {
    let text = strip_wake_prefix(raw).trim();
    if text.is_empty()
        || (text.starts_with('[') && text.ends_with(']'))
        || (text.starts_with('(') && text.ends_with(')'))
    {
        return "";
    }
    text
}

fn strip_wake_prefix(text: &str) -> &str {
    let text = text.trim();
    for phrase in ["hey chief", "хей чиф", "эй чиф"] {
        let Some(prefix) = text.get(..phrase.len()) else {
            continue;
        };
        if prefix.to_lowercase() == phrase {
            let rest = &text[phrase.len()..];
            if rest.chars().next().is_none_or(|ch| !ch.is_alphanumeric()) {
                return rest.trim_start_matches(|ch: char| {
                    ch.is_whitespace() || matches!(ch, ',' | '.' | '!' | '?' | ':' | '…')
                });
            }
        }
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_short_tap_never_opens_a_cloud_socket_for_the_held_buffer() {
        assert!(!held_streams_to_cloud(None));
        assert!(!held_streams_to_cloud(Some(Instant::now())), "a tap is still a tap");
        assert!(held_streams_to_cloud(Some(Instant::now() - SHORT_TAP_MAX)), "a real hold streams with its pre-roll");
    }

    #[test]
    fn a_short_tap_streams_the_phrase_once_and_finish_reuses_that_socket() {
        // Live run 17:11:07: two sockets per phrase, the held-buffer one idling out unbilled.
        use std::sync::Mutex;
        struct Socket(Arc<Mutex<Vec<&'static str>>>);
        impl stt_cloud::Transport for Socket {
            fn send(&mut self, text: String) -> Result<()> {
                self.0.lock().unwrap().push(if text.contains("\"commit\":true") { "commit" } else { "audio" });
                Ok(())
            }
            fn recv(&mut self, _: Duration) -> Result<Option<String>> {
                Ok(Some(r#"{"message_type":"committed_transcript","text":"Запусти Notes"}"#.into()))
            }
            fn close(&mut self) {}
        }
        struct Connector(Arc<Mutex<Vec<&'static str>>>, std::sync::atomic::AtomicUsize);
        impl stt_cloud::Connector for Connector {
            fn connect(&self) -> Result<Box<dyn stt_cloud::Transport>> {
                self.1.fetch_add(1, Ordering::SeqCst);
                Ok(Box::new(Socket(self.0.clone())))
            }
        }
        let connector = Arc::new(Connector(Arc::default(), Default::default()));
        let cloud = Arc::new(stt_cloud::CloudStt::new("mock", connector.clone()));
        let mut gate = PartialGate::new(Arc::default(), Arc::default());
        gate.cloud = Some(cloud.clone());

        let held = vec![0.01_f32; capture::RATE as usize];
        cloud.feed(gate.generation.load(Ordering::Acquire), &held);
        assert_eq!(gate.restart_cloud(), 1.0, "the held stream is billed when dropped");

        let speech: Vec<f32> = (0..capture::RATE as usize).map(|i| (i % 97) as f32 / 200.0).collect();
        cloud.feed(gate.generation.load(Ordering::Acquire), &speech);
        let heard = cloud.finish(&speech).expect("transcript");
        assert_eq!(heard.text, "Запусти Notes");
        assert_eq!(connector.1.load(Ordering::SeqCst), 2, "one socket for the held stream, one for the phrase, no resend");
        assert_eq!(cloud.abandon(), 0.0, "no second socket left streaming until it idles out");
    }

    #[test]
    fn interrupted_turn_returns_the_mic_to_listening_for_the_next_phrase() {
        // 16:33:48: the HUD mic barge-in opened a 2.5 s window; a click inside it muted Chief.
        assert!(hud_barge_in_grace_ms(5) >= 5000, "the window outlasts the wake-word grace");
        assert_eq!(hud_barge_in_grace_ms(60), 30_000);
        assert_eq!(end_capture_action(Some(TargetKind::Turn), true), EndCaptureAction::Submit);
        assert_eq!(end_capture_action(Some(TargetKind::Turn), false), EndCaptureAction::Close);
        assert_eq!(end_capture_action(None, false), EndCaptureAction::Ignore);
        assert_eq!(end_capture_action(Some(TargetKind::BargeIn), true), EndCaptureAction::Ignore);

        let turn = Arc::new(tokio::sync::Mutex::new(()));
        let held = turn.clone().try_lock_owned().unwrap();
        let started = Instant::now();
        assert!(lock_turn_within(&turn, Duration::from_millis(40)).is_none(), "a stuck turn cannot freeze the loop");
        assert!(started.elapsed() < Duration::from_millis(500));
        let releaser = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            drop(held);
        });
        assert!(lock_turn_within(&turn, Duration::from_secs(2)).is_some(), "an interrupted turn hands over the lock");
        releaser.join().unwrap();
    }

    fn min_silence_ms(configured: u32) -> u32 {
        std::env::var("CHIEF_MIN_SILENCE_MS")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(configured)
    }

    #[test]
    #[ignore = "needs ~/.chief/voice_fixtures and the installed Whisper and Silero models"]
    fn replay_voice_fixture_through_the_production_pipeline() {
        let config = crate::config::Config::load().audio;
        let fixture = std::env::var("CHIEF_FIXTURE").map(std::path::PathBuf::from).unwrap_or_else(|_| {
            crate::config::Config::chief_dir().join("voice_fixtures/01_mixed_commands.wav")
        });
        let (rate, raw) = stt::read_wav_mono(&fixture).unwrap();
        let mut resampler = capture::Resampler::new(rate, capture::RATE);
        let mut pcm = Vec::with_capacity(raw.len());
        for sample in raw {
            resampler.push(sample, |value| pcm.push(value));
        }
        let models = Models::from_config();
        let mut endpoint =
            kws_vad::Endpoint::open(&models, min_silence_ms(config.min_silence_duration_ms)).unwrap();
        endpoint.reset_with_grace(30_000);
        let mut segments = Vec::new();
        for frame in pcm.chunks(capture::FRAME) {
            if let kws_vad::Utterance::Speech(audio) = endpoint.accept(frame) {
                segments.push(audio);
            }
        }
        if let kws_vad::Utterance::Speech(audio) = endpoint.finish_now() {
            segments.push(audio);
        }
        if let Ok(cuts) = std::env::var("CHIEF_CUTS") {
            let mut start = 0;
            segments.clear();
            for cut in cuts.split(',').filter_map(|c| c.trim().parse::<f32>().ok()) {
                let end = ((cut * capture::RATE as f32) as usize).min(pcm.len());
                segments.push(pcm[start..end].to_vec());
                start = end;
            }
            segments.push(pcm[start..].to_vec());
        }
        let whisper = stt::Whisper::open(
            &whisper_model_path(&models, config.whisper_model_path.as_deref()).unwrap(),
            &config.language,
        )
        .unwrap();
        let prompt = std::env::var("CHIEF_PROMPT")
            .unwrap_or_else(|_| build_whisper_prompt(&config.initial_prompt));
        println!("prompt: {prompt}");
        let mut joined = Vec::new();
        for (index, audio) in segments.iter().enumerate() {
            let peak = audio.iter().fold(0.0_f32, |m, s| m.max(s.abs()));
            let prepared = stt::prepare_stt_pcm(audio);
            let text = whisper
                .transcribe_prepared(&prepared, &prompt, Arc::new(AtomicBool::new(false)))
                .unwrap();
            let voiced = kws_vad::voiced_ms(&models, &prepared).unwrap();
            println!(
                "segment {index}: {} ms voiced {voiced} ms rms {:.4} peak {peak:.4} -> {text}",
                audio.len() * 1000 / capture::RATE as usize,
                capture::rms(audio),
            );
            joined.push(text);
        }
        println!("joined: {}", joined.join(" "));
    }

    #[test]
    fn muting_while_listening_can_stop_the_turn_without_deadlocking() {
        let playback = Playback::idle_test_instance();
        let (mic, controls) = crossbeam_channel::unbounded();
        let runtime = Arc::new(RuntimeAudio::new(true));
        *runtime.current.lock().unwrap() = Some(Audio { mic, playback });
        let worker = Arc::clone(&runtime);
        let (done, finished) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            worker.toggle_with(|| false, || worker.halt_playback());
            let _ = done.send(());
        });
        assert!(
            finished.recv_timeout(Duration::from_secs(2)).is_ok(),
            "mute deadlocked on the audio lock"
        );
        assert!(!runtime.wanted.load(Ordering::Acquire));
        assert!(matches!(controls.try_recv(), Ok(Control::Mic)));
    }

    #[test]
    fn removes_only_a_leading_recognized_wake_phrase() {
        assert_eq!(
            strip_wake_prefix("Hey Chief, открой Terminal."),
            "открой Terminal."
        );
        assert_eq!(strip_wake_prefix("Хей Чиф! Yes."), "Yes.");
        assert_eq!(
            strip_wake_prefix("Open Hey Chief notes"),
            "Open Hey Chief notes"
        );
        assert_eq!(strip_wake_prefix("Hey Chieftain"), "Hey Chieftain");
    }

    #[test]
    fn partial_gate_enforces_min_duration_single_in_flight_and_interval_coalescing() {
        let in_flight = Arc::new(AtomicBool::new(false));
        let gen = Arc::new(AtomicU64::new(0));
        let mut gate = PartialGate::new(in_flight.clone(), gen.clone());
        let t0 = Instant::now();

        assert!(gate.try_claim(PARTIAL_MIN_SAMPLES, t0).is_none());

        let (g1, c1) = gate
            .try_claim(PARTIAL_MIN_SAMPLES + 512, t0)
            .expect("first partial should dispatch");
        assert_eq!(g1, 0);
        assert!(!c1.load(Ordering::Acquire));

        assert!(gate
            .try_claim(PARTIAL_MIN_SAMPLES + 4096, t0 + Duration::from_millis(700))
            .is_none());

        gate.release_claim();
        assert!(gate
            .try_claim(PARTIAL_MIN_SAMPLES + 4096, t0 + Duration::from_millis(200))
            .is_none());

        let (g2, c2) = gate
            .try_claim(PARTIAL_MIN_SAMPLES + 8192, t0 + Duration::from_millis(550))
            .expect("second partial should dispatch after 500ms");
        assert_eq!(g2, 0);

        gate.reset_and_abort();
        assert!(c2.load(Ordering::Acquire));
        assert_eq!(gen.load(Ordering::Acquire), 1);
    }

    #[test]
    fn clean_partial_filters_blank_whisper_markers() {
        assert_eq!(clean_partial("[BLANK_AUDIO]"), "");
        assert_eq!(clean_partial("(music)"), "");
        assert_eq!(
            clean_partial("Hey Chief, what's the weather"),
            "what's the weather"
        );
    }

    #[test]
    fn speaking_to_followup_vad_speech_triggers_second_turn_without_hotkey() {
        // Simulate Speaking -> BargeInGate reset -> FollowUpListening -> user says "помоги мне".
        let mut barge_in = BargeInGate::default();
        let speech = vec![0.08_f32; FRAME];
        let quiet = vec![0.0_f32; FRAME];

        // Residual ducking state during Speaking must clear completely on FollowUp entry.
        for _ in 0..3 {
            let _ = barge_in.push(&speech, true);
        }
        assert!(barge_in.is_ducked());
        barge_in.reset();
        assert!(!barge_in.is_ducked());

        let mut followup = FollowUpSession::arm(1100, 7000);
        assert!(followup.is_active());

        // 500ms silence after Chief stops speaking (still well inside 7s window).
        for _ in 0..15 {
            assert_eq!(followup.feed(&quiet, false), FollowUpStep::Waiting);
        }

        // User starts saying "помоги мне" -> VAD triggers immediately on first speech frame!
        assert_eq!(followup.feed(&speech, true), FollowUpStep::SpeechStarted);
        for _ in 0..10 {
            assert_eq!(followup.feed(&speech, true), FollowUpStep::Waiting);
        }

        // 1100ms end-of-speech hangover completes second utterance without Option+Space.
        let mut ready = false;
        for _ in 0..40 {
            if followup.feed(&quiet, false) == FollowUpStep::UtteranceReady {
                ready = true;
                break;
            }
        }
        assert!(ready, "follow-up speech must emit a second turn utterance");
        assert!(!followup.is_active());
    }

    #[test]
    fn manual_confirm_resolution_tears_down_active_confirm_capture() {
        let confirmations = Confirmations::default();
        let (tx, mut rx) = tokio::sync::oneshot::channel();
        confirmations.register("confirm-42".into(), tx);

        let mut target = Some(Target::Confirmation("confirm-42".into()));
        let mut held = Some(vec![0.1_f32; 512]);
        assert!(should_abort_confirm_target(target.as_ref(), "confirm-42"));
        assert!(!should_abort_confirm_target(target.as_ref(), "confirm-99"));

        assert!(confirmations.resolve("confirm-42", true));
        assert_eq!(rx.try_recv(), Ok(true));

        if should_abort_confirm_target(target.as_ref(), "confirm-42") {
            held = None;
            target = None;
        }
        assert!(target.is_none());
        assert!(held.is_none());
        assert!(!confirmations.is_pending("confirm-42"));

        assert_eq!(
            crate::brain::confirm::route_voice_confirmation(&confirmations, "confirm-42", "нет"),
            crate::brain::confirm::VoiceConfirmOutcome::NotPending
        );
    }

    #[test]
    fn active_frame_rms_ignores_leading_and_trailing_silence_for_whisper_vs_normal() {
        // 400ms leading silence + 800ms whisper (~0.0015 RMS) + 400ms trailing silence
        let mut whisper_buf = vec![0.0_f32; 16_000 * 4 / 10];
        whisper_buf.extend(std::iter::repeat_n(0.0015_f32, 16_000 * 8 / 10));
        whisper_buf.extend(std::iter::repeat_n(0.0_f32, 16_000 * 4 / 10));
        let whisper_rms = ptt_active_rms(&whisper_buf);
        assert!(
            (whisper_rms - 0.0015).abs() < 1e-4,
            "whisper active RMS should stay ~0.0015 despite 50% silence, got {whisper_rms}"
        );

        // 400ms leading silence + 800ms normal voice (~0.025 RMS) + 400ms trailing silence
        let mut normal_buf = vec![0.0_f32; 16_000 * 4 / 10];
        normal_buf.extend(std::iter::repeat_n(0.025_f32, 16_000 * 8 / 10));
        normal_buf.extend(std::iter::repeat_n(0.0_f32, 16_000 * 4 / 10));
        let normal_rms = ptt_active_rms(&normal_buf);
        assert!(
            (normal_rms - 0.025).abs() < 1e-3,
            "normal active RMS should stay ~0.025 despite 50% silence, got {normal_rms}"
        );
    }

    #[test]
    fn whisper_mode_applies_strictly_to_ptt_hold_and_respects_threshold_and_per_turn_reset() {
        let mut whisper_buf = vec![0.0_f32; 3200];
        whisper_buf.extend(std::iter::repeat_n(0.0015_f32, 9600));
        whisper_buf.extend(std::iter::repeat_n(0.0_f32, 3200));

        let mut normal_buf = vec![0.0_f32; 3200];
        normal_buf.extend(std::iter::repeat_n(0.025_f32, 9600));
        normal_buf.extend(std::iter::repeat_n(0.0_f32, 3200));

        let dead_silence = vec![0.0002_f32; 16_000];

        // Hold-to-talk whisper triggers whisper_mode = true
        let (is_w, rms_w) =
            detect_ptt_whisper_mode(&whisper_buf, true, DEFAULT_WHISPER_MODE_RMS_THRESHOLD);
        assert!(is_w, "PTT whisper must activate whisper_mode (rms={rms_w})");
        assert_eq!(
            crate::brain::turn_audio_policy_for(true, is_w, true),
            (false, false)
        );

        // Next normal-volume PTT turn automatically returns to normal spoken TTS when enabled
        let (is_n, rms_n) =
            detect_ptt_whisper_mode(&normal_buf, true, DEFAULT_WHISPER_MODE_RMS_THRESHOLD);
        assert!(!is_n, "Normal PTT must stay spoken (rms={rms_n})");
        assert_eq!(
            crate::brain::turn_audio_policy_for(true, is_n, true),
            (true, true)
        );
        // Silent default (tts_enabled = false): no TTS, but follow-up still works!
        assert_eq!(
            crate::brain::turn_audio_policy_for(true, is_n, false),
            (false, true)
        );

        // Non-PTT (short-tap / Hey Chief / follow-up) NEVER triggers whisper_mode
        let (non_ptt, _) =
            detect_ptt_whisper_mode(&whisper_buf, false, DEFAULT_WHISPER_MODE_RMS_THRESHOLD);
        assert!(!non_ptt, "Non-PTT turns must never be muted by whisper detection");

        // Threshold 0.0 disables auto-detection cleanly
        let (disabled, _) = detect_ptt_whisper_mode(&whisper_buf, true, 0.0);
        assert!(!disabled, "Threshold 0.0 must disable whisper auto-detection");

        // Sub-floor dead silence (< MIN_PTT_RMS) is never flagged as whisper
        let (too_quiet, _) =
            detect_ptt_whisper_mode(&dead_silence, true, DEFAULT_WHISPER_MODE_RMS_THRESHOLD);
        assert!(!too_quiet);
    }

    #[test]
    fn speaking_phase_routes_frames_to_barge_in_gate_and_triggers_speech_onset_freeze() {
        for phase in [Phase::Speaking, Phase::Thinking, Phase::Acting] {
            assert!(
                barge_in_listen_active(true, false, false, false, true, true, phase),
                "active playback must evaluate barge-in during {phase:?}"
            );
            assert!(
                barge_in_listen_active(true, false, false, false, true, false, phase),
                "voice turn must keep evaluating barge-in during {phase:?} even without a sink flag"
            );
        }
        assert!(!barge_in_listen_active(false, false, false, false, true, true, Phase::Speaking));
        assert!(!barge_in_listen_active(true, true, false, false, true, true, Phase::Speaking));
        assert!(!barge_in_listen_active(true, false, true, false, true, true, Phase::Speaking));
        assert!(!barge_in_listen_active(true, false, false, true, true, true, Phase::Speaking));
        assert!(!barge_in_listen_active(true, false, false, false, false, false, Phase::Idle));
        assert!(!barge_in_listen_active(true, false, false, false, false, false, Phase::Listening));

        let mut gate = BargeInGate::default();
        let residual_echo = vec![0.004_f32; capture::FRAME];
        for _ in 0..30 {
            assert_eq!(gate.push(&residual_echo, true), BargeInAction::None);
        }
        let post_aec_speech = vec![0.08_f32; capture::FRAME];
        let mut ducked = false;
        let mut triggered = None;
        for _ in 0..8 {
            match gate.push(&post_aec_speech, true) {
                BargeInAction::None => {}
                BargeInAction::Duck => ducked = true,
                BargeInAction::Restore => panic!("sustained speech must not restore"),
                BargeInAction::Trigger(preroll) => {
                    triggered = Some(preroll);
                    break;
                }
            }
        }
        assert!(ducked, "barge-in must duck before hard cut");
        let preroll = triggered.expect("post-AEC user speech during Speaking must trigger");
        assert_eq!(preroll.len(), (capture::RATE as usize) * 1000 / 1000);
        let plan = barge_in_onset_plan(Phase::Speaking).expect("Speaking accepts barge-in");
        assert!(plan.halt_tts, "Speaking barge-in must halt TTS");
        assert!(plan.freeze_ui, "Speaking barge-in must freeze ui_act");
    }

    #[test]
    fn speech_onset_on_speaking_or_working_halts_tts_freezes_ui_and_uses_fast_hangover() {
        for phase in [Phase::Speaking, Phase::Thinking, Phase::Acting] {
            let plan = barge_in_onset_plan(phase).expect("active phase must accept barge-in");
            assert!(plan.halt_tts, "onset in {phase:?} must stop active TTS");
            assert!(plan.freeze_ui, "onset in {phase:?} must freeze pending ui_act");
            assert_eq!(plan.hangover_ms, kws_vad::BARGE_IN_HANGOVER_MS);
            assert!(
                (250..=300).contains(&plan.hangover_ms),
                "barge-in hangover must be 250-300ms, got {}",
                plan.hangover_ms
            );
        }
        assert!(barge_in_onset_plan(Phase::Idle).is_none());
        assert!(barge_in_onset_plan(Phase::Listening).is_none());
        assert_eq!(kws_vad::BARGE_IN_HANGOVER_MS, 280);
    }

    #[test]
    fn open_followup_silence_has_zero_cloud_ws_zero_live_capture_zero_levels_and_hotkey_toggles_off() {
        use std::sync::atomic::AtomicUsize;

        // 1. Audio-level IPC is suppressed during silent follow-up and resumes on speech onset.
        assert!(!should_emit_audio_level(true, false));
        assert!(should_emit_audio_level(true, true));
        assert!(should_emit_audio_level(false, false));

        // 2. Short hotkey tap during silent follow-up closes the session; hold submits PTT.
        assert_eq!(
            followup_push_release_action(true, true),
            FollowUpPushRelease::CloseSession
        );
        assert_eq!(
            followup_push_release_action(true, false),
            FollowUpPushRelease::SubmitPtt
        );
        assert_eq!(
            followup_push_release_action(false, true),
            FollowUpPushRelease::StartHandsFreeVad
        );

        // 3. Silent follow-up keeps live_capture frame sampler stopped even while AppState is Listening.
        let app_state = AppState::new(crate::config::Config::default());
        app_state.set_followup_waiting(true);
        assert!(app_state.begin_capture(app_state.stop_generation()));
        assert_eq!(app_state.phase(), Phase::Listening);
        assert!(
            !crate::os::live_capture::sampler_should_run(
                app_state.phase(),
                app_state.followup_waiting(),
                Duration::from_secs(5),
            ),
            "silent follow-up must keep 2 fps live_capture stopped"
        );
        app_state.set_followup_waiting(false);
        assert!(
            crate::os::live_capture::sampler_should_run(
                app_state.phase(),
                app_state.followup_waiting(),
                Duration::from_secs(5),
            ),
            "speech onset immediately enables live_capture"
        );

        // 4. 60 seconds of silence in an open 600s follow-up opens ZERO ElevenLabs sockets ($0).
        struct CountingSocket;
        impl stt_cloud::Transport for CountingSocket {
            fn send(&mut self, _: String) -> Result<()> {
                Ok(())
            }
            fn recv(&mut self, _: Duration) -> Result<Option<String>> {
                Ok(Some(r#"{"message_type":"committed_transcript","text":"Отправь"}"#.into()))
            }
            fn close(&mut self) {}
        }
        struct CountingConnector(AtomicUsize);
        impl stt_cloud::Connector for CountingConnector {
            fn connect(&self) -> Result<Box<dyn stt_cloud::Transport>> {
                self.0.fetch_add(1, Ordering::SeqCst);
                Ok(Box::new(CountingSocket))
            }
        }
        let connector = Arc::new(CountingConnector(AtomicUsize::new(0)));
        let cloud = stt_cloud::CloudStt::new("mock", connector.clone());
        let mut tracker = kws_vad::SpeechTracker::new(350, 600_000);
        let quiet = vec![0.0_f32; capture::FRAME];
        let speech = vec![0.12_f32; capture::FRAME];

        let blocks_60s = (capture::RATE as usize * 60) / capture::FRAME;
        for _ in 0..blocks_60s {
            let outcome = tracker.push(&quiet, false, false);
            assert_eq!(outcome, Utterance::Waiting);
            if matches!(outcome, Utterance::Waiting) && tracker.speech_started() {
                cloud.feed(1, tracker.live_samples());
            }
        }
        assert_eq!(
            connector.0.load(Ordering::SeqCst),
            0,
            "60s of silent follow-up must open zero cloud STT sockets ($0)"
        );

        // Speaking after 60s opens the socket on demand and commits cleanly.
        for _ in 0..6 {
            let outcome = tracker.push(&speech, true, false);
            assert_eq!(outcome, Utterance::Waiting);
            if tracker.speech_started() {
                cloud.feed(1, tracker.live_samples());
            }
        }
        let heard = cloud.finish(tracker.live_samples()).expect("cloud transcript after 60s pause");
        assert_eq!(heard.text, "Отправь");
        assert_eq!(connector.0.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn followup_reopens_with_remaining_deadline_after_cough_or_short_burst_and_caps_stt_errors() {
        let t0 = Instant::now();
        let deadline = t0 + Duration::from_secs(600);
        let mut errors = 0u32;

        // 1. Cough (empty transcript) 15s into a 600s open session reopens with 585s left (NOT 600s).
        assert_eq!(
            decide_followup_reopen(
                Some(deadline),
                t0 + Duration::from_secs(15),
                SttDropReason::EmptyTranscript,
                &mut errors,
                false,
                true,
                true,
                600,
            ),
            FollowUpReopenDecision::Reopen { remaining_ms: 585_000 }
        );
        assert_eq!(errors, 0);

        // 2. Short noise burst 590s into the same session reopens with only 10s remaining.
        assert_eq!(
            decide_followup_reopen(
                Some(deadline),
                t0 + Duration::from_secs(590),
                SttDropReason::ShortBurst,
                &mut errors,
                false,
                true,
                true,
                600,
            ),
            FollowUpReopenDecision::Reopen { remaining_ms: 10_000 }
        );
        assert_eq!(errors, 0);

        // 3. Once the 600s safety fuse has elapsed, noise does NOT reopen the session.
        assert_eq!(
            decide_followup_reopen(
                Some(deadline),
                t0 + Duration::from_secs(601),
                SttDropReason::EmptyTranscript,
                &mut errors,
                false,
                true,
                true,
                600,
            ),
            FollowUpReopenDecision::Close("deadline_expired")
        );

        // 4. Consecutive STT errors reopen twice, then close on the 3rd consecutive failure.
        assert_eq!(
            decide_followup_reopen(
                Some(deadline),
                t0 + Duration::from_secs(20),
                SttDropReason::SttError,
                &mut errors,
                false,
                true,
                true,
                600,
            ),
            FollowUpReopenDecision::Reopen { remaining_ms: 580_000 }
        );
        assert_eq!(errors, 1);
        assert_eq!(
            decide_followup_reopen(
                Some(deadline),
                t0 + Duration::from_secs(25),
                SttDropReason::SttError,
                &mut errors,
                false,
                true,
                true,
                600,
            ),
            FollowUpReopenDecision::Reopen { remaining_ms: 575_000 }
        );
        assert_eq!(errors, 2);
        assert_eq!(
            decide_followup_reopen(
                Some(deadline),
                t0 + Duration::from_secs(30),
                SttDropReason::SttError,
                &mut errors,
                false,
                true,
                true,
                600,
            ),
            FollowUpReopenDecision::Close("stt_error_limit")
        );
        assert_eq!(errors, 0, "error counter resets after closing the session");

        // 5. Explicit Stop / Esc / hotkey cancel during STT ALWAYS closes and never reopens.
        assert_eq!(
            decide_followup_reopen(
                Some(deadline),
                t0 + Duration::from_secs(5),
                SttDropReason::EmptyTranscript,
                &mut errors,
                true,
                true,
                true,
                600,
            ),
            FollowUpReopenDecision::Close("cancelled")
        );
        assert_eq!(
            decide_followup_reopen(
                Some(deadline),
                t0 + Duration::from_secs(5),
                SttDropReason::ShortBurst,
                &mut errors,
                false,
                true,
                false, // stop_generation bumped by explicit Stop/Esc/Cancel while STT was running
                600,
            ),
            FollowUpReopenDecision::Close("cancelled")
        );

        // 6. Non-followup utterance (deadline = None) never enters follow-up on empty/noise.
        assert_eq!(
            decide_followup_reopen(
                None,
                t0 + Duration::from_secs(5),
                SttDropReason::EmptyTranscript,
                &mut errors,
                false,
                true,
                true,
                600,
            ),
            FollowUpReopenDecision::Close("not_in_followup")
        );
    }

    #[test]
    fn merge_barge_in_continuation_stitches_paused_utterances_without_duplicating_prefix() {
        assert_eq!(
            merge_barge_in_continuation(
                "Можешь проверить курс, который я ввёл?",
                "под дату в этом инвойсе"
            ),
            "Можешь проверить курс, который я ввёл? под дату в этом инвойсе"
        );
        assert_eq!(
            merge_barge_in_continuation("Проверь курс", "Проверь курс на 9 декабря"),
            "Проверь курс на 9 декабря"
        );
        assert_eq!(merge_barge_in_continuation("", "только хвост"), "только хвост");
    }
}
