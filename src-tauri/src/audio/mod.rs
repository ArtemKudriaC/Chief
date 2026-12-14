mod barge_in;
mod capture;
pub mod duplex;
pub mod edge_tts;
mod kws_vad;
pub mod sentence_stream;
mod stt;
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
    models::{Models, KWS, VAD, WHISPER},
    state::{AppState, Phase},
};

use capture::{RmsMeter, FRAME};
use duplex::{BargeInAction, BargeInGate};
use kws_vad::{Endpoint, Utterance, Wake, DEFAULT_GRACE_MS, FOLLOWUP_GRACE_MS};
use tts::Playback;

const SHORT_TAP_MAX: Duration = Duration::from_millis(450);

const LEVEL_INTERVAL: Duration = Duration::from_millis(36); // ~28 Hz while active
const PARTIAL_MIN_SAMPLES: usize = capture::RATE as usize * 6 / 10; // > 0.6s speech
const PARTIAL_INTERVAL: Duration = Duration::from_millis(500);
const PARTIAL_MAX_SAMPLES: usize = capture::RATE as usize * 15;
const CONFIRM_WHISPER_PROMPT: &str =
    "Да, нет, отправляй, отмена, подтверждаю, давай, ок, стоп, yes, no, cancel, confirm, send, stop.";

enum Control {
    Mic,
    Push(bool),
    FollowUp(u32),
    BargeInListen,
    CancelFollowUp,
    ConfirmListen { id: String, grace_ms: u32 },
    ToggleConfirmListen { id: String, grace_ms: u32 },
    StopConfirmListen(String),
}

struct Audio {
    mic: Sender<Control>,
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
        let mut current = self.current.lock().unwrap_or_else(|e| e.into_inner());
        if current.is_some() && app.state::<AppState>().phase() != Phase::Idle {
            crate::kill_switch(app);
        }
        *current = None;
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

    pub fn toggle(&self, app: &AppHandle) {
        let current = self.current.lock().unwrap_or_else(|e| e.into_inner());
        let Some(audio) = &*current else { return };
        let enabled = app.state::<AppState>().toggle_mic();
        self.wanted.store(enabled, Ordering::Release);
        publish_mic(app, enabled);
        if !enabled && app.state::<AppState>().phase() == Phase::Listening {
            crate::kill_switch(app);
        }
        let _ = audio.mic.send(Control::Mic);
    }

    pub fn push_to_talk(&self, pressed: bool) {
        if let Some(audio) = &*self.current.lock().unwrap_or_else(|e| e.into_inner()) {
            let _ = audio.mic.send(Control::Push(pressed));
        }
    }

    /// Triggers an automatic follow-up listening window without requiring the wake word.
    pub fn follow_up(&self) {
        self.follow_up_with_grace(FOLLOWUP_GRACE_MS);
    }

    /// Triggers a bounded follow-up listening window of `grace_ms` milliseconds.
    pub fn follow_up_with_grace(&self, grace_ms: u32) {
        if let Some(audio) = &*self.current.lock().unwrap_or_else(|e| e.into_inner()) {
            let _ = audio.mic.send(Control::FollowUp(grace_ms));
        }
    }

    /// Interrupts any active turn/TTS and immediately enters VAD listening mode.
    pub fn barge_in_listen(&self) {
        if let Some(audio) = &*self.current.lock().unwrap_or_else(|e| e.into_inner()) {
            let _ = audio.mic.send(Control::BargeInListen);
        }
    }

    /// Cancels an active post-answer follow-up window (e.g. on Escape) and returns to Idle.
    pub fn cancel_followup(&self) {
        if let Some(audio) = &*self.current.lock().unwrap_or_else(|e| e.into_inner()) {
            let _ = audio.mic.send(Control::CancelFollowUp);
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
    tts::preview(app, config, text).await
}

impl Audio {
    pub fn start(app: AppHandle, config: AudioConfig) -> Result<Self> {
        let models = Models::from_config();
        let (barge_in_tx, barge_in_rx) = crossbeam_channel::bounded(24);
        let playback = Playback::spawn(models.clone(), config.clone(), Some(barge_in_tx))?;
        let (mic, settings) = crossbeam_channel::unbounded();
        let (utterances, speech) = crossbeam_channel::bounded(1);
        let (partials_tx, partials_rx) = crossbeam_channel::bounded(1);
        let partial_in_flight = Arc::new(AtomicBool::new(false));
        let partial_generation = Arc::new(AtomicU64::new(0));
        let worker_app = app.clone();
        let worker_models = models.clone();
        let prompt = config.initial_prompt.clone();
        let worker_in_flight = partial_in_flight.clone();
        let worker_generation = partial_generation.clone();
        let capture_playback = playback.clone();
        std::thread::Builder::new()
            .name("chief-stt".into())
            .spawn(move || {
                transcribe(
                    worker_app,
                    worker_models,
                    prompt,
                    speech,
                    partials_rx,
                    worker_in_flight,
                    worker_generation,
                    playback,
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
                    barge_in_rx,
                    capture_playback,
                )
            })?;
        Ok(Self { mic })
    }
}

enum Target {
    Turn(OwnedMutexGuard<()>),
    Confirmation(String),
}

struct Recording {
    target: Target,
    samples: Vec<f32>,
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
}

impl PartialGate {
    fn new(in_flight: Arc<AtomicBool>, generation: Arc<AtomicU64>) -> Self {
        Self {
            in_flight,
            generation,
            active_cancel: None,
            last_dispatched: None,
        }
    }

    /// Aborts any in-flight partial decode and advances the generation so stale results are dropped.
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
    barge_in_rx: Receiver<[f32; FRAME]>,
    playback: Playback,
) {
    let state = app.state::<AppState>();
    let (frames_tx, frames_rx) = crossbeam_channel::bounded(24);
    let (errors_tx, errors_rx) = crossbeam_channel::bounded(1);
    let sequence = Arc::new(AtomicU64::new(0));
    let mut detectors = None;
    let mut stream = None;
    let mut target = None;
    let mut held = None::<Vec<f32>>;
    let mut push_started_at: Option<Instant> = None;
    let mut in_followup = false;
    let mut last_sequence: Option<u64> = None;
    let mut level_at = Instant::now() - LEVEL_INTERVAL;
    let mut rms_meter = RmsMeter::default();
    let mut partial_gate = PartialGate::new(partial_in_flight, partial_generation);
    let mut barge_in_gate = BargeInGate::default();

    loop {
        if stream.is_none() && state.mic_enabled() {
            let mut open = || -> Result<_> {
                if detectors.is_none() {
                    models.file(WHISPER)?;
                    detectors = Some((
                        Wake::open(&models)?,
                        Endpoint::open(&models, config.min_silence_duration_ms)?,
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
                Ok(input) => stream = Some(input),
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
                        partial_gate.reset_and_abort();
                        finish_capture(&app, target.take(), &mut rms_meter);
                        return;
                    }
                    Ok(Control::Push(true)) if stream.is_some() && held.is_none() && state.mic_enabled() => {
                        if in_followup {
                            in_followup = false;
                            hud::emit(&app, ChiefEvent::FollowUp { active: false });
                        }
                        barge_in_gate.reset();
                        playback.set_duck(false);
                        partial_gate.reset_and_abort();
                        finish_capture(&app, target.take(), &mut rms_meter);
                        while frames_rx.try_recv().is_ok() {}
                        while barge_in_rx.try_recv().is_ok() {}
                        last_sequence = None;
                        target = begin_capture(&app, "hotkey_barge_in");
                        if target.is_some() {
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
                        if let Some(samples) = held.take() {
                            if was_short_tap
                                && target.is_some()
                                && !state.cancel.load(Ordering::Acquire)
                                && state.mic_enabled()
                            {
                                // Short tap on Option+Space: stay in hands-free VAD listening mode
                                // (no walkie-talkie hold required) and feed any lead-in samples.
                                if let Some((wake, endpoint)) = &mut detectors {
                                    wake.reset();
                                    endpoint.reset_with_grace(DEFAULT_GRACE_MS);
                                    for chunk in samples.chunks(FRAME) {
                                        let _ = endpoint.accept(chunk);
                                    }
                                }
                            } else {
                                partial_gate.reset_and_abort();
                                if samples.len() >= capture::RATE as usize / 6
                                    && capture::rms(&samples) > 0.001
                                    && !state.cancel.load(Ordering::Acquire)
                                    && state.mic_enabled()
                                {
                                    submit_recording(&app, &utterances, target.take(), samples, &mut rms_meter);
                                } else {
                                    finish_capture(&app, target.take(), &mut rms_meter);
                                }
                            }
                        }
                    }
                    Ok(Control::FollowUp(grace_ms)) if stream.is_some() && held.is_none() && target.is_none() && state.mic_enabled() => {
                        while frames_rx.try_recv().is_ok() {}
                        while barge_in_rx.try_recv().is_ok() {}
                        last_sequence = None;
                        barge_in_gate.reset();
                        partial_gate.reset_and_abort();
                        target = begin_capture(&app, "follow_up");
                        if target.is_some() {
                            in_followup = true;
                            hud::emit(&app, ChiefEvent::FollowUp { active: true });
                            rms_meter.reset();
                            level_at = Instant::now() - LEVEL_INTERVAL;
                            if let Some((wake, endpoint)) = &mut detectors {
                                wake.reset();
                                endpoint.reset_with_grace(grace_ms);
                            }
                        }
                    }
                    Ok(Control::BargeInListen) if stream.is_some() && held.is_none() && state.mic_enabled() => {
                        if in_followup {
                            in_followup = false;
                            hud::emit(&app, ChiefEvent::FollowUp { active: false });
                        }
                        barge_in_gate.reset();
                        playback.set_duck(false);
                        partial_gate.reset_and_abort();
                        finish_capture(&app, target.take(), &mut rms_meter);
                        while frames_rx.try_recv().is_ok() {}
                        while barge_in_rx.try_recv().is_ok() {}
                        last_sequence = None;
                        target = begin_capture(&app, "hud_mic_barge_in");
                        if target.is_some() {
                            rms_meter.reset();
                            level_at = Instant::now() - LEVEL_INTERVAL;
                            if let Some((wake, endpoint)) = &mut detectors {
                                wake.reset();
                                endpoint.reset_with_grace(DEFAULT_GRACE_MS);
                            }
                        }
                    }
                    Ok(Control::CancelFollowUp) if in_followup => {
                        in_followup = false;
                        hud::emit(&app, ChiefEvent::FollowUp { active: false });
                        partial_gate.reset_and_abort();
                        finish_capture(&app, target.take(), &mut rms_meter);
                        if let Some((wake, endpoint)) = &mut detectors {
                            wake.reset();
                            endpoint.reset();
                        }
                    }
                    Ok(Control::ConfirmListen { id, grace_ms })
                        if stream.is_some()
                            && held.is_none()
                            && target.is_none()
                            && state.mic_enabled()
                            && app.state::<Confirmations>().is_pending(&id) =>
                    {
                        while frames_rx.try_recv().is_ok() {}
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
                        } else if stream.is_some()
                            && held.is_none()
                            && target.is_none()
                            && state.mic_enabled()
                            && app.state::<Confirmations>().is_pending(&id)
                        {
                            while frames_rx.try_recv().is_ok() {}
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
                    held = None;
                    stream = None;
                    while frames_rx.try_recv().is_ok() {}
                    while errors_rx.try_recv().is_ok() {}
                    last_sequence = None;
                    partial_gate.reset_and_abort();
                    finish_capture(&app, target.take(), &mut rms_meter);
                    if let Some((wake, endpoint)) = &mut detectors {
                        wake.reset();
                        endpoint.reset();
                    }
                }
            }
            recv(errors_rx) -> error => {
                if let Ok(error) = error {
                    tracing::warn!(%error, "Chief microphone disconnected");
                    stream = None;
                    held = None;
                    last_sequence = None;
                    while frames_rx.try_recv().is_ok() {}
                    partial_gate.reset_and_abort();
                    finish_capture(&app, target.take(), &mut rms_meter);
                    if let Some((wake, endpoint)) = &mut detectors {
                        wake.reset();
                        endpoint.reset();
                    }
                    publish_mic(&app, false);
                }
            }
            recv(barge_in_rx) -> aec_frame => {
                let Ok(aec_frame) = aec_frame else { continue };
                if !config.voice_barge_in
                    || !playback.is_aec_active()
                    || !state.mic_enabled()
                    || target.is_some()
                    || held.is_some()
                    || app.state::<Confirmations>().latest_id().is_some()
                {
                    barge_in_gate.reset();
                    continue;
                }
                let Some((wake, endpoint)) = &mut detectors else { continue };
                let vad_detected = endpoint.detect_barge_in(&aec_frame);
                match barge_in_gate.push(&aec_frame, vad_detected) {
                    BargeInAction::None => {}
                    BargeInAction::Duck => {
                        playback.set_duck(true);
                    }
                    BargeInAction::Restore => {
                        playback.set_duck(false);
                    }
                    BargeInAction::Trigger(preroll) => {
                        tracing::info!(preroll_samples = preroll.len(), "Hands-free voice barge-in triggered");
                        playback.set_duck(false);
                        partial_gate.reset_and_abort();
                        while frames_rx.try_recv().is_ok() {}
                        while barge_in_rx.try_recv().is_ok() {}
                        last_sequence = None;
                        target = begin_capture(&app, "voice_barge_in");
                        if target.is_some() {
                            rms_meter.reset();
                            level_at = Instant::now() - LEVEL_INTERVAL;
                            wake.reset();
                            endpoint.seed_preroll(&preroll);
                        }
                    }
                }
            }
            recv(frames_rx) -> frame => {
                let Ok(frame) = frame else { return };
                if !state.mic_enabled() || stream.is_none() { continue; }
                let Some((wake, endpoint)) = &mut detectors else { continue };
                if !playback.is_aec_active() && barge_in_gate.is_ducked() {
                    barge_in_gate.reset();
                    playback.set_duck(false);
                }
                tracing::trace!(target: "chief::audio::capture", rms = capture::rms(&frame.samples), "Microphone frame");
                if last_sequence.is_some_and(|last| last.wrapping_add(1) != frame.sequence) {
                    partial_gate.reset_and_abort();
                    finish_capture(&app, target.take(), &mut rms_meter);
                    held = None;
                    wake.reset();
                    endpoint.reset();
                }
                last_sequence = Some(frame.sequence);
                if target.is_some() && state.cancel.load(Ordering::Acquire) {
                    partial_gate.reset_and_abort();
                    finish_capture(&app, target.take(), &mut rms_meter);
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
                    emit_level_throttled(&app, &mut rms_meter, &frame.samples, &mut level_at);
                    if matches!(target, Some(Target::Turn(_))) {
                        maybe_dispatch_partial(&mut partial_gate, &partials, samples);
                    }
                    if samples.len() >= capture::RATE as usize * 24 {
                        partial_gate.reset_and_abort();
                        submit_recording(&app, &utterances, target.take(), std::mem::take(samples), &mut rms_meter);
                        held = None;
                    }
                    continue;
                }

                let event = if target.is_some() {
                    emit_level_throttled(&app, &mut rms_meter, &frame.samples, &mut level_at);
                    let outcome = endpoint.accept(&frame.samples);
                    if in_followup && endpoint.speech_started() {
                        in_followup = false;
                        hud::emit(&app, ChiefEvent::FollowUp { active: false });
                        hud::emit_state(&app, Phase::Listening);
                        crate::os::cue(false);
                    }
                    if matches!(outcome, Utterance::Waiting)
                        && matches!(target, Some(Target::Turn(_)))
                        && endpoint.speech_started()
                    {
                        maybe_dispatch_partial(&mut partial_gate, &partials, endpoint.live_samples());
                    }
                    outcome
                } else if playback.is_aec_active() {
                    // During active TTS playback with hardware AEC, barge_in_rx handles speech
                    // detection so speaker output cannot false-trigger the wake-word detector.
                    continue;
                } else if let Some(tail) = wake.accept(&frame.samples) {
                    tracing::debug!("Chief wake word detected");
                    partial_gate.reset_and_abort();
                    target = begin_capture(&app, "wake_word");
                    if target.is_none() { continue; }
                    rms_meter.reset();
                    level_at = Instant::now() - LEVEL_INTERVAL;
                    endpoint.reset_with_grace(DEFAULT_GRACE_MS);
                    endpoint.accept(&tail)
                } else {
                    continue;
                };

                match event {
                    Utterance::Waiting => {}
                    Utterance::Empty => {
                        if in_followup {
                            in_followup = false;
                            hud::emit(&app, ChiefEvent::FollowUp { active: false });
                        }
                        partial_gate.reset_and_abort();
                        finish_capture(&app, target.take(), &mut rms_meter);
                        wake.reset();
                    }
                    Utterance::Speech(samples) => {
                        if in_followup {
                            in_followup = false;
                            hud::emit(&app, ChiefEvent::FollowUp { active: false });
                        }
                        partial_gate.reset_and_abort();
                        submit_recording(&app, &utterances, target.take(), samples, &mut rms_meter);
                        wake.reset();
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

fn submit_recording(
    app: &AppHandle,
    utterances: &Sender<Recording>,
    target: Option<Target>,
    samples: Vec<f32>,
    rms_meter: &mut RmsMeter,
) {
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
            utterances.try_send(Recording { target, samples })
        {
            finish_capture(app, Some(recording.target), rms_meter);
        }
    }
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
                (state.turn.clone().blocking_lock_owned(), generation)
            }
        };
        if !state.begin_capture(generation) {
            return None;
        }
        crate::show_hud(app);
        if reason != "follow_up" {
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

fn finish_capture(app: &AppHandle, target: Option<Target>, rms_meter: &mut RmsMeter) {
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

enum SttWork {
    Final(Recording),
    Partial(PartialRequest),
}

#[allow(clippy::too_many_arguments)]
fn transcribe(
    app: AppHandle,
    models: Models,
    prompt: String,
    recordings: Receiver<Recording>,
    partials: Receiver<PartialRequest>,
    partial_in_flight: Arc<AtomicBool>,
    partial_generation: Arc<AtomicU64>,
    playback: Playback,
) {
    let mut whisper = None;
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
                if req.cancel.load(Ordering::Acquire)
                    || state.cancel.load(Ordering::Acquire)
                    || !state.mic_enabled()
                    || partial_generation.load(Ordering::Acquire) != req.generation
                {
                    continue;
                }
                if whisper.is_none() {
                    match models.file(WHISPER).and_then(|path| stt::Whisper::open(&path)) {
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
                if let Ok(raw) =
                    whisper_ref.transcribe_partial(&req.samples, &prompt, req.cancel.clone())
                {
                    if req.cancel.load(Ordering::Acquire)
                        || state.cancel.load(Ordering::Acquire)
                        || partial_generation.load(Ordering::Acquire) != req.generation
                    {
                        continue;
                    }
                    let cleaned = clean_partial(&raw);
                    if !cleaned.is_empty() {
                        hud::emit_partial_transcript(&app, cleaned.to_owned());
                    }
                }
            }
            SttWork::Final(recording) => {
                let mut dummy_meter = RmsMeter::default();
                if state.cancel.load(Ordering::Acquire) || !state.mic_enabled() {
                    finish_capture(&app, Some(recording.target), &mut dummy_meter);
                    continue;
                }
                let is_confirm = matches!(recording.target, Target::Confirmation(_));
                let decode_prompt = if is_confirm {
                    CONFIRM_WHISPER_PROMPT
                } else {
                    &prompt
                };
                let mut run = || -> Result<String> {
                    if whisper.is_none() {
                        whisper = Some(stt::Whisper::open(&models.file(WHISPER)?)?);
                    }
                    let whisper = whisper.as_ref().expect("Whisper initialized");
                    whisper.transcribe(&recording.samples, decode_prompt, state.cancel.clone())
                };
                let text = match run() {
                    Ok(text) if !state.cancel.load(Ordering::Acquire) && state.mic_enabled() => {
                        text
                    }
                    Err(error) if !state.cancel.load(Ordering::Acquire) => {
                        tracing::warn!(%error, "Chief could not transcribe the utterance");
                        finish_capture(&app, Some(recording.target), &mut dummy_meter);
                        continue;
                    }
                    _ => {
                        finish_capture(&app, Some(recording.target), &mut dummy_meter);
                        continue;
                    }
                };
                let text = if is_confirm {
                    clean_partial(&text)
                } else {
                    strip_wake_prefix(&text)
                };
                if text.is_empty() {
                    finish_capture(&app, Some(recording.target), &mut dummy_meter);
                    continue;
                }
                match recording.target {
                    Target::Confirmation(id) => {
                        Brain::resolve_voice(&app, &id, text);
                    }
                    Target::Turn(guard) => {
                        crate::os::cue(true);
                        let voice = playback.turn(app.clone(), state.cancel.clone());
                        let app = app.clone();
                        let text = text.to_owned();
                        tauri::async_runtime::spawn(async move {
                            if let Err(error) = app
                                .state::<Brain>()
                                .submit_voice(&app, text, guard, voice)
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

        // <= 0.6s speech must not dispatch
        assert!(gate.try_claim(PARTIAL_MIN_SAMPLES, t0).is_none());

        // > 0.6s speech dispatches first partial
        let (g1, c1) = gate
            .try_claim(PARTIAL_MIN_SAMPLES + 512, t0)
            .expect("first partial should dispatch");
        assert_eq!(g1, 0);
        assert!(!c1.load(Ordering::Acquire));

        // Busy in-flight coalesces/skips even after interval elapses
        assert!(gate
            .try_claim(PARTIAL_MIN_SAMPLES + 4096, t0 + Duration::from_millis(700))
            .is_none());

        // Release in-flight, but interval not yet elapsed -> still skipped
        gate.release_claim();
        assert!(gate
            .try_claim(PARTIAL_MIN_SAMPLES + 4096, t0 + Duration::from_millis(200))
            .is_none());

        // Interval elapsed and not busy -> dispatches second partial
        let (g2, c2) = gate
            .try_claim(PARTIAL_MIN_SAMPLES + 8192, t0 + Duration::from_millis(550))
            .expect("second partial should dispatch after 500ms");
        assert_eq!(g2, 0);

        // Reset & abort on utterance end cancels active partial and increments generation
        gate.reset_and_abort();
        assert!(c2.load(Ordering::Acquire));
        assert_eq!(gen.load(Ordering::Acquire), 1);
    }

    #[test]
    fn clean_partial_filters_blank_whisper_markers() {
        assert_eq!(clean_partial("[BLANK_AUDIO]"), "");
        assert_eq!(clean_partial("(music)"), "");
        assert_eq!(clean_partial("Hey Chief, what's the weather"), "what's the weather");
    }

    #[test]
    fn manual_confirm_resolution_tears_down_active_confirm_capture() {
        let confirmations = Confirmations::default();
        let (tx, mut rx) = tokio::sync::oneshot::channel();
        confirmations.register("confirm-42".into(), tx);

        // Active confirm capture targets confirm-42.
        let mut target = Some(Target::Confirmation("confirm-42".into()));
        let mut held = Some(vec![0.1_f32; 512]);
        assert!(should_abort_confirm_target(target.as_ref(), "confirm-42"));
        assert!(!should_abort_confirm_target(target.as_ref(), "confirm-99"));

        // User resolves manually (button click / CLI) while capture is active.
        assert!(confirmations.resolve("confirm-42", true));
        assert_eq!(rx.try_recv(), Ok(true));

        // StopConfirmListen tears down target & held PCM immediately.
        if should_abort_confirm_target(target.as_ref(), "confirm-42") {
            held = None;
            target = None;
        }
        assert!(target.is_none());
        assert!(held.is_none());
        assert!(!confirmations.is_pending("confirm-42"));

        // Any late voice transcript for confirm-42 is ignored cleanly.
        assert_eq!(
            crate::brain::confirm::route_voice_confirmation(&confirmations, "confirm-42", "нет"),
            crate::brain::confirm::VoiceConfirmOutcome::NotPending
        );
    }
}
