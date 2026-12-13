mod capture;
mod kws_vad;
mod stt;
pub mod tts;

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

use kws_vad::{Endpoint, Utterance, Wake};
use tts::Playback;

enum Control {
    Mic,
    Push(bool),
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
}

pub async fn test_voice(app: AppHandle, config: AudioConfig, text: &'static str) -> Result<()> {
    tts::preview(app, config, text).await
}

impl Audio {
    pub fn start(app: AppHandle, config: AudioConfig) -> Result<Self> {
        let models = Models::from_config();
        let playback = Playback::spawn(models.clone(), config.clone())?;
        let (mic, settings) = crossbeam_channel::unbounded();
        let (utterances, speech) = crossbeam_channel::bounded(1);
        let worker_app = app.clone();
        let worker_models = models.clone();
        let prompt = config.initial_prompt.clone();
        std::thread::Builder::new()
            .name("chief-stt".into())
            .spawn(move || transcribe(worker_app, worker_models, prompt, speech, playback))?;
        std::thread::Builder::new()
            .name("chief-capture".into())
            .spawn(move || capture_loop(app, models, config, settings, utterances))?;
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

fn capture_loop(
    app: AppHandle,
    models: Models,
    config: AudioConfig,
    settings: Receiver<Control>,
    utterances: Sender<Recording>,
) {
    let state = app.state::<AppState>();
    let (frames_tx, frames_rx) = crossbeam_channel::bounded(24);
    let (errors_tx, errors_rx) = crossbeam_channel::bounded(1);
    let sequence = Arc::new(AtomicU64::new(0));
    let mut detectors = None;
    let mut stream = None;
    let mut target = None;
    let mut held = None::<Vec<f32>>;
    let mut pending_since: Option<(String, Instant)> = None;
    let mut last_sequence: Option<u64> = None;
    let mut level_at = Instant::now();

    loop {
        if stream.is_none() && state.mic_enabled() {
            let mut open = || -> Result<_> {
                if detectors.is_none() {
                    models.file(WHISPER)?;
                    detectors = Some((Wake::open(&models)?, Endpoint::open(&models)?));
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
                        finish_capture(&app, target.take());
                        return;
                    }
                    Ok(Control::Push(true)) if stream.is_some() && held.is_none() && state.mic_enabled() => {
                        finish_capture(&app, target.take());
                        while frames_rx.try_recv().is_ok() {}
                        last_sequence = None;
                        target = begin_capture(&app);
                        if target.is_some() {
                            held = Some(Vec::new());
                        }
                        if let Some((wake, endpoint)) = &mut detectors {
                            wake.reset();
                            endpoint.reset();
                        }
                    }
                    Ok(Control::Push(false)) => {
                        if let Some(samples) = held.take() {
                            if samples.len() >= capture::RATE as usize / 6 && capture::rms(&samples) > 0.001
                                && !state.cancel.load(Ordering::Acquire) && state.mic_enabled()
                            {
                                submit_recording(&app, &utterances, target.take(), samples);
                            } else {
                                finish_capture(&app, target.take());
                            }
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
                    finish_capture(&app, target.take());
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
                    finish_capture(&app, target.take());
                    if let Some((wake, endpoint)) = &mut detectors {
                        wake.reset();
                        endpoint.reset();
                    }
                    publish_mic(&app, false);
                }
            }
            recv(frames_rx) -> frame => {
                let Ok(frame) = frame else { return };
                if !state.mic_enabled() || stream.is_none() { continue; }
                let Some((wake, endpoint)) = &mut detectors else { continue };
                tracing::trace!(target: "chief::audio::capture", rms = capture::rms(&frame.samples), "Microphone frame");
                if last_sequence.is_some_and(|last| last.wrapping_add(1) != frame.sequence) {
                    finish_capture(&app, target.take());
                    held = None;
                    wake.reset();
                    endpoint.reset();
                }
                last_sequence = Some(frame.sequence);
                if target.is_some() && state.cancel.load(Ordering::Acquire) {
                    finish_capture(&app, target.take());
                    held = None;
                    wake.reset();
                    endpoint.reset();
                    continue;
                }

                if let Some(samples) = &mut held {
                    samples.extend_from_slice(&frame.samples);
                    hud::emit(&app, ChiefEvent::Level { rms: capture::rms(&frame.samples) });
                    if samples.len() >= capture::RATE as usize * 24 {
                        submit_recording(&app, &utterances, target.take(), std::mem::take(samples));
                        held = None;
                    }
                    continue;
                }

                let pending = app.state::<Confirmations>().latest_id();
                if matches!(&target, Some(Target::Confirmation(id)) if Some(id) != pending.as_ref()) {
                    finish_capture(&app, target.take());
                    endpoint.reset();
                    wake.reset();
                }
                if pending_since.as_ref().map(|(id, _)| id) != pending.as_ref() {
                    pending_since = pending.map(|id| (id, Instant::now()));
                }
                if target.is_none() {
                    if let Some((id, since)) = &pending_since {
                        // Previous TTS drained before the card appeared. Give the
                        // device and room a short interval before accepting a reply.
                        if since.elapsed() >= Duration::from_millis(300) {
                            target = Some(Target::Confirmation(id.clone()));
                            endpoint.reset();
                            hud::emit(&app, ChiefEvent::VoiceCapture { active: true });
                        }
                    }
                }

                let event = if target.is_some() {
                    if level_at.elapsed() >= Duration::from_millis(32) {
                        hud::emit(&app, ChiefEvent::Level { rms: capture::rms(&frame.samples) });
                        level_at = Instant::now();
                    }
                    endpoint.accept(&frame.samples)
                } else if let Some(tail) = wake.accept(&frame.samples) {
                    tracing::debug!("Chief wake word detected");
                    target = begin_capture(&app);
                    if target.is_none() { continue; }
                    endpoint.reset();
                    endpoint.accept(&tail)
                } else {
                    continue;
                };

                match event {
                    Utterance::Waiting => {}
                    Utterance::Empty => {
                        finish_capture(&app, target.take());
                        wake.reset();
                    }
                    Utterance::Speech(samples) => {
                        submit_recording(&app, &utterances, target.take(), samples);
                        wake.reset();
                    }
                }
            }
        }
    }
}

fn submit_recording(
    app: &AppHandle,
    utterances: &Sender<Recording>,
    target: Option<Target>,
    samples: Vec<f32>,
) {
    if let Some(target) = target {
        hud::emit(app, ChiefEvent::VoiceCapture { active: false });
        if let Err(TrySendError::Full(recording) | TrySendError::Disconnected(recording)) =
            utterances.try_send(Recording { target, samples })
        {
            finish_capture(app, Some(recording.target));
        }
    }
}

fn begin_capture(app: &AppHandle) -> Option<Target> {
    let state = app.state::<AppState>();
    if !state.mic_enabled() {
        return None;
    }
    let target = if let Some(id) = app.state::<Confirmations>().latest_id() {
        Target::Confirmation(id)
    } else {
        let generation = state.stop_generation();
        let (guard, generation) = match state.turn.clone().try_lock_owned() {
            Ok(guard) => (guard, generation),
            Err(_) => {
                let generation = crate::kill_switch(app);
                (state.turn.clone().blocking_lock_owned(), generation)
            }
        };
        if !state.begin_capture(generation) {
            return None;
        }
        crate::show_hud(app);
        hud::emit_state(app, Phase::Listening);
        Target::Turn(guard)
    };
    hud::emit(app, ChiefEvent::VoiceCapture { active: true });
    crate::os::cue(false);
    Some(target)
}

fn finish_capture(app: &AppHandle, target: Option<Target>) {
    if let Some(target) = target {
        hud::emit(app, ChiefEvent::VoiceCapture { active: false });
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

fn transcribe(
    app: AppHandle,
    models: Models,
    prompt: String,
    recordings: Receiver<Recording>,
    playback: Playback,
) {
    let mut whisper = None;
    loop {
        let recording = if whisper.is_some() {
            match recordings.recv_timeout(Duration::from_secs(20)) {
                Ok(recording) => recording,
                Err(crossbeam_channel::RecvTimeoutError::Disconnected) => return,
                Err(crossbeam_channel::RecvTimeoutError::Timeout) => {
                    whisper = None;
                    continue;
                }
            }
        } else {
            let Ok(recording) = recordings.recv() else {
                return;
            };
            recording
        };

        let state = app.state::<AppState>();
        if state.cancel.load(Ordering::Acquire) || !state.mic_enabled() {
            finish_capture(&app, Some(recording.target));
            continue;
        }
        let mut run = || -> Result<String> {
            if whisper.is_none() {
                whisper = Some(stt::Whisper::open(&models.file(WHISPER)?)?);
            }
            let whisper = whisper.as_ref().expect("Whisper initialized");
            whisper.transcribe(&recording.samples, &prompt, state.cancel.clone())
        };
        let text = match run() {
            Ok(text) if !state.cancel.load(Ordering::Acquire) && state.mic_enabled() => text,
            Err(error) if !state.cancel.load(Ordering::Acquire) => {
                tracing::warn!(%error, "Chief could not transcribe the utterance");
                finish_capture(&app, Some(recording.target));
                continue;
            }
            _ => {
                finish_capture(&app, Some(recording.target));
                continue;
            }
        };
        let text = strip_wake_prefix(&text);
        if text.is_empty() {
            finish_capture(&app, Some(recording.target));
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
}
