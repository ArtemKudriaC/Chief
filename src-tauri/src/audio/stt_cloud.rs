use anyhow::{bail, Context, Result};
use base64::Engine;
use crossbeam_channel::{Receiver, RecvTimeoutError, Sender};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};
use std::time::{Duration, Instant};

use super::capture::RATE;

pub const FINAL_TIMEOUT: Duration = Duration::from_millis(2500);
pub const IDLE_CLOSE: Duration = Duration::from_secs(2);
const CHUNK_SAMPLES: usize = RATE as usize / 10;
const URL: &str = "wss://api.elevenlabs.io/v1/speech-to-text/realtime?model_id=scribe_v3_live&audio_format=pcm_16000&commit_strategy=manual";
/// Scribe v3 Live accepts at most 100 keyterms, 1000 characters in all.
pub const MAX_KEYTERMS: usize = 100;
pub const MAX_KEYTERM_CHARS: usize = 1000;

/// The realtime URL with each keyterm as its own `keyterms` query parameter (URL-encoded).
pub fn realtime_url(keyterms: &[String]) -> String {
    let mut url = url::Url::parse(URL).expect("static URL parses");
    {
        let mut query = url.query_pairs_mut();
        for term in keyterms {
            query.append_pair("keyterms", term);
        }
    }
    url.into()
}

/// Trims, drops empties and duplicates, and keeps the list inside the provider limits.
pub fn clean_keyterms(raw: &[String]) -> Vec<String> {
    let mut kept: Vec<String> = Vec::new();
    let mut chars = 0;
    for term in raw.iter().map(|t| t.trim()).filter(|t| !t.is_empty()) {
        let len = term.chars().count();
        if kept.len() == MAX_KEYTERMS || chars + len > MAX_KEYTERM_CHARS {
            break;
        }
        if !kept.iter().any(|k| k == term) {
            chars += len;
            kept.push(term.to_owned());
        }
    }
    kept
}

pub trait Transport: Send {
    fn send(&mut self, text: String) -> Result<()>;
    fn recv(&mut self, timeout: Duration) -> Result<Option<String>>;
    fn close(&mut self);
    /// Called once per socket right after `close`, with the reason that `stt_ws_closed` logs.
    fn closed(&mut self, _reason: &'static str) {}
}

pub trait Connector: Send + Sync {
    fn connect(&self) -> Result<Box<dyn Transport>>;
}

pub type BilledSeconds = f64;

#[derive(Debug, Clone, PartialEq)]
pub struct CloudResult {
    pub text: String,
    pub final_ms: u64,
    pub audio_sec: f64,
}

enum Cmd {
    Audio(Vec<f32>),
    Commit,
}

struct Session {
    tx: Sender<Cmd>,
    done: Receiver<Result<String>>,
    never_connected: Arc<AtomicBool>,
    sent: usize,
    utterance: u64,
    head: Vec<f32>,
}

impl Session {
    fn push(&mut self, audio: &[f32]) {
        let room = CHUNK_SAMPLES.saturating_sub(self.head.len());
        self.head.extend_from_slice(&audio[..room.min(audio.len())]);
        let _ = self.tx.send(Cmd::Audio(audio.to_vec()));
        self.sent += audio.len();
    }

    fn billable_sec(&self) -> BilledSeconds {
        if self.never_connected.load(Ordering::Acquire) {
            0.0
        } else {
            self.sent as f64 / f64::from(RATE)
        }
    }

    fn started_like(&self, samples: &[f32]) -> bool {
        let n = self.head.len().min(samples.len());
        n > 0 && self.head[..n] == samples[..n]
    }
}

pub struct CloudStt {
    provider: &'static str,
    connector: Arc<dyn Connector>,
    session: Mutex<Option<Session>>,
    over_soft_cap: AtomicBool,
    keyterms: bool,
}

impl CloudStt {
    pub fn new(provider: &'static str, connector: Arc<dyn Connector>) -> Self {
        Self {
            provider,
            connector,
            session: Mutex::new(None),
            over_soft_cap: AtomicBool::new(false),
            keyterms: false,
        }
    }

    pub fn from_config(provider: &str, keyterms: &[String]) -> Option<Self> {
        match provider {
            "elevenlabs" => {
                let key = crate::secrets::elevenlabs_key()?;
                let keyterms = clean_keyterms(keyterms);
                let mut cloud = Self::new("elevenlabs", Arc::new(ElevenLabs { key, url: realtime_url(&keyterms) }));
                cloud.keyterms = !keyterms.is_empty();
                Some(cloud)
            }
            _ => None,
        }
    }

    /// Whether sessions carry keyterms, which the provider bills on top of audio time.
    pub fn keyterms_active(&self) -> bool {
        self.keyterms
    }

    pub fn provider(&self) -> &'static str {
        self.provider
    }

    pub fn set_over_soft_cap(&self, over: bool) {
        self.over_soft_cap.store(over, Ordering::Release);
    }

    pub fn over_soft_cap(&self) -> bool {
        self.over_soft_cap.load(Ordering::Acquire)
    }

    pub fn feed(&self, utterance: u64, live_speech_with_preroll: &[f32]) {
        let live = live_speech_with_preroll;
        if self.over_soft_cap() || live.is_empty() {
            return;
        }
        let mut slot = self.session.lock().unwrap_or_else(|e| e.into_inner());
        let stale = slot
            .as_ref()
            .is_some_and(|s| s.utterance != utterance || live.len() < s.sent);
        if stale {
            *slot = None;
        }
        let session = slot.get_or_insert_with(|| self.open(utterance));
        if live.len() > session.sent {
            let sent = session.sent;
            session.push(&live[sent..]);
        }
    }

    pub fn abort(&self) {
        *self.session.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    pub fn abandon(&self) -> BilledSeconds {
        self.session
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .map_or(0.0, |session| session.billable_sec())
    }

    pub fn finish(&self, samples: &[f32]) -> Result<CloudResult, BilledSeconds> {
        if self.over_soft_cap() || samples.is_empty() {
            self.abort();
            return Err(0.0);
        }
        let started = Instant::now();
        let session = {
            let mut slot = self.session.lock().unwrap_or_else(|e| e.into_inner());
            let streamed_this_recording = slot.as_ref().is_some_and(|s| s.started_like(samples));
            let mut session = if streamed_this_recording {
                slot.take().expect("checked above")
            } else {
                self.open(u64::MAX)
            };
            if samples.len() > session.sent {
                let sent = session.sent;
                session.push(&samples[sent..]);
            }
            session
        };
        let _ = session.tx.send(Cmd::Commit);
        let outcome = session.done.recv_timeout(FINAL_TIMEOUT);
        let final_ms = started.elapsed().as_millis() as u64;
        let audio_sec = session.sent as f64 / f64::from(RATE);
        let billed = session.billable_sec();
        match outcome {
            Ok(Ok(text)) => Ok(CloudResult {
                text: text.trim().to_owned(),
                final_ms,
                audio_sec,
            }),
            Ok(Err(error)) => {
                tracing::warn!(provider = self.provider, %error, billed, "cloud_stt_failed_local_fallback");
                Err(billed)
            }
            Err(_) => {
                tracing::warn!(provider = self.provider, final_ms, billed, "cloud_stt_timeout_local_fallback");
                Err(billed)
            }
        }
    }

    fn open(&self, utterance: u64) -> Session {
        let (tx, rx) = crossbeam_channel::unbounded();
        let (done_tx, done) = crossbeam_channel::bounded(1);
        let connector = self.connector.clone();
        let never_connected = Arc::new(AtomicBool::new(false));
        let connect_state = never_connected.clone();
        let spawned = std::thread::Builder::new()
            .name("chief-cloud-stt".into())
            .spawn(move || {
                if let Some(result) = run_session(connector.as_ref(), &rx, &connect_state) {
                    let _ = done_tx.send(result);
                }
            });
        if let Err(error) = spawned {
            tracing::warn!(%error, "Could not start the cloud STT session thread");
        }
        Session {
            tx,
            done,
            never_connected,
            sent: 0,
            utterance,
            head: Vec::with_capacity(CHUNK_SAMPLES),
        }
    }
}

pub fn stt_cost_usd(provider: &str, usd_per_hour: f64, audio_sec: f64) -> f64 {
    match provider {
        "local" => 0.0,
        _ => audio_sec / 3600.0 * usd_per_hour,
    }
}

/// Audio time plus the keyterms surcharge when the session carried keyterms.
pub fn stt_cost_with_keyterms_usd(
    provider: &str,
    usd_per_hour: f64,
    keyterms_usd_per_hour: f64,
    keyterms: bool,
    audio_sec: f64,
) -> f64 {
    let surcharge = if keyterms { keyterms_usd_per_hour } else { 0.0 };
    stt_cost_usd(provider, usd_per_hour + surcharge, audio_sec)
}

/// Closes the socket and logs `stt_ws_closed`, so the log shows that no connection stays open.
fn close_socket(transport: &mut Option<Box<dyn Transport>>, opened: &mut Option<Instant>, reason: &'static str) {
    if let Some(mut t) = transport.take() {
        t.close();
        let session_ms = opened.take().map_or(0, |at| at.elapsed().as_millis() as u64);
        tracing::info!(reason, session_ms, "stt_ws_closed");
        t.closed(reason);
    }
}

fn run_session(
    connector: &dyn Connector,
    rx: &Receiver<Cmd>,
    never_connected: &AtomicBool,
) -> Option<Result<String>> {
    let mut history: Vec<f32> = Vec::new();
    let mut pending: Vec<f32> = Vec::new();
    let mut may_reconnect = true;
    let mut opened = None;
    let mut transport = match connector.connect() {
        Ok(transport) => {
            opened = Some(Instant::now());
            Some(transport)
        }
        Err(error) => {
            tracing::warn!(%error, "cloud_stt_connect_failed");
            never_connected.store(true, Ordering::Release);
            None
        }
    };
    loop {
        match rx.recv_timeout(IDLE_CLOSE) {
            Ok(Cmd::Audio(samples)) => {
                history.extend_from_slice(&samples);
                pending.extend_from_slice(&samples);
                if pending.len() >= CHUNK_SAMPLES {
                    if send_or_reconnect(connector, &mut transport, &mut opened, &mut may_reconnect, &history, &pending, false) {
                        never_connected.store(false, Ordering::Release);
                    }
                    pending.clear();
                }
            }
            Ok(Cmd::Commit) => {
                let result = commit(connector, &mut transport, &mut opened, &mut may_reconnect, &history, &pending);
                if transport.is_some() {
                    never_connected.store(false, Ordering::Release);
                }
                close_socket(&mut transport, &mut opened, if result.is_ok() { "committed" } else { "commit_failed" });
                return Some(result);
            }
            Err(RecvTimeoutError::Timeout) => {
                close_socket(&mut transport, &mut opened, "idle");
                return None;
            }
            Err(RecvTimeoutError::Disconnected) => {
                close_socket(&mut transport, &mut opened, "aborted");
                return None;
            }
        }
    }
}

fn send_or_reconnect(
    connector: &dyn Connector,
    transport: &mut Option<Box<dyn Transport>>,
    opened: &mut Option<Instant>,
    may_reconnect: &mut bool,
    history: &[f32],
    chunk: &[f32],
    commit: bool,
) -> bool {
    if let Some(t) = transport.as_mut() {
        if t.send(audio_message(chunk, commit)).is_ok() {
            return true;
        }
        close_socket(transport, opened, "send_failed");
    }
    if !std::mem::take(may_reconnect) {
        return false;
    }
    tracing::info!("cloud_stt_reconnect");
    *transport = connector.connect().ok();
    if transport.is_some() {
        *opened = Some(Instant::now());
    }
    match transport.as_mut() {
        Some(t) => t.send(audio_message(history, commit)).is_ok(),
        None => false,
    }
}

fn commit(
    connector: &dyn Connector,
    transport: &mut Option<Box<dyn Transport>>,
    opened: &mut Option<Instant>,
    may_reconnect: &mut bool,
    history: &[f32],
    pending: &[f32],
) -> Result<String> {
    if !send_or_reconnect(connector, transport, opened, may_reconnect, history, pending, true) {
        bail!("cloud STT connection is down");
    }
    let deadline = Instant::now() + FINAL_TIMEOUT;
    let t = transport.as_mut().context("cloud STT connection is down")?;
    loop {
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            bail!("cloud STT gave no committed transcript in time");
        }
        let Some(text) = t.recv(left)? else { continue };
        if let Some(done) = parse_server_message(&text)? {
            return Ok(done);
        }
    }
}

pub fn parse_server_message(text: &str) -> Result<Option<String>> {
    let value: serde_json::Value =
        serde_json::from_str(text).context("cloud STT sent invalid JSON")?;
    let kind = value["message_type"].as_str().unwrap_or_default();
    match kind {
        "committed_transcript" | "committed_transcript_with_timestamps" => {
            Ok(Some(value["text"].as_str().unwrap_or_default().to_owned()))
        }
        _ if value.get("error").is_some() => bail!("cloud STT error {kind}"),
        _ => Ok(None),
    }
}

pub fn audio_message(samples: &[f32], commit: bool) -> String {
    let mut pcm = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        let s = if s.is_finite() { s.clamp(-1.0, 1.0) } else { 0.0 };
        pcm.extend_from_slice(&((s * 32767.0).round() as i16).to_le_bytes());
    }
    serde_json::json!({
        "message_type": "input_audio_chunk",
        "audio_base_64": base64::engine::general_purpose::STANDARD.encode(pcm),
        "commit": commit,
        "sample_rate": RATE,
    })
    .to_string()
}

struct ElevenLabs {
    key: String,
    url: String,
}

impl Connector for ElevenLabs {
    fn connect(&self) -> Result<Box<dyn Transport>> {
        use tokio_tungstenite::tungstenite::{client::IntoClientRequest, http::HeaderValue};
        let mut request = self.url.as_str().into_client_request()?;
        let mut key_header = HeaderValue::from_str(&self.key).context("ElevenLabs key is not a valid header")?;
        key_header.set_sensitive(true);
        request.headers_mut().insert("xi-api-key", key_header);
        let (ws, _) = tauri::async_runtime::block_on(async {
            tokio::time::timeout(Duration::from_secs(2), tokio_tungstenite::connect_async(request))
                .await
        })
        .context("cloud STT connect timed out")?
        .context("cloud STT connect failed")?;
        Ok(Box::new(Ws(ws)))
    }
}

struct Ws(
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>,
);

impl Transport for Ws {
    fn send(&mut self, text: String) -> Result<()> {
        use futures_util::SinkExt;
        use tokio_tungstenite::tungstenite::Message;
        tauri::async_runtime::block_on(self.0.send(Message::text(text)))?;
        Ok(())
    }

    fn recv(&mut self, timeout: Duration) -> Result<Option<String>> {
        use futures_util::StreamExt;
        use tokio_tungstenite::tungstenite::Message;
        let next = tauri::async_runtime::block_on(async {
            tokio::time::timeout(timeout, self.0.next()).await
        });
        match next {
            Err(_) => Ok(None),
            Ok(None) => bail!("cloud STT closed the connection"),
            Ok(Some(message)) => match message? {
                Message::Text(text) => Ok(Some(text.to_string())),
                Message::Close(_) => bail!("cloud STT closed the connection"),
                _ => Ok(None),
            },
        }
    }

    fn close(&mut self) {
        // Bounded: a stalled peer must not keep the session thread alive.
        let _ = tauri::async_runtime::block_on(async {
            tokio::time::timeout(Duration::from_secs(1), self.0.close(None)).await
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::kws_vad::{SpeechTracker, Utterance};
    use std::sync::atomic::AtomicUsize;

    #[derive(Default)]
    struct Mock {
        sent: Arc<Mutex<Vec<String>>>,
        connects: AtomicUsize,
        fail_connects: usize,
        drop_first_socket_after_sends: Option<usize>,
        never_answers: bool,
        connect_delay: Duration,
        closes: Arc<AtomicUsize>,
        by_socket: Arc<Mutex<Vec<Vec<String>>>>,
        close_reasons: Arc<Mutex<Vec<&'static str>>>,
    }

    struct MockTransport {
        close_reasons: Arc<Mutex<Vec<&'static str>>>,
        closes: Arc<AtomicUsize>,
        by_socket: Arc<Mutex<Vec<Vec<String>>>>,
        index: usize,
        sent: Arc<Mutex<Vec<String>>>,
        sends_left: Option<usize>,
        committed: bool,
        never_answers: bool,
    }

    impl Transport for MockTransport {
        fn send(&mut self, text: String) -> Result<()> {
            if let Some(left) = self.sends_left.as_mut() {
                if *left == 0 {
                    bail!("socket dropped");
                }
                *left -= 1;
            }
            self.committed |= text.contains("\"commit\":true");
            self.by_socket.lock().unwrap()[self.index].push(text.clone());
            self.sent.lock().unwrap().push(text);
            Ok(())
        }
        fn recv(&mut self, timeout: Duration) -> Result<Option<String>> {
            if self.committed && !self.never_answers {
                self.committed = false;
                return Ok(Some(
                    r#"{"message_type":"committed_transcript","text":" Открой Notes "}"#.into(),
                ));
            }
            std::thread::sleep(timeout.min(Duration::from_millis(20)));
            Ok(None)
        }
        fn close(&mut self) {
            self.closes.fetch_add(1, Ordering::SeqCst);
        }
        fn closed(&mut self, reason: &'static str) {
            self.close_reasons.lock().unwrap().push(reason);
        }
    }

    impl Connector for Mock {
        fn connect(&self) -> Result<Box<dyn Transport>> {
            std::thread::sleep(self.connect_delay);
            let n = self.connects.fetch_add(1, Ordering::SeqCst);
            if n < self.fail_connects {
                bail!("network down");
            }
            let index = {
                let mut sockets = self.by_socket.lock().unwrap();
                sockets.push(Vec::new());
                sockets.len() - 1
            };
            Ok(Box::new(MockTransport {
                close_reasons: self.close_reasons.clone(),
                closes: self.closes.clone(),
                by_socket: self.by_socket.clone(),
                index,
                sent: self.sent.clone(),
                sends_left: if n == self.fail_connects {
                    self.drop_first_socket_after_sends
                } else {
                    None
                },
                committed: false,
                never_answers: self.never_answers,
            }))
        }
    }

    fn decode(message: &str) -> Vec<u8> {
        let v: serde_json::Value = serde_json::from_str(message).unwrap();
        base64::engine::general_purpose::STANDARD
            .decode(v["audio_base_64"].as_str().unwrap())
            .unwrap()
    }

    fn audio_bytes(messages: &[String]) -> usize {
        messages.iter().map(|m| decode(m).len()).sum()
    }

    fn first_sample(message: &str) -> i16 {
        let pcm = decode(message);
        i16::from_le_bytes([pcm[0], pcm[1]])
    }

    const FRAME: usize = 512;

    fn drive_like_capture_loop(
        cloud: &CloudStt,
        utterance: u64,
        tracker: &mut SpeechTracker,
        frame: &[f32],
        vad: bool,
    ) {
        if matches!(tracker.push(frame, vad, false), Utterance::Waiting) && tracker.speech_started() {
            cloud.feed(utterance, tracker.live_samples());
        }
    }

    #[test]
    fn silence_sends_zero_audio_bytes_and_speech_sends_preroll_first() {
        let mock = Arc::new(Mock::default());
        let cloud = CloudStt::new("mock", mock.clone());
        let mut tracker = SpeechTracker::new(350, 600_000);
        for _ in 0..(RATE as usize * 20 / FRAME) {
            drive_like_capture_loop(&cloud, 0, &mut tracker, &[0.01; FRAME], false);
        }
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(mock.connects.load(Ordering::SeqCst), 0, "silence must not open a socket");
        assert!(mock.sent.lock().unwrap().is_empty());

        drive_like_capture_loop(&cloud, 0, &mut tracker, &[0.25; FRAME], false);
        for _ in 0..5 {
            drive_like_capture_loop(&cloud, 0, &mut tracker, &[0.5; FRAME], true);
        }
        let result = cloud.finish(tracker.live_samples()).expect("mock transcript");
        assert_eq!(result.text, "Открой Notes");
        let sent = mock.sent.lock().unwrap().clone();
        let pcm: Vec<u8> = sent.iter().flat_map(|m| decode(m)).collect();
        let preroll_value = (0.25_f32 * 32767.0).round() as i16;
        let speech_value = (0.5_f32 * 32767.0).round() as i16;
        let first_speech = pcm
            .chunks_exact(2)
            .position(|b| i16::from_le_bytes([b[0], b[1]]) == speech_value)
            .unwrap();
        let first_preroll = pcm
            .chunks_exact(2)
            .position(|b| i16::from_le_bytes([b[0], b[1]]) == preroll_value)
            .unwrap();
        assert!(first_preroll < first_speech, "the pre-roll goes out before the speech");
        assert_eq!(first_sample(&sent[0]), (0.01_f32 * 32767.0).round() as i16);
        assert_eq!(audio_bytes(&sent), tracker.live_samples().len() * 2, "each sample sent once");
        assert!(sent.last().unwrap().contains("\"commit\":true"));
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(mock.closes.load(Ordering::SeqCst), 1, "the socket closes after the commit");
    }

    #[test]
    fn each_utterance_cold_opens_a_new_socket_without_losing_the_first_syllable() {
        let mock = Arc::new(Mock {
            connect_delay: Duration::from_millis(300),
            ..Mock::default()
        });
        let cloud = CloudStt::new("mock", mock.clone());
        let mut tracker = SpeechTracker::new(350, 600_000);
        let mut utterances = Vec::new();
        for utterance in 0..2 {
            for _ in 0..40 {
                drive_like_capture_loop(&cloud, utterance, &mut tracker, &[0.01; FRAME], false);
            }
            drive_like_capture_loop(&cloud, utterance, &mut tracker, &[0.2; FRAME], false);
            for _ in 0..3 {
                drive_like_capture_loop(&cloud, utterance, &mut tracker, &[0.5; FRAME], true);
            }
            let live = tracker.live_samples().to_vec();
            assert!(cloud.finish(&live).is_ok());
            utterances.push(live);
            tracker.reset_with_grace(600_000);
        }
        assert_eq!(mock.connects.load(Ordering::SeqCst), 2, "one socket per utterance");
        assert_eq!(mock.closes.load(Ordering::SeqCst), 2, "no socket stays open between utterances");
        let sent = mock.sent.lock().unwrap().clone();
        let mut pcm = Vec::new();
        for m in &sent {
            pcm.extend(decode(m));
        }
        let expected: Vec<u8> = utterances
            .iter()
            .flatten()
            .flat_map(|s| ((s * 32767.0).round() as i16).to_le_bytes())
            .collect();
        assert_eq!(pcm, expected, "audio queued during the cold connect arrives whole and in order");
    }

    #[test]
    fn next_utterance_streaming_before_the_worker_finishes_does_not_mix_audio() {
        let mock = Arc::new(Mock::default());
        let cloud = CloudStt::new("mock", mock.clone());
        let first = vec![0.1_f32; CHUNK_SAMPLES * 2];
        let second = vec![0.6_f32; CHUNK_SAMPLES * 2];
        cloud.feed(0, &first[..CHUNK_SAMPLES]);
        cloud.feed(1, &second[..CHUNK_SAMPLES]);
        assert!(cloud.finish(&first).is_ok());
        assert!(cloud.finish(&second).is_ok());
        let first_value = (0.1_f32 * 32767.0).round() as i16;
        let second_value = (0.6_f32 * 32767.0).round() as i16;
        let committed: Vec<Vec<i16>> = mock
            .by_socket
            .lock()
            .unwrap()
            .iter()
            .filter(|messages| messages.iter().any(|m| m.contains("\"commit\":true")))
            .map(|messages| {
                let pcm: Vec<u8> = messages.iter().flat_map(|m| decode(m)).collect();
                pcm.chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]])).collect()
            })
            .collect();
        assert_eq!(committed.len(), 2);
        assert!(committed.iter().any(|u| u.len() == first.len() && u.iter().all(|&s| s == first_value)));
        assert!(committed.iter().any(|u| u.len() == second.len() && u.iter().all(|&s| s == second_value)));
    }

    #[test]
    fn idle_session_closes_its_socket() {
        let mock = Arc::new(Mock::default());
        let cloud = CloudStt::new("mock", mock.clone());
        cloud.feed(0, &[0.3; 4000]);
        std::thread::sleep(IDLE_CLOSE + Duration::from_millis(300));
        assert_eq!(mock.closes.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn dropped_socket_reconnects_and_resends_the_whole_utterance() {
        let mock = Arc::new(Mock {
            drop_first_socket_after_sends: Some(1),
            ..Mock::default()
        });
        let cloud = CloudStt::new("mock", mock.clone());
        let speech = vec![0.3_f32; CHUNK_SAMPLES * 3];
        cloud.feed(0, &speech[..CHUNK_SAMPLES]);
        cloud.feed(0, &speech[..CHUNK_SAMPLES * 2]);
        let result = cloud.finish(&speech).expect("transcript after reconnect");
        assert_eq!(result.text, "Открой Notes");
        assert_eq!(mock.connects.load(Ordering::SeqCst), 2);
        let sent = mock.sent.lock().unwrap().clone();
        assert_eq!(audio_bytes(&sent[1..]), speech.len() * 2);
    }

    #[test]
    fn network_down_or_silent_provider_falls_back_without_hanging() {
        let down = Arc::new(Mock {
            fail_connects: usize::MAX,
            ..Mock::default()
        });
        let cloud = CloudStt::new("mock", down);
        let started = Instant::now();
        cloud.feed(0, &[0.3; 4000]);
        assert_eq!(cloud.finish(&[0.3; 8000]), Err(0.0), "nothing reached the provider, nothing billed");
        assert!(started.elapsed() < Duration::from_millis(500), "a dead network fails fast");

        let silent = Arc::new(Mock {
            never_answers: true,
            ..Mock::default()
        });
        let cloud = CloudStt::new("mock", silent);
        let started = Instant::now();
        assert_eq!(cloud.finish(&[0.3; 8000]), Err(0.5), "streamed audio is billed even without a transcript");
        assert!(started.elapsed() <= FINAL_TIMEOUT + Duration::from_millis(500));
    }

    #[test]
    fn soft_budget_cap_stops_all_cloud_audio() {
        let mock = Arc::new(Mock::default());
        let cloud = CloudStt::new("mock", mock.clone());
        cloud.set_over_soft_cap(true);
        cloud.feed(0, &[0.3; 8000]);
        assert!(cloud.finish(&[0.3; 8000]).is_err());
        assert_eq!(mock.connects.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn abandoned_short_burst_still_bills_what_was_streamed() {
        let cloud = CloudStt::new("mock", Arc::new(Mock::default()));
        cloud.feed(0, &[0.3; 8000]);
        assert_eq!(cloud.abandon(), 0.5);
        assert_eq!(cloud.abandon(), 0.0, "billed once");
    }

    #[test]
    fn aborted_session_never_commits() {
        let mock = Arc::new(Mock::default());
        let cloud = CloudStt::new("mock", mock.clone());
        cloud.feed(0, &[0.3; 4000]);
        cloud.abort();
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(mock.connects.load(Ordering::SeqCst), 1);
        assert!(!mock.sent.lock().unwrap().iter().any(|m| m.contains("\"commit\":true")));
    }

    #[test]
    fn every_closed_websocket_is_logged_with_reason_and_duration() {
        let mock = Mock::default();
        let (tx, rx) = crossbeam_channel::unbounded();
        tx.send(Cmd::Audio(vec![0.3; CHUNK_SAMPLES])).unwrap();
        tx.send(Cmd::Commit).unwrap();
        let result = run_session(&mock, &rx, &AtomicBool::new(false));
        assert_eq!(result.unwrap().unwrap().trim(), "Открой Notes");

        let (tx, rx) = crossbeam_channel::unbounded::<Cmd>();
        tx.send(Cmd::Audio(vec![0.3; 10])).unwrap();
        drop(tx);
        assert!(run_session(&mock, &rx, &AtomicBool::new(false)).is_none());

        assert_eq!(*mock.close_reasons.lock().unwrap(), vec!["committed", "aborted"], "stt_ws_closed fires once per socket");
        assert_eq!(mock.closes.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn keyterms_reach_the_url_and_are_billed_only_when_set() {
        assert_eq!(realtime_url(&[]), URL, "no keyterms: the URL is unchanged");
        let terms = clean_keyterms(&[" Chief ".into(), "".into(), "Chief".into(), "Notes & Co".into()]);
        assert_eq!(terms, vec!["Chief".to_string(), "Notes & Co".to_string()]);
        let url = realtime_url(&terms);
        assert!(url.ends_with("&keyterms=Chief&keyterms=Notes+%26+Co"), "{url}");
        assert_eq!(clean_keyterms(&["a1".to_string()]).len(), 1);
        let many: Vec<String> = (0..150).map(|i| format!("t{i}")).collect();
        assert_eq!(clean_keyterms(&many).len(), MAX_KEYTERMS);
        assert_eq!(clean_keyterms(&["x".repeat(600), "y".repeat(600)]).len(), 1, "1000 characters at most");

        let plain = stt_cost_with_keyterms_usd("elevenlabs", 0.22, 0.05, false, 3600.0);
        let with_terms = stt_cost_with_keyterms_usd("elevenlabs", 0.22, 0.05, true, 3600.0);
        assert!((plain - 0.22).abs() < 1e-12 && (with_terms - 0.27).abs() < 1e-12);
        assert_eq!(stt_cost_with_keyterms_usd("local", 0.22, 0.05, true, 3600.0), 0.0);
    }

    #[test]
    fn prices_cloud_seconds_and_keeps_local_free() {
        assert!((stt_cost_usd("elevenlabs", 0.22, 1800.0) - 0.11).abs() < 1e-9);
        assert_eq!(stt_cost_usd("local", 0.22, 3600.0), 0.0);
    }

    #[test]
    fn parses_provider_messages() {
        assert_eq!(
            parse_server_message(r#"{"message_type":"committed_transcript","text":"Push в Git"}"#)
                .unwrap(),
            Some("Push в Git".into())
        );
        assert_eq!(
            parse_server_message(r#"{"message_type":"partial_transcript","text":"Push"}"#).unwrap(),
            None
        );
        assert!(parse_server_message(r#"{"message_type":"auth_error","error":"bad key"}"#).is_err());
        let chunk: serde_json::Value =
            serde_json::from_str(&audio_message(&[0.5, -1.0], true)).unwrap();
        assert_eq!(chunk["message_type"], "input_audio_chunk");
        assert_eq!(chunk["sample_rate"], 16_000);
        assert_eq!(chunk["commit"], true);
    }
}
