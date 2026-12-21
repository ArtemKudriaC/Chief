//! Phase-level millisecond timing instrumentation for voice turns.
//! Records every stage from `stt_done` through `playback_drained` and `followup_end`,
//! emitting structured `tracing::info!` logs and appending to `~/.chief/voice-timing.log`.

#[cfg(not(test))]
use std::fs::{self, OpenOptions};
#[cfg(not(test))]
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU32, AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Instant;

#[cfg(not(test))]
use crate::config::Config;

static NEXT_TURN_ID: AtomicU64 = AtomicU64::new(1);
#[cfg(not(test))]
const MAX_LOG_BYTES: u64 = 256 * 1024;

#[derive(Debug)]
pub struct VoiceTurnMetrics {
    pub turn_id: u64,
    started_at: Instant,
    llm_first_token_ms: AtomicI64,
    first_sentence_enqueued_ms: AtomicI64,
    tts_ws_connect_ms: AtomicI64,
    tts_first_audio_chunk_ms: AtomicI64,
    audio_unit_ready_ms: AtomicI64,
    playback_started_ms: AtomicI64,
    playback_drained_ms: AtomicI64,
    followup_armed_ms: AtomicI64,
    followup_end_ms: AtomicI64,
    provider: Mutex<&'static str>,
    vpio_reused: AtomicBool,
    tts_pcm_rms_peak_bits: AtomicU32,
    output_cb_rms_peak_bits: AtomicU32,
    output_cb_frames: AtomicU64,
    followup_rms_peak_bits: AtomicU32,
    followup_frames: AtomicU64,
    interrupt_reason: Mutex<Option<String>>,
    edge_error: Mutex<Option<String>>,
    playback_logged: AtomicBool,
    followup_logged: AtomicBool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct VoiceTurnSnapshot {
    pub turn_id: u64,
    pub stt_done_ms: i64,
    pub llm_first_token_ms: i64,
    pub first_sentence_enqueued_ms: i64,
    pub tts_ws_connect_ms: i64,
    pub tts_first_audio_chunk_ms: i64,
    pub audio_unit_ready_ms: i64,
    pub playback_started_ms: i64,
    pub playback_drained_ms: i64,
    pub followup_armed_ms: i64,
    pub followup_end_ms: i64,
    pub provider: &'static str,
    pub vpio_reused: bool,
    pub tts_pcm_rms_peak: f32,
    pub output_cb_rms_peak: f32,
    pub output_cb_frames: u64,
    pub followup_rms_peak: f32,
    pub followup_frames: u64,
    pub interrupt_reason: Option<String>,
    pub edge_error: Option<String>,
}

impl VoiceTurnMetrics {
    pub fn start() -> Self {
        Self {
            turn_id: NEXT_TURN_ID.fetch_add(1, Ordering::Relaxed),
            started_at: Instant::now(),
            llm_first_token_ms: AtomicI64::new(-1),
            first_sentence_enqueued_ms: AtomicI64::new(-1),
            tts_ws_connect_ms: AtomicI64::new(-1),
            tts_first_audio_chunk_ms: AtomicI64::new(-1),
            audio_unit_ready_ms: AtomicI64::new(-1),
            playback_started_ms: AtomicI64::new(-1),
            playback_drained_ms: AtomicI64::new(-1),
            followup_armed_ms: AtomicI64::new(-1),
            followup_end_ms: AtomicI64::new(-1),
            provider: Mutex::new("none"),
            vpio_reused: AtomicBool::new(false),
            tts_pcm_rms_peak_bits: AtomicU32::new(0.0_f32.to_bits()),
            output_cb_rms_peak_bits: AtomicU32::new(0.0_f32.to_bits()),
            output_cb_frames: AtomicU64::new(0),
            followup_rms_peak_bits: AtomicU32::new(0.0_f32.to_bits()),
            followup_frames: AtomicU64::new(0),
            interrupt_reason: Mutex::new(None),
            edge_error: Mutex::new(None),
            playback_logged: AtomicBool::new(false),
            followup_logged: AtomicBool::new(false),
        }
    }

    #[inline]
    fn elapsed_ms(&self) -> i64 {
        self.started_at.elapsed().as_millis().min(i64::MAX as u128) as i64
    }

    #[inline]
    fn set_once(slot: &AtomicI64, val: i64) {
        let _ = slot.compare_exchange(-1, val, Ordering::AcqRel, Ordering::Acquire);
    }

    pub fn mark_llm_first_token(&self) {
        Self::set_once(&self.llm_first_token_ms, self.elapsed_ms());
    }

    pub fn mark_first_sentence_enqueued(&self) {
        Self::set_once(&self.first_sentence_enqueued_ms, self.elapsed_ms());
    }

    pub fn mark_tts_ws_connect(&self) {
        Self::set_once(&self.tts_ws_connect_ms, self.elapsed_ms());
    }

    pub fn mark_tts_first_audio_chunk(&self) {
        Self::set_once(&self.tts_first_audio_chunk_ms, self.elapsed_ms());
    }

    pub fn mark_audio_unit_ready(&self, reused: bool) {
        if self
            .audio_unit_ready_ms
            .compare_exchange(-1, self.elapsed_ms(), Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            self.vpio_reused.store(reused, Ordering::Release);
        }
    }

    pub fn mark_playback_started(&self) {
        Self::set_once(&self.playback_started_ms, self.elapsed_ms());
    }

    pub fn mark_playback_drained(&self) {
        self.playback_drained_ms
            .store(self.elapsed_ms(), Ordering::Release);
    }

    pub fn mark_followup_armed(&self) {
        Self::set_once(&self.followup_armed_ms, self.elapsed_ms());
    }

    pub fn set_provider(&self, provider: &'static str) {
        *self.provider.lock().unwrap_or_else(|e| e.into_inner()) = provider;
    }

    pub fn set_edge_error(&self, err: impl Into<String>) {
        *self.edge_error.lock().unwrap_or_else(|e| e.into_inner()) = Some(err.into());
    }

    pub fn set_interrupt_reason(&self, reason: impl Into<String>) {
        *self
            .interrupt_reason
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(reason.into());
    }

    #[inline]
    fn update_peak(slot: &AtomicU32, rms: f32) {
        if !rms.is_finite() || rms <= 0.0 {
            return;
        }
        let mut cur = slot.load(Ordering::Relaxed);
        while rms > f32::from_bits(cur) {
            match slot.compare_exchange_weak(
                cur,
                rms.to_bits(),
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
    }

    pub fn observe_tts_pcm_rms(&self, rms: f32) {
        Self::update_peak(&self.tts_pcm_rms_peak_bits, rms);
    }

    pub fn observe_output_cb_rms(&self, rms: f32, frames: u64) {
        self.output_cb_frames.fetch_add(frames, Ordering::Relaxed);
        Self::update_peak(&self.output_cb_rms_peak_bits, rms);
    }

    pub fn observe_followup_rms(&self, rms: f32) {
        self.followup_frames.fetch_add(1, Ordering::Relaxed);
        Self::update_peak(&self.followup_rms_peak_bits, rms);
    }

    pub fn snapshot(&self) -> VoiceTurnSnapshot {
        VoiceTurnSnapshot {
            turn_id: self.turn_id,
            stt_done_ms: 0,
            llm_first_token_ms: self.llm_first_token_ms.load(Ordering::Acquire),
            first_sentence_enqueued_ms: self.first_sentence_enqueued_ms.load(Ordering::Acquire),
            tts_ws_connect_ms: self.tts_ws_connect_ms.load(Ordering::Acquire),
            tts_first_audio_chunk_ms: self.tts_first_audio_chunk_ms.load(Ordering::Acquire),
            audio_unit_ready_ms: self.audio_unit_ready_ms.load(Ordering::Acquire),
            playback_started_ms: self.playback_started_ms.load(Ordering::Acquire),
            playback_drained_ms: self.playback_drained_ms.load(Ordering::Acquire),
            followup_armed_ms: self.followup_armed_ms.load(Ordering::Acquire),
            followup_end_ms: self.followup_end_ms.load(Ordering::Acquire),
            provider: *self.provider.lock().unwrap_or_else(|e| e.into_inner()),
            vpio_reused: self.vpio_reused.load(Ordering::Acquire),
            tts_pcm_rms_peak: f32::from_bits(self.tts_pcm_rms_peak_bits.load(Ordering::Acquire)),
            output_cb_rms_peak: f32::from_bits(self.output_cb_rms_peak_bits.load(Ordering::Acquire)),
            output_cb_frames: self.output_cb_frames.load(Ordering::Acquire),
            followup_rms_peak: f32::from_bits(self.followup_rms_peak_bits.load(Ordering::Acquire)),
            followup_frames: self.followup_frames.load(Ordering::Acquire),
            interrupt_reason: self
                .interrupt_reason
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone(),
            edge_error: self
                .edge_error
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone(),
        }
    }

    pub fn log_playback_summary(&self) {
        if self.playback_logged.swap(true, Ordering::AcqRel) {
            return;
        }
        let s = self.snapshot();
        let enqueue_to_playback_ms =
            if s.first_sentence_enqueued_ms >= 0 && s.playback_started_ms >= 0 {
                s.playback_started_ms - s.first_sentence_enqueued_ms
            } else {
                -1
            };
        let err_str = s.edge_error.as_deref().unwrap_or("none");
        let int_str = s.interrupt_reason.as_deref().unwrap_or("none");
        tracing::info!(
            turn_id = s.turn_id,
            provider = s.provider,
            vpio_reused = s.vpio_reused,
            stt_done_ms = s.stt_done_ms,
            llm_first_token_ms = s.llm_first_token_ms,
            first_sentence_enqueued_ms = s.first_sentence_enqueued_ms,
            tts_ws_connect_ms = s.tts_ws_connect_ms,
            tts_first_audio_chunk_ms = s.tts_first_audio_chunk_ms,
            audio_unit_ready_ms = s.audio_unit_ready_ms,
            playback_started_ms = s.playback_started_ms,
            enqueue_to_playback_ms,
            playback_drained_ms = s.playback_drained_ms,
            tts_pcm_rms_peak = format!("{:.4}", s.tts_pcm_rms_peak),
            output_cb_rms_peak = format!("{:.4}", s.output_cb_rms_peak),
            output_cb_frames = s.output_cb_frames,
            edge_error = err_str,
            interrupt_reason = int_str,
            "voice_turn_playback_timing"
        );
        let line = format!(
            "turn={} phase=playback provider={} vpio_reused={} stt_done_ms={} llm_first_token_ms={} first_sentence_enqueued_ms={} tts_ws_connect_ms={} tts_first_audio_chunk_ms={} audio_unit_ready_ms={} playback_started_ms={} enqueue_to_playback_ms={} playback_drained_ms={} tts_pcm_rms_peak={:.4} output_cb_rms_peak={:.4} output_cb_frames={} edge_error={:?} interrupt_reason={:?}",
            s.turn_id,
            s.provider,
            s.vpio_reused,
            s.stt_done_ms,
            s.llm_first_token_ms,
            s.first_sentence_enqueued_ms,
            s.tts_ws_connect_ms,
            s.tts_first_audio_chunk_ms,
            s.audio_unit_ready_ms,
            s.playback_started_ms,
            enqueue_to_playback_ms,
            s.playback_drained_ms,
            s.tts_pcm_rms_peak,
            s.output_cb_rms_peak,
            s.output_cb_frames,
            err_str,
            int_str,
        );
        append_log_line(&line);
    }

    pub fn log_followup_end(&self, reason: &'static str) {
        if self.followup_logged.swap(true, Ordering::AcqRel) {
            return;
        }
        self.followup_end_ms
            .store(self.elapsed_ms(), Ordering::Release);
        let s = self.snapshot();
        tracing::info!(
            turn_id = s.turn_id,
            provider = s.provider,
            playback_drained_ms = s.playback_drained_ms,
            followup_armed_ms = s.followup_armed_ms,
            followup_end_ms = s.followup_end_ms,
            followup_end_reason = reason,
            followup_rms_peak = format!("{:.4}", s.followup_rms_peak),
            followup_frames = s.followup_frames,
            "voice_turn_followup_timing"
        );
        let line = format!(
            "turn={} phase=followup provider={} playback_drained_ms={} followup_armed_ms={} followup_end_ms={} followup_end_reason={} followup_rms_peak={:.4} followup_frames={}",
            s.turn_id,
            s.provider,
            s.playback_drained_ms,
            s.followup_armed_ms,
            s.followup_end_ms,
            reason,
            s.followup_rms_peak,
            s.followup_frames,
        );
        append_log_line(&line);
    }
}

pub fn log_stt_final(provider: &str, final_ms: u64, audio_sec: f64, cost_usd: f64, transcript: &str) {
    tracing::info!(
        target: "chief::audio",
        stt_provider = provider,
        stt_final_ms = final_ms,
        stt_audio_sec = format!("{audio_sec:.2}"),
        cost_usd = format!("{cost_usd:.6}"),
        final_transcript = %transcript,
        "stt_final_transcript"
    );
}

#[allow(clippy::too_many_arguments)]
pub fn log_stt_capture_stats(
    source: &str,
    hw_rate: u32,
    channels: u32,
    format_flags: u32,
    samples: &[f32],
    raw_peak: f32,
    wav_dumped: bool,
    whisper_mode: bool,
    ptt_active_rms: f32,
) {
    let mut sum_sq = 0.0_f64;
    let mut peak = 0.0_f32;
    let mut clipped = 0usize;
    let mut zero_frames = 0usize;
    for chunk in samples.chunks(512) {
        let mut frame_peak = 0.0_f32;
        for &s in chunk {
            let a = s.abs();
            if a > peak {
                peak = a;
            }
            if a > frame_peak {
                frame_peak = a;
            }
            if a >= 0.975 {
                clipped += 1;
            }
            sum_sq += f64::from(s) * f64::from(s);
        }
        if frame_peak < 1e-6 {
            zero_frames += 1;
        }
    }
    let rms_avg = if samples.is_empty() {
        0.0
    } else {
        (sum_sq / samples.len() as f64).sqrt() as f32
    };
    let audio_duration_ms = samples.len() as u64 * 1000 / 16_000;
    let peak_dbfs = 20.0 * peak.max(1e-6).log10();
    let rms_dbfs = 20.0 * rms_avg.max(1e-6).log10();
    tracing::info!(
        source,
        hw_rate,
        channels,
        format_flags,
        samples = samples.len(),
        audio_duration_ms,
        peak_dbfs = format!("{peak_dbfs:.1}"),
        rms_dbfs = format!("{rms_dbfs:.1}"),
        clipped_samples = clipped,
        rms_avg = format!("{rms_avg:.4}"),
        rms_peak = format!("{peak:.4}"),
        raw_peak = format!("{raw_peak:.4}"),
        clipped,
        zero_frames,
        wav_dumped,
        whisper_mode,
        ptt_active_rms = format!("{ptt_active_rms:.4}"),
        "stt_capture_diagnostics"
    );
    let line = format!(
        "phase=stt_capture source={source} hw_rate={hw_rate} channels={channels} format_flags=0x{format_flags:x} samples={} audio_duration_ms={audio_duration_ms} peak_dbfs={peak_dbfs:.1} rms_dbfs={rms_dbfs:.1} clipped_samples={clipped} rms_avg={rms_avg:.4} rms_peak={peak:.4} raw_peak={raw_peak:.4} clipped={clipped} zero_frames={zero_frames} wav_dumped={wav_dumped} whisper_mode={whisper_mode} ptt_active_rms={ptt_active_rms:.4}",
        samples.len()
    );
    append_log_line(&line);
}

fn append_log_line(line: &str) {
    #[cfg(test)]
    {
        let _ = line;
    }
    #[cfg(not(test))]
    {
        let dir = Config::chief_dir();
        let _ = fs::create_dir_all(&dir);
        let path = dir.join("voice-timing.log");
        if let Ok(meta) = fs::metadata(&path) {
            if meta.len() > MAX_LOG_BYTES {
                let _ = fs::write(&path, "");
            }
        }
        if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(&path) {
            let ts = chrono::Local::now().format("%Y-%m-%d %H:%M:%S%.3f");
            let _ = writeln!(file, "[{ts}] {line}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;
    use std::time::Duration;

    #[test]
    fn records_monotonic_phase_timestamps_and_followup_rms_peak() {
        let m = VoiceTurnMetrics::start();
        m.set_provider("edge");
        m.mark_llm_first_token();
        m.mark_first_sentence_enqueued();
        m.mark_tts_ws_connect();
        m.mark_tts_first_audio_chunk();
        m.mark_audio_unit_ready(true);
        m.mark_playback_started();
        thread::sleep(Duration::from_millis(5));
        m.mark_playback_drained();
        thread::sleep(Duration::from_millis(5));
        m.mark_followup_armed();
        m.observe_followup_rms(0.012);
        m.observe_followup_rms(0.085);
        m.observe_followup_rms(0.031);

        let snap = m.snapshot();
        assert_eq!(snap.stt_done_ms, 0);
        assert_eq!(snap.provider, "edge");
        assert!(snap.vpio_reused);
        assert!(snap.playback_drained_ms >= snap.playback_started_ms);
        assert!(
            snap.followup_armed_ms >= snap.playback_drained_ms,
            "follow-up must be armed strictly after playback drains"
        );
        assert_eq!(snap.followup_frames, 3);
        assert!((snap.followup_rms_peak - 0.085).abs() < 1e-5);
    }

    #[test]
    fn final_stt_log_line_carries_provider_latency_audio_and_cost() {
        #[derive(Clone, Default)]
        struct Buf(std::sync::Arc<Mutex<Vec<u8>>>);
        impl std::io::Write for Buf {
            fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(data);
                Ok(data.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let buf = Buf::default();
        let sink = buf.clone();
        let subscriber = tracing_subscriber::fmt()
            .with_writer(move || sink.clone())
            .with_ansi(false)
            .finish();
        tracing::subscriber::with_default(subscriber, || {
            log_stt_final("elevenlabs", 212, 1.5, 0.0000917, "Открой Notes");
        });
        let line = String::from_utf8(buf.0.lock().unwrap().clone()).unwrap();
        for field in [
            "stt_provider=\"elevenlabs\"",
            "stt_final_ms=212",
            "stt_audio_sec=\"1.50\"",
            "cost_usd=\"0.000092\"",
            "final_transcript=Открой Notes",
        ] {
            assert!(line.contains(field), "missing {field} in {line}");
        }
    }
}
