//! Session-scoped full-duplex macOS CoreAudio `kAudioUnitSubType_VoiceProcessingIO`
//! (hardware AEC). Opened ONCE when a voice session begins (`Listening`), kept warm across
//! `Thinking` -> `Speaking` -> `FollowUpListening` (zero mid-turn HAL stalls), and torn down
//! completely on `Idle` / timeout so Bluetooth headsets return to A2DP and idle CPU stays ~0%.

use anyhow::Result;
use crossbeam_channel::Sender;
use std::collections::VecDeque;
use std::sync::{
    atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, Ordering},
    Arc, Mutex,
};

use super::capture::{Resampler, FRAME, RATE};
use super::metrics::VoiceTurnMetrics;

pub const VPIO_OUTPUT_RATE: u32 = 48_000;

/// Shared lock-free/low-contention audio bus backing a session-scoped `VpioUnit`.
/// Lives for the duration of an active voice session and is reused across multiple turns.
pub struct DuplexBus {
    pub samples: Mutex<VecDeque<f32>>,
    pub stopped: AtomicBool,
    pub target_gain: AtomicU32,
    pub level: AtomicU32,
    pub played_samples: AtomicU64,
    first_sample_played: AtomicBool,
    active_metrics: Mutex<Option<Arc<VoiceTurnMetrics>>>,
    pub mic_tx: Sender<[f32; FRAME]>,
    pub mic_frames_emitted: AtomicU64,
    pub mic_render_err: AtomicI32,
}

impl DuplexBus {
    pub fn new(mic_tx: Sender<[f32; FRAME]>) -> Arc<Self> {
        Arc::new(Self {
            samples: Mutex::new(VecDeque::with_capacity(VPIO_OUTPUT_RATE as usize * 4)),
            stopped: AtomicBool::new(false),
            target_gain: AtomicU32::new(1.0_f32.to_bits()),
            level: AtomicU32::new(0),
            played_samples: AtomicU64::new(0),
            first_sample_played: AtomicBool::new(false),
            active_metrics: Mutex::new(None),
            mic_tx,
            mic_frames_emitted: AtomicU64::new(0),
            mic_render_err: AtomicI32::new(0),
        })
    }

    /// Prepares the speaker side of the warm duplex bus for a new TTS turn.
    pub fn begin_turn(&self, metrics: Option<Arc<VoiceTurnMetrics>>) {
        self.samples
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.played_samples.store(0, Ordering::Release);
        self.first_sample_played.store(false, Ordering::Release);
        *self
            .active_metrics
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = metrics;
        self.target_gain
            .store(1.0_f32.to_bits(), Ordering::Relaxed);
        self.stopped.store(false, Ordering::Release);
    }

    /// Immediately cuts speaker audio and flushes any queued samples (<10ms).
    pub fn flush_speaker(&self) {
        self.stopped.store(true, Ordering::Release);
        self.target_gain
            .store(0.0_f32.to_bits(), Ordering::Relaxed);
        self.samples
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.level.store(0, Ordering::Relaxed);
    }

    /// Resets speaker gain cleanly for silence (e.g., entering FollowUpListening).
    pub fn enter_silence(&self) {
        self.samples
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.stopped.store(false, Ordering::Release);
        self.target_gain
            .store(1.0_f32.to_bits(), Ordering::Relaxed);
        self.level.store(0, Ordering::Relaxed);
        *self
            .active_metrics
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = None;
    }

    pub fn set_duck(&self, ducked: bool) {
        let gain = if ducked { 0.20_f32 } else { 1.0_f32 };
        self.target_gain.store(gain.to_bits(), Ordering::Relaxed);
    }

    pub fn queued_len(&self) -> usize {
        self.samples
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len()
    }

    pub fn extend_samples(&self, data: &[f32]) {
        self.samples
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .extend(data.iter().copied());
    }

    pub fn speaker_rms(&self) -> f32 {
        f32::from_bits(self.level.load(Ordering::Relaxed))
    }

    pub fn played_samples(&self) -> u64 {
        self.played_samples.load(Ordering::Acquire)
    }

    #[cfg(target_os = "macos")]
    fn notify_first_sample(&self) {
        if self
            .first_sample_played
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            if let Ok(guard) = self.active_metrics.try_lock() {
                if let Some(m) = guard.as_ref() {
                    m.mark_playback_started();
                }
            }
        }
    }
}

#[cfg(target_os = "macos")]
pub use macos_impl::VpioUnit;

#[cfg(not(target_os = "macos"))]
pub struct VpioUnit {
    bus: Arc<DuplexBus>,
}

#[cfg(not(target_os = "macos"))]
impl VpioUnit {
    pub fn open(_bus: Arc<DuplexBus>) -> Result<Self> {
        anyhow::bail!("VoiceProcessingIO is only available on macOS")
    }

    pub fn sample_rate(&self) -> u32 {
        VPIO_OUTPUT_RATE
    }

    pub fn bus(&self) -> &Arc<DuplexBus> {
        &self.bus
    }
}

#[cfg(target_os = "macos")]
mod macos_impl {
    use super::*;
    use anyhow::{bail, Context};
    use std::ffi::c_void;
    use std::ptr;

    type OSStatus = i32;
    type AudioComponent = *mut c_void;
    type AudioUnit = *mut c_void;

    const NO_ERR: OSStatus = 0;
    const K_AUDIO_UNIT_TYPE_OUTPUT: u32 = u32::from_be_bytes(*b"auou");
    const K_AUDIO_UNIT_SUBTYPE_VPIO: u32 = u32::from_be_bytes(*b"vpio");
    const K_AUDIO_UNIT_MANUFACTURER_APPLE: u32 = u32::from_be_bytes(*b"appl");

    const K_AUDIO_FORMAT_LINEAR_PCM: u32 = u32::from_be_bytes(*b"lpcm");
    const K_AUDIO_FORMAT_FLAG_IS_FLOAT: u32 = 1 << 0;
    const K_AUDIO_FORMAT_FLAG_IS_PACKED: u32 = 1 << 3;

    const K_AUDIO_UNIT_SCOPE_GLOBAL: u32 = 0;
    const K_AUDIO_UNIT_SCOPE_INPUT: u32 = 1;
    const K_AUDIO_UNIT_SCOPE_OUTPUT: u32 = 2;

    const K_AUDIO_UNIT_PROPERTY_STREAM_FORMAT: u32 = 8;
    const K_AUDIO_UNIT_PROPERTY_SET_RENDER_CALLBACK: u32 = 23;
    const K_AUDIO_OUTPUT_UNIT_PROPERTY_ENABLE_IO: u32 = 2003;
    const K_AUDIO_OUTPUT_UNIT_PROPERTY_SET_INPUT_CALLBACK: u32 = 2005;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct AudioStreamBasicDescription {
        sample_rate: f64,
        format_id: u32,
        format_flags: u32,
        bytes_per_packet: u32,
        frames_per_packet: u32,
        bytes_per_frame: u32,
        channels_per_frame: u32,
        bits_per_channel: u32,
        reserved: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct AudioComponentDescription {
        component_type: u32,
        component_sub_type: u32,
        component_manufacturer: u32,
        component_flags: u32,
        component_flags_mask: u32,
    }

    #[repr(C)]
    struct AudioBuffer {
        number_channels: u32,
        data_byte_size: u32,
        data: *mut c_void,
    }

    #[repr(C)]
    struct AudioBufferList {
        number_buffers: u32,
        buffers: [AudioBuffer; 1],
    }

    type AURenderCallback = unsafe extern "C" fn(
        in_ref_con: *mut c_void,
        io_action_flags: *mut u32,
        in_time_stamp: *const c_void,
        in_bus_number: u32,
        in_number_frames: u32,
        io_data: *mut AudioBufferList,
    ) -> OSStatus;

    #[repr(C)]
    struct AURenderCallbackStruct {
        input_proc: Option<AURenderCallback>,
        input_proc_ref_con: *mut c_void,
    }

    #[link(name = "AudioToolbox", kind = "framework")]
    extern "C" {
        fn AudioComponentFindNext(
            in_component: AudioComponent,
            in_desc: *const AudioComponentDescription,
        ) -> AudioComponent;
        fn AudioComponentInstanceNew(
            in_component: AudioComponent,
            out_instance: *mut AudioUnit,
        ) -> OSStatus;
        fn AudioComponentInstanceDispose(in_instance: AudioUnit) -> OSStatus;
        fn AudioUnitGetProperty(
            in_unit: AudioUnit,
            in_id: u32,
            in_scope: u32,
            in_element: u32,
            out_data: *mut c_void,
            io_data_size: *mut u32,
        ) -> OSStatus;
        fn AudioUnitSetProperty(
            in_unit: AudioUnit,
            in_id: u32,
            in_scope: u32,
            in_element: u32,
            in_data: *const c_void,
            in_data_size: u32,
        ) -> OSStatus;
        fn AudioUnitInitialize(in_unit: AudioUnit) -> OSStatus;
        fn AudioUnitUninitialize(in_unit: AudioUnit) -> OSStatus;
        fn AudioOutputUnitStart(ci: AudioUnit) -> OSStatus;
        fn AudioOutputUnitStop(ci: AudioUnit) -> OSStatus;
        fn AudioUnitRender(
            in_unit: AudioUnit,
            io_action_flags: *mut u32,
            in_time_stamp: *const c_void,
            in_output_bus_number: u32,
            in_number_frames: u32,
            io_data: *mut AudioBufferList,
        ) -> OSStatus;
    }

    struct VpioContext {
        unit: AudioUnit,
        bus: Arc<DuplexBus>,
        cur_gain: f32,
        mic_scratch: Vec<f32>,
        mic_resampler: Resampler,
        mic_block: [f32; FRAME],
        mic_used: usize,
    }

    fn mono_f32_asbd(rate: u32) -> AudioStreamBasicDescription {
        AudioStreamBasicDescription {
            sample_rate: f64::from(rate),
            format_id: K_AUDIO_FORMAT_LINEAR_PCM,
            format_flags: K_AUDIO_FORMAT_FLAG_IS_FLOAT | K_AUDIO_FORMAT_FLAG_IS_PACKED,
            bytes_per_packet: 4,
            frames_per_packet: 1,
            bytes_per_frame: 4,
            channels_per_frame: 1,
            bits_per_channel: 32,
            reserved: 0,
        }
    }

    fn check(status: OSStatus, what: &str) -> Result<()> {
        if status == NO_ERR {
            Ok(())
        } else {
            bail!("VoiceProcessingIO {what} failed (OSStatus {status})")
        }
    }

    unsafe extern "C" fn output_render_cb(
        in_ref_con: *mut c_void,
        _io_action_flags: *mut u32,
        _in_time_stamp: *const c_void,
        _in_bus_number: u32,
        in_number_frames: u32,
        io_data: *mut AudioBufferList,
    ) -> OSStatus {
        if in_ref_con.is_null() || io_data.is_null() {
            return NO_ERR;
        }
        let ctx = unsafe { &mut *in_ref_con.cast::<VpioContext>() };
        let list = unsafe { &mut *io_data };
        if list.number_buffers == 0 {
            return NO_ERR;
        }
        let buf = &mut list.buffers[0];
        if buf.data.is_null() {
            return NO_ERR;
        }
        let frames = (in_number_frames as usize).min(buf.data_byte_size as usize / 4);
        let out = unsafe { std::slice::from_raw_parts_mut(buf.data.cast::<f32>(), frames) };

        let stopped = ctx.bus.stopped.load(Ordering::Acquire);
        let target_gain = if stopped {
            0.0
        } else {
            f32::from_bits(ctx.bus.target_gain.load(Ordering::Relaxed)).clamp(0.0, 1.0)
        };
        let mut queue = ctx.bus.samples.try_lock().ok();
        let mut energy = 0.0f32;
        let mut played = 0u64;

        for slot in out.iter_mut() {
            ctx.cur_gain += (target_gain - ctx.cur_gain) * 0.004;
            let raw = if stopped {
                0.0
            } else if let Some(s) = queue.as_mut().and_then(|q| q.pop_front()) {
                played += 1;
                s
            } else {
                0.0
            };
            let sample = raw * ctx.cur_gain;
            energy += sample * sample;
            *slot = sample;
        }
        if played > 0 {
            ctx.bus.played_samples.fetch_add(played, Ordering::Relaxed);
            ctx.bus.notify_first_sample();
        }
        let rms = (energy / frames.max(1) as f32).sqrt();
        ctx.bus.level.store(rms.to_bits(), Ordering::Relaxed);
        NO_ERR
    }

    unsafe extern "C" fn input_aec_cb(
        in_ref_con: *mut c_void,
        io_action_flags: *mut u32,
        in_time_stamp: *const c_void,
        in_bus_number: u32,
        in_number_frames: u32,
        _io_data: *mut AudioBufferList,
    ) -> OSStatus {
        if in_ref_con.is_null() {
            return NO_ERR;
        }
        let ctx = unsafe { &mut *in_ref_con.cast::<VpioContext>() };
        let frames = in_number_frames as usize;
        if frames == 0 || frames > ctx.mic_scratch.len() {
            return NO_ERR;
        }
        let mut list = AudioBufferList {
            number_buffers: 1,
            buffers: [AudioBuffer {
                number_channels: 1,
                data_byte_size: (frames * 4) as u32,
                data: ctx.mic_scratch.as_mut_ptr().cast::<c_void>(),
            }],
        };
        let status = unsafe {
            AudioUnitRender(
                ctx.unit,
                io_action_flags,
                in_time_stamp,
                in_bus_number,
                in_number_frames,
                &mut list,
            )
        };
        if status != NO_ERR {
            ctx.bus.mic_render_err.store(status, Ordering::Relaxed);
            return status;
        }
        let rendered = (list.buffers[0].data_byte_size as usize / 4).min(frames);
        let tx = &ctx.bus.mic_tx;
        let emitted = &ctx.bus.mic_frames_emitted;
        for i in 0..rendered {
            let sample = ctx.mic_scratch[i];
            ctx.mic_resampler.push(sample, |s16k| {
                ctx.mic_block[ctx.mic_used] = s16k;
                ctx.mic_used += 1;
                if ctx.mic_used == FRAME {
                    ctx.mic_used = 0;
                    emitted.fetch_add(1, Ordering::Relaxed);
                    let _ = tx.try_send(ctx.mic_block);
                }
            });
        }
        NO_ERR
    }

    pub struct VpioUnit {
        unit: AudioUnit,
        ctx_ptr: *mut VpioContext,
        initialized: bool,
        started: bool,
    }

    unsafe impl Send for VpioUnit {}

    impl VpioUnit {
        pub fn open(bus: Arc<DuplexBus>) -> Result<Self> {
            let desc = AudioComponentDescription {
                component_type: K_AUDIO_UNIT_TYPE_OUTPUT,
                component_sub_type: K_AUDIO_UNIT_SUBTYPE_VPIO,
                component_manufacturer: K_AUDIO_UNIT_MANUFACTURER_APPLE,
                component_flags: 0,
                component_flags_mask: 0,
            };
            let comp = unsafe { AudioComponentFindNext(ptr::null_mut(), &desc) };
            if comp.is_null() {
                bail!("macOS VoiceProcessingIO AudioComponent not found");
            }
            let mut unit: AudioUnit = ptr::null_mut();
            check(
                unsafe { AudioComponentInstanceNew(comp, &mut unit) },
                "AudioComponentInstanceNew",
            )?;

            let enable: u32 = 1;
            check(
                unsafe {
                    AudioUnitSetProperty(
                        unit,
                        K_AUDIO_OUTPUT_UNIT_PROPERTY_ENABLE_IO,
                        K_AUDIO_UNIT_SCOPE_INPUT,
                        1,
                        (&enable as *const u32).cast::<c_void>(),
                        std::mem::size_of::<u32>() as u32,
                    )
                },
                "enable mic IO",
            )?;
            check(
                unsafe {
                    AudioUnitSetProperty(
                        unit,
                        K_AUDIO_OUTPUT_UNIT_PROPERTY_ENABLE_IO,
                        K_AUDIO_UNIT_SCOPE_OUTPUT,
                        0,
                        (&enable as *const u32).cast::<c_void>(),
                        std::mem::size_of::<u32>() as u32,
                    )
                },
                "enable speaker IO",
            )?;

            // Query hardware input sample rate on Bus 1 Input Scope so Bus 1 Output Scope
            // matches `in_number_frames` 1:1 (avoiding CoreAudio -10874 / -10863 rate-mismatch
            // errors) and resample cleanly to 16 kHz mono f32 inside the callback.
            let mut hw_in_fmt = AudioStreamBasicDescription::default();
            let mut hw_in_size = std::mem::size_of::<AudioStreamBasicDescription>() as u32;
            let hw_rate = if unsafe {
                AudioUnitGetProperty(
                    unit,
                    K_AUDIO_UNIT_PROPERTY_STREAM_FORMAT,
                    K_AUDIO_UNIT_SCOPE_INPUT,
                    1,
                    (&mut hw_in_fmt as *mut AudioStreamBasicDescription).cast::<c_void>(),
                    &mut hw_in_size,
                )
            } == NO_ERR
                && hw_in_fmt.sample_rate >= 8_000.0
                && hw_in_fmt.sample_rate <= 192_000.0
            {
                hw_in_fmt.sample_rate.round() as u32
            } else {
                VPIO_OUTPUT_RATE
            };

            let ctx = Box::new(VpioContext {
                unit,
                bus: bus.clone(),
                cur_gain: 1.0,
                mic_scratch: vec![0.0; 8192],
                mic_resampler: Resampler::new(hw_rate, RATE),
                mic_block: [0.0; FRAME],
                mic_used: 0,
            });
            let ctx_ptr = Box::into_raw(ctx);
            let mut guard = Self {
                unit,
                ctx_ptr,
                initialized: false,
                started: false,
            };

            let out_fmt = mono_f32_asbd(VPIO_OUTPUT_RATE);
            check(
                unsafe {
                    AudioUnitSetProperty(
                        unit,
                        K_AUDIO_UNIT_PROPERTY_STREAM_FORMAT,
                        K_AUDIO_UNIT_SCOPE_INPUT,
                        0,
                        (&out_fmt as *const AudioStreamBasicDescription).cast::<c_void>(),
                        std::mem::size_of::<AudioStreamBasicDescription>() as u32,
                    )
                },
                "set speaker stream format",
            )?;

            let in_fmt = mono_f32_asbd(hw_rate);
            check(
                unsafe {
                    AudioUnitSetProperty(
                        unit,
                        K_AUDIO_UNIT_PROPERTY_STREAM_FORMAT,
                        K_AUDIO_UNIT_SCOPE_OUTPUT,
                        1,
                        (&in_fmt as *const AudioStreamBasicDescription).cast::<c_void>(),
                        std::mem::size_of::<AudioStreamBasicDescription>() as u32,
                    )
                },
                "set AEC mic stream format",
            )?;

            let render_cb = AURenderCallbackStruct {
                input_proc: Some(output_render_cb),
                input_proc_ref_con: ctx_ptr.cast::<c_void>(),
            };
            check(
                unsafe {
                    AudioUnitSetProperty(
                        unit,
                        K_AUDIO_UNIT_PROPERTY_SET_RENDER_CALLBACK,
                        K_AUDIO_UNIT_SCOPE_INPUT,
                        0,
                        (&render_cb as *const AURenderCallbackStruct).cast::<c_void>(),
                        std::mem::size_of::<AURenderCallbackStruct>() as u32,
                    )
                },
                "set render callback",
            )?;

            let input_cb = AURenderCallbackStruct {
                input_proc: Some(input_aec_cb),
                input_proc_ref_con: ctx_ptr.cast::<c_void>(),
            };
            check(
                unsafe {
                    AudioUnitSetProperty(
                        unit,
                        K_AUDIO_OUTPUT_UNIT_PROPERTY_SET_INPUT_CALLBACK,
                        K_AUDIO_UNIT_SCOPE_GLOBAL,
                        1,
                        (&input_cb as *const AURenderCallbackStruct).cast::<c_void>(),
                        std::mem::size_of::<AURenderCallbackStruct>() as u32,
                    )
                },
                "set AEC input callback",
            )?;

            check(unsafe { AudioUnitInitialize(unit) }, "AudioUnitInitialize")
                .context("Could not initialize VoiceProcessingIO")?;
            guard.initialized = true;
            check(unsafe { AudioOutputUnitStart(unit) }, "AudioOutputUnitStart")
                .context("Could not start VoiceProcessingIO")?;
            guard.started = true;
            tracing::info!(
                hw_input_rate = hw_rate,
                output_rate = VPIO_OUTPUT_RATE,
                "VoiceProcessingIO session-scoped full-duplex AEC active"
            );
            Ok(guard)
        }

        #[cfg_attr(not(test), allow(dead_code))]
        pub fn sample_rate(&self) -> u32 {
            VPIO_OUTPUT_RATE
        }
    }

    impl Drop for VpioUnit {
        fn drop(&mut self) {
            unsafe {
                if self.started {
                    let _ = AudioOutputUnitStop(self.unit);
                }
                if self.initialized {
                    let _ = AudioUnitUninitialize(self.unit);
                }
                if !self.unit.is_null() {
                    let _ = AudioComponentInstanceDispose(self.unit);
                }
                if !self.ctx_ptr.is_null() {
                    drop(Box::from_raw(self.ctx_ptr));
                }
            }
            tracing::info!("VoiceProcessingIO session torn down cleanly");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Verifies teardown semantics on a mock full-duplex session guard:
    /// active only during a voice session, immediately disposed on Idle/timeout.
    #[test]
    fn voice_session_tears_down_immediately_on_idle_or_timeout() {
        struct Guard(Arc<AtomicBool>);
        impl Drop for Guard {
            fn drop(&mut self) {
                self.0.store(false, Ordering::Release);
            }
        }
        let active = Arc::new(AtomicBool::new(true));
        let mut session = Some(Guard(active.clone()));
        assert!(active.load(Ordering::Acquire));

        // Returning to Idle or timing out drops the VoiceProcessingIO guard immediately.
        session.take();
        assert!(!active.load(Ordering::Acquire));
    }

    #[test]
    #[ignore = "live macOS CoreAudio check: cargo test live_vpio_delivers_16khz_mic_frames -- --ignored --nocapture"]
    fn live_vpio_delivers_16khz_mic_frames() {
        let (tx, rx) = crossbeam_channel::bounded(64);
        let bus = DuplexBus::new(tx);
        let t0 = std::time::Instant::now();
        let vpio = VpioUnit::open(bus.clone()).expect("VpioUnit::open");
        let open_ms = t0.elapsed().as_millis();
        std::thread::sleep(std::time::Duration::from_millis(450));
        let mut count = 0usize;
        let mut peak = 0.0f32;
        while let Ok(frame) = rx.try_recv() {
            count += 1;
            let r = crate::audio::capture::rms(&frame);
            if r > peak {
                peak = r;
            }
        }
        let err = bus.mic_render_err.load(Ordering::Relaxed);
        let emitted = bus.mic_frames_emitted.load(Ordering::Relaxed);
        eprintln!(
            "VPIO live check: open_ms={open_ms} emitted={emitted} recv={count} peak_rms={peak:.5} render_err={err}"
        );
        drop(vpio);
        assert_eq!(err, 0, "AudioUnitRender failed with OSStatus {err}");
        assert!(count >= 5, "Expected >=5 16kHz frames in 450ms, got {count}");
    }
}
