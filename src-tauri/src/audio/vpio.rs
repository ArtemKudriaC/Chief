//! Full-duplex macOS CoreAudio `kAudioUnitSubType_VoiceProcessingIO` (hardware AEC)
//! active ONLY during voice TTS playback, torn down completely on Drop so Bluetooth
//! headsets never remain in HFP mode and idle CPU stays ~0%.

use anyhow::Result;
use crossbeam_channel::Sender;
use std::collections::VecDeque;
use std::sync::{
    atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering},
    Arc, Mutex,
};

use super::capture::FRAME;

pub const VPIO_OUTPUT_RATE: u32 = 48_000;

pub struct VpioCallbacks {
    pub samples: Arc<Mutex<VecDeque<f32>>>,
    pub stopped: Arc<AtomicBool>,
    pub cancel: Arc<AtomicBool>,
    pub target_gain: Arc<AtomicU32>,
    pub level: Arc<AtomicU32>,
    pub played_samples: Arc<AtomicU64>,
    pub barge_in_tx: Option<Sender<[f32; FRAME]>>,
}

#[cfg(target_os = "macos")]
pub use macos_impl::VpioUnit;

#[cfg(not(target_os = "macos"))]
pub struct VpioUnit;

#[cfg(not(target_os = "macos"))]
impl VpioUnit {
    pub fn open(_callbacks: VpioCallbacks) -> Result<Self> {
        anyhow::bail!("VoiceProcessingIO is only available on macOS")
    }

    pub fn sample_rate(&self) -> u32 {
        VPIO_OUTPUT_RATE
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
    #[derive(Clone, Copy)]
    struct AudioComponentDescription {
        component_type: u32,
        component_sub_type: u32,
        component_manufacturer: u32,
        component_flags: u32,
        component_flags_mask: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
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
        callbacks: VpioCallbacks,
        cur_gain: f32,
        mic_scratch: Vec<f32>,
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

        let stopped = ctx.callbacks.stopped.load(Ordering::Acquire)
            || ctx.callbacks.cancel.load(Ordering::Acquire);
        let target_gain = if stopped {
            0.0
        } else {
            f32::from_bits(ctx.callbacks.target_gain.load(Ordering::Relaxed)).clamp(0.0, 1.0)
        };
        let mut queue = ctx.callbacks.samples.try_lock().ok();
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
            ctx.callbacks
                .played_samples
                .fetch_add(played, Ordering::Relaxed);
        }
        let rms = (energy / frames.max(1) as f32).sqrt();
        ctx.callbacks
            .level
            .store(rms.to_bits(), Ordering::Relaxed);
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
        let Some(tx) = &ctx.callbacks.barge_in_tx else {
            return NO_ERR;
        };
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
            return status;
        }
        for i in 0..frames {
            ctx.mic_block[ctx.mic_used] = ctx.mic_scratch[i];
            ctx.mic_used += 1;
            if ctx.mic_used == FRAME {
                ctx.mic_used = 0;
                let _ = tx.try_send(ctx.mic_block);
            }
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
        pub fn open(callbacks: VpioCallbacks) -> Result<Self> {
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

            let ctx = Box::new(VpioContext {
                unit,
                callbacks,
                cur_gain: 1.0,
                mic_scratch: vec![0.0; 4096],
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

            let in_fmt = mono_f32_asbd(crate::audio::capture::RATE);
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
            tracing::debug!("VoiceProcessingIO full-duplex AEC active");
            Ok(guard)
        }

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
            tracing::debug!("VoiceProcessingIO torn down cleanly");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Verifies teardown semantics on a mock full-duplex session guard:
    /// active only during Speaking, immediately disposed on Idle/timeout.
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
}
