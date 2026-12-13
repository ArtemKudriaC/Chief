use anyhow::{Context, Result};
use std::{
    ffi::c_void,
    path::Path,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

pub struct Whisper(WhisperContext);

impl Whisper {
    pub fn open(path: &Path) -> Result<Self> {
        whisper_rs::install_logging_hooks();
        let mut parameters = WhisperContextParameters::default();
        parameters.use_gpu(cfg!(target_os = "macos"));
        Ok(Self(
            WhisperContext::new_with_params(path, parameters)
                .context("Could not load Whisper model")?,
        ))
    }

    pub fn transcribe(
        &self,
        samples: &[f32],
        initial_prompt: &str,
        cancel: Arc<AtomicBool>,
    ) -> Result<String> {
        self.decode(samples, initial_prompt, cancel, false)
    }

    pub fn transcribe_partial(
        &self,
        samples: &[f32],
        initial_prompt: &str,
        cancel: Arc<AtomicBool>,
    ) -> Result<String> {
        self.decode(samples, initial_prompt, cancel, true)
    }

    fn decode(
        &self,
        samples: &[f32],
        initial_prompt: &str,
        cancel: Arc<AtomicBool>,
        single_segment: bool,
    ) -> Result<String> {
        let mut state = self
            .0
            .create_state()
            .context("Could not allocate Whisper inference state")?;
        let prompt: String = initial_prompt
            .chars()
            .filter(|ch| *ch != '\0')
            .take(512)
            .collect();
        let tokens = self
            .0
            .tokenize(&prompt, 2048)
            .context("Could not tokenize the Whisper initial prompt")?;
        let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
        params.set_language(None);
        params.set_translate(false);
        params.set_no_context(true);
        params.set_no_timestamps(true);
        params.set_single_segment(single_segment);
        params.set_suppress_blank(true);
        params.set_print_special(false);
        params.set_print_progress(false);
        params.set_print_realtime(false);
        params.set_print_timestamps(false);
        params.set_n_threads(4);
        if !tokens.is_empty() {
            params.set_tokens(&tokens);
        }
        // The whisper-rs 0.16 safe closure adapter passes a type-erased allocation
        // to a concrete-type trampoline. Pass a live AtomicBool to a matching
        // callback instead. Whisper invokes it only during synchronous full().
        unsafe {
            params.set_abort_callback(Some(abort));
            params.set_abort_callback_user_data(Arc::as_ptr(&cancel).cast_mut().cast());
        }
        state
            .full(params, samples)
            .context("Whisper transcription failed")?;
        let mut transcript = String::new();
        for segment in state.as_iter() {
            transcript.push_str(&segment.to_str_lossy()?);
        }
        Ok(transcript.trim().to_owned())
    }
}

unsafe extern "C" fn abort(data: *mut c_void) -> bool {
    // The Arc in transcribe owns this AtomicBool until full() returns.
    unsafe { (&*data.cast::<AtomicBool>()).load(Ordering::Acquire) }
}
