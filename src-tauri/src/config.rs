//! `~/.chief/config.toml` loader. Every field has a default, so a missing or
//! partial file is fine. Secrets (API keys) never live here — see Phase 4 keyring.

use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Config {
    pub hud: HudConfig,
    pub shortcuts: ShortcutConfig,
    pub audio: AudioConfig,
    pub tts: TtsConfig,
    pub budget: BudgetConfig,
    pub brain: BrainConfig,
    pub general: GeneralConfig,
    pub ui: UiConfig,
    pub privacy: PrivacyConfig,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct PrivacyConfig {
    pub excluded_apps: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct UiConfig {
    pub cursor_glide_ms: u64,
}

impl Default for UiConfig {
    fn default() -> Self {
        Self { cursor_glide_ms: 160 }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct HudConfig {
    /// Logical width of the HUD in points (clamped to 380..=420).
    pub width: f64,
    /// Gap below the menu bar, in points.
    pub margin_top: f64,
    /// Legacy right-edge gap; the pill HUD is centered under the menu bar.
    pub margin_right: f64,
    /// Show the HUD on launch.
    pub show_on_start: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct ShortcutConfig {
    pub push_to_talk: String,
    pub text_input: String,
    pub screen_region: String,
    pub kill_switch: String,
    pub interrupt: String,
    /// Pushes sample cards into the HUD (visual QA). Empty string disables it.
    pub debug_cards: String,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TtsProvider {
    #[default]
    Qwen,
    Edge,
    Piper,
    Macos,
    Off,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct AudioConfig {
    pub enabled: bool,
    /// Input device name to prefer over the system default, so Bluetooth
    /// headphones are not forced into HFP/SCO mode.
    pub preferred_input: String,
    pub initial_prompt: String,
    pub language: String,
    /// Local Whisper partials during speech (feed the reversible-command precheck). Unset: on
    /// whenever a cloud STT provider is active.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub live_partials: Option<bool>,
    /// Continuous Always-On listening mode (toggled by clicking the top HUD orb).
    /// Off by default; in silence keeps ElevenLabs WebSocket closed ($0) and `live_capture` off.
    pub always_on: bool,
    /// Minimum local VAD RMS level (dBFS) required in Always-On mode before opening cloud STT.
    /// Distant / quiet room voices below this threshold are dropped locally (`vad_proximity_dropped`).
    pub always_on_min_rms_db: f32,
    /// Opt-in voice synthesis (TTS). Off by default (silent visual mode): Chief never opens
    /// TTS WebSockets, spawns speech workers, or plays spoken audio unless explicitly enabled.
    pub tts_enabled: bool,
    pub tts_provider: TtsProvider,
    pub qwen_voice: String,
    pub tts_idle_unload_secs: u64,
    pub tts_voice_ru: String,
    pub tts_voice_en: String,
    pub tts_rate: f32,
    pub voice_barge_in: bool,
    pub voice_followup_secs: u64,
    pub russian_voice: String,
    pub english_voice: String,
    pub min_silence_duration_ms: u32,
    pub whisper_mode_rms_threshold: f32,
    /// Opt-in macOS VoiceProcessingIO (AEC) capture. Off by default: clean cpal 16 kHz mono
    /// capture is more reliable on many Macs; while TTS plays, input is muted automatically.
    pub voice_processing: bool,
    /// Active ASR backend: `whisper` (large-v3-turbo when installed) or `sherpa-onnx`.
    pub asr_backend: String,
    /// Optional absolute or `~/` Whisper model path; empty uses `~/.chief/models/<WHISPER>`.
    #[serde(default, alias = "whisper_model")]
    pub whisper_model_path: Option<String>,
    pub inactive_models: Vec<String>,
    pub stt_provider: String,
    pub stt_silence_ms: u32,
    /// Words ElevenLabs should recognize (names, apps). Empty costs nothing extra; a non-empty
    /// list is billed at `[budget] stt_keyterms_usd_per_hour` on top of audio time.
    pub stt_keyterms: Vec<String>,
    #[serde(skip)]
    pub tts_voice_replies: bool,
    #[serde(skip)]
    pub tts_temperature: f32,
    #[serde(skip)]
    pub tts_top_p: f32,
    #[serde(skip)]
    pub tts_repetition_penalty: f32,
    #[serde(skip)]
    pub tts_instruct: String,
    #[serde(skip)]
    pub tts_fallback_provider: String,
    #[serde(skip)]
    pub tts_fallback_voice: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct TtsConfig {
    /// Explicit override for enabling/disabling TTS (`[tts] tts_enabled = true` or `enabled = true`).
    #[serde(default, alias = "enabled", skip_serializing_if = "Option::is_none")]
    pub tts_enabled: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provider: Option<TtsProvider>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub voice: Option<String>,
    /// Speak replies aloud. Off by default: pure action turns show the HUD pill + caption only;
    /// spoken questions and answers still speak when a voice turn asks for one.
    pub voice_replies: bool,
    pub temperature: f32,
    pub top_p: f32,
    pub repetition_penalty: f32,
    pub instruct: String,
    pub fallback_provider: String,
    pub fallback_voice: String,
}

impl Default for TtsConfig {
    fn default() -> Self {
        Self {
            tts_enabled: None,
            provider: None,
            voice: None,
            voice_replies: false,
            temperature: crate::audio::qwen_tts::DEFAULT_TEMPERATURE,
            top_p: crate::audio::qwen_tts::DEFAULT_TOP_P,
            repetition_penalty: crate::audio::qwen_tts::DEFAULT_REPETITION_PENALTY,
            instruct: crate::audio::qwen_tts::DEFAULT_NEUTRAL_INSTRUCT.into(),
            fallback_provider: "piper".into(),
            fallback_voice: "Milena".into(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct BudgetConfig {
    pub daily_cap_usd: f64,
    pub monthly_cap_usd: f64,
    pub soft_monthly_usd: f64,
    pub max_turn_cost_usd: f64,
    pub stt_usd_per_hour: f64,
    /// Keyterms surcharge per hour of audio. Set it to the provider's current price.
    pub stt_keyterms_usd_per_hour: f64,
    pub prices: LlmPrices,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct TokenPrices {
    pub input: f64,
    pub cache_write: f64,
    pub cache_read: f64,
    pub output: f64,
}

impl Default for TokenPrices {
    fn default() -> Self {
        Self {
            input: f64::NAN,
            cache_write: f64::NAN,
            cache_read: f64::NAN,
            output: f64::NAN,
        }
    }
}

impl TokenPrices {
    fn fill_unset_from(&mut self, fallback: &Self) {
        for (value, fallback) in [
            (&mut self.input, fallback.input),
            (&mut self.cache_write, fallback.cache_write),
            (&mut self.cache_read, fallback.cache_read),
            (&mut self.output, fallback.output),
        ] {
            if !value.is_finite() || *value < 0.0 {
                *value = fallback;
            }
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct LlmPrices {
    pub haiku: TokenPrices,
    pub haiku_long_context: TokenPrices,
    pub sonnet: TokenPrices,
    pub opus: TokenPrices,
    pub long_context_tokens: u64,
    pub web_search_usd: f64,
}

impl LlmPrices {
    fn fill_unset_from(&mut self, fallback: &Self) {
        self.haiku.fill_unset_from(&fallback.haiku);
        self.haiku_long_context.fill_unset_from(&fallback.haiku_long_context);
        self.sonnet.fill_unset_from(&fallback.sonnet);
        self.opus.fill_unset_from(&fallback.opus);
        if !self.web_search_usd.is_finite() || self.web_search_usd < 0.0 {
            self.web_search_usd = fallback.web_search_usd;
        }
    }
}

impl Default for LlmPrices {
    fn default() -> Self {
        let per_mtok = |input, cache_write, cache_read, output| TokenPrices {
            input,
            cache_write,
            cache_read,
            output,
        };
        Self {
            haiku: per_mtok(0.1, 0.125, 0.01, 0.5),
            haiku_long_context: per_mtok(0.5, 0.625, 0.05, 2.5),
            sonnet: per_mtok(2.0, 2.5, 0.2, 10.0),
            opus: per_mtok(4.0, 5.0, 0.4, 20.0),
            long_context_tokens: 100_000,
            web_search_usd: 0.01,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct BrainConfig {
    pub primary: crate::brain::Model,
    pub escalation: crate::brain::Model,
    pub web_search: bool,
    /// Optional default model override for normal LLM turns (e.g. `claude-sonnet-5-5` for A/B
    /// accuracy testing while keeping zero-token `fast_path` commands instant).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub default_model: Option<crate::brain::Model>,
    /// Optional max edge in pixels for Round-1 active-window JPEG crops (default 960, e.g. 1280
    /// for dense tables/exchange rates).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub round_one_crop_max_dim: Option<u32>,
    /// Optional JPEG quality for Round-1 active-window crops (default 72, e.g. 82).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub round_one_crop_jpeg_quality: Option<u8>,
}

impl BrainConfig {
    pub const DEFAULT_ROUND_ONE_CROP_MAX_DIM: u32 = 960;
    pub const DEFAULT_ROUND_ONE_CROP_JPEG_QUALITY: u8 = 72;

    pub fn effective_default_model(&self) -> crate::brain::Model {
        self.default_model.unwrap_or(self.primary)
    }

    pub fn effective_round_one_crop_max_dim(&self) -> u32 {
        self.round_one_crop_max_dim
            .unwrap_or(Self::DEFAULT_ROUND_ONE_CROP_MAX_DIM)
            .clamp(480, 2048)
    }

    pub fn effective_round_one_crop_jpeg_quality(&self) -> u8 {
        self.round_one_crop_jpeg_quality
            .unwrap_or(Self::DEFAULT_ROUND_ONE_CROP_JPEG_QUALITY)
            .clamp(50, 95)
    }
}

impl Default for BrainConfig {
    fn default() -> Self {
        Self {
            primary: crate::brain::Model::Haiku,
            escalation: crate::brain::Model::Sonnet,
            web_search: true,
            default_model: None,
            round_one_crop_max_dim: None,
            round_one_crop_jpeg_quality: None,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct GeneralConfig {
    pub launch_at_login: bool,
    pub onboarding_completed: bool,
    /// Saved 1-based onboarding step to resume after an in-wizard app relaunch.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub onboarding_step: Option<u8>,
    /// Optional default city/location used for weather and local queries when none is named.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub default_location: Option<String>,
}

impl Default for HudConfig {
    fn default() -> Self {
        Self { width: 400.0, margin_top: 10.0, margin_right: 10.0, show_on_start: true }
    }
}

impl Default for ShortcutConfig {
    fn default() -> Self {
        Self {
            push_to_talk: "Alt+Space".into(),
            text_input: "Alt+Shift+Space".into(),
            screen_region: "Alt+Shift+S".into(),
            kill_switch: "CommandOrControl+Shift+Escape".into(),
            interrupt: "CommandOrControl+Shift+I".into(),
            debug_cards: "CommandOrControl+Alt+Shift+D".into(),
        }
    }
}

pub const DEFAULT_INITIAL_PROMPT: &str = "Голосовые команды для macOS на русском языке с названиями программ: Google Meet, Gemini, Dia, Telegram, Cursor, Safari, Finder, Terminal, Google Chrome, Gmail, Slack, Notion, Linear, GitHub, IntelliJ IDEA, VS Code.";
/// Open follow-up session ("Until Stop") safety fuse: 600s (10 min) of total silence.
pub const FOLLOWUP_UNTIL_STOP_SECS: u64 = 600;
const LEGACY_INITIAL_PROMPT: &str = "Русский и English. Google Chat, Gmail, Slack, Telegram, Calendar, Notion, Linear, GitHub, Dia, Google Chrome, Terminal, IntelliJ IDEA, VS Code. Чат, канал, AI Lab Sync, standup, git status, pull request, Cargo, Rust, Tauri, API, JSON, clipboard.";

impl AudioConfig {
    pub fn live_partials_on(&self) -> bool {
        self.live_partials.unwrap_or(self.stt_provider != "local")
    }

    /// True only when the user explicitly enabled TTS and selected a non-`Off` provider.
    pub fn tts_active(&self) -> bool {
        self.tts_enabled && self.tts_provider != TtsProvider::Off
    }
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            preferred_input: "MacBook Pro Microphone".into(),
            initial_prompt: DEFAULT_INITIAL_PROMPT.into(),
            language: "ru".into(),
            live_partials: None,
            always_on: false,
            always_on_min_rms_db: crate::audio::always_on::DEFAULT_ALWAYS_ON_MIN_RMS_DB,
            tts_enabled: false,
            tts_provider: TtsProvider::Qwen,
            qwen_voice: crate::audio::qwen_tts::DEFAULT_QWEN_VOICE.into(),
            tts_idle_unload_secs: crate::audio::qwen_tts::DEFAULT_IDLE_UNLOAD_SECS,
            tts_voice_ru: "ru-RU-DmitryNeural".into(),
            tts_voice_en: "en-US-AndrewMultilingualNeural".into(),
            tts_rate: 1.1,
            voice_barge_in: true,
            voice_followup_secs: FOLLOWUP_UNTIL_STOP_SECS,
            russian_voice: crate::models::RUSSIAN_VOICE.into(),
            english_voice: crate::models::ENGLISH_VOICE.into(),
            min_silence_duration_ms: 700,
            whisper_mode_rms_threshold: crate::audio::DEFAULT_WHISPER_MODE_RMS_THRESHOLD,
            voice_processing: false,
            asr_backend: "whisper".into(),
            whisper_model_path: None,
            inactive_models: Vec::new(),
            stt_provider: "elevenlabs".into(),
            stt_silence_ms: 700,
            stt_keyterms: Vec::new(),
            tts_voice_replies: false,
            tts_temperature: crate::audio::qwen_tts::DEFAULT_TEMPERATURE,
            tts_top_p: crate::audio::qwen_tts::DEFAULT_TOP_P,
            tts_repetition_penalty: crate::audio::qwen_tts::DEFAULT_REPETITION_PENALTY,
            tts_instruct: crate::audio::qwen_tts::DEFAULT_NEUTRAL_INSTRUCT.into(),
            tts_fallback_provider: "piper".into(),
            tts_fallback_voice: "Milena".into(),
        }
    }
}

impl Default for BudgetConfig {
    fn default() -> Self {
        Self {
            daily_cap_usd: 5.0,
            monthly_cap_usd: 100.0,
            soft_monthly_usd: 15.0,
            max_turn_cost_usd: 0.50,
            stt_usd_per_hour: 0.22,
            stt_keyterms_usd_per_hour: 0.0,
            prices: LlmPrices::default(),
        }
    }
}

impl Config {
    pub fn chief_dir() -> PathBuf {
        if let Some(path) = std::env::var_os("CHIEF_HOME").filter(|path| !path.is_empty()) {
            return PathBuf::from(path);
        }
        dirs::home_dir().unwrap_or_else(|| PathBuf::from(".")).join(".chief")
    }

    pub fn path() -> PathBuf {
        Self::chief_dir().join("config.toml")
    }

    /// Loads the config. A missing file yields defaults; a malformed file is
    /// logged and also yields defaults (the HUD must always come up).
    pub fn load() -> Self {
        let path = Self::path();
        match std::fs::read_to_string(&path) {
            Ok(text) => Self::parse(&text).unwrap_or_else(|e| {
                tracing::warn!("ignoring malformed {}: {e}", path.display());
                Self::default()
            }),
            Err(_) => Self::default(),
        }
    }

    pub fn parse(text: &str) -> Result<Self, toml::de::Error> {
        let mut cfg: Config = toml::from_str(text)?;
        cfg.hud.width = cfg.hud.width.clamp(380.0, 420.0);
        cfg.ui.cursor_glide_ms = cfg.ui.cursor_glide_ms.min(400);
        cfg.audio.min_silence_duration_ms = cfg.audio.min_silence_duration_ms.clamp(300, 4000);
        cfg.audio.stt_silence_ms = cfg.audio.stt_silence_ms.clamp(300, 4000);
        cfg.audio.stt_provider = match cfg.audio.stt_provider.trim().to_ascii_lowercase().as_str() {
            "elevenlabs" => "elevenlabs".into(),
            _ => "local".into(),
        };
        cfg.budget.prices.fill_unset_from(&LlmPrices::default());
        if !(cfg.budget.max_turn_cost_usd.is_finite() && cfg.budget.max_turn_cost_usd >= 0.0) {
            cfg.budget.max_turn_cost_usd = BudgetConfig::default().max_turn_cost_usd;
        }
        if !(cfg.budget.stt_keyterms_usd_per_hour.is_finite() && cfg.budget.stt_keyterms_usd_per_hour >= 0.0) {
            cfg.budget.stt_keyterms_usd_per_hour = 0.0;
        }
        cfg.audio.tts_rate = if cfg.audio.tts_rate.is_finite() {
            cfg.audio.tts_rate.clamp(0.5, 2.0)
        } else {
            1.1
        };
        cfg.audio.voice_followup_secs = cfg.audio.voice_followup_secs.min(FOLLOWUP_UNTIL_STOP_SECS);
        cfg.audio.tts_idle_unload_secs = cfg.audio.tts_idle_unload_secs.min(3600);
        cfg.audio.whisper_mode_rms_threshold = if cfg.audio.whisper_mode_rms_threshold.is_finite() {
            cfg.audio.whisper_mode_rms_threshold.clamp(0.0, 0.1)
        } else {
            crate::audio::DEFAULT_WHISPER_MODE_RMS_THRESHOLD
        };
        cfg.audio.always_on_min_rms_db = if cfg.audio.always_on_min_rms_db.is_finite() {
            cfg.audio.always_on_min_rms_db.clamp(-65.0, -5.0)
        } else {
            crate::audio::always_on::DEFAULT_ALWAYS_ON_MIN_RMS_DB
        };
        if cfg.audio.initial_prompt.trim() == LEGACY_INITIAL_PROMPT {
            cfg.audio.initial_prompt = DEFAULT_INITIAL_PROMPT.into();
        }
        cfg.audio.language = match cfg.audio.language.trim().to_ascii_lowercase().as_str() {
            "auto" => "auto".into(),
            _ => "ru".into(),
        };
        cfg.audio.asr_backend = match cfg.audio.asr_backend.trim().to_ascii_lowercase().as_str() {
            "sherpa" | "sherpa-onnx" | "sherpa_onnx" => "sherpa-onnx".into(),
            _ => "whisper".into(),
        };
        cfg.audio.whisper_model_path = cfg
            .audio
            .whisper_model_path
            .take()
            .map(|path| path.trim().to_owned())
            .filter(|path| !path.is_empty())
            .map(|path| {
                if let Some(rest) = path.strip_prefix("~/") {
                    dirs::home_dir()
                        .map(|home| home.join(rest).display().to_string())
                        .unwrap_or(path)
                } else {
                    path
                }
            });
        if let Some(enabled) = cfg.tts.tts_enabled {
            cfg.audio.tts_enabled = enabled;
        }
        if let Some(provider) = cfg.tts.provider {
            cfg.audio.tts_provider = provider;
        }
        if let Some(voice) = cfg.tts.voice.as_deref().map(str::trim).filter(|v| !v.is_empty()) {
            cfg.audio.qwen_voice = crate::audio::qwen_tts::normalize_speaker(voice).to_owned();
        }
        cfg.tts.temperature = if cfg.tts.temperature.is_finite() {
            cfg.tts.temperature.clamp(0.05, 2.0)
        } else {
            crate::audio::qwen_tts::DEFAULT_TEMPERATURE
        };
        cfg.tts.top_p = if cfg.tts.top_p.is_finite() {
            cfg.tts.top_p.clamp(0.1, 1.0)
        } else {
            crate::audio::qwen_tts::DEFAULT_TOP_P
        };
        cfg.tts.repetition_penalty = if cfg.tts.repetition_penalty.is_finite() {
            cfg.tts.repetition_penalty.clamp(1.0, 2.0)
        } else {
            crate::audio::qwen_tts::DEFAULT_REPETITION_PENALTY
        };
        cfg.tts.instruct = cfg
            .tts
            .instruct
            .trim()
            .chars()
            .take(320)
            .collect::<String>();
        cfg.tts.fallback_provider = match cfg.tts.fallback_provider.trim().to_ascii_lowercase().as_str() {
            "say" => "say",
            "off" | "none" => "off",
            _ => "piper",
        }
        .to_owned();
        cfg.tts.fallback_voice = cfg.tts.fallback_voice.trim().chars().take(80).collect::<String>();
        if cfg.tts.fallback_voice.is_empty() {
            cfg.tts.fallback_voice = "Milena".into();
        }
        cfg.audio.tts_temperature = cfg.tts.temperature;
        cfg.audio.tts_top_p = cfg.tts.top_p;
        cfg.audio.tts_repetition_penalty = cfg.tts.repetition_penalty;
        cfg.audio.tts_instruct = cfg.tts.instruct.clone();
        cfg.audio.tts_fallback_provider = cfg.tts.fallback_provider.clone();
        cfg.audio.tts_fallback_voice = cfg.tts.fallback_voice.clone();
        cfg.sync_tts_mirrors();
        Ok(cfg)
    }

    /// Keeps the derived `AudioConfig` TTS mirrors in step with `[tts]` after settings edits.
    pub fn sync_tts_mirrors(&mut self) {
        if let Some(enabled) = self.tts.tts_enabled {
            self.audio.tts_enabled = enabled;
        }
        self.audio.tts_voice_replies = self.tts.voice_replies;
        self.audio.tts_temperature = self.tts.temperature;
        self.audio.tts_top_p = self.tts.top_p;
        self.audio.tts_repetition_penalty = self.tts.repetition_penalty;
        self.audio.tts_instruct = self.tts.instruct.clone();
        self.audio.tts_fallback_provider = self.tts.fallback_provider.clone();
        self.audio.tts_fallback_voice = self.tts.fallback_voice.clone();
    }

    pub fn tts_enabled(&self) -> bool {
        self.audio.tts_active()
    }

    /// Resolves the configured Whisper model path (or the default location).
    pub fn whisper_model_path(&self) -> PathBuf {
        self.audio
            .whisper_model_path
            .as_deref()
            .map(str::trim)
            .filter(|path| !path.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| Self::chief_dir().join("models").join(crate::models::WHISPER))
    }
}

/// Serializes Settings writes and publishes only successfully saved changes.
pub struct LiveConfig(std::sync::Mutex<Config>);

impl LiveConfig {
    pub fn new(cfg: Config) -> Self {
        crate::privacy::set_excluded_apps(&cfg.privacy.excluded_apps);
        Self(std::sync::Mutex::new(cfg))
    }

    pub fn get(&self) -> Config {
        self.0.lock().unwrap_or_else(|error| error.into_inner()).clone()
    }

    pub fn edit(&self, edit: impl FnOnce(&mut Config)) -> anyhow::Result<()> {
        let mut config = self.0.lock().unwrap_or_else(|error| error.into_inner());
        let mut next = config.clone();
        edit(&mut next);
        next.sync_tts_mirrors();
        write_config_atomic(&Config::path(), &next)?;
        crate::privacy::set_excluded_apps(&next.privacy.excluded_apps);
        *config = next;
        Ok(())
    }
}

fn merge_toml(dst: &mut toml::Table, src: toml::Table) {
    for (key, value) in src {
        match (dst.get_mut(&key), value) {
            (Some(toml::Value::Table(existing)), toml::Value::Table(incoming)) => {
                merge_toml(existing, incoming)
            }
            (_, value) => {
                dst.insert(key, value);
            }
        }
    }
}

/// Serializes `config` into `existing` TOML, overwriting only managed keys and preserving
/// unrelated sections/keys already present in `~/.chief/config.toml`.
pub fn merge_config_preserving(existing: toml::Table, config: &Config) -> anyhow::Result<toml::Table> {
    let mut table = existing;
    let serialized = toml::Value::try_from(config)?.as_table().cloned().unwrap_or_default();
    merge_toml(&mut table, serialized);
    if config.audio.whisper_model_path.is_none() {
        if let Some(audio) = table.get_mut("audio").and_then(toml::Value::as_table_mut) {
            audio.remove("whisper_model_path");
            audio.remove("whisper_model");
        }
    }
    if config.tts.provider.is_none() {
        if let Some(tts) = table.get_mut("tts").and_then(toml::Value::as_table_mut) {
            tts.remove("provider");
        }
    }
    if config.tts.voice.is_none() {
        if let Some(tts) = table.get_mut("tts").and_then(toml::Value::as_table_mut) {
            tts.remove("voice");
        }
    }
    Ok(table)
}

/// Atomically writes `config` to `path` while preserving unrelated keys in any existing file.
pub fn write_config_atomic(path: &std::path::Path, config: &Config) -> anyhow::Result<()> {
    use std::io::Write;
    let existing = std::fs::read_to_string(path)
        .ok()
        .and_then(|text| toml::from_str::<toml::Table>(&text).ok())
        .unwrap_or_default();
    let merged = merge_config_preserving(existing, config)?;
    let body = toml::to_string_pretty(&merged)?;
    let dir = path.parent().unwrap_or_else(|| std::path::Path::new("."));
    std::fs::create_dir_all(dir)?;
    let mut file = tempfile::NamedTempFile::new_in(dir)?;
    file.write_all(body.as_bytes())?;
    file.as_file().sync_all()?;
    file.persist(path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_file_is_all_defaults() {
        let cfg = Config::parse("").unwrap();
        assert_eq!(cfg, Config::default());
        assert!(!cfg.audio.tts_enabled, "TTS must be off by default (silent visual mode)");
        assert!(!cfg.tts_enabled(), "Config::tts_enabled() must default to false");
        assert_eq!(cfg.audio.tts_provider, TtsProvider::Qwen);
        assert_eq!(cfg.audio.qwen_voice, crate::audio::qwen_tts::DEFAULT_QWEN_VOICE);
        assert_eq!(cfg.audio.tts_idle_unload_secs, 180);
        assert!((cfg.audio.whisper_mode_rms_threshold - 0.0045).abs() < 1e-6);
        assert!(!cfg.audio.voice_processing, "VPIO must be opt-in");
        assert!(cfg.audio.whisper_model_path.is_none());
        assert_eq!(cfg.audio.asr_backend, "whisper");
        assert!(!cfg.tts.voice_replies, "voice replies must be silent-by-default on actions");
        assert_eq!(cfg.audio.voice_followup_secs, FOLLOWUP_UNTIL_STOP_SECS);
        assert!((cfg.audio.always_on_min_rms_db - (-46.0)).abs() < 1e-6);
        assert_eq!(
            Config::parse("[audio]\nvoice_followup_secs = 9999\n").unwrap().audio.voice_followup_secs,
            FOLLOWUP_UNTIL_STOP_SECS
        );
        assert_eq!(cfg.ui.cursor_glide_ms, 160);
        assert_eq!(Config::parse("[ui]\ncursor_glide_ms = 0\n").unwrap().ui.cursor_glide_ms, 0);
        assert_eq!(Config::parse("[ui]\ncursor_glide_ms = 5000\n").unwrap().ui.cursor_glide_ms, 400);

        let disabled = Config::parse("[audio]\nwhisper_mode_rms_threshold = 0.0\n").unwrap();
        assert_eq!(disabled.audio.whisper_mode_rms_threshold, 0.0);
    }

    #[test]
    fn partial_file_keeps_other_defaults() {
        let cfg = Config::parse(
            "[audio]\npreferred_input = \"Studio Display Microphone\"\n[hud]\nwidth = 9999\n",
        )
        .unwrap();
        assert_eq!(cfg.audio.preferred_input, "Studio Display Microphone");
        assert_eq!(cfg.hud.width, 420.0, "width is clamped");
        assert_eq!(cfg.hud.margin_top, 10.0);
        assert_eq!(cfg.shortcuts, ShortcutConfig::default());
        assert_eq!(cfg.budget.monthly_cap_usd, 100.0);
    }

    #[test]
    fn long_task_spending_limit_has_a_default_and_rejects_nonsense() {
        assert_eq!(Config::parse("").unwrap().budget.max_turn_cost_usd, 0.50);
        for (value, expected) in [("0.2", 0.2), ("0.0", 0.0), ("-1.0", 0.50), ("nan", 0.50), ("inf", 0.50)] {
            let cfg = Config::parse(&format!("[budget]\nmax_turn_cost_usd = {value}\n")).unwrap();
            assert_eq!(cfg.budget.max_turn_cost_usd, expected, "{value}");
        }
    }

    #[test]
    fn partial_price_override_keeps_other_rates_and_settings() {
        let cfg = Config::parse(
            "[audio]\nstt_provider = \"ElevenLabs\"\n[budget]\ndaily_cap_usd = 3.0\n[budget.prices.haiku]\ninput = 0.2\n",
        )
        .unwrap();
        let defaults = LlmPrices::default();
        assert_eq!(cfg.budget.daily_cap_usd, 3.0);
        assert_eq!(cfg.budget.prices.haiku.input, 0.2);
        assert_eq!(cfg.budget.prices.haiku.output, defaults.haiku.output);
        assert_eq!(cfg.budget.prices.sonnet, defaults.sonnet);
        assert_eq!(cfg.budget.soft_monthly_usd, 15.0);
        assert_eq!(cfg.budget.stt_usd_per_hour, 0.22);
        assert_eq!(cfg.audio.stt_provider, "elevenlabs");
        assert_eq!(cfg.audio.stt_silence_ms, 700);
    }

    #[test]
    fn unknown_stt_provider_stays_on_device() {
        for value in ["off", "none", "sherpa-onnx", "local", "assemblyai"] {
            let cfg = Config::parse(&format!("[audio]\nstt_provider = \"{value}\"\n")).unwrap();
            assert_eq!(cfg.audio.stt_provider, "local", "{value}");
        }
    }

    #[test]
    fn parses_voice_processing_whisper_model_voice_replies_and_macos_provider() {
        let cfg = Config::parse(
            "[audio]\nvoice_processing = true\nwhisper_model = \"/tmp/custom-ggml.bin\"\n[tts]\nprovider = \"macos\"\nvoice_replies = true\n",
        )
        .unwrap();
        assert!(cfg.audio.voice_processing);
        assert_eq!(cfg.audio.whisper_model_path.as_deref(), Some("/tmp/custom-ggml.bin"));
        assert!(cfg.tts.voice_replies);
        assert!(cfg.audio.tts_voice_replies);
        assert_eq!(cfg.tts.provider, Some(TtsProvider::Macos));
        assert_eq!(cfg.audio.tts_provider, TtsProvider::Macos);

        let expanded = Config::parse("[audio]\nwhisper_model = \"~/models/whisper.bin\"\n").unwrap();
        let expected = dirs::home_dir().unwrap().join("models/whisper.bin").display().to_string();
        assert_eq!(expanded.audio.whisper_model_path.as_deref(), Some(expected.as_str()));

        let russian = Config::parse(&format!(
            "[audio]\ninitial_prompt = {LEGACY_INITIAL_PROMPT:?}\nlanguage = \"RU\"\n"
        ))
        .unwrap();
        assert_eq!(russian.audio.language, "ru");
        assert_eq!(russian.audio.initial_prompt, DEFAULT_INITIAL_PROMPT);
        assert!(DEFAULT_INITIAL_PROMPT.starts_with("Голосовые команды для macOS на русском языке"));
        for app in ["Google Meet", "Gemini", "Dia", "Telegram", "Cursor"] {
            assert!(DEFAULT_INITIAL_PROMPT.contains(app), "{app}");
        }
        let auto = Config::parse("[audio]\nlanguage = \"auto\"\ninitial_prompt = \"Свой словарь.\"\n").unwrap();
        assert_eq!(auto.audio.language, "auto");
        assert_eq!(auto.audio.initial_prompt, "Свой словарь.");
        assert_eq!(Config::default().audio.language, "ru");
        assert!(Config::default().audio.live_partials_on(), "cloud STT is the default, so partials are on");
        let local = Config::parse("[audio]\nstt_provider = \"local\"\n").unwrap();
        assert!(!local.audio.live_partials_on());
        let off = Config::parse("[audio]\nlive_partials = false\n").unwrap();
        assert!(!off.audio.live_partials_on(), "an explicit choice wins");
        let terms = Config::parse("[audio]\nstt_keyterms = [\"Chief\"]\n[budget]\nstt_keyterms_usd_per_hour = 0.05\n").unwrap();
        assert_eq!(terms.audio.stt_keyterms, vec!["Chief".to_string()]);
        assert_eq!(terms.budget.stt_keyterms_usd_per_hour, 0.05);
        assert!(Config::default().audio.stt_keyterms.is_empty(), "no keyterms, no surcharge");
        let legacy = Config::parse("[audio]\nwhisper_model = \"/tmp/legacy.bin\"\nasr_backend = \"sherpa-onnx\"\n").unwrap();
        assert_eq!(legacy.audio.whisper_model_path.as_deref(), Some("/tmp/legacy.bin"));
        assert_eq!(legacy.audio.asr_backend, "sherpa-onnx");

        // Atomic config update preserves unrelated keys and removes cleared optional paths.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        std::fs::write(
            &path,
            "custom_top = \"keep\"\n[audio]\npreferred_input = \"Old\"\ncustom_audio = 42\nwhisper_model_path = \"/old.bin\"\n[tts]\nvoice_replies = true\n[unrelated]\nflag = true\n",
        ).unwrap();
        let mut next = Config::parse("").unwrap();
        next.audio.preferred_input = "New Mic".into();
        next.tts.voice_replies = false;
        next.audio.whisper_model_path = None;
        write_config_atomic(&path, &next).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        let table: toml::Table = toml::from_str(&text).unwrap();
        assert_eq!(table["custom_top"].as_str(), Some("keep"));
        assert_eq!(table["unrelated"]["flag"].as_bool(), Some(true));
        assert_eq!(table["audio"]["custom_audio"].as_integer(), Some(42));
        assert_eq!(table["audio"]["preferred_input"].as_str(), Some("New Mic"));
        assert!(table["audio"].get("whisper_model_path").is_none());
        assert_eq!(table["tts"]["voice_replies"].as_bool(), Some(false));
    }

    #[test]
    fn malformed_file_is_an_error() {
        assert!(Config::parse("[hud\nwidth=").is_err());
    }
}
