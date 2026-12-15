use std::collections::HashSet;
use std::path::Path;
use std::sync::{Mutex, OnceLock};

use crate::models::{Models, KWS};

pub const MAX_HOTWORDS: usize = 24;
pub const MAX_TERM_CHARS: usize = 24;
pub const MAX_TOTAL_CHARS: usize = 240;
const MAX_TERM_WORDS: usize = 3;

const STOPWORDS: &[&str] = &[
    "the", "and", "for", "with", "from", "that", "this", "window", "windows", "app", "apps",
    "new", "tab", "tabs", "untitled", "document", "screen", "chief", "macos", "file", "edit",
    "view", "help", "inbox", "chat", "channel", "project", "projects", "people", "preferences",
];

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HotwordVocab {
    pieces: HashSet<String>,
}

impl HotwordVocab {
    pub fn empty() -> Self {
        Self::default()
    }

    pub fn from_tokens_text(text: &str) -> Self {
        let mut pieces = HashSet::new();
        for line in text.lines() {
            let Some(piece) = line.split_whitespace().next() else {
                continue;
            };
            let piece = piece.trim_start_matches('▁').to_uppercase();
            if !piece.is_empty() && piece != "<BLK>" && piece != "<SOS/EOS>" && piece != "<UNK>" {
                pieces.insert(piece);
            }
        }
        Self { pieces }
    }

    pub fn supports(&self, word: &str) -> bool {
        if self.pieces.is_empty() {
            return true;
        }
        let upper = word.to_uppercase();
        if self.pieces.contains(&upper) {
            return true;
        }
        let chars: Vec<char> = upper.chars().collect();
        let mut reachable = vec![false; chars.len() + 1];
        reachable[0] = true;
        for start in 0..chars.len() {
            if !reachable[start] {
                continue;
            }
            for end in start + 1..=chars.len() {
                let piece: String = chars[start..end].iter().collect();
                if self.pieces.contains(&piece) {
                    reachable[end] = true;
                }
            }
        }
        reachable[chars.len()]
    }
}

fn is_allowed_letter(ch: char) -> bool {
    ch.is_ascii_alphabetic() || ('\u{0400}'..='\u{04FF}').contains(&ch)
}

pub fn sanitize_term(raw: &str, vocab: &HotwordVocab) -> Option<String> {
    let mut cleaned = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || is_allowed_letter(ch) {
            cleaned.push(ch);
        } else if ch.is_alphanumeric() {
            return None;
        } else {
            cleaned.push(' ');
        }
    }
    let mut words: Vec<String> = Vec::new();
    for raw_word in cleaned.split_whitespace() {
        let word = raw_word.trim_matches('-');
        if word.chars().count() < 2
            || word.chars().count() > MAX_TERM_CHARS
            || word.chars().all(|c| c.is_ascii_digit())
            || STOPWORDS.contains(&word.to_lowercase().as_str())
        {
            continue;
        }
        if !vocab.supports(word) {
            continue;
        }
        words.push(word.to_owned());
        if words.len() >= MAX_TERM_WORDS {
            break;
        }
    }
    if words.is_empty() {
        return None;
    }
    let term = words.join(" ");
    if term.chars().count() > MAX_TERM_CHARS {
        None
    } else {
        Some(term)
    }
}

pub fn collect_hotwords(
    running_apps: &[String],
    window_titles: &[String],
    memory_terms: &[String],
    vocab: &HotwordVocab,
) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut total_chars = 0usize;
    let mut push_candidate = |raw: &str| {
        if out.len() >= MAX_HOTWORDS {
            return;
        }
        if raw.contains("://") || raw.starts_with("~/") || raw.starts_with('/') {
            return;
        }
        let Some(term) = sanitize_term(raw, vocab) else {
            return;
        };
        let key = term.to_lowercase();
        if !seen.insert(key) {
            return;
        }
        let extra = if out.is_empty() { 0 } else { 1 };
        if total_chars + extra + term.chars().count() > MAX_TOTAL_CHARS {
            return;
        }
        total_chars += extra + term.chars().count();
        out.push(term);
    };

    for app in running_apps {
        push_candidate(app);
    }
    for title in window_titles {
        push_candidate(title);
        for separator in [" \u{2014} ", " \u{2013} ", " | ", " - ", " · ", ": "] {
            for part in title.split(separator) {
                push_candidate(part);
            }
        }
    }
    for term in memory_terms {
        push_candidate(term);
    }
    out
}

pub fn sherpa_hotwords_payload(terms: &[String]) -> String {
    terms
        .iter()
        .map(|term| term.trim())
        .filter(|term| !term.is_empty() && !term.contains('\0'))
        .collect::<Vec<_>>()
        .join("\n")
}

pub fn uses_dynamic_hotwords(model_supports_context_graph: bool, hotwords: &str) -> bool {
    model_supports_context_graph && !hotwords.trim().is_empty() && !hotwords.contains('\0')
}

#[cfg_attr(not(test), allow(dead_code))]
pub fn create_stream_with_dynamic_hotwords(
    recognizer: &sherpa_onnx::OnlineRecognizer,
    hotwords: &str,
    model_supports_context_graph: bool,
) -> sherpa_onnx::OnlineStream {
    if uses_dynamic_hotwords(model_supports_context_graph, hotwords) {
        let safe = hotwords.trim().to_owned();
        let attempt = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            recognizer.create_stream_with_hotwords(&safe)
        }));
        if let Ok(stream) = attempt {
            return stream;
        }
    }
    recognizer.create_stream()
}

#[derive(Clone, Debug, Default)]
struct LiveHotwords {
    terms: Vec<String>,
    payload: String,
}

fn store() -> &'static Mutex<LiveHotwords> {
    static STORE: OnceLock<Mutex<LiveHotwords>> = OnceLock::new();
    STORE.get_or_init(|| Mutex::new(LiveHotwords::default()))
}

pub fn live_terms() -> Vec<String> {
    store()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .terms
        .clone()
}

pub fn live_hotwords_payload() -> String {
    store()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .payload
        .clone()
}

fn set_live_terms(terms: Vec<String>) {
    let payload = sherpa_hotwords_payload(&terms);
    let mut guard = store().lock().unwrap_or_else(|e| e.into_inner());
    guard.terms = terms;
    guard.payload = payload;
}

pub fn load_loaded_vocab() -> HotwordVocab {
    Models::from_config()
        .file(Path::new(KWS).join("tokens.txt"))
        .ok()
        .and_then(|path| std::fs::read_to_string(path).ok())
        .map(|text| HotwordVocab::from_tokens_text(&text))
        .unwrap_or_else(HotwordVocab::empty)
}

pub fn refresh_live_hotwords() {
    use crate::os::ax::AppAutomation;
    let front_pid = crate::os::current().frontmost_app().map(|(pid, _)| pid);
    let running = crate::os::ax::running_regular_apps();
    let app_names: Vec<String> = running.iter().map(|app| app.app_name.clone()).collect();
    let mut windows = crate::os::ax::compact_window_map();
    windows.sort_by_key(|window| front_pid.is_none_or(|pid| pid != window.pid));
    let titles: Vec<String> = windows
        .into_iter()
        .map(|window| window.title)
        .filter(|title| !title.trim().is_empty())
        .take(8)
        .collect();
    let memory_md = crate::memory::memory_text().unwrap_or_default();
    let memory_terms = crate::memory::hotword_candidates(&memory_md);
    let vocab = load_loaded_vocab();
    let terms = collect_hotwords(&app_names, &titles, &memory_terms, &vocab);
    set_live_terms(terms);
}

pub fn merge_stt_vocabulary_hints(base: &str, live: &[String]) -> String {
    let mut out = base.to_owned();
    for term in live {
        if term.trim().is_empty() || out.to_lowercase().contains(&term.to_lowercase()) {
            continue;
        }
        let extra = if out.is_empty() { 0 } else { 2 };
        if out.chars().count() + extra + term.chars().count() > 320 {
            break;
        }
        if !out.is_empty() {
            out.push_str(", ");
        }
        out.push_str(term.trim());
    }
    out
}

pub fn stt_prompt_hint() -> String {
    merge_stt_vocabulary_hints(&crate::memory::stt_vocabulary_hint(), &live_terms())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_and_sanitizes_running_apps_windows_and_memory() {
        let vocab = HotwordVocab::empty();
        let apps = vec![
            "Dia".to_string(),
            "Telegram".to_string(),
            "终端".to_string(),
            "Dia".to_string(),
        ];
        let windows = vec![
            "Search chats \u{2014} Dia".to_string(),
            "https://example.com/some/path".to_string(),
            "".to_string(),
        ];
        let memory = vec![
            "Chief".to_string(),
            "Открытка".to_string(),
            "~/IdeaProjects/Chief".to_string(),
            "AI Lab Sync".to_string(),
            "Dia".to_string(),
        ];
        let terms = collect_hotwords(&apps, &windows, &memory, &vocab);
        assert!(terms.iter().any(|t| t == "Dia"), "got {terms:?}");
        assert!(terms.iter().any(|t| t == "Telegram"), "got {terms:?}");
        assert!(terms.iter().any(|t| t == "Search chats"), "got {terms:?}");
        assert!(terms.iter().any(|t| t == "Открытка"), "got {terms:?}");
        assert!(!terms.iter().any(|t| t.contains('/') || t.contains("http")));
        assert!(!terms.iter().any(|t| t.contains('终')));
        assert_eq!(
            terms.iter().filter(|t| t.eq_ignore_ascii_case("dia")).count(),
            1
        );
        assert!(terms.len() <= MAX_HOTWORDS);
        let total: usize = terms.iter().map(|t| t.chars().count()).sum();
        assert!(total <= MAX_TOTAL_CHARS);

        let narrow = HotwordVocab::from_tokens_text("▁D 1\nI 2\nA 3\n");
        let filtered = collect_hotwords(&["Dia".into(), "Telegram".into()], &[], &[], &narrow);
        assert_eq!(filtered, vec!["Dia".to_string()]);
        assert!(!narrow.supports("Telegram"));
    }

    #[test]
    fn empty_vocab_and_unsupported_architectures_fall_back_safely() {
        let empty = HotwordVocab::empty();
        assert_eq!(sanitize_term("  Dia  ", &empty).as_deref(), Some("Dia"));
        assert_eq!(sanitize_term("Открытка", &empty).as_deref(), Some("Открытка"));
        assert_eq!(sanitize_term("终端", &empty), None);
        assert_eq!(sanitize_term("12345", &empty), None);

        let payload = sherpa_hotwords_payload(&["Dia".into(), "Telegram".into()]);
        assert_eq!(payload, "Dia\nTelegram");
        assert!(uses_dynamic_hotwords(true, &payload));
        assert!(!uses_dynamic_hotwords(false, &payload));
        assert!(!uses_dynamic_hotwords(true, "   "));
        assert!(!uses_dynamic_hotwords(true, "Dia\0bad"));
    }

    #[test]
    fn dynamic_initial_prompt_merges_live_apps_with_memory_terms() {
        let live = collect_hotwords(
            &["Dia".into(), "Telegram".into(), "Cursor".into()],
            &["Gemini".into()],
            &["AI Lab Sync".into()],
            &HotwordVocab::empty(),
        );
        let hint = merge_stt_vocabulary_hints("Chief, Slack", &live);
        for term in ["Chief", "Slack", "Dia", "Telegram", "Cursor", "Gemini", "AI Lab Sync"] {
            assert!(hint.contains(term), "missing {term}: {hint}");
        }
        assert!(hint.chars().count() <= 320);
        assert_eq!(merge_stt_vocabulary_hints("", &[]), "");
    }

    #[test]
    fn memory_candidates_extract_keys_and_proper_nouns_without_paths() {
        let md = "# Chief memory\n\n## Projects & Paths\n- Chief: ~/IdeaProjects/Chief\n- AI Lab Sync: main team channel in Google Chat\n\n## People & Channels\n- Boss: Maria (@maria in Slack)\n";
        let terms = crate::memory::hotword_candidates(md);
        assert!(terms.iter().any(|t| t == "Chief"), "got {terms:?}");
        assert!(terms.iter().any(|t| t == "AI Lab Sync"), "got {terms:?}");
        assert!(terms.iter().any(|t| t == "Maria"), "got {terms:?}");
        assert!(!terms.iter().any(|t| t.contains("~/") || t.contains("http")));
    }
}
