use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::os::ax::FocusedTextEdit;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InputCommand {
    Type(String),
    Submit,
    Escape,
}

impl InputCommand {
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Type(_) => "type",
            Self::Submit => "submit",
            Self::Escape => "escape",
        }
    }
}

const LEAD_FILLERS: &[&str] = &["просто", "пожалуйста", "ну", "please", "just"];
const TYPE_VERBS: &[&str] = &["напечатай", "напиши", "введи", "type"];
const COMPOSE_VERB: &str = "напиши";
const COMPOSE_BLOCKERS: &[&str] = &[
    "письмо", "сообщение", "ответ", "пост", "отчёт", "отчет", "комментарий", "email", "имейл", "мне",
    "нам", "ему", "ей", "им", "него", "неё", "нее",
];
const AFTER_VERB_FILLERS: &[&str] = &["пожалуйста", "please", "сюда", "туда", "там", "тут", "здесь", "here", "there"];
const SUBMIT_PHRASES: &[&str] = &[
    "отправь",
    "отправляй",
    "отправь это",
    "нажми enter",
    "нажми энтер",
    "нажми ввод",
    "нажми return",
    "enter",
    "энтер",
    "send",
    "send it",
    "submit",
    "press enter",
    "press return",
    "hit enter",
];
const ESCAPE_PHRASES: &[&str] = &[
    "escape", "esc", "эскейп", "нажми escape", "нажми esc", "нажми эскейп", "press escape", "press esc", "hit escape",
];
const EXTRA_PAYLOAD_BLOCKERS: &[&str] = &[
    "отправить", "перейди", "сохрани", "потом", "затем", "пароль", "save", "then", "password",
];
const TARGET_PREPOSITIONS: &[&str] = &["в", "во", "на", "in", "into"];
const NOT_A_PAYLOAD_START: &[&str] = &["of", "is"];
const MAX_TYPED_CHARS: usize = 500;
const DRAFT_FRESH_FOR: Duration = Duration::from_secs(120);

fn norm_word(word: &str) -> String {
    word.trim_matches(|ch: char| !ch.is_alphanumeric()).to_lowercase()
}

fn words_with_offsets(text: &str) -> Vec<(usize, &str)> {
    text.split_whitespace()
        .map(|word| (word.as_ptr() as usize - text.as_ptr() as usize, word))
        .collect()
}

/// Trailing "don't send" clauses are an instruction to Chief, not text to type
/// ("напиши тест, но не отправляй" types only "тест").
const NO_SEND_SUFFIXES: &[&str] = &[
    "но не отправляй", "и не отправляй", "не отправляй", "пока не отправляй",
    "but don't send it", "but don't send", "and don't send it", "and don't send", "don't send it", "don't send",
];

fn strip_no_send(raw: &str) -> &str {
    let lower = raw.trim_end().trim_end_matches(['.', '!']).to_lowercase();
    for suffix in NO_SEND_SUFFIXES {
        if lower.ends_with(suffix) {
            let cut = lower.len() - suffix.len();
            if raw.is_char_boundary(cut) {
                return raw[..cut].trim_end().trim_end_matches([',', ';', ' ']);
            }
        }
    }
    raw
}

fn clean_payload(raw: &str) -> Option<String> {
    let mut text = strip_no_send(raw).trim();
    for (open, close) in [('«', '»'), ('"', '"'), ('“', '”'), ('\'', '\'')] {
        if text.chars().count() > 1 && text.starts_with(open) && text.ends_with(close) {
            text = text[open.len_utf8()..text.len() - close.len_utf8()].trim();
        }
    }
    if text.ends_with('.') && !text.ends_with("..") {
        text = text[..text.len() - 1].trim_end();
    }
    (!text.is_empty() && text.chars().count() <= MAX_TYPED_CHARS).then(|| text.to_owned())
}

fn word_names(word: &str, name: &str) -> bool {
    let count = name.chars().count();
    count > 1 && (word == name || (count >= 4 && word.starts_with(name)))
}

fn names_app(word: &str, running_app_names: &[&str]) -> bool {
    let known = crate::brain::fast_path::APP_ALIASES.iter().any(|(name, aliases)| {
        word_names(word, name) || aliases.iter().any(|alias| word_names(word, alias))
    });
    known
        || running_app_names.iter().any(|name| {
            word_names(word, &name.split_whitespace().next().unwrap_or("").to_lowercase())
        })
}

/// "напиши привет в Swag": a preposition before a capitalized or Latin word names a target app.
/// Chief cannot tell an app it does not know from text, so it never types such a request into
/// whatever window happens to be in front; the router resolves (or refuses) the target instead.
fn names_unknown_target(payload: &str) -> bool {
    let words: Vec<&str> = payload.split_whitespace().collect();
    words.windows(2).any(|pair| {
        let target = pair[1].trim_matches(|ch: char| !ch.is_alphanumeric());
        TARGET_PREPOSITIONS.contains(&norm_word(pair[0]).as_str())
            && target.chars().next().is_some_and(|ch| ch.is_uppercase() || ch.is_ascii_alphabetic())
    })
}

/// Speech-to-text can drop the "в" ("напиши привет в Swag" heard as «Привіт, Swag»), so a
/// Cyrillic dictation that ends in a capitalized Latin word is treated as naming an app too.
fn ends_with_latin_name(payload: &str) -> bool {
    let cyrillic = payload.chars().any(|ch| matches!(ch, 'а'..='я' | 'А'..='Я' | 'ё' | 'Ё' | 'і' | 'І' | 'ї' | 'Ї' | 'є' | 'Є'));
    let last = payload
        .split_whitespace()
        .last()
        .map(|word| word.trim_matches(|ch: char| !ch.is_alphanumeric()))
        .unwrap_or("");
    cyrillic && last.chars().next().is_some_and(|ch| ch.is_ascii_uppercase()) && last.chars().all(|ch| ch.is_ascii_alphanumeric())
}

pub fn parse_input_command(prompt: &str, running_app_names: &[&str]) -> Option<InputCommand> {
    let prompt = prompt.trim();
    let words = words_with_offsets(prompt);
    let mut index = 0;
    while words.get(index).is_some_and(|(_, word)| LEAD_FILLERS.contains(&norm_word(word).as_str())) {
        index += 1;
    }
    let phrase = words[index..]
        .iter()
        .map(|(_, word)| norm_word(word))
        .filter(|word| !word.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    if SUBMIT_PHRASES.contains(&phrase.as_str()) {
        return Some(InputCommand::Submit);
    }
    if ESCAPE_PHRASES.contains(&phrase.as_str()) {
        return Some(InputCommand::Escape);
    }

    let (_, verb) = words.get(index)?;
    let verb = norm_word(verb);
    if !TYPE_VERBS.contains(&verb.as_str()) {
        return None;
    }
    index += 1;
    while words.get(index).is_some_and(|(_, word)| AFTER_VERB_FILLERS.contains(&norm_word(word).as_str())) {
        index += 1;
    }
    let (start, _) = words.get(index)?;
    let payload = clean_payload(&prompt[*start..])?;
    let payload_words: Vec<String> = payload.split_whitespace().map(norm_word).collect();
    if verb == COMPOSE_VERB && payload_words.first().is_some_and(|word| COMPOSE_BLOCKERS.contains(&word.as_str())) {
        return None;
    }
    if payload_words.iter().any(|word| {
        crate::brain::router::ACTION_VERBS.contains(&word.as_str())
            || EXTRA_PAYLOAD_BLOCKERS.contains(&word.as_str())
    }) || payload_words.first().is_some_and(|word| {
        TARGET_PREPOSITIONS.contains(&word.as_str()) || NOT_A_PAYLOAD_START.contains(&word.as_str())
    })
        || payload_words.windows(2).any(|pair| {
            TARGET_PREPOSITIONS.contains(&pair[0].as_str()) && names_app(&pair[1], running_app_names)
        })
        || names_unknown_target(&payload)
        || ends_with_latin_name(&payload)
    {
        return None;
    }
    Some(InputCommand::Type(payload))
}

pub fn is_editable_role(role: &str) -> bool {
    matches!(role, "AXTextArea" | "AXTextField" | "AXSearchField" | "AXComboBox")
}

#[derive(Clone, Copy, Debug)]
pub struct FocusState<'a> {
    pub app_name: &'a str,
    pub own_app: bool,
    pub privacy_ok: bool,
    pub editable: bool,
    pub secure: bool,
    pub confirmation_pending: bool,
}

#[cfg(test)]
pub fn fallback_reason(focus: &FocusState) -> Option<&'static str> {
    fallback_reason_for(&InputCommand::Submit, focus, true)
}

pub fn fallback_reason_for(command: &InputCommand, focus: &FocusState, context_active: bool) -> Option<&'static str> {
    if focus.own_app {
        Some("chief_frontmost")
    } else if !focus.privacy_ok {
        Some("privacy_shield")
    } else if focus.confirmation_pending && *command == InputCommand::Escape {
        Some("confirmation_pending")
    } else if *command == InputCommand::Escape {
        None
    } else if *command == InputCommand::Submit && !context_active {
        Some("no_active_context")
    } else if *command == InputCommand::Submit && crate::os::ax::is_messaging_app(focus.app_name) {
        Some("messaging_app")
    } else if focus.confirmation_pending {
        Some("confirmation_pending")
    } else if focus.secure {
        Some("secure_field")
    } else if !focus.editable {
        Some("no_editable_focus")
    } else {
        None
    }
}

pub fn draft_is_fresh() -> bool {
    LAST_DRAFT
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|draft| draft.at.elapsed() <= DRAFT_FRESH_FOR)
}

pub fn submit_needs_confirmation(prev_turn_text_entry: bool, own_draft_still_focused: bool) -> bool {
    !(prev_turn_text_entry && own_draft_still_focused)
}

struct TypedDraft {
    pid: i32,
    text: String,
    editor: Option<FocusedTextEdit>,
    at: Instant,
}

static LAST_DRAFT: Mutex<Option<TypedDraft>> = Mutex::new(None);

pub fn note_text_typed(pid: i32, text: &str, editor: Option<FocusedTextEdit>) {
    *LAST_DRAFT.lock().unwrap_or_else(|e| e.into_inner()) = Some(TypedDraft {
        pid,
        text: text.trim().to_owned(),
        editor,
        at: Instant::now(),
    });
}

pub fn own_draft_still_focused(pid: i32, focused: Option<&FocusedTextEdit>) -> bool {
    let guard = LAST_DRAFT.lock().unwrap_or_else(|e| e.into_inner());
    let Some(draft) = guard.as_ref() else {
        return false;
    };
    let (Some(typed_into), Some(focused)) = (draft.editor.as_ref(), focused) else {
        return false;
    };
    draft.pid == pid
        && draft.at.elapsed() <= DRAFT_FRESH_FOR
        && !draft.text.is_empty()
        && typed_into.same_editor(focused)
        && focused.value.contains(&draft.text)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn typed(prompt: &str) -> Option<String> {
        match parse_input_command(prompt, &["Google Chrome", "Notes", "Claude"]) {
            Some(InputCommand::Type(text)) => Some(text),
            _ => None,
        }
    }

    #[test]
    fn dictation_commands_keep_the_spoken_text_and_drop_stt_period() {
        assert_eq!(typed("Напечатай привет.").as_deref(), Some("привет"));
        assert_eq!(typed("просто напечатай Привет, как дела?").as_deref(), Some("Привет, как дела?"));
        assert_eq!(typed("введи 42").as_deref(), Some("42"));
        assert_eq!(typed("напечатай сюда «добрый день»").as_deref(), Some("добрый день"));
        assert_eq!(typed("Type hello world.").as_deref(), Some("hello world"));
        assert_eq!(typed("напиши добрый вечер").as_deref(), Some("добрый вечер"));
        assert_eq!(typed("напиши там привет").as_deref(), Some("привет"));
        assert_eq!(typed("напечатай здесь 42").as_deref(), Some("42"));
        assert_eq!(typed("type here hello").as_deref(), Some("hello"));
        assert_eq!(typed("please type see you...").as_deref(), Some("see you..."));
    }

    #[test]
    fn submit_variants_match_only_as_whole_phrases() {
        for prompt in ["отправь", "Отправь.", "просто отправь", "нажми Enter", "нажми энтер", "Enter", "Send it!", "press enter", "submit"] {
            assert_eq!(parse_input_command(prompt, &[]), Some(InputCommand::Submit), "{prompt}");
        }
        for prompt in ["Escape", "нажми эскейп", "press esc"] {
            assert_eq!(parse_input_command(prompt, &[]), Some(InputCommand::Escape), "{prompt}");
        }
        for prompt in [
            "слушай, отправь ему документ после обеда",
            "отправь ему инвойс завтра",
            "enter the password",
            "escape from the loop",
            "отправь письмо Пете", "отправь в телеграм", "send the report to Anna", "нажми кнопку"] {
            assert_eq!(parse_input_command(prompt, &[]), None, "{prompt}");
        }
    }

    #[test]
    fn ambiguous_chained_or_app_switching_dictation_falls_back_to_the_router() {
        for prompt in [
            "напечатай привет и отправь",
            "напечатай привет потом нажми enter",
            "напечатай в поиске котики",
            "напечатай привет в телеграме",
            "напечатай заметку в notes",
            "type hello in chrome",
            "type hello then press enter",
            "введи мой пароль",
            "type my password",
            "напечатай",
            "напечатай .",
            "напиши письмо Пете",
            "напиши ему что опоздаю",
            "напиши сообщение маме",
            "открой chrome и напечатай привет",
            "напечатай привет и закрой окно",
            "напечатай привет и сохрани",
            "напечатай отчёт и удали черновик",
            "type of document is this?",
            "что такое напечатай",
            "Напиши привет в Swag",
            "напечатай «Привет» в Swag.",
            "напиши привет в swag",
            "Напиши: «Привіт, Swag».",
            "напечатай привет Swag",
        ] {
            assert_eq!(parse_input_command(prompt, &["Google Chrome", "Notes"]), None, "{prompt}");
        }
        assert_eq!(typed(&format!("напечатай {}", "а".repeat(MAX_TYPED_CHARS + 1))), None);
        assert_eq!(typed("напиши встреча в пятницу").as_deref(), Some("встреча в пятницу"), "a lowercase noun is text, not an app");
        assert_eq!(typed("Type hello Bob").as_deref(), Some("hello Bob"), "an all-Latin dictation keeps its last word");
        assert_eq!(typed("Напиши «тест», но не отправляй.").as_deref(), Some("тест"), "live run 17:55:07 typed the instruction too");
        assert_eq!(typed("type hello, but don't send it").as_deref(), Some("hello"));
        assert_eq!(typed("напиши версия 2.0 готова").as_deref(), Some("версия 2.0 готова"));
    }

    fn focus(app_name: &str) -> FocusState<'_> {
        FocusState { app_name, own_app: false, privacy_ok: true, editable: true, secure: false, confirmation_pending: false }
    }

    #[test]
    fn guards_hand_blocked_or_unsafe_targets_back_to_the_router() {
        assert_eq!(fallback_reason(&focus("Claude")), None);
        assert_eq!(fallback_reason(&FocusState { privacy_ok: false, ..focus("Claude") }), Some("privacy_shield"));
        assert_eq!(fallback_reason(&FocusState { own_app: true, ..focus("Chief") }), Some("chief_frontmost"));
        assert_eq!(fallback_reason(&focus("Telegram")), Some("messaging_app"));
        assert_eq!(fallback_reason(&focus("Slack")), Some("messaging_app"));
        assert_eq!(
            fallback_reason_for(&InputCommand::Type("привет".into()), &focus("Telegram"), false),
            None,
            "typing draft text into a focused Telegram composer must run without pressing Return"
        );
        assert_eq!(
            fallback_reason_for(&InputCommand::Type("привет".into()), &FocusState { editable: false, ..focus("Telegram") }, false),
            Some("no_editable_focus"),
            "typing in Telegram without editable focus still falls back to router"
        );
        assert_eq!(
            fallback_reason_for(&InputCommand::Submit, &focus("Telegram"), true),
            Some("messaging_app"),
            "Submit/Return in Telegram stays fail-closed and never bypasses confirmation"
        );
        assert_eq!(fallback_reason(&FocusState { confirmation_pending: true, ..focus("Claude") }), Some("confirmation_pending"));
        assert_eq!(fallback_reason(&FocusState { secure: true, ..focus("Safari") }), Some("secure_field"));
        assert_eq!(fallback_reason(&FocusState { editable: false, ..focus("Finder") }), Some("no_editable_focus"));
        assert!(is_editable_role("AXTextArea") && !is_editable_role("AXButton") && !is_editable_role("AXStaticText"));
    }

    #[test]
    fn isolated_submit_runs_locally_only_in_an_active_context() {
        let submit = InputCommand::Submit;
        assert_eq!(fallback_reason_for(&submit, &focus("Claude"), true), None);
        assert_eq!(fallback_reason_for(&submit, &focus("Claude"), false), Some("no_active_context"));
        let typed = InputCommand::Type("привет".into());
        assert_eq!(fallback_reason_for(&typed, &focus("Claude"), false), None, "dictation needs no prior turn");
        let escape = InputCommand::Escape;
        assert_eq!(fallback_reason_for(&escape, &FocusState { editable: false, ..focus("Telegram") }, false), None);
        assert_eq!(fallback_reason_for(&escape, &FocusState { own_app: true, ..focus("Chief") }, true), Some("chief_frontmost"));
        assert_eq!(fallback_reason_for(&escape, &FocusState { confirmation_pending: true, ..focus("Notes") }, true), Some("confirmation_pending"));
    }

    fn editor(x: f64, value: &str) -> FocusedTextEdit {
        FocusedTextEdit {
            role: "AXTextArea".into(),
            rect: crate::os::ax::ScreenRect { x, y: 700.0, width: 600.0, height: 40.0 },
            value: value.into(),
            selection: None,
        }
    }

    #[test]
    fn submit_skips_the_card_only_while_chiefs_requested_draft_is_still_in_the_focused_field() {
        assert!(!submit_needs_confirmation(true, true));
        assert!(submit_needs_confirmation(true, false));
        assert!(submit_needs_confirmation(false, true));

        note_text_typed(4242, "привет", Some(editor(100.0, "привет")));
        assert!(own_draft_still_focused(4242, Some(&editor(100.0, "привет"))));
        assert!(!own_draft_still_focused(4243, Some(&editor(100.0, "привет"))), "other app");
        assert!(!own_draft_still_focused(4242, Some(&editor(400.0, "привет"))), "other field");
        assert!(!own_draft_still_focused(4242, Some(&editor(100.0, ""))), "draft gone, e.g. other tab");
        assert!(!own_draft_still_focused(4242, None), "focus unreadable");

        note_text_typed(4242, "привет", None);
        assert!(!own_draft_still_focused(4242, Some(&editor(100.0, "привет"))), "typed into an unreadable field");
    }
}

