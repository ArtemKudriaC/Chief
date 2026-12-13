//! Deterministic RU/EN voice confirmation classifier and routing helper.
//! Zero LLM calls; safety-first (negations and cancel words always win).

use crate::hud::Confirmations;

pub const CONFIRM_LISTEN_GRACE_MS: u32 = 8000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConfirmDecision {
    Approve,
    Cancel,
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VoiceConfirmOutcome {
    Resolved { approved: bool },
    Unknown { hint: String },
    NotPending,
}

const CANCEL_WORDS: &[&str] = &[
    "нет",
    "отмена",
    "отменить",
    "стой",
    "стоп",
    "назад",
    "no",
    "nope",
    "cancel",
    "stop",
    "abort",
    "reject",
];

const APPROVE_WORDS: &[&str] = &[
    "да",
    "давай",
    "отправляй",
    "отправь",
    "подтверждаю",
    "подтвердить",
    "ок",
    "окей",
    "хорошо",
    "ага",
    "yes",
    "yeah",
    "yep",
    "ok",
    "okay",
    "approve",
    "confirm",
    "send",
];

const POLITE_FILLERS: &[&str] = &["пожалуйста", "please"];

const NEGATED_RU_ACTIONS: &[&str] = &[
    "надо",
    "нужно",
    "отправляй",
    "отправь",
    "отправлять",
    "подтверждаю",
    "подтвердить",
    "делай",
    "делать",
    "да",
    "давай",
    "ок",
    "окей",
    "хорошо",
    "запускай",
    "выполняй",
    "сохраняй",
    "удаляй",
];

const NEGATED_EN_ACTIONS: &[&str] = &[
    "send", "confirm", "approve", "do", "go", "run", "save", "delete", "yes", "ok", "okay",
];

fn tokenize(transcript: &str) -> Vec<String> {
    let normalized = transcript
        .to_lowercase()
        .replace('ё', "е")
        .replace(['’', '‘', 'ʼ'], "'");
    let cleaned: String = normalized
        .chars()
        .map(|ch| {
            if ch.is_alphanumeric() || ch == '\'' {
                ch
            } else {
                ' '
            }
        })
        .collect();
    cleaned
        .split_whitespace()
        .filter_map(|raw| {
            let trimmed = raw.trim_matches('\'');
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_owned())
            }
        })
        .collect()
}

fn contains_negation(tokens: &[String]) -> bool {
    // Explicit contractions like "don't" / "dont"
    if tokens.iter().any(|t| matches!(t.as_str(), "don't" | "dont")) {
        return true;
    }
    // Two-word negations ("do not", "не надо", "не отправляй", "не да", "not send", etc.)
    for pair in tokens.windows(2) {
        let (a, b) = (pair[0].as_str(), pair[1].as_str());
        if (a == "do" && b == "not")
            || (a == "не" && NEGATED_RU_ACTIONS.contains(&b))
            || (a == "not" && NEGATED_EN_ACTIONS.contains(&b))
        {
            return true;
        }
    }
    // Any Russian "не" combined with an approve/cancel token in a short utterance is never safe.
    if tokens.len() <= 5
        && tokens.iter().any(|t| t == "не")
        && tokens
            .iter()
            .any(|t| APPROVE_WORDS.contains(&t.as_str()) || NEGATED_RU_ACTIONS.contains(&t.as_str()))
    {
        return true;
    }
    false
}

fn contains_cancel_word(tokens: &[String]) -> bool {
    tokens.iter().any(|t| CANCEL_WORDS.contains(&t.as_str()))
}

fn is_approve_phrase(tokens: &[String]) -> bool {
    if tokens.is_empty() || tokens.len() > 3 {
        return false;
    }
    let mut i = 0;
    let mut matched_approve = false;
    while i < tokens.len() {
        let tok = tokens[i].as_str();
        if tok == "go" && tokens.get(i + 1).map(String::as_str) == Some("ahead") {
            matched_approve = true;
            i += 2;
            continue;
        }
        if APPROVE_WORDS.contains(&tok) {
            matched_approve = true;
            i += 1;
            continue;
        }
        if POLITE_FILLERS.contains(&tok) {
            i += 1;
            continue;
        }
        return false;
    }
    matched_approve
}

/// Deterministic RU/EN confirmation classifier.
/// Negations and cancel phrases are always evaluated BEFORE approve words.
pub fn parse_voice_confirm(transcript: &str) -> ConfirmDecision {
    let tokens = tokenize(transcript);
    if tokens.is_empty() {
        return ConfirmDecision::Unknown;
    }

    // 1. Safety priority: negations & cancel FIRST.
    if contains_negation(&tokens) {
        return ConfirmDecision::Cancel;
    }
    if contains_cancel_word(&tokens) && (tokens.len() <= 4 || tokens.iter().any(|t| APPROVE_WORDS.contains(&t.as_str()))) {
        return ConfirmDecision::Cancel;
    }

    // 2. Approve ONLY on clean whole-word / short-phrase matches.
    if is_approve_phrase(&tokens) {
        return ConfirmDecision::Approve;
    }

    ConfirmDecision::Unknown
}

pub fn unknown_hint(transcript: &str) -> String {
    let compact = transcript.split_whitespace().collect::<Vec<_>>().join(" ");
    let snippet: String = if compact.chars().count() > 28 {
        let mut s: String = compact.chars().take(27).collect();
        s.push('…');
        s
    } else {
        compact
    };
    format!("Heard “{snippet}” — say “Да” / “Нет”")
}

/// Routes a voice transcript directly into the pending confirmation gate without invoking the LLM.
pub fn route_voice_confirmation(
    confirmations: &Confirmations,
    card_id: &str,
    transcript: &str,
) -> VoiceConfirmOutcome {
    match parse_voice_confirm(transcript) {
        ConfirmDecision::Approve => {
            if confirmations.resolve(card_id, true) {
                VoiceConfirmOutcome::Resolved { approved: true }
            } else {
                VoiceConfirmOutcome::NotPending
            }
        }
        ConfirmDecision::Cancel => {
            if confirmations.resolve(card_id, false) {
                VoiceConfirmOutcome::Resolved { approved: false }
            } else {
                VoiceConfirmOutcome::NotPending
            }
        }
        ConfirmDecision::Unknown => {
            if confirmations.is_pending(card_id) {
                VoiceConfirmOutcome::Unknown {
                    hint: unknown_hint(transcript),
                }
            } else {
                VoiceConfirmOutcome::NotPending
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn approves_all_ru_and_en_confirmation_phrases() {
        for phrase in [
            "да",
            "ДА!",
            "  Да. ",
            "давай",
            "отправляй",
            "отправь",
            "подтверждаю",
            "подтвердить",
            "ок",
            "окей",
            "хорошо",
            "ага",
            "yes",
            "Yes!",
            "yeah",
            "yep",
            "ok",
            "okay",
            "approve",
            "confirm",
            "send",
            "go ahead",
            "Yes, go ahead!",
            "Да, отправляй",
            "Да, пожалуйста",
        ] {
            assert_eq!(
                parse_voice_confirm(phrase),
                ConfirmDecision::Approve,
                "expected Approve for {phrase:?}"
            );
        }
    }

    #[test]
    fn cancels_on_ru_and_en_cancel_words_and_negations() {
        for phrase in [
            "нет",
            "Нет!",
            "отмена",
            "отменить",
            "стой",
            "стоп",
            "назад",
            "no",
            "nope",
            "cancel",
            "stop",
            "abort",
            "reject",
            "не надо",
            "не отправляй",
            "Не отправляй!",
            "не подтверждаю",
            "не делай",
            "не да",
            "да не отправляй",
            "don't",
            "don't send",
            "don’t send",
            "do not",
            "do not send",
            "do not confirm",
            "нет, всё отмена",
            "ВСЁ, СТОП!",
        ] {
            assert_eq!(
                parse_voice_confirm(phrase),
                ConfirmDecision::Cancel,
                "expected Cancel for {phrase:?}"
            );
        }
    }

    #[test]
    fn normalizes_cyrillic_yo_and_punctuation_and_rejects_background_speech() {
        assert_eq!(parse_voice_confirm("«Да»…"), ConfirmDecision::Approve);
        assert_eq!(parse_voice_confirm("Нет, всё!"), ConfirmDecision::Cancel);
        for ambiguous in [
            "",
            "   ",
            "...",
            "Ёлки-палки",
            "Yes, and then do more",
            "Да, но сначала проверь почту",
            "go",
            "ahead",
            "пожалуйста",
            "подожди секунду",
            "weather in Wroclaw tomorrow",
            "кто там стучит в дверь",
            "There is no milk left in the fridge today",
        ] {
            assert_ne!(
                parse_voice_confirm(ambiguous),
                ConfirmDecision::Approve,
                "must NEVER approve {ambiguous:?}"
            );
            assert_eq!(
                parse_voice_confirm(ambiguous),
                ConfirmDecision::Unknown,
                "expected Unknown for {ambiguous:?}"
            );
        }
    }

    #[test]
    fn routes_voice_confirmation_directly_without_spawning_llm_turn() {
        let confirmations = Confirmations::default();
        let (tx, mut rx) = tokio::sync::oneshot::channel();
        confirmations.register("confirm-1".into(), tx);

        // Ambiguous speech keeps confirmation pending and produces an inline hint.
        let unknown = route_voice_confirmation(&confirmations, "confirm-1", "подожди минутку");
        assert!(matches!(unknown, VoiceConfirmOutcome::Unknown { .. }));
        assert!(confirmations.is_pending("confirm-1"));
        assert!(rx.try_recv().is_err());

        // Clear approval resolves the oneshot channel directly.
        let approved = route_voice_confirmation(&confirmations, "confirm-1", "Да, отправляй!");
        assert_eq!(approved, VoiceConfirmOutcome::Resolved { approved: true });
        assert!(!confirmations.is_pending("confirm-1"));
        assert_eq!(rx.try_recv(), Ok(true));

        // Subsequent voice input after resolution is a safe no-op.
        let stale = route_voice_confirmation(&confirmations, "confirm-1", "нет");
        assert_eq!(stale, VoiceConfirmOutcome::NotPending);
    }

    #[test]
    fn routes_negated_voice_confirmation_as_cancel() {
        let confirmations = Confirmations::default();
        let (tx, mut rx) = tokio::sync::oneshot::channel();
        confirmations.register("confirm-2".into(), tx);

        let declined = route_voice_confirmation(&confirmations, "confirm-2", "не отправляй");
        assert_eq!(declined, VoiceConfirmOutcome::Resolved { approved: false });
        assert!(!confirmations.is_pending("confirm-2"));
        assert_eq!(rx.try_recv(), Ok(false));
    }
}
