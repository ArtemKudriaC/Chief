use serde::Deserialize;
use serde_json::{json, Value};
use std::sync::Mutex;

use crate::memory::{Change, MemoryEdit, Section};

const MAX_FACTS: usize = 3;
const MAX_PROMPT_CHARS: usize = 400;
pub const MAX_OUTPUT: u64 = 200;

const SYSTEM: &str = "You keep a short memory file for a macOS voice assistant. From the user's latest requests, \
extract at most 3 durable facts the user stated or corrected about themselves: preferred or default apps, home city, \
names of people, names of projects and products and their correct spelling for speech recognition. Ignore one-off \
tasks, anything about how the assistant should behave, and facts already in memory with the same value. Write keys \
and values in the user's language, short. Reply with JSON only: \
{\"facts\":[{\"section\":\"people_channels|projects_paths|preferences\",\"key\":\"label\",\"value\":\"fact\"}]}. \
Reply {\"facts\":[]} when nothing durable was said.";

const MARKERS: &[&str] = &[
    "нет,", "не так", "имел в виду", "имел ввиду", "я сказал", "правильно", "пишется", "запомни",
    "предпочитаю", "по умолчанию", "мой браузер", "мой город", "я живу", "меня зовут", "зови меня",
    "называй меня", "мой любимый", ", а не ", "i meant", "i said", "actually", "remember", "i prefer",
    "by default", "my name", "call me", "i live", "spelled",
];

static PREVIOUS_PROMPT: Mutex<Option<String>> = Mutex::new(None);

pub fn wants_reflection(prompt: &str) -> bool {
    let lower = prompt.trim().to_lowercase();
    lower.starts_with("нет ")
        || lower.starts_with("no,")
        || (lower.contains("не ") && lower.contains(", а "))
        || MARKERS.iter().any(|marker| lower.contains(marker))
}

pub fn swap_previous_prompt(prompt: &str) -> Option<String> {
    let clipped: String = prompt.chars().take(MAX_PROMPT_CHARS).collect();
    PREVIOUS_PROMPT.lock().unwrap_or_else(|e| e.into_inner()).replace(clipped)
}

pub fn request(model: &str, memory: &str, previous: Option<&str>, prompt: &str) -> Value {
    let prompt: String = prompt.chars().take(MAX_PROMPT_CHARS).collect();
    let mut text = format!("Memory:\n{}\n\n", memory.trim());
    if let Some(previous) = previous {
        text.push_str(&format!("Previous request: {previous}\n"));
    }
    text.push_str(&format!("Latest request: {prompt}"));
    let text = crate::redact::redact(&text).into_owned();
    json!({
        "model": model,
        "max_tokens": MAX_OUTPUT,
        "stream": true,
        "system": SYSTEM,
        "messages": [{"role": "user", "content": text}],
    })
}

#[derive(Deserialize)]
struct Facts {
    facts: Vec<Fact>,
}

#[derive(Deserialize)]
struct Fact {
    section: Section,
    key: String,
    value: String,
}

pub fn parse_facts(reply: &str) -> Vec<MemoryEdit> {
    let json = match (reply.find('{'), reply.rfind('}')) {
        (Some(start), Some(end)) if start < end => &reply[start..=end],
        _ => return Vec::new(),
    };
    let Ok(Facts { facts }) = serde_json::from_str::<Facts>(json) else {
        return Vec::new();
    };
    facts
        .into_iter()
        .filter(|fact| !fact.key.trim().is_empty() && !fact.value.trim().is_empty())
        .take(MAX_FACTS)
        .map(|fact| MemoryEdit {
            operation: Change::Add,
            section: fact.section,
            key: fact.key,
            value: Some(fact.value),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn corrections_and_stated_preferences_trigger_reflection_but_plain_commands_do_not() {
        for prompt in [
            "Нет, не в Dia, а в Safari",
            "Я имел в виду Кубер, а не кубик",
            "Запомни, что мой браузер Dia",
            "Я живу во Вроцлаве",
            "Меня зовут Артём",
            "No, I meant Linear",
            "I prefer Zed for code",
        ] {
            assert!(wants_reflection(prompt), "{prompt}");
        }
        for prompt in ["Открой Telegram", "Какая погода?", "Напиши привет в поле", "Нет"] {
            assert!(!wants_reflection(prompt), "{prompt}");
        }
    }

    #[test]
    fn reflection_sees_only_the_users_words_and_memory() {
        let body = request("claude-haiku-5-5", "## Preferences\n- Browser: Dia", Some("Открой Dia"), "Нет, в Safari");
        let text = body["messages"][0]["content"].as_str().unwrap();
        assert!(text.contains("Previous request: Открой Dia") && text.contains("Latest request: Нет, в Safari"));
        assert_eq!(body["messages"].as_array().unwrap().len(), 1);
        assert!(body.get("tools").is_none());
        assert_eq!(body["max_tokens"], MAX_OUTPUT);
        let long = "я".repeat(5000);
        let clipped = request("m", "", None, &long);
        assert!(clipped["messages"][0]["content"].as_str().unwrap().chars().count() < 600);
    }

    #[test]
    fn parses_at_most_three_facts_and_ignores_junk() {
        let reply = r#"Here: {"facts":[
            {"section":"preferences","key":"Браузер","value":"Safari"},
            {"section":"projects_paths","key":"Кубер","value":"Kubernetes"},
            {"section":"people_channels","key":"Boss","value":"Maria"},
            {"section":"preferences","key":"Extra","value":"x"}]}"#;
        let facts = parse_facts(reply);
        assert_eq!(facts.len(), 3);
        assert_eq!(facts[0].key, "Браузер");
        assert_eq!(facts[1].section, Section::ProjectsPaths);
        assert!(parse_facts("{\"facts\":[]}").is_empty());
        assert!(parse_facts("no json").is_empty());
        assert!(parse_facts("{\"facts\":[{\"section\":\"rules\",\"key\":\"a\",\"value\":\"b\"}]}").is_empty());
        assert!(parse_facts("{\"facts\":[{\"section\":\"preferences\",\"key\":\" \",\"value\":\"b\"}]}").is_empty());
    }
}
