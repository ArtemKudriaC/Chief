use serde_json::Value;
use std::borrow::Cow;

pub const API_KEY: &str = "[REDACTED_API_KEY]";
pub const JWT: &str = "[REDACTED_JWT]";
pub const PEM: &str = "[REDACTED_PEM]";
pub const CARD: &str = "[REDACTED_CARD]";

pub fn redact(text: &str) -> Cow<'_, str> {
    if !might_hold_secret(text) {
        return Cow::Borrowed(text);
    }
    let pem = redact_pem(text);
    let tokens = redact_tokens(&pem);
    let cards = redact_cards(&tokens);
    if cards == text {
        Cow::Borrowed(text)
    } else {
        Cow::Owned(cards)
    }
}

pub fn redact_message_text(messages: &mut [Value]) {
    for message in messages {
        redact_value(message);
    }
}

fn redact_value(value: &mut Value) {
    match value {
        Value::Array(items) => items.iter_mut().for_each(redact_value),
        Value::Object(map) => {
            for (key, child) in map.iter_mut() {
                match child {
                    Value::String(text) if key == "text" || key == "content" => {
                        if let Cow::Owned(clean) = redact(text) {
                            *text = clean;
                        }
                    }
                    Value::Array(_) | Value::Object(_) if key != "source" => redact_value(child),
                    _ => {}
                }
            }
        }
        _ => {}
    }
}

fn might_hold_secret(text: &str) -> bool {
    const MARKERS: &[&str] = &["-----BEGIN", "sk-", "gh", "github_pat_", "AKIA", "ASIA", "xox", "eyJ"];
    MARKERS.iter().any(|marker| text.contains(marker))
        || text.bytes().filter(u8::is_ascii_digit).count() >= 13
}

fn redact_pem(text: &str) -> Cow<'_, str> {
    const BEGIN: &str = "-----BEGIN ";
    const KEY_TAIL: &str = "PRIVATE KEY-----";
    let mut out = String::new();
    let mut rest = text;
    let mut changed = false;
    while let Some(start) = rest.find(BEGIN) {
        let header_end = rest[start..].find('\n').map_or(rest.len(), |i| start + i);
        let header = &rest[start..header_end];
        if !header.contains(KEY_TAIL) {
            out.push_str(&rest[..start + BEGIN.len()]);
            rest = &rest[start + BEGIN.len()..];
            continue;
        }
        out.push_str(&rest[..start]);
        out.push_str(PEM);
        changed = true;
        let after = &rest[header_end..];
        rest = match after.find("-----END ") {
            Some(end) => {
                let tail = &after[end..];
                let close = tail.find(KEY_TAIL).map_or(tail.len(), |i| i + KEY_TAIL.len());
                &tail[close..]
            }
            None => "",
        };
    }
    if !changed {
        return Cow::Borrowed(text);
    }
    out.push_str(rest);
    Cow::Owned(out)
}

fn is_token_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_' || c == '-'
}

fn token_len(text: &str, allowed: impl Fn(char) -> bool) -> usize {
    text.char_indices().find(|&(_, c)| !allowed(c)).map_or(text.len(), |(i, _)| i)
}

fn secret_at(rest: &str) -> Option<(usize, &'static str)> {
    let body = |prefix: &str, min: usize, allowed: fn(char) -> bool| {
        let tail = rest.strip_prefix(prefix)?;
        let len = token_len(tail, allowed);
        (len >= min).then_some(prefix.len() + len)
    };
    let mixed = |len: usize| {
        let token = &rest[..len];
        token.chars().any(|c| c.is_ascii_digit()) && token.chars().any(|c| c.is_ascii_alphabetic())
    };
    if let Some(len) = body("sk-", 20, is_token_char).filter(|&len| mixed(len)) {
        return Some((len, API_KEY));
    }
    for prefix in ["ghp_", "gho_", "ghu_", "ghs_", "ghr_"] {
        if let Some(len) = body(prefix, 30, |c| c.is_ascii_alphanumeric()) {
            return Some((len, API_KEY));
        }
    }
    if let Some(len) = body("github_pat_", 22, |c| c.is_ascii_alphanumeric() || c == '_') {
        return Some((len, API_KEY));
    }
    for prefix in ["AKIA", "ASIA"] {
        let upper = |c: char| c.is_ascii_uppercase() || c.is_ascii_digit();
        if body(prefix, 16, upper) == Some(prefix.len() + 16) {
            return Some((prefix.len() + 16, API_KEY));
        }
    }
    for kind in ['b', 'a', 'p', 'r', 's'] {
        let prefix = format!("xox{kind}-");
        if let Some(len) = body(&prefix, 10, |c| c.is_ascii_alphanumeric() || c == '-') {
            return Some((len, API_KEY));
        }
    }
    jwt_len(rest).map(|len| (len, JWT))
}

fn jwt_len(rest: &str) -> Option<usize> {
    if !rest.starts_with("eyJ") {
        return None;
    }
    let segment = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == '-';
    let mut at = 0;
    for index in 0..3 {
        let len = token_len(&rest[at..], segment);
        if len < 8 {
            return None;
        }
        at += len;
        if index < 2 {
            rest[at..].strip_prefix('.')?;
            at += 1;
        }
    }
    Some(at)
}

fn redact_tokens(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut prev: Option<char> = None;
    let mut i = 0;
    while i < text.len() {
        let rest = &text[i..];
        let at_boundary = prev.is_none_or(|c| !is_token_char(c));
        if at_boundary {
            if let Some((len, label)) = secret_at(rest) {
                if !rest[len..].starts_with(|c: char| c.is_ascii_alphanumeric()) {
                    out.push_str(label);
                    prev = rest[..len].chars().last();
                    i += len;
                    continue;
                }
            }
        }
        let c = rest.chars().next().unwrap_or_default();
        out.push(c);
        prev = Some(c);
        i += c.len_utf8();
    }
    out
}

fn luhn_valid(digits: &[u8]) -> bool {
    let sum: u32 = digits
        .iter()
        .rev()
        .enumerate()
        .map(|(i, &d)| {
            let d = u32::from(d);
            if i % 2 == 1 {
                let doubled = d * 2;
                if doubled > 9 { doubled - 9 } else { doubled }
            } else {
                d
            }
        })
        .sum();
    sum.is_multiple_of(10)
}

fn card_network_fits(digits: &[u8]) -> bool {
    let prefix = |n: usize| digits.iter().take(n).fold(0u32, |acc, &d| acc * 10 + u32::from(d));
    let len = digits.len();
    match digits.first() {
        Some(4) => matches!(len, 13 | 16 | 19),
        Some(2) => len == 16 && (2221..=2720).contains(&prefix(4)),
        Some(5) => (len == 16 && (51..=55).contains(&prefix(2))) || (16..=19).contains(&len),
        Some(3) => match prefix(2) {
            34 | 37 => len == 15,
            35 => (16..=19).contains(&len),
            36 | 38 | 30 => (14..=19).contains(&len),
            _ => false,
        },
        Some(6) => (16..=19).contains(&len),
        _ => false,
    }
}

fn redact_cards(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut copied = 0;
    let mut i = 0;
    while i < bytes.len() {
        let boundary = i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || matches!(bytes[i - 1], b'.' | b'_' | b'/' | b'-' | b':'));
        if !bytes[i].is_ascii_digit() || !boundary {
            i += 1;
            continue;
        }
        let mut digits = Vec::new();
        let mut end = i;
        while end < bytes.len() {
            if bytes[end].is_ascii_digit() {
                digits.push(bytes[end] - b'0');
                end += 1;
            } else if matches!(bytes[end], b' ' | b'-') && bytes.get(end + 1).is_some_and(u8::is_ascii_digit) {
                end += 1;
            } else {
                break;
            }
        }
        let clean_end = match bytes.get(end) {
            None => true,
            Some(b) if b.is_ascii_alphanumeric() || matches!(b, b'_' | b'/') => false,
            Some(b'.' | b':' | b',') => !bytes.get(end + 1).is_some_and(u8::is_ascii_digit),
            Some(_) => true,
        };
        let is_card = clean_end
            && (13..=19).contains(&digits.len())
            && card_network_fits(&digits)
            && luhn_valid(&digits);
        if is_card {
            out.push_str(&text[copied..i]);
            out.push_str(CARD);
            copied = end;
        }
        i = end.max(i + 1);
    }
    out.push_str(&text[copied..]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn api_keys_become_one_label() {
        let cases = [
            "sk-ant-api03-AbCdEf0123456789_abcdefGHIJKL-xyz",
            "sk-proj-9f8e7d6c5b4a39281706aBcDeF",
            "ghp_0123456789abcdefABCDEF0123456789wxyz",
            "github_pat_11ABCDEFG0123456789_abcdefghijklmnopqrstuv",
            "AKIAIOSFODNN7EXAMPLE",
            "ASIAY34FZKBOKMUTVV7A",
            "xoxb-1234567890-abcdefghijkl",
            "xoxp-0000-1111-2222-aaaa",
        ];
        for secret in cases {
            let text = format!("key: {secret} end");
            assert_eq!(redact(&text), format!("key: {API_KEY} end"), "{secret}");
        }
    }

    #[test]
    fn jwt_and_pem_blocks() {
        let jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U";
        assert_eq!(redact(&format!("Bearer {jwt}")), format!("Bearer {JWT}"));
        let pem = "a\n-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA\nabc\n-----END RSA PRIVATE KEY-----\nb";
        assert_eq!(redact(pem), format!("a\n{PEM}\nb"));
        let cut = "x -----BEGIN OPENSSH PRIVATE KEY-----\nb3BlbnNzaC1rZXktdjEAAAAA";
        assert_eq!(redact(cut), format!("x {PEM}"));
        let public = "-----BEGIN PUBLIC KEY-----\nMFkwEwYH\n-----END PUBLIC KEY-----";
        assert_eq!(redact(public), public);
    }

    #[test]
    fn luhn_valid_cards_only() {
        for card in ["4111 1111 1111 1111", "4111-1111-1111-1111", "5555555555554444", "378282246310005", "6011111111111117", "2223003122003222"] {
            assert_eq!(redact(&format!("Карта {card}.")), format!("Карта {CARD}."), "{card}");
        }
        for kept in [
            "4111 1111 1111 1112",
            "1734441234567",
            "2026-12-17 14:03:22",
            "+7 916 123-45-67",
            "id=9781234567897",
            "order 1234567890123456789012",
            "v1.4111111111111111",
        ] {
            assert_eq!(redact(kept), kept, "{kept}");
        }
    }

    #[test]
    fn ordinary_ui_text_and_urls_stay() {
        for kept in [
            "Напиши в поле ввода Gemini текст «что делать дальше»",
            "Open https://github.com/ArtemKudriaC/Chief/pull/12 and the task-runner",
            "sk-learn-pipeline-tutorial-for-beginners",
            "ghost_town eyJustice desk-sk-x",
            "ui_act completed 3/3 step(s) in Telegram (812ms)",
        ] {
            assert_eq!(redact(kept), kept, "{kept}");
        }
    }

    #[test]
    fn message_walk_skips_image_data_and_keeps_shape() {
        let mut messages = vec![json!({
            "role": "user",
            "content": [
                {"type": "text", "text": "token AKIAIOSFODNN7EXAMPLE"},
                {"type": "image", "source": {"type": "base64", "data": "AKIAIOSFODNN7EXAMPLE"}},
                {"type": "tool_result", "tool_use_id": "t1", "content": "card 4111111111111111"},
                {"type": "tool_result", "tool_use_id": "t2", "content": [{"type": "text", "text": "ghp_0123456789abcdefABCDEF0123456789wxyz"}]}
            ]
        })];
        redact_message_text(&mut messages);
        let content = &messages[0]["content"];
        assert_eq!(content[0]["text"], format!("token {API_KEY}"));
        assert_eq!(content[1]["source"]["data"], "AKIAIOSFODNN7EXAMPLE");
        assert_eq!(content[2]["content"], format!("card {CARD}"));
        assert_eq!(content[3]["content"][0]["text"], API_KEY);
        assert_eq!(content[2]["tool_use_id"], "t1");
    }
}
