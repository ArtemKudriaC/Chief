//! Incremental sentence splitter for streaming Anthropic deltas on voice turns.
//! Splits on sentence boundaries (`.`, `!`, `?`, `…`, `—`, `\n`) while safely ignoring
//! abbreviations, decimals/versions, URLs, and fenced code blocks, and stripping Markdown.

use super::tts::speech_text;

const SHORT_REPLY_CHARS: usize = 160;
const ABBREVIATIONS: &[&str] = &[
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "e.g", "i.e", "fig", "no",
    "т.е", "т.д", "т.п", "г", "гг", "ул", "д", "кв", "руб", "тыс", "млн", "млрд", "см", "стр",
    "др", "пр",
];

/// Incrementally turns streaming Markdown/text deltas into clean, speakable sentences.
#[derive(Default)]
pub struct IncrementalSentenceSplitter {
    buf: String,
    in_code_fence: bool,
    in_sources_footer: bool,
    emitted_any: bool,
}

impl IncrementalSentenceSplitter {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feeds the next streaming text delta and invokes `sink` for every complete speakable sentence.
    pub fn push(&mut self, delta: &str, mut sink: impl FnMut(String)) {
        if self.in_sources_footer || delta.is_empty() {
            return;
        }
        self.buf.push_str(delta);
        self.drain_ready(&mut sink);
    }

    /// Flushes any trailing partial sentence when the assistant stream finishes.
    pub fn flush(&mut self, mut sink: impl FnMut(String)) {
        if self.in_sources_footer {
            self.buf.clear();
            return;
        }
        if !self.in_code_fence {
            let tail = std::mem::take(&mut self.buf);
            if let Some(clean) = clean_speakable(&tail) {
                self.emitted_any = true;
                sink(clean);
            }
        } else {
            self.buf.clear();
        }
    }

    pub fn reset(&mut self) {
        self.buf.clear();
        self.in_code_fence = false;
        self.in_sources_footer = false;
        self.emitted_any = false;
    }

    fn drain_ready(&mut self, sink: &mut impl FnMut(String)) {
        loop {
            // Handle fenced code blocks ```...``` cleanly across delta boundaries.
            if self.in_code_fence {
                if let Some(pos) = self.buf.find("```") {
                    self.buf.drain(..pos + 3);
                    self.in_code_fence = false;
                    continue;
                }
                // Keep last 2 bytes in case a closing ``` spans chunks.
                if self.buf.len() > 2 {
                    let keep = self.buf.len() - 2;
                    let mut cut = keep;
                    while cut > 0 && !self.buf.is_char_boundary(cut) {
                        cut -= 1;
                    }
                    self.buf.drain(..cut);
                }
                return;
            }

            if let Some(fence_pos) = self.buf.find("```") {
                let before = self.buf[..fence_pos].to_owned();
                self.buf.drain(..fence_pos + 3);
                self.in_code_fence = true;
                if let Some(clean) = clean_speakable(&before) {
                    sink(clean);
                }
                continue;
            }

            // Stop speaking once a Sources / Источники footer begins.
            for marker in [
                "\n\nSources\n",
                "\nSources\n",
                "\n\n**Sources**\n",
                "\n\nИсточники\n",
                "\nИсточники\n",
            ] {
                if let Some(pos) = self.buf.find(marker) {
                    let head = self.buf[..pos].to_owned();
                    self.buf.clear();
                    self.in_sources_footer = true;
                    if let Some(clean) = clean_speakable(&head) {
                        sink(clean);
                    }
                    return;
                }
            }

            if !self.emitted_any && self.buf.chars().count() <= SHORT_REPLY_CHARS {
                return;
            }
            let Some(split_end) = find_sentence_boundary(&self.buf) else {
                return;
            };
            let segment = self.buf[..split_end].to_owned();
            self.buf.drain(..split_end);
            if let Some(clean) = clean_speakable(&segment) {
                self.emitted_any = true;
                sink(clean);
            }
        }
    }
}

fn clean_speakable(raw: &str) -> Option<String> {
    let cleaned = speech_text(raw);
    let trimmed = cleaned.trim();
    if trimmed.chars().any(char::is_alphanumeric) {
        Some(trimmed.to_owned())
    } else {
        None
    }
}

fn find_sentence_boundary(text: &str) -> Option<usize> {
    let mut iter = text.char_indices().peekable();
    while let Some((idx, ch)) = iter.next() {
        let next_idx = idx + ch.len_utf8();
        if ch == '\n' {
            // Avoid splitting a Markdown header or tiny blank line prematurely; wait if only whitespace before.
            let prefix = text[..idx].trim();
            if prefix.is_empty() {
                continue;
            }
            // Don't flush a lone "Sources" header before checking if `\nhttp` follows.
            if matches!(prefix, "Sources" | "**Sources**" | "Источники" | "Источники:") {
                continue;
            }
            return Some(next_idx);
        }

        if matches!(ch, '!' | '?' | '…') {
            if let Some(&(_, next_ch)) = iter.peek() {
                if next_ch.is_whitespace() || matches!(next_ch, '"' | '”' | '»' | ')' | ']') {
                    let mut end = next_idx;
                    if !next_ch.is_whitespace() {
                        end += next_ch.len_utf8();
                        // Require whitespace after closing quote/paren so we know the token ended.
                        if !text[end..].starts_with(char::is_whitespace) {
                            continue;
                        }
                    }
                    return Some(end);
                }
            }
            continue;
        }

        if ch == '—' {
            // Split on em-dash only when preceded by enough words (>= 40 chars) and followed by whitespace,
            // so long single-sentence clauses start speaking early without chopping tiny appositives.
            if text[..idx].chars().count() >= 40
                && iter.peek().is_some_and(|&(_, next_ch)| next_ch.is_whitespace())
            {
                return Some(next_idx);
            }
            continue;
        }

        if ch == '.' {
            let Some(&(_, next_ch)) = iter.peek() else {
                // Period at end of current buffer: wait for next delta or flush() so decimals/URLs don't split!
                continue;
            };
            // Must be followed by whitespace (or closing quote + whitespace).
            let end = if next_ch.is_whitespace() {
                next_idx
            } else if matches!(next_ch, '"' | '”' | '»' | ')' | ']') {
                let after_quote = next_idx + next_ch.len_utf8();
                if text[after_quote..].starts_with(char::is_whitespace) {
                    after_quote
                } else {
                    continue;
                }
            } else {
                // Followed by digit/letter/slash (decimal `2.1`, URL `yandex.ru`, ellipsis `...`) -> NOT a boundary.
                continue;
            };

            if is_non_boundary_dot(text, idx) {
                continue;
            }
            return Some(end);
        }
    }
    None
}

fn is_non_boundary_dot(text: &str, dot_idx: usize) -> bool {
    let before = &text[..dot_idx];
    // Extract the contiguous non-whitespace token right before the dot.
    let token = before
        .rsplit(|c: char| c.is_whitespace() || matches!(c, '(' | '[' | '"' | '«' | '“'))
        .next()
        .unwrap_or("");
    if token.is_empty() {
        return true;
    }
    let lower = token.to_lowercase();
    // Skip URLs or domain-like tokens (`https://example.com`, `t.me/s/foo`, `v1.2`)
    if lower.starts_with("http://")
        || lower.starts_with("https://")
        || lower.starts_with("www.")
        || lower.contains("://")
        || lower.contains('/')
    {
        return true;
    }
    // Skip numbered list markers like `1.` or `2.` at the start of a line.
    if token.chars().all(|c| c.is_ascii_digit()) {
        let line_start = before.rfind('\n').map(|p| p + 1).unwrap_or(0);
        if before[line_start..].trim() == token {
            return true;
        }
    }
    // Skip known English & Russian abbreviations (`Dr.`, `e.g.`, `т.е.`, `ул.`, `г.`)
    if ABBREVIATIONS.contains(&lower.as_str()) {
        return true;
    }
    // Single-letter initial like `A.` or `И.`
    if token.chars().count() == 1 && token.chars().all(char::is_alphabetic) {
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_streaming_ru_en_sentences_while_ignoring_decimals_abbrevs_and_urls() {
        let mut splitter = IncrementalSentenceSplitter::new();
        let mut out = Vec::new();

        for chunk in [
            "Версия **2.",
            "1** готова, см. https://example.",
            "com/docs и Dr. Smith сказал ",
            "ок! Следующий шаг — открыть `Cargo.toml`? ",
            "Это длинное продолжение ответа, чтобы общий текст превысил сто шестьдесят символов и предложения снова делились на части. ",
            "Да, т.е. прямо сейчас.",
        ] {
            splitter.push(chunk, |s| out.push(s));
        }
        splitter.flush(|s| out.push(s));

        assert_eq!(out.len(), 4, "got sentences: {out:?}");
        assert!(out[0].contains("2.1") && out[0].contains("Dr. Smith"));
        assert!(!out[0].contains("https://"));
        assert!(!out[0].contains("**"));
        assert_eq!(out[1], "Следующий шаг открыть Cargo.toml?");
        assert!(out[2].starts_with("Это длинное продолжение"));
        assert_eq!(out[3], "Да, т.е. прямо сейчас.");
    }

    #[test]
    fn strips_fenced_code_blocks_and_sources_footer() {
        let mut splitter = IncrementalSentenceSplitter::new();
        let mut out = Vec::new();

        let chunks = [
            "Вот команда для запуска.\n```bash\ncargo ",
            "test --all\n```\nГотово!\n\nSources\nhttps://example.com\n",
        ];
        for c in chunks {
            splitter.push(c, |s| out.push(s));
        }
        splitter.flush(|s| out.push(s));

        assert_eq!(out, vec!["Вот команда для запуска.", "Готово!"]);
    }

    #[test]
    fn short_replies_stay_whole_instead_of_splitting_into_micro_chunks() {
        let mut splitter = IncrementalSentenceSplitter::new();
        let mut out = Vec::new();
        splitter.push("Привет!", |s| out.push(s));
        splitter.push(" Чем могу помочь?", |s| out.push(s));
        assert!(out.is_empty(), "short reply must not split before stream end");
        splitter.flush(|s| out.push(s));
        assert_eq!(out, vec!["Привет! Чем могу помочь?"]);

        splitter.reset();
        out.clear();
        splitter.push("Готово. Открыл Dia.", |s| out.push(s));
        splitter.flush(|s| out.push(s));
        assert_eq!(out.len(), 1, "short multi-sentence reply must stay one chunk");
    }
}
