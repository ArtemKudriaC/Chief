use std::collections::HashSet;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

use base64::{engine::general_purpose::STANDARD, Engine as _};
use serde_json::{json, Value};

pub(crate) const MAX_LONG_ROUNDS: usize = 80;
const TURN_TIMEOUT: Duration = Duration::from_secs(350);
pub(crate) const LONG_TURN_TIMEOUT: Duration = Duration::from_secs(720);
const TIME_KEPT_FOR_LAST_ROUND: Duration = Duration::from_secs(30);
const TIME_KEPT_FOR_WRAP_UP: Duration = Duration::from_secs(90);
const IDLE_ROUNDS_BEFORE_HINT: usize = 5;
const IDLE_ROUNDS_AFTER_HINT: usize = 3;
const COST_SHARE_BEFORE_WRAP_UP: f64 = 0.8;
pub(crate) const DROPPED_ROUNDS_PREFIX: &str = "[Earlier rounds of this task]";

pub(crate) const LONG_TASK_STARTED: &str = "Long task mode is on: more rounds, a spending limit for the task. Save every item with save_text_file (append: true) right after you read it, while its screenshot is current, then go to the next one. Do not collect items in memory: old screenshots are dropped. Each save reports what the file holds. If the user named no folder, create the file in ~/Desktop as .txt or .md. In a browser, open_url and capture_screen also return the text of the page with its links. Read items from that text, open the link of an item when its text is missing or cut, scroll and capture again for more, and save all the items you can read with one save_text_file call. Without the user, saved text can only be added to, never replaced or reordered: when the items have an order and their text is on the page, scroll until the list stops growing first, then save them once in ascending order, each item once, with doubts in a note at the end. Before you finish, check for gaps in numbered or dated items and look for the missing ones. The user may be away: use scroll, click, open_url and capture_screen, which need no approval; scripts and most shortcuts (zoom too) wait for the user.";
pub(crate) const LONG_UNSAVED_NUDGE: &str = "The user asked for a file and nothing is written yet. Save what you have read with save_text_file now, or continue collecting. If nothing can be collected, say plainly what blocks it. Never write invented or placeholder items.";
pub(crate) const LONG_CUT_NUDGE: &str = "Your last reply was cut at the output limit and was not executed. Repeat it in smaller parts: one item per save_text_file call with append: true.";
const STALL_NUDGE: &str = "[Nothing new for several rounds: the screen repeats and nothing was saved. Change the approach now: another control, open_url, scrolling elsewhere, or the next item. If the task is finished or blocked, save what you have and say so.]";
const WRAP_UP_NOTICE: &str = "[This task is close to its limit. Save everything you have read and not saved yet with save_text_file (append: true) now, then finish with a short summary of what was collected and what is missing.]";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StopReason {
    CostCap,
    StallGuard,
    RoundLimit,
    TimeLimit,
    ContextLimit,
    User,
    Error,
}

impl StopReason {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::CostCap => "cost_cap",
            Self::StallGuard => "stall_guard",
            Self::RoundLimit => "round_limit",
            Self::TimeLimit => "time_limit",
            Self::ContextLimit => "context_limit",
            Self::User => "user_stop",
            Self::Error => "error",
        }
    }

    fn text(self, russian: bool) -> &'static str {
        match (self, russian) {
            (Self::CostCap, true) => "дошёл до лимита расходов на одну задачу",
            (Self::CostCap, false) => "reached the spending limit for one task",
            (Self::StallGuard, true) => "несколько шагов подряд ничего нового не появлялось",
            (Self::StallGuard, false) => "nothing new appeared for several steps in a row",
            (Self::RoundLimit, true) => "дошёл до лимита шагов",
            (Self::RoundLimit, false) => "reached the step limit",
            (Self::TimeLimit, true) => "вышло время на одну задачу",
            (Self::TimeLimit, false) => "ran out of time for one task",
            (Self::ContextLimit, true) => "задача не помещается в память модели",
            (Self::ContextLimit, false) => "the task no longer fits the model's memory",
            (Self::User, true) => "ты остановил задачу",
            (Self::User, false) => "you stopped the task",
            (Self::Error, true) => "случилась ошибка",
            (Self::Error, false) => "an error happened",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileSave {
    pub path: PathBuf,
    pub total_chars: usize,
    pub total_lines: usize,
    pub first_line_added: String,
}

#[derive(Default)]
struct State {
    active: bool,
    saves: Vec<FileSave>,
}

#[derive(Default)]
pub(crate) struct LongTurn(Mutex<State>);

impl LongTurn {
    fn state(&self) -> MutexGuard<'_, State> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(crate) fn activate(&self) {
        self.state().active = true;
    }

    pub(crate) fn is_active(&self) -> bool {
        self.state().active
    }

    pub(crate) fn note_save(&self, save: FileSave) {
        self.state().saves.push(save);
    }

    pub(crate) fn save_count(&self) -> usize {
        self.state().saves.len()
    }

    fn time_limit(&self) -> Duration {
        if self.is_active() { LONG_TURN_TIMEOUT } else { TURN_TIMEOUT }
    }

    pub(crate) async fn deadline(&self) {
        tokio::time::sleep(TURN_TIMEOUT).await;
        let limit_if_long_by_now = self.time_limit();
        tokio::time::sleep(limit_if_long_by_now - TURN_TIMEOUT).await;
    }

    fn files_with_save_counts(&self) -> Vec<(FileSave, usize)> {
        let mut files: Vec<(FileSave, usize)> = Vec::new();
        for save in &self.state().saves {
            match files.iter_mut().find(|(known, _)| known.path == save.path) {
                Some((known, count)) => {
                    *known = save.clone();
                    *count += 1;
                }
                None => files.push((save.clone(), 1)),
            }
        }
        files
    }

    pub(crate) fn report(&self, reason: StopReason, russian: bool) -> String {
        let why = reason.text(russian);
        let files: Vec<String> = self
            .files_with_save_counts()
            .iter()
            .map(|(save, count)| {
                let (path, chars, lines) = (save.path.display(), save.total_chars, save.total_lines);
                if russian {
                    format!("{path} (записей за задачу: {count}, в файле символов: {chars}, строк: {lines})")
                } else {
                    format!("{path} (saves in this task: {count}, characters in the file: {chars}, lines: {lines})")
                }
            })
            .collect();
        match (russian, files.is_empty()) {
            (true, true) => format!("Остановился: {why}. В файл ничего не записано."),
            (true, false) => format!("Остановился: {why}. Собранное сохранено: {}.", files.join("; ")),
            (false, true) => format!("Stopped: {why}. Nothing was written to a file."),
            (false, false) => format!("Stopped: {why}. What was collected is saved: {}.", files.join("; ")),
        }
    }

    fn saved_titles(&self) -> String {
        const MAX_CHARS: usize = 2000;
        let titles: Vec<String> =
            self.state().saves.iter().map(|save| save.first_line_added.clone()).collect();
        let mut kept = Vec::new();
        let mut used = 0;
        for title in titles.iter().rev() {
            used += title.chars().count() + 3;
            if used > MAX_CHARS {
                kept.push(format!("{} earlier ones", titles.len() - kept.len()));
                break;
            }
            kept.push(title.clone());
        }
        kept.reverse();
        kept.join(" | ")
    }

    pub(crate) fn compact_history(&self, prompt: &str, reply: &str) -> Vec<Value> {
        let files: Vec<String> = self
            .files_with_save_counts()
            .iter()
            .map(|(save, _)| save.path.display().to_string())
            .collect();
        let saved = match files.as_slice() {
            [] => "Nothing was saved to a file".to_owned(),
            files => format!("Saved to {}: {}", files.join(", "), self.saved_titles()),
        };
        let summary = format!("{}\n[Long task over outside content, [Screen context]. {saved}]", reply.trim());
        vec![
            json!({"role": "user", "content": prompt}),
            json!({"role": "assistant", "content": [{"type": "text", "text": summary}]}),
        ]
    }

    pub(crate) fn drop_old_rounds(&self, messages: &mut Vec<Value>, turn_start: usize) -> bool {
        const ROUNDS_WITH_THE_CURRENT_SCREEN: usize = 2;
        let first = turn_start + 1;
        let round_starts: Vec<usize> = (first + 1..messages.len())
            .filter(|&at| messages[at]["role"] == "assistant" && messages[at - 1]["role"] == "user")
            .collect();
        let droppable = (round_starts.len() + 1).saturating_sub(ROUNDS_WITH_THE_CURRENT_SCREEN);
        let drop = (round_starts.len() + 1).div_ceil(2).min(droppable);
        if drop == 0 {
            return false;
        }
        messages.drain(first..round_starts[drop - 1]);
        let note = format!(
            "{DROPPED_ROUNDS_PREFIX} were dropped to save space. Already saved, do not collect again: {}",
            if self.save_count() == 0 { "nothing yet".into() } else { self.saved_titles() }
        );
        let user = &mut messages[turn_start];
        if let Some(text) = user["content"].as_str() {
            user["content"] = json!([{"type": "text", "text": text}]);
        }
        if let Some(blocks) = user["content"].as_array_mut() {
            blocks.retain(|b| !b["text"].as_str().is_some_and(|t| t.starts_with(DROPPED_ROUNDS_PREFIX)));
            blocks.push(json!({"type": "text", "text": note}));
        }
        true
    }
}

#[derive(Debug, PartialEq)]
pub(crate) enum AfterRound {
    Continue,
    TellModel(&'static str),
    Stop(StopReason),
}

pub(crate) struct LongLimits {
    max_cost_usd: f64,
    spent_usd: f64,
    last_round_usd: f64,
    wrap_up_told: bool,
    stall: StallGuard,
}

impl LongLimits {
    pub(crate) fn new(max_cost_usd: f64) -> Self {
        Self {
            max_cost_usd,
            spent_usd: 0.0,
            last_round_usd: 0.0,
            wrap_up_told: false,
            stall: StallGuard::default(),
        }
    }

    pub(crate) fn add_cost(&mut self, usd: f64) {
        self.spent_usd += usd;
        self.last_round_usd = usd;
    }

    pub(crate) fn next_round_would_pass_cost_cap(&self) -> bool {
        self.spent_usd + self.last_round_usd > self.max_cost_usd
    }

    pub(crate) fn after_round(
        &mut self,
        round: RoundSigns<'_>,
        rounds_left: usize,
        elapsed: Duration,
    ) -> AfterRound {
        let stalled = self.stall.observe(round);
        if self.next_round_would_pass_cost_cap() {
            return AfterRound::Stop(StopReason::CostCap);
        }
        if matches!(stalled, AfterRound::Stop(_)) {
            return stalled;
        }
        if rounds_left == 0 {
            return AfterRound::Stop(StopReason::RoundLimit);
        }
        if elapsed + TIME_KEPT_FOR_LAST_ROUND >= LONG_TURN_TIMEOUT {
            return AfterRound::Stop(StopReason::TimeLimit);
        }
        let near_a_limit = self.spent_usd >= self.max_cost_usd * COST_SHARE_BEFORE_WRAP_UP
            || rounds_left <= 3
            || elapsed + TIME_KEPT_FOR_WRAP_UP >= LONG_TURN_TIMEOUT;
        if near_a_limit && !self.wrap_up_told {
            self.wrap_up_told = true;
            return AfterRound::TellModel(WRAP_UP_NOTICE);
        }
        stalled
    }
}

#[derive(Default)]
pub(crate) struct RoundSigns<'a> {
    pub(crate) saved: Vec<&'a str>,
    pub(crate) result_texts: Vec<&'a str>,
    pub(crate) window_luma_grid: Option<Vec<u8>>,
}

pub(crate) fn texts_of_successful_results(results: &[Value]) -> Vec<&str> {
    results
        .iter()
        .filter(|block| block["type"] == "tool_result" && block["is_error"] != true)
        .flat_map(|block| match &block["content"] {
            Value::Array(parts) => parts.iter().filter_map(|part| part["text"].as_str()).collect(),
            Value::String(text) => vec![text.as_str()],
            _ => Vec::new(),
        })
        .collect()
}

/// The last picture the model gets this round, whichever tool took it, as 32x32 average brightness.
pub(crate) fn last_picture_grid(results: &[Value]) -> Option<Vec<u8>> {
    let data = results
        .iter()
        .filter_map(|block| block["content"].as_array())
        .flatten()
        .filter(|part| part["type"] == "image")
        .filter_map(|part| part["source"]["data"].as_str())
        .next_back()?;
    let picture = image::load_from_memory(&STANDARD.decode(data).ok()?).ok()?;
    Some(picture.thumbnail_exact(32, 32).to_luma8().into_raw())
}

// ponytail: a playing video always looks new; the spending limit ends such a turn.
#[derive(Default)]
struct StallGuard {
    lines_seen_this_turn: HashSet<u64>,
    grids_seen_this_turn: Vec<Vec<u8>>,
    saves_seen_this_turn: HashSet<u64>,
    idle_rounds: usize,
    hint_given: bool,
}

impl StallGuard {
    const MORE_NEW_LINES_THAN_A_CLOCK: usize = 3;
    const MORE_CHANGE_THAN_A_CARET: f64 = 0.05;

    fn observe(&mut self, round: RoundSigns<'_>) -> AfterRound {
        let mut progress = false;
        for text in &round.saved {
            progress |= self.saves_seen_this_turn.insert(hash(text.trim()));
        }
        let mut new_lines = 0;
        for line in round.result_texts.iter().flat_map(|text| text.lines()) {
            let without_ids_and_coordinates: String =
                line.chars().filter(|c| c.is_alphabetic()).collect();
            if without_ids_and_coordinates.chars().count() > 2
                && self.lines_seen_this_turn.insert(hash(&without_ids_and_coordinates))
            {
                new_lines += 1;
            }
        }
        progress |= new_lines >= Self::MORE_NEW_LINES_THAN_A_CLOCK;
        if let Some(grid) = round.window_luma_grid {
            let new_picture = self.grids_seen_this_turn.iter().all(|seen| {
                crate::tools::sequence::grid_changed_fraction_32x32(seen, &grid)
                    >= Self::MORE_CHANGE_THAN_A_CARET
            });
            if new_picture {
                self.grids_seen_this_turn.push(grid);
                progress = true;
            }
        }
        if progress {
            self.idle_rounds = 0;
            return AfterRound::Continue;
        }
        self.idle_rounds += 1;
        if self.idle_rounds < IDLE_ROUNDS_BEFORE_HINT {
            AfterRound::Continue
        } else if self.hint_given {
            AfterRound::Stop(StopReason::StallGuard)
        } else {
            self.hint_given = true;
            self.idle_rounds = IDLE_ROUNDS_BEFORE_HINT - IDLE_ROUNDS_AFTER_HINT;
            AfterRound::TellModel(STALL_NUDGE)
        }
    }
}

fn hash(text: &str) -> u64 {
    let mut hasher = DefaultHasher::new();
    text.hash(&mut hasher);
    hasher.finish()
}

fn words(text: &str) -> Vec<String> {
    text.to_lowercase()
        .replace('ё', "е")
        .replace(['’', '‘', 'ʼ'], "'")
        .split(|ch: char| !ch.is_alphanumeric() && ch != '\'')
        .filter(|word| !word.is_empty())
        .map(str::to_owned)
        .collect()
}

fn negated(words: &[String], at: usize) -> bool {
    words[at.saturating_sub(2)..at].iter().any(|word| {
        matches!(word.as_str(), "не" | "без" | "not" | "don't" | "dont" | "never" | "without")
    })
}

fn is_collect_verb(word: &str) -> bool {
    ["собер", "собра", "собир", "выпиш", "выписа", "извлек", "извлеч"].iter().any(|stem| word.starts_with(stem))
        || matches!(
            word,
            "collect" | "collecting" | "gather" | "gathering" | "extract" | "extracting" | "compile" | "scrape"
        )
}

fn is_write_verb(word: &str) -> bool {
    ["сохран", "запиш", "записа", "записыв", "выгруз", "экспорт", "пиши", "напиш", "сложи", "дополн", "внеси", "занеси"]
        .iter()
        .any(|stem| word.starts_with(stem))
        || matches!(word, "save" | "write" | "export" | "put" | "store" | "append" | "saving" | "writing")
}

fn is_file_noun(word: &str) -> bool {
    matches!(
        word,
        "файл" | "файлик" | "документ" | "док" | "file" | "document" | "doc" | "txt" | "md" | "markdown" | "csv" | "json"
    )
}

fn may_stand_before_file_noun(word: &str) -> bool {
    is_file_noun(word)
        || ["ый", "ий", "ой"].iter().any(|end| word.ends_with(end))
        || matches!(
            word,
            "один" | "этот" | "тот" | "a" | "an" | "the" | "my" | "one" | "single" | "new" | "plain"
                | "separate" | "text" | "simple" | "local" | "word" | "this" | "that"
        )
}

pub(crate) fn names_output_file(prompt: &str) -> bool {
    let words = words(prompt);
    let wanted = words.iter().enumerate().any(|(at, word)| {
        (is_collect_verb(word) || is_write_verb(word)) && !negated(&words, at)
    });
    let refused = words.iter().enumerate().any(|(at, word)| is_write_verb(word) && negated(&words, at));
    wanted
        && !refused
        && words.iter().enumerate().any(|(at, word)| {
            matches!(word.as_str(), "в" | "во" | "to" | "into" | "in" | "as")
                && words[at + 1..]
                    .iter()
                    .take(5)
                    .take_while(|word| may_stand_before_file_noun(word))
                    .any(|word| is_file_noun(word))
        })
}

pub(crate) fn refuses_something(text: &str) -> bool {
    words(text).iter().any(|word| {
        matches!(
            word.as_str(),
            "не" | "нет" | "нельзя" | "без" | "ни" | "вместо" | "хватит" | "стоп" | "no" | "not" | "never" | "without"
                | "dont" | "cannot" | "nothing" | "instead" | "skip" | "avoid" | "stop"
        ) || word.ends_with("n't")
    })
}

pub(crate) fn asks_to_save_to_a_file(prompt: &str) -> bool {
    let words = words(prompt);
    let is_a_question = prompt.contains('?')
        || words.first().is_some_and(|word| matches!(word.as_str(), "как" | "how" | "why" | "почему" | "зачем"));
    if is_a_question || refuses_something(prompt) {
        return false;
    }
    let does_something_else = |word: &String| {
        ["зайди", "зайти", "перейд", "откро", "посмотр", "загляни", "нажми", "вернис", "встав"]
            .iter()
            .any(|stem| word.starts_with(stem))
            || matches!(word.as_str(), "что" | "that" | "go" | "open" | "look" | "navigate" | "click" | "switch" | "type" | "paste")
    };
    let asks_from = |start: usize, target: usize| {
        (is_collect_verb(&words[start]) || is_write_verb(&words[start]))
            && !words[start..target].iter().any(does_something_else)
    };
    words.iter().enumerate().any(|(at, word)| {
        matches!(word.as_str(), "в" | "to" | "into" | "as")
            && words[at + 1..]
                .iter()
                .take(5)
                .take_while(|word| {
                    may_stand_before_file_noun(word) && !matches!(word.as_str(), "этот" | "тот" | "this" | "that")
                })
                .any(|word| matches!(word.as_str(), "файл" | "файлик" | "file"))
            && (0..at).any(|start| asks_from(start, at))
    })
}

fn names_a_series_of_items(words: &[String]) -> bool {
    const ITEM_STEMS: &[&str] = &[
        "пост", "карточ", "слайд", "страниц", "сообщен", "видео", "рилс", "сторис", "запис", "товар", "стат",
        "отзыв", "коммент", "результат", "элемент", "вариант", "объявлен", "ваканс", "post", "card", "slide",
        "page", "message", "video", "reel", "stor", "item", "product", "article", "review", "comment", "result",
        "listing",
    ];
    words.iter().enumerate().any(|(at, word)| {
        (matches!(word.as_str(), "все" | "всех" | "all" | "every" | "each") || word.starts_with("кажд"))
            && words[at + 1..].iter().take(3).any(|next| ITEM_STEMS.iter().any(|item| next.starts_with(item)))
    })
}

pub(crate) fn is_long_collection(prompt: &str, saves_to_file: bool, click_loop: bool) -> bool {
    let words = words(prompt);
    let collects = words.iter().enumerate().any(|(at, word)| is_collect_verb(word) && !negated(&words, at));
    collects && (saves_to_file || (!click_loop && names_a_series_of_items(&words)))
}

pub(crate) fn reads_chat_history(prompt: &str) -> bool {
    words(prompt).iter().any(|word| {
        ["чат", "канал", "переписк", "сообщени", "телеграм", "chat", "channel", "message", "telegram", "slack", "whatsapp"]
            .iter()
            .any(|stem| word.starts_with(stem))
    })
}

pub(crate) fn is_continue_request(prompt: &str) -> bool {
    let words = words(prompt);
    words.len() <= 4
        && words.iter().enumerate().any(|(at, word)| {
            (word.starts_with("продолж") || matches!(word.as_str(), "continue" | "resume")) && !negated(&words, at)
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn save(path: &str, title: &str, total_chars: usize) -> FileSave {
        FileSave { path: path.into(), total_chars, total_lines: 3, first_line_added: title.into() }
    }

    fn same_screen() -> RoundSigns<'static> {
        RoundSigns {
            result_texts: vec!["#1 button \"Next\" (10,20)"],
            window_luma_grid: Some(vec![90; 1024]),
            ..Default::default()
        }
    }

    fn is_long(prompt: &str) -> bool {
        is_long_collection(prompt, names_output_file(prompt), false)
    }

    #[test]
    fn a_file_target_is_found_with_adjectives_and_cases_but_not_in_other_wording() {
        for prompt in [
            "собери рецепты в текстовый файл",
            "Собери цены в md-файл",
            "собери всё в md/txt файл",
            "Выпиши даты в новый документ",
            "Сохрани это в отдельный текстовый документ",
            "collect the prices into a plain text file",
            "Extract the dates into a new markdown document",
            "Save the list as a csv",
        ] {
            assert!(names_output_file(prompt), "{prompt}");
        }
        for prompt in [
            "Открой в браузере документ",
            "Собери в браузере документ",
            "Собери вещи",
            "Не сохраняй в текстовый файл, просто расскажи",
            "Собери данные, но не записывай в текстовый файл",
            "Collect the names but don't save to a text file",
            "Go to the file menu",
            "Что написано в этом файле?",
        ] {
            assert!(!names_output_file(prompt), "{prompt}");
        }
    }

    #[test]
    fn only_an_explicit_request_for_a_file_lets_one_be_created_without_a_card() {
        for prompt in [
            "В инстаграме найти rusty roaster и собери рецепты как заваривать кофе в текстовый файл по их адвент календарю",
            "Сохрани это в отдельный текстовый файл",
            "Выпиши цены в md-файл",
            "Extract the prices of every product into a file",
            "Save the list to a new text file",
        ] {
            assert!(asks_to_save_to_a_file(prompt), "{prompt}");
        }
        for prompt in [
            "Extract the dates in this document",
            "Extract the dates in this file",
            "Напиши привет в документ",
            "Write the answer in json",
            "Write the answer as json",
            "Collect the names, no need to save to a file",
            "Собери цены, не нужно ничего сохранять в файл",
            "Собери цены, но в файл не сохраняй",
            "Collect the names but don't save to a text file",
            "Как сохранить рецепт в файл",
            "Can you save this to a file?",
            "Перейди в файл и собери даты",
            "Собери вещи и зайди в файл",
            "Copy the text and paste it into the file",
            "Put my name into this file",
            "Collect the prices, skip saving to a file",
            "Instead of saving to a file, just tell me the prices",
            "Собери цены, вместо сохранения в файл просто расскажи",
            "Напиши Ивану, что я добавил правки в файл",
            "Собери рецепты",
        ] {
            assert!(!asks_to_save_to_a_file(prompt), "{prompt}");
        }
    }

    #[test]
    fn long_collections_are_recognized_and_short_commands_are_not() {
        for prompt in [
            "В инстаграме найти rusty roaster и собери рецепты как заваривать кофе в текстовый файл по их адвент календарю",
            "Find the account and collect the recipes from their calendar into a text file",
            "Extract the prices of every product into a file",
            "Пролистай ленту и собери каждый пост",
            "Gather all reviews of this place",
        ] {
            assert!(is_long(prompt), "{prompt}");
        }
        for prompt in [
            "Напиши привет в Telegram",
            "Напиши привет",
            "Нажимай кнопку КЛИК каждый раз, когда она появляется, пока не остановится таймер",
            "Нажимай кнопки от 1 до 6 по порядку, пока не остановится таймер",
            "Запиши купить молоко в файл ~/Desktop/todo.txt",
            "Не собирай все посты",
            "Собери мысли",
            "Type hello into the document",
        ] {
            assert!(!is_long(prompt), "{prompt}");
        }
        let click_and_report = "Нажимай «Далее», пока не дойдёшь до конца, и выпиши код с каждой страницы";
        assert!(!is_long_collection(click_and_report, false, true), "a click loop stays a click loop");
    }

    #[test]
    fn continue_is_short_and_not_negated() {
        for prompt in ["продолжай", "Продолжи, пожалуйста", "continue", "давай продолжай"] {
            assert!(is_continue_request(prompt), "{prompt}");
        }
        for prompt in ["не продолжай", "продолжай нажимать кнопку пока не остановится", "стоп"] {
            assert!(!is_continue_request(prompt), "{prompt}");
        }
    }

    #[test]
    fn the_spending_limit_warns_once_and_stops_before_it_is_passed() {
        let mut limits = LongLimits::new(0.20);
        let mut seen = Vec::new();
        for n in 0..20u8 {
            limits.add_cost(0.02);
            let text = format!("alpha{0}\nbravo{0}\ncharlie{0}", char::from(b'a' + n));
            let round = RoundSigns { result_texts: vec![&text], ..Default::default() };
            let after = limits.after_round(round, 50, Duration::from_secs(5));
            let stop = matches!(after, AfterRound::Stop(_));
            seen.push(after);
            if stop {
                break;
            }
        }
        assert_eq!(seen.last(), Some(&AfterRound::Stop(StopReason::CostCap)));
        assert!(limits.spent_usd <= 0.20 + 1e-9, "{}", limits.spent_usd);
        assert_eq!(seen.iter().filter(|a| **a == AfterRound::TellModel(WRAP_UP_NOTICE)).count(), 1);
    }

    #[test]
    fn repeating_rounds_get_one_hint_and_then_end_the_turn() {
        let mut limits = LongLimits::new(100.0);
        let mut step = |round| limits.after_round(round, 50, Duration::from_secs(5));
        assert_eq!(step(same_screen()), AfterRound::Continue, "the first look at a screen is new");
        for _ in 0..IDLE_ROUNDS_BEFORE_HINT - 1 {
            assert_eq!(step(same_screen()), AfterRound::Continue);
        }
        assert_eq!(step(same_screen()), AfterRound::TellModel(STALL_NUDGE));
        for _ in 0..IDLE_ROUNDS_AFTER_HINT - 1 {
            assert_eq!(step(same_screen()), AfterRound::Continue);
        }
        assert_eq!(step(same_screen()), AfterRound::Stop(StopReason::StallGuard));
    }

    #[test]
    fn new_text_a_new_picture_or_a_new_save_is_progress_and_repeats_are_not() {
        let mut guard = StallGuard::default();
        guard.observe(same_screen());
        guard.idle_rounds = 3;
        guard.observe(RoundSigns { saved: vec!["Day 1: V60"], ..same_screen() });
        assert_eq!(guard.idle_rounds, 0);
        guard.observe(RoundSigns { saved: vec!["Day 1: V60"], ..same_screen() });
        assert_eq!(guard.idle_rounds, 1, "the same text saved again is a repeat");
        guard.observe(RoundSigns {
            result_texts: vec!["Water at once\nGrind coarse\nWait a minute"],
            ..Default::default()
        });
        assert_eq!(guard.idle_rounds, 0);
        guard.observe(RoundSigns { result_texts: vec!["#77 button \"Next\" (99,1)\n12:45"], ..Default::default() });
        assert_eq!(guard.idle_rounds, 1, "new ids and a clock are not news");
        guard.observe(RoundSigns { window_luma_grid: Some(vec![200; 1024]), ..Default::default() });
        assert_eq!(guard.idle_rounds, 0, "a carousel can change only the picture");
        guard.observe(same_screen());
        assert_eq!(guard.idle_rounds, 1, "back to a screen already seen");
        let failed = [json!({"type": "tool_result", "is_error": true, "content": "Failed"})];
        assert!(texts_of_successful_results(&failed).is_empty());
    }

    fn screenshot(size: (u32, u32), dark_rows: std::ops::Range<u32>) -> Value {
        let page = image::RgbImage::from_fn(size.0, size.1, |_, y| {
            let row = y * 100 / size.1;
            image::Rgb(if dark_rows.contains(&row) { [40; 3] } else { [240; 3] })
        });
        let mut jpeg = std::io::Cursor::new(Vec::new());
        page.write_to(&mut jpeg, image::ImageFormat::Jpeg).unwrap();
        json!({"type": "tool_result", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": STANDARD.encode(jpeg.into_inner())}},
            {"type": "text", "text": "Active window screenshot"},
        ]})
    }

    #[test]
    fn a_page_opened_by_link_and_seen_in_a_screenshot_is_progress() {
        let mut guard = StallGuard::default();
        let mut look = |results: &[Value]| {
            guard.observe(RoundSigns { window_luma_grid: last_picture_grid(results), ..Default::default() });
            guard.idle_rounds
        };
        let opened = json!({"type": "tool_result", "content": "Opened the link"});
        assert_eq!(look(&[screenshot((1024, 773), 10..30)]), 0);
        assert_eq!(look(std::slice::from_ref(&opened)), 1, "no picture came with this round");
        assert_eq!(look(&[opened.clone(), screenshot((1568, 1184), 50..80)]), 0, "a new page");
        assert_eq!(look(&[screenshot((1568, 1184), 10..30)]), 1, "the first page again, only sharper");
        assert_eq!(look(&[screenshot((1024, 773), 50..80)]), 2, "the second page again");
    }

    #[test]
    fn rounds_and_time_end_the_turn_too() {
        let mut limits = LongLimits::new(100.0);
        assert_eq!(
            limits.after_round(same_screen(), 0, Duration::ZERO),
            AfterRound::Stop(StopReason::RoundLimit)
        );
        assert_eq!(
            limits.after_round(same_screen(), 9, LONG_TURN_TIMEOUT - TIME_KEPT_FOR_LAST_ROUND),
            AfterRound::Stop(StopReason::TimeLimit)
        );
        let long = LongTurn::default();
        assert_eq!(long.time_limit().as_secs(), 350);
        long.activate();
        assert_eq!(long.time_limit().as_secs(), 720);
    }

    #[test]
    fn a_stopped_turn_leaves_a_small_valid_record_of_what_is_on_disk() {
        let long = LongTurn::default();
        assert!(long.report(StopReason::StallGuard, true).contains("ничего не записано"));
        long.note_save(save("/Users/t/Desktop/a.txt", "Day 1", 10));
        long.note_save(save("/Users/t/Desktop/a.txt", "Day 2", 20));
        for russian in [true, false] {
            let report = long.report(StopReason::CostCap, russian);
            assert!(report.contains("/Users/t/Desktop/a.txt") && report.contains("20"), "{report}");
        }
        let messages = long.compact_history("собери всё в файл", "Остановился.");
        assert_eq!(messages.len(), 2);
        assert_eq!((&messages[0]["role"], &messages[1]["role"]), (&json!("user"), &json!("assistant")));
        let reply = messages[1]["content"][0]["text"].as_str().unwrap();
        assert!(reply.contains("Day 1 | Day 2") && reply.contains("a.txt"), "{reply}");
    }

    #[test]
    fn old_rounds_go_as_pairs_and_the_saved_titles_stay() {
        let long = LongTurn::default();
        long.note_save(save("/Users/t/a.txt", "Day 1", 10));
        let mut messages = vec![json!({"role": "user", "content": "collect"})];
        for n in 0..10 {
            messages.push(json!({"role": "assistant", "content": [{"type": "tool_use", "id": format!("t{n}")}]}));
            messages.push(json!({"role": "user", "content": [{"type": "tool_result", "tool_use_id": format!("t{n}")}]}));
        }
        assert!(long.drop_old_rounds(&mut messages, 0));
        assert_eq!(messages.len(), 11);
        assert_eq!(messages[1]["content"][0]["id"], "t5");
        assert_eq!(messages[2]["content"][0]["tool_use_id"], "t5");
        while long.drop_old_rounds(&mut messages, 0) {}
        assert_eq!(messages.len(), 5, "the last two rounds stay");
        let first = messages[0].to_string();
        assert!(first.contains("collect") && first.contains("Day 1"));
        assert_eq!(first.matches(DROPPED_ROUNDS_PREFIX).count(), 1);
    }

    #[test]
    fn a_paused_web_search_does_not_split_a_tool_call_from_its_result() {
        let assistant = |id: &str| json!({"role": "assistant", "content": [{"type": "tool_use", "id": id}]});
        let result = |id: &str| json!({"role": "user", "content": [{"type": "tool_result", "tool_use_id": id}]});
        let paused = json!({"role": "assistant", "content": [{"type": "text", "text": "searching"}]});
        let mut messages = vec![json!({"role": "user", "content": "collect"}), paused, assistant("a"), result("a")];
        for id in ["b", "c", "d"] {
            messages.extend([assistant(id), result(id)]);
        }
        assert!(LongTurn::default().drop_old_rounds(&mut messages, 0));
        assert_eq!(messages[1]["content"][0]["id"], "c");
        assert_eq!(messages[2]["content"][0]["tool_use_id"], "c");
        let mut empty = vec![json!({"role": "user", "content": "collect"})];
        assert!(!LongTurn::default().drop_old_rounds(&mut empty, 0));
    }
}
