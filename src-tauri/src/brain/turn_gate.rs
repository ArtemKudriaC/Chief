use std::collections::VecDeque;
use std::time::{Duration, Instant};

pub const NO_ACTION: &str = "NO_ACTION";

const MAX_UTTERANCES: usize = 5;
const MAX_UTTERANCE_CHARS: usize = 120;
const FOLLOWUP_ACTIVE_FOR: Duration = Duration::from_secs(60);
const CONTEXT_FRESH_FOR: Duration = Duration::from_secs(300);
const CONTEXT_MAX_PROMPT_WORDS: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Classification {
    Action,
    SideTalk,
    Acknowledgement,
}

impl Classification {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Action => "action",
            Self::SideTalk => "side_talk",
            Self::Acknowledgement => "acknowledgement",
        }
    }

    pub fn is_silent(self) -> bool {
        self != Self::Action
    }
}

fn words(prompt: &str) -> Vec<String> {
    prompt
        .to_lowercase()
        .split(|ch: char| !ch.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(|word| word.replace('ё', "е"))
        .collect()
}

const ACK_WORDS: &[&str] = &[
    "да", "ок", "окей", "ok", "okay", "понял", "поняла", "понятно", "ясно", "ага", "угу", "хорошо",
    "ладно", "спасибо", "благодарю", "отлично", "супер", "класс", "круто", "норм", "нормально",
    "сработал", "сработало", "сработала", "работает", "получилось", "он", "оно", "она", "все",
    "вроде", "ну", "вот", "так", "и", "же", "thanks", "thank", "you", "got", "it", "cool", "nice",
    "great", "worked", "works", "yes", "yeah", "yep", "fine", "alright", "good",
];
const OPENERS: &[&str] = &["слушай", "слышь", "смотри", "короче", "кстати", "listen", "btw"];
const THIRD_PERSON: &[&str] = &["ему", "ей", "им", "него", "нее", "нему", "ней", "ними", "him", "her", "them"];
const DEFERRED_TIME: &[&str] = &[
    "завтра", "послезавтра", "вечером", "утром", "потом", "позже", "попозже", "обеда", "неделе",
    "понедельник", "вторник", "среду", "четверг", "пятницу", "tomorrow", "later", "tonight", "lunch",
];
const ASSISTANT_VERBS: &[&str] = &[
    "напомни", "запиши", "добавь", "создай", "поставь", "запланируй", "remind", "schedule", "add", "create",
];
const CHIEF_NAMES: &[&str] = &["chief", "чиф", "шеф"];
const VOCAL_NOISE_WORDS: &[&str] = &[
    "апчхи", "ачхи", "чхи", "апч", "кхм", "хм", "хмм", "эм", "эмм", "ах", "ох", "ух",
    "achoo", "atchoo", "ahem", "um", "umm", "uh", "uhh", "hm", "hmm", "er", "erm", "ah", "oh",
];
const SIDE_TALK_MIN_SIGNALS: usize = 2;

pub fn is_bare_affirmative(prompt: &str) -> bool {
    let words = words(prompt);
    matches!(
        words.as_slice(),
        [w] if matches!(w.as_str(), "да" | "ага" | "угу" | "yes" | "yeah" | "yep")
    ) || matches!(
        words.as_slice(),
        [a, b] if a == "да" && b == "да"
    )
}

fn is_polite_closure(words: &[String]) -> bool {
    let refs: Vec<&str> = words.iter().map(String::as_str).collect();
    matches!(
        refs.as_slice(),
        ["спасибо", "это", "все"]
            | ["все", "спасибо"]
            | ["это", "все"]
            | ["это", "все", "спасибо"]
            | ["на", "этом", "все"]
            | ["на", "этом", "все", "спасибо"]
            | ["спасибо", "на", "этом", "все"]
            | ["thanks", "that", "s", "all"]
            | ["thanks", "thats", "all"]
            | ["thanks", "that", "is", "all"]
            | ["thank", "you", "that", "s", "all"]
            | ["thank", "you", "that", "is", "all"]
            | ["that", "s", "all"]
            | ["thats", "all"]
            | ["that", "is", "all"]
    )
}

pub fn is_closing_phrase(prompt: &str) -> bool {
    let words = words(prompt);
    if is_polite_closure(&words) {
        return true;
    }
    let refs: Vec<&str> = words.iter().map(String::as_str).collect();
    matches!(
        refs.as_slice(),
        ["пока"]
            | ["до", "свидания"]
            | ["отбой"]
            | ["хватит"]
            | ["все", "хватит"]
            | ["спасибо", "пока"]
            | ["не", "надо"]
            | ["забудь"]
            | ["bye"]
            | ["goodbye"]
            | ["done"]
            | ["all", "done"]
            | ["we", "are", "done"]
            | ["that", "will", "be", "all"]
            | ["never", "mind"]
            | ["nevermind"]
    )
}

/// Returns true when a `NO_ACTION` turn should close an open follow-up voice session (explicit
/// acknowledgements or polite wrap-up phrases), and false for involuntary vocal noises / sneezes
/// or accidental side-talk so the open voice session stays alive.
pub fn should_close_followup_on_no_action(prompt: &str, voice: bool) -> bool {
    is_closing_phrase(prompt) || classify(prompt, voice, false) == Classification::Acknowledgement
}

pub fn classify(prompt: &str, voice: bool, awaiting_answer: bool) -> Classification {
    let words = words(prompt);
    if words.is_empty() {
        return Classification::SideTalk;
    }
    if voice && words.len() <= 3 && words.iter().all(|w| VOCAL_NOISE_WORDS.contains(&w.as_str())) {
        return Classification::SideTalk;
    }
    if !awaiting_answer
        && (is_polite_closure(&words)
            || (words.len() <= 6 && words.iter().all(|word| ACK_WORDS.contains(&word.as_str()))))
    {
        return Classification::Acknowledgement;
    }
    if !voice
        || words.iter().any(|word| CHIEF_NAMES.contains(&word.as_str()) || ASSISTANT_VERBS.contains(&word.as_str()))
    {
        return Classification::Action;
    }
    let has = |list: &[&str]| words.iter().any(|word| list.contains(&word.as_str()));
    let signals = [OPENERS.contains(&words[0].as_str()), has(THIRD_PERSON), has(DEFERRED_TIME)];
    if signals.iter().filter(|signal| **signal).count() >= SIDE_TALK_MIN_SIGNALS {
        Classification::SideTalk
    } else {
        Classification::Action
    }
}

pub fn classify_turn(
    prompt: &str,
    voice: bool,
    awaiting_answer: bool,
    active_screen_confirmation: bool,
) -> Classification {
    let answering = awaiting_answer || (active_screen_confirmation && is_bare_affirmative(prompt));
    classify(prompt, voice, answering)
}

#[derive(Clone, Debug)]
struct Utterance {
    text: String,
    source: &'static str,
    classification: Classification,
    at: Instant,
}

#[derive(Clone, Debug)]
struct LastAction {
    action: String,
    app: String,
    ok: bool,
    at: Instant,
}

#[derive(Debug, Default)]
pub struct RollingContext {
    utterances: VecDeque<Utterance>,
    last_action: Option<LastAction>,
    last_reply: Option<(String, bool, Instant)>,
    last_screen_app: Option<(String, Instant)>,
}

fn clip(text: &str) -> String {
    let line = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if line.chars().count() <= MAX_UTTERANCE_CHARS {
        line
    } else {
        line.chars().take(MAX_UTTERANCE_CHARS - 1).chain(['…']).collect()
    }
}

impl RollingContext {
    pub fn push_utterance(&mut self, text: &str, source: &'static str, classification: Classification, now: Instant) {
        if self.utterances.len() == MAX_UTTERANCES {
            self.utterances.pop_front();
        }
        self.utterances.push_back(Utterance { text: clip(text), source, classification, at: now });
    }

    pub fn note_action(&mut self, action: &str, app: &str, ok: bool, now: Instant) {
        self.last_action = Some(LastAction { action: clip(action), app: app.to_owned(), ok, at: now });
    }

    #[cfg(test)]
    pub fn note_reply(&mut self, reply: &str, now: Instant) {
        self.note_reply_with_action(reply, false, now);
    }

    pub fn note_reply_with_action(&mut self, reply: &str, acted: bool, now: Instant) {
        self.last_reply = Some((reply.to_owned(), acted, now));
    }

    pub fn open_dialogue_without_action(&self, now: Instant) -> bool {
        self.last_reply
            .as_ref()
            .is_some_and(|(_, acted, at)| !acted && now.duration_since(*at) <= FOLLOWUP_ACTIVE_FOR)
    }

    pub fn note_screen_app(&mut self, app: &str, now: Instant) {
        let trimmed = app.trim();
        if !trimmed.is_empty() {
            self.last_screen_app = Some((trimmed.to_owned(), now));
        }
    }

    pub fn clear_screen_app(&mut self) {
        self.last_screen_app = None;
    }

    pub fn same_screen_app(&self, frontmost_app: Option<&str>, now: Instant) -> bool {
        let Some(front) = frontmost_app.map(str::trim).filter(|a| !a.is_empty()) else {
            return false;
        };
        self.last_screen_app.as_ref().is_some_and(|(app, at)| {
            now.duration_since(*at) <= FOLLOWUP_ACTIVE_FOR && app.eq_ignore_ascii_case(front)
        })
    }

    pub fn awaiting_answer(&self, now: Instant) -> bool {
        self.last_reply.as_ref().is_some_and(|(reply, _, at)| {
            now.duration_since(*at) <= FOLLOWUP_ACTIVE_FOR && crate::brain::router::expects_followup(reply, false)
        })
    }

    pub fn followup_active(&self, now: Instant) -> bool {
        let recent = |at: Instant| now.duration_since(at) <= FOLLOWUP_ACTIVE_FOR;
        self.last_reply.as_ref().is_some_and(|(_, _, at)| recent(*at))
            || self.last_action.as_ref().is_some_and(|action| recent(action.at))
    }

    pub fn context_block(&self, now: Instant) -> Option<String> {
        let fresh = |at: Instant| now.duration_since(at) <= CONTEXT_FRESH_FOR;
        let mut lines: Vec<String> = self
            .utterances
            .iter()
            .filter(|utterance| fresh(utterance.at))
            .map(|utterance| {
                format!(
                    "- -{}s [{}] {}: {}",
                    now.duration_since(utterance.at).as_secs(),
                    utterance.source,
                    utterance.classification.as_str(),
                    utterance.text
                )
            })
            .collect();
        if !lines.is_empty() {
            lines.insert(0, "[rolling_context] Recent utterances, oldest first:".into());
        }
        if let Some(action) = self.last_action.as_ref().filter(|action| fresh(action.at)) {
            lines.push(format!(
                "[last_action] {} in {} -{}s: {}",
                action.action,
                action.app,
                now.duration_since(action.at).as_secs(),
                if action.ok { "ok" } else { "failed" }
            ));
        }
        (!lines.is_empty()).then(|| lines.join("\n"))
    }
}

pub fn turn_context_hint(prompt: &str, context: &RollingContext, now: Instant) -> Option<String> {
    (words(prompt).len() <= CONTEXT_MAX_PROMPT_WORDS)
        .then(|| context.context_block(now))
        .flatten()
}

pub fn join_hints(execution_hint: Option<String>, context: Option<String>) -> Option<String> {
    match (execution_hint, context) {
        (Some(hint), Some(context)) => Some(format!("{hint}\n\n{context}")),
        (hint, context) => hint.or(context),
    }
}

const SWITCH_WORDS: &[&str] = &[
    "открой", "переключись", "запусти", "перейди", "вернись", "open", "switch", "launch", "go",
];

pub fn prompt_switches_window(prompt: &str) -> bool {
    words(prompt).iter().any(|word| SWITCH_WORDS.contains(&word.as_str()))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CommandFocus {
    pub pid: i32,
    pub app: String,
}

pub fn stale_command_reason(
    at_command: Option<&CommandFocus>,
    now_pid: Option<i32>,
    prompt_switches: bool,
    turn_switched_app: bool,
) -> Option<&'static str> {
    let at_command = at_command?;
    if prompt_switches || turn_switched_app {
        return None;
    }
    (now_pid != Some(at_command.pid)).then_some("frontmost_changed")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conversation_with_a_submit_verb_is_side_talk_not_a_command() {
        for prompt in [
            "слушай, отправь ему документ после обеда",
            "Слушай, отправь ему инвойс завтра.",
            "короче, ей потом напишем",
            "listen, send him the deck tomorrow",
        ] {
            assert_eq!(classify(prompt, true, false), Classification::SideTalk, "{prompt}");
            assert!(classify(prompt, true, false).is_silent());
        }
        for prompt in ["отправь", "отправь ему документ", "напомни завтра отправить ему инвойс", "шеф, слушай, отправь ему"] {
            assert_eq!(classify(prompt, true, false), Classification::Action, "{prompt}");
        }
        assert_eq!(classify("слушай, отправь ему документ после обеда", false, false), Classification::Action, "typed");
    }

    #[test]
    fn acknowledgements_are_silent_unless_they_answer_a_question() {
        for prompt in ["да сработал он", "Ок.", "понял", "ага", "Да, сработало, спасибо!", "ok thanks"] {
            assert_eq!(classify(prompt, true, false), Classification::Acknowledgement, "{prompt}");
            assert_eq!(classify(prompt, false, false), Classification::Acknowledgement, "{prompt}");
        }
        assert_eq!(classify("да", true, true), Classification::Action, "answers Chief's question");
        for prompt in ["давай", "попробуй ещё раз", "да отправь", "ок открой хром"] {
            assert_eq!(classify(prompt, true, false), Classification::Action, "{prompt}");
        }
    }

    #[test]
    fn awaiting_answer_and_followup_window_follow_the_last_reply() {
        let start = Instant::now();
        let mut context = RollingContext::default();
        assert!(!context.followup_active(start) && !context.awaiting_answer(start));
        context.note_reply("Хочешь, отправлю?", start);
        assert!(context.awaiting_answer(start) && context.followup_active(start));
        context.note_reply("Напечатал.", start);
        assert!(!context.awaiting_answer(start) && context.followup_active(start));
        assert!(!context.followup_active(start + FOLLOWUP_ACTIVE_FOR + Duration::from_secs(1)));
    }

    #[test]
    fn short_referential_prompts_get_rolling_context_and_last_action() {
        let start = Instant::now();
        let mut context = RollingContext::default();
        context.push_utterance("напечатай привет", "mic", Classification::Action, start);
        context.push_utterance("да не работает", "mic", Classification::Action, start);
        context.note_action("type_text", "Notes", false, start);
        let now = start + Duration::from_secs(4);
        for prompt in ["попробуй ещё раз", "просто напечатай"] {
            let hint = turn_context_hint(prompt, &context, now).expect(prompt);
            assert!(hint.contains("[rolling_context]") && hint.contains("напечатай привет"), "{hint}");
            assert!(hint.contains("[last_action] type_text in Notes -4s: failed"), "{hint}");
        }
        let long = "найди в почте письмо от бухгалтера за прошлую неделю и перешли его Пете";
        assert_eq!(turn_context_hint(long, &context, now), None);
        assert_eq!(turn_context_hint("попробуй ещё раз", &context, now + CONTEXT_FRESH_FOR), None, "stale");
        assert_eq!(turn_context_hint("ещё раз", &RollingContext::default(), now), None);
    }

    #[test]
    fn rolling_context_keeps_the_last_five_clipped_utterances() {
        let now = Instant::now();
        let mut context = RollingContext::default();
        for index in 0..7 {
            context.push_utterance(&format!("фраза {index} {}", "а".repeat(200)), "mic", Classification::SideTalk, now);
        }
        let block = context.context_block(now).unwrap();
        assert!(!block.contains("фраза 1 ") && block.contains("фраза 2 ") && block.contains("фраза 6 "));
        assert!(block.lines().all(|line| line.chars().count() < MAX_UTTERANCE_CHARS + 40), "{block}");
    }

    #[test]
    fn manual_app_switch_drops_the_stale_ui_command() {
        let focus = CommandFocus { pid: 100, app: "Notes".into() };
        assert_eq!(stale_command_reason(Some(&focus), Some(200), false, false), Some("frontmost_changed"));
        assert_eq!(stale_command_reason(Some(&focus), None, false, false), Some("frontmost_changed"));
        assert_eq!(stale_command_reason(Some(&focus), Some(100), false, false), None);
        assert_eq!(stale_command_reason(Some(&focus), Some(200), true, false), None, "switch command");
        assert_eq!(stale_command_reason(Some(&focus), Some(200), false, true), None, "Chief switched");
        assert_eq!(stale_command_reason(None, Some(200), false, false), None, "unknown focus");
        assert!(prompt_switches_window("открой хром и нажми поиск") && !prompt_switches_window("отправь"));
    }

    #[test]
    fn hints_join_in_order() {
        assert_eq!(join_hints(Some("a".into()), Some("b".into())).as_deref(), Some("a\n\nb"));
        assert_eq!(join_hints(None, Some("b".into())).as_deref(), Some("b"));
        assert_eq!(join_hints(None, None), None);
    }

    #[test]
    fn active_screen_dialogue_passes_bare_affirmative_without_opening_acknowledgements() {
        let start = Instant::now();
        let mut context = RollingContext::default();
        assert!(!context.same_screen_app(Some("Dia"), start));
        context.note_screen_app("Dia", start);
        assert!(context.same_screen_app(Some("Dia"), start));
        assert!(context.same_screen_app(Some("dia"), start + Duration::from_secs(10)));
        assert!(!context.same_screen_app(Some("Telegram"), start + Duration::from_secs(10)));
        assert!(!context.same_screen_app(
            Some("Dia"),
            start + FOLLOWUP_ACTIVE_FOR + Duration::from_secs(1)
        ));
        context.clear_screen_app();
        assert!(!context.same_screen_app(Some("Dia"), start));

        for yes in ["Да.", "да", "Да, да", "Ага.", "ага", "Угу.", "Yes.", "yeah"] {
            assert_eq!(
                classify_turn(yes, true, false, true),
                Classification::Action,
                "active screen dialogue must not drop {yes:?}"
            );
            assert_eq!(
                classify_turn(yes, true, false, false),
                Classification::Acknowledgement,
                "cold or AlwaysOn {yes:?} stays silent when not awaiting an answer"
            );
        }
        for ack in ["Ок.", "понял", "спасибо", "да сработал он", "ok thanks"] {
            assert_eq!(
                classify_turn(ack, true, false, true),
                Classification::Acknowledgement,
                "closure acknowledgement {ack:?} stays silent even in screen dialogue"
            );
        }
    }

    #[test]
    fn open_dialogue_without_action_keeps_short_confirmations_and_closes_after_action() {
        let start = Instant::now();
        let mut context = RollingContext::default();
        assert!(!context.open_dialogue_without_action(start));

        // After a text-only reply (no tool executed), short confirmations pass through.
        context.note_reply_with_action("Могу проверить курс NBP за 10 декабря.", false, start);
        let t1 = start + Duration::from_secs(6);
        assert!(context.open_dialogue_without_action(t1));
        for prompt in ["Да.", "да", "Ага.", "Проверь.", "Поищи.", "Yes."] {
            assert_eq!(
                classify_turn(prompt, true, false, context.open_dialogue_without_action(t1)),
                Classification::Action,
                "open dialogue after text-only reply must not drop {prompt:?}"
            );
        }

        // After a turn that executed an action, open_dialogue_without_action is false, so bare
        // acknowledgements like "Да." / "Ага." return to silent Acknowledgement when not awaiting.
        let t2 = start + Duration::from_secs(12);
        context.note_reply_with_action("Готово, сохранил.", true, t2);
        assert!(!context.open_dialogue_without_action(t2 + Duration::from_secs(3)));
        for ack in ["Да.", "Ага.", "Ок.", "Понятно."] {
            assert_eq!(
                classify_turn(ack, true, false, context.open_dialogue_without_action(t2 + Duration::from_secs(3))),
                Classification::Acknowledgement,
                "post-action {ack:?} should stay silent when not awaiting an answer"
            );
        }

        // Expired text-only dialogue closes after FOLLOWUP_ACTIVE_FOR.
        context.note_reply_with_action("Могу проверить.", false, t2);
        assert!(!context.open_dialogue_without_action(t2 + FOLLOWUP_ACTIVE_FOR + Duration::from_secs(1)));
    }

    #[test]
    fn polite_wrap_up_phrases_are_acknowledgements_while_deictic_phrases_stay_actions() {
        for closure in ["Спасибо, это всё.", "Спасибо, это все", "На этом всё.", "Thanks, that's all."] {
            assert_eq!(
                classify(closure, true, false),
                Classification::Acknowledgement,
                "expected silent acknowledgement for {closure:?}"
            );
        }
        for deictic in ["Вот это.", "Это что?", "Что это?"] {
            assert_eq!(
                classify(deictic, true, false),
                Classification::Action,
                "deictic prompt must not be swallowed as acknowledgement: {deictic:?}"
            );
        }
    }

    #[test]
    fn sneezes_and_fillers_are_side_talk_and_keep_open_followup_alive() {
        for noise in ["Апчхи!", "Апч!", "Кхм...", "Um...", "Uh", "Hmm", "Achoo!"] {
            assert_eq!(
                classify(noise, true, false),
                Classification::SideTalk,
                "expected zero-LLM SideTalk for vocal noise {noise:?}"
            );
            assert!(
                !should_close_followup_on_no_action(noise, true),
                "vocal noise {noise:?} must NOT close open follow-up session"
            );
        }
        assert!(
            !should_close_followup_on_no_action("А так?", true),
            "accidental side-talk must NOT close open follow-up session"
        );
        for close in ["Спасибо, это всё.", "Спасибо.", "Понял.", "Хватит.", "Отбой.", "Пока.", "Thanks, that's all."] {
            assert!(
                should_close_followup_on_no_action(close, true),
                "explicit closure/ack {close:?} MUST close open follow-up session"
            );
        }
    }
}
