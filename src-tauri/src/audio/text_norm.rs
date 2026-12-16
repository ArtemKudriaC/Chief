//! Deterministic, zero-dependency Russian + English spoken number/date/unit normalizer.
//!
//! Applied **strictly** to text dispatched to TTS synthesis (never mutating HUD display
//! text or conversation history) so Qwen3-TTS 0.6B pronounces numbers, temperatures,
//! dates, years, ordinals, times, sports scores, ranges, percentages, currencies, units,
//! and version numbers cleanly with zero raw ASCII digits remaining.

/// Normalizes `text` into natural spoken words for TTS in `lang` (`"ru"` or `"en"`).
pub fn normalize_for_speech(text: &str, lang: &str) -> String {
    let cleaned = sanitize_speech_markup(text);
    if cleaned.trim().is_empty() {
        return String::new();
    }
    let normalized = if lang.eq_ignore_ascii_case("ru") {
        normalize_ru(&cleaned)
    } else {
        normalize_en(&cleaned)
    };
    finalize_spoken_text(&normalized)
}

fn sanitize_speech_markup(text: &str) -> String {
    let mut lines: Vec<String> = Vec::new();
    for raw_line in text.lines() {
        let mut line = raw_line.trim();
        loop {
            let trimmed = line.trim_start();
            if let Some(rest) = trimmed.strip_prefix('#') {
                line = rest.trim_start_matches('#').trim_start();
            } else if let Some(rest) = trimmed.strip_prefix('>') {
                line = rest.trim_start();
            } else {
                break;
            }
        }
        let cleaned: String = line
            .chars()
            .filter(|ch| !matches!(ch, '*' | '`'))
            .collect();
        if !cleaned.trim().is_empty() {
            lines.push(cleaned.trim().to_owned());
        }
    }
    let joined = lines.join(" ");
    let chars: Vec<char> = joined.chars().collect();
    let mut out = String::with_capacity(joined.len());
    let mut index = 0;
    while index < chars.len() {
        let ch = chars[index];
        if ch == '\u{2026}' {
            out.push('.');
            index += 1;
            continue;
        }
        if ch == '.' {
            let mut end = index + 1;
            while end < chars.len() && matches!(chars[end], '.' | '\u{2026}') {
                end += 1;
            }
            out.push('.');
            index = end;
            continue;
        }
        if ch == '(' || ch == ')' {
            out.push(',');
            index += 1;
            continue;
        }
        if ch == '\u{2014}' || ch == '\u{2013}' {
            let previous = out.chars().rev().find(|c| !c.is_whitespace());
            let next = chars[index + 1..].iter().copied().find(|c| !c.is_whitespace());
            let numeric_range = previous.is_some_and(|c| c.is_ascii_digit())
                && next.is_some_and(|c| c.is_ascii_digit());
            if numeric_range {
                out.push(ch);
            } else {
                out.push(',');
            }
            index += 1;
            continue;
        }
        out.push(ch);
        index += 1;
    }
    normalize_speech_spacing(&out)
}

fn normalize_speech_spacing(input: &str) -> String {
    let chars: Vec<char> = input.chars().collect();
    let mut out = String::new();
    let mut pending_space = false;
    for (index, &ch) in chars.iter().enumerate() {
        if ch.is_whitespace() {
            pending_space = !out.is_empty();
            continue;
        }
        if ch == ',' {
            pending_space = false;
            if out.is_empty()
                || matches!(out.chars().last(), Some(',' | '.' | '!' | '?' | ':' | ';'))
            {
                continue;
            }
            out.push(',');
            continue;
        }
        if matches!(ch, '.' | '!' | '?') {
            let prev_digit = index > 0 && chars[index - 1].is_ascii_digit();
            let next_digit = index + 1 < chars.len() && chars[index + 1].is_ascii_digit();
            if ch == '.' && prev_digit && next_digit {
                pending_space = false;
                out.push('.');
                continue;
            }
            pending_space = false;
            while matches!(out.chars().last(), Some(' ' | ',')) {
                out.pop();
            }
            if out.is_empty() && ch != '.' {
                continue;
            }
            if out.ends_with(ch) {
                continue;
            }
            out.push(ch);
            continue;
        }
        let closing = matches!(ch, '\u{00BB}' | '\u{201D}' | '"' | ')' | ']');
        let decimal_comma = ch.is_ascii_digit()
            && index >= 2
            && chars[index - 1] == ','
            && chars[index - 2].is_ascii_digit();
        let decimal_dot = ch.is_ascii_digit()
            && index >= 2
            && chars[index - 1] == '.'
            && chars[index - 2].is_ascii_digit();
        let last_out = out.chars().last();
        let dot_inside_word = last_out == Some('.')
            && index >= 2
            && chars[index - 1] == '.'
            && chars[index - 2].is_ascii_alphanumeric()
            && ch.is_ascii_alphanumeric();
        let after_sentence = matches!(last_out, Some('!' | '?'))
            || (last_out == Some('.') && !dot_inside_word);
        if !out.is_empty()
            && !out.ends_with(' ')
            && (pending_space || (after_sentence && !closing && !decimal_dot))
            && !decimal_comma
            && !decimal_dot
            && !(after_sentence && closing)
        {
            out.push(' ');
        }
        pending_space = false;
        out.push(ch);
    }
    while matches!(out.chars().last(), Some(',' | ' ')) {
        out.pop();
    }
    out.trim_start_matches([',', ' ']).to_owned()
}

fn finalize_spoken_text(text: &str) -> String {
    let mut out = text.trim().to_owned();
    while out
        .chars()
        .last()
        .is_some_and(|ch| matches!(ch, ' ' | ',' | ';' | ':' | '\u{2014}' | '\u{2013}' | '-'))
    {
        out.pop();
    }
    while out.ends_with("..") {
        out.pop();
    }
    if out.is_empty() {
        return out;
    }
    if !matches!(out.chars().last(), Some('.' | '!' | '?')) {
        out.push('.');
    }
    out
}

// ============================================================================
// Russian grammar tables & helpers
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Gender {
    Masc,
    Fem,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RuOrdForm {
    NomMasc,  // первый, второй, третий, шестой
    NomFem,   // первая, вторая, третья, шестая
    NomNeut,  // первое, второе, третье, шестое
    GenMasc,  // первого, второго, третьего, шестого
    PrepMasc, // первом, втором, третьем, шестом
    GenFem,   // первой, второй, третьей, шестой (Gen/Dat/Ins/Prep fem)
    DatMasc,  // первому, второму, третьему, шестому
    InsMasc,  // первым, вторым, третьим, шестым
    AccFem,   // первую, вторую, третью, шестую
    PlNom,    // первые, вторые, третьи, шестые
    PlGen,    // первых, вторых, третьих, шестых
}

fn ru_plural<'a>(n: u64, one: &'a str, few: &'a str, many: &'a str) -> &'a str {
    let r100 = n % 100;
    let r10 = n % 10;
    if (11..=14).contains(&r100) {
        many
    } else if r10 == 1 {
        one
    } else if (2..=4).contains(&r10) {
        few
    } else {
        many
    }
}

fn ru_is_singular_one(n: u64) -> bool {
    n % 10 == 1 && n % 100 != 11
}

fn ru_under_1000(n: u64, gender: Gender, out: &mut Vec<&'static str>) {
    debug_assert!(n < 1000);
    const HUNDREDS: [&str; 10] = [
        "", "сто", "двести", "триста", "четыреста", "пятьсот", "шестьсот", "семьсот", "восемьсот",
        "девятьсот",
    ];
    const TENS: [&str; 10] = [
        "", "", "двадцать", "тридцать", "сорок", "пятьдесят", "шестьдесят", "семьдесят",
        "восемьдесят", "девяносто",
    ];
    const TEENS: [&str; 10] = [
        "десять",
        "одиннадцать",
        "двенадцать",
        "тринадцать",
        "четырнадцать",
        "пятнадцать",
        "шестнадцать",
        "семнадцать",
        "восемнадцать",
        "девятнадцать",
    ];
    const ONES_M: [&str; 10] = [
        "", "один", "два", "три", "четыре", "пять", "шесть", "семь", "восемь", "девять",
    ];
    const ONES_F: [&str; 10] = [
        "", "одна", "две", "три", "четыре", "пять", "шесть", "семь", "восемь", "девять",
    ];

    let h = (n / 100) as usize;
    let rem = (n % 100) as usize;
    if h > 0 {
        out.push(HUNDREDS[h]);
    }
    if (10..20).contains(&rem) {
        out.push(TEENS[rem - 10]);
    } else {
        let t = rem / 10;
        let o = rem % 10;
        if t >= 2 {
            out.push(TENS[t]);
        }
        if o > 0 {
            let word = match gender {
                Gender::Masc => ONES_M[o],
                Gender::Fem => ONES_F[o],
            };
            out.push(word);
        }
    }
}

fn ru_cardinal(n: u64, gender: Gender) -> String {
    if n == 0 {
        return "ноль".into();
    }
    if n >= 1_000_000_000 {
        // Fallback digit-by-digit for huge IDs/numbers >= 1B so no raw digits ever remain.
        return n
            .to_string()
            .chars()
            .map(|c| ru_cardinal(u64::from(c.to_digit(10).unwrap_or(0)), Gender::Masc))
            .collect::<Vec<_>>()
            .join(" ");
    }
    let mut parts: Vec<&'static str> = Vec::with_capacity(8);
    let millions = n / 1_000_000;
    let thousands = (n / 1_000) % 1_000;
    let rest = n % 1_000;

    if millions > 0 {
        ru_under_1000(millions, Gender::Masc, &mut parts);
        parts.push(ru_plural(millions, "миллион", "миллиона", "миллионов"));
    }
    if thousands > 0 {
        ru_under_1000(thousands, Gender::Fem, &mut parts);
        parts.push(ru_plural(thousands, "тысяча", "тысячи", "тысяч"));
    }
    if rest > 0 {
        ru_under_1000(rest, gender, &mut parts);
    }
    parts.join(" ")
}

#[derive(Clone, Copy)]
enum StemKind {
    Hard,      // первый / первая / первого / первом / первой / первых
    StressedO, // второй / вторая / второго / втором / второй / вторых
    SoftThree, // третий / третья / третьего / третьем / третьей / третьих
}

fn ru_inflect_ordinal(stem: &str, kind: StemKind, form: RuOrdForm) -> String {
    let ending = match (kind, form) {
        (StemKind::Hard, RuOrdForm::NomMasc) => "ый",
        (StemKind::Hard, RuOrdForm::NomFem) => "ая",
        (StemKind::Hard, RuOrdForm::NomNeut) => "ое",
        (StemKind::Hard, RuOrdForm::GenMasc) => "ого",
        (StemKind::Hard, RuOrdForm::PrepMasc) => "ом",
        (StemKind::Hard, RuOrdForm::GenFem) => "ой",
        (StemKind::Hard, RuOrdForm::DatMasc) => "ому",
        (StemKind::Hard, RuOrdForm::InsMasc) => "ым",
        (StemKind::Hard, RuOrdForm::AccFem) => "ую",
        (StemKind::Hard, RuOrdForm::PlNom) => "ые",
        (StemKind::Hard, RuOrdForm::PlGen) => "ых",

        (StemKind::StressedO, RuOrdForm::NomMasc) => "ой",
        (StemKind::StressedO, RuOrdForm::NomFem) => "ая",
        (StemKind::StressedO, RuOrdForm::NomNeut) => "ое",
        (StemKind::StressedO, RuOrdForm::GenMasc) => "ого",
        (StemKind::StressedO, RuOrdForm::PrepMasc) => "ом",
        (StemKind::StressedO, RuOrdForm::GenFem) => "ой",
        (StemKind::StressedO, RuOrdForm::DatMasc) => "ому",
        (StemKind::StressedO, RuOrdForm::InsMasc) => "ым",
        (StemKind::StressedO, RuOrdForm::AccFem) => "ую",
        (StemKind::StressedO, RuOrdForm::PlNom) => "ые",
        (StemKind::StressedO, RuOrdForm::PlGen) => "ых",

        (StemKind::SoftThree, RuOrdForm::NomMasc) => "ий",
        (StemKind::SoftThree, RuOrdForm::NomFem) => "ья",
        (StemKind::SoftThree, RuOrdForm::NomNeut) => "ье",
        (StemKind::SoftThree, RuOrdForm::GenMasc) => "ьего",
        (StemKind::SoftThree, RuOrdForm::PrepMasc) => "ьем",
        (StemKind::SoftThree, RuOrdForm::GenFem) => "ьей",
        (StemKind::SoftThree, RuOrdForm::DatMasc) => "ьему",
        (StemKind::SoftThree, RuOrdForm::InsMasc) => "ьим",
        (StemKind::SoftThree, RuOrdForm::AccFem) => "ью",
        (StemKind::SoftThree, RuOrdForm::PlNom) => "ьи",
        (StemKind::SoftThree, RuOrdForm::PlGen) => "ьих",
    };
    format!("{stem}{ending}")
}

fn ru_ordinal_atom(n: u64, form: RuOrdForm) -> Option<String> {
    let (stem, kind) = match n {
        0 => ("нулев", StemKind::StressedO),
        1 => ("перв", StemKind::Hard),
        2 => ("втор", StemKind::StressedO),
        3 => ("трет", StemKind::SoftThree),
        4 => ("четвёрт", StemKind::Hard),
        5 => ("пят", StemKind::Hard),
        6 => ("шест", StemKind::StressedO),
        7 => ("седьм", StemKind::StressedO),
        8 => ("восьм", StemKind::StressedO),
        9 => ("девят", StemKind::Hard),
        10 => ("десят", StemKind::Hard),
        11 => ("одиннадцат", StemKind::Hard),
        12 => ("двенадцат", StemKind::Hard),
        13 => ("тринадцат", StemKind::Hard),
        14 => ("четырнадцат", StemKind::Hard),
        15 => ("пятнадцат", StemKind::Hard),
        16 => ("шестнадцат", StemKind::Hard),
        17 => ("семнадцат", StemKind::Hard),
        18 => ("восемнадцат", StemKind::Hard),
        19 => ("девятнадцат", StemKind::Hard),
        20 => ("двадцат", StemKind::Hard),
        30 => ("тридцат", StemKind::Hard),
        40 => ("сороков", StemKind::StressedO),
        50 => ("пятидесят", StemKind::Hard),
        60 => ("шестидесят", StemKind::Hard),
        70 => ("семидесят", StemKind::Hard),
        80 => ("восьмидесят", StemKind::Hard),
        90 => ("девяност", StemKind::Hard),
        100 => ("сот", StemKind::Hard),
        200 => ("двухсот", StemKind::Hard),
        300 => ("трёхсот", StemKind::Hard),
        400 => ("четырёхсот", StemKind::Hard),
        500 => ("пятисот", StemKind::Hard),
        600 => ("шестисот", StemKind::Hard),
        700 => ("семисот", StemKind::Hard),
        800 => ("восьмисот", StemKind::Hard),
        900 => ("девятисот", StemKind::Hard),
        1000 => ("тысячн", StemKind::Hard),
        2000 => ("двухтысячн", StemKind::Hard),
        _ => return None,
    };
    Some(ru_inflect_ordinal(stem, kind, form))
}

fn ru_ordinal(n: u64, form: RuOrdForm, is_year: bool) -> String {
    if let Some(exact) = ru_ordinal_atom(n, form) {
        return exact;
    }
    if n >= 1_000_000 {
        return ru_cardinal(n, Gender::Masc);
    }
    let mut parts: Vec<String> = Vec::new();
    let thousands = n / 1000;
    let rem_thousands = n % 1000;

    if thousands > 0 {
        if rem_thousands == 0 {
            let prefix = match thousands {
                1 => String::new(),
                2 => "двух".into(),
                3 => "трёх".into(),
                4 => "четырёх".into(),
                _ => format!("{} ", ru_cardinal(thousands, Gender::Fem)),
            };
            if prefix.ends_with(' ') || prefix.is_empty() {
                parts.push(format!(
                    "{}{}",
                    prefix,
                    ru_inflect_ordinal("тысячн", StemKind::Hard, form)
                ));
            } else {
                parts.push(format!(
                    "{prefix}{}",
                    ru_inflect_ordinal("тысячн", StemKind::Hard, form)
                ));
            }
            return parts.join(" ");
        }
        if is_year && thousands == 1 {
            parts.push("тысяча".into());
        } else {
            parts.push(ru_cardinal(thousands * 1000, Gender::Masc));
        }
    }

    let hundreds = (rem_thousands / 100) * 100;
    let rem_hundreds = rem_thousands % 100;
    if hundreds > 0 {
        if rem_hundreds == 0 {
            if let Some(atom) = ru_ordinal_atom(hundreds, form) {
                parts.push(atom);
            }
            return parts.join(" ");
        }
        parts.push(ru_cardinal(hundreds, Gender::Masc));
    }

    if rem_hundreds > 0 {
        if let Some(atom) = ru_ordinal_atom(rem_hundreds, form) {
            parts.push(atom);
        } else {
            let tens = (rem_hundreds / 10) * 10;
            let ones = rem_hundreds % 10;
            if tens > 0 {
                parts.push(ru_cardinal(tens, Gender::Masc));
            }
            if ones > 0 {
                if let Some(atom) = ru_ordinal_atom(ones, form) {
                    parts.push(atom);
                }
            }
        }
    }

    parts.join(" ")
}

fn ru_decimal(int_part: u64, frac_str: &str) -> String {
    let int_word = ru_cardinal(int_part, Gender::Fem);
    let whole_word = if ru_is_singular_one(int_part) {
        "целая"
    } else {
        "целых"
    };
    let frac_val = frac_str.parse::<u64>().unwrap_or(0);
    match frac_str.len() {
        1 => {
            let frac_word = ru_cardinal(frac_val, Gender::Fem);
            let denom = if ru_is_singular_one(frac_val) {
                "десятая"
            } else {
                "десятых"
            };
            format!("{int_word} {whole_word} {frac_word} {denom}")
        }
        2 => {
            let frac_word = ru_cardinal(frac_val, Gender::Fem);
            let denom = if ru_is_singular_one(frac_val) {
                "сотая"
            } else {
                "сотых"
            };
            format!("{int_word} {whole_word} {frac_word} {denom}")
        }
        3 => {
            let frac_word = ru_cardinal(frac_val, Gender::Fem);
            let denom = if ru_is_singular_one(frac_val) {
                "тысячная"
            } else {
                "тысячных"
            };
            format!("{int_word} {whole_word} {frac_word} {denom}")
        }
        _ => {
            let digits = frac_str
                .chars()
                .map(|c| ru_cardinal(u64::from(c.to_digit(10).unwrap_or(0)), Gender::Masc))
                .collect::<Vec<_>>()
                .join(" ");
            format!("{int_word} точка {digits}")
        }
    }
}

const RU_MONTHS_GEN: [&str; 12] = [
    "января",
    "февраля",
    "марта",
    "апреля",
    "мая",
    "июня",
    "июля",
    "августа",
    "сентября",
    "октября",
    "ноября",
    "декабря",
];

fn is_ru_month_gen(word: &str) -> bool {
    let lower = word.to_lowercase();
    RU_MONTHS_GEN.iter().any(|&m| m == lower)
}

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn is_dash(c: char) -> bool {
    matches!(c, '-' | '–' | '—' | '−')
}

fn prev_word(s: &str) -> String {
    let trimmed = s.trim_end_matches(|c: char| !is_word_char(c));
    let start = trimmed
        .char_indices()
        .rev()
        .find(|&(_, c)| !is_word_char(c))
        .map(|(i, c)| i + c.len_utf8())
        .unwrap_or(0);
    trimmed[start..].to_lowercase()
}

fn next_word_and_rest(s: &str) -> Option<(String, usize)> {
    let ws = s.find(|c: char| !c.is_whitespace())?;
    let tail = &s[ws..];
    let end = tail
        .find(|c: char| !is_word_char(c))
        .unwrap_or(tail.len());
    if end == 0 {
        return None;
    }
    Some((tail[..end].to_owned(), ws + end))
}

fn parse_digits_prefix(s: &str) -> Option<(&str, usize)> {
    let end = s
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(s.len());
    if end == 0 {
        None
    } else {
        Some((&s[..end], end))
    }
}

/// Parses an optional decimal (`12`, `0,7`, `3.14`) at the start of `s`.
/// Returns `(int_str, opt_frac_str, bytes_consumed)`.
fn parse_num_prefix(s: &str) -> Option<(&str, Option<&str>, usize)> {
    let (int_s, int_end) = parse_digits_prefix(s)?;
    let rest = &s[int_end..];
    let mut chars = rest.chars();
    if let Some(sep @ (',' | '.')) = chars.next() {
        let after_sep = &rest[sep.len_utf8()..];
        if let Some((frac_s, frac_end)) = parse_digits_prefix(after_sep) {
            // Do not swallow `0.18.1` or `19.07.2026` as a decimal.
            let after_frac = &after_sep[frac_end..];
            let followed_by_dot_digit = after_frac
                .strip_prefix('.')
                .is_some_and(|t| t.starts_with(|c: char| c.is_ascii_digit()));
            if !followed_by_dot_digit {
                return Some((int_s, Some(frac_s), int_end + sep.len_utf8() + frac_end));
            }
        }
    }
    Some((int_s, None, int_end))
}

fn is_feminine_oblique_noun_ru(word: &str) -> bool {
    let lower = word.to_lowercase();
    matches!(
        lower.as_str(),
        "минуте"
            | "минуты"
            | "секунде"
            | "секунды"
            | "строке"
            | "странице"
            | "неделе"
            | "части"
            | "версии"
            | "линии"
            | "улице"
            | "позиции"
            | "попытке"
            | "серии"
            | "стадии"
            | "фазе"
            | "месте"
            | "точке"
            | "группе"
            | "категории"
            | "миле"
            | "ступени"
            | "главе"
    )
}

fn ru_ordinal_form_from_suffix(suffix: &str, prev: &str, next: &str) -> Option<RuOrdForm> {
    let s = suffix.to_lowercase();
    match s.as_str() {
        "й" => {
            if is_feminine_oblique_noun_ru(next)
                || matches!(prev, "на" | "в" | "к" | "до" | "по" | "от" | "с" | "со")
                    && !next.is_empty()
                    && (next.ends_with('е') || next.ends_with('и') || next.ends_with('ы'))
            {
                Some(RuOrdForm::GenFem)
            } else {
                Some(RuOrdForm::NomMasc)
            }
        }
        "ый" | "ий" => Some(RuOrdForm::NomMasc),
        "ой" | "ей" | "ьей" => {
            if is_feminine_oblique_noun_ru(next) {
                Some(RuOrdForm::GenFem)
            } else {
                Some(RuOrdForm::NomMasc)
            }
        }
        "я" | "ая" | "ья" => Some(RuOrdForm::NomFem),
        "е" | "ое" | "ье" => {
            if matches!(next.to_lowercase().as_str(), "годы" | "года" | "классы" | "места") {
                Some(RuOrdForm::PlNom)
            } else {
                Some(RuOrdForm::NomNeut)
            }
        }
        "ые" | "ие" | "ьи" => Some(RuOrdForm::PlNom),
        "го" | "ого" | "его" | "ьего" => Some(RuOrdForm::GenMasc),
        "м" | "ом" | "ем" | "ьем" => Some(RuOrdForm::PrepMasc),
        "ым" | "им" | "ьим" => Some(RuOrdForm::InsMasc),
        "му" | "ому" | "ему" | "ьему" => Some(RuOrdForm::DatMasc),
        "ю" | "ую" | "ью" => Some(RuOrdForm::AccFem),
        "х" | "ых" | "их" | "ьих" => Some(RuOrdForm::PlGen),
        _ => None,
    }
}

fn push_spaced(out: &mut String, piece: &str) {
    if piece.is_empty() {
        return;
    }
    if let Some(last) = out.chars().last() {
        if is_word_char(last) {
            out.push(' ');
        }
    }
    out.push_str(piece);
}

fn match_unit_boundary(tail: &str, unit: &str) -> Option<usize> {
    if !tail.starts_with(unit) {
        return None;
    }
    let after = &tail[unit.len()..];
    if let Some(next_ch) = after.chars().next() {
        if is_word_char(next_ch) || next_ch == '/' {
            return None;
        }
    }
    Some(unit.len())
}

fn match_unit_boundary_ci(tail: &str, unit: &str) -> Option<usize> {
    let unit_chars = unit.chars().count();
    let mut byte_len = 0usize;
    let mut chars = tail.chars();
    for _ in 0..unit_chars {
        let ch = chars.next()?;
        byte_len += ch.len_utf8();
    }
    if !tail[..byte_len].eq_ignore_ascii_case(unit)
        && tail[..byte_len].to_lowercase() != unit.to_lowercase()
    {
        return None;
    }
    let after = &tail[byte_len..];
    if let Some(next_ch) = after.chars().next() {
        if is_word_char(next_ch) || next_ch == '/' {
            return None;
        }
    }
    Some(byte_len)
}

fn ru_format_temp(sign: Option<char>, int_s: &str, frac_s: Option<&str>, unit: &str) -> String {
    let prefix = match sign {
        Some('+') => "плюс ",
        Some('-' | '−') => "минус ",
        _ => "",
    };
    let int_val = int_s.parse::<u64>().unwrap_or(0);
    let (num_text, deg_word) = if let Some(frac) = frac_s {
        (ru_decimal(int_val, frac), "градуса")
    } else {
        (
            ru_cardinal(int_val, Gender::Masc),
            ru_plural(int_val, "градус", "градуса", "градусов"),
        )
    };
    let scale = match unit {
        "°F" | "℉" => " по Фаренгейту",
        _ => "",
    };
    format!("{prefix}{num_text} {deg_word}{scale}")
}

fn try_ru_unit_after(
    tail: &str,
    int_val: u64,
    frac_s: Option<&str>,
    sign: Option<char>,
) -> Option<(String, usize)> {
    let ws = tail.find(|c: char| !c.is_whitespace()).unwrap_or(tail.len());
    let u = &tail[ws..];
    let sign_prefix = match sign {
        Some('+') => "плюс ",
        Some('-' | '−') => "минус ",
        _ => "",
    };

    // Temperatures: °C, ℃, °F, ℉, °
    for sym in ["°C", "℃", "°F", "℉", "°"] {
        if let Some(rest) = u.strip_prefix(sym) {
            let next_is_letter = rest.chars().next().is_some_and(char::is_alphabetic);
            if !next_is_letter {
                let text = ru_format_temp(sign, &int_val.to_string(), frac_s, sym);
                return Some((text, ws + sym.len()));
            }
        }
    }

    // Percentage: %
    if u.starts_with('%') {
        let (num_s, word) = if let Some(frac) = frac_s {
            (ru_decimal(int_val, frac), "процента")
        } else {
            (
                ru_cardinal(int_val, Gender::Masc),
                ru_plural(int_val, "процент", "процента", "процентов"),
            )
        };
        return Some((format!("{sign_prefix}{num_s} {word}"), ws + 1));
    }

    // Suffix currencies
    if u.starts_with('$') {
        let (num_s, word) = if let Some(frac) = frac_s {
            (ru_decimal(int_val, frac), "доллара")
        } else {
            (
                ru_cardinal(int_val, Gender::Masc),
                ru_plural(int_val, "доллар", "доллара", "долларов"),
            )
        };
        return Some((format!("{sign_prefix}{num_s} {word}"), ws + 1));
    }
    if u.starts_with('€') {
        let num_s = frac_s
            .map(|f| ru_decimal(int_val, f))
            .unwrap_or_else(|| ru_cardinal(int_val, Gender::Masc));
        return Some((format!("{sign_prefix}{num_s} евро"), ws + '€'.len_utf8()));
    }
    if u.starts_with('₽') {
        let (num_s, word) = if let Some(frac) = frac_s {
            (ru_decimal(int_val, frac), "рубля")
        } else {
            (
                ru_cardinal(int_val, Gender::Masc),
                ru_plural(int_val, "рубль", "рубля", "рублей"),
            )
        };
        return Some((format!("{sign_prefix}{num_s} {word}"), ws + '₽'.len_utf8()));
    }

    // Multi-char units and currencies (check longest first!)
    let table: &[(&str, Gender, &str, &str, &str, &str)] = &[
        ("м/с", Gender::Masc, "метр в секунду", "метра в секунду", "метров в секунду", "метра в секунду"),
        ("км/ч", Gender::Masc, "километр в час", "километра в час", "километров в час", "километра в час"),
        ("кГц", Gender::Masc, "килогерц", "килогерца", "килогерц", "килогерца"),
        ("kHz", Gender::Masc, "килогерц", "килогерца", "килогерц", "килогерца"),
        ("PLN", Gender::Masc, "злотый", "злотых", "злотых", "злотого"),
        ("USD", Gender::Masc, "доллар", "доллара", "долларов", "доллара"),
        ("EUR", Gender::Masc, "евро", "евро", "евро", "евро"),
        ("RUB", Gender::Masc, "рубль", "рубля", "рублей", "рубля"),
        ("руб", Gender::Masc, "рубль", "рубля", "рублей", "рубля"),
        ("zł", Gender::Masc, "злотый", "злотых", "злотых", "злотого"),
        ("zl", Gender::Masc, "злотый", "злотых", "злотых", "злотого"),
        ("км", Gender::Masc, "километр", "километра", "километров", "километра"),
        ("см", Gender::Masc, "сантиметр", "сантиметра", "сантиметров", "сантиметра"),
        ("мм", Gender::Masc, "миллиметр", "миллиметра", "миллиметров", "миллиметра"),
        ("кг", Gender::Masc, "килограмм", "килограмма", "килограммов", "килограмма"),
        ("мс", Gender::Fem, "миллисекунда", "миллисекунды", "миллисекунд", "миллисекунды"),
        ("ms", Gender::Fem, "миллисекунда", "миллисекунды", "миллисекунд", "миллисекунды"),
        ("МБ", Gender::Masc, "мегабайт", "мегабайта", "мегабайт", "мегабайта"),
        ("MB", Gender::Masc, "мегабайт", "мегабайта", "мегабайт", "мегабайта"),
        ("ГБ", Gender::Masc, "гигабайт", "гигабайта", "гигабайт", "гигабайта"),
        ("GB", Gender::Masc, "гигабайт", "гигабайта", "гигабайт", "гигабайта"),
        ("ТБ", Gender::Masc, "терабайт", "терабайта", "терабайт", "терабайта"),
        ("TB", Gender::Masc, "терабайт", "терабайта", "терабайт", "терабайта"),
        ("КБ", Gender::Masc, "килобайт", "килобайта", "килобайт", "килобайта"),
        ("KB", Gender::Masc, "килобайт", "килобайта", "килобайт", "килобайта"),
        ("Гц", Gender::Masc, "герц", "герца", "герц", "герца"),
        ("Hz", Gender::Masc, "герц", "герца", "герц", "герца"),
    ];

    for &(unit, gender, one, few, many, dec_word) in table {
        let matched_len = if unit == "МБ" || unit == "ГБ" || unit == "ТБ" || unit == "КБ" {
            match_unit_boundary(u, unit)
        } else {
            match_unit_boundary_ci(u, unit)
        };
        if let Some(ulen) = matched_len {
            let (num_s, word) = if let Some(frac) = frac_s {
                (ru_decimal(int_val, frac), dec_word)
            } else {
                (ru_cardinal(int_val, gender), ru_plural(int_val, one, few, many))
            };
            // Swallow trailing abbreviation period on "руб." if not end of sentence? Keep period as sentence punct!
            return Some((format!("{sign_prefix}{num_s} {word}"), ws + ulen));
        }
    }
    None
}

fn try_semver(s: &str, prev: &str, is_ru: bool) -> Option<(String, usize)> {
    let (has_v, rest, v_len) = if let Some(r) = s.strip_prefix('v').or_else(|| s.strip_prefix('V')) {
        if r.starts_with(|c: char| c.is_ascii_digit()) {
            (true, r, 1usize)
        } else {
            (false, s, 0usize)
        }
    } else {
        (false, s, 0usize)
    };

    let (p1, l1) = parse_digits_prefix(rest)?;
    let r1 = rest[l1..].strip_prefix('.')?;
    let (p2, l2) = parse_digits_prefix(r1)?;
    let r2 = r1[l2..].strip_prefix('.')?;
    let (p3, l3) = parse_digits_prefix(r2)?;

    // Do not hijack DD.MM.YYYY calendar dates (`19.07.2026`).
    if !has_v && p3.len() == 4 {
        let d = p1.parse::<u32>().unwrap_or(0);
        let m = p2.parse::<u32>().unwrap_or(0);
        let y = p3.parse::<u32>().unwrap_or(0);
        if (1..=31).contains(&d) && (1..=12).contains(&m) && (1000..=2999).contains(&y) {
            return None;
        }
    }

    let consumed = v_len + l1 + 1 + l2 + 1 + l3;
    let (n1, n2, n3) = (
        p1.parse::<u64>().unwrap_or(0),
        p2.parse::<u64>().unwrap_or(0),
        p3.parse::<u64>().unwrap_or(0),
    );
    let already_has_version = matches!(prev, "версия" | "версии" | "версию" | "version");
    let spoken = if is_ru {
        let nums = format!(
            "{} {} {}",
            ru_cardinal(n1, Gender::Masc),
            ru_cardinal(n2, Gender::Masc),
            ru_cardinal(n3, Gender::Masc)
        );
        if already_has_version {
            nums
        } else {
            format!("версия {nums}")
        }
    } else {
        let nums = format!("{} {} {}", en_cardinal(n1), en_cardinal(n2), en_cardinal(n3));
        if already_has_version {
            nums
        } else {
            format!("version {nums}")
        }
    };
    Some((spoken, consumed))
}

fn try_ru_dotted_date(s: &str) -> Option<(String, usize)> {
    let (p1, l1) = parse_digits_prefix(s)?;
    let r1 = s[l1..].strip_prefix('.')?;
    let (p2, l2) = parse_digits_prefix(r1)?;
    let r2 = r1[l2..].strip_prefix('.')?;
    let (p3, l3) = parse_digits_prefix(r2)?;
    if p1.len() > 2 || p2.len() > 2 || p3.len() != 4 {
        return None;
    }
    let day = p1.parse::<u64>().ok()?;
    let month = p2.parse::<usize>().ok()?;
    let year = p3.parse::<u64>().ok()?;
    if !(1..=31).contains(&day) || !(1..=12).contains(&month) || !(1000..=2999).contains(&year) {
        return None;
    }
    let day_word = ru_ordinal(day, RuOrdForm::GenMasc, false);
    let month_word = RU_MONTHS_GEN[month - 1];
    let year_word = ru_ordinal(year, RuOrdForm::GenMasc, true);
    Some((
        format!("{day_word} {month_word} {year_word} года"),
        l1 + 1 + l2 + 1 + l3,
    ))
}

fn try_ru_iso_date(s: &str) -> Option<(String, usize)> {
    let (p1, l1) = parse_digits_prefix(s)?;
    let r1 = s[l1..].strip_prefix('-')?;
    let (p2, l2) = parse_digits_prefix(r1)?;
    let r2 = r1[l2..].strip_prefix('-')?;
    let (p3, l3) = parse_digits_prefix(r2)?;
    if p1.len() != 4 || p2.len() != 2 || p3.len() != 2 {
        return None;
    }
    let year = p1.parse::<u64>().ok()?;
    let month = p2.parse::<usize>().ok()?;
    let day = p3.parse::<u64>().ok()?;
    if !(1..=31).contains(&day) || !(1..=12).contains(&month) || !(1000..=2999).contains(&year) {
        return None;
    }
    let day_word = ru_ordinal(day, RuOrdForm::GenMasc, false);
    let month_word = RU_MONTHS_GEN[month - 1];
    let year_word = ru_ordinal(year, RuOrdForm::GenMasc, true);
    Some((
        format!("{day_word} {month_word} {year_word} года"),
        l1 + 1 + l2 + 1 + l3,
    ))
}

fn try_ru_year_month_path(s: &str) -> Option<(String, usize)> {
    let (p1, l1) = parse_digits_prefix(s)?;
    let r1 = s[l1..].strip_prefix('/')?;
    let (p2, l2) = parse_digits_prefix(r1)?;
    if p1.len() != 4 || p2.len() != 2 {
        return None;
    }
    let year = p1.parse::<u64>().ok()?;
    let month = p2.parse::<u64>().ok()?;
    if !(1000..=2999).contains(&year) || !(1..=12).contains(&month) {
        return None;
    }
    // Reject `2025/03/15`? Actually if followed by `/DD`, we only consume `YYYY/MM` or let slash pass.
    let year_word = ru_cardinal(year, Gender::Masc);
    let month_word = if month < 10 {
        format!("ноль {}", ru_cardinal(month, Gender::Masc))
    } else {
        ru_cardinal(month, Gender::Masc)
    };
    Some((format!("{year_word} {month_word}"), l1 + 1 + l2))
}

fn try_en_year_month_path(s: &str) -> Option<(String, usize)> {
    let (p1, l1) = parse_digits_prefix(s)?;
    let r1 = s[l1..].strip_prefix('/')?;
    let (p2, l2) = parse_digits_prefix(r1)?;
    if p1.len() != 4 || p2.len() != 2 {
        return None;
    }
    let year = p1.parse::<u64>().ok()?;
    let month = p2.parse::<u64>().ok()?;
    if !(1000..=2999).contains(&year) || !(1..=12).contains(&month) {
        return None;
    }
    let year_word = if (1900..=2099).contains(&year) {
        en_year(year)
    } else {
        en_cardinal(year)
    };
    let month_word = if month < 10 {
        format!("oh {}", en_cardinal(month))
    } else {
        en_cardinal(month)
    };
    Some((format!("{year_word} {month_word}"), l1 + 1 + l2))
}

fn try_ru_time_or_score(s: &str, prev: &str) -> Option<(String, usize)> {
    let (left_s, l1) = parse_digits_prefix(s)?;
    let after_colon = s[l1..].strip_prefix(':')?;
    let (right_s, l2) = parse_digits_prefix(after_colon)?;
    // Ignore HH:MM:SS? Handle gracefully if followed by another `:`? Let's only match X:Y when not followed by `:digit`.
    if after_colon[l2..]
        .strip_prefix(':')
        .is_some_and(|t| t.starts_with(|c: char| c.is_ascii_digit()))
    {
        return None;
    }
    let left = left_s.parse::<u64>().ok()?;
    let right = right_s.parse::<u64>().ok()?;
    let consumed = l1 + 1 + l2;

    let score_context = matches!(prev, "счёт" | "счет" | "счётом" | "счетом" | "стал" | "стала");
    let is_clock = !score_context
        && right_s.len() == 2
        && left <= 23
        && right <= 59
        && (left_s.len() == 2 || matches!(prev, "в" | "до" | "с" | "к" | "около" | "после"));

    let spoken = if is_clock {
        let h = ru_cardinal(left, Gender::Masc);
        let m = if right == 0 {
            "ноль ноль".to_owned()
        } else if right < 10 {
            format!("ноль {}", ru_cardinal(right, Gender::Masc))
        } else {
            ru_cardinal(right, Gender::Masc)
        };
        format!("{h} {m}")
    } else {
        format!(
            "{} {}",
            ru_cardinal(left, Gender::Masc),
            ru_cardinal(right, Gender::Masc)
        )
    };
    Some((spoken, consumed))
}

fn normalize_ru(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 32);
    let mut i = 0usize;
    let bytes = text.as_bytes();

    while i < bytes.len() {
        let rem = &text[i..];
        let ch = rem.chars().next().unwrap();

        // 1. Semver starting with `v` / `V` (at word boundary)
        if matches!(ch, 'v' | 'V') && !out.chars().last().is_some_and(is_word_char) {
            let prev = prev_word(&out);
            if let Some((spoken, len)) = try_semver(rem, &prev, true) {
                push_spaced(&mut out, &spoken);
                i += len;
                continue;
            }
        }

        // 2. Prefix currencies: `$50`, `€12,50`, `₽1000`
        if matches!(ch, '$' | '€' | '₽') {
            let after_sym = &rem[ch.len_utf8()..];
            let ws = after_sym
                .find(|c: char| !c.is_whitespace())
                .unwrap_or(after_sym.len());
            if let Some((int_s, frac_s, num_len)) = parse_num_prefix(&after_sym[ws..]) {
                let int_val = int_s.parse::<u64>().unwrap_or(0);
                let (num_text, unit) = match ch {
                    '$' => (
                        frac_s
                            .map(|f| ru_decimal(int_val, f))
                            .unwrap_or_else(|| ru_cardinal(int_val, Gender::Masc)),
                        if frac_s.is_some() {
                            "доллара"
                        } else {
                            ru_plural(int_val, "доллар", "доллара", "долларов")
                        },
                    ),
                    '€' => (
                        frac_s
                            .map(|f| ru_decimal(int_val, f))
                            .unwrap_or_else(|| ru_cardinal(int_val, Gender::Masc)),
                        "евро",
                    ),
                    _ => (
                        frac_s
                            .map(|f| ru_decimal(int_val, f))
                            .unwrap_or_else(|| ru_cardinal(int_val, Gender::Masc)),
                        if frac_s.is_some() {
                            "рубля"
                        } else {
                            ru_plural(int_val, "рубль", "рубля", "рублей")
                        },
                    ),
                };
                push_spaced(&mut out, &format!("{num_text} {unit}"));
                i += ch.len_utf8() + ws + num_len;
                continue;
            }
        }

        // 3. Signed number (`−0,7 °C`, `+5°C`, `-12`, `+10%`)
        if matches!(ch, '+' | '-' | '−') {
            let after_sign = &rem[ch.len_utf8()..];
            let prev_is_boundary = out.is_empty()
                || out
                    .chars()
                    .last()
                    .is_some_and(|c| c.is_whitespace() || matches!(c, '(' | '[' | ',' | ':' | ';' | '«' | '"'));
            let allow_sign = ch == '−' || prev_is_boundary;
            if allow_sign {
                if let Some((int_s, frac_s, num_len)) = parse_num_prefix(after_sign) {
                    let int_val = int_s.parse::<u64>().unwrap_or(0);
                    let tail = &after_sign[num_len..];
                    if let Some((spoken, unit_len)) =
                        try_ru_unit_after(tail, int_val, frac_s, Some(ch))
                    {
                        push_spaced(&mut out, &spoken);
                        i += ch.len_utf8() + num_len + unit_len;
                        continue;
                    }
                    let sign_word = if ch == '+' { "плюс" } else { "минус" };
                    let num_word = frac_s
                        .map(|f| ru_decimal(int_val, f))
                        .unwrap_or_else(|| ru_cardinal(int_val, Gender::Masc));
                    push_spaced(&mut out, &format!("{sign_word} {num_word}"));
                    i += ch.len_utf8() + num_len;
                    continue;
                }
            }
        }

        // 4. Number starting with ASCII digit
        if ch.is_ascii_digit() {
            let prev = prev_word(&out);

            // 4a. Semver (`0.18.1`)
            if let Some((spoken, len)) = try_semver(rem, &prev, true) {
                push_spaced(&mut out, &spoken);
                i += len;
                continue;
            }

            // 4b. Dotted date (`19.07.2026`), ISO date (`2026-07-19`), or `YYYY/MM` folder path (`2025/03`)
            if let Some((spoken, len)) = try_ru_dotted_date(rem).or_else(|| try_ru_iso_date(rem)) {
                push_spaced(&mut out, &spoken);
                i += len;
                continue;
            }
            if let Some((spoken, len)) = try_ru_year_month_path(rem) {
                // Replace a folder separator immediately preceding `YYYY/MM` (`Скриншоты/2025/03`)
                // with a space so TTS reads the folder name and year-month naturally.
                if out.ends_with('/') {
                    out.pop();
                    out.push(' ');
                }
                push_spaced(&mut out, &spoken);
                i += len;
                continue;
            }

            // 4c. Time or sports score (`14:30`, `09:05`, `1:0`)
            if let Some((spoken, len)) = try_ru_time_or_score(rem, &prev) {
                push_spaced(&mut out, &spoken);
                i += len;
                continue;
            }

            // 4d. Hyphenated Russian ordinals (`106-й`, `106-го`, `20-х`, `2026-м`)
            if let Some((digits_s, d_len)) = parse_digits_prefix(rem) {
                let after_d = &rem[d_len..];
                if let Some(after_dash) = after_d.strip_prefix('-') {
                    let suf_end = after_dash
                        .find(|c: char| !c.is_alphabetic())
                        .unwrap_or(after_dash.len());
                    if suf_end > 0 {
                        let suffix = &after_dash[..suf_end];
                        let after_suf = &after_dash[suf_end..];
                        let next_w = next_word_and_rest(after_suf)
                            .map(|(w, _)| w)
                            .unwrap_or_default();
                        if let Some(form) = ru_ordinal_form_from_suffix(suffix, &prev, &next_w) {
                            let val = digits_s.parse::<u64>().unwrap_or(0);
                            let is_year = matches!(
                                next_w.to_lowercase().as_str(),
                                "год" | "года" | "году" | "годом" | "годы" | "годах" | "годов"
                            );
                            let ord = ru_ordinal(val, form, is_year);
                            push_spaced(&mut out, &ord);
                            i += d_len + 1 + suf_end;
                            continue;
                        }
                    }
                }
            }

            // 4e. Russian spoken dates: `19 июля 2026 года`, `19 июля 2026`, `19 июля`
            if let Some((day_s, d_len)) = parse_digits_prefix(rem) {
                if let Ok(day) = day_s.parse::<u64>() {
                    if (1..=31).contains(&day) {
                        let after_day = &rem[d_len..];
                        if let Some((month_w, m_consumed)) = next_word_and_rest(after_day) {
                            if is_ru_month_gen(&month_w) {
                                let day_ord = ru_ordinal(day, RuOrdForm::GenMasc, false);
                                let after_month = &after_day[m_consumed..];
                                let ws_y = after_month
                                    .find(|c: char| !c.is_whitespace())
                                    .unwrap_or(after_month.len());
                                if let Some((year_s, y_len)) =
                                    parse_digits_prefix(&after_month[ws_y..])
                                {
                                    if year_s.len() == 4 {
                                        if let Ok(year) = year_s.parse::<u64>() {
                                            if (1000..=2999).contains(&year) {
                                                let year_ord =
                                                    ru_ordinal(year, RuOrdForm::GenMasc, true);
                                                let after_year = &after_month[ws_y + y_len..];
                                                let (extra, tail_word) =
                                                    if let Some((w, w_len)) =
                                                        next_word_and_rest(after_year)
                                                    {
                                                        if matches!(
                                                            w.to_lowercase().as_str(),
                                                            "года" | "г"
                                                        ) {
                                                            (w_len, "года")
                                                        } else {
                                                            (0, "года")
                                                        }
                                                    } else {
                                                        (0, "года")
                                                    };
                                                push_spaced(
                                                    &mut out,
                                                    &format!(
                                                        "{day_ord} {month_w} {year_ord} {tail_word}"
                                                    ),
                                                );
                                                i += d_len + m_consumed + ws_y + y_len + extra;
                                                continue;
                                            }
                                        }
                                    }
                                }
                                push_spaced(&mut out, &format!("{day_ord} {month_w}"));
                                i += d_len + m_consumed;
                                continue;
                            }
                        }
                    }
                }
            }

            // 4f. Years with `год / года / году`: `в 2026 году`, `2026 года`, `2026 год`
            if let Some((year_s, y_len)) = parse_digits_prefix(rem) {
                if year_s.len() == 4 {
                    if let Ok(year) = year_s.parse::<u64>() {
                        if (1000..=2999).contains(&year) {
                            let after_y = &rem[y_len..];
                            if let Some((next_w, n_consumed)) = next_word_and_rest(after_y) {
                                let nl = next_w.to_lowercase();
                                let form = match nl.as_str() {
                                    "году" => Some(RuOrdForm::PrepMasc),
                                    "года" => Some(RuOrdForm::GenMasc),
                                    "год" => Some(RuOrdForm::NomMasc),
                                    "годом" => Some(RuOrdForm::InsMasc),
                                    _ => None,
                                };
                                if let Some(f) = form {
                                    let ord = ru_ordinal(year, f, true);
                                    push_spaced(&mut out, &format!("{ord} {next_w}"));
                                    i += y_len + n_consumed;
                                    continue;
                                }
                            }
                        }
                    }
                }
            }

            // 4g. Ranges (`10–15`, `2-3`, `10—15`) — read without "минус"!
            if let Some((a_int, a_frac, a_len)) = parse_num_prefix(rem) {
                let after_a = &rem[a_len..];
                if let Some(dash_ch) = after_a.chars().next().filter(|&c| is_dash(c)) {
                    let after_dash = &after_a[dash_ch.len_utf8()..];
                    if let Some((b_int, b_frac, b_len)) = parse_num_prefix(after_dash) {
                        let a_val = a_int.parse::<u64>().unwrap_or(0);
                        let b_val = b_int.parse::<u64>().unwrap_or(0);
                        let a_word = a_frac
                            .map(|f| ru_decimal(a_val, f))
                            .unwrap_or_else(|| ru_cardinal(a_val, Gender::Masc));
                        let tail = &after_dash[b_len..];
                        if let Some((b_with_unit, unit_len)) =
                            try_ru_unit_after(tail, b_val, b_frac, None)
                        {
                            push_spaced(&mut out, &format!("{a_word} {b_with_unit}"));
                            i += a_len + dash_ch.len_utf8() + b_len + unit_len;
                            continue;
                        }
                        let b_word = b_frac
                            .map(|f| ru_decimal(b_val, f))
                            .unwrap_or_else(|| ru_cardinal(b_val, Gender::Masc));
                        push_spaced(&mut out, &format!("{a_word} {b_word}"));
                        i += a_len + dash_ch.len_utf8() + b_len;
                        continue;
                    }
                }
            }

            // 4h. General number (integer or decimal) with optional trailing unit / currency / %
            if let Some((int_s, frac_s, num_len)) = parse_num_prefix(rem) {
                let int_val = int_s.parse::<u64>().unwrap_or(0);
                let tail = &rem[num_len..];
                if let Some((spoken, unit_len)) = try_ru_unit_after(tail, int_val, frac_s, None) {
                    push_spaced(&mut out, &spoken);
                    i += num_len + unit_len;
                    continue;
                }
                let spoken = if let Some(frac) = frac_s {
                    ru_decimal(int_val, frac)
                } else {
                    ru_cardinal(int_val, Gender::Masc)
                };
                push_spaced(&mut out, &spoken);
                i += num_len;
                // Add separating space if immediately followed by a letter (e.g., `Qwen3a`)
                if rem[num_len..].chars().next().is_some_and(is_word_char) {
                    out.push(' ');
                }
                continue;
            }
        }

        out.push(ch);
        i += ch.len_utf8();
    }

    collapse_spaces(&out)
}

// ============================================================================
// English grammar tables & normalizer
// ============================================================================

fn en_under_1000(n: u64) -> String {
    const ONES: [&str; 20] = [
        "", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
        "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
        "nineteen",
    ];
    const TENS: [&str; 10] = [
        "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    ];

    let mut parts: Vec<String> = Vec::new();
    let h = (n / 100) as usize;
    let rem = (n % 100) as usize;
    if h > 0 {
        parts.push(format!("{} hundred", ONES[h]));
    }
    if rem >= 20 {
        let t = rem / 10;
        let o = rem % 10;
        if o > 0 {
            parts.push(format!("{}-{}", TENS[t], ONES[o]));
        } else {
            parts.push(TENS[t].to_owned());
        }
    } else if rem > 0 {
        parts.push(ONES[rem].to_owned());
    }
    parts.join(" ")
}

fn en_cardinal(n: u64) -> String {
    if n == 0 {
        return "zero".into();
    }
    if n >= 1_000_000_000 {
        return n
            .to_string()
            .chars()
            .map(|c| en_cardinal(u64::from(c.to_digit(10).unwrap_or(0))))
            .collect::<Vec<_>>()
            .join(" ");
    }
    let mut parts: Vec<String> = Vec::new();
    let millions = n / 1_000_000;
    let thousands = (n / 1_000) % 1_000;
    let rest = n % 1_000;
    if millions > 0 {
        parts.push(format!("{} million", en_under_1000(millions)));
    }
    if thousands > 0 {
        parts.push(format!("{} thousand", en_under_1000(thousands)));
    }
    if rest > 0 {
        parts.push(en_under_1000(rest));
    }
    parts.join(" ")
}

fn en_ordinal(n: u64) -> String {
    let base = en_cardinal(n);
    if let Some((head, tail)) = base.rsplit_once('-') {
        return format!("{head}-{}", en_ordinal_word(tail));
    }
    if let Some((head, tail)) = base.rsplit_once(' ') {
        return format!("{head} {}", en_ordinal_word(tail));
    }
    en_ordinal_word(&base)
}

fn en_ordinal_word(word: &str) -> String {
    match word {
        "one" => "first".into(),
        "two" => "second".into(),
        "three" => "third".into(),
        "five" => "fifth".into(),
        "eight" => "eighth".into(),
        "nine" => "ninth".into(),
        "twelve" => "twelfth".into(),
        w if w.ends_with('y') => format!("{}ieth", &w[..w.len() - 1]),
        w => format!("{w}th"),
    }
}

fn en_year(year: u64) -> String {
    if (2000..=2009).contains(&year) {
        return en_cardinal(year);
    }
    let hi = year / 100;
    let lo = year % 100;
    if lo == 0 {
        format!("{} hundred", en_cardinal(hi))
    } else if lo < 10 {
        format!("{} oh {}", en_cardinal(hi), en_cardinal(lo))
    } else {
        format!("{} {}", en_cardinal(hi), en_cardinal(lo))
    }
}

fn en_decimal(int_val: u64, frac_str: &str) -> String {
    let int_word = en_cardinal(int_val);
    let frac_words = frac_str
        .chars()
        .map(|c| en_cardinal(u64::from(c.to_digit(10).unwrap_or(0))))
        .collect::<Vec<_>>()
        .join(" ");
    format!("{int_word} point {frac_words}")
}

fn try_en_unit_after(
    tail: &str,
    int_val: u64,
    frac_s: Option<&str>,
    sign: Option<char>,
) -> Option<(String, usize)> {
    let ws = tail.find(|c: char| !c.is_whitespace()).unwrap_or(tail.len());
    let u = &tail[ws..];
    let sign_prefix = match sign {
        Some('+') => "plus ",
        Some('-' | '−') => "minus ",
        _ => "",
    };
    let num_s = frac_s
        .map(|f| en_decimal(int_val, f))
        .unwrap_or_else(|| en_cardinal(int_val));
    let is_one = frac_s.is_none() && int_val == 1;

    for sym in ["°C", "℃", "°F", "℉", "°"] {
        if let Some(rest) = u.strip_prefix(sym) {
            if !rest.chars().next().is_some_and(char::is_alphabetic) {
                let deg = if is_one { "degree" } else { "degrees" };
                let scale = match sym {
                    "°C" | "℃" => " Celsius",
                    "°F" | "℉" => " Fahrenheit",
                    _ => "",
                };
                return Some((format!("{sign_prefix}{num_s} {deg}{scale}"), ws + sym.len()));
            }
        }
    }

    if u.starts_with('%') {
        return Some((format!("{sign_prefix}{num_s} percent"), ws + 1));
    }
    if u.starts_with('$') {
        let word = if is_one { "dollar" } else { "dollars" };
        return Some((format!("{sign_prefix}{num_s} {word}"), ws + 1));
    }
    if u.starts_with('€') {
        let word = if is_one { "euro" } else { "euros" };
        return Some((format!("{sign_prefix}{num_s} {word}"), ws + '€'.len_utf8()));
    }
    if u.starts_with('£') {
        let word = if is_one { "pound" } else { "pounds" };
        return Some((format!("{sign_prefix}{num_s} {word}"), ws + '£'.len_utf8()));
    }

    let table: &[(&str, &str, &str)] = &[
        ("m/s", "meter per second", "meters per second"),
        ("km/h", "kilometer per hour", "kilometers per hour"),
        ("mph", "mile per hour", "miles per hour"),
        ("kHz", "kilohertz", "kilohertz"),
        ("Hz", "hertz", "hertz"),
        ("ms", "millisecond", "milliseconds"),
        ("km", "kilometer", "kilometers"),
        ("cm", "centimeter", "centimeters"),
        ("mm", "millimeter", "millimeters"),
        ("kg", "kilogram", "kilograms"),
        ("MB", "megabyte", "megabytes"),
        ("GB", "gigabyte", "gigabytes"),
        ("TB", "terabyte", "terabytes"),
        ("KB", "kilobyte", "kilobytes"),
        ("zł", "zloty", "zloty"),
        ("PLN", "zloty", "zloty"),
    ];
    for &(unit, sing, plur) in table {
        if let Some(ulen) = match_unit_boundary_ci(u, unit) {
            let word = if is_one { sing } else { plur };
            return Some((format!("{sign_prefix}{num_s} {word}"), ws + ulen));
        }
    }
    None
}

fn normalize_en(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 32);
    let mut i = 0usize;
    let bytes = text.as_bytes();

    while i < bytes.len() {
        let rem = &text[i..];
        let ch = rem.chars().next().unwrap();

        // 1. Semver starting with `v`
        if matches!(ch, 'v' | 'V') && !out.chars().last().is_some_and(is_word_char) {
            let prev = prev_word(&out);
            if let Some((spoken, len)) = try_semver(rem, &prev, false) {
                push_spaced(&mut out, &spoken);
                i += len;
                continue;
            }
        }

        // 2. Prefix currencies: `$50`, `€12.50`, `£10`
        if matches!(ch, '$' | '€' | '£') {
            let after_sym = &rem[ch.len_utf8()..];
            let ws = after_sym
                .find(|c: char| !c.is_whitespace())
                .unwrap_or(after_sym.len());
            if let Some((int_s, frac_s, num_len)) = parse_num_prefix(&after_sym[ws..]) {
                let int_val = int_s.parse::<u64>().unwrap_or(0);
                let is_one = frac_s.is_none() && int_val == 1;
                let num_text = frac_s
                    .map(|f| en_decimal(int_val, f))
                    .unwrap_or_else(|| en_cardinal(int_val));
                let unit = match ch {
                    '$' => if is_one { "dollar" } else { "dollars" },
                    '€' => if is_one { "euro" } else { "euros" },
                    _ => if is_one { "pound" } else { "pounds" },
                };
                push_spaced(&mut out, &format!("{num_text} {unit}"));
                i += ch.len_utf8() + ws + num_len;
                continue;
            }
        }

        // 3. Signed numbers (`-1°C`, `+5`, `-3.5`)
        if matches!(ch, '+' | '-' | '−') {
            let after_sign = &rem[ch.len_utf8()..];
            let prev_is_boundary = out.is_empty()
                || out
                    .chars()
                    .last()
                    .is_some_and(|c| c.is_whitespace() || matches!(c, '(' | '[' | ',' | ':' | ';' | '"'));
            let allow_sign = ch == '−' || prev_is_boundary;
            if allow_sign {
                if let Some((int_s, frac_s, num_len)) = parse_num_prefix(after_sign) {
                    let int_val = int_s.parse::<u64>().unwrap_or(0);
                    let tail = &after_sign[num_len..];
                    if let Some((spoken, unit_len)) =
                        try_en_unit_after(tail, int_val, frac_s, Some(ch))
                    {
                        push_spaced(&mut out, &spoken);
                        i += ch.len_utf8() + num_len + unit_len;
                        continue;
                    }
                    let sign_word = if ch == '+' { "plus" } else { "minus" };
                    let num_word = frac_s
                        .map(|f| en_decimal(int_val, f))
                        .unwrap_or_else(|| en_cardinal(int_val));
                    push_spaced(&mut out, &format!("{sign_word} {num_word}"));
                    i += ch.len_utf8() + num_len;
                    continue;
                }
            }
        }

        // 4. Number starting with ASCII digit
        if ch.is_ascii_digit() {
            let prev = prev_word(&out);

            // 4a. Semver (`0.18.1`) or `YYYY/MM` folder path (`2025/03`)
            if let Some((spoken, len)) = try_semver(rem, &prev, false) {
                push_spaced(&mut out, &spoken);
                i += len;
                continue;
            }
            if let Some((spoken, len)) = try_en_year_month_path(rem) {
                if out.ends_with('/') {
                    out.pop();
                    out.push(' ');
                }
                push_spaced(&mut out, &spoken);
                i += len;
                continue;
            }

            // 4b. Time or score (`14:30`, `09:05`, `1:0`)
            if let Some((left_s, l1)) = parse_digits_prefix(rem) {
                if let Some(after_colon) = rem[l1..].strip_prefix(':') {
                    if let Some((right_s, l2)) = parse_digits_prefix(after_colon) {
                        if !after_colon[l2..]
                            .strip_prefix(':')
                            .is_some_and(|t| t.starts_with(|c: char| c.is_ascii_digit()))
                        {
                            let left = left_s.parse::<u64>().unwrap_or(0);
                            let right = right_s.parse::<u64>().unwrap_or(0);
                            let spoken = if right_s.len() == 2 && left <= 23 && right <= 59 {
                                if right == 0 {
                                    format!("{} hundred", en_cardinal(left))
                                } else if right < 10 {
                                    format!("{} oh {}", en_cardinal(left), en_cardinal(right))
                                } else {
                                    format!("{} {}", en_cardinal(left), en_cardinal(right))
                                }
                            } else {
                                format!("{} {}", en_cardinal(left), en_cardinal(right))
                            };
                            push_spaced(&mut out, &spoken);
                            i += l1 + 1 + l2;
                            continue;
                        }
                    }
                }
            }

            // 4c. English ordinals (`1st`, `2nd`, `3rd`, `21st`, `106th`)
            if let Some((digits_s, d_len)) = parse_digits_prefix(rem) {
                let tail = &rem[d_len..];
                for suf in ["st", "nd", "rd", "th"] {
                    if let Some(ulen) = match_unit_boundary_ci(tail, suf) {
                        let val = digits_s.parse::<u64>().unwrap_or(0);
                        push_spaced(&mut out, &en_ordinal(val));
                        i += d_len + ulen;
                        break;
                    }
                }
                if i != text.len() - rem.len() {
                    continue;
                }
            }

            // 4d. Ranges (`10–15`, `2-3`)
            if let Some((a_int, a_frac, a_len)) = parse_num_prefix(rem) {
                let after_a = &rem[a_len..];
                if let Some(dash_ch) = after_a.chars().next().filter(|&c| is_dash(c)) {
                    let after_dash = &after_a[dash_ch.len_utf8()..];
                    if let Some((b_int, b_frac, b_len)) = parse_num_prefix(after_dash) {
                        let a_val = a_int.parse::<u64>().unwrap_or(0);
                        let b_val = b_int.parse::<u64>().unwrap_or(0);
                        let a_word = a_frac
                            .map(|f| en_decimal(a_val, f))
                            .unwrap_or_else(|| en_cardinal(a_val));
                        let tail = &after_dash[b_len..];
                        if let Some((b_with_unit, unit_len)) =
                            try_en_unit_after(tail, b_val, b_frac, None)
                        {
                            push_spaced(&mut out, &format!("{a_word} to {b_with_unit}"));
                            i += a_len + dash_ch.len_utf8() + b_len + unit_len;
                            continue;
                        }
                        let b_word = b_frac
                            .map(|f| en_decimal(b_val, f))
                            .unwrap_or_else(|| en_cardinal(b_val));
                        push_spaced(&mut out, &format!("{a_word} to {b_word}"));
                        i += a_len + dash_ch.len_utf8() + b_len;
                        continue;
                    }
                }
            }

            // 4e. Numbers with units / currencies / % or standalone years / decimals / cardinals
            if let Some((int_s, frac_s, num_len)) = parse_num_prefix(rem) {
                let int_val = int_s.parse::<u64>().unwrap_or(0);
                let tail = &rem[num_len..];
                if let Some((spoken, unit_len)) = try_en_unit_after(tail, int_val, frac_s, None) {
                    push_spaced(&mut out, &spoken);
                    i += num_len + unit_len;
                    continue;
                }
                let spoken = if let Some(frac) = frac_s {
                    en_decimal(int_val, frac)
                } else if int_s.len() == 4 && (1900..=2099).contains(&int_val) {
                    en_year(int_val)
                } else {
                    en_cardinal(int_val)
                };
                push_spaced(&mut out, &spoken);
                i += num_len;
                if rem[num_len..].chars().next().is_some_and(is_word_char) {
                    out.push(' ');
                }
                continue;
            }
        }

        out.push(ch);
        i += ch.len_utf8();
    }

    collapse_spaces(&out)
}

fn collapse_spaces(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_space = false;
    for ch in s.trim().chars() {
        if ch.is_whitespace() {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_no_digits(s: &str) {
        assert!(
            !s.chars().any(|c| c.is_ascii_digit()),
            "Normalized speech text must contain zero ASCII digits, got: {s:?}"
        );
    }

    #[test]
    fn ru_cardinals_gender_and_plurals() {
        assert_eq!(normalize_for_speech("0", "ru"), "ноль.");
        assert_eq!(normalize_for_speech("1000", "ru"), "одна тысяча.");
        assert_eq!(normalize_for_speech("2000", "ru"), "две тысячи.");
        assert_eq!(normalize_for_speech("5000", "ru"), "пять тысяч.");
        assert_eq!(normalize_for_speech("1000000", "ru"), "один миллион.");
        assert_eq!(normalize_for_speech("2000000", "ru"), "два миллиона.");
        assert_eq!(normalize_for_speech("5000000", "ru"), "пять миллионов.");
        assert_eq!(
            normalize_for_speech("1234567", "ru"),
            "один миллион двести тридцать четыре тысячи пятьсот шестьдесят семь."
        );
    }

    #[test]
    fn ru_desktop_file_counts_and_year_month_paths() {
        let desktop = "На рабочем столе 499 файлов, из них 432 скриншота с 2023 года — разложу по папкам «Скриншоты/2025/03» и 2025/11.";
        let out = normalize_for_speech(desktop, "ru");
        assert_no_digits(&out);
        assert!(out.contains("четыреста девяносто девять файлов"), "got {out}");
        assert!(out.contains("четыреста тридцать два скриншота"), "got {out}");
        assert!(out.contains("с две тысячи двадцать третьего года"), "got {out}");
        assert!(out.contains("«Скриншоты две тысячи двадцать пять ноль три»"), "got {out}");
        assert!(out.contains("две тысячи двадцать пять одиннадцать"), "got {out}");
    }

    #[test]
    fn ru_signed_temperatures_and_decimals() {
        assert_eq!(
            normalize_for_speech("Сейчас во Вроцлаве −0,7 °C, пасмурно.", "ru"),
            "Сейчас во Вроцлаве минус ноль целых семь десятых градуса, пасмурно."
        );
        assert_eq!(
            normalize_for_speech("+5°C", "ru"),
            "плюс пять градусов."
        );
        assert_eq!(
            normalize_for_speech("-12°C", "ru"),
            "минус двенадцать градусов."
        );
        assert_eq!(
            normalize_for_speech("+1°C и −2°C", "ru"),
            "плюс один градус и минус два градуса."
        );
        assert_eq!(
            normalize_for_speech("0,5 и 3.14", "ru"),
            "ноль целых пять десятых и три целых четырнадцать сотых."
        );
        assert_eq!(
            normalize_for_speech("1,1 и 2,2", "ru"),
            "одна целая одна десятая и две целых две десятых."
        );
    }

    #[test]
    fn ru_dates_years_and_fifa_2026_sentence() {
        let fifa = "19 июля 2026 года Испания победила со счётом 1:0, забив на 106-й минуте.";
        let out = normalize_for_speech(fifa, "ru");
        assert_eq!(
            out,
            "девятнадцатого июля две тысячи двадцать шестого года Испания победила со счётом один ноль, забив на сто шестой минуте."
        );
        assert_no_digits(&out);

        assert_eq!(
            normalize_for_speech("19 июля 2026", "ru"),
            "девятнадцатого июля две тысячи двадцать шестого года."
        );
        assert_eq!(
            normalize_for_speech("в 2026 году", "ru"),
            "в две тысячи двадцать шестом году."
        );
        assert_eq!(
            normalize_for_speech("2026 год", "ru"),
            "две тысячи двадцать шестой год."
        );
        assert_eq!(
            normalize_for_speech("19.07.2026", "ru"),
            "девятнадцатого июля две тысячи двадцать шестого года."
        );
    }

    #[test]
    fn ru_hyphenated_ordinals() {
        assert_eq!(normalize_for_speech("106-й этаж", "ru"), "сто шестой этаж.");
        assert_eq!(normalize_for_speech("на 5-й минуте", "ru"), "на пятой минуте.");
        assert_eq!(normalize_for_speech("5-й этаж", "ru"), "пятый этаж.");
        assert_eq!(normalize_for_speech("106-я строка", "ru"), "сто шестая строка.");
        assert_eq!(normalize_for_speech("106-е место", "ru"), "сто шестое место.");
        assert_eq!(normalize_for_speech("106-го игрока", "ru"), "сто шестого игрока.");
        assert_eq!(normalize_for_speech("в 106-м доме", "ru"), "в сто шестом доме.");
        assert_eq!(normalize_for_speech("в 20-х числах", "ru"), "в двадцатых числах.");
    }

    #[test]
    fn ru_time_scores_and_ranges() {
        assert_eq!(normalize_for_speech("в 14:30", "ru"), "в четырнадцать тридцать.");
        assert_eq!(normalize_for_speech("в 09:05", "ru"), "в девять ноль пять.");
        assert_eq!(normalize_for_speech("счёт 2:1 и 3:2", "ru"), "счёт два один и три два.");
        let range = normalize_for_speech("Температура 10–15 градусов, ждём 2-3 минуты.", "ru");
        assert_eq!(range, "Температура десять пятнадцать градусов, ждём два три минуты.");
        assert!(!range.contains("минус"), "range dash must never become 'минус'");
        assert_no_digits(&range);
    }

    #[test]
    fn ru_percentages_currencies_units_and_semver() {
        assert_eq!(
            normalize_for_speech("Вероятность 93%, 1%, 2%.", "ru"),
            "Вероятность девяносто три процента, один процент, два процента."
        );
        assert_eq!(
            normalize_for_speech("$50, 50$, €20, 100₽, 250 zł, 1 PLN", "ru"),
            "пятьдесят долларов, пятьдесят долларов, двадцать евро, сто рублей, двести пятьдесят злотых, один злотый."
        );
        assert_eq!(
            normalize_for_speech("Ветер 5 м/с, скорость 120 км/ч, вес 2 кг, файл 28 МБ, модель 1,2 ГБ, 24 кГц, 45 мс.", "ru"),
            "Ветер пять метров в секунду, скорость сто двадцать километров в час, вес два килограмма, файл двадцать восемь мегабайт, модель одна целая две десятых гигабайта, двадцать четыре килогерца, сорок пять миллисекунд."
        );
        assert_eq!(
            normalize_for_speech("Установлен speech.cpp v0.18.1 и 0.18.1.", "ru"),
            "Установлен speech.cpp версия ноль восемнадцать один и версия ноль восемнадцать один."
        );
    }

    #[test]
    fn ru_stress_sentence_has_zero_digits_and_keeps_english_words() {
        let stress = "19 июля 2026 года в 14:30 при −0,7 °C и ветре 5 м/с счёт стал 1:0 на 106-й минуте, вероятность 93%, билет стоил 250 zł. Telegram ok.";
        let out = normalize_for_speech(stress, "ru");
        assert_no_digits(&out);
        assert!(out.contains("девятнадцатого июля две тысячи двадцать шестого года"));
        assert!(out.contains("четырнадцать тридцать"));
        assert!(out.contains("минус ноль целых семь десятых градуса"));
        assert!(out.contains("пять метров в секунду"));
        assert!(out.contains("один ноль"));
        assert!(out.contains("на сто шестой минуте"));
        assert!(out.contains("девяносто три процента"));
        assert!(out.contains("двести пятьдесят злотых"));
        assert!(out.contains("Telegram ok."));
    }

    #[test]
    fn en_full_normalization_covers_all_categories() {
        let s = "On the 21st in 2026 at 14:30 (and 1999), it is -1°C with 93% rain, 3.5 m/s wind, $50 ticket, 1st place, 2nd try, 3rd lap, 10–15 minutes, v0.18.1.";
        let out = normalize_for_speech(s, "en");
        assert_no_digits(&out);
        assert!(out.contains("twenty-first"));
        assert!(out.contains("twenty twenty-six"));
        assert!(out.contains("fourteen thirty"));
        assert!(out.contains("nineteen ninety-nine"));
        assert!(out.contains("minus one degree Celsius"));
        assert!(out.contains("ninety-three percent"));
        assert!(out.contains("three point five meters per second"));
        assert!(out.contains("fifty dollars"));
        assert!(out.contains("first place, second try, third lap"));
        assert!(out.contains("ten to fifteen minutes"));
        assert!(out.contains("version zero eighteen one"));
    }

    #[tokio::test]
    #[ignore = "live Qwen3-TTS + sherpa-onnx round-trip on number-heavy Russian stress sentence"]
    async fn live_qwen_stress_sentence_roundtrip() {
        use crate::audio::qwen_tts::{QwenTtsProvider, QWEN_SAMPLE_RATE};
        use crate::audio::stt::Whisper;
        use crate::audio::tts::TtsProvider;
        use crate::config::AudioConfig;
        use crate::models::{Models, WHISPER};
        use crate::state::CancellationToken;
        use std::sync::{atomic::AtomicBool, Arc};
        use std::time::Instant;

        let raw = "19 июля 2026 года в 14:30 при −0,7 °C и ветре 5 м/с счёт стал 1:0 на 106-й минуте, вероятность 93%, билет стоил 250 zł.";
        let normalized = normalize_for_speech(raw, "ru");
        assert_no_digits(&normalized);
        eprintln!("RAW:        {raw}");
        eprintln!("NORMALIZED: {normalized}");

        let cfg = AudioConfig::default();
        let qwen = QwenTtsProvider::from_config(&cfg);
        // Warm Metal pipeline & KV buffers with a normal-length sentence first.
        let _ = qwen
            .synthesize(
                "Сейчас во Вроцлаве пасмурно, без осадков, ветер слабый, около одного градуса.",
                crate::audio::tts::Language::Russian,
                1.0,
                CancellationToken::new(),
            )
            .await
            .expect("warm up qwen");

        // Measure warm TTFA on a normal sentence (<80ms) AND on the 270-char stress sentence.
        let t_norm = Instant::now();
        let mut short_ttfa_ms: Option<u128> = None;
        qwen.stream_pcm_with_hooks(
            "Во Вроцлаве −0,7 °C и ветер 5 м/с.",
            None,
            crate::audio::tts::Language::Russian,
            CancellationToken::new(),
            || {},
            || {
                short_ttfa_ms = Some(t_norm.elapsed().as_millis());
            },
            |_| true,
        )
        .await
        .expect("qwen synth normal sentence");
        let short_ttfa = short_ttfa_ms.expect("normal sentence must emit audio");

        let t0 = Instant::now();
        let mut first_chunk_ms: Option<u128> = None;
        let mut pcm_24k = Vec::new();
        qwen.stream_pcm_with_hooks(
            raw,
            None,
            crate::audio::tts::Language::Russian,
            CancellationToken::new(),
            || {},
            || {
                first_chunk_ms = Some(t0.elapsed().as_millis());
            },
            |chunk| {
                pcm_24k.extend_from_slice(chunk);
                true
            },
        )
        .await
        .expect("qwen synth stress sentence");
        let total_ms = t0.elapsed().as_millis();
        qwen.shutdown().await;

        let ttfa_ms = first_chunk_ms.expect("must receive audio chunks");
        let rms = crate::audio::capture::rms(&pcm_24k);
        let peak = pcm_24k.iter().fold(0.0_f32, |m, &s| m.max(s.abs()));
        let dur_s = pcm_24k.len() as f64 / f64::from(QWEN_SAMPLE_RATE);

        // Resample 24k -> 16k and transcribe via sherpa-onnx Whisper.
        let mut resampler = crate::audio::capture::Resampler::new(QWEN_SAMPLE_RATE, 16_000);
        let mut pcm_16k = Vec::with_capacity(pcm_24k.len() * 2 / 3 + 16);
        for &s in &pcm_24k {
            resampler.push(s, |v| pcm_16k.push(v));
        }

        let models = Models::from_config();
        let whisper = Whisper::open(&models.file(WHISPER).expect("whisper"), "auto").expect("open whisper");
        let transcript = whisper
            .transcribe(&pcm_16k, &cfg.initial_prompt, Arc::new(AtomicBool::new(false)))
            .expect("whisper transcribe");

        eprintln!(
            "STRESS RESULT:\n  warm_normal_ttfa_ms={short_ttfa} stress_ttfa_ms={ttfa_ms} total_ms={total_ms} dur={dur_s:.2}s rms={rms:.4} peak={peak:.4}\n  whisper_transcript={transcript:?}"
        );
        assert!(short_ttfa < 80, "warm normal TTFA should be <80ms, got {short_ttfa}ms");
        assert!(ttfa_ms < 250, "270-char stress TTFA should be <250ms, got {ttfa_ms}ms");
        assert!(rms > 0.01 && peak <= 1.0, "clean audio stats required");
        assert!(transcript.contains("2026") && transcript.contains("93") && transcript.contains("250"));
    }

    #[test]
    fn strips_markdown_collapses_ellipses_and_cleans_dashes_and_parentheses() {
        let out = normalize_for_speech("**Готово...** \u{2014} `файл` (черновик) #ok", "ru");
        assert!(!out.contains('*'), "got {out}");
        assert!(!out.contains('`'), "got {out}");
        assert!(!out.contains('(') && !out.contains(')'), "got {out}");
        assert!(!out.contains("..."), "got {out}");
        assert!(!out.contains('\u{2014}'), "got {out}");
        assert!(out.ends_with('.'), "got {out}");
        assert_eq!(normalize_for_speech("# Заголовок\n> цитата", "ru"), "Заголовок цитата.");
        assert_eq!(normalize_for_speech("Открыл Dia", "ru"), "Открыл Dia.");
        assert_eq!(normalize_for_speech("Done", "en"), "Done.");
        assert_eq!(normalize_for_speech("Готово!", "ru"), "Готово!");
        assert_eq!(normalize_for_speech("Привет", "ru"), "Привет.");
    }
}
