use anyhow::{bail, Context, Result};
use chrono::{DateTime, Local, NaiveDate, TimeZone, Utc};
use serde_json::{json, Value};

use crate::hud::{new_card_id, AgendaGroup, AgendaSlot, Card, CardBody, ListRow};
use crate::os::context::{CalendarEvent, NativeContext, Reminder};
use crate::tools::Output;

const MAX_SPAN_DAYS: i64 = 90;

pub fn parse_range(from_raw: &str, to_raw: &str) -> Result<(DateTime<Utc>, DateTime<Utc>)> {
    let from = parse_bound(from_raw, false)?;
    let to = parse_bound(to_raw, true)?;
    if to <= from {
        bail!("Calendar end time must be after start time");
    }
    if (to - from).num_days() > MAX_SPAN_DAYS {
        bail!("Calendar range cannot exceed {MAX_SPAN_DAYS} days");
    }
    Ok((from, to))
}

fn parse_bound(raw: &str, end_of_day: bool) -> Result<DateTime<Utc>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("Provide an ISO-8601 date or timestamp");
    }
    let today = Local::now().date_naive();
    match trimmed.to_ascii_lowercase().as_str() {
        "now" => return Ok(Utc::now()),
        "today" => return local_day_bound(today, end_of_day),
        "tomorrow" => {
            let next = today
                .succ_opt()
                .context("Could not compute tomorrow's date")?;
            return local_day_bound(next, end_of_day);
        }
        "yesterday" => {
            let prev = today
                .pred_opt()
                .context("Could not compute yesterday's date")?;
            return local_day_bound(prev, end_of_day);
        }
        _ => {}
    }
    if let Ok(dt) = DateTime::parse_from_rfc3339(trimmed) {
        return Ok(dt.with_timezone(&Utc));
    }
    if let Ok(date) = NaiveDate::parse_from_str(trimmed, "%Y-%m-%d") {
        return local_day_bound(date, end_of_day);
    }
    bail!("Use an ISO-8601 date (YYYY-MM-DD) or RFC3339 timestamp for calendar bounds")
}

fn local_day_bound(date: NaiveDate, end_of_day: bool) -> Result<DateTime<Utc>> {
    let naive = if end_of_day {
        date.and_hms_opt(23, 59, 59)
    } else {
        date.and_hms_opt(0, 0, 0)
    }
    .context("Invalid calendar date")?;
    let local = Local
        .from_local_datetime(&naive)
        .earliest()
        .or_else(|| Local.from_local_datetime(&naive).latest())
        .context("Could not resolve local calendar timestamp")?;
    Ok(local.with_timezone(&Utc))
}

pub async fn get_events(from: DateTime<Utc>, to: DateTime<Utc>) -> Result<Output> {
    let events = tokio::task::spawn_blocking(move || crate::os::current().events(from, to)).await??;
    Ok(format_events_output(&events, Local::now().date_naive()))
}

pub async fn get_reminders(include_completed: bool) -> Result<Output> {
    let reminders =
        tokio::task::spawn_blocking(move || crate::os::current().reminders(include_completed))
            .await??;
    Ok(format_reminders_output(&reminders, Local::now().date_naive()))
}

pub fn format_events_output(events: &[CalendarEvent], today: NaiveDate) -> Output {
    let payload: Vec<Value> = events
        .iter()
        .map(|ev| {
            let start_local = ev.start.with_timezone(&Local);
            let end_local = ev.end.with_timezone(&Local);
            json!({
                "title": ev.title,
                "start": start_local.to_rfc3339(),
                "end": end_local.to_rfc3339(),
                "all_day": ev.all_day,
                "location": ev.location,
                "notes": ev.notes,
            })
        })
        .collect();
    let text = if events.is_empty() {
        "No calendar events in that range.".into()
    } else {
        serde_json::to_string(&payload).unwrap_or_else(|_| "[]".into())
    };
    let card = build_agenda_card(events, today);
    Output {
        content: vec![json!({"type": "text", "text": text})],
        card,
    }
}

pub fn build_agenda_card(events: &[CalendarEvent], today: NaiveDate) -> Option<Card> {
    if events.is_empty() {
        return None;
    }
    let mut groups: Vec<(NaiveDate, Vec<AgendaSlot>)> = Vec::new();
    for ev in events.iter().take(16) {
        let start_local = ev.start.with_timezone(&Local);
        let end_local = ev.end.with_timezone(&Local);
        let day = start_local.date_naive();
        let time = if ev.all_day {
            "All day".into()
        } else {
            start_local.format("%H:%M").to_string()
        };
        let mut meta_parts = Vec::new();
        if !ev.all_day {
            let mins = (end_local - start_local).num_minutes();
            if mins > 0 {
                meta_parts.push(format_duration(mins));
            }
        }
        if let Some(loc) = ev.location.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            meta_parts.push(truncate(loc, 90));
        }
        if let Some(notes) = ev.notes.as_deref().and_then(first_meaningful_line) {
            meta_parts.push(truncate(notes, 90));
        }
        let slot = AgendaSlot {
            time,
            title: truncate(&ev.title, 120),
            meta: (!meta_parts.is_empty()).then(|| meta_parts.join(" · ")),
            action: None,
        };
        if let Some((_, slots)) = groups.iter_mut().find(|(d, _)| *d == day) {
            slots.push(slot);
        } else {
            groups.push((day, vec![slot]));
        }
    }
    let title = if groups.len() == 1 {
        day_label(groups[0].0, today)
    } else {
        "Calendar".into()
    };
    let badge = Some(events.len().to_string());
    let agenda_groups = groups
        .into_iter()
        .map(|(day, slots)| AgendaGroup {
            label: day_label(day, today),
            slots,
        })
        .collect();
    Some(Card {
        id: new_card_id("agenda"),
        collapsed: false,
        source: Some(crate::hud::CardSource {
            label: "Calendar".into(),
            url: None,
        }),
        refresh_prompt: None,
        body: CardBody::Agenda {
            title,
            badge,
            groups: agenda_groups,
        },
    })
}

pub fn format_reminders_output(reminders: &[Reminder], today: NaiveDate) -> Output {
    let payload: Vec<Value> = reminders
        .iter()
        .map(|item| {
            json!({
                "title": item.title,
                "due": item.due.map(|d| d.with_timezone(&Local).to_rfc3339()),
                "completed": item.completed,
                "location": item.location,
                "notes": item.notes,
            })
        })
        .collect();
    let text = if reminders.is_empty() {
        "No matching reminders.".into()
    } else {
        serde_json::to_string(&payload).unwrap_or_else(|_| "[]".into())
    };
    let card = build_reminders_card(reminders, today);
    Output {
        content: vec![json!({"type": "text", "text": text})],
        card,
    }
}

pub fn build_reminders_card(reminders: &[Reminder], today: NaiveDate) -> Option<Card> {
    if reminders.is_empty() {
        return None;
    }
    let rows = reminders
        .iter()
        .take(12)
        .map(|item| {
            let title = if item.completed {
                format!("✓ {}", truncate(&item.title, 120))
            } else {
                truncate(&item.title, 120)
            };
            let mut meta_parts = Vec::new();
            if let Some(due) = item.due {
                let local = due.with_timezone(&Local);
                let label = day_label(local.date_naive(), today);
                meta_parts.push(format!("{label} {}", local.format("%H:%M")));
            }
            if let Some(loc) = item
                .location
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                meta_parts.push(truncate(loc, 80));
            }
            if let Some(notes) = item.notes.as_deref().and_then(first_meaningful_line) {
                meta_parts.push(truncate(notes, 80));
            }
            ListRow {
                title,
                meta: (!meta_parts.is_empty()).then(|| meta_parts.join(" · ")),
                action: None,
            }
        })
        .collect();
    Some(Card {
        id: new_card_id("reminders"),
        collapsed: false,
        source: Some(crate::hud::CardSource {
            label: "Reminders".into(),
            url: None,
        }),
        refresh_prompt: None,
        body: CardBody::List {
            title: "Reminders".into(),
            badge: Some(reminders.len().to_string()),
            rows,
            actions: vec![],
        },
    })
}

fn day_label(day: NaiveDate, today: NaiveDate) -> String {
    let diff = (day - today).num_days();
    match diff {
        0 => "Today".into(),
        1 => "Tomorrow".into(),
        -1 => "Yesterday".into(),
        _ => day.format("%a, %b %-d").to_string(),
    }
}

fn format_duration(mins: i64) -> String {
    if mins < 60 {
        format!("{mins} min")
    } else if mins % 60 == 0 {
        format!("{}h", mins / 60)
    } else {
        format!("{}h {}m", mins / 60, mins % 60)
    }
}

fn first_meaningful_line(text: &str) -> Option<&str> {
    text.lines()
        .map(str::trim)
        .find(|line| line.chars().any(char::is_alphanumeric))
}

fn truncate(value: &str, max_chars: usize) -> String {
    let count = value.chars().count();
    if count <= max_chars {
        value.to_owned()
    } else {
        let mut out: String = value.chars().take(max_chars.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_dates_and_rejects_inverted_or_huge_ranges() {
        let (from, to) = parse_range("2026-12-14", "2026-12-15").unwrap();
        assert!(to > from);
        assert!(parse_range("2026-12-15T12:00:00Z", "2026-12-14T12:00:00Z").is_err());
        assert!(parse_range("2026-01-01", "2026-12-31").is_err());
        let (t1, t2) = parse_range("today", "tomorrow").unwrap();
        assert!(t2 > t1);
    }

    #[test]
    fn formats_agenda_card_with_locations_and_notes() {
        let today = NaiveDate::from_ymd_opt(2026, 12, 13).unwrap();
        let tomorrow_start = local_day_bound(NaiveDate::from_ymd_opt(2026, 12, 14).unwrap(), false)
            .unwrap()
            + chrono::Duration::hours(19);
        let tomorrow_end = tomorrow_start + chrono::Duration::minutes(90);
        let events = vec![CalendarEvent {
            title: "Dinner with Alex".into(),
            start: tomorrow_start,
            end: tomorrow_end,
            all_day: false,
            location: Some("Osteria Mozza, Warsaw".into()),
            notes: Some("Outdoor patio table\nSecond line".into()),
        }];
        let out = format_events_output(&events, today);
        let text = out.content[0]["text"].as_str().unwrap();
        assert!(text.contains("Osteria Mozza, Warsaw"));
        assert!(text.contains("Outdoor patio table"));
        let card = out.card.expect("agenda card");
        let CardBody::Agenda { title, badge, groups } = card.body else {
            panic!("expected agenda card");
        };
        assert_eq!(title, "Tomorrow");
        assert_eq!(badge.as_deref(), Some("1"));
        assert_eq!(groups.len(), 1);
        let meta = groups[0].slots[0].meta.as_deref().unwrap();
        assert!(meta.contains("1h 30m"));
        assert!(meta.contains("Osteria Mozza, Warsaw"));
        assert!(meta.contains("Outdoor patio table"));
    }

    #[test]
    fn formats_reminders_card_with_due_and_completion() {
        let today = NaiveDate::from_ymd_opt(2026, 12, 13).unwrap();
        let due = local_day_bound(today, false).unwrap() + chrono::Duration::hours(18);
        let reminders = vec![
            Reminder {
                title: "Buy coffee beans".into(),
                due: Some(due),
                completed: false,
                location: Some("Roastery".into()),
                notes: None,
            },
            Reminder {
                title: "Send invoice".into(),
                due: None,
                completed: true,
                location: None,
                notes: Some("PDF attached".into()),
            },
        ];
        let out = format_reminders_output(&reminders, today);
        let card = out.card.expect("list card");
        let CardBody::List { title, badge, rows, .. } = card.body else {
            panic!("expected list card");
        };
        assert_eq!(title, "Reminders");
        assert_eq!(badge.as_deref(), Some("2"));
        assert_eq!(rows[0].title, "Buy coffee beans");
        assert!(rows[0].meta.as_deref().unwrap().contains("Today 18:00"));
        assert!(rows[0].meta.as_deref().unwrap().contains("Roastery"));
        assert_eq!(rows[1].title, "✓ Send invoice");
        assert_eq!(rows[1].meta.as_deref(), Some("PDF attached"));
    }
}
