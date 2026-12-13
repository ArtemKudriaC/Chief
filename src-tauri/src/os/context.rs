use anyhow::{bail, Result};
use chrono::{DateTime, Utc};
use serde::Serialize;

#[derive(Debug, Serialize)]
pub struct CalendarEvent {
    pub title: String,
    pub start: DateTime<Utc>,
    pub end: DateTime<Utc>,
    pub all_day: bool,
    pub location: Option<String>,
    pub notes: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct Reminder {
    pub title: String,
    pub due: Option<DateTime<Utc>>,
    pub completed: bool,
    pub location: Option<String>,
    pub notes: Option<String>,
}

pub trait NativeContext {
    fn events(&self, from: DateTime<Utc>, to: DateTime<Utc>) -> Result<Vec<CalendarEvent>> {
        let _ = (from, to);
        bail!("Calendar reading is available on macOS");
    }

    fn reminders(&self, include_completed: bool) -> Result<Vec<Reminder>> {
        let _ = include_completed;
        bail!("Reminders reading is available on macOS");
    }
}
