use anyhow::{bail, Context, Result};
use block2::RcBlock;
use chrono::{DateTime, Utc};
use objc2::{rc::autoreleasepool, runtime::{Bool, Sel}, sel};
use objc2_event_kit::{EKAuthorizationStatus, EKEntityType, EKEventStore, EKReminder};
use objc2_foundation::{NSArray, NSCalendar, NSDate, NSError, NSObjectProtocol, NSString};
use std::sync::mpsc;
use std::time::Duration;

use super::context::{CalendarEvent, Reminder};

const MAX_ITEMS: usize = 40;

pub fn events(from: DateTime<Utc>, to: DateTime<Utc>) -> Result<Vec<CalendarEvent>> {
    autoreleasepool(|_| {
        // All EventKit objects stay on this worker. Only owned Rust values leave it.
        unsafe {
            let store = EKEventStore::new();
            authorize(&store, EKEntityType::Event, "Calendars")?;
            let start = NSDate::dateWithTimeIntervalSince1970(from.timestamp() as f64);
            let end = NSDate::dateWithTimeIntervalSince1970(to.timestamp() as f64);
            let query = store.predicateForEventsWithStartDate_endDate_calendars(&start, &end, None);
            let items = store.eventsMatchingPredicate(&query);
            let mut events = Vec::new();
            for item in items.iter() {
                let (Some(start), Some(end)) = (date(&item.startDate()), date(&item.endDate())) else { continue };
                events.push(CalendarEvent {
                    title: non_empty(&item.title(), 200).unwrap_or_else(|| "(Untitled)".into()),
                    start, end, all_day: item.isAllDay(),
                    location: item.location().and_then(|value| non_empty(&value, 240)),
                    notes: item.notes().and_then(|value| non_empty(&value, 600)),
                });
            }
            events.sort_by_key(|event| event.start);
            events.truncate(MAX_ITEMS);
            Ok(events)
        }
    })
}

pub fn reminders(include_completed: bool) -> Result<Vec<Reminder>> {
    autoreleasepool(|_| {
        // The fetch callback reads its borrowed array before returning and sends only Rust data.
        unsafe {
            let store = EKEventStore::new();
            authorize(&store, EKEntityType::Reminder, "Reminders")?;
            let query = if include_completed {
                store.predicateForRemindersInCalendars(None)
            } else {
                store.predicateForIncompleteRemindersWithDueDateStarting_ending_calendars(None, None, None)
            };
            let (send, receive) = mpsc::channel();
            let callback = RcBlock::new(move |items: *mut NSArray<EKReminder>| {
                let response = items.as_ref().map(|items| {
                    let mut reminders = Vec::new();
                    for item in items.iter() {
                        reminders.push(Reminder {
                            title: non_empty(&item.title(), 200).unwrap_or_else(|| "(Untitled)".into()),
                            due: item
                                .dueDateComponents()
                                .and_then(|parts| {
                                    parts.date().or_else(|| {
                                        NSCalendar::currentCalendar().dateFromComponents(&parts)
                                    })
                                })
                                .as_deref()
                                .and_then(date),
                            completed: item.isCompleted(),
                            location: item.location().and_then(|value| non_empty(&value, 240)),
                            notes: item.notes().and_then(|value| non_empty(&value, 600)),
                        });
                    }
                    reminders.sort_by_key(|item| (item.completed, item.due.is_none(), item.due));
                    reminders.truncate(MAX_ITEMS);
                    reminders
                });
                let _ = send.send(response);
            });
            let fetch = store.fetchRemindersMatchingPredicate_completion(&query, &callback);
            match receive.recv_timeout(Duration::from_secs(8)) {
                Ok(list) => list.context("EventKit did not return reminders"),
                Err(error) => {
                    store.cancelFetchRequest(&fetch);
                    Err(error).context("Reminders request timed out")
                }
            }
        }
    })
}

fn authorize(store: &EKEventStore, entity: EKEntityType, service: &str) -> Result<()> {
    // The full-access selectors are present on macOS 14 and later. Fall back
    // to the older authorization method only when the selector is unavailable.
    let status = unsafe { EKEventStore::authorizationStatusForEntityType(entity) };
    if status == EKAuthorizationStatus::FullAccess { return Ok(()); }
    if status != EKAuthorizationStatus::NotDetermined {
        bail!("Allow Chief to read {service} in macOS Privacy & Security");
    }
    let selector: Sel = if entity == EKEntityType::Event {
        sel!(requestFullAccessToEventsWithCompletion:)
    } else {
        sel!(requestFullAccessToRemindersWithCompletion:)
    };
    let (send, receive) = mpsc::channel();
    let callback = RcBlock::new(move |granted: Bool, _error: *mut NSError| {
        let _ = send.send(granted.as_bool());
    });
    unsafe {
        if store.respondsToSelector(selector) {
            if entity == EKEntityType::Event {
                store.requestFullAccessToEventsWithCompletion(RcBlock::as_ptr(&callback));
            } else {
                store.requestFullAccessToRemindersWithCompletion(RcBlock::as_ptr(&callback));
            }
        } else {
            #[allow(deprecated)]
            store.requestAccessToEntityType_completion(entity, RcBlock::as_ptr(&callback));
        }
    }
    if receive.recv_timeout(Duration::from_secs(12)).unwrap_or(false) {
        Ok(())
    } else {
        bail!("Allow Chief to read {service} in macOS Privacy & Security")
    }
}

fn date(value: &NSDate) -> Option<DateTime<Utc>> {
    DateTime::from_timestamp(value.timeIntervalSince1970() as i64, 0)
}

fn non_empty(value: &NSString, max: usize) -> Option<String> {
    let text = value.to_string();
    let trimmed = text.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.chars().take(max).collect())
    }
}
