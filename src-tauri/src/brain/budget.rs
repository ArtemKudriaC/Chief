use anyhow::{bail, Context, Result};
use chrono::{Datelike, Local, NaiveDate};
use std::{collections::BTreeMap, fs, io::Write, path::PathBuf};

use crate::config::BudgetConfig;

const NANOS_PER_DOLLAR: u64 = 1_000_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Model {
    #[serde(rename = "claude-haiku-5-5")]
    Haiku,
    #[serde(rename = "claude-sonnet-5-5")]
    Sonnet,
    #[serde(rename = "claude-opus-5-5")]
    Opus,
}

impl Model {
    pub fn id(self) -> &'static str {
        match self {
            Self::Haiku => "claude-haiku-5-5",
            Self::Sonnet => "claude-sonnet-5-5",
            Self::Opus => "claude-opus-5-5",
        }
    }

    fn price(self, usage: Usage) -> u64 {
        // Nanodollars per token, including the default five-minute cache lifetime.
        let (input, write, read, output) = match self {
            Self::Haiku if usage.total_input() > 100_000 => (500, 625, 50, 2500),
            Self::Haiku => (100, 125, 10, 500),
            Self::Sonnet => (2000, 2500, 200, 10_000),
            Self::Opus => (4000, 5000, 400, 20_000),
        };
        usage
            .input
            .saturating_mul(input)
            .saturating_add(usage.cache_write.saturating_mul(write))
            .saturating_add(usage.cache_read.saturating_mul(read))
            .saturating_add(usage.output.saturating_mul(output))
            .saturating_add(usage.web_searches.saturating_mul(10_000_000))
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Usage {
    pub input: u64,
    pub cache_write: u64,
    pub cache_read: u64,
    pub output: u64,
    pub web_searches: u64,
}

impl Usage {
    pub fn total_input(self) -> u64 {
        self.input
            .saturating_add(self.cache_write)
            .saturating_add(self.cache_read)
    }
}

pub struct Reservation {
    day: NaiveDate,
    amount: u64,
}

pub struct Budget {
    path: PathBuf,
    days: BTreeMap<NaiveDate, u64>,
    limits: BudgetConfig,
}

impl Budget {
    pub fn load(path: PathBuf, limits: BudgetConfig) -> Result<Self> {
        let days = match fs::read(&path) {
            Ok(data) => {
                serde_json::from_slice(&data).context("Chief spending ledger is invalid")?
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => BTreeMap::new(),
            Err(error) => return Err(error).context("Cannot read Chief spending ledger"),
        };
        Ok(Self { path, days, limits })
    }

    pub fn today_cents(&self) -> f64 {
        let today = Local::now().date_naive();
        self.days.get(&today).copied().unwrap_or(0) as f64 / (NANOS_PER_DOLLAR as f64 / 100.0)
    }

    pub fn set_limits(&mut self, limits: BudgetConfig) {
        self.limits = limits;
    }

    pub fn reserve(
        &mut self,
        model: Model,
        input_tokens: u64,
        max_output: u64,
        web_searches: u64,
    ) -> Result<Reservation> {
        let day = Local::now().date_naive();
        let amount = model.price(Usage {
            cache_write: input_tokens,
            output: max_output,
            web_searches,
            ..Usage::default()
        });
        let month = day.with_day(1).context("Invalid local date")?;
        let daily = self.days.get(&day).copied().unwrap_or(0);
        let monthly = self
            .days
            .range(month..=day)
            .fold(0u64, |sum, (_, value)| sum.saturating_add(*value));
        if daily.saturating_add(amount) > limit(self.limits.daily_cap_usd) {
            bail!("This request would exceed Chief’s daily spending cap");
        }
        if monthly.saturating_add(amount) > limit(self.limits.monthly_cap_usd) {
            bail!("This request would exceed Chief’s monthly spending cap");
        }
        self.update(day, daily + amount)?;
        Ok(Reservation { day, amount })
    }

    pub fn settle(&mut self, reservation: Reservation, model: Model, usage: Usage) -> Result<()> {
        let previous = self.days.get(&reservation.day).copied().unwrap_or(0);
        let amount = previous
            .saturating_sub(reservation.amount)
            .saturating_add(model.price(usage));
        self.update(reservation.day, amount)
    }

    fn update(&mut self, day: NaiveDate, amount: u64) -> Result<()> {
        let mut next = self.days.clone();
        next.insert(day, amount);
        let directory = self
            .path
            .parent()
            .context("Missing spending ledger directory")?;
        let mut file = tempfile::NamedTempFile::new_in(directory)?;
        serde_json::to_writer(&mut file, &next)?;
        file.flush()?;
        file.as_file().sync_all()?;
        file.persist(&self.path)
            .context("Cannot save Chief spending ledger")?;
        self.days = next;
        Ok(())
    }
}

fn limit(dollars: f64) -> u64 {
    (dollars * NANOS_PER_DOLLAR as f64) as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_cached_tokens_at_the_long_prompt_boundary() {
        let usage = Usage {
            input: 99_999,
            cache_read: 1,
            output: 1,
            ..Usage::default()
        };
        assert_eq!(Model::Haiku.price(usage), 10_000_410);
        assert_eq!(
            Model::Haiku.price(Usage {
                cache_read: 2,
                ..usage
            }),
            50_002_100
        );
    }

    #[test]
    fn persists_reservations_then_reconciles_usage() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("ledger.json");
        let caps = BudgetConfig {
            daily_cap_usd: 0.0007,
            monthly_cap_usd: 0.0007,
        };
        let mut budget = Budget::load(path.clone(), caps.clone()).unwrap();
        let reservation = budget.reserve(Model::Haiku, 1000, 1000, 0).unwrap();
        let mut reopened = Budget::load(path.clone(), caps.clone()).unwrap();
        assert!(reopened.reserve(Model::Haiku, 1000, 1000, 0).is_err());
        budget
            .settle(
                reservation,
                Model::Haiku,
                Usage {
                    input: 100,
                    output: 50,
                    ..Usage::default()
                },
            )
            .unwrap();
        let mut reopened = Budget::load(path, caps).unwrap();
        assert!(reopened.reserve(Model::Haiku, 1000, 1000, 0).is_ok());
    }
}
