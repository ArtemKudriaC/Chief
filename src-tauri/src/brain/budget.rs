use anyhow::{bail, Context, Result};
use chrono::{Datelike, Local, NaiveDate};
use std::{collections::BTreeMap, fs, io::Write, path::PathBuf};

use crate::config::{BudgetConfig, LlmPrices};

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

    pub fn price(self, usage: Usage, prices: &LlmPrices) -> u64 {
        let rates = match self {
            Self::Haiku if usage.total_input() > prices.long_context_tokens => prices.haiku_long_context,
            Self::Haiku => prices.haiku,
            Self::Sonnet => prices.sonnet,
            Self::Opus => prices.opus,
        };
        let nanos = |tokens: u64, usd_per_mtok: f64| (tokens as f64 * usd_per_mtok * 1000.0).round() as u64;
        nanos(usage.input, rates.input)
            .saturating_add(nanos(usage.cache_write, rates.cache_write))
            .saturating_add(nanos(usage.cache_read, rates.cache_read))
            .saturating_add(nanos(usage.output, rates.output))
            .saturating_add((usage.web_searches as f64 * prices.web_search_usd * NANOS_PER_DOLLAR as f64).round() as u64)
    }

    pub fn cost_usd(self, usage: Usage, prices: &LlmPrices) -> f64 {
        self.price(usage, prices) as f64 / NANOS_PER_DOLLAR as f64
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

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SttCharge {
    pub cost_usd: f64,
    pub month_usd: f64,
    pub over_soft_cap: bool,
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
        let amount = model.price(
            Usage {
                cache_write: input_tokens,
                output: max_output,
                web_searches,
                ..Usage::default()
            },
            &self.limits.prices,
        );
        let daily = self.days.get(&day).copied().unwrap_or(0);
        let monthly = self.month_nanos(day)?;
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
            .saturating_add(model.price(usage, &self.limits.prices));
        self.update(reservation.day, amount)
    }

    #[cfg(test)]
    pub fn record_stt(&mut self, provider: &str, audio_sec: f64) -> Result<SttCharge> {
        self.record_stt_with(provider, audio_sec, false)
    }

    pub fn record_stt_with(&mut self, provider: &str, audio_sec: f64, keyterms: bool) -> Result<SttCharge> {
        let day = Local::now().date_naive();
        let cost_usd = crate::audio::stt_cost_with_keyterms_usd(
            provider,
            self.limits.stt_usd_per_hour,
            self.limits.stt_keyterms_usd_per_hour,
            keyterms,
            audio_sec,
        );
        let amount = (cost_usd * NANOS_PER_DOLLAR as f64).round() as u64;
        let daily = self.days.get(&day).copied().unwrap_or(0);
        if amount > 0 {
            self.update(day, daily.saturating_add(amount))?;
        }
        let month_usd = self.month_nanos(day)? as f64 / NANOS_PER_DOLLAR as f64;
        Ok(SttCharge {
            cost_usd,
            month_usd,
            over_soft_cap: month_usd >= self.limits.soft_monthly_usd,
        })
    }

    pub fn over_soft_cap(&self) -> bool {
        let day = Local::now().date_naive();
        self.month_nanos(day)
            .is_ok_and(|nanos| nanos >= limit(self.limits.soft_monthly_usd))
    }

    fn month_nanos(&self, day: NaiveDate) -> Result<u64> {
        let month = day.with_day(1).context("Invalid local date")?;
        Ok(self
            .days
            .range(month..=day)
            .fold(0u64, |sum, (_, value)| sum.saturating_add(*value)))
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
        sync_ledger(file.as_file())?;
        file.persist(&self.path)
            .context("Cannot save Chief spending ledger")?;
        self.days = next;
        Ok(())
    }
}

/// `File::sync_all` is `F_FULLFSYNC` on macOS (~10 ms, up to ~70 ms) and the ledger is written
/// twice per model round. Plain `fsync` (~0.6 ms) plus the atomic rename survives a crash.
// ponytail: a power cut can lose the last round's cents; go back to sync_all if that matters.
fn sync_ledger(file: &fs::File) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        rustix::fs::fsync(file).map_err(Into::into)
    }
    #[cfg(not(unix))]
    {
        file.sync_all()
    }
}

pub fn ledger_over_soft_cap() -> bool {
    let config = crate::config::Config::load();
    Budget::load(crate::config::Config::chief_dir().join("spending.json"), config.budget)
        .is_ok_and(|budget| budget.over_soft_cap())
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
        let prices = LlmPrices::default();
        assert_eq!(Model::Haiku.price(usage, &prices), 10_000_410);
        assert_eq!(
            Model::Haiku.price(
                Usage {
                    cache_read: 2,
                    ..usage
                },
                &prices
            ),
            50_002_100
        );
    }

    #[test]
    fn web_searches_cost_their_configured_price_each() {
        let prices = LlmPrices::default();
        let searches = Usage {
            web_searches: 5,
            ..Usage::default()
        };
        assert_eq!(Model::Sonnet.price(searches, &prices), 50_000_000, "5 x $0.01");
    }

    #[test]
    fn persists_reservations_then_reconciles_usage() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("ledger.json");
        let caps = BudgetConfig {
            daily_cap_usd: 0.0007,
            monthly_cap_usd: 0.0007,
            ..BudgetConfig::default()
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

    #[test]
    fn sums_stt_seconds_and_llm_tokens_and_trips_the_soft_cap() {
        let dir = tempfile::tempdir().unwrap();
        let caps = BudgetConfig {
            soft_monthly_usd: 0.01,
            stt_usd_per_hour: 0.36,
            ..BudgetConfig::default()
        };
        let mut budget = Budget::load(dir.path().join("ledger.json"), caps.clone()).unwrap();
        let llm = Usage {
            input: 1000,
            cache_write: 2000,
            cache_read: 10_000,
            output: 500,
            ..Usage::default()
        };
        let reservation = budget.reserve(Model::Haiku, 3000, 500, 0).unwrap();
        budget.settle(reservation, Model::Haiku, llm).unwrap();
        let llm_usd = Model::Haiku.cost_usd(llm, &caps.prices);
        assert!((llm_usd - 0.0007).abs() < 1e-12, "1000*0.1 + 2000*0.125 + 10000*0.01 + 500*0.5 per MTok");

        let local = budget.record_stt("local", 60.0).unwrap();
        assert_eq!(local.cost_usd, 0.0);
        assert!(!local.over_soft_cap);

        let first = budget.record_stt("elevenlabs", 50.0).unwrap();
        assert!((first.cost_usd - 0.005).abs() < 1e-12);
        assert!((first.month_usd - (llm_usd + 0.005)).abs() < 1e-9);
        assert!(!first.over_soft_cap && !budget.over_soft_cap());

        let second = budget.record_stt("elevenlabs", 50.0).unwrap();
        assert!((second.month_usd - (llm_usd + 0.01)).abs() < 1e-9);
        assert!(second.over_soft_cap);
        assert!(Budget::load(dir.path().join("ledger.json"), caps).unwrap().over_soft_cap());
    }
}
