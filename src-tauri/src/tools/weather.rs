use anyhow::{bail, Context, Result};
use chrono::NaiveDate;
use reqwest::Client;
use serde::Deserialize;
use serde_json::json;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::config::Config;
use crate::hud::{new_card_id, Card, CardBody, CardSource, WeatherCard, WeatherDay, WeatherHour};
use crate::tools::Output;

const IP_GEO_CACHE_TTL: Duration = Duration::from_secs(2 * 60 * 60);
const IP_GEO_TIMEOUT: Duration = Duration::from_millis(1500);

#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedGeo {
    pub display_name: String,
    pub latitude: f64,
    pub longitude: f64,
}

static IP_GEO_CACHE: OnceLock<Mutex<Option<(Instant, ResolvedGeo)>>> = OnceLock::new();

#[derive(Deserialize)]
struct GeoResponse {
    #[serde(default)]
    results: Vec<GeoResult>,
}

#[derive(Deserialize)]
struct GeoResult {
    name: String,
    #[serde(default)]
    country: Option<String>,
    latitude: f64,
    longitude: f64,
}

#[derive(Deserialize)]
struct IpWhoResponse {
    #[serde(default)]
    success: bool,
    #[serde(default)]
    city: Option<String>,
    #[serde(default)]
    country: Option<String>,
    #[serde(default)]
    latitude: Option<f64>,
    #[serde(default)]
    longitude: Option<f64>,
}

#[derive(Deserialize)]
struct IpInfoResponse {
    #[serde(default)]
    city: Option<String>,
    #[serde(default)]
    country: Option<String>,
    #[serde(default)]
    loc: Option<String>,
}

#[derive(Deserialize)]
struct ForecastResponse {
    current: CurrentBlock,
    hourly: HourlyBlock,
    daily: DailyBlock,
}

#[derive(Deserialize)]
struct CurrentBlock {
    time: String,
    temperature_2m: f64,
    apparent_temperature: f64,
    #[serde(default)]
    relative_humidity_2m: Option<f64>,
    #[serde(default = "default_day")]
    is_day: u8,
    weather_code: u16,
    wind_speed_10m: f64,
}

fn default_day() -> u8 {
    1
}

#[derive(Deserialize)]
struct HourlyBlock {
    time: Vec<String>,
    temperature_2m: Vec<f64>,
    #[serde(default)]
    precipitation_probability: Vec<Option<u8>>,
    weather_code: Vec<u16>,
}

#[derive(Deserialize)]
struct DailyBlock {
    time: Vec<String>,
    weather_code: Vec<u16>,
    temperature_2m_max: Vec<f64>,
    temperature_2m_min: Vec<f64>,
    #[serde(default)]
    precipitation_probability_max: Vec<Option<u8>>,
}

/// Deterministic location fallback order:
/// 1. Explicit city in user's request
/// 2. `general.default_location` in `~/.chief/config.toml`
/// 3. Saved home city/location in `~/.chief/memory.md`
/// 4. Cached / live IP geolocation fallback
pub fn select_location_source(
    explicit: Option<&str>,
    config_default: Option<&str>,
    memory_saved: Option<&str>,
    ip_fallback: Option<&str>,
) -> Option<(String, &'static str)> {
    let clean = |v: Option<&str>| {
        v.map(str::trim)
            .filter(|s| !s.is_empty() && s.len() <= 120)
            .map(ToOwned::to_owned)
    };
    if let Some(loc) = clean(explicit) {
        return Some((loc, "explicit"));
    }
    if let Some(loc) = clean(config_default) {
        return Some((loc, "config"));
    }
    if let Some(loc) = clean(memory_saved) {
        return Some((loc, "memory"));
    }
    if let Some(loc) = clean(ip_fallback) {
        return Some((loc, "ip_geo"));
    }
    None
}

pub async fn get_weather(location: Option<String>) -> Result<Output> {
    let client = Client::builder()
        .connect_timeout(Duration::from_secs(6))
        .timeout(Duration::from_secs(12))
        .build()?;

    let cfg_default = Config::load().general.default_location;
    let mem_saved = crate::memory::saved_location();

    let (display_location, latitude, longitude, resolved_via) =
        if let Some((query, source)) = select_location_source(
            location.as_deref(),
            cfg_default.as_deref(),
            mem_saved.as_deref(),
            None,
        ) {
            let lang = if has_cyrillic(&query) { "ru" } else { "en" };
            let geo = geocode(&client, &query, lang).await?;
            let display = match geo.country.as_deref().filter(|c| !c.is_empty()) {
                Some(country) => format!("{}, {country}", geo.name),
                None => geo.name,
            };
            (display, geo.latitude, geo.longitude, source)
        } else {
            let ip_geo = resolve_ip_geo().await.context(
                "No city specified and automatic IP location lookup failed; please specify a city.",
            )?;
            (
                ip_geo.display_name,
                ip_geo.latitude,
                ip_geo.longitude,
                "ip_geo",
            )
        };

    let forecast_url = format!(
        "https://api.open-meteo.com/v1/forecast?latitude={}&longitude={}&current=temperature_2m,apparent_temperature,relative_humidity_2m,is_day,weather_code,wind_speed_10m&hourly=temperature_2m,precipitation_probability,weather_code&daily=weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max&forecast_days=7&timezone=auto",
        latitude, longitude
    );
    let resp = client
        .get(&forecast_url)
        .send()
        .await
        .context("Could not reach Open-Meteo forecast API")?;
    if !resp.status().is_success() {
        bail!("Open-Meteo forecast returned HTTP {}", resp.status());
    }
    let forecast: ForecastResponse = resp
        .json()
        .await
        .context("Invalid Open-Meteo forecast JSON")?;

    let card_data = build_weather_card(&display_location, &forecast)?;
    let summary = json!({
        "location": card_data.location,
        "location_source": resolved_via,
        "condition": card_data.condition,
        "temp_c": round1(card_data.temp_c),
        "feels_like_c": round1(card_data.feels_like_c),
        "high_c": round1(card_data.high_c),
        "low_c": round1(card_data.low_c),
        "wind_kmh": round1(card_data.wind_kmh),
        "humidity_pct": card_data.humidity_pct,
        "today_precip_pct": card_data.daily.first().map(|d| d.precip_pct).unwrap_or(0),
        "card_rendered": true,
    });

    Ok(Output {
        content: vec![json!({"type": "text", "text": summary.to_string()})],
        card: Some(Card {
            id: new_card_id("weather"),
            collapsed: false,
            source: Some(CardSource {
                label: "Open-Meteo".into(),
                url: Some("https://open-meteo.com/".into()),
            }),
            refresh_prompt: Some(format!("Check the weather in {display_location}")),
            body: CardBody::Weather(Box::new(card_data)),
        }),
    })
}

/// Resolves current approximate city + coordinates via HTTPS IP geolocation (`ipwho.is`
/// with fallback to `ipinfo.io`), cached in memory for 2 hours, with zero macOS Location
/// Services popups.
pub async fn resolve_ip_geo() -> Result<ResolvedGeo> {
    let cache = IP_GEO_CACHE.get_or_init(|| Mutex::new(None));
    {
        let guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((fetched_at, ref geo)) = *guard {
            if fetched_at.elapsed() < IP_GEO_CACHE_TTL {
                return Ok(geo.clone());
            }
        }
    }

    let client = Client::builder()
        .connect_timeout(IP_GEO_TIMEOUT)
        .timeout(IP_GEO_TIMEOUT)
        .build()?;

    let resolved = match fetch_ipwho(&client).await {
        Ok(geo) => geo,
        Err(first_err) => {
            tracing::debug!(error = %format!("{first_err:#}"), "ipwho.is lookup failed; trying ipinfo.io");
            fetch_ipinfo(&client).await?
        }
    };

    let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
    *guard = Some((Instant::now(), resolved.clone()));
    Ok(resolved)
}

async fn fetch_ipwho(client: &Client) -> Result<ResolvedGeo> {
    let resp = client
        .get("https://ipwho.is/")
        .send()
        .await
        .context("ipwho.is request failed")?;
    if !resp.status().is_success() {
        bail!("ipwho.is returned HTTP {}", resp.status());
    }
    let data: IpWhoResponse = resp.json().await.context("Invalid ipwho.is JSON")?;
    if !data.success {
        bail!("ipwho.is reported unsuccessful lookup");
    }
    let city = data
        .city
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .context("ipwho.is returned no city")?;
    let lat = data.latitude.context("ipwho.is missing latitude")?;
    let lon = data.longitude.context("ipwho.is missing longitude")?;
    let display_name = match data.country.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(country) => format!("{city}, {country}"),
        None => city.to_owned(),
    };
    Ok(ResolvedGeo {
        display_name,
        latitude: lat,
        longitude: lon,
    })
}

async fn fetch_ipinfo(client: &Client) -> Result<ResolvedGeo> {
    let resp = client
        .get("https://ipinfo.io/json")
        .send()
        .await
        .context("ipinfo.io request failed")?;
    if !resp.status().is_success() {
        bail!("ipinfo.io returned HTTP {}", resp.status());
    }
    let data: IpInfoResponse = resp.json().await.context("Invalid ipinfo.io JSON")?;
    let city = data
        .city
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .context("ipinfo.io returned no city")?;
    let loc = data.loc.as_deref().context("ipinfo.io missing coordinates")?;
    let (lat_s, lon_s) = loc
        .split_once(',')
        .context("ipinfo.io returned malformed coordinates")?;
    let lat: f64 = lat_s.trim().parse().context("Invalid ipinfo.io latitude")?;
    let lon: f64 = lon_s.trim().parse().context("Invalid ipinfo.io longitude")?;
    let display_name = match data.country.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(country) => format!("{city}, {country}"),
        None => city.to_owned(),
    };
    Ok(ResolvedGeo {
        display_name,
        latitude: lat,
        longitude: lon,
    })
}

async fn geocode(client: &Client, query: &str, lang: &str) -> Result<GeoResult> {
    let mut url = reqwest::Url::parse("https://geocoding-api.open-meteo.com/v1/search")?;
    url.query_pairs_mut()
        .append_pair("name", query)
        .append_pair("count", "1")
        .append_pair("language", lang)
        .append_pair("format", "json");
    let resp = client
        .get(url)
        .send()
        .await
        .context("Could not reach Open-Meteo geocoding API")?;
    if !resp.status().is_success() {
        bail!("Open-Meteo geocoding returned HTTP {}", resp.status());
    }
    let parsed: GeoResponse = resp
        .json()
        .await
        .context("Invalid Open-Meteo geocoding JSON")?;
    parsed
        .results
        .into_iter()
        .next()
        .with_context(|| format!("Could not find weather location “{query}”"))
}

fn build_weather_card(location: &str, f: &ForecastResponse) -> Result<WeatherCard> {
    let is_day = f.current.is_day != 0;
    let (condition, sky) = wmo_condition(f.current.weather_code, is_day);

    let current_hour_prefix = f.current.time.get(..13).unwrap_or(&f.current.time);
    let start_idx = f
        .hourly
        .time
        .iter()
        .position(|t| t.get(..13).unwrap_or(t) >= current_hour_prefix)
        .unwrap_or(0);

    let mut hourly = Vec::with_capacity(24);
    for idx in start_idx..f.hourly.time.len() {
        if hourly.len() >= 24 {
            break;
        }
        let Some(&temp_c) = f.hourly.temperature_2m.get(idx) else {
            break;
        };
        let code = f.hourly.weather_code.get(idx).copied().unwrap_or(0);
        let precip_pct = f
            .hourly
            .precipitation_probability
            .get(idx)
            .and_then(|v| *v)
            .unwrap_or(0)
            .min(100);
        let raw_time = &f.hourly.time[idx];
        let hour_num: u8 = raw_time
            .get(11..13)
            .and_then(|s| s.parse().ok())
            .unwrap_or(12);
        let label = if hourly.is_empty() {
            "Now".into()
        } else {
            raw_time
                .get(11..16)
                .unwrap_or(raw_time)
                .to_owned()
        };
        let hour_is_day = (6..20).contains(&hour_num);
        let (_, hour_sky) = wmo_condition(code, hour_is_day);
        hourly.push(WeatherHour {
            label,
            temp_c: round1(temp_c),
            precip_pct,
            sky: hour_sky.into(),
        });
    }

    let mut daily = Vec::with_capacity(7);
    for idx in 0..f.daily.time.len().min(7) {
        let Some(&high_c) = f.daily.temperature_2m_max.get(idx) else {
            break;
        };
        let Some(&low_c) = f.daily.temperature_2m_min.get(idx) else {
            break;
        };
        let code = f.daily.weather_code.get(idx).copied().unwrap_or(0);
        let precip_pct = f
            .daily
            .precipitation_probability_max
            .get(idx)
            .and_then(|v| *v)
            .unwrap_or(0)
            .min(100);
        let label = if idx == 0 {
            "Today".into()
        } else {
            NaiveDate::parse_from_str(&f.daily.time[idx], "%Y-%m-%d")
                .map(|d| d.format("%a").to_string())
                .unwrap_or_else(|_| f.daily.time[idx].clone())
        };
        let (_, day_sky) = wmo_condition(code, true);
        daily.push(WeatherDay {
            label,
            low_c: round1(low_c),
            high_c: round1(high_c),
            precip_pct,
            sky: day_sky.into(),
        });
    }

    let high_c = daily
        .first()
        .map(|d| d.high_c)
        .unwrap_or(f.current.temperature_2m);
    let low_c = daily
        .first()
        .map(|d| d.low_c)
        .unwrap_or(f.current.temperature_2m);

    Ok(WeatherCard {
        title: location.to_owned(),
        location: location.to_owned(),
        condition: condition.into(),
        sky: sky.into(),
        is_day,
        temp_c: round1(f.current.temperature_2m),
        feels_like_c: round1(f.current.apparent_temperature),
        high_c: round1(high_c),
        low_c: round1(low_c),
        wind_kmh: round1(f.current.wind_speed_10m),
        humidity_pct: f
            .current
            .relative_humidity_2m
            .map(|h| h.round().clamp(0.0, 100.0) as u8),
        hourly,
        daily,
    })
}

/// Maps WMO weather interpretation code + day/night flag to `(condition_label, sky_kind)`.
pub fn wmo_condition(code: u16, is_day: bool) -> (&'static str, &'static str) {
    let clear = if is_day { "clear_day" } else { "clear_night" };
    match code {
        0 => ("Clear", clear),
        1 => ("Mostly clear", clear),
        2 => ("Partly cloudy", if is_day { "partly_cloudy" } else { "clear_night" }),
        3 => ("Overcast", "cloudy"),
        45 | 48 => ("Fog", "fog"),
        51..=55 => ("Drizzle", "rain"),
        56..=57 => ("Freezing drizzle", "rain"),
        61..=65 => ("Rain", "rain"),
        66..=67 => ("Freezing rain", "rain"),
        71..=77 => ("Snow", "snow"),
        80..=82 => ("Rain showers", "rain"),
        85..=86 => ("Snow showers", "snow"),
        95..=99 => ("Thunderstorm", "storm"),
        _ => ("Cloudy", "cloudy"),
    }
}

fn has_cyrillic(text: &str) -> bool {
    text.chars().any(|c| ('\u{0400}'..='\u{052F}').contains(&c))
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_wmo_codes_for_day_night_and_precipitation() {
        assert_eq!(wmo_condition(0, true), ("Clear", "clear_day"));
        assert_eq!(wmo_condition(0, false), ("Clear", "clear_night"));
        assert_eq!(wmo_condition(3, true), ("Overcast", "cloudy"));
        assert_eq!(wmo_condition(63, true), ("Rain", "rain"));
        assert_eq!(wmo_condition(73, false), ("Snow", "snow"));
        assert_eq!(wmo_condition(95, true), ("Thunderstorm", "storm"));
        assert_eq!(wmo_condition(45, true), ("Fog", "fog"));
    }

    #[test]
    fn resolves_location_in_strict_order_explicit_config_memory_ip_geo() {
        assert_eq!(
            select_location_source(
                Some("Warsaw"),
                Some("Wrocław"),
                Some("Kraków"),
                Some("Berlin"),
            ),
            Some(("Warsaw".into(), "explicit"))
        );
        assert_eq!(
            select_location_source(
                Some("   "),
                Some("Wrocław"),
                Some("Kraków"),
                Some("Berlin"),
            ),
            Some(("Wrocław".into(), "config"))
        );
        assert_eq!(
            select_location_source(None, None, Some("Kraków"), Some("Berlin")),
            Some(("Kraków".into(), "memory"))
        );
        assert_eq!(
            select_location_source(None, None, None, Some("Berlin")),
            Some(("Berlin".into(), "ip_geo"))
        );
        assert_eq!(select_location_source(None, None, None, None), None);
    }

    #[test]
    fn extracts_saved_city_from_memory_markdown_in_english_and_russian() {
        let md_en = "# Chief memory\n\n## Preferences\n- Home city: Wrocław\n";
        assert_eq!(
            crate::memory::extract_location_from_markdown(md_en).as_deref(),
            Some("Wrocław")
        );
        let md_ru = "# Chief memory\n\n## Preferences\n- Город: Варшава\n";
        assert_eq!(
            crate::memory::extract_location_from_markdown(md_ru).as_deref(),
            Some("Варшава")
        );
    }

    #[test]
    fn parses_open_meteo_forecast_into_hourly_and_daily_weather_card() {
        let sample = json!({
            "current": {
                "time": "2026-12-14T10:15",
                "temperature_2m": 6.44,
                "apparent_temperature": 3.82,
                "relative_humidity_2m": 78.0,
                "is_day": 1,
                "weather_code": 61,
                "wind_speed_10m": 14.2
            },
            "hourly": {
                "time": [
                    "2026-12-14T09:00",
                    "2026-12-14T10:00",
                    "2026-12-14T11:00",
                    "2026-12-14T12:00"
                ],
                "temperature_2m": [5.0, 6.4, 7.1, 7.8],
                "precipitation_probability": [20, 65, 80, 40],
                "weather_code": [3, 61, 63, 2]
            },
            "daily": {
                "time": ["2026-12-14", "2026-12-15"],
                "weather_code": [61, 0],
                "temperature_2m_max": [8.2, 5.5],
                "temperature_2m_min": [2.1, -1.0],
                "precipitation_probability_max": [80, 10]
            }
        });
        let forecast: ForecastResponse = serde_json::from_value(sample).unwrap();
        let card = build_weather_card("Wrocław, Poland", &forecast).unwrap();
        assert_eq!(card.location, "Wrocław, Poland");
        assert_eq!(card.condition, "Rain");
        assert_eq!(card.sky, "rain");
        assert_eq!(card.temp_c, 6.4);
        assert_eq!(card.high_c, 8.2);
        assert_eq!(card.low_c, 2.1);
        assert_eq!(card.humidity_pct, Some(78));
        assert_eq!(card.hourly.len(), 3);
        assert_eq!(card.hourly[0].label, "Now");
        assert_eq!(card.hourly[1].label, "11:00");
        assert_eq!(card.hourly[1].precip_pct, 80);
        assert_eq!(card.daily.len(), 2);
        assert_eq!(card.daily[0].label, "Today");
        assert_eq!(card.daily[1].label, "Tue");
    }

    #[tokio::test]
    #[ignore = "live IP geo + Open-Meteo check: cargo test live_weather_auto_location -- --ignored --nocapture"]
    async fn live_weather_auto_location_resolves_current_city() {
        let out = get_weather(None).await.expect("auto-location weather");
        let text = out.content[0]["text"].as_str().unwrap_or("");
        eprintln!("Live auto-location weather: {text}");
        assert!(out.card.is_some());
        assert!(text.contains("\"card_rendered\":true"));
    }
}
