//! Self-populating local Visual Icon Memory backed by Apple Neural Engine `VNFeaturePrint`
//! (`~/.chief/icon_cache.json`, `0600`, atomic write, LRU-capped at 200 entries).
//!
//! - Auto-learns a `64×64` logical pt BGRA patch whenever Cloud Vision resolves an icon-only
//!   target via `overlay_highlight` / `overlay_callout` (`image_point` / `image_rect` / SoM).
//! - Enables zero-token (`30–60 ms`) Fast-Path lookup for previously learned icon-only buttons
//!   (like Gemini's magnifying glass in `Dia`) by scanning compact candidate patches strictly
//!   within the icon's learned `relative_zone_norm` (±10% margin) using `VNFeaturePrint` distance.

use anyhow::Result;
use base64::Engine;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::os::coords::{LogicalPoint, LogicalRect, NormalizedTopLeftRect};
use crate::os::live_capture::LiveFrame;
use crate::os::vision_ocr;
use crate::tools::screen::PixelCropRect;

pub const ICON_CACHE_MAX_ENTRIES: usize = 200;
/// Strict max `VNFeaturePrint` distance for accepting a local icon match without calling Claude.
pub const ICON_MATCH_MAX_DISTANCE: f32 = 0.42;
/// Minimum distance margin over runner-up cluster so ambiguous similar icons fall through to Claude.
pub const ICON_MATCH_MIN_MARGIN: f32 = 0.08;
/// Patch width/height (in logical points) centered on the icon for `VNFeaturePrint`.
const ICON_PATCH_LOGICAL_PT: f64 = 64.0;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct LearnedIconEntry {
    pub app_bundle_id: String,
    pub url_host: String,
    pub label_aliases: Vec<String>,
    pub feature_print_b64: String,
    pub relative_zone_norm: NormalizedTopLeftRect,
    pub box_size_pt: (f64, f64),
    pub hit_count: u64,
    pub last_used_ts: u64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct IconCacheFile {
    entries: Vec<LearnedIconEntry>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct IconLookupMatch {
    pub rect: LogicalRect,
    pub label: String,
    pub distance: f32,
}

fn cache_lock() -> &'static Mutex<Option<Vec<LearnedIconEntry>>> {
    static LOCK: OnceLock<Mutex<Option<Vec<LearnedIconEntry>>>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(None))
}

fn default_cache_path() -> PathBuf {
    crate::config::Config::chief_dir().join("icon_cache.json")
}

fn now_unix_ts() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub fn extract_url_host(url: Option<&str>) -> String {
    url.and_then(|u| reqwest::Url::parse(u).ok())
        .and_then(|u| u.host_str().map(|h| h.to_ascii_lowercase()))
        .unwrap_or_default()
}

fn normalize_alias(raw: &str) -> String {
    raw.trim()
        .trim_matches(|c: char| matches!(c, '«' | '»' | '"' | '\'' | '.' | '!' | '?'))
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

fn load_entries_from_path(path: &Path) -> Vec<LearnedIconEntry> {
    let Ok(bytes) = std::fs::read(path) else {
        return Vec::new();
    };
    serde_json::from_slice::<IconCacheFile>(&bytes)
        .map(|f| f.entries)
        .unwrap_or_default()
}

/// Atomically writes `entries` to `path` with strict `0600` permissions on Unix.
pub fn save_entries_to_path(path: &Path, entries: &[LearnedIconEntry]) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let payload = serde_json::to_vec_pretty(&IconCacheFile {
        entries: entries.to_vec(),
    })?;
    let tmp = path.with_extension("json.tmp");
    {
        use std::io::Write;
        let mut opts = std::fs::OpenOptions::new();
        opts.create(true).write(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut f = opts.open(&tmp)?;
        f.write_all(&payload)?;
        f.sync_all()?;
    }
    std::fs::rename(&tmp, path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
    }
    Ok(())
}

/// Pure LRU upsert helper (caps at `max_entries`, merges aliases for same app+host+zone/alias).
pub fn upsert_icon_entry(
    entries: &mut Vec<LearnedIconEntry>,
    incoming: LearnedIconEntry,
    max_entries: usize,
) {
    let incoming_norm_aliases: Vec<String> = incoming
        .label_aliases
        .iter()
        .map(|a| normalize_alias(a))
        .filter(|a| !a.is_empty())
        .collect();
    if incoming_norm_aliases.is_empty() || incoming.app_bundle_id.trim().is_empty() {
        return;
    }

    if let Some(existing) = entries.iter_mut().find(|e| {
        e.app_bundle_id.eq_ignore_ascii_case(&incoming.app_bundle_id)
            && e.url_host.eq_ignore_ascii_case(&incoming.url_host)
            && e.label_aliases
                .iter()
                .any(|a| incoming_norm_aliases.iter().any(|inc| inc == a))
    }) {
        existing.feature_print_b64 = incoming.feature_print_b64;
        existing.relative_zone_norm = incoming.relative_zone_norm;
        existing.box_size_pt = incoming.box_size_pt;
        existing.hit_count = existing.hit_count.saturating_add(1);
        existing.last_used_ts = incoming.last_used_ts;
        for alias in incoming_norm_aliases {
            if !existing.label_aliases.contains(&alias) && existing.label_aliases.len() < 12 {
                existing.label_aliases.push(alias);
            }
        }
    } else {
        let mut entry = incoming;
        entry.label_aliases = incoming_norm_aliases;
        entries.push(entry);
    }

    if entries.len() > max_entries {
        // Evict least-recently-used entries (tie-break by lowest hit_count).
        entries.sort_by(|a, b| {
            b.last_used_ts
                .cmp(&a.last_used_ts)
                .then_with(|| b.hit_count.cmp(&a.hit_count))
        });
        entries.truncate(max_entries);
    }
}

/// Pure strict distance + runner-up margin selector for candidate visual icon patches:
/// - Accepts ONLY if `best_dist <= max_dist`.
/// - Clusters adjacent overlapping grid cells (`center distance <= 36pt`) so neighboring shifts
///   around the SAME icon don't count as a competing runner-up, while a genuinely distinct second
///   icon within `min_margin` causes safe fall-through (`None`) to Claude.
pub fn select_best_icon_match(
    candidates: &[(LogicalRect, f32)],
    max_dist: f32,
    min_margin: f32,
) -> Option<(LogicalRect, f32)> {
    let mut valid: Vec<(LogicalRect, f32)> = candidates
        .iter()
        .copied()
        .filter(|(_, d)| d.is_finite() && *d >= 0.0)
        .collect();
    if valid.is_empty() {
        return None;
    }
    valid.sort_by(|a, b| a.1.total_cmp(&b.1));
    let (best_rect, best_dist) = valid[0];
    if best_dist > max_dist {
        return None;
    }
    let best_c = best_rect.center();
    let distinct_runner_up = valid.iter().skip(1).find(|(r, _)| {
        let c = r.center();
        (c.x - best_c.x).hypot(c.y - best_c.y) > 36.0
    });
    if let Some((_, second_dist)) = distinct_runner_up {
        if (*second_dist - best_dist) < min_margin {
            return None;
        }
    }
    Some((best_rect, best_dist))
}

fn logical_patch_to_pixel_crop(
    frame: &LiveFrame,
    center: LogicalPoint,
    patch_pt: f64,
) -> Option<PixelCropRect> {
    let half = patch_pt * 0.5;
    let logical = LogicalRect::new(center.x - half, center.y - half, patch_pt, patch_pt)
        .clamp_to(frame.display.bounds);
    if logical.width < 12.0 || logical.height < 12.0 {
        return None;
    }
    let scale_x = f64::from(frame.width) / frame.display.bounds.width.max(1.0);
    let scale_y = f64::from(frame.height) / frame.display.bounds.height.max(1.0);
    let local = logical.to_display_local(&frame.display);
    let x = (local.x * scale_x)
        .floor()
        .clamp(0.0, f64::from(frame.width.saturating_sub(1))) as u32;
    let y = (local.y * scale_y)
        .floor()
        .clamp(0.0, f64::from(frame.height.saturating_sub(1))) as u32;
    let width = ((local.width * scale_x).ceil() as u32)
        .min(frame.width.saturating_sub(x))
        .max(1);
    let height = ((local.height * scale_y).ceil() as u32)
        .min(frame.height.saturating_sub(y))
        .max(1);
    Some(PixelCropRect {
        x,
        y,
        width,
        height,
    })
}

/// Auto-learns an icon-only target resolved by Cloud Vision (`image_point` / `image_rect` / SoM)
/// directly from the in-memory BGRA frame using `VNGenerateImageFeaturePrintRequest` (~3–5ms ANE).
pub fn learn_icon_from_frame(
    frame: &LiveFrame,
    window_rect: LogicalRect,
    app_bundle_id: &str,
    url_host: &str,
    aliases: Vec<String>,
    resolved_rect: LogicalRect,
) -> Result<()> {
    if app_bundle_id.trim().is_empty() || !window_rect.is_valid() || !resolved_rect.is_valid() {
        return Ok(());
    }
    let Some(crop) = logical_patch_to_pixel_crop(frame, resolved_rect.center(), ICON_PATCH_LOGICAL_PT)
    else {
        return Ok(());
    };
    let fp_bytes = vision_ocr::feature_print_bgra(&frame.bgra, frame.width, frame.height, Some(crop))?;
    let fp_b64 = base64::engine::general_purpose::STANDARD.encode(&fp_bytes);

    let zone = NormalizedTopLeftRect::new(
        ((resolved_rect.x - window_rect.x) / window_rect.width.max(1.0)).clamp(0.0, 1.0),
        ((resolved_rect.y - window_rect.y) / window_rect.height.max(1.0)).clamp(0.0, 1.0),
        (resolved_rect.width / window_rect.width.max(1.0)).clamp(0.01, 0.5),
        (resolved_rect.height / window_rect.height.max(1.0)).clamp(0.01, 0.5),
    );
    let entry = LearnedIconEntry {
        app_bundle_id: app_bundle_id.trim().to_owned(),
        url_host: url_host.trim().to_ascii_lowercase(),
        label_aliases: aliases,
        feature_print_b64: fp_b64,
        relative_zone_norm: zone,
        box_size_pt: (
            resolved_rect.width.clamp(24.0, 120.0),
            resolved_rect.height.clamp(24.0, 120.0),
        ),
        hit_count: 1,
        last_used_ts: now_unix_ts(),
    };

    let path = default_cache_path();
    let mut guard = cache_lock().lock().unwrap_or_else(|e| e.into_inner());
    let entries = guard.get_or_insert_with(|| load_entries_from_path(&path));
    upsert_icon_entry(entries, entry, ICON_CACHE_MAX_ENTRIES);
    save_entries_to_path(&path, entries)?;
    tracing::info!(
        bundle_id = %app_bundle_id,
        url_host = %url_host,
        cache_len = entries.len(),
        "Auto-learned visual icon feature print into ~/.chief/icon_cache.json"
    );
    Ok(())
}

/// Zero-token (`~30–60ms`) ANE lookup in `~/.chief/icon_cache.json` for a previously learned
/// icon-only button inside `(app_bundle_id, url_host)` matching any alias in `query_terms`.
pub fn lookup_icon_in_frame(
    frame: &LiveFrame,
    window_rect: LogicalRect,
    app_bundle_id: &str,
    url_host: &str,
    query_terms: &[String],
) -> Option<IconLookupMatch> {
    if app_bundle_id.trim().is_empty() || !window_rect.is_valid() || query_terms.is_empty() {
        return None;
    }
    let norm_terms: Vec<String> = query_terms
        .iter()
        .map(|t| normalize_alias(t))
        .filter(|t| t.chars().count() >= 2)
        .collect();
    if norm_terms.is_empty() {
        return None;
    }

    let path = default_cache_path();
    let matched_entries: Vec<LearnedIconEntry> = {
        let mut guard = cache_lock().lock().unwrap_or_else(|e| e.into_inner());
        let entries = guard.get_or_insert_with(|| load_entries_from_path(&path));
        entries
            .iter()
            .filter(|e| {
                e.app_bundle_id.eq_ignore_ascii_case(app_bundle_id)
                    && (e.url_host.is_empty()
                        || url_host.is_empty()
                        || e.url_host.eq_ignore_ascii_case(url_host))
                    && e.label_aliases.iter().any(|a| norm_terms.iter().any(|q| q == a))
            })
            .take(3)
            .cloned()
            .collect()
    };
    if matched_entries.is_empty() {
        return None;
    }

    for entry in matched_entries {
        let Ok(stored_fp) = base64::engine::general_purpose::STANDARD.decode(&entry.feature_print_b64)
        else {
            continue;
        };

        // Expand learned relative zone by ±10% window margin and scan a compact 3×3 grid (<= 9 patches
        // ≈ 25–45ms total on ANE) centered on the expected icon location.
        let z = entry.relative_zone_norm;
        let expected_cx = window_rect.x + (z.x + z.width * 0.5) * window_rect.width;
        let expected_cy = window_rect.y + (z.y + z.height * 0.5) * window_rect.height;
        let dx_step = (window_rect.width * 0.05).clamp(24.0, 56.0);
        let dy_step = (window_rect.height * 0.05).clamp(24.0, 56.0);
        let (bw, bh) = entry.box_size_pt;

        let mut candidates: Vec<(LogicalRect, f32)> = Vec::with_capacity(9);
        for gy in -1i32..=1 {
            for gx in -1i32..=1 {
                let cx = (expected_cx + f64::from(gx) * dx_step)
                    .clamp(window_rect.x + 12.0, window_rect.right() - 12.0);
                let cy = (expected_cy + f64::from(gy) * dy_step)
                    .clamp(window_rect.y + 12.0, window_rect.bottom() - 12.0);
                let center = LogicalPoint::new(cx, cy);
                let Some(crop) = logical_patch_to_pixel_crop(frame, center, ICON_PATCH_LOGICAL_PT)
                else {
                    continue;
                };
                if let Ok(patch_fp) = vision_ocr::feature_print_bgra(
                    &frame.bgra,
                    frame.width,
                    frame.height,
                    Some(crop),
                ) {
                    if let Ok(dist) = vision_ocr::feature_print_distance(&stored_fp, &patch_fp) {
                        let rect = LogicalRect::new(cx - bw * 0.5, cy - bh * 0.5, bw, bh);
                        candidates.push((rect, dist));
                    }
                }
            }
        }

        if let Some((rect, dist)) =
            select_best_icon_match(&candidates, ICON_MATCH_MAX_DISTANCE, ICON_MATCH_MIN_MARGIN)
        {
            let label = entry
                .label_aliases
                .first()
                .cloned()
                .unwrap_or_else(|| "icon".into());
            // Touch LRU stats in cache asynchronously-safe.
            {
                let mut guard = cache_lock().lock().unwrap_or_else(|e| e.into_inner());
                if let Some(entries) = guard.as_mut() {
                    if let Some(e) = entries.iter_mut().find(|e| {
                        e.app_bundle_id.eq_ignore_ascii_case(&entry.app_bundle_id)
                            && e.url_host.eq_ignore_ascii_case(&entry.url_host)
                            && e.feature_print_b64 == entry.feature_print_b64
                    }) {
                        e.hit_count = e.hit_count.saturating_add(1);
                        e.last_used_ts = now_unix_ts();
                        let _ = save_entries_to_path(&path, entries);
                    }
                }
            }
            return Some(IconLookupMatch {
                rect,
                label,
                distance: dist,
            });
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_entry(host: &str, alias: &str, ts: u64, hits: u64) -> LearnedIconEntry {
        LearnedIconEntry {
            app_bundle_id: "company.thebrowser.dia".into(),
            url_host: host.into(),
            label_aliases: vec![alias.into()],
            feature_print_b64: "AAAA".into(),
            relative_zone_norm: NormalizedTopLeftRect::new(0.12, 0.08, 0.03, 0.04),
            box_size_pt: (44.0, 44.0),
            hit_count: hits,
            last_used_ts: ts,
        }
    }

    #[test]
    fn icon_cache_lru_upsert_persists_with_0600_and_caps_size() {
        let mut entries = Vec::new();
        for i in 0..5u64 {
            upsert_icon_entry(
                &mut entries,
                sample_entry(&format!("site{i}.com"), "search", 100 + i, 1),
                3,
            );
        }
        assert_eq!(entries.len(), 3, "LRU cap must evict oldest entries");
        assert!(entries.iter().any(|e| e.url_host == "site4.com"));
        assert!(!entries.iter().any(|e| e.url_host == "site0.com"));

        // Upserting same host+alias merges aliases and increments hit_count.
        let mut merged = sample_entry("site4.com", "поиск", 200, 1);
        merged.label_aliases.push("search".into());
        upsert_icon_entry(&mut entries, merged, 3);
        let s4 = entries.iter().find(|e| e.url_host == "site4.com").unwrap();
        assert_eq!(s4.hit_count, 2);
        assert!(s4.label_aliases.contains(&"поиск".to_owned()));

        // Verify atomic persistence and 0600 mode on Unix.
        let dir = std::env::temp_dir().join(format!("chief-icon-cache-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("icon_cache.json");
        save_entries_to_path(&path, &entries).unwrap();
        let loaded = load_entries_from_path(&path);
        assert_eq!(loaded.len(), 3);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn icon_match_enforces_strict_distance_and_runner_up_margin() {
        let r1 = LogicalRect::new(200.0, 80.0, 44.0, 44.0);
        let r1_neighbor = LogicalRect::new(210.0, 84.0, 44.0, 44.0); // same icon cluster (<=36pt)
        let r2_far = LogicalRect::new(400.0, 80.0, 44.0, 44.0); // distinct second icon

        // Clear winner with distant weak runner-up -> accepted!
        let ok = select_best_icon_match(
            &[(r1, 0.24), (r1_neighbor, 0.27), (r2_far, 0.65)],
            ICON_MATCH_MAX_DISTANCE,
            ICON_MATCH_MIN_MARGIN,
        );
        assert_eq!(ok, Some((r1, 0.24)));

        // Too-close distinct runner-up (margin 0.04 < 0.08) -> rejected safely!
        let ambig = select_best_icon_match(
            &[(r1, 0.24), (r2_far, 0.28)],
            ICON_MATCH_MAX_DISTANCE,
            ICON_MATCH_MIN_MARGIN,
        );
        assert_eq!(ambig, None);

        // Above max distance (0.50 > 0.42) -> rejected!
        let too_far = select_best_icon_match(
            &[(r1, 0.50)],
            ICON_MATCH_MAX_DISTANCE,
            ICON_MATCH_MIN_MARGIN,
        );
        assert_eq!(too_far, None);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn native_vision_feature_print_computes_zero_self_distance() {
        let w = 64u32;
        let h = 64u32;
        let mut bgra = vec![240u8; (w * h * 4) as usize];
        for y in 16..48u32 {
            for x in 16..48u32 {
                let off = ((y * w + x) * 4) as usize;
                bgra[off] = 220;
                bgra[off + 1] = 80;
                bgra[off + 2] = 30;
                bgra[off + 3] = 255;
            }
        }
        let fp = vision_ocr::feature_print_bgra(&bgra, w, h, None).unwrap();
        assert!(!fp.is_empty());
        let self_dist = vision_ocr::feature_print_distance(&fp, &fp).unwrap();
        assert!(self_dist < 0.01, "expected ~0 self-distance, got {self_dist}");
    }
}
