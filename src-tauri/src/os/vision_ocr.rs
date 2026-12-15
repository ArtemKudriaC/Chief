//! In-process native macOS Vision OCR (`VNRecognizeTextRequest`) wrapper.
//!
//! Operates directly on native-resolution cropped PNG buffers in memory without spawning
//! subprocesses or downscaling/re-encoding to JPEG, returning lines sorted in top-to-bottom
//! reading order (with same-line observations grouped left-to-right).

use anyhow::{bail, Result};

use crate::tools::screen::PixelCropRect;

/// One visual line of OCR text ordered top-to-bottom in normalized pane coordinates (`0.0..=1.0`).
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Clone, Debug, PartialEq)]
pub struct OcrLine {
    pub text: String,
    pub y_top: f64,
    pub x_left: f64,
    pub width: f64,
    pub height: f64,
}

/// Raw Vision observation prior to line grouping and reading-order sorting.
#[derive(Clone, Debug, PartialEq)]
pub struct RawOcrBox {
    pub text: String,
    pub y_top: f64,
    pub x_left: f64,
    pub width: f64,
    pub height: f64,
}

/// Sorts Vision observations top-to-bottom (`y_top`) and groups fragments sitting on the same
/// visual row left-to-right (`x_left`), joining same-row segments with a single space.
#[cfg_attr(not(test), allow(dead_code))]
pub fn sort_and_group_ocr_lines(boxes: Vec<RawOcrBox>) -> Vec<OcrLine> {
    let mut cleaned: Vec<RawOcrBox> = boxes
        .into_iter()
        .filter_map(|mut b| {
            let trimmed = b.text.split_whitespace().collect::<Vec<_>>().join(" ");
            if trimmed.is_empty() {
                None
            } else {
                b.text = trimmed;
                b.y_top = b.y_top.clamp(0.0, 1.0);
                b.x_left = b.x_left.clamp(0.0, 1.0);
                b.width = b.width.clamp(0.005, (1.0 - b.x_left).max(0.005));
                b.height = b.height.clamp(0.005, (1.0 - b.y_top).max(0.005));
                Some(b)
            }
        })
        .collect();

    if cleaned.is_empty() {
        return Vec::new();
    }

    cleaned.sort_by(|a, b| {
        a.y_top
            .total_cmp(&b.y_top)
            .then_with(|| a.x_left.total_cmp(&b.x_left))
    });

    struct RowGroup {
        y_top: f64,
        height: f64,
        parts: Vec<RawOcrBox>,
    }

    let mut rows: Vec<RowGroup> = Vec::new();
    for item in cleaned {
        let matched = rows.last_mut().is_some_and(|row| {
            let tol = (row.height.min(item.height) * 0.55).max(0.012);
            (item.y_top - row.y_top).abs() <= tol
        });
        if matched {
            let row = rows.last_mut().expect("checked non-empty");
            row.height = row.height.max(item.height);
            row.parts.push(item);
        } else {
            let y_top = item.y_top;
            let height = item.height;
            rows.push(RowGroup {
                y_top,
                height,
                parts: vec![item],
            });
        }
    }

    rows.into_iter()
        .map(|mut row| {
            row.parts.sort_by(|a, b| a.x_left.total_cmp(&b.x_left));
            let x_left = row.parts[0].x_left;
            let x_right = row
                .parts
                .iter()
                .map(|p| (p.x_left + p.width).min(1.0))
                .fold(x_left, f64::max);
            let width = (x_right - x_left).clamp(0.005, (1.0 - x_left).max(0.005));
            let text = row
                .parts
                .into_iter()
                .map(|p| p.text)
                .collect::<Vec<_>>()
                .join(" ");
            OcrLine {
                text,
                y_top: row.y_top,
                x_left,
                width,
                height: row.height.clamp(0.005, (1.0 - row.y_top).max(0.005)),
            }
        })
        .collect()
}

#[cfg(target_os = "macos")]
mod macos_ffi {
    use super::*;
    use std::ffi::{c_char, c_int, CStr};

    #[repr(C)]
    struct ChiefOcrObservation {
        text: *mut c_char,
        y_top: f64,
        x_left: f64,
        width: f64,
        height: f64,
    }

    #[repr(C)]
    struct ChiefOcrResult {
        items: *mut ChiefOcrObservation,
        count: usize,
        error: *mut c_char,
    }

    extern "C" {
        #[cfg(test)]
        fn chief_vision_ocr_png(
            png_bytes: *const u8,
            png_len: usize,
            crop_x: u32,
            crop_y: u32,
            crop_w: u32,
            crop_h: u32,
        ) -> ChiefOcrResult;
        fn chief_vision_ocr_bgra(
            bgra_bytes: *const u8,
            width: u32,
            height: u32,
            bytes_per_row: u32,
            crop_x: u32,
            crop_y: u32,
            crop_w: u32,
            crop_h: u32,
        ) -> ChiefOcrResult;
        fn chief_vision_ocr_free(result: ChiefOcrResult);
        #[cfg(test)]
        fn chief_render_test_text_png(
            lines: *const *const c_char,
            line_count: usize,
            width: u32,
            height: u32,
            out_bytes: *mut *mut u8,
            out_len: *mut usize,
        ) -> c_int;
        fn chief_free_bytes(ptr: *mut u8);
        fn chief_vision_feature_print_bgra(
            bgra_bytes: *const u8,
            width: u32,
            height: u32,
            bytes_per_row: u32,
            crop_x: u32,
            crop_y: u32,
            crop_w: u32,
            crop_h: u32,
            out_bytes: *mut *mut u8,
            out_len: *mut usize,
        ) -> c_int;
        fn chief_vision_feature_print_distance(
            a_bytes: *const u8,
            a_len: usize,
            b_bytes: *const u8,
            b_len: usize,
            out_distance: *mut f32,
        ) -> c_int;
    }

    fn unpack_result(raw: ChiefOcrResult) -> Result<Vec<RawOcrBox>> {
        if !raw.error.is_null() {
            let msg = unsafe { CStr::from_ptr(raw.error).to_string_lossy().into_owned() };
            unsafe { chief_vision_ocr_free(raw) };
            bail!("macOS Vision OCR error: {msg}");
        }
        let mut boxes = Vec::with_capacity(raw.count);
        if !raw.items.is_null() && raw.count > 0 {
            let slice = unsafe { std::slice::from_raw_parts(raw.items, raw.count) };
            for obs in slice {
                if obs.text.is_null() {
                    continue;
                }
                let text = unsafe { CStr::from_ptr(obs.text).to_string_lossy().into_owned() };
                boxes.push(RawOcrBox {
                    text,
                    y_top: obs.y_top,
                    x_left: obs.x_left,
                    width: obs.width,
                    height: obs.height,
                });
            }
        }
        unsafe { chief_vision_ocr_free(raw) };
        Ok(boxes)
    }

    #[cfg(test)]
    pub fn recognize_png(png_bytes: &[u8], crop: Option<PixelCropRect>) -> Result<Vec<OcrLine>> {
        if png_bytes.is_empty() {
            bail!("Cannot run Vision OCR on empty image buffer");
        }
        let (cx, cy, cw, ch) = match crop {
            Some(r) => (r.x, r.y, r.width, r.height),
            None => (0, 0, 0, 0),
        };
        let raw = unsafe { chief_vision_ocr_png(png_bytes.as_ptr(), png_bytes.len(), cx, cy, cw, ch) };
        let boxes = unpack_result(raw)?;
        Ok(sort_and_group_ocr_lines(boxes))
    }

    /// Returns individual raw Vision observations (preserving tight per-element bounding boxes for
    /// Companion `ScreenIndex` spatial anchoring) directly from a packed BGRA frame.
    pub fn recognize_bgra_boxes(
        bgra_bytes: &[u8],
        width: u32,
        height: u32,
        crop: Option<PixelCropRect>,
    ) -> Result<Vec<RawOcrBox>> {
        let bytes_per_row = width.saturating_mul(4);
        let required = (bytes_per_row as usize).saturating_mul(height as usize);
        if bgra_bytes.len() < required || width == 0 || height == 0 {
            bail!("Invalid BGRA frame buffer for Vision OCR");
        }
        let (cx, cy, cw, ch) = match crop {
            Some(r) => (r.x, r.y, r.width, r.height),
            None => (0, 0, 0, 0),
        };
        let raw = unsafe {
            chief_vision_ocr_bgra(
                bgra_bytes.as_ptr(),
                width,
                height,
                bytes_per_row,
                cx,
                cy,
                cw,
                ch,
            )
        };
        unpack_result(raw)
    }

    pub fn feature_print_bgra(
        bgra_bytes: &[u8],
        width: u32,
        height: u32,
        crop: Option<PixelCropRect>,
    ) -> Result<Vec<u8>> {
        let bytes_per_row = width.saturating_mul(4);
        let required = (bytes_per_row as usize).saturating_mul(height as usize);
        if bgra_bytes.len() < required || width == 0 || height == 0 {
            bail!("Invalid BGRA frame buffer for VNFeaturePrint");
        }
        let (cx, cy, cw, ch) = match crop {
            Some(r) => (r.x, r.y, r.width, r.height),
            None => (0, 0, 0, 0),
        };
        let mut out_ptr: *mut u8 = std::ptr::null_mut();
        let mut out_len: usize = 0;
        let rc = unsafe {
            chief_vision_feature_print_bgra(
                bgra_bytes.as_ptr(),
                width,
                height,
                bytes_per_row,
                cx,
                cy,
                cw,
                ch,
                &mut out_ptr,
                &mut out_len,
            )
        };
        if rc != 0 || out_ptr.is_null() || out_len == 0 {
            if !out_ptr.is_null() {
                unsafe { chief_free_bytes(out_ptr) };
            }
            bail!("VNGenerateImageFeaturePrintRequest failed (rc={rc})");
        }
        let vec = unsafe { std::slice::from_raw_parts(out_ptr, out_len).to_vec() };
        unsafe { chief_free_bytes(out_ptr) };
        Ok(vec)
    }

    pub fn feature_print_distance(a: &[u8], b: &[u8]) -> Result<f32> {
        if a.is_empty() || b.is_empty() {
            bail!("Empty feature print passed to computeDistance");
        }
        let mut dist: f32 = 0.0;
        let rc = unsafe {
            chief_vision_feature_print_distance(
                a.as_ptr(),
                a.len(),
                b.as_ptr(),
                b.len(),
                &mut dist,
            )
        };
        if rc != 0 || !dist.is_finite() {
            bail!("VNFeaturePrintObservation.computeDistance failed (rc={rc})");
        }
        Ok(dist)
    }

    #[cfg(test)]
    pub fn render_synthetic_text_png(lines: &[&str], width: u32, height: u32) -> Result<Vec<u8>> {
        use std::ffi::CString;
        let cstrings: Vec<CString> = lines
            .iter()
            .map(|s| CString::new(*s))
            .collect::<std::result::Result<_, _>>()?;
        let ptrs: Vec<*const c_char> = cstrings.iter().map(|c| c.as_ptr()).collect();
        let mut out_ptr: *mut u8 = std::ptr::null_mut();
        let mut out_len: usize = 0;
        let rc = unsafe {
            chief_render_test_text_png(
                ptrs.as_ptr(),
                ptrs.len(),
                width,
                height,
                &mut out_ptr,
                &mut out_len,
            )
        };
        if rc != 0 || out_ptr.is_null() || out_len == 0 {
            bail!("Failed to render synthetic test PNG");
        }
        let bytes = unsafe { std::slice::from_raw_parts(out_ptr, out_len).to_vec() };
        unsafe { chief_free_bytes(out_ptr) };
        Ok(bytes)
    }
}

/// Runs in-process macOS Vision OCR on raw PNG bytes (at native resolution, optionally cropped).
#[cfg(test)]
pub fn ocr_png_bytes(png_bytes: &[u8], crop: Option<PixelCropRect>) -> Result<Vec<OcrLine>> {
    #[cfg(target_os = "macos")]
    {
        macos_ffi::recognize_png(png_bytes, crop)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (png_bytes, crop);
        bail!("Native Vision OCR is available on macOS")
    }
}

/// Computes an Apple Neural Engine `VNFeaturePrintObservation` (archived bytes) directly from a
/// cropped 32-bit BGRA patch in RAM (~3–5 ms on Apple Silicon).
pub fn feature_print_bgra(
    bgra_bytes: &[u8],
    width: u32,
    height: u32,
    crop: Option<PixelCropRect>,
) -> Result<Vec<u8>> {
    #[cfg(target_os = "macos")]
    {
        macos_ffi::feature_print_bgra(bgra_bytes, width, height, crop)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (bgra_bytes, width, height, crop);
        bail!("Native Vision VNFeaturePrint is available on macOS")
    }
}

/// Computes Euclidean feature-print distance between two archived `VNFeaturePrintObservation` blobs.
pub fn feature_print_distance(a: &[u8], b: &[u8]) -> Result<f32> {
    #[cfg(target_os = "macos")]
    {
        macos_ffi::feature_print_distance(a, b)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (a, b);
        bail!("Native Vision VNFeaturePrint is available on macOS")
    }
}

/// Runs in-process macOS Vision OCR directly on a packed 32-bit BGRA frame buffer (zero PNG overhead),
/// returning tight per-element [`RawOcrBox`]es in normalized `[0..1]` top-left coordinates.
pub fn ocr_bgra_boxes(
    bgra_bytes: &[u8],
    width: u32,
    height: u32,
    crop: Option<PixelCropRect>,
) -> Result<Vec<RawOcrBox>> {
    #[cfg(target_os = "macos")]
    {
        macos_ffi::recognize_bgra_boxes(bgra_bytes, width, height, crop)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (bgra_bytes, width, height, crop);
        bail!("Native Vision OCR is available on macOS")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sorts_top_to_bottom_and_groups_same_line_left_to_right() {
        let boxes = vec![
            RawOcrBox {
                text: "18:45".into(),
                y_top: 0.402,
                x_left: 0.82,
                width: 0.08,
                height: 0.025,
            },
            RawOcrBox {
                text: "12 сентября".into(),
                y_top: 0.12,
                x_left: 0.42,
                width: 0.18,
                height: 0.03,
            },
            RawOcrBox {
                text: "Dyson Airwrap".into(),
                y_top: 0.40,
                x_left: 0.10,
                width: 0.25,
                height: 0.028,
            },
            RawOcrBox {
                text: "Керамическая кружка".into(),
                y_top: 0.65,
                x_left: 0.10,
                width: 0.30,
                height: 0.028,
            },
        ];
        let lines = sort_and_group_ocr_lines(boxes);
        let texts: Vec<&str> = lines.iter().map(|l| l.text.as_str()).collect();
        assert_eq!(
            texts,
            vec!["12 сентября", "Dyson Airwrap 18:45", "Керамическая кружка"]
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn vision_ocr_recognizes_cyrillic_latin_and_dates_in_reading_order() {
        let png = macos_ffi::render_synthetic_text_png(
            &[
                "14 сентября 2026",
                "Вишлист Алисы: Dyson Airwrap",
                "Керамическая кружка Matcha Set",
                "28 августа 2026",
            ],
            900,
            340,
        )
        .expect("render synthetic PNG");

        let lines = ocr_png_bytes(&png, None).expect("Vision OCR must succeed on macOS");
        let joined = lines
            .iter()
            .map(|l| l.text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        let lower = joined.to_lowercase();

        assert!(
            lines.len() >= 4,
            "expected at least 4 OCR lines, got: {joined:?}"
        );
        assert!(
            lower.contains("14 сентября") && lower.contains("2026"),
            "expected Russian date in OCR output, got: {joined:?}"
        );
        assert!(
            lower.contains("dyson") && lower.contains("airwrap"),
            "expected Latin product name in OCR output, got: {joined:?}"
        );
        assert!(
            lower.contains("кружка") && lower.contains("matcha"),
            "expected mixed Cyrillic + Latin line, got: {joined:?}"
        );
        assert!(
            lower.contains("28 августа"),
            "expected second Russian date, got: {joined:?}"
        );

        // Verify top-to-bottom reading order: September line precedes August line.
        let sep_pos = lower.find("14 сентября").unwrap();
        let aug_pos = lower.find("28 августа").unwrap();
        assert!(
            sep_pos < aug_pos,
            "expected top-to-bottom reading order (sep={sep_pos} < aug={aug_pos})"
        );
    }
}
