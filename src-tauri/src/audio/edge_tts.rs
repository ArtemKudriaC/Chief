//! Async Microsoft Edge Read Aloud Neural TTS WebSocket client (Sec-MS-GEC v2)
//! with streaming 24 kHz MP3 -> f32 PCM decoding and instant barge-in cancellation.

use anyhow::{bail, Context, Result};
use chrono::Utc;
use futures_util::{SinkExt, StreamExt};
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::{CodecParameters, DecoderOptions, CODEC_TYPE_MP3};
use symphonia::core::formats::Packet;
use tokio_tungstenite::tungstenite::{
    client::IntoClientRequest,
    http::{HeaderValue, StatusCode},
    Error as WsError, Message,
};

pub const EDGE_SAMPLE_RATE: u32 = 24_000;
pub const DEFAULT_TTFB_TIMEOUT: Duration = Duration::from_millis(3000);

const BASE_URL: &str = "speech.platform.bing.com/consumer/speech/synthesize/readaloud";
const EDGE_HOST: &str = "speech.platform.bing.com";
const EDGE_PORT: u16 = 443;
const TCP_CONNECT_TIMEOUT: Duration = Duration::from_millis(1200);
const TRUSTED_CLIENT_TOKEN: &str = "6A5AA1D4EAFF4E9FB37E23D68491D6F4";
const CHROMIUM_MAJOR_VERSION: &str = "143";
const SEC_MS_GEC_VERSION: &str = "2-143.0.3650.75";
const WIN_EPOCH: f64 = 11_644_473_600.0;

static CLOCK_SKEW_MS: AtomicI64 = AtomicI64::new(0);

// ---------------------------------------------------------------- Sec-MS-GEC v2 DRM

const SHA256_INITIAL: [u32; 8] = [
    0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
    0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
];

const SHA256_STATE: [u32; 8] = [
    0xFD9FBEA2, 0x91243CE7, 0xBE499094, 0xCD2E1E0A,
    0x6C006F49, 0x04BD35AB, 0xFEB0A7E4, 0x03EFFBD2,
];

const SHA256_SCHEDULE: [u32; 14] = [
    0xEB24BF9E, 0x1558691F, 0xA0C09EE2, 0x0CFA32BA,
    0xA622EE8C, 0xD1DD9491, 0xC0DD25A0, 0xF9E70AB6,
    0xF0C31573, 0x7058CE4E, 0x7188E606, 0x00E5AB33,
    0xD258B060, 0x72766564,
];

const SHA256_ROUND_CONSTANTS: [u32; 64] = [
    0x428A2F98, 0x71374491, 0xB5C0FBCF, 0xE9B5DBA5,
    0x3956C25B, 0x59F111F1, 0x923F82A4, 0xAB1C5ED5,
    0xD807AA98, 0x12835B01, 0x243185BE, 0x550C7DC3,
    0x72BE5D74, 0x80DEB1FE, 0x9BDC06A7, 0xC19BF174,
    0xE49B69C1, 0xEFBE4786, 0x0FC19DC6, 0x240CA1CC,
    0x2DE92C6F, 0x4A7484AA, 0x5CB0A9DC, 0x76F988DA,
    0x983E5152, 0xA831C66D, 0xB00327C8, 0xBF597FC7,
    0xC6E00BF3, 0xD5A79147, 0x06CA6351, 0x14292967,
    0x27B70A85, 0x2E1B2138, 0x4D2C6DFC, 0x53380D13,
    0x650A7354, 0x766A0ABB, 0x81C2C92E, 0x92722C85,
    0xA2BFE8A1, 0xA81A664B, 0xC24B8B70, 0xC76C51A3,
    0xD192E819, 0xD6990624, 0xF40E3585, 0x106AA070,
    0x19A4C116, 0x1E376C08, 0x2748774C, 0x34B0BCB5,
    0x391C0CB3, 0x4ED8AA4A, 0x5B9CCA4F, 0x682E6FF3,
    0x748F82EE, 0x78A5636F, 0x84C87814, 0x8CC70208,
    0x90BEFFFA, 0xA4506CEB, 0xBEF9A3F7, 0xC67178F2,
];

const SHA256_ADJUSTMENT: u32 = 0xC9DC06A7;
const SHA256_SIGMA0_ADJUSTMENT: u32 = 0x059C0B80;
const SHA256_SIGMA1_ADJUSTMENT: u32 = 0x000B92C0;

const CS64_COEFFICIENTS: [(u32, u32); 14] = [
    (0xE82E91B1, 0xB32700D0),
    (0x44DE24C6, 0x88DFF51D),
    (0x3BEB65BC, 0x29514038),
    (0xC89C5933, 0xB328CBDF),
    (0x8D1EC211, 0xD405B4D5),
    (0x314EF5D5, 0x26E55F3C),
    (0xE92491B1, 0x607801C6),
    (0xF0A5B9D5, 0x82B2C1FB),
    (0x06064CF3, 0xFA51A3DA),
    (0xDA79FA60, 0x207CC464),
    (0xBED20560, 0x3C3C74F3),
    (0x89F9C9F8, 0xD2D14B61),
    (0x35FA38C6, 0xBB04A2C1),
    (0xCB49E3C6, 0xC5626167),
];
const CS64_FACTOR: u32 = 0x82893933;
const CS64_ADJUSTMENT0: u32 = 0xF2F90B1A;
const CS64_ADJUSTMENT1: u32 = 0x0B1A0000;

#[inline]
fn sigma0(v: u32) -> u32 {
    v.rotate_right(7) ^ v.rotate_right(18) ^ (v >> 3)
}

#[inline]
fn sigma1(v: u32) -> u32 {
    v.rotate_right(17) ^ v.rotate_right(19) ^ (v >> 10)
}

fn sha256_rounds(state: [u32; 8], words: &[u32; 64], first_round: usize) -> [u32; 8] {
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = state;
    for (index, &word) in words.iter().enumerate().skip(first_round) {
        let k = if first_round == 14 && index == 14 {
            SHA256_ADJUSTMENT
        } else {
            SHA256_ROUND_CONSTANTS[index]
        };
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = g ^ (e & (f ^ g));
        let t1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(k)
            .wrapping_add(word);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) | (c & (a | b));
        let t2 = s0.wrapping_add(maj);

        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(t1);
        d = c;
        c = b;
        b = a;
        a = t1.wrapping_add(t2);
    }
    [a, b, c, d, e, f, g, h]
}

fn expand_sha256_schedule(words: &mut [u32; 64], first_word: usize) {
    for index in first_word..64 {
        words[index] = sigma1(words[index - 2])
            .wrapping_add(words[index - 7])
            .wrapping_add(sigma0(words[index - 15]))
            .wrapping_add(words[index - 16]);
    }
}

fn sha256_init(head: &[u8]) -> [u32; 8] {
    let mut words = [0u32; 64];
    words[14] = ((head[0] as u32) << 16) | ((head[1] as u32) << 8) | (head[2] as u32);
    words[15] = u32::from_be_bytes([head[3], head[4], head[5], head[6]]);
    for index in 16..30 {
        let mut value = SHA256_SCHEDULE[index - 16];
        if index - 2 >= 14 {
            let s1 = sigma1(words[index - 2]);
            value = value.wrapping_add(if index == 16 {
                s1 ^ SHA256_SIGMA1_ADJUSTMENT
            } else {
                s1
            });
        }
        if index - 7 >= 14 {
            value = value.wrapping_add(words[index - 7]);
        }
        if index - 15 >= 14 {
            let s0 = sigma0(words[index - 15]);
            value = value.wrapping_add(if index == 29 {
                s0 ^ SHA256_SIGMA0_ADJUSTMENT
            } else {
                s0
            });
        }
        words[index] = value;
    }
    words[30] = sigma1(words[28])
        .wrapping_add(words[23])
        .wrapping_add(sigma0(words[15]))
        .wrapping_add(words[14])
        .wrapping_add(SHA256_ADJUSTMENT)
        .wrapping_sub(SHA256_ROUND_CONSTANTS[14]);
    expand_sha256_schedule(&mut words, 31);
    let working = sha256_rounds(SHA256_STATE, &words, 14);
    let mut out = [0u32; 8];
    for i in 0..8 {
        out[i] = SHA256_INITIAL[i].wrapping_add(working[i]);
    }
    out
}

fn custom_sha256_digest(data: &[u8]) -> [u8; 32] {
    debug_assert!(data.len() >= 7);
    let total_len = 57 + data.len();
    let pad_zeros = (55isize - total_len as isize).rem_euclid(64) as usize;
    let mut padded = Vec::with_capacity(data.len() - 7 + 1 + pad_zeros + 8);
    padded.extend_from_slice(&data[7..]);
    padded.push(0x80);
    padded.resize(padded.len() + pad_zeros, 0);
    padded.extend_from_slice(&((total_len as u64) * 8).to_be_bytes());

    let mut state = sha256_init(&data[..7]);
    for block in padded.chunks_exact(64) {
        let mut words = [0u32; 64];
        for (i, chunk) in block.chunks_exact(4).enumerate() {
            words[i] = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        expand_sha256_schedule(&mut words, 16);
        let working = sha256_rounds(state, &words, 0);
        for i in 0..8 {
            state[i] = state[i].wrapping_add(working[i]);
        }
    }
    let mut digest = [0u8; 32];
    for (i, w) in state.iter().enumerate() {
        digest[i * 4..(i + 1) * 4].copy_from_slice(&w.to_be_bytes());
    }
    digest
}

fn words_le4_even(data: &[u8]) -> Vec<u32> {
    let rem = data.len() % 4;
    let pad = if rem == 0 { 0 } else { 4 - rem };
    let mut buf = Vec::with_capacity(data.len() + pad);
    buf.extend_from_slice(data);
    buf.resize(buf.len() + pad, 0);
    let mut words: Vec<u32> = buf
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    if words.len() % 2 == 1 {
        words.push(0);
    }
    words
}

fn cs64_digest(data: &[u8], digest: &[u8; 32]) -> (u32, u32) {
    let key_a = u32::from_le_bytes([digest[0], digest[1], digest[2], digest[3]]) | 1;
    let key_b = u32::from_le_bytes([digest[4], digest[5], digest[6], digest[7]]) | 1;
    let factors = [
        key_a.wrapping_mul(CS64_FACTOR),
        key_b.wrapping_mul(CS64_FACTOR),
    ];

    let mut terms: Vec<u32> = CS64_COEFFICIENTS
        .iter()
        .enumerate()
        .map(|(i, &(coeff, _))| coeff.wrapping_mul(factors[i % 2]))
        .collect();
    let mut offsets: Vec<u32> = CS64_COEFFICIENTS.iter().map(|&(_, off)| off).collect();

    let mut prefixed = Vec::with_capacity(1 + data.len());
    prefixed.push(0u8);
    prefixed.extend_from_slice(data);
    for (index, word) in words_le4_even(&prefixed).into_iter().enumerate() {
        let mut term = word.wrapping_mul(if index % 2 == 0 { key_a } else { key_b });
        let mut offset = word
            .rotate_left(16)
            .wrapping_mul(if index % 2 == 0 { 0xEF0569FB } else { 0xC31713DB });
        if index == 0 {
            term = term.wrapping_add(CS64_ADJUSTMENT0.wrapping_mul(factors[0]));
            offset = offset.wrapping_add(CS64_ADJUSTMENT1);
        }
        terms.push(term);
        offsets.push(offset);
    }

    let (mut swap_acc, mut swap_last, mut state, mut acc) = (0u32, 0u32, 0u32, 0u32);
    for index in (0..terms.len()).step_by(2) {
        let (x, y) = (terms[index], terms[index + 1]);
        let t = offsets[index].wrapping_add(x).rotate_left(16);
        let q = t.wrapping_mul(0x76F50F34);
        swap_acc = swap_acc.wrapping_add(q.rotate_left(16).wrapping_mul(0xC3EFEA97).wrapping_add(q));

        let t = offsets[index + 1].wrapping_add(y).rotate_left(16);
        let q = t.wrapping_mul(0x1881CE3C);
        swap_last = q.rotate_left(16).wrapping_mul(0x35BD1EC9).wrapping_add(q);
        swap_acc = swap_acc.wrapping_add(swap_last);

        state = state.wrapping_mul(key_a).wrapping_add(x);
        state = state.rotate_left(16).wrapping_mul(0xCF98B111);
        state = state.rotate_left(16).wrapping_mul(0x87085B9F);
        state = state.rotate_left(16).wrapping_mul(0x12CEB96D);
        state = state.rotate_left(16).wrapping_mul(0x257E1D83);
        acc = acc.wrapping_add(state);

        let t = state.wrapping_mul(key_b).wrapping_add(y);
        let t = t.rotate_left(16).wrapping_mul(0xA27416F5);
        let t = t.rotate_left(16).wrapping_mul(0xD38396FF);
        state = t
            .rotate_left(16)
            .wrapping_mul(0x7C932B89)
            .rotate_left(16)
            .wrapping_mul(0xBFA49F69);
        acc = acc.wrapping_add(state);
    }
    (swap_last ^ state, swap_acc ^ acc)
}

fn hex_upper(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02X}");
    }
    out
}

pub fn generate_sec_ms_gec_v2(unix_timestamp: f64) -> String {
    let mut ticks = unix_timestamp + WIN_EPOCH;
    ticks -= ticks % 300.0;
    ticks *= 1e7;
    let payload = format!("{ticks:.0}{TRUSTED_CLIENT_TOKEN}");
    let digest = custom_sha256_digest(payload.as_bytes());
    let (w0, w1) = cs64_digest(payload.as_bytes(), &digest);
    let mut cs_bytes = [0u8; 8];
    cs_bytes[..4].copy_from_slice(&w0.to_le_bytes());
    cs_bytes[4..].copy_from_slice(&w1.to_le_bytes());
    format!("{}-{}", hex_upper(&cs_bytes), hex_upper(&digest))
}

fn now_unix_adjusted() -> f64 {
    let base = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64();
    base + CLOCK_SKEW_MS.load(Ordering::Relaxed) as f64 / 1000.0
}

fn random_hex_16(upper: bool) -> String {
    // Non-cryptographic connection/MUID identifier derived from time + stack randomness.
    let mut bytes = [0u8; 16];
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let pid = std::process::id() as u128;
    let ptr = (&bytes as *const [u8; 16] as usize) as u128;
    let mut x = nanos ^ (pid << 64) ^ (ptr << 17) ^ 0x9E37_79B9_7F4A_7C15_F39C_C060_5CED_C834;
    for chunk in bytes.chunks_mut(8) {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        chunk.copy_from_slice(&(x as u64).to_le_bytes());
    }
    let hex = hex_upper(&bytes);
    if upper {
        hex
    } else {
        hex.to_ascii_lowercase()
    }
}

pub fn rate_to_ssml(rate: f32) -> String {
    let clamped = if rate.is_finite() {
        rate.clamp(0.5, 2.0)
    } else {
        1.1
    };
    let pct = ((clamped - 1.0) * 100.0).round() as i32;
    format!("{pct:+}%")
}

pub fn escape_ssml(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            // Strip XML-incompatible control characters.
            '\x00'..='\x08' | '\x0B' | '\x0C' | '\x0E'..='\x1F' => out.push(' '),
            other => out.push(other),
        }
    }
    out
}

pub fn format_ssml_voice(voice: &str) -> String {
    let trimmed = voice.trim();
    if trimmed.starts_with("Microsoft Server Speech Text to Speech Voice (") {
        return trimmed.to_owned();
    }
    let parts: Vec<&str> = trimmed.split('-').collect();
    if parts.len() >= 3 {
        let name = parts[parts.len() - 1];
        let locale = parts[..parts.len() - 1].join("-");
        return format!("Microsoft Server Speech Text to Speech Voice ({locale}, {name})");
    }
    trimmed.to_owned()
}

fn build_ssml(voice: &str, rate: f32, text: &str) -> String {
    let full_voice = format_ssml_voice(voice);
    format!(
        "<speak version='1.0' xmlns='http://www.w3.org/2001/10/synthesis' xml:lang='en-US'>\
         <voice name='{}'>\
         <prosody pitch='+0Hz' rate='{}' volume='+0%'>{}</prosody>\
         </voice></speak>",
        escape_ssml(&full_voice),
        rate_to_ssml(rate),
        escape_ssml(text),
    )
}

fn js_utc_timestamp() -> String {
    Utc::now()
        .format("%a %b %d %Y %H:%M:%S GMT+0000 (Coordinated Universal Time)")
        .to_string()
}

// ---------------------------------------------------------------- Streaming MP3 frame parser + decoder

struct StreamingMp3 {
    buf: Vec<u8>,
    decoder: Box<dyn symphonia::core::codecs::Decoder>,
}

impl StreamingMp3 {
    fn new() -> Result<Self> {
        let mut params = CodecParameters::new();
        params.for_codec(CODEC_TYPE_MP3);
        let decoder = symphonia::default::get_codecs()
            .make(&params, &DecoderOptions::default())
            .context("Could not initialize MP3 decoder")?;
        Ok(Self {
            buf: Vec::with_capacity(8192),
            decoder,
        })
    }

    fn push(&mut self, bytes: &[u8], mut on_pcm: impl FnMut(&[f32]) -> bool) -> Result<bool> {
        self.buf.extend_from_slice(bytes);
        while let Some((start, len)) = next_mp3_frame(&self.buf) {
            let frame = &self.buf[start..start + len];
            let packet = Packet::new_from_slice(0, 0, 0, frame);
            let keep_going = match self.decoder.decode(&packet) {
                Ok(decoded) => {
                    let spec = *decoded.spec();
                    let channels = spec.channels.count().max(1);
                    let mut sample_buf = SampleBuffer::<f32>::new(decoded.capacity() as u64, spec);
                    sample_buf.copy_interleaved_ref(decoded);
                    let samples = sample_buf.samples();
                    if channels == 1 {
                        on_pcm(samples)
                    } else {
                        let mono: Vec<f32> = samples
                            .chunks(channels)
                            .map(|ch| ch.iter().sum::<f32>() / channels as f32)
                            .collect();
                        on_pcm(&mono)
                    }
                }
                Err(symphonia::core::errors::Error::DecodeError(_)) => true,
                Err(err) => return Err(err.into()),
            };
            self.buf.drain(..start + len);
            if !keep_going {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

/// Finds the byte range `(start, len)` of the first complete MPEG Layer III frame in `buf`.
pub(crate) fn next_mp3_frame(buf: &[u8]) -> Option<(usize, usize)> {
    const BITRATES_V1_L3: [usize; 16] = [
        0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 0,
    ];
    const BITRATES_V2_L3: [usize; 16] = [
        0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 0,
    ];
    const RATES_V1: [usize; 4] = [44100, 48000, 32000, 0];
    const RATES_V2: [usize; 4] = [22050, 24000, 16000, 0];
    const RATES_V25: [usize; 4] = [11025, 12000, 8000, 0];

    let mut i = 0;
    while i + 4 <= buf.len() {
        if buf[i] != 0xFF || (buf[i + 1] & 0xE0) != 0xE0 {
            i += 1;
            continue;
        }
        let version = (buf[i + 1] >> 3) & 0x03; // 3 = MPEG1, 2 = MPEG2, 0 = MPEG2.5
        let layer = (buf[i + 1] >> 1) & 0x03; // 1 = Layer III
        let br_idx = ((buf[i + 2] >> 4) & 0x0F) as usize;
        let sr_idx = ((buf[i + 2] >> 2) & 0x03) as usize;
        let padding = ((buf[i + 2] >> 1) & 0x01) as usize;

        if version == 1 || layer != 1 || br_idx == 0 || br_idx == 15 || sr_idx == 3 {
            i += 1;
            continue;
        }
        let (bitrate_kbps, sample_rate, coef) = match version {
            3 => (BITRATES_V1_L3[br_idx], RATES_V1[sr_idx], 144_000usize),
            2 => (BITRATES_V2_L3[br_idx], RATES_V2[sr_idx], 72_000usize),
            0 => (BITRATES_V2_L3[br_idx], RATES_V25[sr_idx], 72_000usize),
            _ => {
                i += 1;
                continue;
            }
        };
        if bitrate_kbps == 0 || sample_rate == 0 {
            i += 1;
            continue;
        }
        let frame_len = coef * bitrate_kbps / sample_rate + padding;
        if frame_len < 4 {
            i += 1;
            continue;
        }
        if i + frame_len <= buf.len() {
            return Some((i, frame_len));
        }
        return None;
    }
    None
}

// ---------------------------------------------------------------- WebSocket client

fn build_ws_request() -> Result<tokio_tungstenite::tungstenite::http::Request<()>> {
    let conn_id = random_hex_16(false);
    let gec = generate_sec_ms_gec_v2(now_unix_adjusted());
    let url = format!(
        "wss://{BASE_URL}/edge/v1?TrustedClientToken={TRUSTED_CLIENT_TOKEN}\
         &ConnectionId={conn_id}&Sec-MS-GEC={gec}&Sec-MS-GEC-Version={SEC_MS_GEC_VERSION}"
    );
    let mut req = url.into_client_request()?;
    let headers = req.headers_mut();
    headers.insert("Pragma", HeaderValue::from_static("no-cache"));
    headers.insert("Cache-Control", HeaderValue::from_static("no-cache"));
    headers.insert(
        "Origin",
        HeaderValue::from_static("chrome-extension://jdiccldimpdaibmpdkjnbmckianbfold"),
    );
    headers.insert(
        "User-Agent",
        HeaderValue::from_str(&format!(
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 \
             (KHTML, like Gecko) Chrome/{CHROMIUM_MAJOR_VERSION}.0.0.0 Safari/537.36 \
             Edg/{CHROMIUM_MAJOR_VERSION}.0.0.0"
        ))?,
    );
    headers.insert("Accept-Language", HeaderValue::from_static("en-US,en;q=0.9"));
    headers.insert(
        "Cookie",
        HeaderValue::from_str(&format!("muid={};", random_hex_16(true)))?,
    );
    Ok(req)
}

fn adjust_clock_skew_from_http(date_header: &str) -> bool {
    let Ok(server_dt) = chrono::DateTime::parse_from_rfc2822(date_header) else {
        return false;
    };
    let server_secs = server_dt.timestamp() as f64;
    let client_secs = now_unix_adjusted();
    let delta_ms = ((server_secs - client_secs) * 1000.0).round() as i64;
    CLOCK_SKEW_MS.fetch_add(delta_ms, Ordering::Relaxed);
    true
}

async fn connect_ws_fast(
    req: tokio_tungstenite::tungstenite::http::Request<()>,
    budget: Duration,
) -> std::result::Result<
    (
        tokio_tungstenite::WebSocketStream<
            tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
        >,
        tokio_tungstenite::tungstenite::handshake::client::Response,
    ),
    WsError,
> {
    let deadline = Instant::now() + budget;
    let lookup_budget = budget.min(TCP_CONNECT_TIMEOUT);
    let mut addrs: Vec<std::net::SocketAddr> =
        match tokio::time::timeout(lookup_budget, tokio::net::lookup_host((EDGE_HOST, EDGE_PORT)))
            .await
        {
            Ok(Ok(iter)) => iter.collect(),
            _ => {
                return tokio::time::timeout(budget, tokio_tungstenite::connect_async(req))
                    .await
                    .map_err(|_| {
                        WsError::Io(std::io::Error::new(
                            std::io::ErrorKind::TimedOut,
                            "Edge TTS DNS/connect timed out",
                        ))
                    })?;
            }
        };
    // Prefer IPv4 addresses first to avoid IPv6 blackhole stalls.
    addrs.sort_by_key(|addr| if addr.is_ipv4() { 0u8 } else { 1u8 });

    let mut tcp = None;
    let mut last_io_err = None;
    for addr in addrs.into_iter().take(4) {
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            break;
        }
        let step = left.min(TCP_CONNECT_TIMEOUT);
        match tokio::time::timeout(step, tokio::net::TcpStream::connect(addr)).await {
            Ok(Ok(stream)) => {
                let _ = stream.set_nodelay(true);
                tcp = Some(stream);
                break;
            }
            Ok(Err(err)) => last_io_err = Some(err),
            Err(_) => {
                last_io_err = Some(std::io::Error::new(
                    std::io::ErrorKind::TimedOut,
                    format!("TCP connect to {addr} timed out"),
                ));
            }
        }
    }
    let Some(tcp) = tcp else {
        return Err(WsError::Io(last_io_err.unwrap_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::TimedOut, "Edge TTS TCP connect failed")
        })));
    };
    let left = deadline.saturating_duration_since(Instant::now());
    if left.is_zero() {
        return Err(WsError::Io(std::io::Error::new(
            std::io::ErrorKind::TimedOut,
            "Edge TTS TLS handshake budget exhausted",
        )));
    }
    tokio::time::timeout(
        left,
        tokio_tungstenite::client_async_tls_with_config(req, tcp, None, None),
    )
    .await
    .map_err(|_| {
        WsError::Io(std::io::Error::new(
            std::io::ErrorKind::TimedOut,
            "Edge TTS TLS/WebSocket handshake timed out",
        ))
    })?
}

pub type EdgeWsStream = tokio_tungstenite::WebSocketStream<
    tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
>;

/// A pre-connected, `speech.config`-initialized Edge TTS WebSocket ready for instant SSML dispatch.
pub struct PrewarmedWs {
    ws: EdgeWsStream,
    created_at: Instant,
}

impl PrewarmedWs {
    pub fn is_fresh(&self) -> bool {
        self.created_at.elapsed() < Duration::from_secs(20)
    }
}

async fn open_ws_connected(budget: Duration) -> Result<EdgeWsStream> {
    let started = Instant::now();
    let mut attempt = 0;
    loop {
        let remaining = budget
            .checked_sub(started.elapsed())
            .ok_or_else(|| anyhow::anyhow!("Edge TTS timed out connecting"))?;
        let req = build_ws_request()?;
        match connect_ws_fast(req, remaining).await {
            Ok((stream, _)) => return Ok(stream),
            Err(WsError::Http(resp))
                if resp.status() == StatusCode::FORBIDDEN && attempt == 0 =>
            {
                if let Some(date) = resp
                    .headers()
                    .get("date")
                    .and_then(|v| v.to_str().ok())
                {
                    if adjust_clock_skew_from_http(date) {
                        attempt += 1;
                        continue;
                    }
                }
                bail!("Edge TTS rejected handshake with HTTP 403");
            }
            Err(WsError::Io(ref io_err))
                if attempt == 0
                    && matches!(
                        io_err.kind(),
                        std::io::ErrorKind::ConnectionReset
                            | std::io::ErrorKind::BrokenPipe
                            | std::io::ErrorKind::UnexpectedEof
                    ) =>
            {
                attempt += 1;
                continue;
            }
            Err(err) => return Err(err).context("Edge TTS WebSocket handshake failed"),
        }
    }
}

async fn send_config_and_ssml(ws: &mut EdgeWsStream, voice: &str, rate: f32, text: &str) -> Result<()> {
    let ts = js_utc_timestamp();
    let config_msg = format!(
        "X-Timestamp:{ts}\r\n\
         Content-Type:application/json; charset=utf-8\r\n\
         Path:speech.config\r\n\r\n\
         {{\"context\":{{\"synthesis\":{{\"audio\":{{\"metadataoptions\":{{\
         \"sentenceBoundaryEnabled\":\"false\",\"wordBoundaryEnabled\":\"false\"}},\
         \"outputFormat\":\"audio-24khz-48kbitrate-mono-mp3\"}}}}}}}}\r\n"
    );
    ws.send(Message::Text(config_msg.into())).await?;

    let req_id = random_hex_16(false);
    let ssml_msg = format!(
        "X-RequestId:{req_id}\r\n\
         Content-Type:application/ssml+xml\r\n\
         X-Timestamp:{ts}Z\r\n\
         Path:ssml\r\n\r\n{}",
        build_ssml(voice, rate, text)
    );
    ws.send(Message::Text(ssml_msg.into())).await?;
    Ok(())
}

/// Pre-opens an Edge TTS TCP+TLS+WebSocket connection during LLM `Thinking`
/// so the first sentence sends `speech.config` + `ssml` together with ~0ms connect overhead.
pub async fn prewarm_ws(budget: Duration) -> Result<PrewarmedWs> {
    let ws = open_ws_connected(budget).await?;
    Ok(PrewarmedWs {
        ws,
        created_at: Instant::now(),
    })
}

/// Streams decoded 24 kHz mono f32 PCM samples from Edge Neural TTS.
/// Returns `Ok(audio_bytes)` if audio streamed (or was cancelled cleanly after start),
/// or `Err` on handshake/network/timeout failure before completion.
pub async fn stream_pcm(
    text: &str,
    voice: &str,
    rate: f32,
    cancel: Arc<AtomicBool>,
    ttfb_timeout: Duration,
    on_pcm: impl FnMut(&[f32]) -> bool,
) -> Result<usize> {
    stream_pcm_with_hooks(
        text,
        voice,
        rate,
        cancel,
        ttfb_timeout,
        None,
        || {},
        || {},
        on_pcm,
    )
    .await
}

/// Same as [`stream_pcm`] with optional pre-warmed WebSocket and phase timing hooks.
#[allow(clippy::too_many_arguments)]
pub async fn stream_pcm_with_hooks(
    text: &str,
    voice: &str,
    rate: f32,
    cancel: Arc<AtomicBool>,
    ttfb_timeout: Duration,
    prewarmed: Option<PrewarmedWs>,
    mut on_ws_connected: impl FnMut(),
    mut on_first_audio: impl FnMut(),
    mut on_pcm: impl FnMut(&[f32]) -> bool,
) -> Result<usize> {
    if cancel.load(Ordering::Acquire) {
        return Ok(0);
    }
    let started = Instant::now();

    let mut ws = match prewarmed {
        Some(warm) if warm.is_fresh() => warm.ws,
        _ => {
            let remaining = ttfb_timeout
                .checked_sub(started.elapsed())
                .ok_or_else(|| anyhow::anyhow!("Edge TTS timed out connecting"))?;
            open_ws_connected(remaining).await?
        }
    };
    on_ws_connected();

    if cancel.load(Ordering::Acquire) {
        drop(ws);
        return Ok(0);
    }

    if send_config_and_ssml(&mut ws, voice, rate, text).await.is_err() {
        // Pre-warmed socket went stale; reconnect cleanly once.
        let remaining = ttfb_timeout
            .checked_sub(started.elapsed())
            .ok_or_else(|| anyhow::anyhow!("Edge TTS timed out reconnecting"))?;
        ws = open_ws_connected(remaining).await?;
        send_config_and_ssml(&mut ws, voice, rate, text).await?;
    }

    let mut mp3 = StreamingMp3::new()?;
    let mut audio_bytes = 0usize;
    let mut got_first_audio = false;

    loop {
        if cancel.load(Ordering::Acquire) {
            drop(ws);
            return Ok(audio_bytes);
        }
        let step_timeout = if !got_first_audio {
            ttfb_timeout
                .checked_sub(started.elapsed())
                .ok_or_else(|| anyhow::anyhow!("Edge TTS exceeded TTFB timeout"))?
        } else {
            Duration::from_secs(12)
        };
        let next_msg = {
            let cancel_ref = &cancel;
            let wait_cancel = async {
                while !cancel_ref.load(Ordering::Acquire) {
                    tokio::time::sleep(Duration::from_millis(25)).await;
                }
            };
            tokio::select! {
                biased;
                () = wait_cancel => {
                    drop(ws);
                    return Ok(audio_bytes);
                }
                () = tokio::time::sleep(step_timeout) => {
                    bail!("Edge TTS timed out waiting for audio");
                }
                msg = ws.next() => msg,
            }
        };

        let Some(frame) = next_msg else {
            break;
        };
        match frame? {
            Message::Binary(data) => {
                if data.len() < 2 {
                    continue;
                }
                let header_len = u16::from_be_bytes([data[0], data[1]]) as usize;
                if 2 + header_len > data.len() {
                    continue;
                }
                let header = &data[2..2 + header_len];
                if !header
                    .windows(10)
                    .any(|w| w.eq_ignore_ascii_case(b"Path:audio"))
                {
                    continue;
                }
                let payload = &data[2 + header_len..];
                if !payload.is_empty() {
                    if !got_first_audio {
                        got_first_audio = true;
                        on_first_audio();
                    }
                    audio_bytes += payload.len();
                    let keep_going = mp3.push(payload, &mut on_pcm)?;
                    if !keep_going {
                        drop(ws);
                        return Ok(audio_bytes);
                    }
                }
            }
            Message::Text(txt) => {
                if txt.contains("Path:turn.end") {
                    break;
                }
            }
            Message::Close(_) => break,
            _ => {}
        }
    }

    drop(ws);
    if audio_bytes == 0 && !cancel.load(Ordering::Acquire) {
        bail!("Edge TTS finished without returning audio");
    }
    Ok(audio_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sec_ms_gec_v2_matches_reference_vectors() {
        assert_eq!(
            generate_sec_ms_gec_v2(1_700_000_000.0),
            "2CD23A2CA0B2595A-F3C846C370E05F9CC83ACC5F995C5F5D87A4D0F14CE8936A0F902E64099E38A2"
        );
        assert_eq!(
            generate_sec_ms_gec_v2(1_760_000_000.0),
            "6D50DDDB91812C33-DD68EFB01898B0750C9797D51A5FF93471DFDAE6888A1039D532CBDCCE54545D"
        );
        assert_eq!(
            generate_sec_ms_gec_v2(1_797_240_000.0),
            "0AF1D8E4FBC66D00-84009DD618580EACC6D1E673E3E7DD8DCF78C8338766885260469D072D3820B6"
        );
    }

    #[test]
    fn rate_and_ssml_escape_format_cleanly() {
        assert_eq!(rate_to_ssml(0.9), "-10%");
        assert_eq!(rate_to_ssml(1.0), "+0%");
        assert_eq!(rate_to_ssml(1.1), "+10%");
        assert_eq!(rate_to_ssml(1.25), "+25%");
        assert_eq!(escape_ssml("A < B & \"C\""), "A &lt; B &amp; &quot;C&quot;");
        assert_eq!(
            format_ssml_voice("en-US-AndrewMultilingualNeural"),
            "Microsoft Server Speech Text to Speech Voice (en-US, AndrewMultilingualNeural)"
        );
        assert_eq!(
            format_ssml_voice("ru-RU-DmitryNeural"),
            "Microsoft Server Speech Text to Speech Voice (ru-RU, DmitryNeural)"
        );
    }

    #[test]
    fn mp3_frame_finder_handles_24khz_48kbps_mpeg2_l3_headers() {
        // MPEG-2 (10) Layer III (01) no-CRC (1) -> 0xFF 0xF3
        // 48 kbps (idx 6 -> 0110) 24 kHz (idx 1 -> 01) pad 0 -> 0x64
        // Frame len = 72000 * 48 / 24000 = 144 bytes.
        let mut buf = vec![0x00, 0x11]; // 2 garbage lead bytes
        buf.push(0xFF);
        buf.push(0xF3);
        buf.push(0x64);
        buf.push(0xC0);
        buf.resize(2 + 143, 0);
        assert_eq!(next_mp3_frame(&buf), None, "incomplete frame must wait");
        buf.push(0);
        assert_eq!(next_mp3_frame(&buf), Some((2, 144)));
    }

    #[tokio::test]
    async fn cancelled_edge_stream_returns_immediately_without_network() {
        let cancel = Arc::new(AtomicBool::new(true));
        let mut pcm_calls = 0usize;
        let bytes = stream_pcm(
            "Hello",
            "en-US-AndrewMultilingualNeural",
            1.1,
            cancel,
            DEFAULT_TTFB_TIMEOUT,
            |_| {
                pcm_calls += 1;
                true
            },
        )
        .await
        .unwrap();
        assert_eq!(bytes, 0);
        assert_eq!(pcm_calls, 0);
    }

    /// Live handshake smoke test against Microsoft Edge Read Aloud endpoint.
    #[tokio::test]
    #[ignore = "live network check: cargo test live_edge_tts_handshake -- --ignored --nocapture"]
    async fn live_edge_tts_handshake_synthesizes_mixed_ru_en_audio() {
        let t0 = Instant::now();
        let warm = prewarm_ws(Duration::from_secs(3))
            .await
            .expect("prewarm Edge WebSocket");
        let prewarm_ms = t0.elapsed().as_millis();
        let t_send = Instant::now();
        let first_ms = Arc::new(std::sync::atomic::AtomicI64::new(-1));
        let first_c = first_ms.clone();
        let cancel = Arc::new(AtomicBool::new(false));
        let mut total_samples = 0usize;
        let bytes = stream_pcm_with_hooks(
            "Во Вроцлаве сейчас ноль градусов. Сообщение в Telegram отправлено.",
            "en-US-AndrewMultilingualNeural",
            1.1,
            cancel,
            Duration::from_secs(6),
            Some(warm),
            || {},
            move || {
                first_c.store(t_send.elapsed().as_millis() as i64, Ordering::Relaxed);
            },
            |pcm| {
                total_samples += pcm.len();
                true
            },
        )
        .await
        .expect("live Edge TTS handshake should succeed");
        eprintln!(
            "Edge TTS prewarmed smoke: prewarm={}ms send_to_first_audio={}ms total_after_send={}ms bytes={} samples={}",
            prewarm_ms,
            first_ms.load(Ordering::Relaxed),
            t_send.elapsed().as_millis(),
            bytes,
            total_samples
        );
        assert!(bytes > 1024, "expected non-empty MP3 audio");
        assert!(total_samples > 24_000, "expected >1s of decoded PCM");
    }

    #[tokio::test]
    #[ignore = "controlled uncached Edge TTS benchmark: cargo test edge_tts_uncached_bench -- --ignored --nocapture"]
    async fn edge_tts_uncached_bench() {
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let plain_1 = format!("Сегодня отличный день, номер проверки {ts} для голоса.");
        let temp_2 = format!("Сейчас во Вроцлаве −0,7°C, пасмурно, проверка номер {}.", ts + 1);
        let plain_3 = format!("Чемпионом мира стала Испания, тест номер {}.", ts + 2);

        let cases: &[(&str, &str, bool, &str)] = &[
            ("fresh-dmitry-plain", "ru-RU-DmitryNeural", false, &plain_1),
            ("fresh-svetlana-plain", "ru-RU-SvetlanaNeural", false, &plain_3),
            ("fresh-andrew-plain", "en-US-AndrewMultilingualNeural", false, &plain_1),
            ("fresh-andrew-temp-minus", "en-US-AndrewMultilingualNeural", false, &temp_2),
            ("fresh-dmitry-temp-minus", "ru-RU-DmitryNeural", false, &temp_2),
            ("prewarm2s-andrew-plain", "en-US-AndrewMultilingualNeural", true, &plain_3),
            ("prewarm2s-dmitry-plain", "ru-RU-DmitryNeural", true, &plain_3),
        ];

        eprintln!("EDGE_TTS_UNCACHED_BENCH (ts={ts}):");
        for (label, voice, use_prewarm_2s, phrase) in cases {
            let warm = if *use_prewarm_2s {
                match prewarm_ws(Duration::from_secs(4)).await {
                    Ok(w) => {
                        tokio::time::sleep(Duration::from_secs(2)).await;
                        Some(w)
                    }
                    Err(e) => {
                        eprintln!("  {label:24} | {voice:30} | prewarm_err={e:#}");
                        continue;
                    }
                }
            } else {
                None
            };
            let t0 = Instant::now();
            let ws_ms = Arc::new(std::sync::atomic::AtomicI64::new(-1));
            let first_ms = Arc::new(std::sync::atomic::AtomicI64::new(-1));
            let ws_c = ws_ms.clone();
            let first_c = first_ms.clone();
            let cancel = Arc::new(AtomicBool::new(false));
            let mut samples = 0usize;
            let res = stream_pcm_with_hooks(
                phrase,
                voice,
                1.1,
                cancel,
                Duration::from_secs(10),
                warm,
                move || {
                    ws_c.store(t0.elapsed().as_millis() as i64, Ordering::Relaxed);
                },
                move || {
                    first_c.store(t0.elapsed().as_millis() as i64, Ordering::Relaxed);
                },
                |pcm| {
                    samples += pcm.len();
                    true
                },
            )
            .await;
            let total_ms = t0.elapsed().as_millis();
            match res {
                Ok(bytes) => eprintln!(
                    "  {label:24} | {voice:30} | ws_ms={:4} | first_audio_ms={:4} | total_ms={:4} | bytes={:5} | samples={}",
                    ws_ms.load(Ordering::Relaxed),
                    first_ms.load(Ordering::Relaxed),
                    total_ms,
                    bytes,
                    samples
                ),
                Err(err) => eprintln!(
                    "  {label:24} | {voice:30} | ws_ms={:4} | ERR ({total_ms}ms): {err:#}",
                    ws_ms.load(Ordering::Relaxed)
                ),
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
    }
}
