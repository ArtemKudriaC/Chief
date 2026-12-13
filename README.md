# Chief

A fast, minimal, native desktop voice & computer-use assistant ("Siri for developers").
Rust + Tauri v2, with a frontend in plain HTML, CSS and JS (no Node, no bundler).

> **Status: Phase 1 of 4.** Working now: the glass HUD, the tray, the card protocol and the shortcuts.
> Not built yet: the brain and tools (Phase 2), the audio pipeline (Phase 3) and the keyring and docs polish (Phase 4).

## Run (macOS, Apple Silicon)

```sh
cd src-tauri
cargo run                    # HUD appears top-right, below the menu bar
CHIEF_DEMO=1 cargo run       # also plays a sample turn with all 4 card types
cargo test                   # unit tests (config, state machine, protocol, confirmations)
```

Requirements: Rust ≥ 1.80 and the Xcode command line tools. You do not need the Tauri CLI for `cargo run`.
Install it (`cargo install tauri-cli --version '^2'`, then `cargo tauri build`) only when you want a bundled `.app`.

## What Phase 1 delivers

| Area | Implementation |
|---|---|
| Glass HUD | `NSPanel` via `tauri-nspanel` 2.1. It is non-activating, never becomes the key window, floats, joins all Spaces and works as a fullscreen auxiliary. `NSVisualEffectMaterial::HudWindow` vibrancy comes from `window-vibrancy` 0.8. |
| No focus stealing | The panel can't become the key window, and `accept_first_mouse` lets buttons work on the first click. The app runs with the `Accessory` activation policy, so it has no Dock icon and doesn't appear in ⌘-Tab. |
| Auto-height | A `ResizeObserver` in `ui/app.js` calls `hud_resize`. Rust then re-pins the window to the top-right corner of the monitor's work area. |
| Cards | `list`, `detail`, `agenda` and `confirm` are typed Rust enums (`src/hud.rs`) sent as JSON on `chief:event`. They render with `textContent` only, never as HTML. |
| Confirm flow | `Confirmations` is the only resolve path. Card buttons use it now. Voice "Yes"/"Да" will call `resolve_latest` in Phase 2/3. |
| Tray | A template icon whose title shows today's spend in cents. The menu has Show/Hide HUD, Mute Mic, Show Sample Cards and Quit. |
| Shortcuts | `⌘⇧⎋` is the kill switch: it cancels everything and rejects pending confirmations. `⌘⌥⇧D` shows sample cards. Push-to-talk (`⌥Space`) is configured but not wired until Phase 3. |
| Cross-platform | `src/os/{mod,macos,windows,linux}.rs` sit behind `WindowOverlay` (plus `ScreenCapture` and `InputControl` for Phase 2). |

## Config: `~/.chief/config.toml` (optional, all keys have defaults)

```toml
[hud]
width = 400          # 380..420 pt
margin_top = 10
margin_right = 10
show_on_start = true

[shortcuts]
push_to_talk = "Alt+Space"
kill_switch  = "CommandOrControl+Shift+Escape"
debug_cards  = "CommandOrControl+Alt+Shift+D"   # "" disables

[audio]
preferred_input = "MacBook Pro Microphone"       # keeps AirPods in A2DP

[budget]
daily_cap_usd = 5.0
monthly_cap_usd = 100.0
```

## Layout

```
ui/                 index.html · style.css · app.js (served directly, frontendDist = "../ui")
src-tauri/src/
  main.rs           setup, commands, shortcuts, actions
  config.rs         ~/.chief/config.toml
  state.rs          Idle → Listening → Thinking → Acting → Speaking, cancel token, mic, spend
  hud.rs            event/card protocol, confirmations, window placement, samples
  tray.rs           menu-bar tray
  os/               WindowOverlay (+ future ScreenCapture/InputControl) per platform
```
