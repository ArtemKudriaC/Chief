# Chief

A fast, minimal, native desktop voice & computer-use assistant ("Siri for developers").
Rust + Tauri v2, with a frontend in plain HTML, CSS and JS (no Node, no bundler).

> **Phase 2 of 4.** Chief runs text turns through Anthropic and local tools. Audio and wake word support begin in Phase 3.

## Run (macOS, Apple Silicon)

```sh
cd src-tauri
cargo run                    # HUD appears top-right, below the menu bar
CHIEF_DEMO=1 cargo run       # also plays a sample turn with all 4 card types
cargo test                   # unit tests (config, state machine, protocol, confirmations)
```

Requirements are Rust 1.92 or newer and the Xcode command line tools. You do not need the Tauri CLI for `cargo run`.
Install it (`cargo install tauri-cli --version '^2'`, then `cargo tauri build`) only when you want a bundled `.app`.

## What Phase 1 delivers

| Area | Implementation |
|---|---|
| Glass HUD | `NSPanel` via `tauri-nspanel` 2.1. It is non-activating, never becomes the key window, floats, joins all Spaces and works as a fullscreen auxiliary. `NSVisualEffectMaterial::HudWindow` vibrancy comes from `window-vibrancy` 0.8. |
| No focus stealing | The panel can't become the key window, and `accept_first_mouse` lets buttons work on the first click. The app runs with the `Accessory` activation policy, so it has no Dock icon and doesn't appear in ⌘-Tab. |
| Auto-height | A `ResizeObserver` in `ui/app.js` calls `hud_resize`. Rust then re-pins the window to the top-right corner of the monitor's work area. |
| Cards | `list`, `detail`, `agenda` and `confirm` are typed Rust enums (`src/hud.rs`) sent as JSON on `chief:event`. They render with `textContent` only, never as HTML. |
| Confirm flow | HUD buttons and standalone English or Russian CLI replies resolve the same pending confirmation. Phase 3 will send final voice transcripts through that path. |
| Tray | A template icon whose title shows today's spend in cents. The menu has Show/Hide HUD, Mute Mic, Show Sample Cards and Quit. |
| Shortcuts | `⌘⇧⎋` is the kill switch: it cancels everything and rejects pending confirmations. `⌘⌥⇧D` shows sample cards. Push-to-talk (`⌥Space`) is configured but not wired until Phase 3. |
| Cross-platform | `src/os/{mod,macos,windows,linux}.rs` sit behind `WindowOverlay` (plus `ScreenCapture` and `InputControl` for Phase 2). |

## Send a text turn

Set `ANTHROPIC_API_KEY` in the environment that starts Chief or in `~/.chief/.env`. Start `cargo run` from `src-tauri`, then use a second terminal in that directory.

```sh
target/debug/chief send "Что сейчас в моих вкладках Chrome?"
```

The CLI uses the current user's Unix socket at `~/.chief/chief.sock`. Chief streams the reply into the HUD and prints the completed text in the CLI. Approve an action in the HUD or send `chief send "Yes"` / `chief send "Да"` from another terminal while the confirmation is pending. The Stop button and kill shortcut cancel the active turn and pending confirmation.

Chief starts with Haiku 5.5 and uses Sonnet 5.5 at low effort when the turn calls for escalation. The spending ledger in `~/.chief/spending.json` includes token and prompt-cache usage. Chief reserves the estimated request cost before streaming and retains that estimate if a stream ends before Anthropic reports complete usage.

### Local tools

Chief can open apps and links, use the clipboard, and run explicitly configured commands. Copy [the uptime example](examples/uptime.toml) to `~/.chief/tools/` and restart Chief to register it. Use an absolute executable and an array of arguments. A declared `{parameter}` fills one argument. Set `needs_confirm = false` for tools you have verified are read-only.

### Chrome and the desktop

Start Chrome with a dedicated debugging profile. Use that profile for any sites Chief should work with.

```sh
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" \
  --remote-debugging-address=127.0.0.1 \
  --remote-debugging-port=9222 \
  --user-data-dir="$HOME/.chief/chrome-profile"
```

The Chrome tools list and open tabs, read visible page text, and click a confirmed control. Screen questions use Screen Recording access. Desktop actions also use Accessibility access. When you move the pointer more than 20 points from where Chief expects it, Chief ends desktop control for that turn.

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
  socket.rs         per-user Unix socket and chief send
  brain/            Anthropic stream, turn router, and spending ledger
  tools/            system, custom, Chrome, and desktop tools
  tray.rs           menu-bar tray
  os/               WindowOverlay (+ future ScreenCapture/InputControl) per platform
```

## Phase 4 roadmap

### Models Manager and Settings

- Open **Settings…** from the tray in a separate, focusable Tauri window. Create it on demand and destroy it on close. The voice HUD keeps its non-activating NSPanel behavior.
- Use plain `ui/settings.html`, `ui/settings.js`, and CSS. In **Settings → Models**, show the active primary and escalation models. Offer Haiku 5.5, Sonnet 5.5, and Opus 5.5, Keychain API key status and input, and daily and monthly budget caps.
- Replace the manual download flow with a native model manager in `src-tauri/src/models.rs`. Its curated catalog covers STT, wake word and VAD, and TTS. Each entry has an ID, role, display name, source URL, file size, SHA-256, and estimated RAM. Show **Active**, **Downloaded**, or **Not installed**.
- **Download** streams with `reqwest` into `~/.chief/models/<id>.part`, reports bytes and percent via `chief:model-progress`, and supports cancellation. Before activation, verify SHA-256, extract archives when needed, atomically install the verified files, update `config.toml`, and hot-reload the corresponding Whisper or sherpa-onnx engine without restarting Chief.
- **Use** switches to an installed model and reloads the audio engine. **Delete** removes local model files and frees disk space.
