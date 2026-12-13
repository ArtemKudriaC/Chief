# Chief

A fast, minimal, native desktop voice & computer-use assistant ("Siri for developers").
Rust + Tauri v2, with a frontend in plain HTML, CSS and JS (no Node, no bundler).

> **Phase 4 of 5.** Chief supports voice and text turns, local tools, native web search, and an on-demand Settings window.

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
| Confirm flow | HUD buttons and standalone English or Russian CLI replies resolve the same pending confirmation. Voice replies also resolve the pending confirmation locally. |
| Tray | A template icon whose title shows today's spend in cents. The menu has Show/Hide HUD, Mute Mic, Show Sample Cards and Quit. |
| Shortcuts | `⌘⇧⎋` is the kill switch: it cancels everything and rejects pending confirmations. `⌘⌥⇧D` shows sample cards. Push-to-talk (`⌥Space`) is holds the microphone open while pressed. |
| Cross-platform | `src/os/{mod,macos,windows,linux}.rs` sit behind `WindowOverlay` (plus `ScreenCapture` and `InputControl` for Phase 2). |

## Send a text turn

Save an Anthropic API key in **Settings → Models**. The app also accepts `ANTHROPIC_API_KEY` from its environment or `~/.chief/.env`. Start `cargo run` from `src-tauri`, then use a second terminal in that directory.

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

## Voice on macOS

Download the speech models in **Settings → Models** or run `scripts/fetch-models.sh` from the repository root. The script installs and verifies the English Zipformer wake model, Silero VAD, Whisper large-v3-turbo Q5_0, English Lessac, and Russian Irina in `~/.chief/models/`.

Start Chief and grant it Microphone access in macOS Privacy & Security. Say **Hey Chief** and speak in Russian, English, or both. Whisper detects the language on-device. Chief sends the resulting transcript to Claude and reads each reply sentence with the Russian voice if it contains Cyrillic, or the English voice otherwise.

Use the wake word again to interrupt a reply. Say an approval or rejection while the confirmation card is open. English accepts **yes**, **confirm**, **go ahead**, **no**, **cancel**, and **stop**. Russian accepts **да**, **давай**, **подтверждаю**, **нет**, **отмена**, and **стой**. The first matching reply resolves the pending card locally.

Chief prefers the configured wired microphone and otherwise uses a built-in macOS microphone. AirPods can remain the playback device. Mute closes the input stream. Set `enabled = false` under `[audio]` for text-only use.

To run the local model smoke test after downloading the files, run the following from `src-tauri`.

```sh
cargo test downloaded_models_recognize_wake_and_transcribe_two_languages -- --ignored --nocapture
```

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
enabled = true
preferred_input = "MacBook Pro Microphone"
russian_voice = "vits-piper-ru_RU-irina-medium"
english_voice = "vits-piper-en_US-lessac-medium"
# Optional. Whisper also has a built-in bilingual developer vocabulary prompt.
# initial_prompt = "Русский и English. Terminal, Git, Cargo, Rust, Tauri, API."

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
  audio/            CPAL capture, wake detection, Whisper, and Piper playback
  models.rs         local model paths and defaults
  socket.rs         per-user Unix socket and chief send
  brain/            Anthropic stream, turn router, and spending ledger
  tools/            system, custom, Chrome, and desktop tools
  tray.rs           menu-bar tray
  os/               WindowOverlay (+ future ScreenCapture/InputControl) per platform
```

## Settings

Open **Settings...** from the tray. **Models** controls the primary and escalation models, macOS Keychain credentials, spending caps, native web search, and local speech models. **Download** verifies the published checksum and activates the local model. Use **Test voice** to hear a sample. Use **Delete model** to remove its files.

**General** configures the hold-to-talk shortcut and Launch at Login. Hold **Option+Space** to record and release to send. **⌘⇧⎋** stops the current turn. On macOS, the Settings window closes and releases its webview independently of the HUD.

Native web search handles current lookups through Anthropic. Chief also accepts a batch of up to twelve local image paths for visual comparisons. Images are encoded in memory at up to 512 × 512 pixels.

macOS permissions depend on the features you use. Enable **Microphone** for audio, **Screen Recording** for desktop images, and **Accessibility** for desktop input.
