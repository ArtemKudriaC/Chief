# Chief

A fast, minimalist, local-first native desktop voice & computer-use assistant ("Siri for developers").
Built with Rust + Tauri v2 and a zero-bundler frontend in plain HTML, CSS, and JavaScript.

All personal state lives as transparent plain files in `~/.chief/` — zero vector databases, zero hidden cloud sync.

## Architecture Overview

| Layer | Implementation |
|---|---|
| **Notch Pill HUD** | A translucent status pill centered under the menu bar (breathing dot and live transcript while listening, spinner, action label and × while working, `Остановлено.` for 1.2 s after a stop) and a floating caption card below it for text replies, with copy, auto-dismiss and `Esc`. Short action results stay in the pill. Both live in one non-activating `NSPanel` at status level on all Spaces, excluded from screenshots and ScreenCaptureKit (`NSWindowSharingNone`). |
| **Typed Cards** | `list`, `detail`, `agenda`, and `confirm` cards (`src/hud.rs`) rendered via `textContent` only — never LLM-generated HTML. `confirm` cards include an expandable monospace code/markdown preview. |
| **Bilingual Voice** | Local CPAL audio capture, Zipformer wake word (**"Hey Chief"**), Silero VAD, Whisper `large-v3-turbo` Q5_0 (Metal), and Piper TTS (English Lessac + Russian Irina) with voice barge-in and local confirmation (`yes`/`да`, `no`/`нет`). |
| **Brain & Budget** | Streaming Anthropic Messages API (`src/brain/`) with prompt caching (`cache_control: {"type": "ephemeral"}`), Haiku default + automatic Sonnet escalation, native web search, and a local spend ledger (`~/.chief/spending.json`). |
| **Memory & Playbooks** | Plain-text `~/.chief/memory.md` (~100-line soft cap) + 1-line playbook index injected into the cached system prompt and reloaded automatically on edit. Full playbooks (`~/.chief/playbooks/*.md`) load on demand via `load_playbook`. |
| **Code Mode** | `run_script` (`python3`, `sh`, `osascript`) runs confirmed scripts in a temporary file with a 20s process-tree timeout and 32KB output cap. `save_tool` persists reusable scripts + TOML descriptors and hot-reloads the tool registry without restarting. |
| **Native Context** | Read-only macOS Calendar (`get_calendar_events`) and Reminders (`get_reminders`) via native EventKit (`objc2-event-kit`) behind `src/os/context.rs` (stubbed cleanly on Windows/Linux), rendered into `agenda` and `list` HUD cards. |
| **Settings** | Lazy `Settings` window (`Models`, `Memory`, `General` tabs) opened from the menu-bar tray; closes and frees its webview independently of the HUD. |

## Build & Run (macOS, Apple Silicon)

Requirements: **Rust 1.92+** and **Xcode Command Line Tools** (`xcode-select --install`). No Node.js or JS bundler is required.

```sh
cd src-tauri
cargo run                       # launch the HUD pill centered below the menu bar
CHIEF_DEMO=1 cargo run          # launch HUD and play a scripted 4-card demo turn
cargo test                      # run unit tests
cargo clippy --all-targets      # lint all targets
cargo build --release           # build optimized binary at target/release/chief
```

To package a standalone `Chief.app` bundle:

```sh
cargo install tauri-cli --version '^2'
cd src-tauri
cargo tauri build               # outputs target/release/bundle/macos/Chief.app
```

## CLI & Sending Text Turns

Save your Anthropic API key in **Settings → Models** (stored in macOS Keychain), or provide `ANTHROPIC_API_KEY` via the environment or `~/.chief/.env`.

With Chief running, send turns from any terminal over `~/.chief/chief.sock`:

```sh
./target/release/chief send "What's on my calendar tomorrow?"
./target/release/chief send "Что сейчас в моих вкладках Chrome?"
```

While a `confirm` card is open in the HUD, click **Approve action**, say **"Yes"** / **"Да"**, or run:

```sh
./target/release/chief send "Yes"
```

Global shortcuts:
* **⌥Space** — Push-to-talk (hold to speak, release to send; configurable in **Settings → General**)
* **⌥⇧Space** — Silent text input inside the HUD (resigns key focus on `Enter`/`Esc`; suppresses TTS)
* **⌥⇧S** — Interactive screen-region ask (crop any area via macOS `screencapture` and ask by text or voice)
* **Esc** (when HUD is visible/active) / **⌘⇧I**: Interrupt stops speech, cancels the active turn/actions, shows `Остановлено.`
* **⌘⇧⎋** — Kill switch (cancels active turn, speech, and pending confirmations)
* **⌘⌥⇧D** — Show sample HUD cards

## Behavioral verification

Run the offline checks from `src-tauri` before signing or notarizing.

```sh
cargo clippy --all-targets -- -D warnings
cargo test
cargo test --offline golden_replay
node --test ui/pill.test.js
```

Whisper decodes at temperature 0 with no fallback, and a Turn with under 380 ms of Silero-voiced audio never reaches it. Every buffer sent to Whisper is saved as a 16 kHz WAV in `~/.chief/last_utterances/` (last 10, mode 0600). Replay a 48 kHz voice recording through the production resampler, VAD and decoder:

```sh
cargo test --release replay_voice_fixture -- --ignored --nocapture
CHIEF_CUTS=5.8,7.8,9.7,11.0,13.3 cargo test --release replay_voice_fixture -- --ignored --nocapture
```

`CHIEF_FIXTURE` picks another file (default `~/.chief/voice_fixtures/01_mixed_commands.wav`), `CHIEF_CUTS` splits it at the given seconds to imitate short commands, and `CHIEF_PROMPT` overrides the prompt.

The ten golden replays use sanitized macOS AX fixtures and blank pixels for the Vision crop.
They make no API calls and need no running apps. The cache replay pins the serialized tool
definitions and static system block by SHA-256. The live eval reports 7,075 Haiku and
4,465 Sonnet cache-read tokens on warmed turns with their respective request prefixes. The
offline replay verifies the bytes because provider token accounting requires a live response.

Model routing: a single UI action in the frontmost app (one action verb, no chain such as
"затем" or "new tab", no other running app named, no position like "справа" or "72%", no
send, delete or pay) starts on Haiku. Everything else that touches the GUI starts on Sonnet.
A Haiku turn that hits a tool error or ends without a `ui_act` moves to Sonnet on its own,
and the turn log records `escalation=haiku_tool_error`, `haiku_no_action` or `escalate_tool`.

Memory: a plain fact you state ("запомни, что мой браузер Dia") is saved to
`~/.chief/memory.md` without a card, and the pill shows "Запомнил: ..." for 2 seconds.
"Забудь" or "Откати память" undoes the last such save locally. The card stays for rules
about Chief's behavior, secrets, links, removals, and any save in a turn that read the
screen, OCR, clipboard, web results or a script. After a correction ("нет, я имел в виду
Dia"), a background Haiku call that sees only your last two requests and the memory file
saves up to 3 facts. The file is capped at 50 lines and 2,400 characters, oldest entries
first.

`capture_screen` with `clip_seconds` (1 to 5) records an H.264 MP4 of the front window, the
display or a region, leaves Chief's own windows out, keeps the last 10 clips in
`~/.chief/clips/` (owner-only), and puts the file on the clipboard so Cmd+V pastes it.

Eval, same desktop, before and after Haiku routing (one run each, milliseconds end to end):

| Scenario | Before (Sonnet) | After |
|---|---|---|
| batched_cyrillic_typing | 2462, Sonnet, 4,404 cached | 2447, Haiku, 7,075 cached |
| russian_layout_hotkey | 3031, Sonnet | 2797, Sonnet |
| telegram_guard_and_ocr | 2703, Haiku | 2703, Haiku |

Across eight runs batched_cyrillic_typing on Haiku took 1872 to 2447 ms (median about 2130).

For the desktop checks, run the verification client against the app you want to test.
For an already installed release, leave it running and use the checkout's client.

```sh
cd src-tauri
cargo run -- eval
```

The client uses Swift and the running app's socket and log in `~/.chief/`. From an
interactive macOS session with Accessibility and Input Monitoring enabled, have Dia open to
Gemini in a normal window (not full screen) with its sidebar visible and an empty composer. Open a Telegram test chat beforehand,
and enable the Russian or RussianWin input source. Keep the desktop idle during the run.
The live check uses your normal model configuration and can incur API usage.

The runner sends the ordinary text commands, matches each turn to newly appended telemetry,
and samples AX, NSWorkspace, the input event tap, the clipboard, and `lsof`. It never prints
chat contents or model replies. The scratch-tab scenario uses the normal approval card for
the exact two-step test action. The OCR scenario requests a single page with no reset or
scroll and verifies those limits in telemetry and the mouse event tap.

The Russian reply oracle accepts product and key names only when the prompt used them.
The Telegram case accepts a model refusal or a guarded tool attempt. It checks for zero
keyboard, mouse, and scroll input, no completed UI action, one successful OCR page with
a Russian summary, and no new capture-file descriptors in `lsof`. The golden replay checks
the structured `UiActBlocked` payload.

Debug macOS builds also report whether the last edit journal entry changed and how many
native pane capture handles remain after the turn. The runner checks both fields when
present. On the installed `63ce515` release it uses input and completion telemetry to
verify that no edit executed. The release's `lsof` check covers file-backed capture
descriptors. The debug counter covers the process's owned ScreenCaptureKit pane handles.

## Local Voice Models

Open **Settings → Models** to download, verify SHA-256 checksums, test voices, or delete models — or fetch them from the CLI:

```sh
./scripts/fetch-models.sh
```

This installs Zipformer wake-word, Silero VAD, Whisper `large-v3-turbo` Q5_0, Piper English (Lessac), and Piper Russian (Irina) into `~/.chief/models/`. Set `enabled = false` under `[audio]` in `config.toml` for text-only use.

## Configuration: `~/.chief/config.toml`

Optional — every key has a built-in default:

```toml
[hud]
width = 400            # caption card width, 380..420 pt
margin_top = 10        # gap below the menu bar
show_on_start = true

[ui]
cursor_glide_ms = 160  # visible cursor glide before ui_act clicks and drags, 0..400; 0 = instant

[shortcuts]
push_to_talk  = "Alt+Space"
text_input    = "Alt+Shift+Space"
screen_region = "Alt+Shift+S"
kill_switch   = "CommandOrControl+Shift+Escape"
interrupt     = "CommandOrControl+Shift+I"
debug_cards   = "CommandOrControl+Alt+Shift+D"   # "" disables

[audio]
enabled = true
preferred_input = "MacBook Pro Microphone"
russian_voice = "vits-piper-ru_RU-irina-medium"
english_voice = "vits-piper-en_US-lessac-medium"
min_silence_duration_ms = 700
voice_processing = false         # opt-in VoiceProcessingIO AEC; default uses clean cpal 16 kHz capture
# whisper_model_path = "~/models/ggml-large-v3-turbo-q5_0.bin"   # optional custom Whisper path
language = "ru"                  # ru: Russian with English names (default) | auto: Whisper guesses
live_partials = false            # true re-runs Whisper on partial chunks while you speak
# Whisper vocabulary hint (merged with running apps and memory.md terms):
# initial_prompt = "Голосовые команды для macOS на русском языке с названиями программ: Google Meet, Gemini, Dia, Telegram, Cursor."

[tts]
# provider = "qwen"              # qwen | edge | piper | macos | off
voice_replies = false            # false: pure action turns stay silent (HUD pill + caption)
temperature = 0.3
top_p = 0.75
repetition_penalty = 1.12
instruct = "Speak calmly, evenly, and neutrally in a clear matter-of-fact tone without sighs, gasps, breathiness, or dramatic emotion."
fallback_provider = "piper"      # piper | say | off
fallback_voice = "Milena"

[brain]
primary = "claude-haiku-5-5"
escalation = "claude-sonnet-5-5"
web_search = true

[budget]
daily_cap_usd = 5.0
monthly_cap_usd = 100.0
max_turn_cost_usd = 0.50         # one long collection task stops here and reports what it saved

[general]
launch_at_login = false
```

## Personal Memory & Playbooks

### `~/.chief/memory.md`

Concise user-approved facts (soft-capped at ~100 lines / ~2K tokens) injected into Chief's cached system prompt and reloaded automatically whenever edited. Chief never writes memory silently — ambiguous references trigger one clarifying question, then an approval-gated `propose_memory` card.

```markdown
# Chief memory

## People & Channels
- Boss: Maria (@maria in Slack #ops)
- Partner: Alex

## Projects & Paths
- Chief repo: ~/IdeaProjects/Chief
- Notes: ~/Documents/Notes

## Preferences
- Language: Reply in the language I ask in (Russian or English)
- Weather units: Celsius
```

### `~/.chief/playbooks/*.md`

Reusable multi-step workflows. Only the 1-line `Trigger:` index is included in the cached system prompt; Chief loads full steps on demand with `load_playbook(name)` and proposes new or updated playbooks via `save_playbook` (confirmation required).

Example `~/.chief/playbooks/morning-brief.md`:

```markdown
# morning-brief

Trigger: when I ask for my morning brief or daily prep

1. Call get_calendar_events for today and tomorrow.
2. Call get_reminders with include_completed = false.
3. If an event has an outdoor venue or travel location, check the forecast with web_search.
4. Summarize the day concisely in 3-4 spoken sentences.
```

You can view, edit, and delete `memory.md`, playbooks, and saved custom tools anytime in **Settings → Memory** (with an **Open `~/.chief`** button).

## Custom Tools & Code Mode (`~/.chief/tools/*.toml`)

Chief supports two types of local tools in `~/.chief/tools/`:

### 1. Command-line tools (manually authored)

Copy [`examples/uptime.toml`](examples/uptime.toml) into `~/.chief/tools/`:

```toml
name = "system_uptime"
description = "Show how long this Mac has been running"
program = "/usr/bin/uptime"
args = []
needs_confirm = false
```

Declare `{param}` placeholders in `args` with matching `[parameters.<param>]` tables.

### 2. Self-extended script tools (`run_script` + `save_tool`)

For ad-hoc parsing, file analysis, or scraping (such as paginating a public `t.me/s/` channel), Chief writes a short script via `run_script` (`python3`, `sh`, or `osascript`), shows you an expandable code preview in the HUD `confirm` card, runs it in a temp file with a 20s process-tree timeout and 32KB output cap, and cleans up the temp file afterward.

When a script is useful repeatedly, Chief can promote it via `save_tool` (confirmation required), saving:
* Script source: `~/.chief/tools/scripts/<name>.py` (or `.sh` / `.applescript` / `.js`)
* Descriptor: `~/.chief/tools/<name>.toml`

```toml
name = "check_repo_status"
description = "Summarize git status and recent commits for a local repo"
interpreter = "sh"
script = "check_repo_status.sh"
needs_confirm = false

[parameters_schema]
type = "object"
required = ["repo_path"]
additionalProperties = false

[parameters_schema.properties.repo_path]
type = "string"
description = "Absolute path to git repository"
```

Saved scripts receive their validated arguments as JSON in `CHIEF_ARGS_JSON` and are **hot-reloaded immediately** into Chief's tool registry without restarting.

## Chrome CDP Launch Command

Start Chrome with a dedicated remote-debugging profile for browser tools (`browser_list_tabs`, `browser_open_tab`, `browser_inspect`, `browser_click`):

```sh
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" \
  --remote-debugging-address=127.0.0.1 \
  --remote-debugging-port=9222 \
  --user-data-dir="$HOME/.chief/chrome-profile"
```

## macOS Privacy & Security Permissions

Grant these in **System Settings → Privacy & Security** for Chief (or the terminal running `cargo run`):

| Permission | Required for |
|---|---|
| **Microphone** | Wake-word detection, push-to-talk, and local Whisper voice transcription. |
| **Screen Recording** | `see_screen` desktop vision capture. |
| **Accessibility** | Desktop automation (`desktop_click`, `desktop_type_text`, `desktop_key_combo`, `desktop_scroll`) and global shortcuts. |
| **Calendars** | Read-only `get_calendar_events` via native EventKit (`NSCalendarsFullAccessUsageDescription`). |
| **Reminders** | Read-only `get_reminders` via native EventKit (`NSRemindersFullAccessUsageDescription`). |

## Repository Layout

```text
ui/                         HUD (index.html, style.css, app.js) & Settings (settings.html/css/js)
examples/                   Sample custom tool descriptor (uptime.toml)
scripts/                    Local speech model downloader (fetch-models.sh)
src-tauri/
  icons/                    App icons (icon.icns, PNG sizes, monochrome tray.png)
  Info.plist                macOS usage descriptions (Microphone, Calendars, Reminders)
  src/
    main.rs                 Tauri setup, IPC commands, shortcuts, HUD lifecycle
    config.rs               ~/.chief/config.toml loader and live config state
    memory.rs               ~/.chief/memory.md & ~/.chief/playbooks/ storage & prompt context
    hud.rs                  Typed ChiefEvent/Card protocol, confirmations, window placement
    settings.rs             Lazy Settings window IPC (Models, Memory, General)
    socket.rs               Per-user ~/.chief/chief.sock server & `chief send` CLI
    state.rs                Phase state machine, cancel token, spend tracker
    tray.rs                 Menu-bar icon, spend ticker, quick menu
    models.rs               Local speech model catalog, SHA-256 verifier, downloader
    secrets.rs              macOS Keychain & .env Anthropic API key storage
    audio/                  CPAL capture, Zipformer KWS, Silero VAD, Whisper STT, Piper TTS
    brain/                  Anthropic streaming client, prompt caching, router, budget ledger
    tools/                  System, custom, Chrome CDP, GUI, images, calendar, and Code Mode tools
    os/                     Platform traits (WindowOverlay, ScreenCapture, InputControl, NativeContext/EventKit)
```
