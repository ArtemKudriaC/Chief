# Frozen screen inputs

These fixtures were captured on macOS with the app running from the `63ce515` baseline.

```sh
swift scripts/eval/runner.swift capture Dia > src-tauri/tests/fixtures/dia-gemini.json
swift scripts/eval/runner.swift capture Telegram > src-tauri/tests/fixtures/telegram.json
swift scripts/eval/runner.swift capture Finder > src-tauri/tests/fixtures/finder.json
```

The capture reads the focused AX window and keeps its display bounds, window bounds,
and a bounded selection of AX nodes. Node depth counts edges from the AX window.
Labels outside the public UI allowlist are dropped. AX values, personal window titles,
account-specific URLs, process identifiers, and image pixels are excluded.

The Dia snapshot captured **Search chats** as an `AXButton` at depth 10 and global
logical bounds `(208, 89, 36, 36)`. The capture did not expose a **Deepseek Session**
control. The collision replay substitutes that label on a captured browser control
in memory.
