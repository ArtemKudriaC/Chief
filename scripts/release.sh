#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
app="${CHIEF_APP:-/Applications/Chief.app}"
target="${CARGO_TARGET_DIR:-src-tauri/target}"
identity="${CHIEF_SIGN_IDENTITY:-Developer ID Application: Artem Kudria (NTD4L9VHS7)}"

cargo build --manifest-path src-tauri/Cargo.toml --release
probe="$(mktemp "$app/Contents/MacOS/.release-probe.XXXXXX" 2>/dev/null)" || {
  echo "Cannot write to $app. Allow this terminal app under System Settings > Privacy & Security > App Management. Chief was left running." >&2
  exit 1
}
rm -f "$probe"
pkill -x chief || true
cp "$target/release/chief" "$app/Contents/MacOS/chief"
cp src-tauri/icons/icon.icns "$app/Contents/Resources/icon.icns"
xattr -cr "$app"
codesign --force --deep --options runtime --timestamp \
  --entitlements src-tauri/entitlements.plist --sign "$identity" "$app"
codesign --verify --strict "$app"
open "$app"
echo "Installed $(git rev-parse --short HEAD) to $app"
