#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
app="${CHIEF_APP:-/Applications/Chief.app}"
target="${CARGO_TARGET_DIR:-src-tauri/target}"
identity="${CHIEF_SIGN_IDENTITY:-Developer ID Application: Artem Kudria (NTD4L9VHS7)}"

cargo build --manifest-path src-tauri/Cargo.toml --release
pkill -x chief || true
cp "$target/release/chief" "$app/Contents/MacOS/chief"
cp src-tauri/icons/icon.icns "$app/Contents/Resources/icon.icns"
xattr -cr "$app"
codesign --force --deep --options runtime --timestamp \
  --entitlements src-tauri/entitlements.plist --sign "$identity" "$app"
codesign --verify --strict "$app"
open "$app"
echo "Installed $(git rev-parse --short HEAD) to $app"
