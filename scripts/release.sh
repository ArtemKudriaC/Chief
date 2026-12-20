#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
app="${CHIEF_APP:-/Applications/Chief.app}"
target="${CARGO_TARGET_DIR:-src-tauri/target}"
identity="${CHIEF_SIGN_IDENTITY:-Developer ID Application: Artem Kudria (NTD4L9VHS7)}"
notary_profile="${CHIEF_NOTARY_PROFILE:-cue-notary}"

share=0
for arg in "$@"; do
  case "$arg" in
    --share) share=1 ;;
    *) echo "Usage: scripts/release.sh [--share]" >&2; exit 2 ;;
  esac
done

if [ "$share" = 1 ] && ! xcrun notarytool history --keychain-profile "$notary_profile" >/dev/null 2>&1; then
  echo "Notary profile '$notary_profile' is missing or invalid. Create it with: xcrun notarytool store-credentials $notary_profile. Nothing was built." >&2
  exit 1
fi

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

if [ "$share" = 1 ]; then
  version="$(sed -n 's/^version *= *"\(.*\)"/\1/p' src-tauri/Cargo.toml | head -1)"
  zip="$target/release/Chief-$version-macos-$(uname -m).zip"
  rm -f "$zip"
  ditto -c -k --sequesterRsrc --keepParent "$app" "$zip"
  xcrun notarytool submit "$zip" --keychain-profile "$notary_profile" --wait
  xcrun stapler staple "$app"
  rm -f "$zip"
  ditto -c -k --sequesterRsrc --keepParent "$app" "$zip"
  spctl -a -t exec "$app"
  echo "Notarized and zipped: $zip"
fi
