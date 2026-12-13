#!/usr/bin/env bash
set -euo pipefail

models="${CHIEF_HOME:-$HOME/.chief}/models"
mkdir -p "$models"
work=$(mktemp -d "$models/.download.XXXXXX")
trap 'rm -rf -- "$work"' EXIT

verify() {
  local file=$1 digest=$2 actual
  if command -v shasum >/dev/null 2>&1; then
    actual=$(shasum -a 256 < "$file")
  else
    actual=$(sha256sum < "$file")
  fi
  [[ ${actual%% *} == "$digest" ]]
}

download() {
  local url=$1 file=$2 digest=$3
  curl --fail --location --retry 3 --output "$file" "$url"
  if ! verify "$file" "$digest"; then
    printf 'SHA-256 mismatch for %s\n' "$url" >&2
    return 1
  fi
}

file_model() {
  local name=$1 url=$2 digest=$3
  if [[ -f "$models/$name" ]] && verify "$models/$name" "$digest"; then
    return
  fi
  download "$url" "$work/$name.part" "$digest"
  mv -f -- "$work/$name.part" "$models/$name"
}

archive_model() {
  local name=$1 url=$2 digest=$3
  if [[ -f "$models/$name/.chief-archive-sha256" ]] &&
    [[ $(cat "$models/$name/.chief-archive-sha256") == "$digest" ]]; then
    return
  fi
  if [[ -e "$models/$name" || -L "$models/$name" ]]; then
    printf 'Move the existing %s directory aside before installing the verified archive.\n' "$models/$name" >&2
    return 1
  fi
  download "$url" "$work/$name.tar.bz2.part" "$digest"
  tar -xjf "$work/$name.tar.bz2.part" -C "$work"
  printf '%s\n' "$digest" > "$work/$name/.chief-archive-sha256"
  # Target the parent so an overlapping installation cannot nest directories.
  if ! mv -- "$work/$name" "$models/"; then
    [[ -f "$models/$name/.chief-archive-sha256" ]] &&
      [[ $(cat "$models/$name/.chief-archive-sha256") == "$digest" ]]
  fi
}

sherpa=https://github.com/k2-fsa/sherpa-onnx/releases/download
kws=sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01
ru=vits-piper-ru_RU-irina-medium
en=vits-piper-en_US-lessac-medium

archive_model "$kws" "$sherpa/kws-models/$kws.tar.bz2" f170013b4716e41b62b9bfd809687c207cef798ef9bc6534d524e17af9b6561a
file_model silero_vad.onnx "$sherpa/asr-models/silero_vad.onnx" 9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6
archive_model "$ru" "$sherpa/tts-models/$ru.tar.bz2" 1fc0f54e5e084fe287c07909f2f6e0ba6d857864cf800e3ab80286a4e8233008
archive_model "$en" "$sherpa/tts-models/$en.tar.bz2" 9e3febfacf0abf4270172d2958bcec246032b7e88efc2720840cc80c93de334e
file_model ggml-large-v3-turbo-q5_0.bin \
  'https://huggingface.co/ggerganov/whisper.cpp/resolve/98aa99a0a9db05ae2342309f5096248665f7cba3/ggml-large-v3-turbo-q5_0.bin?download=true' \
  394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2

printf 'Chief models are installed in %s\n' "$models"
