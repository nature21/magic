#!/usr/bin/env bash
# Download the assets of the authors (Google Drive link of the README) into <target>/assets.
set -euo pipefail
target="${1:?usage: fetch_assets.sh <target folder>}"
id=1d2Xd5Jtr8LFy-yXqjzEMV_IMTNtyjb2T
sha=1dfcf8033813070df5fb8a14896ba3085921815ae37739cc3b6741816930094b
mkdir -p "$target"
curl -fL --retry 5 -o "$target/assets.zip" \
  "https://drive.usercontent.google.com/download?id=${id}&export=download&confirm=t"
echo "${sha}  ${target}/assets.zip" | sha256sum -c -
unzip -q -o "$target/assets.zip" -d "$target"
ls "$target/assets"
