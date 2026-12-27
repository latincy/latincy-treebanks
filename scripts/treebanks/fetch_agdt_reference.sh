#!/usr/bin/env bash
# Fetch + pin the AGDT v2.1 Latin XML that UD_Latin-Perseus was converted from.
#
# Reference data only — never enters the corpus (UD-Perseus is already in-corpus).
# Used by scripts/validate/harrington_reference.py to score the Harrington converter
# (same source format) against processed UD-Perseus, sentence by sentence.
#
# Usage: scripts/treebanks/fetch_agdt_reference.sh [DEST]
set -euo pipefail

DEST="${1:-vendor/agdt-v2.1/latin}"
REPO="PerseusDL/treebank_data"
# Pinned commit (master, 2024-06-19) for provenance/reproducibility.
PIN="bf4334f0af5e13d16b04c1cccd6237e683ac6f5f"
FILES=(
  phi0448.phi001.perseus-lat1.tb.xml
  phi0474.phi013.perseus-lat1.tb.xml
  phi0620.phi001.perseus-lat1.tb.xml
  phi0631.phi001.perseus-lat1.tb.xml
  phi0690.phi003.perseus-lat1.tb.xml
  phi0959.phi006.perseus-lat1.tb.xml
  phi0972.phi001.perseus-lat1.xml
  phi0975.phi001.perseus-lat1.tb.xml
  phi1221.phi007.perseus-lat1.tb.xml
  phi1348.abo012.perseus-lat1.tb.xml
  phi1351.phi005.perseus-lat1.tb.xml
  tlg0031.tlg027.perseus-lat1.tb.xml
)

mkdir -p "$DEST"
for f in "${FILES[@]}"; do
  if [ ! -s "$DEST/$f" ]; then
    curl -fsSL "https://raw.githubusercontent.com/$REPO/$PIN/v2.1/Latin/texts/$f" -o "$DEST/$f.tmp"
    mv "$DEST/$f.tmp" "$DEST/$f"
  fi
done
( cd "$DEST" && shasum -a 256 "${FILES[@]}" > SHA256SUMS && echo "$PIN" > PIN )
echo "[fetch] AGDT v2.1 Latin: ${#FILES[@]} files at $PIN -> $DEST"
