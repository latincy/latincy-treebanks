#!/usr/bin/env bash
# Fetch + pin the Harrington Latin dependency treebanks (CC BY-SA 4.0).
#
# Canonical AGLDT is intentionally NOT fetched: it is already in-corpus as
# UD_Latin-Perseus (see the plan's AUDIT section). Greek (grctb) is excluded —
# the converter is Latin-specific.
#
# Usage: scripts/treebanks/fetch_perseus_sources.sh [DEST]
set -euo pipefail

DEST="${1:-vendor/harrington-trees}"
REPO="https://github.com/perseids-publications/harrington-trees.git"
# Pinned commit for provenance/reproducibility (record in conversion_report.md).
PIN="bef859dc41fd5e62104a6752d979770035468fd2"

if [ -d "$DEST/.git" ]; then
  echo "[fetch] $DEST already present; fetching + checking out pin"
  git -C "$DEST" fetch --quiet origin
else
  echo "[fetch] cloning $REPO -> $DEST"
  git clone --quiet "$REPO" "$DEST"
fi
git -C "$DEST" checkout --quiet "$PIN"
echo "[fetch] pinned at $(git -C "$DEST" rev-parse HEAD)"

LATIN=$(find "$DEST" \( -path '*/lattb/*' -o -path '*/misctb/*' \) -name '*.tb.xml' | wc -l | tr -d ' ')
echo "[fetch] Latin Harrington files available: $LATIN (expected 138)"
