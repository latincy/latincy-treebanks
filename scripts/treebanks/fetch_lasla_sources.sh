#!/usr/bin/env bash
# Fetch + pin the LASLA CoNLL-U-P treebank (CIRCSE/LASLA, v1.0.1).
#
# LASLA is not a Universal Dependencies GitHub repo, so it isn't covered by
# project.yml's UD `assets:` block. This mirrors that pattern for LASLA: a
# sparse, depth-1 clone of just the `conllup/` directory, pinned to a tag for
# provenance/reproducibility (record in the processing report).
#
# Usage: scripts/treebanks/fetch_lasla_sources.sh [DEST]

set -euo pipefail
export GIT_ADVICE=0
export GIT_PAGER=cat

DEST="${1:-assets/raw/LASLA}"
REPO="https://github.com/CIRCSE/LASLA.git"
TAG="v1.0.1"
# Pinned commit for provenance (resolved from the tag above).
PIN="d54a3044dabd9367bad38f0b76f8a95269e6da32"

VENDOR_CLONE="vendor/lasla-source"

if [ -d "$VENDOR_CLONE/.git" ]; then
  echo "[fetch] $VENDOR_CLONE already present; fetching + checking out pin"
  git -C "$VENDOR_CLONE" fetch --quiet --depth 1 origin "$PIN"
  git -C "$VENDOR_CLONE" checkout --quiet "$PIN"
else
  echo "[fetch] cloning $REPO ($TAG) -> $VENDOR_CLONE"
  git clone --quiet --depth 1 --branch "$TAG" --filter=blob:none --sparse "$REPO" "$VENDOR_CLONE"
  git -C "$VENDOR_CLONE" sparse-checkout set conllup
fi

RESOLVED="$(git -C "$VENDOR_CLONE" rev-parse HEAD)"
if [ "$RESOLVED" != "$PIN" ]; then
  echo "[fetch] WARNING: resolved commit $RESOLVED does not match pinned $PIN" >&2
fi

mkdir -p "$DEST"
cp "$VENDOR_CLONE"/conllup/*.conllup "$DEST"/

COUNT=$(find "$DEST" -maxdepth 1 -name '*.conllup' | wc -l | tr -d ' ')
echo "[fetch] LASLA conllup files available: $COUNT (expected 242)"
echo "[fetch] pinned at $RESOLVED"
