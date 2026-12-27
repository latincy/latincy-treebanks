#!/usr/bin/env bash
# Fetch + convert the Harrington train treebank (source -> assets/raw/harrington).
#
# Processing is NOT done here: `process_treebank.py --treebank harrington|all`
# harmonizes it and then runs the Harrington finalize step (leakage/redundancy
# filter + LASLA gold-morph synthesis, in place), so the released file can only
# come from one path. Until release 0.4 this script also filtered + synthesized,
# and `process-all --force` then overwrote that work (3.10.10-3.10.13 shipped an
# unfiltered Harrington: 370 dev/test sentences leaked).
#
# Idempotent; safe to re-run. Network only on the first fetch.
# Usage: scripts/build_harrington.sh [--process]
#   --process   also run process_treebank.py --treebank harrington --force
#               (needs every other treebank already processed)
set -euo pipefail
cd "$(dirname "$0")/.."

PY=".venv/bin/python"
VENDOR="vendor/harrington-trees"
RAW="assets/raw/harrington"

echo "[1/2] fetch + pin Harrington source"
scripts/treebanks/fetch_perseus_sources.sh "$VENDOR"

echo "[2/2] convert Perseus XML -> UD CoNLL-U (108 Latin files listed in src/config.json)"
"$PY" scripts/convert_perseus_xml.py --source "$VENDOR" --output-dir "$RAW"

if [ "${1:-}" = "--process" ]; then
  echo "[+] harmonize + finalize (filter, synthesize)"
  "$PY" scripts/process_treebank.py --treebank harrington --force
fi
echo "done -> $RAW"
