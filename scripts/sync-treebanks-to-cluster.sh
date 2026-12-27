#!/usr/bin/env bash
# sync-treebanks-to-cluster.sh — Push processed CoNLL-U treebanks to a shared
# location on the cluster that all framework training scripts reference.
#
# This is the SINGLE source of truth for treebank data on the cluster.
# UDPipe, Stanza, Flair, and spaCy all read from:
#   /scratch/$USER/latincy/treebanks/<version>/
# with a `current` symlink pointing to the active version.
#
# Usage:
#   bash scripts/sync-treebanks-to-cluster.sh --version 3.9.0
#   bash scripts/sync-treebanks-to-cluster.sh --version 3.9.0 --dry-run

set -euo pipefail

# --- Defaults ----------------------------------------------------------------

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
PROCESSED_DIR="$PROJECT_DIR/assets/processed"

CLUSTER_USER="${CLUSTER_USER:-$USER}"
CLUSTER_HOST="${CLUSTER_HOST:-torch}"
CLUSTER_BASE="/scratch/${CLUSTER_USER}/latincy/treebanks"

VERSION=""
DRY_RUN=false

# --- Parse args --------------------------------------------------------------

while [[ $# -gt 0 ]]; do
    case $1 in
        --version)   VERSION="$2"; shift ;;
        --dry-run)   DRY_RUN=true ;;
        --help|-h)
            echo "Usage: $0 --version <version> [--dry-run]"
            echo ""
            echo "Syncs processed CoNLL-U files to the shared cluster location."
            echo "All framework training jobs read from this location."
            echo ""
            echo "Options:"
            echo "  --version   Required. Treebank version (e.g. 3.9.0)"
            echo "  --dry-run   Show what would be synced without doing it"
            exit 0
            ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
    shift
done

if [ -z "$VERSION" ]; then
    echo "ERROR: --version is required (e.g. --version 3.9.0)" >&2
    exit 1
fi

# --- Preflight ---------------------------------------------------------------

if [ ! -d "$PROCESSED_DIR" ]; then
    echo "ERROR: Processed treebank directory not found: $PROCESSED_DIR" >&2
    exit 1
fi

# Count treebanks
TREEBANK_FILES=("$PROCESSED_DIR"/la_*-ud-train.conllu)
if [ ${#TREEBANK_FILES[@]} -eq 0 ] || [ ! -f "${TREEBANK_FILES[0]}" ]; then
    echo "ERROR: No processed treebank files found in $PROCESSED_DIR" >&2
    exit 1
fi

# List treebanks
echo "=== Treebank Sync to Cluster ==="
echo "Version:     $VERSION"
echo "Source:      $PROCESSED_DIR"
echo "Destination: ${CLUSTER_USER}@${CLUSTER_HOST}:${CLUSTER_BASE}/${VERSION}/"
echo ""

TREEBANKS=()
for f in "$PROCESSED_DIR"/la_*-ud-train.conllu; do
    short=$(basename "$f" | sed 's/^la_//;s/-ud-train\.conllu$//')
    TREEBANKS+=("$short")
done

echo "Treebanks (${#TREEBANKS[@]}):"
for tb in "${TREEBANKS[@]}"; do
    train="$PROCESSED_DIR/la_${tb}-ud-train.conllu"
    toks=$(grep -cE '^[0-9]+\t' "$train")
    sents=$(grep -c '^# sent_id' "$train")
    has_null=$(awk -F'\t' '/^[0-9]+\t/ && $7=="_" {print 1; exit}' "$train")
    dep_flag=""
    [ "$has_null" = "1" ] && dep_flag=" [no deps]"
    printf "  %-10s %7d tokens  %6d sents%s\n" "$tb" "$toks" "$sents" "$dep_flag"
done
echo ""

# --- Generate MANIFEST.json --------------------------------------------------

MANIFEST_FILE=$(mktemp)
TREEBANKS_COMMIT=$(cd "$PROJECT_DIR" && git rev-parse --short HEAD 2>/dev/null || echo "unknown")
TREEBANKS_BRANCH=$(cd "$PROJECT_DIR" && git branch --show-current 2>/dev/null || echo "unknown")

cat > "$MANIFEST_FILE" <<MANIFEST_EOF
{
  "version": "$VERSION",
  "source_repo": "latincy-treebanks",
  "source_commit": "$TREEBANKS_COMMIT",
  "source_branch": "$TREEBANKS_BRANCH",
  "export_date": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "treebanks": [
MANIFEST_EOF

# Add per-treebank stats
first=true
for tb in "${TREEBANKS[@]}"; do
    train="$PROCESSED_DIR/la_${tb}-ud-train.conllu"
    dev="$PROCESSED_DIR/la_${tb}-ud-dev.conllu"
    test="$PROCESSED_DIR/la_${tb}-ud-test.conllu"

    train_toks=$(grep -cE '^[0-9]+\t' "$train" 2>/dev/null || echo 0)
    dev_toks=$(grep -cE '^[0-9]+\t' "$dev" 2>/dev/null || echo 0)
    test_toks=$(grep -cE '^[0-9]+\t' "$test" 2>/dev/null || echo 0)

    has_null=$(awk -F'\t' '/^[0-9]+\t/ && $7=="_" {print 1; exit}' "$train")
    has_deps="true"
    [ "$has_null" = "1" ] && has_deps="false"

    [ "$first" = true ] || echo "," >> "$MANIFEST_FILE"
    first=false

    cat >> "$MANIFEST_FILE" <<TB_EOF
    {
      "name": "$tb",
      "has_deps": $has_deps,
      "train_tokens": $train_toks,
      "dev_tokens": $dev_toks,
      "test_tokens": $test_toks
    }
TB_EOF
done

cat >> "$MANIFEST_FILE" <<MANIFEST_END

  ]
}
MANIFEST_END

echo "Generated MANIFEST.json:"
cat "$MANIFEST_FILE"
echo ""

# --- Sync --------------------------------------------------------------------

REMOTE="${CLUSTER_USER}@${CLUSTER_HOST}"
DEST="${CLUSTER_BASE}/${VERSION}"

# Prefer deploying from snapshot if one exists (guarantees reproducibility).
# Fall back to syncing from the working processed/ directory.
SNAPSHOTS_DIR="$PROJECT_DIR/assets/snapshots"
SNAPSHOT_TARBALL="$SNAPSHOTS_DIR/treebanks-${VERSION}.tar.gz"
SNAPSHOT_MANIFEST="$SNAPSHOTS_DIR/treebanks-${VERSION}.manifest.json"

if [ -f "$SNAPSHOT_TARBALL" ]; then
    DEPLOY_SOURCE="snapshot"
    echo "Found snapshot: $SNAPSHOT_TARBALL"
    echo "Deploying from snapshot (reproducible artifact)."
else
    DEPLOY_SOURCE="working"
    echo "No snapshot found for v${VERSION}."
    echo "Deploying from working directory: $PROCESSED_DIR"
    echo "  (Consider running: bash scripts/snapshot-treebanks.sh --version $VERSION)"
fi
echo ""

if [ "$DRY_RUN" = true ]; then
    echo "[DRY RUN] Would sync to ${REMOTE}:${DEST} (from ${DEPLOY_SOURCE})"
    echo "[DRY RUN] Would update symlink: ${CLUSTER_BASE}/current -> $VERSION"
    rm -f "$MANIFEST_FILE"
    exit 0
fi

echo "Creating remote directory..."
ssh "$REMOTE" "mkdir -p ${DEST}"

if [ "$DEPLOY_SOURCE" = "snapshot" ]; then
    # Deploy from snapshot: extract tarball on remote
    echo "Uploading and extracting snapshot..."
    cat "$SNAPSHOT_TARBALL" | ssh "$REMOTE" "tar -xzf - -C ${DEST}/ --exclude='._*'"

    # Use the snapshot's manifest (more accurate — created at snapshot time)
    echo "Syncing snapshot manifest..."
    rsync -avz "$SNAPSHOT_MANIFEST" "${REMOTE}:${DEST}/MANIFEST.json"
    rm -f "$MANIFEST_FILE"
else
    # Deploy from working directory (exclude macOS resource forks)
    echo "Syncing CoNLL-U files..."
    rsync -avz --progress --exclude='._*' \
        "$PROCESSED_DIR"/la_*-ud-*.conllu \
        "${REMOTE}:${DEST}/"

    echo "Syncing MANIFEST.json..."
    rsync -avz "$MANIFEST_FILE" "${REMOTE}:${DEST}/MANIFEST.json"
    rm -f "$MANIFEST_FILE"
fi

echo "Updating symlink: current -> $VERSION"
ssh "$REMOTE" "cd ${CLUSTER_BASE} && rm -f current && ln -s ${VERSION} current"

echo ""
echo "=== Sync complete ==="
echo "Shared treebank location: ${REMOTE}:${CLUSTER_BASE}/current/"
echo ""
echo "All framework training scripts should reference:"
echo "  /scratch/${CLUSTER_USER}/latincy/treebanks/current/"
