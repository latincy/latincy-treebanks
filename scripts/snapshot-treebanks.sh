#!/usr/bin/env bash
# snapshot-treebanks.sh — Create a versioned snapshot of processed treebank data.
#
# Produces a tarball + manifest in assets/snapshots/. This is a one-time
# operation per data version — run it when a training-ready treebank set is
# finalized, not on every model build.
#
# The snapshot captures:
#   - All processed CoNLL-U files (assets/processed/la_*-ud-*.conllu)
#   - MANIFEST.json with version, code commit, per-treebank stats
#
# The sync-to-cluster script can then deploy from the snapshot rather than
# from the working directory, ensuring cluster training uses exactly the
# same data that was snapshotted.
#
# Usage:
#   bash scripts/snapshot-treebanks.sh --version 3.9.0
#   bash scripts/snapshot-treebanks.sh --version 3.9.0 --force  # overwrite existing

set -euo pipefail
# macOS tar otherwise stores xattrs as ._* members, which GNU tar extracts as files
export COPYFILE_DISABLE=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
PROCESSED_DIR="$PROJECT_DIR/assets/processed"
SNAPSHOTS_DIR="$PROJECT_DIR/assets/snapshots"
COMBINED_DIR="$PROJECT_DIR/assets/combined"

# Make the in-repo python modules (build_combined, validate.audit_combined,
# treebanks) importable for the `python -m ...` and `python -c ...` calls below
# without cd-ing around. The project venv interpreter is used when present.
export PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}"
if [ -x "$PROJECT_DIR/.venv/bin/python" ]; then
    python() { "$PROJECT_DIR/.venv/bin/python" "$@"; }
fi
PROFILE="$PROJECT_DIR/data/conformance/latincy.yaml"

VERSION=""
FORCE=false
ALLOW_DIRTY=false
PREVIOUS=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --version)  VERSION="$2"; shift ;;
        --force)    FORCE=true ;;
        --allow-dirty) ALLOW_DIRTY=true ;;
        --previous) PREVIOUS="$2"; shift ;;
        --help|-h)
            echo "Usage: $0 --version <version> [--force]"
            echo ""
            echo "Creates a versioned tarball of processed treebank data."
            echo "Run once per data version, not per model build."
            echo ""
            echo "Options:"
            echo "  --version   Required. Data version (e.g. 3.9.0)"
            echo "  --force     Overwrite existing snapshot for this version"
            echo "  --allow-dirty  Snapshot from a working tree with uncommitted changes (recorded)"
            echo "  --previous  Version the drift gate compares against (default: the most recently"
            echo "              written snapshot; numbering restarted at 0.4, so never sorted by number)"
            echo ""
            echo "Gates (any failure aborts; results recorded in the manifest):"
            echo "  audit_combined (routing), conformance (data/conformance/latincy.yaml),"
            echo "  release_diff vs the previous snapshot (changes must be named in CHANGELOG ## v<version>)."
            echo "  SNAPSHOT_SKIP_CONTENT_GATES=1 skips the last two (test fixtures only; recorded)."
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
    echo "ERROR: Processed directory not found: $PROCESSED_DIR" >&2
    exit 1
fi

TARBALL="$SNAPSHOTS_DIR/treebanks-${VERSION}.tar.gz"
MANIFEST="$SNAPSHOTS_DIR/treebanks-${VERSION}.manifest.json"

if [ -f "$TARBALL" ] && [ "$FORCE" != true ]; then
    echo "ERROR: Snapshot already exists: $TARBALL" >&2
    echo "Use --force to overwrite." >&2
    exit 1
fi

# Count files
CONLLU_FILES=("$PROCESSED_DIR"/la_*-ud-*.conllu)
if [ ${#CONLLU_FILES[@]} -eq 0 ] || [ ! -f "${CONLLU_FILES[0]}" ]; then
    echo "ERROR: No CoNLL-U files found in $PROCESSED_DIR" >&2
    exit 1
fi

mkdir -p "$SNAPSHOTS_DIR"

# --- Build canonical combined splits + audit gate ----------------------------
# latincy-treebanks is the SSOT for train/dev/test routing: assemble the
# canonical combined/ corpus (la_latincy-* + la_latincydep-*) from the registry,
# then GATE it with audit_combined. Because of `set -e`, a non-zero audit exit
# aborts the whole snapshot — a polluted (non-UD-pure) eval split never ships.

# Column admission comes from the profile: every `syntax: false` source is masked.
MASK_ARGS=()
if [ -f "$PROFILE" ]; then
    while IFS= read -r src; do
        [ -n "$src" ] && MASK_ARGS+=(--mask-syntax "$src")
    done < <(python -c "import srsly; p = srsly.read_yaml('$PROFILE'); print('\n'.join(s for s, c in (p.get('sources') or {}).items() if c.get('syntax') is False))")
fi
echo "Building canonical combined splits -> $COMBINED_DIR ${MASK_ARGS[*]:-}..."
python -m build_combined --processed "$PROCESSED_DIR" --out "$COMBINED_DIR" ${MASK_ARGS[@]+"${MASK_ARGS[@]}"}

echo "Auditing combined splits (Option-B policy gate)..."
if ! python -m validate.audit_combined "$COMBINED_DIR"; then
    echo "ERROR: audit_combined failed — combined/ violates the routing policy." >&2
    echo "       Snapshot aborted; no tarball or manifest written." >&2
    exit 1
fi
echo ""

# --- Content gates: conformance profile + drift vs the previous snapshot -----
GATE_CONFORMANCE="skipped"
GATE_UD_VALIDATE="skipped"
GATE_RELEASE_DIFF="skipped"
if [ "${SNAPSHOT_SKIP_CONTENT_GATES:-0}" = "1" ]; then
    echo "WARNING: content gates skipped (SNAPSHOT_SKIP_CONTENT_GATES=1) — recorded in manifest."
elif [ ! -f "$PROFILE" ]; then
    echo "ERROR: conformance profile missing: $PROFILE" >&2
    exit 1
else
    echo "Conformance gate (data/conformance/latincy.yaml)..."
    if ! python -m validate.conformance "$COMBINED_DIR" \
            --json "$SNAPSHOTS_DIR/treebanks-${VERSION}.conformance.json"; then
        echo "ERROR: conformance gate failed — see treebanks-${VERSION}.conformance.json." >&2
        echo "       Snapshot aborted; no tarball or manifest written." >&2
        exit 1
    fi
    GATE_CONFORMANCE="pass"
    echo "UD validator gate (udtools, level 3, ceilings in data/conformance/ud_baseline.tsv)..."
    if ! python -m validate.ud_validate "$PROCESSED_DIR" \
            --json "$SNAPSHOTS_DIR/treebanks-${VERSION}.ud_validate.json"; then
        echo "ERROR: UD validator gate failed — see treebanks-${VERSION}.ud_validate.json." >&2
        exit 1
    fi
    GATE_UD_VALIDATE="pass"
    if [ -z "$PREVIOUS" ]; then
        # Most recently written snapshot other than this version (release numbering
        # restarted at 0.4 after 3.10.13, so a version sort would pick the wrong one).
        PREVIOUS=$(ls -t "$SNAPSHOTS_DIR"/treebanks-*.tar.gz 2>/dev/null \
            | sed -E 's#.*/treebanks-(.*)\.tar\.gz#\1#' | grep -E '^[0-9]+(\.[0-9]+)*$' \
            | grep -vx "$VERSION" | head -1 || true)
    fi
    if [ -n "$PREVIOUS" ]; then
        echo "Drift gate vs treebanks-${PREVIOUS}..."
        if ! python -m validate.release_diff --previous "$SNAPSHOTS_DIR/treebanks-${PREVIOUS}.tar.gz" \
                --candidate "$COMBINED_DIR" --version "$VERSION" \
                --json "$SNAPSHOTS_DIR/treebanks-${VERSION}.release_diff.json"; then
            echo "ERROR: drift gate failed — name every changed source in CHANGELOG ## v${VERSION}." >&2
            exit 1
        fi
        GATE_RELEASE_DIFF="pass"
    else
        GATE_RELEASE_DIFF="no-previous"
    fi
fi
echo ""

# --- Build manifest ----------------------------------------------------------

COMMIT=$(cd "$PROJECT_DIR" && git rev-parse --short HEAD 2>/dev/null || echo "unknown")
BRANCH=$(cd "$PROJECT_DIR" && git branch --show-current 2>/dev/null || echo "unknown")
DIRTY=$(cd "$PROJECT_DIR" && git diff --quiet 2>/dev/null && echo "false" || echo "true")

echo "=== Treebank Snapshot v${VERSION} ==="
echo "Source:   $PROCESSED_DIR"
echo "Commit:   $COMMIT (branch: $BRANCH, dirty: $DIRTY)"
echo ""

if [ "$DIRTY" = "true" ] && (cd "$PROJECT_DIR" && git rev-parse --is-inside-work-tree >/dev/null 2>&1); then
    if [ "$ALLOW_DIRTY" != true ]; then
        echo "ERROR: working tree has uncommitted changes; commit first (or --allow-dirty, recorded)." >&2
        exit 1
    fi
    echo "WARNING: snapshotting a dirty working tree (--allow-dirty) — recorded in manifest."
    echo ""
fi

# --- Source provenance -------------------------------------------------------
# Record the resolved upstream commit behind each fetched raw source. The 6 UD
# treebanks are tag-pinned in project.yml (`branch: r2.17`); weasel fetches via
# `git clone -b <tag>` and leaves a .git in each asset dir, so we can resolve
# the exact commit the tag landed on. LASLA/Harrington are extracted/converted
# into assets/raw (no .git there), but their own fetch scripts stage a real
# pinned clone under vendor/ first (fetch_lasla_sources.sh -> vendor/lasla-source,
# fetch_perseus_sources.sh -> vendor/harrington-trees) — fall back to those.
# Any source with neither a readable .git nor a known vendor clone is recorded
# "unknown" — honest provenance, never fatal (so a snapshot from a
# .git-stripped checkout still succeeds, just without SHAs).
RAW_DIR="$PROJECT_DIR/assets/raw"
SOURCES_JSON=""
echo "Sources (resolved pins):"
if [ -d "$RAW_DIR" ]; then
    src_first=true
    for src_dir in "$RAW_DIR"/*/; do
        [ -d "$src_dir" ] || continue
        src_name=$(basename "$src_dir")

        # Require the source's OWN .git (nested repo), not an ancestor's:
        # assets/raw is inside the latincy-treebanks working tree, so a bare
        # `git -C rev-parse` would walk UP and wrongly record THIS repo's commit
        # for a source that has no .git of its own. Only the tag-pinned UD
        # clones carry a nested .git directly in assets/raw.
        git_dir="$src_dir"
        if ! { [ -e "$git_dir/.git" ] && git -C "$git_dir" rev-parse HEAD >/dev/null 2>&1; }; then
            case "$src_name" in
                LASLA)      git_dir="$PROJECT_DIR/vendor/lasla-source" ;;
                harrington) git_dir="$PROJECT_DIR/vendor/harrington-trees" ;;
            esac
        fi

        if [ -e "$git_dir/.git" ] && git -C "$git_dir" rev-parse HEAD >/dev/null 2>&1; then
            src_commit=$(git -C "$git_dir" rev-parse HEAD 2>/dev/null) || src_commit="unknown"
            src_ref=$(git -C "$git_dir" describe --tags --always --dirty 2>/dev/null) || src_ref="unknown"
        else
            src_commit="unknown"
            src_ref="unknown"
        fi
        printf "  %-22s %s (%s)\n" "$src_name" "${src_commit:0:12}" "$src_ref"

        [ "$src_first" = true ] || SOURCES_JSON="$SOURCES_JSON,"
        src_first=false
        SOURCES_JSON="$SOURCES_JSON
    {
      \"name\": \"$src_name\",
      \"commit\": \"$src_commit\",
      \"ref\": \"$src_ref\"
    }"
    done
else
    echo "  (no assets/raw dir — sources recorded as empty)"
fi
echo ""

# Discover treebanks and gather stats
echo "Treebanks:"

# Start building JSON
MANIFEST_TMP=$(mktemp)
cat > "$MANIFEST_TMP" <<EOF
{
  "version": "$VERSION",
  "source_repo": "latincy-treebanks",
  "source_commit": "$COMMIT",
  "source_branch": "$BRANCH",
  "uncommitted_changes": $DIRTY,
  "snapshot_date": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "build_report": {"filename": "combined/BUILD_REPORT.json", "sha256": "$(shasum -a 256 "$COMBINED_DIR/BUILD_REPORT.json" | cut -d' ' -f1)"},
  "gates": {"audit_combined": "pass", "conformance": "$GATE_CONFORMANCE", "ud_validate": "$GATE_UD_VALIDATE", "release_diff": "$GATE_RELEASE_DIFF", "release_diff_previous": "$PREVIOUS"},
  "sources": [$SOURCES_JSON
  ],
  "treebanks": [
EOF

first=true
total_train_toks=0
total_dev_toks=0
total_test_toks=0

for train_file in "$PROCESSED_DIR"/la_*-ud-train.conllu; do
    [ -f "$train_file" ] || continue
    name=$(basename "$train_file" | sed 's/^la_//;s/-ud-train\.conllu$//')

    # grep -c prints "0" AND exits 1 on zero matches, so an in-substitution
    # `$(grep -c ... || echo 0)` yields a TWO-LINE "0\n0" for a file that exists
    # but has no matching lines. Move the fallback OUTSIDE the substitution so the
    # captured value is always a single clean integer.
    train_toks=$(grep -cE '^[0-9]+\t' "$train_file" 2>/dev/null) || train_toks=0
    train_sents=$(grep -c '^# sent_id' "$train_file" 2>/dev/null) || train_sents=0

    dev_file="$PROCESSED_DIR/la_${name}-ud-dev.conllu"
    dev_toks=$(grep -cE '^[0-9]+\t' "$dev_file" 2>/dev/null) || dev_toks=0

    test_file="$PROCESSED_DIR/la_${name}-ud-test.conllu"
    test_toks=$(grep -cE '^[0-9]+\t' "$test_file" 2>/dev/null) || test_toks=0

    has_null=$(awk -F'\t' '/^[0-9]+\t/ && $7=="_" {print 1; exit}' "$train_file")
    has_deps="true"
    [ "$has_null" = "1" ] && has_deps="false"

    # Routing policy flag from the registry SSOT (the combined builder keys on
    # this). Defaults to "false" if the treebank is not registered.
    train_only=$(python -c "from treebanks import get_treebank_config as g; print(str(g('$name').train_only).lower())" 2>/dev/null || echo "false")

    total_train_toks=$((total_train_toks + train_toks))
    total_dev_toks=$((total_dev_toks + dev_toks))
    total_test_toks=$((total_test_toks + test_toks))

    dep_flag=""
    [ "$has_deps" = "false" ] && dep_flag=" [no deps]"
    printf "  %-10s %7d train / %6d dev / %6d test tokens%s\n" \
        "$name" "$train_toks" "$dev_toks" "$test_toks" "$dep_flag"

    [ "$first" = true ] || echo "," >> "$MANIFEST_TMP"
    first=false

    cat >> "$MANIFEST_TMP" <<TB_EOF
    {
      "name": "$name",
      "has_deps": $has_deps,
      "train_only": $train_only,
      "train_tokens": $train_toks,
      "train_sentences": $train_sents,
      "dev_tokens": $dev_toks,
      "test_tokens": $test_toks
    }
TB_EOF
done

cat >> "$MANIFEST_TMP" <<EOF

  ],
  "totals": {
    "train_tokens": $total_train_toks,
    "dev_tokens": $total_dev_toks,
    "test_tokens": $total_test_toks
  },
  "combined": [
EOF

# --- Combined manifest section -----------------------------------------------
# Record the canonical combined contract: for each of the 6 emitted files,
# capture sha256 + token/sentence counts and (for eval splits) the contributing
# treebanks parsed from the # source_treebank markers. This is the verifiable
# checksum/provenance contract frameworks consume.

echo "Combined splits:"
combined_first=true
for fam in la_latincy la_latincydep; do
    for split in train dev test; do
        cf="$COMBINED_DIR/${fam}-ud-${split}.conllu"
        [ -f "$cf" ] || continue

        c_sha=$(shasum -a 256 "$cf" | cut -d' ' -f1)
        # Token lines: ^[0-9]+\t excluding MWT ranges (^N-) and empty nodes (^N.)
        # Fallback OUTSIDE the substitution (see per-treebank note above): a
        # dep-filtered eval split can legitimately empty to 0 token lines, and an
        # in-substitution `|| echo 0` would emit "0\n0" -> invalid JSON / set -e abort.
        c_toks=$(grep -cE '^[0-9]+\t' "$cf" 2>/dev/null) || c_toks=0
        c_sents=$(grep -c '^# sent_id' "$cf" 2>/dev/null) || c_sents=0

        # Contributing treebanks (in first-seen order) from source markers.
        # A dep-filtered eval split can legitimately have ZERO source markers; the
        # leading grep then exits 1, which `set -o pipefail` would propagate and
        # `set -e` would treat as a fatal abort. Guard the pipeline with `|| true`
        # so an empty result yields an empty c_tbs instead of aborting.
        c_tbs=$( { grep -E '^#\s*source_treebank\s*=' "$cf" 2>/dev/null \
            | sed -E 's/^#[[:space:]]*source_treebank[[:space:]]*=[[:space:]]*//' \
            | tr -d ' ' \
            | awk '!seen[$0]++' \
            | sed 's/"/\\"/g'; } || true )

        # Build the JSON array of contributing treebanks, counting non-empty
        # source names as we go so the "sources" tally is a single clean integer
        # even when c_tbs is empty (0). Avoids the `grep -c . || echo 0` double-0.
        tb_json=""
        tb_first=true
        c_nsrc=0
        while IFS= read -r tb; do
            [ -z "$tb" ] && continue
            [ "$tb_first" = true ] || tb_json="$tb_json, "
            tb_first=false
            tb_json="$tb_json\"$tb\""
            c_nsrc=$((c_nsrc + 1))
        done <<< "$c_tbs"

        printf "  %-26s %7d tokens / %5d sents / %d sources\n" \
            "${fam}-ud-${split}" "$c_toks" "$c_sents" "$c_nsrc"

        [ "$combined_first" = true ] || echo "," >> "$MANIFEST_TMP"
        combined_first=false

        cat >> "$MANIFEST_TMP" <<CB_EOF
    {
      "filename": "${fam}-ud-${split}.conllu",
      "sha256": "$c_sha",
      "tokens": $c_toks,
      "sentences": $c_sents,
      "treebanks": [$tb_json]
    }
CB_EOF
    done
done

cat >> "$MANIFEST_TMP" <<EOF

  ]
}
EOF

echo ""
echo "Totals: $total_train_toks train / $total_dev_toks dev / $total_test_toks test tokens"
echo ""

# --- Create tarball ----------------------------------------------------------

echo "Creating tarball..."

# Tar the per-treebank processed files (top-level) plus the canonical combined
# files under a combined/ prefix. Two -C switches: processed files relative to
# PROCESSED_DIR; combined files relative to assets/ (the combined dir's parent)
# so they land under "combined/" inside the archive.
ASSETS_DIR="$(dirname "$COMBINED_DIR")"
tar -czf "$TARBALL" \
    -C "$PROCESSED_DIR" \
    $(cd "$PROCESSED_DIR" && ls la_*-ud-*.conllu) \
    -C "$ASSETS_DIR" \
    $(cd "$ASSETS_DIR" && ls combined/la_latincy*-ud-*.conllu combined/BUILD_REPORT.json)

# Ablation-gate split (gatedev + arms) from the same processed files, as its own
# tarball beside the snapshot; its sha256 goes into the manifest below.
GATE_TARBALL="$SNAPSHOTS_DIR/treebanks-${VERSION}.gate.tar.gz"
GATE_DIR="$ASSETS_DIR/gate/$VERSION"
if [ "${SNAPSHOT_SKIP_CONTENT_GATES:-0}" != "1" ]; then
    echo "Building ablation-gate split -> $GATE_DIR ..."
    rm -rf "$GATE_DIR"
    python -m build_gate_split --processed "$PROCESSED_DIR" --out "$GATE_DIR" > /dev/null
    tar -czf "$GATE_TARBALL" -C "$ASSETS_DIR/gate" "$VERSION"
    GATE_SHA=$(shasum -a 256 "$GATE_TARBALL" | cut -d' ' -f1)
    sed -i.bak -E "s#^  \"gates\": \{#  \"gate_split\": {\"filename\": \"treebanks-${VERSION}.gate.tar.gz\", \"sha256\": \"${GATE_SHA}\"}, \"gates\": {#" "$MANIFEST_TMP"
    rm -f "$MANIFEST_TMP.bak"
fi

# Save manifest
mv "$MANIFEST_TMP" "$MANIFEST"

# Repo checksums for the processed + combined files this snapshot captured.
(cd "$PROJECT_DIR" && shasum -a 256 assets/processed/la_*-ud-*.conllu assets/combined/la_latincy*-ud-*.conllu \
    > checksums.sha256)

TARBALL_SIZE=$(du -h "$TARBALL" | cut -f1)
FILE_COUNT=$(tar -tzf "$TARBALL" | wc -l | tr -d ' ')

echo ""
echo "=== Snapshot created ==="
echo "  Tarball:   $TARBALL ($TARBALL_SIZE, $FILE_COUNT files)"
echo "  Manifest:  $MANIFEST"
echo ""
echo "To deploy to cluster:"
echo "  bash scripts/sync-treebanks-to-cluster.sh --version $VERSION"
