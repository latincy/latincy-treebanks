#!/usr/bin/env python3
"""Apply token-level overrides to processed CoNLL-U files.

Reads MORPH_OVERRIDES (feature corrections including Gender) and
LEMMA_OVERRIDES (lemma corrections) from overrides.py and patches the
specified CoNLL-U files. MUST run AFTER process_treebank.py (which
handles sentence splitting/punctuation that can change sent_id/token_id).

Usage:
    python scripts/correct/apply.py assets/processed/la_circse-ud-*.conllu
    python scripts/correct/apply.py --dry-run assets/processed/la_circse-ud-train.conllu
"""

import sys
from pathlib import Path

# Ensure scripts/ is on the path
_scripts_dir = str(Path(__file__).resolve().parent.parent)
if _scripts_dir not in sys.path:
    sys.path.insert(0, _scripts_dir)

import conllu

from correct.circse import MORPH_OVERRIDES, LEMMA_OVERRIDES
from correct.lasla import LASLA_OVERRIDES


def apply_token_overrides(token: dict, sent_id: str, overrides: dict) -> bool:
    """Apply overrides from a (sent_id, token_id) keyed dict to a single token.

    Works with both conllu.Token and plain dict tokens (used by LASLA processor).
    Returns True if the token was modified.
    """
    token_id = token.get("id")
    if token_id is None:
        return False
    # Normalize token_id to int for dict lookup
    try:
        token_id = int(token_id)
    except (ValueError, TypeError):
        return False

    key = (sent_id, token_id)
    if key not in overrides:
        return False

    override = overrides[key]
    modified = False

    # Apply UPOS override
    if "upos" in override and token.get("upos") != override["upos"]:
        token["upos"] = override["upos"]
        modified = True

    # Apply lemma override
    if "lemma" in override and token.get("lemma") != override["lemma"]:
        token["lemma"] = override["lemma"]
        modified = True

    # Apply feature overrides
    if "feats" in override:
        feats = token.get("feats")
        if feats is None:
            feats = {}
            token["feats"] = feats
        for feat_key, feat_val in override["feats"].items():
            if feats.get(feat_key) != feat_val:
                feats[feat_key] = feat_val
                modified = True

    return modified


def apply_overrides_to_file(filepath: Path, dry_run: bool = False) -> dict[str, int]:
    """Apply morph and lemma overrides to a single CoNLL-U file.

    Returns dict with counts: morph_applied, lemma_applied, already_correct.
    """
    stats = {"morph_applied": 0, "lemma_applied": 0, "already_correct": 0}

    with open(filepath, "r", encoding="utf-8") as f:
        sentences = conllu.parse(f.read())

    modified = False
    for sentence in sentences:
        sent_id = sentence.metadata.get("sent_id", "")
        for token in sentence:
            if not isinstance(token.get("id"), int):
                continue
            token_id = token["id"]
            key = (sent_id, token_id)

            # --- Morph overrides (fill or correct features) ---
            if key in MORPH_OVERRIDES:
                override = MORPH_OVERRIDES[key]
                feats = token.get("feats")
                if feats is None:
                    feats = {}
                    token["feats"] = feats

                for feat_key, feat_val in override["feats"].items():
                    current = feats.get(feat_key)
                    if current == feat_val:
                        stats["already_correct"] += 1
                    else:
                        if dry_run:
                            arrow = f"{feat_key}={current} → {feat_val}" if current else f"+{feat_key}={feat_val}"
                            print(
                                f"  [DRY RUN] {sent_id}:{token_id} "
                                f"{token.get('form', '?')} ({token.get('lemma', '?')}) "
                                f"{arrow} "
                                f"| {override['rationale']}"
                            )
                        else:
                            feats[feat_key] = feat_val
                            modified = True
                        stats["morph_applied"] += 1

            # --- Lemma overrides ---
            if key in LEMMA_OVERRIDES:
                override = LEMMA_OVERRIDES[key]
                target_lemma = override["lemma"]
                current_lemma = token.get("lemma", "")
                if current_lemma == target_lemma:
                    stats["already_correct"] += 1
                else:
                    if dry_run:
                        print(
                            f"  [DRY RUN] {sent_id}:{token_id} "
                            f"{token.get('form', '?')} "
                            f"lemma={current_lemma} → {target_lemma} "
                            f"| {override['rationale']}"
                        )
                    else:
                        token["lemma"] = target_lemma
                        modified = True
                    stats["lemma_applied"] += 1

    if modified and not dry_run:
        with open(filepath, "w", encoding="utf-8") as f:
            for sentence in sentences:
                f.write(sentence.serialize())

    return stats


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Apply token-level overrides to processed CoNLL-U files"
    )
    parser.add_argument("files", nargs="+", type=Path, help="CoNLL-U files to patch")
    parser.add_argument(
        "--dry-run", action="store_true", help="Show changes without writing"
    )
    args = parser.parse_args()

    totals = {"morph_applied": 0, "lemma_applied": 0, "already_correct": 0}

    for filepath in args.files:
        if not filepath.exists():
            print(f"  SKIP: {filepath} not found")
            continue

        print(f"Processing {filepath.name}...")
        stats = apply_overrides_to_file(filepath, dry_run=args.dry_run)
        for k in totals:
            totals[k] += stats[k]

        patched = stats["morph_applied"] + stats["lemma_applied"]
        if patched > 0:
            action = "would patch" if args.dry_run else "patched"
            parts = []
            if stats["morph_applied"]:
                parts.append(f"{stats['morph_applied']} morph")
            if stats["lemma_applied"]:
                parts.append(f"{stats['lemma_applied']} lemma")
            print(f"  {action} {' + '.join(parts)}")
        elif stats["already_correct"]:
            print(f"  {stats['already_correct']} already correct")
        else:
            print("  no matching sent_ids found")

    print(f"\nTotal: {totals['morph_applied']} morph patched, "
          f"{totals['lemma_applied']} lemma patched, "
          f"{totals['already_correct']} already correct")


if __name__ == "__main__":
    main()
