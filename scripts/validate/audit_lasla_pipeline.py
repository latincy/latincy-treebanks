#!/usr/bin/env python3
"""Audit LASLA pipeline output across 5 dimensions.

Processes a sample of raw LASLA .conllup files through the full pipeline
and reports on:
  1. XPOS — distribution, mapping from CATTEX codes
  2. UPOS — distribution, changes from source
  3. Morph feats — which features survive limit_features, multi-valued Gender
  4. Lemmas — normalization (u/v, titlecase), consistency
  5. Dep tags — should all be null

Usage:
    python scripts/audit_lasla_pipeline.py [--n-files 5] [--n-sents 50]
"""

import sys
from pathlib import Path
from collections import Counter, defaultdict

# Ensure scripts/ is on the path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from restructure.conllup import (
    parse_conllup_file, repair_broken_mwts, validate_token_ids,
    add_end_punctuation, CIRCSE_OVERLAP_FILES,
)
from treebanks.lasla import _standardize_sentence


def audit_files(input_dir: Path, n_files: int = 5, n_sents: int = 50):
    """Process sample files and collect audit data."""
    conllup_files = sorted(input_dir.glob("*.conllup"))
    conllup_files = [f for f in conllup_files if f.name not in CIRCSE_OVERLAP_FILES]

    # Pick a diverse sample: first, middle, last
    if len(conllup_files) > n_files:
        step = len(conllup_files) // n_files
        sample = [conllup_files[i * step] for i in range(n_files)]
    else:
        sample = conllup_files

    # Counters
    raw_xpos = Counter()
    raw_upos = Counter()
    out_xpos = Counter()
    out_upos = Counter()
    upos_changes = Counter()  # (raw_upos, new_upos)
    xpos_mapping = defaultdict(Counter)  # raw_cattex -> output_xpos
    feat_keys = Counter()  # which features survive
    feat_values = defaultdict(Counter)  # feat_key -> value distribution
    raw_feat_keys = Counter()  # features in raw input
    multi_gender_count = 0
    multi_gender_resolved = 0
    lemma_changes = Counter()  # type of change
    lemma_case_issues = []
    dep_non_null = 0
    total_tokens = 0
    total_sents = 0
    propn_lemma_samples = []
    xpos_samples = defaultdict(list)  # output_xpos -> sample tokens

    for filepath in sample:
        sentences = parse_conllup_file(filepath)
        repair_broken_mwts(sentences)
        validate_token_ids(sentences)

        # Limit sentences per file
        sentences = sentences[:n_sents]

        for sentence in sentences:
            total_sents += 1

            # Snapshot raw state before standardization
            raw_tokens = []
            for t in sentence["tokens"]:
                if t.get("_is_mwt"):
                    continue
                raw_tokens.append({
                    "form": t.get("form", ""),
                    "lemma": t.get("lemma", ""),
                    "upos": t.get("upos", ""),
                    "xpos": t.get("xpos", ""),
                    "feats": dict(t["feats"]) if t.get("feats") else {},
                    "head": t.get("head"),
                    "deprel": t.get("deprel"),
                })
                raw_upos[t.get("upos", "_")] += 1
                raw_xpos[t.get("xpos", "_")] += 1
                if t.get("feats"):
                    for k in t["feats"]:
                        raw_feat_keys[k] += 1
                    if "Gender" in t["feats"] and "," in t["feats"]["Gender"]:
                        multi_gender_count += 1

            # Run pipeline
            _standardize_sentence(sentence)
            add_end_punctuation(sentence)

            # Analyze output
            out_tokens = [t for t in sentence["tokens"] if not t.get("_is_mwt")]

            for i, token in enumerate(out_tokens):
                total_tokens += 1

                # XPOS
                new_xpos = token.get("xpos", "_")
                out_xpos[new_xpos] += 1

                # UPOS
                new_upos = token.get("upos", "_")
                out_upos[new_upos] += 1

                # Map raw CATTEX -> output XPOS (skip added punct)
                if i < len(raw_tokens):
                    raw_cattex = raw_tokens[i]["xpos"]
                    xpos_mapping[raw_cattex][new_xpos] += 1

                    # UPOS changes
                    old_upos = raw_tokens[i]["upos"]
                    if old_upos != new_upos:
                        upos_changes[(old_upos, new_upos)] += 1

                    # Collect XPOS samples
                    if len(xpos_samples[new_xpos]) < 3:
                        xpos_samples[new_xpos].append(
                            f"{token.get('form','?')}/{raw_cattex}->{new_xpos}"
                        )

                    # Lemma changes
                    old_lemma = raw_tokens[i]["lemma"]
                    new_lemma = token.get("lemma", "")
                    if old_lemma != new_lemma:
                        if old_lemma.lower() == new_lemma.lower():
                            lemma_changes["case_only"] += 1
                        elif old_lemma.replace("v", "u").replace("j", "i") == new_lemma.replace("v", "u").replace("j", "i"):
                            lemma_changes["uv_norm"] += 1
                        else:
                            lemma_changes["other"] += 1
                            if len(lemma_case_issues) < 20:
                                lemma_case_issues.append(
                                    f"{old_lemma} -> {new_lemma} ({new_upos})"
                                )

                    # PROPN lemma samples
                    if new_upos == "PROPN" and len(propn_lemma_samples) < 10:
                        propn_lemma_samples.append(
                            f"{token.get('form','?')} lemma={new_lemma} (was {old_lemma})"
                        )

                    # Multi-valued Gender resolution
                    old_feats = raw_tokens[i]["feats"]
                    if old_feats.get("Gender", "").count(",") > 0:
                        new_feats = token.get("feats") or {}
                        new_gender = new_feats.get("Gender", "")
                        if "," not in new_gender:
                            multi_gender_resolved += 1

                # Features
                feats = token.get("feats")
                if feats:
                    for k, v in feats.items():
                        feat_keys[k] += 1
                        feat_values[k][v] += 1

                # Deps
                if token.get("head") is not None and token.get("head") != "_":
                    dep_non_null += 1
                if token.get("deprel") is not None and token.get("deprel") != "_":
                    dep_non_null += 1

    return {
        "total_tokens": total_tokens,
        "total_sents": total_sents,
        "sample_files": [f.name for f in sample],
        "raw_upos": raw_upos,
        "raw_xpos": raw_xpos,
        "out_upos": out_upos,
        "out_xpos": out_xpos,
        "upos_changes": upos_changes,
        "xpos_mapping": xpos_mapping,
        "xpos_samples": xpos_samples,
        "raw_feat_keys": raw_feat_keys,
        "feat_keys": feat_keys,
        "feat_values": feat_values,
        "multi_gender_count": multi_gender_count,
        "multi_gender_resolved": multi_gender_resolved,
        "lemma_changes": lemma_changes,
        "lemma_case_issues": lemma_case_issues,
        "propn_lemma_samples": propn_lemma_samples,
        "dep_non_null": dep_non_null,
    }


def print_report(data: dict):
    """Print formatted audit report."""
    print(f"\n{'='*70}")
    print(f"LASLA Pipeline Audit Report")
    print(f"{'='*70}")
    print(f"Sample: {len(data['sample_files'])} files, "
          f"{data['total_sents']} sentences, {data['total_tokens']} tokens")
    print(f"Files: {', '.join(data['sample_files'])}")

    # 1. XPOS
    print(f"\n{'='*70}")
    print("1. XPOS AUDIT")
    print(f"{'='*70}")
    print("\n  CATTEX (raw) -> LatinCy XPOS mapping:")
    for cattex, targets in sorted(data["xpos_mapping"].items()):
        targets_str = ", ".join(f"{xpos}({n})" for xpos, n in targets.most_common(5))
        print(f"    {cattex:6s} -> {targets_str}")

    print("\n  Output XPOS distribution:")
    for xpos, n in data["out_xpos"].most_common():
        pct = n / data["total_tokens"] * 100
        samples = data["xpos_samples"].get(xpos, [])
        sample_str = f"  e.g. {', '.join(samples[:2])}" if samples else ""
        print(f"    {xpos:15s} {n:6d} ({pct:5.1f}%){sample_str}")

    # 2. UPOS
    print(f"\n{'='*70}")
    print("2. UPOS AUDIT")
    print(f"{'='*70}")
    print("\n  Raw UPOS distribution:")
    for upos, n in data["raw_upos"].most_common():
        pct = n / sum(data["raw_upos"].values()) * 100
        print(f"    {upos:10s} {n:6d} ({pct:5.1f}%)")

    print("\n  Output UPOS distribution:")
    for upos, n in data["out_upos"].most_common():
        pct = n / data["total_tokens"] * 100
        print(f"    {upos:10s} {n:6d} ({pct:5.1f}%)")

    print("\n  UPOS changes (raw -> output):")
    if data["upos_changes"]:
        for (old, new), n in data["upos_changes"].most_common(20):
            print(f"    {old:10s} -> {new:10s}  {n:5d}")
    else:
        print("    (none)")

    # 3. Morph features
    print(f"\n{'='*70}")
    print("3. MORPH FEATURES AUDIT")
    print(f"{'='*70}")
    print("\n  Raw features (before limit_features):")
    for feat, n in data["raw_feat_keys"].most_common():
        print(f"    {feat:25s} {n:6d}")

    print("\n  Output features (after limit_features):")
    for feat, n in data["feat_keys"].most_common():
        pct = n / data["total_tokens"] * 100
        vals = data["feat_values"][feat]
        top_vals = ", ".join(f"{v}({c})" for v, c in vals.most_common(5))
        print(f"    {feat:15s} {n:6d} ({pct:5.1f}%)  {top_vals}")

    print(f"\n  Multi-valued Gender: {data['multi_gender_count']} raw, "
          f"{data['multi_gender_resolved']} resolved (no model)")

    # 4. Lemmas
    print(f"\n{'='*70}")
    print("4. LEMMA AUDIT")
    print(f"{'='*70}")
    print("\n  Lemma changes by type:")
    for change_type, n in data["lemma_changes"].most_common():
        print(f"    {change_type:15s} {n:6d}")

    if data["lemma_case_issues"]:
        print("\n  Sample non-trivial lemma changes (not just case/uv):")
        for ex in data["lemma_case_issues"][:15]:
            print(f"    {ex}")

    if data["propn_lemma_samples"]:
        print("\n  PROPN lemma samples:")
        for ex in data["propn_lemma_samples"]:
            print(f"    {ex}")

    # 5. Deps
    print(f"\n{'='*70}")
    print("5. DEPENDENCY TAGS AUDIT")
    print(f"{'='*70}")
    print(f"\n  Non-null HEAD or DEPREL values: {data['dep_non_null']}")
    if data["dep_non_null"] == 0:
        print("  OK: All deps are null (expected for LASLA)")
    else:
        print("  WARNING: Found non-null dep values!")

    print(f"\n{'='*70}")
    print("END OF AUDIT")
    print(f"{'='*70}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path,
                        default=Path("assets/raw/LASLA"))
    parser.add_argument("--n-files", type=int, default=5)
    parser.add_argument("--n-sents", type=int, default=50)
    args = parser.parse_args()

    data = audit_files(args.input_dir, args.n_files, args.n_sents)
    print_report(data)
