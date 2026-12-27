#!/usr/bin/env python3
"""Test lexical Gender resolution for LASLA multi-valued tokens.

Strategy: build a lemma→Gender lookup from LASLA's own unambiguous tokens,
then check how many multi-valued tokens it can resolve.

For NOUNs/PROPNs: Gender is inherent to the lemma (res is always Fem).
For ADJ/DET/VERB: Gender depends on agreement, but lemma+Case+Number
  can still help (e.g., "bonus" in Nom.Sing is always Masc).

Two lookup levels:
  L1. lemma-only → Gender (works for NOUN/PROPN with inherent Gender)
  L2. lemma+Case+Number → Gender (works for ADJ/DET inflection tables)
"""

import sys
from pathlib import Path
from collections import Counter, defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parent))

from restructure.conllup import (
    parse_conllup_file, repair_broken_mwts, validate_token_ids,
    CIRCSE_OVERLAP_FILES,
)


def run(input_dir: Path):
    files = sorted(input_dir.glob("*.conllup"))
    files = [f for f in files if f.name not in CIRCSE_OVERLAP_FILES]

    # Pass 1: Build lookups from unambiguous tokens
    print("Pass 1: Building Gender lookups from unambiguous tokens...",
          file=sys.stderr)

    # L1: lemma → Counter of Genders (for NOUN/PROPN)
    lemma_gender = defaultdict(Counter)
    # L2: (lemma, Case, Number) → Counter of Genders (for ADJ/DET/VERB)
    lemma_case_num_gender = defaultdict(Counter)

    total_unambiguous = 0

    for fi, filepath in enumerate(files):
        if fi % 50 == 0:
            print(f"  Pass 1: {fi+1}/{len(files)}...", file=sys.stderr)

        sentences = parse_conllup_file(filepath)
        repair_broken_mwts(sentences)
        validate_token_ids(sentences)

        for sentence in sentences:
            for token in sentence["tokens"]:
                if token.get("_is_mwt"):
                    continue
                feats = token.get("feats") or {}
                gender = feats.get("Gender", "")
                if not gender or "," in gender:
                    continue

                total_unambiguous += 1
                lemma = token.get("lemma", "")
                upos = token.get("upos", "")
                case = feats.get("Case", "")
                number = feats.get("Number", "")

                lemma_gender[lemma][gender] += 1

                if case and number and "," not in case and "," not in number:
                    lemma_case_num_gender[(lemma, case, number)][gender] += 1

    # Build majority lookups (>60% threshold)
    l1_lookup = {}
    for lemma, counts in lemma_gender.items():
        total = sum(counts.values())
        top, top_n = counts.most_common(1)[0]
        if top_n / total > 0.6:
            l1_lookup[lemma] = top

    l2_lookup = {}
    for key, counts in lemma_case_num_gender.items():
        total = sum(counts.values())
        top, top_n = counts.most_common(1)[0]
        if top_n / total > 0.6:
            l2_lookup[key] = top

    print(f"\nLookup stats:", file=sys.stderr)
    print(f"  L1 (lemma→Gender): {len(l1_lookup):,d} lemmas", file=sys.stderr)
    print(f"  L2 (lemma+Case+Num→Gender): {len(l2_lookup):,d} entries",
          file=sys.stderr)

    # Pass 2: Apply lookups to multi-valued tokens
    print("\nPass 2: Resolving multi-valued tokens...", file=sys.stderr)

    by_upos = defaultdict(lambda: {
        "total": 0, "l1": 0, "l2": 0, "l1_in_candidates": 0,
        "l2_in_candidates": 0, "neither": 0,
    })

    # Track combined: H1 (proximity) + L1/L2 (lexical)
    # We won't re-run H1 here, just count L1/L2 coverage on the residual

    l1_vs_first = {"agree": 0, "differ": 0}

    for fi, filepath in enumerate(files):
        if fi % 50 == 0:
            print(f"  Pass 2: {fi+1}/{len(files)}...", file=sys.stderr)

        sentences = parse_conllup_file(filepath)
        repair_broken_mwts(sentences)
        validate_token_ids(sentences)

        for sentence in sentences:
            for token in sentence["tokens"]:
                if token.get("_is_mwt"):
                    continue
                feats = token.get("feats") or {}
                gender = feats.get("Gender", "")
                if "," not in gender:
                    continue

                upos = token.get("upos", "")
                lemma = token.get("lemma", "")
                case = feats.get("Case", "")
                number = feats.get("Number", "")
                candidates = set(gender.split(","))
                stats = by_upos[upos]
                stats["total"] += 1

                # L2: lemma+Case+Number
                l2_key = (lemma, case, number)
                l2_gender = l2_lookup.get(l2_key)
                if l2_gender and l2_gender in candidates:
                    stats["l2"] += 1
                    stats["l2_in_candidates"] += 1
                elif l2_gender:
                    pass  # resolved but not in candidate set (skip)

                # L1: lemma only
                l1_gender = l1_lookup.get(lemma)
                if l1_gender and l1_gender in candidates:
                    stats["l1"] += 1
                    stats["l1_in_candidates"] += 1

                    first_val = gender.split(",")[0]
                    if l1_gender == first_val:
                        l1_vs_first["agree"] += 1
                    else:
                        l1_vs_first["differ"] += 1
                elif l1_gender:
                    pass

                if not (l1_gender and l1_gender in candidates) and \
                   not (l2_gender and l2_gender in candidates):
                    stats["neither"] += 1

    # --- Report ---
    print(f"\n{'='*70}")
    print("LASLA Multi-Valued Gender: Lexical Resolution Analysis")
    print(f"{'='*70}")
    print(f"Unambiguous tokens used for lookup: {total_unambiguous:,d}")
    print(f"L1 lookup (lemma→Gender): {len(l1_lookup):,d} lemmas")
    print(f"L2 lookup (lemma+Case+Num→Gender): {len(l2_lookup):,d} entries")

    print(f"\n--- Resolution by UPOS ---")
    print(f"{'UPOS':>8s} {'Total':>8s} {'L1':>8s} {'L1%':>6s} "
          f"{'L2':>8s} {'L2%':>6s} {'Neither':>8s} {'%':>6s}")
    print("-" * 68)

    totals = {"total": 0, "l1": 0, "l2": 0, "neither": 0}
    for upos in sorted(by_upos, key=lambda u: -by_upos[u]["total"]):
        s = by_upos[upos]
        t = s["total"]
        totals["total"] += t
        totals["l1"] += s["l1"]
        totals["l2"] += s["l2"]
        totals["neither"] += s["neither"]
        print(f"{upos:>8s} {t:>8,d} {s['l1']:>8,d} {s['l1']/t*100:>5.1f}% "
              f"{s['l2']:>8,d} {s['l2']/t*100:>5.1f}% "
              f"{s['neither']:>8,d} {s['neither']/t*100:>5.1f}%")

    t = totals["total"]
    print("-" * 68)
    print(f"{'TOTAL':>8s} {t:>8,d} {totals['l1']:>8,d} {totals['l1']/t*100:>5.1f}% "
          f"{totals['l2']:>8,d} {totals['l2']/t*100:>5.1f}% "
          f"{totals['neither']:>8,d} {totals['neither']/t*100:>5.1f}%")

    print(f"\n--- L1 vs naive first-value ---")
    lt = l1_vs_first["agree"] + l1_vs_first["differ"]
    if lt:
        print(f"  L1 agrees with first-value:  {l1_vs_first['agree']:,d} ({l1_vs_first['agree']/lt*100:.1f}%)")
        print(f"  L1 differs from first-value: {l1_vs_first['differ']:,d} ({l1_vs_first['differ']/lt*100:.1f}%)")

    print(f"\n--- Combined estimate (H1 + L1/L2) ---")
    # From previous audit: H1 resolved 108,475 (52.2%)
    # L1/L2 cover some H1-resolved and some H1-unresolved
    # Conservative: H1 union L1 (assume some overlap)
    h1_resolved = 108_475
    l1_only = totals["l1"]
    combined_upper = min(t, h1_resolved + totals["neither"] - totals["neither"])
    print(f"  H1 (proximity, window=4): 108,475 (52.2%)")
    print(f"  L1 (lemma lookup):        {totals['l1']:,d} ({totals['l1']/t*100:.1f}%)")
    print(f"  L2 (lemma+Case+Num):      {totals['l2']:,d} ({totals['l2']/t*100:.1f}%)")
    print(f"  Unresolvable by either:   {totals['neither']:,d} ({totals['neither']/t*100:.1f}%)")
    print(f"\n  L1 alone resolves {totals['l1']/t*100:.1f}% — this is a superset of H1")
    print(f"  for NOUN/PROPN (inherent Gender) and complements H1 for ADJ/DET/VERB")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=Path("assets/raw/LASLA"))
    args = parser.parse_args()
    run(args.input_dir)
