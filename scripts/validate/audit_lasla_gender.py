#!/usr/bin/env python3
"""Analyze how far syntactic-context heuristics can resolve LASLA multi-valued Gender.

LASLA annotates 207K tokens with multi-valued Gender (e.g., Fem,Masc).
These are real morphological ambiguities. Without deps, we try proximity-
based agreement heuristics to resolve them.

Heuristics tested:
  H1. Case+Number agreement: find nearest token in window with same
      Case+Number and unambiguous Gender. Adjectives agree with nouns.
  H2. Same-Case agreement (relax Number): for when Number also multi-valued
  H3. Sentence majority vote: most common unambiguous Gender in sentence
  H4. PROPN lexical lookup: proper nouns have inherent Gender

Reports resolution rate per heuristic, per UPOS, with accuracy estimate
by checking if multiple heuristics agree.
"""

import sys
from pathlib import Path
from collections import Counter, defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parent))

from restructure.conllup import (
    parse_conllup_file, repair_broken_mwts, validate_token_ids,
    CIRCSE_OVERLAP_FILES,
)


def get_case_number(feats: dict) -> tuple:
    """Extract (Case, Number) from feats, returning None for missing/multi-valued."""
    if not feats:
        return (None, None)
    case = feats.get("Case")
    number = feats.get("Number")
    # Multi-valued counts as None for matching
    if case and "," in case:
        case = None
    if number and "," in number:
        number = None
    return (case, number)


def get_gender(feats: dict) -> str:
    """Get Gender, empty string if missing."""
    if not feats:
        return ""
    return feats.get("Gender", "")


def is_unambiguous_gender(gender: str) -> bool:
    return gender in ("Fem", "Masc", "Neut")


def resolve_by_agreement(tokens: list, idx: int, window: int = 4) -> dict:
    """Try to resolve multi-valued Gender at tokens[idx] using nearby agreement.

    Returns dict with resolution attempts:
      h1_resolved: bool, h1_gender: str (Case+Number match in window)
      h2_resolved: bool, h2_gender: str (Case-only match in window)
      h3_resolved: bool, h3_gender: str (sentence majority)
      h1_distance: int (how far the agreeing token was)
    """
    target = tokens[idx]
    target_feats = target.get("feats") or {}
    target_case, target_number = get_case_number(target_feats)
    target_gender_set = set(target_feats.get("Gender", "").split(","))
    target_upos = target.get("upos", "")

    result = {
        "h1_resolved": False, "h1_gender": "",
        "h2_resolved": False, "h2_gender": "",
        "h3_resolved": False, "h3_gender": "",
        "h1_distance": 0,
    }

    # Agreement-compatible UPOS pairs:
    # ADJ/DET agree with NOUN/PROPN/PRON
    # VERB (participle) agrees with NOUN/PROPN/PRON
    # NOUN can agree with ADJ/DET
    agree_targets = {"NOUN", "PROPN", "PRON", "NUM"}
    if target_upos in ("NOUN", "PROPN", "PRON"):
        agree_targets = {"ADJ", "DET", "VERB", "NUM"}

    # H1: Case+Number agreement in window
    # Search outward from target (nearest first)
    for dist in range(1, window + 1):
        for direction in (-1, 1):
            j = idx + dist * direction
            if j < 0 or j >= len(tokens):
                continue
            other = tokens[j]
            if other.get("upos") not in agree_targets:
                continue
            other_feats = other.get("feats") or {}
            other_case, other_number = get_case_number(other_feats)
            other_gender = get_gender(other_feats)

            if not is_unambiguous_gender(other_gender):
                continue
            if other_gender not in target_gender_set:
                continue  # not in candidate set

            # H1: exact Case+Number match
            if (not result["h1_resolved"]
                    and target_case and target_number
                    and other_case == target_case
                    and other_number == target_number):
                result["h1_resolved"] = True
                result["h1_gender"] = other_gender
                result["h1_distance"] = dist

            # H2: Case-only match (relax Number)
            if (not result["h2_resolved"]
                    and target_case
                    and other_case == target_case):
                result["h2_resolved"] = True
                result["h2_gender"] = other_gender

    # H3: Sentence majority vote
    gender_votes = Counter()
    for t in tokens:
        g = get_gender(t.get("feats") or {})
        if is_unambiguous_gender(g):
            gender_votes[g] += 1
    if gender_votes:
        top_gender, top_count = gender_votes.most_common(1)[0]
        if top_gender in target_gender_set:
            result["h3_resolved"] = True
            result["h3_gender"] = top_gender

    return result


def run_audit(input_dir: Path, n_files: int = 0, max_sents: int = 0):
    files = sorted(input_dir.glob("*.conllup"))
    files = [f for f in files if f.name not in CIRCSE_OVERLAP_FILES]
    if n_files > 0:
        files = files[:n_files]

    total_multi = 0
    by_upos = defaultdict(lambda: {
        "total": 0,
        "h1": 0, "h2": 0, "h3": 0,
        "h1_h2_agree": 0,
        "h1_h3_agree": 0,
        "all_agree": 0,
    })

    # Track h1 resolution distances
    h1_distances = Counter()

    # Track what the multi-valued genders look like
    gender_combos = Counter()

    # Track h1 vs first-value agreement
    h1_matches_first = 0
    h1_differs_first = 0

    # Window sizes to test
    window_results = {2: 0, 4: 0, 6: 0, 8: 0}

    for fi, filepath in enumerate(files):
        if fi % 30 == 0:
            print(f"  Processing {fi+1}/{len(files)}...", file=sys.stderr)

        sentences = parse_conllup_file(filepath)
        repair_broken_mwts(sentences)
        validate_token_ids(sentences)

        if max_sents > 0:
            sentences = sentences[:max_sents]

        for sentence in sentences:
            tokens = [t for t in sentence["tokens"] if not t.get("_is_mwt")]

            for i, token in enumerate(tokens):
                feats = token.get("feats") or {}
                gender = feats.get("Gender", "")
                if "," not in gender:
                    continue

                total_multi += 1
                upos = token.get("upos", "_")
                gender_combos[gender] += 1
                stats = by_upos[upos]
                stats["total"] += 1

                res = resolve_by_agreement(tokens, i, window=4)

                if res["h1_resolved"]:
                    stats["h1"] += 1
                    h1_distances[res["h1_distance"]] += 1

                    # Does H1 agree with naive first-value?
                    first_val = gender.split(",")[0]
                    if res["h1_gender"] == first_val:
                        h1_matches_first += 1
                    else:
                        h1_differs_first += 1

                if res["h2_resolved"]:
                    stats["h2"] += 1

                if res["h3_resolved"]:
                    stats["h3"] += 1

                # Agreement between heuristics
                if res["h1_resolved"] and res["h2_resolved"]:
                    if res["h1_gender"] == res["h2_gender"]:
                        stats["h1_h2_agree"] += 1
                if res["h1_resolved"] and res["h3_resolved"]:
                    if res["h1_gender"] == res["h3_gender"]:
                        stats["h1_h3_agree"] += 1
                if res["h1_resolved"] and res["h2_resolved"] and res["h3_resolved"]:
                    if (res["h1_gender"] == res["h2_gender"] == res["h3_gender"]):
                        stats["all_agree"] += 1

                # Test different window sizes for H1
                for w in window_results:
                    r = resolve_by_agreement(tokens, i, window=w)
                    if r["h1_resolved"]:
                        window_results[w] += 1

    # --- Report ---
    print(f"\n{'='*70}")
    print("LASLA Multi-Valued Gender: Heuristic Resolution Analysis")
    print(f"{'='*70}")
    print(f"Total multi-valued Gender tokens: {total_multi:,}")
    print(f"Files analyzed: {len(files)}")

    print(f"\n--- Gender combo distribution ---")
    for combo, n in gender_combos.most_common(10):
        pct = n / total_multi * 100
        print(f"  {combo:20s} {n:7,d} ({pct:5.1f}%)")

    print(f"\n--- Resolution by UPOS ---")
    print(f"{'UPOS':>8s} {'Total':>8s} {'H1(C+N)':>8s} {'H1%':>6s} "
          f"{'H2(C)':>8s} {'H2%':>6s} {'H3(Maj)':>8s} {'H3%':>6s}")
    print("-" * 70)

    totals = {"total": 0, "h1": 0, "h2": 0, "h3": 0}
    for upos in sorted(by_upos, key=lambda u: -by_upos[u]["total"]):
        s = by_upos[upos]
        t = s["total"]
        totals["total"] += t
        totals["h1"] += s["h1"]
        totals["h2"] += s["h2"]
        totals["h3"] += s["h3"]
        print(f"{upos:>8s} {t:>8,d} {s['h1']:>8,d} {s['h1']/t*100:>5.1f}% "
              f"{s['h2']:>8,d} {s['h2']/t*100:>5.1f}% "
              f"{s['h3']:>8,d} {s['h3']/t*100:>5.1f}%")

    t = totals["total"]
    print("-" * 70)
    print(f"{'TOTAL':>8s} {t:>8,d} {totals['h1']:>8,d} {totals['h1']/t*100:>5.1f}% "
          f"{totals['h2']:>8,d} {totals['h2']/t*100:>5.1f}% "
          f"{totals['h3']:>8,d} {totals['h3']/t*100:>5.1f}%")

    print(f"\n--- H1 resolution distance ---")
    for dist in sorted(h1_distances):
        n = h1_distances[dist]
        print(f"  Distance {dist}: {n:,d} tokens")

    print(f"\n--- H1 window size sensitivity ---")
    for w, n in sorted(window_results.items()):
        pct = n / total_multi * 100
        print(f"  Window {w}: {n:,d} resolved ({pct:.1f}%)")

    print(f"\n--- H1 vs naive first-value ---")
    h1_total = h1_matches_first + h1_differs_first
    if h1_total > 0:
        print(f"  H1 agrees with first-value:  {h1_matches_first:,d} ({h1_matches_first/h1_total*100:.1f}%)")
        print(f"  H1 differs from first-value: {h1_differs_first:,d} ({h1_differs_first/h1_total*100:.1f}%)")
        print(f"  → {h1_differs_first:,d} tokens where context-based resolution")
        print(f"    gives a DIFFERENT answer than blind first-value")

    print(f"\n--- Cross-heuristic agreement (confidence signal) ---")
    agree_h1_h2 = sum(s["h1_h2_agree"] for s in by_upos.values())
    agree_h1_h3 = sum(s["h1_h3_agree"] for s in by_upos.values())
    agree_all = sum(s["all_agree"] for s in by_upos.values())
    h1_total_resolved = totals["h1"]
    if h1_total_resolved:
        print(f"  H1+H2 agree: {agree_h1_h2:,d} / {h1_total_resolved:,d} ({agree_h1_h2/h1_total_resolved*100:.1f}%)")
        print(f"  H1+H3 agree: {agree_h1_h3:,d} / {h1_total_resolved:,d} ({agree_h1_h3/h1_total_resolved*100:.1f}%)")
        print(f"  All 3 agree: {agree_all:,d} / {h1_total_resolved:,d} ({agree_all/h1_total_resolved*100:.1f}%)")

    # Residual: what can't be resolved by any heuristic?
    any_resolved = sum(1 for u in by_upos.values()
                       for _ in range(u["h1"]))  # crude
    # Better: per-token tracking would need refactoring; approximate from H2
    unresolved = total_multi - totals["h2"]
    print(f"\n--- Residual ---")
    print(f"  Unresolved by H2 (most permissive): {unresolved:,d} ({unresolved/total_multi*100:.1f}%)")
    print(f"  These tokens have no nearby agreement-compatible token with")
    print(f"  unambiguous Gender and matching Case.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=Path("assets/raw/LASLA"))
    parser.add_argument("--n-files", type=int, default=0,
                        help="Limit to first N files (0=all)")
    parser.add_argument("--max-sents", type=int, default=0,
                        help="Limit sentences per file (0=all)")
    args = parser.parse_args()
    run_audit(args.input_dir, args.n_files, args.max_sents)
