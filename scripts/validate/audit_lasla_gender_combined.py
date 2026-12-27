#!/usr/bin/env python3
"""Combined Gender resolution: H1 (proximity) + lexical (LASLA + kaikki).

Tests all three strategies together, per-token, to get the true combined
resolution rate and the irreducible residual.
"""

import json
import os
import sys
from pathlib import Path
from collections import Counter, defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parent))

from restructure.conllup import (
    parse_conllup_file, repair_broken_mwts, validate_token_ids,
    CIRCSE_OVERLAP_FILES,
)


def build_kaikki_lookup(kaikki_path: Path) -> dict[str, str]:
    """Build lemma→Gender from kaikki noun/name entries."""
    gender_map = {"masculine": "Masc", "feminine": "Fem", "neuter": "Neut"}
    lookup = {}
    with open(kaikki_path) as f:
        for line in f:
            d = json.loads(line)
            if d.get("pos") not in ("noun", "name", "pron"):
                continue
            word = d.get("word", "").replace("v", "u").replace("j", "i").lower()
            for form in d.get("forms", []):
                tags = form.get("tags", [])
                if "canonical" not in tags:
                    continue
                genders = [gender_map[t] for t in tags if t in gender_map]
                if len(genders) == 1:
                    lookup[word] = genders[0]
    return lookup


def build_lasla_lookup(files: list[Path]) -> tuple[dict, dict]:
    """Build lemma→Gender and (lemma,Case,Number)→Gender from unambiguous LASLA tokens."""
    lemma_gender = defaultdict(Counter)
    lcn_gender = defaultdict(Counter)

    for filepath in files:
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
                lemma = token.get("lemma", "")
                case = feats.get("Case", "")
                number = feats.get("Number", "")
                lemma_gender[lemma][gender] += 1
                if case and number and "," not in case and "," not in number:
                    lcn_gender[(lemma, case, number)][gender] += 1

    l1 = {}
    for lemma, counts in lemma_gender.items():
        total = sum(counts.values())
        top, top_n = counts.most_common(1)[0]
        if top_n / total > 0.6:
            l1[lemma] = top

    l2 = {}
    for key, counts in lcn_gender.items():
        total = sum(counts.values())
        top, top_n = counts.most_common(1)[0]
        if top_n / total > 0.6:
            l2[key] = top

    return l1, l2


def resolve_h1(tokens: list, idx: int, window: int = 4) -> str:
    """H1: Case+Number agreement resolution. Returns Gender or ''."""
    target = tokens[idx]
    target_feats = target.get("feats") or {}
    target_case = target_feats.get("Case", "")
    target_number = target_feats.get("Number", "")
    if not target_case or "," in target_case:
        return ""
    if not target_number or "," in target_number:
        return ""

    target_gender_set = set(target_feats.get("Gender", "").split(","))
    target_upos = target.get("upos", "")

    agree_targets = {"NOUN", "PROPN", "PRON", "NUM"}
    if target_upos in ("NOUN", "PROPN", "PRON"):
        agree_targets = {"ADJ", "DET", "VERB", "NUM"}

    for dist in range(1, window + 1):
        for direction in (-1, 1):
            j = idx + dist * direction
            if j < 0 or j >= len(tokens):
                continue
            other = tokens[j]
            if other.get("upos") not in agree_targets:
                continue
            other_feats = other.get("feats") or {}
            other_gender = other_feats.get("Gender", "")
            if not other_gender or "," in other_gender:
                continue
            other_case = other_feats.get("Case", "")
            other_number = other_feats.get("Number", "")
            if (other_case == target_case and other_number == target_number
                    and other_gender in target_gender_set):
                return other_gender
    return ""


def run(input_dir: Path, kaikki_path: Path):
    files = sorted(input_dir.glob("*.conllup"))
    files = [f for f in files if f.name not in CIRCSE_OVERLAP_FILES]

    print("Building lookups...", file=sys.stderr)
    kaikki = build_kaikki_lookup(kaikki_path)
    print(f"  Kaikki: {len(kaikki):,d} lemmas", file=sys.stderr)

    lasla_l1, lasla_l2 = build_lasla_lookup(files)
    print(f"  LASLA L1: {len(lasla_l1):,d} lemmas", file=sys.stderr)
    print(f"  LASLA L2: {len(lasla_l2):,d} entries", file=sys.stderr)

    print("\nResolving...", file=sys.stderr)

    by_upos = defaultdict(lambda: {
        "total": 0,
        "h1_only": 0,
        "lex_only": 0,
        "both": 0,
        "neither": 0,
        "any": 0,
    })
    total = 0
    agrees_first = 0
    differs_first = 0

    for fi, filepath in enumerate(files):
        if fi % 50 == 0:
            print(f"  {fi+1}/{len(files)}...", file=sys.stderr)

        sentences = parse_conllup_file(filepath)
        repair_broken_mwts(sentences)
        validate_token_ids(sentences)

        for sentence in sentences:
            tokens = [t for t in sentence["tokens"] if not t.get("_is_mwt")]

            for i, token in enumerate(tokens):
                feats = token.get("feats") or {}
                gender = feats.get("Gender", "")
                if "," not in gender:
                    continue

                total += 1
                upos = token.get("upos", "_")
                lemma = token.get("lemma", "")
                candidates = set(gender.split(","))
                stats = by_upos[upos]
                stats["total"] += 1

                # H1: proximity
                h1_gender = resolve_h1(tokens, i)

                # Lexical: try LASLA L2, then L1, then kaikki
                lex_gender = ""
                case = feats.get("Case", "")
                number = feats.get("Number", "")
                l2_g = lasla_l2.get((lemma, case, number))
                if l2_g and l2_g in candidates:
                    lex_gender = l2_g
                if not lex_gender:
                    l1_g = lasla_l1.get(lemma)
                    if l1_g and l1_g in candidates:
                        lex_gender = l1_g
                if not lex_gender:
                    norm_lemma = lemma.replace("v", "u").replace("j", "i").lower()
                    kk_g = kaikki.get(norm_lemma)
                    if kk_g and kk_g in candidates:
                        lex_gender = kk_g

                has_h1 = bool(h1_gender)
                has_lex = bool(lex_gender)

                if has_h1 and has_lex:
                    stats["both"] += 1
                    stats["any"] += 1
                elif has_h1:
                    stats["h1_only"] += 1
                    stats["any"] += 1
                elif has_lex:
                    stats["lex_only"] += 1
                    stats["any"] += 1
                else:
                    stats["neither"] += 1

                # Best resolution: prefer H1, fall back to lex
                best = h1_gender or lex_gender
                if best:
                    first_val = gender.split(",")[0]
                    if best == first_val:
                        agrees_first += 1
                    else:
                        differs_first += 1

    # Report
    print(f"\n{'='*70}")
    print("LASLA Gender Resolution: Combined H1 + Lexical")
    print(f"{'='*70}")
    print(f"Total multi-valued Gender tokens: {total:,d}")

    print(f"\n{'UPOS':>8s} {'Total':>8s} {'H1only':>8s} {'LexOnly':>8s} "
          f"{'Both':>8s} {'Any':>8s} {'Any%':>6s} {'None':>8s} {'None%':>6s}")
    print("-" * 78)

    gt = {"total": 0, "h1_only": 0, "lex_only": 0, "both": 0, "any": 0, "neither": 0}
    for upos in sorted(by_upos, key=lambda u: -by_upos[u]["total"]):
        s = by_upos[upos]
        t = s["total"]
        for k in gt:
            gt[k] += s[k]
        print(f"{upos:>8s} {t:>8,d} {s['h1_only']:>8,d} {s['lex_only']:>8,d} "
              f"{s['both']:>8,d} {s['any']:>8,d} {s['any']/t*100:>5.1f}% "
              f"{s['neither']:>8,d} {s['neither']/t*100:>5.1f}%")

    t = gt["total"]
    print("-" * 78)
    print(f"{'TOTAL':>8s} {t:>8,d} {gt['h1_only']:>8,d} {gt['lex_only']:>8,d} "
          f"{gt['both']:>8,d} {gt['any']:>8,d} {gt['any']/t*100:>5.1f}% "
          f"{gt['neither']:>8,d} {gt['neither']/t*100:>5.1f}%")

    print(f"\n--- Best resolution vs first-value ---")
    bt = agrees_first + differs_first
    if bt:
        print(f"  Agrees:  {agrees_first:,d} ({agrees_first/bt*100:.1f}%)")
        print(f"  Differs: {differs_first:,d} ({differs_first/bt*100:.1f}%)")

    print(f"\n--- Summary ---")
    print(f"  Resolvable:   {gt['any']:,d} ({gt['any']/t*100:.1f}%)")
    print(f"  Irreducible:  {gt['neither']:,d} ({gt['neither']/t*100:.1f}%)")
    print(f"  First-value would be WRONG for {differs_first:,d} of {bt:,d} resolved tokens")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=Path("assets/raw/LASLA"))
    parser.add_argument("--kaikki", type=Path, default=os.environ.get("LATINCY_KAIKKI"),
                        required="LATINCY_KAIKKI" not in os.environ,
                        help="Kaikki Latin dictionary JSONL (kaikki.org-dictionary-Latin-words.jsonl); "
                             "or set LATINCY_KAIKKI")
    args = parser.parse_args()
    run(args.input_dir, args.kaikki)
