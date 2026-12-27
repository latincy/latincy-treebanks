#!/usr/bin/env python3
"""Cascading Gender resolution: resolve NOUNs lexically, then use them as
anchors for proximity agreement on ADJ/DET/VERB.

Iterative approach:
  Round 0: Start with all unambiguous tokens as Gender sources
  Round 1: Resolve NOUNs/PROPNs via kaikki + LASLA self-bootstrap
  Round 2: Re-run H1 with newly resolved NOUNs as additional sources
  Round 3: Re-run H1 again (tokens resolved in round 2 become sources)
  ... until convergence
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


def build_kaikki_noun_lookup(kaikki_path: Path) -> dict[str, str]:
    """Build lemma->Gender from kaikki for nouns/names/pronouns only."""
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


def build_lasla_lookups(files: list[Path]) -> tuple[dict, dict]:
    """Build lemma->Gender and (lemma,Case,Number)->Gender from unambiguous tokens."""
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


def resolve_lexical(token: dict, candidates: set,
                    lasla_l1: dict, lasla_l2: dict,
                    kaikki: dict) -> str:
    """Try lexical resolution: LASLA L2 -> L1 -> kaikki."""
    feats = token.get("feats") or {}
    lemma = token.get("lemma", "")
    case = feats.get("Case", "")
    number = feats.get("Number", "")

    l2_g = lasla_l2.get((lemma, case, number))
    if l2_g and l2_g in candidates:
        return l2_g

    l1_g = lasla_l1.get(lemma)
    if l1_g and l1_g in candidates:
        return l1_g

    norm = lemma.replace("v", "u").replace("j", "i").lower()
    kk_g = kaikki.get(norm)
    if kk_g and kk_g in candidates:
        return kk_g

    return ""


def resolve_h1(tokens: list, idx: int, resolved: dict, window: int = 4) -> str:
    """H1 with resolved tokens as additional sources.

    resolved: dict mapping token index -> resolved Gender
    """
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

            # Use either original unambiguous Gender or previously resolved
            other_gender = other_feats.get("Gender", "")
            if "," in other_gender:
                # Check if this token was resolved in a previous round
                other_gender = resolved.get(j, "")
            if not other_gender:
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
    kaikki = build_kaikki_noun_lookup(kaikki_path)
    lasla_l1, lasla_l2 = build_lasla_lookups(files)
    print(f"  Kaikki nouns: {len(kaikki):,d}, LASLA L1: {len(lasla_l1):,d}, "
          f"LASLA L2: {len(lasla_l2):,d}", file=sys.stderr)

    # Load all sentences into memory for iterative resolution
    print("Loading corpus...", file=sys.stderr)
    all_data = []  # list of (tokens, multi_indices)
    total_multi = 0

    for fi, filepath in enumerate(files):
        if fi % 50 == 0:
            print(f"  {fi+1}/{len(files)}...", file=sys.stderr)
        sentences = parse_conllup_file(filepath)
        repair_broken_mwts(sentences)
        validate_token_ids(sentences)
        for sentence in sentences:
            tokens = [t for t in sentence["tokens"] if not t.get("_is_mwt")]
            multi_indices = []
            for i, t in enumerate(tokens):
                feats = t.get("feats") or {}
                if "," in feats.get("Gender", ""):
                    multi_indices.append(i)
                    total_multi += 1
            if multi_indices:
                all_data.append((tokens, multi_indices))

    print(f"\nTotal multi-valued: {total_multi:,d} across {len(all_data):,d} sentences",
          file=sys.stderr)

    # Iterative resolution
    # Global resolved: (sentence_idx, token_idx) -> Gender
    resolved_global = {}  # (sent_idx, tok_idx) -> Gender
    round_stats = []

    for round_num in range(6):
        newly_resolved = 0
        by_upos = Counter()
        by_method = Counter()

        for si, (tokens, multi_indices) in enumerate(all_data):
            # Build per-sentence resolved dict
            sent_resolved = {
                ti: resolved_global[(si, ti)]
                for ti in range(len(tokens))
                if (si, ti) in resolved_global
            }

            for ti in multi_indices:
                if (si, ti) in resolved_global:
                    continue  # already resolved

                token = tokens[ti]
                feats = token.get("feats") or {}
                candidates = set(feats.get("Gender", "").split(","))
                upos = token.get("upos", "")

                gender = ""

                # Round 0+: Always try lexical for NOUN/PROPN
                if upos in ("NOUN", "PROPN"):
                    gender = resolve_lexical(token, candidates,
                                             lasla_l1, lasla_l2, kaikki)
                    if gender:
                        by_method["lexical"] += 1

                # All rounds: try H1 (with resolved tokens as sources)
                if not gender:
                    gender = resolve_h1(tokens, ti, sent_resolved)
                    if gender:
                        by_method["h1"] += 1

                # Round 0 only: also try lexical for non-NOUN/PROPN
                if not gender and round_num == 0:
                    gender = resolve_lexical(token, candidates,
                                             lasla_l1, lasla_l2, kaikki)
                    if gender:
                        by_method["lexical"] += 1

                if gender:
                    resolved_global[(si, ti)] = gender
                    sent_resolved[ti] = gender
                    newly_resolved += 1
                    by_upos[upos] += 1

        total_resolved = len(resolved_global)
        round_stats.append({
            "round": round_num,
            "newly": newly_resolved,
            "cumulative": total_resolved,
            "by_upos": dict(by_upos),
            "by_method": dict(by_method),
        })

        print(f"  Round {round_num}: +{newly_resolved:,d} "
              f"(cumulative {total_resolved:,d}, "
              f"{total_resolved/total_multi*100:.1f}%)",
              file=sys.stderr)

        if newly_resolved == 0:
            break

    # Final report
    print(f"\n{'='*70}")
    print("Cascading Gender Resolution Results")
    print(f"{'='*70}")
    print(f"Total multi-valued: {total_multi:,d}")

    for rs in round_stats:
        r = rs["round"]
        print(f"\n  Round {r}: +{rs['newly']:,d} newly resolved "
              f"(cumulative: {rs['cumulative']:,d}, "
              f"{rs['cumulative']/total_multi*100:.1f}%)")
        if rs["by_upos"]:
            upos_str = ", ".join(f"{u}({n:,d})" for u, n in
                                 sorted(rs["by_upos"].items(), key=lambda x: -x[1]))
            print(f"    By UPOS: {upos_str}")
        if rs["by_method"]:
            method_str = ", ".join(f"{m}({n:,d})" for m, n in
                                   sorted(rs["by_method"].items(), key=lambda x: -x[1]))
            print(f"    By method: {method_str}")

    final_resolved = len(resolved_global)
    residual = total_multi - final_resolved

    # Count residual by UPOS
    residual_upos = Counter()
    for si, (tokens, multi_indices) in enumerate(all_data):
        for ti in multi_indices:
            if (si, ti) not in resolved_global:
                residual_upos[tokens[ti].get("upos", "_")] += 1

    print(f"\n--- Final ---")
    print(f"  Resolved:    {final_resolved:,d} ({final_resolved/total_multi*100:.1f}%)")
    print(f"  Irreducible: {residual:,d} ({residual/total_multi*100:.1f}%)")

    print(f"\n  Irreducible by UPOS:")
    for upos, n in residual_upos.most_common():
        pct = n / residual * 100
        print(f"    {upos:8s} {n:7,d} ({pct:5.1f}%)")

    # Check: what does first-value do for the resolved set?
    agrees = 0
    differs = 0
    for si, (tokens, multi_indices) in enumerate(all_data):
        for ti in multi_indices:
            if (si, ti) not in resolved_global:
                continue
            feats = tokens[ti].get("feats") or {}
            first = feats.get("Gender", "").split(",")[0]
            if resolved_global[(si, ti)] == first:
                agrees += 1
            else:
                differs += 1

    print(f"\n  Resolved tokens vs first-value fallback:")
    bt = agrees + differs
    print(f"    Agrees:  {agrees:,d} ({agrees/bt*100:.1f}%)")
    print(f"    Differs: {differs:,d} ({differs/bt*100:.1f}%)")
    print(f"    → First-value would be WRONG on {differs:,d} tokens")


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
