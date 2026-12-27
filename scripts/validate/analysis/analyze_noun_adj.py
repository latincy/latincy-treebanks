#!/usr/bin/env python3
"""Investigate NOUN↔ADJ boundary across treebanks.

Determines whether NOUN/ADJ confusion is caused by cross-treebank
inconsistency (harmonizable) or genuine linguistic ambiguity.
"""

from collections import Counter, defaultdict
from pathlib import Path

import conllu


TREEBANKS = {
    "CIRCSE": ["train", "dev", "test"],
    "ITTB": ["train", "dev", "test"],
    "LLCT": ["train", "dev", "test"],
    "Perseus": ["train", "test"],
    "PROIEL": ["train", "dev", "test"],
    "UDante": ["train", "dev", "test"],
}


def collect_noun_adj_data(processed_dir: Path) -> dict:
    """Collect lemma-level NOUN/ADJ tagging across treebanks."""
    # lemma -> treebank -> {NOUN: count, ADJ: count}
    data = defaultdict(lambda: defaultdict(Counter))

    for treebank, splits in TREEBANKS.items():
        tb_lower = treebank.lower()
        for split in splits:
            filepath = processed_dir / f"la_{tb_lower}-ud-{split}.conllu"
            if not filepath.exists():
                continue
            with open(filepath, "r", encoding="utf-8") as f:
                sentences = conllu.parse(f.read())
            for sentence in sentences:
                for token in sentence:
                    if isinstance(token["id"], int):
                        upos = token.get("upos", "_")
                        if upos in ("NOUN", "ADJ"):
                            lemma = token.get("lemma", "_")
                            data[lemma][treebank][upos] += 1

    return data


def find_cross_treebank_inconsistencies(data: dict, min_count: int = 10):
    """Find lemmas where treebanks disagree on NOUN vs ADJ."""
    inconsistencies = []

    for lemma, tb_counts in data.items():
        if len(tb_counts) < 2:
            continue

        # Get majority tag per treebank
        tb_majority = {}
        total = 0
        for tb, counts in tb_counts.items():
            tb_total = sum(counts.values())
            total += tb_total
            noun_pct = counts.get("NOUN", 0) / tb_total if tb_total > 0 else 0
            if noun_pct > 0.7:
                tb_majority[tb] = "NOUN"
            elif noun_pct < 0.3:
                tb_majority[tb] = "ADJ"
            else:
                tb_majority[tb] = "MIXED"

        if total < min_count:
            continue

        # Check if treebanks disagree
        tags = set(tb_majority.values())
        if len(tags) > 1:
            inconsistencies.append({
                "lemma": lemma,
                "total": total,
                "treebanks": {
                    tb: {"majority": tb_majority[tb], **dict(counts)}
                    for tb, counts in tb_counts.items()
                },
            })

    return sorted(inconsistencies, key=lambda x: -x["total"])


def find_within_treebank_ambiguity(data: dict, min_count: int = 20):
    """Find lemmas that are BOTH NOUN and ADJ within a single treebank."""
    ambiguous = []

    for lemma, tb_counts in data.items():
        for tb, counts in tb_counts.items():
            noun = counts.get("NOUN", 0)
            adj = counts.get("ADJ", 0)
            total = noun + adj
            if total < min_count or noun == 0 or adj == 0:
                continue
            minority_pct = min(noun, adj) / total
            if minority_pct > 0.05:  # At least 5% minority
                ambiguous.append({
                    "lemma": lemma,
                    "treebank": tb,
                    "NOUN": noun,
                    "ADJ": adj,
                    "total": total,
                    "minority_pct": minority_pct,
                })

    return sorted(ambiguous, key=lambda x: -x["total"])


def main():
    processed_dir = Path("assets/processed")

    print("=" * 80)
    print("NOUN ↔ ADJ BOUNDARY INVESTIGATION")
    print("=" * 80)

    data = collect_noun_adj_data(processed_dir)
    total_lemmas = len(data)
    both_tags = sum(1 for l, tb in data.items()
                    if any(c.get("NOUN", 0) > 0 and c.get("ADJ", 0) > 0
                           for c in tb.values()))

    print(f"\nTotal lemmas tagged NOUN or ADJ: {total_lemmas}")
    print(f"Lemmas with both NOUN and ADJ in same treebank: {both_tags}")

    # Cross-treebank inconsistencies
    print("\n" + "=" * 80)
    print("CROSS-TREEBANK INCONSISTENCIES")
    print("Lemmas where different treebanks assign different majority tags")
    print("=" * 80)

    inconsistencies = find_cross_treebank_inconsistencies(data)

    if not inconsistencies:
        print("\nNo significant cross-treebank inconsistencies found.")
    else:
        print(f"\n{len(inconsistencies)} lemmas with cross-treebank disagreement:\n")
        for item in inconsistencies[:30]:
            print(f"\n  {item['lemma']} (total: {item['total']})")
            for tb, info in sorted(item["treebanks"].items()):
                noun = info.get("NOUN", 0)
                adj = info.get("ADJ", 0)
                print(f"    {tb:10s}: NOUN={noun:5d}  ADJ={adj:5d}  → {info['majority']}")

    # Within-treebank ambiguity
    print("\n" + "=" * 80)
    print("WITHIN-TREEBANK AMBIGUITY")
    print("Lemmas tagged as both NOUN and ADJ within a single treebank (>5% minority)")
    print("=" * 80)

    ambiguous = find_within_treebank_ambiguity(data)

    if not ambiguous:
        print("\nNo significant within-treebank ambiguity found.")
    else:
        print(f"\n{len(ambiguous)} cases of within-treebank ambiguity:\n")
        for item in ambiguous[:30]:
            minority = min(item["NOUN"], item["ADJ"])
            majority_tag = "NOUN" if item["NOUN"] > item["ADJ"] else "ADJ"
            minority_tag = "ADJ" if majority_tag == "NOUN" else "NOUN"
            print(f"  {item['lemma']:20s} [{item['treebank']:10s}]: "
                  f"{majority_tag}={max(item['NOUN'], item['ADJ']):5d}  "
                  f"{minority_tag}={minority:5d}  "
                  f"({item['minority_pct']:.1%} minority)")

    # Summary for decision-making
    print("\n" + "=" * 80)
    print("SUMMARY & RECOMMENDATION")
    print("=" * 80)

    harmonizable = [i for i in inconsistencies if i["total"] >= 20]
    print(f"\nCross-treebank inconsistencies (≥20 tokens): {len(harmonizable)}")
    if harmonizable:
        total_affected = sum(i["total"] for i in harmonizable)
        print(f"Total tokens affected: {total_affected}")
        print("\nTop candidates for harmonization:")
        for item in harmonizable[:10]:
            print(f"  {item['lemma']:20s}: {item['total']:5d} tokens across "
                  f"{len(item['treebanks'])} treebanks")


if __name__ == "__main__":
    main()
