#!/usr/bin/env python3
"""Find lemmas/constructions tagged inconsistently across treebanks."""

from pathlib import Path
from collections import defaultdict
import conllu

def analyze_cross_treebank_consistency(processed_dir: Path):
    """Find lemmas tagged with different UPOS/deprels across treebanks."""

    treebanks = {
        "CIRCSE": ["train", "dev", "test"],
        "ITTB": ["train", "dev", "test"],
        "LLCT": ["train", "dev", "test"],
        "Perseus": ["train", "test"],
        "PROIEL": ["train", "dev", "test"],
        "UDante": ["train", "dev", "test"],
    }

    # Collect lemma+context → UPOS/deprel patterns
    lemma_upos = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    lemma_deprel = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    lemma_upos_deprel = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))

    for treebank, splits in treebanks.items():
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
                        lemma = token.get("lemma", "_")
                        upos = token.get("upos", "_")
                        deprel = token.get("deprel", "_")

                        if lemma != "_":
                            lemma_upos[lemma][treebank][upos] += 1
                            lemma_deprel[lemma][treebank][deprel] += 1
                            lemma_upos_deprel[lemma][treebank][f"{upos}:{deprel}"] += 1

    print("=" * 80)
    print("CROSS-TREEBANK INCONSISTENCY ANALYSIS")
    print("=" * 80)

    # Find lemmas with inconsistent UPOS across treebanks
    print("\n## LEMMAS WITH INCONSISTENT UPOS TAGGING")
    print("-" * 80)

    inconsistent_lemmas = []
    for lemma, tb_data in lemma_upos.items():
        if len(tb_data) < 2:  # Skip if only in 1 treebank
            continue

        all_upos = set()
        for upos_counts in tb_data.values():
            all_upos.update(upos_counts.keys())

        if len(all_upos) > 1:  # Multiple UPOS tags
            # Calculate which UPOS is dominant per treebank
            tb_dominant = {}
            for tb, upos_counts in tb_data.items():
                total = sum(upos_counts.values())
                dominant = max(upos_counts.items(), key=lambda x: x[1])
                tb_dominant[tb] = (dominant[0], dominant[1], total)

            # Check if different treebanks use different dominant tags
            dominant_tags = set(v[0] for v in tb_dominant.values())
            if len(dominant_tags) > 1:
                total_occurrences = sum(v[2] for v in tb_dominant.values())
                if total_occurrences >= 10:  # Only show significant cases
                    inconsistent_lemmas.append((lemma, tb_dominant, total_occurrences))

    # Sort by total occurrences (most important first)
    inconsistent_lemmas.sort(key=lambda x: x[2], reverse=True)

    for lemma, tb_dominant, total in inconsistent_lemmas[:20]:  # Top 20
        print(f"\n{lemma} ({total} total occurrences):")
        for tb, (upos, count, tb_total) in sorted(tb_dominant.items()):
            pct = count / tb_total * 100 if tb_total > 0 else 0
            print(f"  {tb:10s}: {upos:6s} {count:5d}/{tb_total:5d} ({pct:5.1f}%)")

    # Find specific constructions with inconsistent tagging
    print("\n\n## SPECIFIC CONSTRUCTIONS WITH INCONSISTENT TAGGING")
    print("-" * 80)

    # Check specific high-impact lemmas
    important_lemmas = ["sum", "habeo", "eo", "possum", "debeo", "facio", "dico"]

    for lemma in important_lemmas:
        if lemma in lemma_upos_deprel:
            tb_data = lemma_upos_deprel[lemma]
            if len(tb_data) < 2:
                continue

            all_patterns = set()
            for patterns in tb_data.values():
                all_patterns.update(patterns.keys())

            if len(all_patterns) > 3:  # Multiple patterns
                print(f"\n{lemma}:")
                # Show top patterns per treebank
                for tb in sorted(tb_data.keys()):
                    patterns = tb_data[tb]
                    total = sum(patterns.values())
                    top3 = sorted(patterns.items(), key=lambda x: x[1], reverse=True)[:3]
                    print(f"  {tb:10s} (n={total:4d}):", end="")
                    for pattern, count in top3:
                        pct = count / total * 100
                        print(f" {pattern}={count}({pct:.0f}%)", end="")
                    print()

if __name__ == "__main__":
    processed_dir = Path("assets/processed")
    analyze_cross_treebank_consistency(processed_dir)
