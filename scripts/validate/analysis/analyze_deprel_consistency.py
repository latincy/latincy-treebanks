#!/usr/bin/env python3
"""Analyze dependency relation consistency across treebanks."""

from pathlib import Path
from collections import defaultdict, Counter
import conllu

def analyze_deprels(processed_dir: Path):
    """Analyze deprel usage across all treebanks."""

    treebanks = {
        "CIRCSE": ["train", "dev", "test"],
        "ITTB": ["train", "dev", "test"],
        "LLCT": ["train", "dev", "test"],
        "Perseus": ["train", "test"],
        "PROIEL": ["train", "dev", "test"],
        "UDante": ["train", "dev", "test"],
    }

    # Count deprels per treebank
    treebank_deprels = defaultdict(Counter)
    all_deprels = set()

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
                        deprel = token.get("deprel", "_")
                        treebank_deprels[treebank][deprel] += 1
                        all_deprels.add(deprel)

    # Find rare/unique deprels
    print("=" * 80)
    print("DEPREL CONSISTENCY ANALYSIS")
    print("=" * 80)

    # Count how many treebanks use each deprel
    deprel_usage = defaultdict(set)
    for treebank, counts in treebank_deprels.items():
        for deprel in counts.keys():
            deprel_usage[deprel].add(treebank)

    # Find deprels used by only 1-2 treebanks
    print("\n## RARE DEPRELS (used by 1-2 treebanks):")
    for deprel in sorted(all_deprels):
        tbs = deprel_usage[deprel]
        if len(tbs) <= 2:
            total = sum(treebank_deprels[tb][deprel] for tb in tbs)
            print(f"\n{deprel}: {len(tbs)} treebank(s), {total} instances")
            for tb in sorted(tbs):
                count = treebank_deprels[tb][deprel]
                print(f"  - {tb}: {count}")

    # Check aux vs aux:pass usage
    print("\n\n## AUX vs AUX:PASS usage:")
    for tb in sorted(treebank_deprels.keys()):
        aux_count = treebank_deprels[tb].get("aux", 0)
        aux_pass = treebank_deprels[tb].get("aux:pass", 0)
        print(f"{tb:10s}: aux={aux_count:6d}  aux:pass={aux_pass:6d}")

    # Check subtypes consistency
    print("\n\n## SUBTYPE ANALYSIS:")
    base_rels = set()
    subtyped = defaultdict(list)
    for deprel in all_deprels:
        if ":" in deprel:
            base = deprel.split(":")[0]
            base_rels.add(base)
            subtyped[base].append(deprel)

    for base in sorted(base_rels):
        variants = sorted(subtyped[base])
        print(f"\n{base}:")
        for variant in variants:
            tbs = deprel_usage[variant]
            total = sum(treebank_deprels[tb][variant] for tb in tbs)
            print(f"  {variant:25s}: {len(tbs)} treebanks, {total:6d} instances")

if __name__ == "__main__":
    processed_dir = Path("assets/processed")
    analyze_deprels(processed_dir)
