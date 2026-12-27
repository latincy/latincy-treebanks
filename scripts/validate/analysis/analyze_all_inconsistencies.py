#!/usr/bin/env python3
"""Comprehensive cross-treebank consistency analysis for all annotation layers."""

from pathlib import Path
from collections import defaultdict, Counter
import conllu
import sys

def analyze_all_annotations(processed_dir: Path):
    """Analyze UPOS, XPOS, morphology, and deprel consistency."""

    treebanks = {
        "CIRCSE": ["train", "dev", "test"],
        "ITTB": ["train", "dev", "test"],
        "LLCT": ["train", "dev", "test"],
        "Perseus": ["train", "test"],
        "PROIEL": ["train", "dev", "test"],
        "UDante": ["train", "dev", "test"],
    }

    # Collect data
    tb_upos = defaultdict(Counter)
    tb_xpos = defaultdict(Counter)
    tb_deprels = defaultdict(Counter)
    tb_features = defaultdict(lambda: defaultdict(Counter))
    upos_xpos_combos = defaultdict(lambda: defaultdict(int))
    upos_deprel_combos = defaultdict(lambda: defaultdict(set))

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
                        upos = token.get("upos", "_")
                        xpos = token.get("xpos", "_")
                        deprel = token.get("deprel", "_")
                        feats = token.get("feats")

                        tb_upos[treebank][upos] += 1
                        tb_xpos[treebank][xpos] += 1
                        tb_deprels[treebank][deprel] += 1
                        upos_xpos_combos[treebank][f"{upos}→{xpos}"] += 1
                        upos_deprel_combos[upos][deprel].add(treebank)

                        if feats:
                            for feat_name, feat_value in feats.items():
                                tb_features[treebank][feat_name][feat_value] += 1

    print("="*80)
    print("COMPREHENSIVE CROSS-TREEBANK CONSISTENCY ANALYSIS")
    print("="*80)

    # 1. UPOS/XPOS mismatches
    print("\n## 1. UPOS/XPOS MAPPING ISSUES")
    print("-" * 80)

    # Expected 1:1 mapping
    expected_mapping = {
        "ADJ": "adjective",
        "ADP": "preposition",
        "ADV": "adverb",
        "AUX": "verb",
        "CCONJ": "conjunction",
        "DET": "determiner",
        "INTJ": "interjection",
        "NOUN": "noun",
        "NUM": "number",
        "PART": "particle",
        "PRON": "pronoun",
        "PROPN": "proper_noun",
        "PUNCT": "punc",
        "SCONJ": "conjunction",
        "VERB": "verb",
        "X": "unknown",
    }

    print("\nExpected UPOS→XPOS violations:")
    for tb in sorted(upos_xpos_combos.keys()):
        violations = []
        for combo, count in upos_xpos_combos[tb].items():
            upos, xpos = combo.split("→")
            if upos in expected_mapping and expected_mapping[upos] != xpos:
                violations.append(f"  {combo}: {count} instances")
        if violations:
            print(f"\n{tb}:")
            for v in violations:
                print(v)

    # 2. UPOS inconsistencies
    print("\n\n## 2. UPOS TAG USAGE PATTERNS")
    print("-" * 80)

    # Find UPOS tags with unusual distributions
    all_upos = set()
    for tb_counts in tb_upos.values():
        all_upos.update(tb_counts.keys())

    print("\nUPOS tags NOT used by all treebanks:")
    for upos in sorted(all_upos):
        tbs_with = [tb for tb in treebanks.keys() if tb_upos[tb][upos] > 0]
        if len(tbs_with) < 6:
            total = sum(tb_upos[tb][upos] for tb in tbs_with)
            print(f"\n{upos}: {len(tbs_with)}/6 treebanks, {total} total instances")
            for tb in tbs_with:
                print(f"  {tb}: {tb_upos[tb][upos]}")

    # 3. Morphological feature inconsistencies
    print("\n\n## 3. MORPHOLOGICAL FEATURE ISSUES")
    print("-" * 80)

    all_features = set()
    for tb_feat_dict in tb_features.values():
        all_features.update(tb_feat_dict.keys())

    print("\nFeatures with inconsistent value sets:")
    for feat in sorted(all_features):
        all_values = set()
        tb_values = {}
        for tb in treebanks.keys():
            if feat in tb_features[tb]:
                values = set(tb_features[tb][feat].keys())
                all_values.update(values)
                tb_values[tb] = values

        # Check if different treebanks use different value sets
        if len(tb_values) > 1:
            value_sets = list(set(tuple(sorted(v)) for v in tb_values.values()))
            if len(value_sets) > 1:
                print(f"\n{feat}: {len(value_sets)} different value sets")
                for tb, values in sorted(tb_values.items()):
                    print(f"  {tb}: {sorted(values)}")

    # 4. UPOS-deprel unusual patterns
    print("\n\n## 4. UPOS-DEPREL UNUSUAL PATTERNS")
    print("-" * 80)

    print("\nDeprels strongly associated with specific UPOS (check for errors):")
    for upos in sorted(upos_deprel_combos.keys()):
        deprels = upos_deprel_combos[upos]
        # Find deprels used with this UPOS by <3 treebanks
        rare_combos = [(dr, tbs) for dr, tbs in deprels.items() if len(tbs) < 3]
        if rare_combos and upos not in ["_", "X"]:
            print(f"\n{upos}:")
            for deprel, tbs in sorted(rare_combos):
                if deprel != "_":
                    print(f"  {deprel}: {sorted(tbs)}")

    # 5. AUX vs VERB confusion
    print("\n\n## 5. AUX vs VERB ANALYSIS")
    print("-" * 80)

    print("\nLemmas tagged as both AUX and VERB:")
    # This requires re-parsing to get lemmas
    lemma_pos = defaultdict(lambda: defaultdict(int))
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
                        if upos in ["AUX", "VERB"] and lemma != "_":
                            lemma_pos[lemma][upos] += 1

    for lemma in sorted(lemma_pos.keys()):
        pos_counts = lemma_pos[lemma]
        if "AUX" in pos_counts and "VERB" in pos_counts:
            aux_count = pos_counts["AUX"]
            verb_count = pos_counts["VERB"]
            total = aux_count + verb_count
            if total > 10:  # Only show significant cases
                ratio = aux_count / total if total > 0 else 0
                print(f"{lemma:15s}: AUX={aux_count:5d} ({ratio:5.1%})  VERB={verb_count:5d}")

    print("\n" + "="*80)
    print("Analysis complete. Review findings to identify harmonization needs.")
    print("="*80)

if __name__ == "__main__":
    processed_dir = Path("assets/processed")
    analyze_all_annotations(processed_dir)
