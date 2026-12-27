#!/usr/bin/env python3
"""
Comprehensive morphological feature analysis for LatinCy treebanks.

Analyzes:
1. Which morphological features are used with which UPOS tags
2. Cross-treebank consistency of feature usage
3. Feature value distributions
4. Identifies harmonization opportunities

Goal: Create strongest, most coherent, harmonized dataset
Approach: Consistency over completeness (some info loss acceptable)
"""

import conllu
from pathlib import Path
from collections import defaultdict, Counter
import csv


def parse_feats(feats_dict):
    """Parse features dictionary into normalized format."""
    if not feats_dict:
        return {}

    # Handle both dict and OrderedDict from conllu
    if isinstance(feats_dict, dict):
        return {k: v for k, v in feats_dict.items()}
    return {}


def analyze_morphological_features():
    """Comprehensive morphological feature analysis."""

    assets_dir = Path("assets/processed")

    treebanks = {
        'PROIEL': [
            assets_dir / 'la_proiel-ud-train.conllu',
            assets_dir / 'la_proiel-ud-dev.conllu',
            assets_dir / 'la_proiel-ud-test.conllu',
        ],
        'ITTB': [
            assets_dir / 'la_ittb-ud-train.conllu',
            assets_dir / 'la_ittb-ud-dev.conllu',
            assets_dir / 'la_ittb-ud-test.conllu',
        ],
        'LLCT': [
            assets_dir / 'la_llct-ud-train.conllu',
            assets_dir / 'la_llct-ud-dev.conllu',
            assets_dir / 'la_llct-ud-test.conllu',
        ],
        'Perseus': [
            assets_dir / 'la_perseus-ud-test.conllu',
        ],
        'CIRCSE': [
            assets_dir / 'la_circse-ud-train.conllu',
            assets_dir / 'la_circse-ud-dev.conllu',
            assets_dir / 'la_circse-ud-test.conllu',
        ],
        'UDante': [
            assets_dir / 'la_udante-ud-train.conllu',
            assets_dir / 'la_udante-ud-dev.conllu',
            assets_dir / 'la_udante-ud-test.conllu',
        ],
    }

    print("=" * 80)
    print("MORPHOLOGICAL FEATURE ANALYSIS - LatinCy v3.9.0")
    print("=" * 80)
    print()

    # Data structures
    # upos -> feature -> treebank -> values
    upos_features = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))

    # treebank -> upos -> feature -> values
    treebank_upos_features = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))

    # Overall feature usage
    all_features = set()
    all_upos = set()

    print("Analyzing morphological features across treebanks...")
    print()

    for treebank_name, files in treebanks.items():
        print(f"Processing {treebank_name}...", end=" ")
        token_count = 0

        for file_path in files:
            if not file_path.exists():
                continue

            with open(file_path, 'r', encoding='utf-8') as f:
                sentences = conllu.parse(f.read())

            for sentence in sentences:
                for token in sentence:
                    if not isinstance(token['id'], int):
                        continue

                    token_count += 1
                    upos = token.get('upos', '_')
                    feats = parse_feats(token.get('feats'))

                    all_upos.add(upos)

                    for feat_name, feat_value in feats.items():
                        all_features.add(feat_name)
                        upos_features[upos][feat_name][treebank_name][feat_value] += 1
                        treebank_upos_features[treebank_name][upos][feat_name][feat_value] += 1

        print(f"{token_count:,} tokens")

    print()
    print("=" * 80)

    # Sort for consistent output
    sorted_upos = sorted(all_upos)
    sorted_features = sorted(all_features)
    sorted_treebanks = sorted(treebanks.keys())

    print(f"\nFound {len(sorted_features)} unique morphological features:")
    print(", ".join(sorted_features))
    print()

    # Generate comprehensive report
    output_dir = Path("reports/morphology")
    output_dir.mkdir(exist_ok=True, parents=True)

    # =========================================================================
    # REPORT 1: Feature usage by UPOS (which features with which tags)
    # =========================================================================

    report1 = output_dir / "feature-usage-by-upos.md"

    with open(report1, 'w', encoding='utf-8') as f:
        f.write("# Morphological Feature Usage by UPOS Tag\n\n")
        f.write("**LatinCy v3.9.0 - Pre-Morphological Harmonization**\n\n")
        f.write("This report shows which morphological features are used with which UPOS tags,\n")
        f.write("and whether usage is consistent across treebanks.\n\n")
        f.write("---\n\n")

        for upos in sorted_upos:
            if upos == '_':
                continue

            f.write(f"## {upos}\n\n")

            features_for_this_upos = upos_features.get(upos, {})

            if not features_for_this_upos:
                f.write("*No morphological features found for this UPOS tag*\n\n")
                continue

            f.write(f"**Features used**: {', '.join(sorted(features_for_this_upos.keys()))}\n\n")

            for feat_name in sorted(features_for_this_upos.keys()):
                f.write(f"### {upos} + {feat_name}\n\n")

                treebank_data = features_for_this_upos[feat_name]

                # Check consistency across treebanks
                treebanks_using = set(treebank_data.keys())
                all_treebank_set = set(sorted_treebanks)

                if treebanks_using == all_treebank_set:
                    f.write(f"**Usage**: All treebanks ✓\n\n")
                else:
                    missing = all_treebank_set - treebanks_using
                    f.write(f"**Usage**: {len(treebanks_using)}/6 treebanks\n")
                    f.write(f"**Present in**: {', '.join(sorted(treebanks_using))}\n")
                    if missing:
                        f.write(f"**Missing from**: {', '.join(sorted(missing))}\n")
                    f.write("\n")

                # Value distribution across treebanks
                f.write("**Values by treebank**:\n\n")
                f.write("| Treebank | Values (count) |\n")
                f.write("|----------|----------------|\n")

                for tb in sorted_treebanks:
                    if tb in treebank_data:
                        values = treebank_data[tb]
                        value_str = ", ".join([f"{v} ({c:,})" for v, c in values.most_common(5)])
                        if len(values) > 5:
                            value_str += f" ... ({len(values)} total)"
                        f.write(f"| {tb} | {value_str} |\n")
                    else:
                        f.write(f"| {tb} | — |\n")

                f.write("\n")

            f.write("---\n\n")

    print(f"✓ Feature usage by UPOS report: {report1}")

    # =========================================================================
    # REPORT 2: UPOS → Recommended Features Matrix
    # =========================================================================

    report2 = output_dir / "recommended-features-by-upos.md"

    with open(report2, 'w', encoding='utf-8') as f:
        f.write("# Recommended Morphological Features by UPOS Tag\n\n")
        f.write("**Goal**: Consistency over completeness for harmonization\n\n")
        f.write("Based on:\n")
        f.write("- Universal Dependencies guidelines\n")
        f.write("- Cross-treebank consistency analysis\n")
        f.write("- Gamba & Zeman harmonization approach\n\n")
        f.write("---\n\n")

        # Define recommended features per UPOS based on UD guidelines
        recommended = {
            'NOUN': ['Case', 'Gender', 'Number'],
            'PROPN': ['Case', 'Gender', 'Number'],
            'PRON': ['Case', 'Gender', 'Number', 'Person', 'PronType', 'Reflex'],
            'DET': ['Case', 'Gender', 'Number', 'PronType', 'Poss', 'Person[psor]', 'Number[psor]'],
            'ADJ': ['Case', 'Gender', 'Number', 'Degree'],
            'VERB': ['Aspect', 'Mood', 'Number', 'Person', 'Tense', 'VerbForm', 'Voice'],
            'AUX': ['Aspect', 'Mood', 'Number', 'Person', 'Tense', 'VerbForm', 'Voice'],
            'ADV': ['Degree'],
            'NUM': ['Case', 'Gender', 'Number', 'NumType'],
            'ADP': [],  # Typically no features
            'CCONJ': [],  # Typically no features
            'SCONJ': [],  # Typically no features
            'PART': [],  # Typically no features
            'INTJ': [],  # Typically no features
            'PUNCT': [],  # No features
            'X': [],  # Varies
        }

        f.write("## Recommended Feature Sets\n\n")
        f.write("| UPOS | Recommended Features |\n")
        f.write("|------|---------------------|\n")

        for upos in sorted_upos:
            if upos == '_':
                continue
            feats = recommended.get(upos, [])
            if feats:
                f.write(f"| {upos} | {', '.join(feats)} |\n")
            else:
                f.write(f"| {upos} | *(none)* |\n")

        f.write("\n---\n\n")

        f.write("## Rationale\n\n")

        f.write("### NOUN, PROPN\n")
        f.write("- **Keep**: Case, Gender, Number (core nominal inflection)\n")
        f.write("- **Drop**: Degree (if any - nouns shouldn't have comparative/superlative)\n\n")

        f.write("### PRON\n")
        f.write("- **Keep**: Case, Gender, Number, Person, PronType, Reflex\n")
        f.write("- **PronType values**: Prs, Ind, Rel, Int, Dem, Tot, Rcp\n")
        f.write("- **Following Gamba/Zeman**: Systematic PronType assignment\n\n")

        f.write("### DET\n")
        f.write("- **Keep**: Case, Gender, Number, PronType, Poss\n")
        f.write("- **Keep**: Person[psor], Number[psor] (for possessives)\n")
        f.write("- **Following Gamba/Zeman**: Possessive features\n\n")

        f.write("### ADJ\n")
        f.write("- **Keep**: Case, Gender, Number, Degree\n")
        f.write("- **Degree values**: Pos, Cmp, Sup\n")
        f.write("- **Note**: If Degree is inconsistent across treebanks, consider dropping\n\n")

        f.write("### VERB, AUX\n")
        f.write("- **Keep**: Aspect, Mood, Number, Person, Tense, VerbForm, Voice\n")
        f.write("- **Following Gamba/Zeman**: Aspect-based system for participles\n")
        f.write("- **Tense → Aspect mapping** for participles:\n")
        f.write("  - Present participle → Aspect=Imp\n")
        f.write("  - Future participle → Aspect=Prosp\n")
        f.write("  - Perfect participle → Aspect=Perf\n")
        f.write("- **Note**: May store traditional terminology in MISC\n\n")

        f.write("### ADV\n")
        f.write("- **Keep**: Degree (for adverbs that inflect: bene → melius → optime)\n")
        f.write("- **Note**: If inconsistent, consider dropping\n\n")

        f.write("### NUM\n")
        f.write("- **Keep**: Case, Gender, Number, NumType\n")
        f.write("- **NumType values**: Card, Ord, Mult, Dist\n\n")

        f.write("### Function words (ADP, CCONJ, SCONJ, PART, INTJ)\n")
        f.write("- **Keep**: *(none)*\n")
        f.write("- **Rationale**: Function words typically don't inflect\n\n")

    print(f"✓ Recommended features report: {report2}")

    # =========================================================================
    # REPORT 3: Cross-treebank feature consistency
    # =========================================================================

    report3 = output_dir / "feature-consistency-analysis.md"

    with open(report3, 'w', encoding='utf-8') as f:
        f.write("# Cross-Treebank Feature Consistency Analysis\n\n")
        f.write("Identifies features that are inconsistently used across treebanks.\n\n")
        f.write("**Harmonization strategy**: Prefer features used consistently across all/most treebanks.\n\n")
        f.write("---\n\n")

        for upos in sorted_upos:
            if upos == '_':
                continue

            features_for_this_upos = upos_features.get(upos, {})
            if not features_for_this_upos:
                continue

            f.write(f"## {upos}\n\n")

            f.write("| Feature | Treebanks Using | Consistency |\n")
            f.write("|---------|----------------|-------------|\n")

            for feat_name in sorted(features_for_this_upos.keys()):
                treebank_data = features_for_this_upos[feat_name]
                treebanks_using = set(treebank_data.keys())
                count = len(treebanks_using)

                if count == 6:
                    consistency = "✅ Universal"
                elif count >= 4:
                    consistency = "🟡 Majority"
                else:
                    consistency = "🔴 Minority"

                tb_list = ', '.join(sorted(treebanks_using))
                f.write(f"| {feat_name} | {count}/6: {tb_list} | {consistency} |\n")

            f.write("\n")

    print(f"✓ Feature consistency report: {report3}")

    # =========================================================================
    # REPORT 4: Feature value distributions (for harmonization decisions)
    # =========================================================================

    report4 = output_dir / "feature-value-distributions.csv"

    with open(report4, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['UPOS', 'Feature', 'Treebank', 'Value', 'Count', 'Percentage'])

        for upos in sorted_upos:
            if upos == '_':
                continue

            features_for_this_upos = upos_features.get(upos, {})

            for feat_name in sorted(features_for_this_upos.keys()):
                treebank_data = features_for_this_upos[feat_name]

                for tb in sorted_treebanks:
                    if tb not in treebank_data:
                        continue

                    values = treebank_data[tb]
                    total = sum(values.values())

                    for value, count in values.most_common():
                        pct = (count / total * 100) if total > 0 else 0
                        writer.writerow([upos, feat_name, tb, value, count, f"{pct:.1f}"])

    print(f"✓ Feature value distributions: {report4}")

    # =========================================================================
    # Summary
    # =========================================================================

    print()
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Total UPOS tags analyzed: {len(sorted_upos)}")
    print(f"Total morphological features found: {len(sorted_features)}")
    print()
    print("Reports generated:")
    print(f"  1. Feature usage by UPOS: {report1.name}")
    print(f"  2. Recommended features: {report2.name}")
    print(f"  3. Consistency analysis: {report3.name}")
    print(f"  4. Value distributions: {report4.name}")
    print()
    print("Next steps:")
    print("  - Review consistency analysis for harmonization opportunities")
    print("  - Implement systematic morphological harmonization (Phase 2)")
    print("  - Focus on features with ✅ Universal or 🟡 Majority usage")
    print("=" * 80)


if __name__ == '__main__':
    analyze_morphological_features()
