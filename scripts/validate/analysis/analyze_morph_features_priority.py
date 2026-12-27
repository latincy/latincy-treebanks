#!/usr/bin/env python3
"""
Morphological Feature Priority Analysis for Harmonization

Creates an impact-based ranking of morphological features to guide
harmonization work. Prioritizes features by:
1. High frequency (affects many tokens)
2. High variance across treebanks (needs harmonization)
3. Cross-treebank inconsistencies (same lemma, different features)

Output: reports/morphological_feature_priority.md
"""

import conllu
from pathlib import Path
from collections import defaultdict, Counter
import statistics


def parse_feats(feats_dict):
    """Parse features dictionary into normalized format."""
    if not feats_dict:
        return {}
    if isinstance(feats_dict, dict):
        return {k: v for k, v in feats_dict.items()}
    return {}


def analyze_priority():
    """Generate priority-based analysis for morphological harmonization."""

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
    print("MORPHOLOGICAL FEATURE PRIORITY ANALYSIS")
    print("Impact-based ranking for systematic harmonization")
    print("=" * 80)
    print()

    # Data structures
    # feature -> total_count
    feature_counts = Counter()

    # feature -> treebank -> count
    feature_treebank_counts = defaultdict(lambda: defaultdict(int))

    # feature -> upos -> treebank -> count
    feature_upos_treebank = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))

    # lemma -> feature -> treebank -> values (for inconsistency detection)
    lemma_feature_values = defaultdict(lambda: defaultdict(lambda: defaultdict(set)))

    # UPOS tag counts per treebank
    upos_treebank_counts = defaultdict(lambda: defaultdict(int))

    # Targeted features from Gamba & Zeman methodology
    target_features = {'PronType', 'Aspect', 'Tense', 'VerbForm', 'Degree', 'NumType'}

    print("Loading and analyzing treebanks...")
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
                    lemma = token.get('lemma', '_')
                    feats = parse_feats(token.get('feats'))

                    upos_treebank_counts[upos][treebank_name] += 1

                    for feat_name, feat_value in feats.items():
                        feature_counts[feat_name] += 1
                        feature_treebank_counts[feat_name][treebank_name] += 1
                        feature_upos_treebank[feat_name][upos][treebank_name] += 1

                        # Track lemma-feature combinations for inconsistency detection
                        if feat_name in target_features:
                            lemma_feature_values[lemma][feat_name][treebank_name].add(feat_value)

        print(f"{token_count:,} tokens")

    print()
    print("=" * 80)
    print()

    # Calculate metrics for each feature
    feature_metrics = []

    for feature in sorted(feature_counts.keys()):
        total_count = feature_counts[feature]
        treebanks_using = len(feature_treebank_counts[feature])

        # Calculate variance in usage across treebanks
        tb_counts = list(feature_treebank_counts[feature].values())
        if len(tb_counts) > 1:
            variance = statistics.variance(tb_counts)
            stdev = statistics.stdev(tb_counts)
            coefficient_of_variation = (stdev / statistics.mean(tb_counts)) * 100 if statistics.mean(tb_counts) > 0 else 0
        else:
            variance = 0
            stdev = 0
            coefficient_of_variation = 0

        # Consistency score: 6/6 treebanks = high, 1/6 = low
        consistency_score = treebanks_using / 6.0

        # Impact score: combines frequency and need for harmonization
        # High frequency + low consistency = high priority
        # High frequency + high consistency but targeted = medium priority
        frequency_weight = total_count / 1000  # Normalize
        inconsistency_weight = (1 - consistency_score) * 10

        # Boost for Gamba & Zeman targeted features
        target_boost = 5 if feature in target_features else 0

        impact_score = (frequency_weight * 0.4) + (inconsistency_weight * 0.4) + (target_boost * 0.2)

        feature_metrics.append({
            'feature': feature,
            'total_count': total_count,
            'treebanks_using': treebanks_using,
            'variance': variance,
            'coefficient_of_variation': coefficient_of_variation,
            'consistency_score': consistency_score,
            'impact_score': impact_score,
            'is_target': feature in target_features,
        })

    # Sort by impact score (highest first)
    feature_metrics.sort(key=lambda x: x['impact_score'], reverse=True)

    # Detect cross-treebank inconsistencies for target features
    inconsistencies = {}

    for lemma, features in lemma_feature_values.items():
        for feature, treebank_values in features.items():
            # Check if this lemma has different feature values across treebanks
            all_values = set()
            for values in treebank_values.values():
                all_values.update(values)

            if len(all_values) > 1:  # Inconsistent
                if feature not in inconsistencies:
                    inconsistencies[feature] = []
                inconsistencies[feature].append({
                    'lemma': lemma,
                    'treebank_values': dict(treebank_values),
                    'all_values': all_values,
                })

    # Generate report
    output_file = Path("reports/morphological_feature_priority.md")

    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("# Morphological Feature Priority Analysis\n\n")
        f.write("**LatinCy v3.9.0 - Systematic Harmonization Roadmap**\n\n")
        f.write("Features ranked by harmonization impact:\n")
        f.write("- **High impact**: High frequency + needs harmonization\n")
        f.write("- **Target features** (Gamba & Zeman): PronType, Aspect, Tense, VerbForm, Degree, NumType\n\n")
        f.write("---\n\n")

        f.write("## Priority Ranking\n\n")
        f.write("| Rank | Feature | Impact | Frequency | Treebanks | Consistency | Notes |\n")
        f.write("|------|---------|--------|-----------|-----------|-------------|-------|\n")

        for rank, metrics in enumerate(feature_metrics[:20], 1):  # Top 20
            feat = metrics['feature']
            impact = metrics['impact_score']
            freq = metrics['total_count']
            tb_count = metrics['treebanks_using']
            consistency = metrics['consistency_score']

            # Consistency label
            if consistency == 1.0:
                cons_label = "✅ All"
            elif consistency >= 0.67:
                cons_label = "🟡 Most"
            else:
                cons_label = "🔴 Few"

            # Notes
            notes = []
            if metrics['is_target']:
                notes.append("🎯 Target")
            if feat in inconsistencies:
                notes.append(f"{len(inconsistencies[feat])} conflicts")
            note_str = ", ".join(notes) if notes else "—"

            f.write(f"| {rank} | **{feat}** | {impact:.1f} | {freq:,} | {tb_count}/6 | {cons_label} | {note_str} |\n")

        f.write("\n---\n\n")

        # Target features deep dive
        f.write("## Target Features (Gamba & Zeman Methodology)\n\n")
        f.write("These features require systematic harmonization following Gamba & Zeman patterns.\n\n")

        for feat in sorted(target_features):
            metrics = next((m for m in feature_metrics if m['feature'] == feat), None)
            if not metrics:
                continue

            f.write(f"### {feat}\n\n")
            f.write(f"- **Frequency**: {metrics['total_count']:,} occurrences\n")
            f.write(f"- **Coverage**: {metrics['treebanks_using']}/6 treebanks\n")
            f.write(f"- **Impact Score**: {metrics['impact_score']:.1f}\n")

            if feat in inconsistencies:
                conflicts = inconsistencies[feat]
                f.write(f"- **Cross-treebank conflicts**: {len(conflicts)} lemmas\n\n")

                f.write("**Example conflicts** (first 5):\n\n")
                for conflict in conflicts[:5]:
                    lemma = conflict['lemma']
                    tb_vals = conflict['treebank_values']
                    f.write(f"- `{lemma}`: ")
                    val_strs = [f"{tb}={', '.join(sorted(vals))}" for tb, vals in sorted(tb_vals.items())]
                    f.write(", ".join(val_strs))
                    f.write("\n")
                f.write("\n")
            else:
                f.write("- **Cross-treebank conflicts**: None detected\n\n")

            # UPOS distribution
            f.write("**UPOS distribution**:\n\n")
            upos_data = feature_upos_treebank[feat]
            f.write("| UPOS | Total | Treebanks |\n")
            f.write("|------|-------|----------|\n")

            for upos in sorted(upos_data.keys()):
                total = sum(upos_data[upos].values())
                tb_count = len(upos_data[upos])
                f.write(f"| {upos} | {total:,} | {tb_count}/6 |\n")

            f.write("\n")

        f.write("---\n\n")

        # Harmonization recommendations
        f.write("## Harmonization Recommendations\n\n")
        f.write("### Phase 1: High-Priority Target Features (Days 1-7)\n\n")

        high_priority = [m for m in feature_metrics if m['is_target'] and m['impact_score'] > 3.0]
        for m in high_priority:
            f.write(f"- **{m['feature']}**: {m['total_count']:,} occurrences, {m['treebanks_using']}/6 treebanks\n")

        f.write("\n### Phase 2: Medium-Priority Target Features (Days 8-10)\n\n")

        medium_priority = [m for m in feature_metrics if m['is_target'] and m['impact_score'] <= 3.0]
        for m in medium_priority:
            f.write(f"- **{m['feature']}**: {m['total_count']:,} occurrences, {m['treebanks_using']}/6 treebanks\n")

        f.write("\n### Phase 3: Validation (Days 11-14)\n\n")
        f.write("- Run comprehensive consistency checks\n")
        f.write("- Validate harmonization against Gamba & Zeman patterns\n")
        f.write("- Generate comparison reports\n")
        f.write("- Export harmonized treebanks to corpus/\n\n")

        f.write("---\n\n")

        # All features table
        f.write("## All Features (Complete List)\n\n")
        f.write("| Rank | Feature | Frequency | Treebanks | CV% | Impact |\n")
        f.write("|------|---------|-----------|-----------|-----|--------|\n")

        for rank, metrics in enumerate(feature_metrics, 1):
            f.write(f"| {rank} | {metrics['feature']} | {metrics['total_count']:,} | "
                   f"{metrics['treebanks_using']}/6 | {metrics['coefficient_of_variation']:.1f}% | "
                   f"{metrics['impact_score']:.1f} |\n")

        f.write("\n")

    print(f"✅ Priority analysis report: {output_file}")
    print()
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Total features analyzed: {len(feature_metrics)}")
    print(f"Target features (Gamba & Zeman): {len([m for m in feature_metrics if m['is_target']])}")
    print()

    print("Top 5 priorities:")
    for rank, metrics in enumerate(feature_metrics[:5], 1):
        target_marker = "🎯 " if metrics['is_target'] else "   "
        print(f"  {rank}. {target_marker}{metrics['feature']}: "
              f"{metrics['total_count']:,} occurrences, impact={metrics['impact_score']:.1f}")

    print()
    print("Next step: Review reports/morphological_feature_priority.md")
    print("=" * 80)


if __name__ == '__main__':
    analyze_priority()
