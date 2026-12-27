#!/usr/bin/env python3
"""
Analyze UPOS tag distribution per lemma across treebanks.

Data-driven approach to identify cross-treebank annotation inconsistencies:
- For each lemma, show UPOS distribution in each treebank
- Flag lemmas where treebanks have significantly different dominant tags
- Distinguish between:
  * Annotation inconsistency: Same lemma, different tags across treebanks
  * Linguistic variation: Same lemma, multiple tags within treebanks (context-dependent)
"""

import sys
from pathlib import Path
from collections import defaultdict, Counter
import conllu


def analyze_lemma_upos_distributions(processed_dir: Path, min_frequency: int = 10):
    """
    Build complete lemma -> treebank -> UPOS distribution table.

    Args:
        processed_dir: Directory with processed CoNLL-U files
        min_frequency: Only analyze lemmas appearing at least this many times total

    Returns:
        Dict of lemma -> treebank -> UPOS -> count
    """

    # Structure: lemma -> treebank -> upos -> count
    lemma_distributions = defaultdict(lambda: defaultdict(Counter))

    # Track total counts for filtering
    lemma_totals = Counter()

    for conllu_file in sorted(processed_dir.glob("la_*.conllu")):
        # Extract treebank name (e.g., "PROIEL" from "la_proiel-ud-train.conllu")
        treebank = conllu_file.stem.split("_")[1].split("-")[0].upper()

        with open(conllu_file, "r", encoding="utf-8") as f:
            sentences = conllu.parse(f.read())

        for sentence in sentences:
            for token in sentence:
                if not isinstance(token.get("id"), int):
                    continue

                lemma = token.get("lemma")
                upos = token.get("upos")

                if lemma and upos:
                    lemma_distributions[lemma][treebank][upos] += 1
                    lemma_totals[lemma] += 1

    # Filter to high-frequency lemmas only
    filtered = {
        lemma: tb_dist
        for lemma, tb_dist in lemma_distributions.items()
        if lemma_totals[lemma] >= min_frequency
    }

    return filtered, lemma_totals


def calculate_divergence(lemma_dist):
    """
    Calculate how much treebanks diverge in their UPOS usage for a lemma.

    Returns:
        - num_distinct_dominant_tags: Number of different "dominant" tags across treebanks
        - max_variation: Maximum variation within any single treebank (0-1)
        - cross_treebank_inconsistency: Are different treebanks using different dominant tags?
    """

    # For each treebank, find the dominant tag
    treebank_dominant_tags = {}
    treebank_variation = {}

    for treebank, upos_counts in lemma_dist.items():
        total = sum(upos_counts.values())
        if total == 0:
            continue

        # Find dominant tag (most frequent)
        dominant_tag, dominant_count = upos_counts.most_common(1)[0]
        treebank_dominant_tags[treebank] = dominant_tag

        # Calculate variation (what % is NOT the dominant tag)
        variation = 1.0 - (dominant_count / total)
        treebank_variation[treebank] = variation

    # Count unique dominant tags across treebanks
    unique_dominant_tags = set(treebank_dominant_tags.values())
    num_distinct_dominant = len(unique_dominant_tags)

    # Maximum variation within any treebank
    max_variation = max(treebank_variation.values()) if treebank_variation else 0.0

    # Cross-treebank inconsistency: different treebanks use different dominant tags
    cross_tb_inconsistency = num_distinct_dominant > 1

    return num_distinct_dominant, max_variation, cross_tb_inconsistency, treebank_dominant_tags


def print_distribution_table(lemma, tb_dist, totals, show_details=True):
    """Print formatted distribution table for a lemma."""

    # Get all treebanks and UPOS tags
    all_treebanks = sorted(tb_dist.keys())
    all_upos = set()
    for upos_counts in tb_dist.values():
        all_upos.update(upos_counts.keys())
    all_upos = sorted(all_upos)

    # Calculate statistics
    num_distinct, max_var, is_inconsistent, dominant_tags = calculate_divergence(tb_dist)

    total_count = sum(sum(counts.values()) for counts in tb_dist.values())

    print(f"\n{'=' * 120}")
    print(f"LEMMA: {lemma}")
    print(f"Total instances: {total_count}")
    print(f"Treebanks: {len(all_treebanks)} | UPOS tags: {len(all_upos)}")

    # Flag inconsistencies
    if is_inconsistent:
        print(f"⚠️  CROSS-TREEBANK INCONSISTENCY: {num_distinct} different dominant tags across treebanks")
        print(f"   Dominant tags by treebank: {dominant_tags}")
    else:
        print(f"✅ CONSISTENT: All treebanks use same dominant tag ({list(dominant_tags.values())[0] if dominant_tags else 'N/A'})")

    if max_var > 0.1:
        print(f"   Within-treebank variation: {max_var*100:.1f}% (context-dependent usage)")

    if not show_details:
        return

    print(f"\n{'-' * 120}")
    print(f"Per-Treebank Distribution:")
    print(f"{'-' * 120}")

    # Print table header
    header = f"{'Treebank':<15}"
    for upos in all_upos:
        header += f" | {upos:>8}"
    header += " | Total | Dominant"
    print(header)
    print("-" * 120)

    # Print each treebank's distribution
    for tb in all_treebanks:
        upos_counts = tb_dist[tb]
        tb_total = sum(upos_counts.values())

        row = f"{tb:<15}"
        for upos in all_upos:
            count = upos_counts.get(upos, 0)
            if count > 0:
                pct = count / tb_total * 100
                row += f" | {count:4d} ({pct:4.1f}%)"
            else:
                row += f" | {'':>12}"

        # Add total and dominant tag
        dominant = dominant_tags.get(tb, "N/A")
        row += f" | {tb_total:5d} | {dominant}"
        print(row)


def generate_inconsistency_report(lemma_dists, lemma_totals, output_path: Path):
    """Generate comprehensive report of annotation inconsistencies."""

    # Categorize lemmas
    high_priority = []  # Cross-treebank inconsistent, high frequency
    medium_priority = []  # Cross-treebank inconsistent, medium frequency
    context_dependent = []  # High within-treebank variation
    consistent = []  # No issues

    for lemma, tb_dist in lemma_dists.items():
        total = lemma_totals[lemma]
        num_distinct, max_var, is_inconsistent, dominant_tags = calculate_divergence(tb_dist)

        category_data = {
            'lemma': lemma,
            'total': total,
            'num_distinct': num_distinct,
            'max_var': max_var,
            'is_inconsistent': is_inconsistent,
            'dominant_tags': dominant_tags,
            'tb_dist': tb_dist
        }

        if is_inconsistent:
            if total >= 100:
                high_priority.append(category_data)
            else:
                medium_priority.append(category_data)
        elif max_var > 0.2:  # More than 20% variation within treebanks
            context_dependent.append(category_data)
        else:
            consistent.append(category_data)

    # Sort by frequency
    high_priority.sort(key=lambda x: x['total'], reverse=True)
    medium_priority.sort(key=lambda x: x['total'], reverse=True)
    context_dependent.sort(key=lambda x: x['max_var'], reverse=True)

    # Write report
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("=" * 120 + "\n")
        f.write("Cross-Treebank UPOS Annotation Inconsistency Report\n")
        f.write("=" * 120 + "\n")
        f.write(f"\nAnalyzed {len(lemma_dists)} lemmas with ≥10 total instances\n")
        f.write(f"\nCategories:\n")
        f.write(f"  - HIGH PRIORITY inconsistencies: {len(high_priority)} lemmas (≥100 instances, cross-treebank variation)\n")
        f.write(f"  - MEDIUM PRIORITY inconsistencies: {len(medium_priority)} lemmas (<100 instances, cross-treebank variation)\n")
        f.write(f"  - Context-dependent usage: {len(context_dependent)} lemmas (high within-treebank variation)\n")
        f.write(f"  - Consistent: {len(consistent)} lemmas (no issues)\n")

        # HIGH PRIORITY
        f.write("\n\n" + "=" * 120 + "\n")
        f.write("HIGH PRIORITY: Cross-Treebank Inconsistencies (≥100 instances)\n")
        f.write("=" * 120 + "\n")
        f.write("These require harmonization review - same lemma tagged differently across treebanks\n\n")

        for item in high_priority[:50]:  # Top 50
            f.write(f"\n{item['lemma']:20s} (n={item['total']:5d}): {item['num_distinct']} different dominant tags\n")
            f.write(f"  Dominant by treebank: {item['dominant_tags']}\n")

            # Show distribution summary
            all_upos = set()
            for upos_counts in item['tb_dist'].values():
                all_upos.update(upos_counts.keys())
            f.write(f"  UPOS tags used: {', '.join(sorted(all_upos))}\n")

        # MEDIUM PRIORITY
        f.write("\n\n" + "=" * 120 + "\n")
        f.write("MEDIUM PRIORITY: Cross-Treebank Inconsistencies (10-99 instances)\n")
        f.write("=" * 120 + "\n")

        for item in medium_priority[:30]:  # Top 30
            f.write(f"\n{item['lemma']:20s} (n={item['total']:5d}): {item['num_distinct']} different dominant tags\n")
            f.write(f"  Dominant by treebank: {item['dominant_tags']}\n")

        # CONTEXT-DEPENDENT
        f.write("\n\n" + "=" * 120 + "\n")
        f.write("Context-Dependent Usage (High Within-Treebank Variation)\n")
        f.write("=" * 120 + "\n")
        f.write("These show legitimate linguistic variation - multiple tags within same treebank\n")
        f.write("DO NOT harmonize unless specific contexts show inconsistency\n\n")

        for item in context_dependent[:20]:  # Top 20
            f.write(f"\n{item['lemma']:20s} (n={item['total']:5d}): max variation = {item['max_var']*100:.1f}%\n")
            f.write(f"  Dominant by treebank: {item['dominant_tags']}\n")

    return high_priority, medium_priority, context_dependent, consistent


def main():
    """Run lemma UPOS distribution analysis."""

    print("=" * 120)
    print("Lemma UPOS Distribution Analysis - Data-Driven Inconsistency Detection")
    print("=" * 120)

    processed_dir = Path(__file__).parent.parent / "assets" / "processed"

    if not processed_dir.exists():
        print(f"\n❌ Processed directory not found: {processed_dir}")
        return 1

    print("\nPhase 1: Collecting UPOS distributions for all lemmas...")
    lemma_dists, lemma_totals = analyze_lemma_upos_distributions(processed_dir, min_frequency=10)

    print(f"✓ Analyzed {len(lemma_dists)} lemmas with ≥10 total instances")

    # Generate comprehensive report
    print("\nPhase 2: Generating inconsistency report...")
    report_path = Path(__file__).parent.parent / "reports" / "lemma_upos_inconsistencies.txt"
    report_path.parent.mkdir(exist_ok=True)

    high_pri, med_pri, context_dep, consistent = generate_inconsistency_report(
        lemma_dists, lemma_totals, report_path
    )

    print(f"✓ Report saved to: {report_path}")

    # Print summary of top inconsistencies
    print("\n" + "=" * 120)
    print("TOP 10 HIGH-PRIORITY INCONSISTENCIES")
    print("=" * 120)

    for item in high_pri[:10]:
        print_distribution_table(
            item['lemma'],
            item['tb_dist'],
            lemma_totals,
            show_details=True
        )

    print("\n" + "=" * 120)
    print("SUMMARY")
    print("=" * 120)
    print(f"\nHIGH PRIORITY: {len(high_pri)} lemmas need harmonization review")
    print(f"MEDIUM PRIORITY: {len(med_pri)} lemmas may need review")
    print(f"CONTEXT-DEPENDENT: {len(context_dep)} lemmas show legitimate variation (DO NOT force harmonize)")
    print(f"CONSISTENT: {len(consistent)} lemmas are already consistent")
    print(f"\nFull report: {report_path}")
    print("=" * 120)

    return 0


if __name__ == "__main__":
    sys.exit(main())
