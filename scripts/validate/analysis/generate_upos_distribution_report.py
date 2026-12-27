#!/usr/bin/env python3
"""
Generate comprehensive UPOS distribution report across all UD Latin treebanks.

This report shows:
1. Cross-treebank UPOS distributions (rows = treebanks, columns = UPOS tags)
2. Sorted by treebank size (token count)
3. Post-harmonization validation

Output: CSV and Markdown tables for analysis and documentation.
"""

import conllu
from pathlib import Path
from collections import defaultdict, Counter
import csv


def count_tokens_and_upos(treebank_files):
    """Count total tokens and UPOS distribution for a treebank."""
    upos_counts = Counter()
    total_tokens = 0

    for file_path in treebank_files:
        if not file_path.exists():
            continue

        with open(file_path, 'r', encoding='utf-8') as f:
            sentences = conllu.parse(f.read())

        for sentence in sentences:
            for token in sentence:
                if isinstance(token['id'], int):  # Skip multiword tokens
                    total_tokens += 1
                    upos = token.get('upos', '_')
                    upos_counts[upos] += 1

    return total_tokens, upos_counts


def generate_upos_report():
    """Generate comprehensive UPOS distribution report."""

    assets_dir = Path("assets/processed")

    # Define all treebanks with their files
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

    print("Analyzing UPOS distributions across treebanks...")
    print("=" * 80)

    # Collect data for all treebanks
    treebank_data = {}
    all_upos_tags = set()

    for name, files in treebanks.items():
        total_tokens, upos_counts = count_tokens_and_upos(files)
        treebank_data[name] = {
            'total': total_tokens,
            'upos_counts': upos_counts,
        }
        all_upos_tags.update(upos_counts.keys())
        print(f"✓ {name}: {total_tokens:,} tokens")

    # Sort treebanks by size (descending)
    sorted_treebanks = sorted(
        treebank_data.items(),
        key=lambda x: x[1]['total'],
        reverse=True
    )

    # Sort UPOS tags alphabetically
    sorted_upos = sorted(all_upos_tags)

    print(f"\nFound {len(sorted_upos)} unique UPOS tags: {', '.join(sorted_upos)}")
    print("=" * 80)

    # Generate CSV report
    csv_output = Path("reports/upos-distribution-report.csv")
    csv_output.parent.mkdir(exist_ok=True)

    with open(csv_output, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)

        # Header row
        header = ['Treebank', 'Total_Tokens'] + sorted_upos
        writer.writerow(header)

        # Data rows
        for name, data in sorted_treebanks:
            total = data['total']
            upos_counts = data['upos_counts']

            row = [name, total]
            for upos in sorted_upos:
                count = upos_counts.get(upos, 0)
                row.append(count)

            writer.writerow(row)

    print(f"✓ CSV report saved to: {csv_output}")

    # Generate Markdown table
    md_output = Path("reports/upos-distribution-report.md")

    with open(md_output, 'w', encoding='utf-8') as f:
        f.write("# UPOS Distribution Report - LatinCy v3.9.0\n")
        f.write("## Cross-Treebank UPOS Tag Frequencies (Post-Harmonization)\n\n")
        f.write(f"**Generated**: 2025-11-26\n")
        f.write(f"**Status**: After systematic harmonization of 26,899+ tokens\n\n")
        f.write("---\n\n")

        f.write("## Summary Statistics\n\n")
        f.write("| Treebank | Total Tokens | % of Corpus |\n")
        f.write("|----------|-------------:|------------:|\n")

        total_corpus = sum(data['total'] for _, data in sorted_treebanks)

        for name, data in sorted_treebanks:
            total = data['total']
            pct = (total / total_corpus) * 100
            f.write(f"| {name} | {total:,} | {pct:.1f}% |\n")

        f.write(f"| **TOTAL** | **{total_corpus:,}** | **100.0%** |\n\n")

        f.write("---\n\n")
        f.write("## UPOS Distribution by Treebank\n\n")
        f.write("**Rows**: Treebanks sorted by size (largest first)\n")
        f.write("**Columns**: UPOS tags (alphabetical)\n")
        f.write("**Values**: Token counts\n\n")

        # Create markdown table
        header_row = "| Treebank | Total |"
        separator_row = "|----------|------:|"

        for upos in sorted_upos:
            header_row += f" {upos} |"
            separator_row += "-----:|"

        f.write(header_row + "\n")
        f.write(separator_row + "\n")

        for name, data in sorted_treebanks:
            total = data['total']
            upos_counts = data['upos_counts']

            row = f"| {name} | {total:,} |"
            for upos in sorted_upos:
                count = upos_counts.get(upos, 0)
                row += f" {count:,} |"

            f.write(row + "\n")

        f.write("\n---\n\n")
        f.write("## UPOS Distribution by Treebank (Percentages)\n\n")
        f.write("**Values**: Percentage of treebank tokens with each UPOS tag\n\n")

        # Percentage table
        f.write(header_row + "\n")
        f.write(separator_row + "\n")

        for name, data in sorted_treebanks:
            total = data['total']
            upos_counts = data['upos_counts']

            row = f"| {name} | 100.0% |"
            for upos in sorted_upos:
                count = upos_counts.get(upos, 0)
                pct = (count / total * 100) if total > 0 else 0
                row += f" {pct:.1f}% |"

            f.write(row + "\n")

        f.write("\n---\n\n")
        f.write("## Harmonization Impact - Key Tags\n\n")
        f.write("### PRON (Pronouns)\n\n")
        f.write("After harmonization: *nihil*, *nemo*, *quisquis*, *ecquis*, *aliquis* → PRON\n\n")

        f.write("| Treebank | PRON Count | % of Treebank |\n")
        f.write("|----------|----------:|-------------:|\n")

        for name, data in sorted_treebanks:
            total = data['total']
            pron_count = data['upos_counts'].get('PRON', 0)
            pct = (pron_count / total * 100) if total > 0 else 0
            f.write(f"| {name} | {pron_count:,} | {pct:.1f}% |\n")

        f.write("\n### DET (Determiners)\n\n")
        f.write("After harmonization: Indefinite determiners + totality determiners → DET\n\n")

        f.write("| Treebank | DET Count | % of Treebank |\n")
        f.write("|----------|----------:|-------------:|\n")

        for name, data in sorted_treebanks:
            total = data['total']
            det_count = data['upos_counts'].get('DET', 0)
            pct = (det_count / total * 100) if total > 0 else 0
            f.write(f"| {name} | {det_count:,} | {pct:.1f}% |\n")

        f.write("\n### PART (Particles)\n\n")
        f.write("After harmonization: Discourse particles (*autem*, *igitur*, *enim*, etc.) → PART\n\n")

        f.write("| Treebank | PART Count | % of Treebank |\n")
        f.write("|----------|----------:|-------------:|\n")

        for name, data in sorted_treebanks:
            total = data['total']
            part_count = data['upos_counts'].get('PART', 0)
            pct = (part_count / total * 100) if total > 0 else 0
            f.write(f"| {name} | {part_count:,} | {pct:.1f}% |\n")

        f.write("\n---\n\n")
        f.write("## Notes\n\n")
        f.write("- **Post-harmonization**: This report reflects systematic harmonization completed in v3.9.0\n")
        f.write("- **26,899+ tokens harmonized** across 6 categories\n")
        f.write("- **Key changes**:\n")
        f.write("  - Indefinite pronouns → PRON (1,544 tokens)\n")
        f.write("  - Aliquis/aliqui context-aware (4,556 tokens)\n")
        f.write("  - Personal pronouns lemma normalization (3,107 tokens)\n")
        f.write("  - Indefinite determiners → DET (371 tokens)\n")
        f.write("  - Totality determiners → DET (396 tokens)\n")
        f.write("  - Discourse particles → PART (20,476 tokens)\n")
        f.write("- See `SYSTEMATIC-HARMONIZATION-COMPLETE.md` for detailed analysis\n")

    print(f"✓ Markdown report saved to: {md_output}")

    # Generate console summary
    print("\n" + "=" * 80)
    print("UPOS DISTRIBUTION SUMMARY")
    print("=" * 80)
    print(f"Total corpus size: {total_corpus:,} tokens")
    print(f"Number of treebanks: {len(sorted_treebanks)}")
    print(f"UPOS tags found: {len(sorted_upos)}")
    print("\nTreebanks by size:")
    for name, data in sorted_treebanks:
        total = data['total']
        pct = (total / total_corpus) * 100
        print(f"  {name:10s}: {total:>9,} tokens ({pct:5.1f}%)")

    print("\nTop 10 most frequent UPOS tags (corpus-wide):")
    corpus_upos = Counter()
    for name, data in sorted_treebanks:
        corpus_upos.update(data['upos_counts'])

    for upos, count in corpus_upos.most_common(10):
        pct = (count / total_corpus) * 100
        print(f"  {upos:6s}: {count:>9,} tokens ({pct:5.1f}%)")

    print("=" * 80)


if __name__ == '__main__':
    generate_upos_report()
