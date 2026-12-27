#!/usr/bin/env python3
"""Generate POS and XPOS tag distribution reports for UD treebanks."""

from pathlib import Path
from collections import Counter
from typing import Dict, Any
import conllu
import json
import csv
from datetime import datetime


def analyze_tags(file_path: Path) -> Dict[str, Any]:
    """Analyze POS and XPOS tags in a CoNLL-U file."""
    if not file_path.exists():
        return {}

    with open(file_path, "r", encoding="utf-8") as f:
        sentences = conllu.parse(f.read())

    total_tokens = 0
    total_sentences = len(sentences)
    upos_counts = Counter()
    xpos_counts = Counter()

    for sentence in sentences:
        for token in sentence:
            if isinstance(token, dict):
                total_tokens += 1

                upos = token.get("upos", "")
                if upos:
                    upos_counts[upos] += 1

                xpos = token.get("xpos", "")
                if xpos:
                    xpos_counts[xpos] += 1

    return {
        "total_tokens": total_tokens,
        "total_sentences": total_sentences,
        "upos_counts": dict(upos_counts),
        "xpos_counts": dict(xpos_counts),
    }


def generate_tags_report(
    processed_dir: Path = Path("assets/processed"),
    output_file: Path = Path("reports/tags_report.md"),
) -> None:
    """Generate tag distribution report."""

    results = {}

    for treebank in ["circse", "proiel"]:
        treebank_data = {}
        combined_upos = Counter()
        combined_xpos = Counter()
        total_tokens = 0
        total_sentences = 0

        for split in ["train", "dev", "test"]:
            file_path = processed_dir / f"la_{treebank}-ud-{split}.conllu"
            stats = analyze_tags(file_path)

            if stats:
                treebank_data[split] = stats
                total_tokens += stats["total_tokens"]
                total_sentences += stats["total_sentences"]

                for tag, count in stats["upos_counts"].items():
                    combined_upos[tag] += count
                for tag, count in stats["xpos_counts"].items():
                    combined_xpos[tag] += count

        results[treebank] = {
            "total_tokens": total_tokens,
            "total_sentences": total_sentences,
            "upos_counts": dict(combined_upos),
            "xpos_counts": dict(combined_xpos),
            "splits": treebank_data,
        }

    # Generate report
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Calculate totals
    total_tokens = sum(results[tb]["total_tokens"] for tb in results)
    total_sentences = sum(results[tb]["total_sentences"] for tb in results)

    # Combine all XPOS tags
    all_xpos = Counter()
    for treebank in results:
        for tag, count in results[treebank]["xpos_counts"].items():
            all_xpos[tag] += count

    report_content = f"""# UD Latin Treebanks Tag Distribution

**Generated:** {timestamp}  
**Analysis:** POS and XPOS Tag Distributions

## Overview

| Treebank | Tokens | Sentences | UPOS Tags | XPOS Tags |
|----------|--------|-----------|-----------|-----------|"""

    for treebank in ["circse", "proiel"]:
        stats = results[treebank]
        upos_count = len(stats["upos_counts"])
        xpos_count = len(stats["xpos_counts"])

        treebank_name = f"UD_Latin-{treebank.upper()}"
        report_content += f"""
| {treebank_name} | {stats["total_tokens"]:,} | {stats["total_sentences"]:,} | {upos_count} | {xpos_count} |"""

    report_content += f"""
| **Combined** | **{total_tokens:,}** | **{total_sentences:,}** | **{len(set().union(*(results[tb]["upos_counts"].keys() for tb in results)))}** | **{len(all_xpos)}** |

## UPOS Distribution

| UPOS Tag | CIRCSE | PROIEL | Combined | Percentage |
|----------|--------|--------|----------|------------|"""

    # Get all unique UPOS tags
    all_upos_tags = set()
    for treebank in results:
        all_upos_tags.update(results[treebank]["upos_counts"].keys())

    for tag in sorted(all_upos_tags):
        circse_count = results["circse"]["upos_counts"].get(tag, 0)
        proiel_count = results["proiel"]["upos_counts"].get(tag, 0)
        combined_count = circse_count + proiel_count
        percentage = (combined_count / total_tokens * 100) if total_tokens > 0 else 0

        report_content += f"""
| {tag} | {circse_count:,} | {proiel_count:,} | {combined_count:,} | {percentage:.1f}% |"""

    report_content += """

## XPOS Distribution

| XPOS Tag | CIRCSE | PROIEL | Combined |
|----------|--------|--------|----------|"""

    # Show top XPOS tags by frequency
    for tag, combined_count in all_xpos.most_common(15):
        circse_count = results["circse"]["xpos_counts"].get(tag, 0)
        proiel_count = results["proiel"]["xpos_counts"].get(tag, 0)

        report_content += f"""
| {tag} | {circse_count:,} | {proiel_count:,} | {combined_count:,} |"""

    report_content += f"""

## Tag Statistics

### UPOS Coverage
- **Total unique UPOS tags**: {len(all_upos_tags)}
- **Most frequent UPOS**: {max(all_upos_tags, key=lambda x: sum(results[tb]["upos_counts"].get(x, 0) for tb in results))}
- **CIRCSE unique tags**: {len(results["circse"]["upos_counts"])}
- **PROIEL unique tags**: {len(results["proiel"]["upos_counts"])}

### XPOS Coverage
- **Total unique XPOS tags**: {len(all_xpos)}
- **Most frequent XPOS**: {all_xpos.most_common(1)[0][0] if all_xpos else "None"}
- **CIRCSE unique tags**: {len(results["circse"]["xpos_counts"])}
- **PROIEL unique tags**: {len(results["proiel"]["xpos_counts"])}

## Summary

- **Corpus size**: {total_tokens:,} tokens across {total_sentences:,} sentences
- **Tag consistency**: {"Consistent UPOS across treebanks" if len(all_upos_tags) <= 17 else "Review UPOS tag variations"}
- **XPOS standardization**: {"Unified XPOS system implemented" if len(all_xpos) <= 20 else "Consider XPOS consolidation"}

---
*Generated from processed CoNLL-U files on {timestamp}*
"""

    # Write main report
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(report_content)

    # Export detailed data for each treebank
    for treebank in ["circse", "proiel"]:
        # JSON export
        json_file = output_file.parent / f"{treebank}_tag_distribution.json"
        with open(json_file, "w", encoding="utf-8") as f:
            json.dump(results[treebank], f, indent=2)

        # CSV export
        csv_file = output_file.parent / f"{treebank}_tag_distribution.csv"
        with open(csv_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)

            # UPOS section
            writer.writerow(["Tag Type", "Tag", "Count"])
            for tag, count in sorted(results[treebank]["upos_counts"].items()):
                writer.writerow(["UPOS", tag, count])

            # XPOS section
            for tag, count in sorted(results[treebank]["xpos_counts"].items()):
                writer.writerow(["XPOS", tag, count])

    print(f"✅ Tag distribution report generated: {output_file}")
    print(f"📊 Analyzed {total_tokens:,} tokens with {len(all_xpos)} unique XPOS tags")
    print(
        f"📁 Data exports: {output_file.parent}/{{circse,proiel}}_tag_distribution.{{json,csv}}"
    )


if __name__ == "__main__":
    generate_tags_report()
