#!/usr/bin/env python3
"""Generate qualitative feature reports for UD treebanks."""

from pathlib import Path
from typing import Dict, Any
import conllu
from datetime import datetime


def analyze_features(file_path: Path) -> Dict[str, Any]:
    """Analyze qualitative features in a CoNLL-U file."""
    if not file_path.exists():
        return {}

    with open(file_path, "r", encoding="utf-8") as f:
        sentences = conllu.parse(f.read())

    total_sentences = len(sentences)
    end_punct_count = 0
    u_count = 0
    v_count = 0
    greek_count = 0

    for sentence in sentences:
        # Check end punctuation
        if sentence and len(sentence) > 0:
            last_token = sentence[-1]
            if last_token.get("upos") == "PUNCT":
                end_punct_count += 1

        for token in sentence:
            if isinstance(token, dict):
                form = token.get("form", "").lower()

                # U/V analysis
                if "u" in form:
                    u_count += 1
                if "v" in form:
                    v_count += 1

                # Greek text detection
                if any(ord(c) > 880 and ord(c) < 1024 for c in form):
                    greek_count += 1

    return {
        "total_sentences": total_sentences,
        "end_punct_count": end_punct_count,
        "end_punct_coverage": end_punct_count / total_sentences
        if total_sentences > 0
        else 0,
        "u_count": u_count,
        "v_count": v_count,
        "greek_count": greek_count,
    }


def generate_features_report(
    raw_dir: Path = Path("assets/raw"),
    output_file: Path = Path("reports/features_report.md"),
) -> None:
    """Generate feature analysis report."""

    results = {}

    for treebank in ["circse", "proiel"]:
        treebank_data = {}
        total_stats = {
            "total_sentences": 0,
            "end_punct_count": 0,
            "u_count": 0,
            "v_count": 0,
            "greek_count": 0,
            "end_punct_coverage": 0.0,
        }

        for split in ["train", "dev", "test"]:
            file_path = (
                raw_dir
                / f"UD_Latin-{treebank.upper()}"
                / f"la_{treebank}-ud-{split}.conllu"
            )
            stats = analyze_features(file_path)

            if stats:
                treebank_data[split] = stats
                for key in total_stats:
                    total_stats[key] += stats.get(key, 0)

        # Calculate combined coverage
        if total_stats["total_sentences"] > 0:
            total_stats["end_punct_coverage"] = (
                total_stats["end_punct_count"] / total_stats["total_sentences"]
            )

        results[treebank] = total_stats

    # Generate report
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    report_content = f"""# UD Latin Treebanks Feature Analysis

**Generated:** {timestamp}  
**Analysis:** Qualitative Features from Raw Data

## Feature Summary

| Treebank | End Punctuation | U/V Normalization | Greek Text |
|----------|----------------|------------------|------------|"""

    for treebank in ["circse", "proiel"]:
        stats = results[treebank]

        # End punctuation status
        end_punct = "✅" if stats["end_punct_coverage"] > 0.95 else "❌"

        # U/V normalization status
        if stats["v_count"] == 0:
            uv_norm = "✅ (u-form only)"
        elif stats["u_count"] == 0:
            uv_norm = "✅ (v-form only)"
        elif stats["v_count"] > stats["u_count"] * 3:
            uv_norm = "✅ (mostly v-form)"
        else:
            uv_norm = "❌ (mixed forms)"

        # Greek text
        greek_status = f"{stats['greek_count']:,} tokens"

        treebank_name = f"UD_Latin-{treebank.upper()}"
        report_content += f"""
| {treebank_name} | {end_punct} | {uv_norm} | {greek_status} |"""

    report_content += """

## Detailed Analysis

### End Punctuation Coverage
"""

    for treebank in ["circse", "proiel"]:
        stats = results[treebank]
        coverage_pct = stats["end_punct_coverage"] * 100
        report_content += f"""
- **{treebank.upper()}**: {stats["end_punct_count"]:,}/{stats["total_sentences"]:,} sentences ({coverage_pct:.1f}%)"""

    report_content += """

### U/V Distribution
"""

    for treebank in ["circse", "proiel"]:
        stats = results[treebank]
        total_uv = stats["u_count"] + stats["v_count"]
        u_pct = (stats["u_count"] / total_uv * 100) if total_uv > 0 else 0
        v_pct = (stats["v_count"] / total_uv * 100) if total_uv > 0 else 0
        report_content += f"""
- **{treebank.upper()}**: {stats["u_count"]:,} u-forms ({u_pct:.1f}%), {stats["v_count"]:,} v-forms ({v_pct:.1f}%)"""

    report_content += """

### Greek Text Detection
"""

    for treebank in ["circse", "proiel"]:
        stats = results[treebank]
        report_content += f"""
- **{treebank.upper()}**: {stats["greek_count"]:,} tokens with Greek characters"""

    # Summary totals
    total_sentences = sum(results[tb]["total_sentences"] for tb in results)
    total_end_punct = sum(results[tb]["end_punct_count"] for tb in results)
    total_u = sum(results[tb]["u_count"] for tb in results)
    total_v = sum(results[tb]["v_count"] for tb in results)
    total_greek = sum(results[tb]["greek_count"] for tb in results)

    overall_punct_coverage = (
        (total_end_punct / total_sentences * 100) if total_sentences > 0 else 0
    )

    report_content += f"""

## Summary

- **Total sentences analyzed**: {total_sentences:,}
- **Overall punctuation coverage**: {overall_punct_coverage:.1f}%
- **Combined U/V distribution**: {total_u:,} u-forms, {total_v:,} v-forms
- **Greek text instances**: {total_greek:,} tokens

## Recommendations

- **End punctuation**: {"Standardize sentence-final punctuation" if overall_punct_coverage < 95 else "Punctuation coverage is adequate"}
- **U/V normalization**: {"Consider standardizing to consistent orthography" if total_u > 0 and total_v > 0 else "Orthography is consistent"}
- **Greek text**: {"Review Greek text handling in processing pipeline" if total_greek > 0 else "No Greek text detected"}

---
*Generated from raw CoNLL-U files on {timestamp}*
"""

    # Write report
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(report_content)

    print(f"✅ Feature report generated: {output_file}")
    print(f"📊 Analyzed {total_sentences:,} sentences across both treebanks")


if __name__ == "__main__":
    generate_features_report()
