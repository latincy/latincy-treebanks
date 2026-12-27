#!/usr/bin/env python3
"""
Report UPOS/XPOS combinations across all processed treebanks for troubleshooting.
This script analyzes the processed CoNLL-U files to identify unique UPOS/XPOS
combinations and potential mapping issues before spaCy conversion.
"""

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from typing import Dict, Set, Tuple
import conllu


def analyze_conllu_file(
    file_path: Path,
) -> Tuple[Counter, Counter, Set[Tuple[str, str]]]:
    """Analyze a CoNLL-U file and extract UPOS/XPOS statistics."""
    upos_counts = Counter()
    xpos_counts = Counter()
    combinations = set()

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            sentences = conllu.parse(f.read())

        for sentence in sentences:
            for token in sentence:
                if isinstance(token["id"], int):  # Skip multiword tokens
                    upos = token.get("upos", "_") or "_"
                    xpos = token.get("xpos", "_") or "_"

                    upos_counts[upos] += 1
                    xpos_counts[xpos] += 1
                    combinations.add((upos, xpos))

    except Exception as e:
        print(f"Error processing {file_path}: {e}")

    return upos_counts, xpos_counts, combinations


def generate_xpos_report(processed_dir: Path, output_dir: Path) -> None:
    """Generate comprehensive XPOS combination report."""

    # Ensure output directory exists
    output_dir.mkdir(parents=True, exist_ok=True)

    # Treebank names and their corresponding file patterns
    treebanks = {
        "proiel": "la_proiel-ud-*.conllu",
        "circse": "la_circse-ud-*.conllu",
        "ittb": "la_ittb-ud-*.conllu",
        "llct": "la_llct-ud-*.conllu",
        "perseus": "la_perseus-ud-*.conllu",
        "udante": "la_udante-ud-*.conllu",
    }

    all_data = {}
    global_combinations = set()
    global_upos_counts = Counter()
    global_xpos_counts = Counter()

    # Process each treebank
    for treebank_name, pattern in treebanks.items():
        print(f"📊 Analyzing {treebank_name.upper()} treebank...")

        treebank_data = {
            "files": {},
            "total_upos": Counter(),
            "total_xpos": Counter(),
            "combinations": set(),
        }

        # Find all files matching the pattern
        matching_files = list(processed_dir.glob(pattern))

        if not matching_files:
            print(f"  ⚠️  No files found for pattern: {pattern}")
            continue

        for file_path in sorted(matching_files):
            print(f"  📄 Processing {file_path.name}")

            upos_counts, xpos_counts, combinations = analyze_conllu_file(file_path)

            # Store file-specific data
            treebank_data["files"][file_path.name] = {
                "upos_counts": dict(upos_counts),
                "xpos_counts": dict(xpos_counts),
                "combinations": list(combinations),
                "total_tokens": sum(upos_counts.values()),
            }

            # Accumulate treebank totals
            treebank_data["total_upos"].update(upos_counts)
            treebank_data["total_xpos"].update(xpos_counts)
            treebank_data["combinations"].update(combinations)

            # Accumulate global totals
            global_upos_counts.update(upos_counts)
            global_xpos_counts.update(xpos_counts)
            global_combinations.update(combinations)

        # Convert sets to lists for JSON serialization
        treebank_data["combinations"] = list(treebank_data["combinations"])
        all_data[treebank_name] = treebank_data

    # Generate summary statistics
    summary = {
        "total_treebanks": len([tb for tb in all_data.values() if tb["files"]]),
        "total_files_processed": sum(len(tb["files"]) for tb in all_data.values()),
        "global_upos_distribution": dict(global_upos_counts),
        "global_xpos_distribution": dict(global_xpos_counts),
        "unique_combinations_count": len(global_combinations),
        "unique_combinations": sorted(global_combinations),
    }

    # Find potential issues
    issues = analyze_mapping_issues(all_data, global_combinations)

    # Generate text report
    report_text = generate_text_report(all_data, summary, issues)

    # Save text report
    text_report_path = output_dir / "xpos_combinations_report.txt"
    with open(text_report_path, "w", encoding="utf-8") as f:
        f.write(report_text)

    # Save detailed JSON data
    json_report_path = output_dir / "xpos_combinations_data.json"
    with open(json_report_path, "w", encoding="utf-8") as f:
        # Convert Counter objects to dicts for JSON serialization
        json_data = {"summary": summary, "treebanks": all_data, "issues": issues}
        for treebank in json_data["treebanks"].values():
            treebank["total_upos"] = dict(treebank["total_upos"])
            treebank["total_xpos"] = dict(treebank["total_xpos"])

        json.dump(json_data, f, indent=2, ensure_ascii=False)

    print("\n✅ XPOS combination analysis complete!")
    print(f"📄 Text report: {text_report_path}")
    print(f"📊 JSON data: {json_report_path}")

    # Print summary to console
    print("\n📋 Summary:")
    print(f"  Treebanks processed: {summary['total_treebanks']}")
    print(f"  Files processed: {summary['total_files_processed']}")
    print(f"  Unique UPOS tags: {len(summary['global_upos_distribution'])}")
    print(f"  Unique XPOS tags: {len(summary['global_xpos_distribution'])}")
    print(f"  Unique UPOS/XPOS combinations: {summary['unique_combinations_count']}")

    if issues["problematic_combinations"]:
        print(
            f"\n⚠️  Found {len(issues['problematic_combinations'])} potentially problematic combinations"
        )


def analyze_mapping_issues(all_data: Dict, global_combinations: Set) -> Dict:
    """Analyze potential mapping issues."""
    issues = {
        "missing_xpos": [],
        "unknown_xpos": [],
        "problematic_combinations": [],
        "treebank_specific_issues": {},
    }

    # Find combinations with missing or problematic XPOS
    for upos, xpos in global_combinations:
        if xpos == "_" or xpos == "":
            issues["missing_xpos"].append((upos, xpos))
        elif xpos in ["unknown", "UNKNOWN", "X"]:
            issues["unknown_xpos"].append((upos, xpos))
        elif len(xpos) > 20:  # Suspiciously long XPOS tags
            issues["problematic_combinations"].append((upos, xpos))

    # Analyze treebank-specific issues
    for treebank_name, treebank_data in all_data.items():
        tb_issues = []

        # Check for high proportion of missing XPOS
        total_combinations = len(treebank_data["combinations"])
        missing_count = sum(
            1 for upos, xpos in treebank_data["combinations"] if xpos == "_"
        )

        if (
            total_combinations > 0 and missing_count / total_combinations > 0.1
        ):  # >10% missing
            tb_issues.append(
                f"High proportion of missing XPOS: {missing_count}/{total_combinations} ({missing_count / total_combinations:.1%})"
            )

        # Check for unusual XPOS patterns
        xpos_tags = [xpos for upos, xpos in treebank_data["combinations"]]
        if any(len(tag) > 15 for tag in xpos_tags if tag != "_"):
            tb_issues.append("Contains unusually long XPOS tags")

        if tb_issues:
            issues["treebank_specific_issues"][treebank_name] = tb_issues

    return issues


def generate_text_report(all_data: Dict, summary: Dict, issues: Dict) -> str:
    """Generate human-readable text report."""
    MISSING_XPOS_DISPLAY = "(missing)"

    report = []
    report.append("UPOS/XPOS Combinations Analysis Report")
    report.append("=" * 50)
    report.append(f"Generated: {Path(__file__).stem} on {os.getcwd()}")
    report.append("")

    # Summary section
    report.append("SUMMARY")
    report.append("-" * 20)
    report.append(f"Treebanks processed: {summary['total_treebanks']}")
    report.append(f"Files processed: {summary['total_files_processed']}")
    report.append(f"Unique UPOS tags: {len(summary['global_upos_distribution'])}")
    report.append(f"Unique XPOS tags: {len(summary['global_xpos_distribution'])}")
    report.append(
        f"Unique UPOS/XPOS combinations: {summary['unique_combinations_count']}"
    )
    report.append("")

    # Global UPOS distribution
    report.append("GLOBAL UPOS DISTRIBUTION")
    report.append("-" * 30)
    for upos, count in sorted(
        summary["global_upos_distribution"].items(), key=lambda x: -x[1]
    ):
        report.append(f"{upos:12} {count:8,} tokens")
    report.append("")

    # Top XPOS tags
    report.append("TOP 20 XPOS TAGS")
    report.append("-" * 20)
    sorted_xpos = sorted(
        summary["global_xpos_distribution"].items(), key=lambda x: -x[1]
    )[:20]
    for xpos, count in sorted_xpos:
        display_xpos = xpos if xpos != "_" else MISSING_XPOS_DISPLAY
        report.append(f"{display_xpos:15} {count:8,} tokens")
    report.append("")

    # Treebank-specific analysis
    report.append("TREEBANK-SPECIFIC ANALYSIS")
    report.append("-" * 35)
    for treebank_name, treebank_data in all_data.items():
        if not treebank_data["files"]:
            continue

        report.append(f"\n{treebank_name.upper()}:")
        report.append(f"  Files: {len(treebank_data['files'])}")
        report.append(f"  Total combinations: {len(treebank_data['combinations'])}")
        report.append(f"  UPOS tags: {len(treebank_data['total_upos'])}")
        report.append(f"  XPOS tags: {len(treebank_data['total_xpos'])}")

        # Show top XPOS tags for this treebank
        top_xpos = sorted(treebank_data["total_xpos"].items(), key=lambda x: -x[1])[:5]
        report.append("  Top XPOS tags:")
        for xpos, count in top_xpos:
            display_xpos = xpos if xpos != "_" else MISSING_XPOS_DISPLAY
            report.append(f"    {display_xpos:12} {count:6,}")

    # Issues section
    if any(issues.values()):
        report.append("\n\nPOTENTIAL ISSUES")
        report.append("-" * 20)

        if issues["missing_xpos"]:
            report.append(f"Missing XPOS combinations: {len(issues['missing_xpos'])}")
            for upos, xpos in sorted(issues["missing_xpos"])[:10]:  # Show first 10
                report.append(f"  {upos} -> {MISSING_XPOS_DISPLAY}")

        if issues["unknown_xpos"]:
            report.append(f"Unknown XPOS combinations: {len(issues['unknown_xpos'])}")
            for upos, xpos in sorted(issues["unknown_xpos"])[:10]:
                report.append(f"  {upos} -> {xpos}")

        if issues["problematic_combinations"]:
            report.append(
                f"Problematic combinations: {len(issues['problematic_combinations'])}"
            )
            for upos, xpos in sorted(issues["problematic_combinations"])[:10]:
                report.append(f"  {upos} -> {xpos}")

        if issues["treebank_specific_issues"]:
            report.append("\nTreebank-specific issues:")
            for treebank, tb_issues in issues["treebank_specific_issues"].items():
                report.append(f"  {treebank.upper()}:")
                for issue in tb_issues:
                    report.append(f"    - {issue}")

    # All combinations section (for detailed inspection)
    report.append("\n\nALL UNIQUE COMBINATIONS")
    report.append("-" * 30)
    for upos, xpos in sorted(summary["unique_combinations"]):
        display_xpos = xpos if xpos != "_" else MISSING_XPOS_DISPLAY
        report.append(f"{upos:8} -> {display_xpos}")

    return "\n".join(report)


def _add_summary_section(report: list, summary: Dict) -> None:
    """Add summary section to report."""
    report = []
    report.append("UPOS/XPOS Combinations Analysis Report")
    report.append("=" * 50)
    report.append(f"Generated: {Path(__file__).stem} on {os.getcwd()}")
    report.append("")

    # Summary section
    report.append("SUMMARY")
    report.append("-" * 20)
    report.append(f"Treebanks processed: {summary['total_treebanks']}")
    report.append(f"Files processed: {summary['total_files_processed']}")
    report.append(f"Unique UPOS tags: {len(summary['global_upos_distribution'])}")
    report.append(f"Unique XPOS tags: {len(summary['global_xpos_distribution'])}")
    report.append(
        f"Unique UPOS/XPOS combinations: {summary['unique_combinations_count']}"
    )
    report.append("")

    # Global UPOS distribution
    report.append("GLOBAL UPOS DISTRIBUTION")
    report.append("-" * 30)
    for upos, count in sorted(
        summary["global_upos_distribution"].items(), key=lambda x: -x[1]
    ):
        report.append(f"{upos:12} {count:8,} tokens")
    report.append("")

    # Top XPOS tags
    report.append("TOP 20 XPOS TAGS")
    report.append("-" * 20)
    sorted_xpos = sorted(
        summary["global_xpos_distribution"].items(), key=lambda x: -x[1]
    )[:20]
    for xpos, count in sorted_xpos:
        display_xpos = xpos if xpos != "_" else "(missing)"
        report.append(f"{display_xpos:15} {count:8,} tokens")
    report.append("")

    # Treebank-specific analysis
    report.append("TREEBANK-SPECIFIC ANALYSIS")
    report.append("-" * 35)
    for treebank_name, treebank_data in all_data.items():
        if not treebank_data["files"]:
            continue

        report.append(f"\n{treebank_name.upper()}:")
        report.append(f"  Files: {len(treebank_data['files'])}")
        report.append(f"  Total combinations: {len(treebank_data['combinations'])}")
        report.append(f"  UPOS tags: {len(treebank_data['total_upos'])}")
        report.append(f"  XPOS tags: {len(treebank_data['total_xpos'])}")

        # Show top XPOS tags for this treebank
        top_xpos = sorted(treebank_data["total_xpos"].items(), key=lambda x: -x[1])[:5]
        report.append("  Top XPOS tags:")
        for xpos, count in top_xpos:
            display_xpos = xpos if xpos != "_" else "(missing)"
            report.append(f"    {display_xpos:12} {count:6,}")

    # Issues section
    if any(issues.values()):
        report.append("\n\nPOTENTIAL ISSUES")
        report.append("-" * 20)

        if issues["missing_xpos"]:
            report.append(f"Missing XPOS combinations: {len(issues['missing_xpos'])}")
            for upos, xpos in sorted(issues["missing_xpos"])[:10]:  # Show first 10
                report.append(f"  {upos} -> (missing)")

        if issues["unknown_xpos"]:
            report.append(f"Unknown XPOS combinations: {len(issues['unknown_xpos'])}")
            for upos, xpos in sorted(issues["unknown_xpos"])[:10]:
                report.append(f"  {upos} -> {xpos}")

        if issues["problematic_combinations"]:
            report.append(
                f"Problematic combinations: {len(issues['problematic_combinations'])}"
            )
            for upos, xpos in sorted(issues["problematic_combinations"])[:10]:
                report.append(f"  {upos} -> {xpos}")

        if issues["treebank_specific_issues"]:
            report.append("\nTreebank-specific issues:")
            for treebank, tb_issues in issues["treebank_specific_issues"].items():
                report.append(f"  {treebank.upper()}:")
                for issue in tb_issues:
                    report.append(f"    - {issue}")

    # All combinations section (for detailed inspection)
    report.append("\n\nALL UNIQUE COMBINATIONS")
    report.append("-" * 30)
    for upos, xpos in sorted(summary["unique_combinations"]):
        display_xpos = xpos if xpos != "_" else "(missing)"
        report.append(f"{upos:8} -> {display_xpos}")

    return "\n".join(report)


def main():
    parser = argparse.ArgumentParser(
        description="Generate UPOS/XPOS combination report for troubleshooting"
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default="assets/processed",
        help="Directory containing processed CoNLL-U files",
    )
    parser.add_argument(
        "--output-dir", type=Path, default="reports", help="Directory to save reports"
    )

    args = parser.parse_args()

    if not args.processed_dir.exists():
        print(f"Error: Processed directory {args.processed_dir} does not exist")
        return 1

    generate_xpos_report(args.processed_dir, args.output_dir)
    return 0


if __name__ == "__main__":
    exit(main())
