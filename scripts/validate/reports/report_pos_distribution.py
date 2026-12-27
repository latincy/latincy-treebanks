#!/usr/bin/env python3
"""Generate POS tag distribution report across treebanks.

Creates a matrix showing POS tag counts with:
- Rows: Treebanks (sorted alphabetically)
- Columns: POS tags (sorted alphabetically)
- Aggregated counts (all splits combined)
"""

from pathlib import Path
from collections import defaultdict
from typing import Dict
import conllu
import typer


def count_pos_tags(filepath: Path) -> Dict[str, int]:
    """Count POS tags in a CoNLL-U file.

    Args:
        filepath: Path to CoNLL-U file

    Returns:
        Dictionary mapping POS tag -> count
    """
    pos_counts = defaultdict(int)

    with open(filepath, "r", encoding="utf-8") as f:
        sentences = conllu.parse(f.read())

    for sentence in sentences:
        for token in sentence:
            if isinstance(token["id"], int):  # Skip multiword tokens
                pos = token.get("xpos", "_") or "_"
                pos_counts[pos] += 1

    return pos_counts


def main(
    processed_dir: Path = typer.Option(
        Path("assets/processed"),
        "--processed-dir",
        "-p",
        help="Directory with processed treebank files",
    ),
    output_file: Path = typer.Option(
        Path("reports/pos-distribution.md"),
        "--output",
        "-o",
        help="Output markdown file",
    ),
) -> None:
    """Generate POS tag distribution report."""

    typer.echo("📊 Analyzing POS tag distribution across treebanks...")

    # Treebank configuration
    treebanks = {
        "CIRCSE": ["train", "dev", "test"],
        "ITTB": ["train", "dev", "test"],
        "LLCT": ["train", "dev", "test"],
        "Perseus": ["train", "test"],
        "PROIEL": ["train", "dev", "test"],
        "UDante": ["train", "dev", "test"],
    }

    # Collect POS counts per treebank (aggregated across splits)
    treebank_pos_counts = {}
    all_pos_tags = set()

    for treebank, splits in treebanks.items():
        tb_lower = treebank.lower()
        treebank_pos_counts[treebank] = defaultdict(int)

        for split in splits:
            filepath = processed_dir / f"la_{tb_lower}-ud-{split}.conllu"

            if not filepath.exists():
                typer.echo(f"  ⚠️  Skipping {treebank} {split}: file not found")
                continue

            pos_counts = count_pos_tags(filepath)

            # Aggregate counts
            for pos, count in pos_counts.items():
                treebank_pos_counts[treebank][pos] += count
                all_pos_tags.add(pos)

        total = sum(treebank_pos_counts[treebank].values())
        typer.echo(f"  ✓ {treebank}: {total:,} tokens")

    # Sort POS tags alphabetically
    sorted_pos_tags = sorted(all_pos_tags)

    # Sort treebanks alphabetically
    sorted_treebanks = sorted(treebank_pos_counts.keys())

    # Generate markdown table
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, "w", encoding="utf-8") as f:
        f.write("# POS Tag Distribution Across Treebanks\n\n")
        f.write("Distribution of XPOS tags across all LatinCy treebanks (aggregated across train/dev/test splits).\n\n")

        # Write header row
        f.write("| Treebank |")
        for pos in sorted_pos_tags:
            f.write(f" {pos} |")
        f.write(" **Total** |\n")

        # Write separator row
        f.write("|----------|")
        for _ in sorted_pos_tags:
            f.write("------:|")
        f.write("-----------:|\n")

        # Write data rows
        total_per_pos = defaultdict(int)

        for treebank in sorted_treebanks:
            pos_counts = treebank_pos_counts[treebank]
            row_total = sum(pos_counts.values())

            f.write(f"| {treebank} |")
            for pos in sorted_pos_tags:
                count = pos_counts.get(pos, 0)
                if count > 0:
                    f.write(f" {count:,} |")
                    total_per_pos[pos] += count
                else:
                    f.write(" — |")
            f.write(f" **{row_total:,}** |\n")

        # Write totals row
        f.write("| **Total** |")
        grand_total = sum(total_per_pos.values())
        for pos in sorted_pos_tags:
            f.write(f" **{total_per_pos[pos]:,}** |")
        f.write(f" **{grand_total:,}** |\n")

    typer.echo(f"\n✅ Report written to {output_file}")
    typer.echo(f"📊 Analyzed {len(sorted_treebanks)} treebanks with {len(sorted_pos_tags)} unique POS tags")
    typer.echo(f"📊 Total tokens: {grand_total:,}")


if __name__ == "__main__":
    typer.run(main)
