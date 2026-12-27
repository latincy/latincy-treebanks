#!/usr/bin/env python3
"""Generate summary statistics table for processed treebanks."""

from pathlib import Path
import conllu
import typer


def count_conllu_stats(filepath: Path) -> tuple[int, int]:
    """Count sentences and tokens in a CoNLL-U file.

    Args:
        filepath: Path to CoNLL-U file

    Returns:
        (num_sentences, num_tokens)
    """
    with open(filepath, "r", encoding="utf-8") as f:
        sentences = conllu.parse(f.read())

    num_sentences = len(sentences)
    num_tokens = sum(
        len([t for t in sent if isinstance(t["id"], int)])
        for sent in sentences
    )

    return num_sentences, num_tokens


def main(
    processed_dir: Path = typer.Option(
        Path("assets/processed"),
        "--processed-dir",
        "-p",
        help="Directory with processed treebank files",
    ),
    output_file: Path = typer.Option(
        Path("reports/latincy-treebanks-summary.md"),
        "--output",
        "-o",
        help="Output markdown file",
    ),
) -> None:
    """Generate treebank summary statistics table."""

    typer.echo("📊 Generating treebank summary...")

    # Treebank configuration
    treebanks = {
        "PROIEL": ["train", "dev", "test"],
        "CIRCSE": ["train", "dev", "test"],
        "ITTB": ["train", "dev", "test"],
        "LLCT": ["train", "dev", "test"],
        "Perseus": ["train", "test"],
        "UDante": ["train", "dev", "test"],
    }

    results = []

    for treebank, splits in treebanks.items():
        tb_lower = treebank.lower()
        split_stats = {}

        for split in splits:
            filepath = processed_dir / f"la_{tb_lower}-ud-{split}.conllu"

            if not filepath.exists():
                typer.echo(f"  ⚠️  Skipping {treebank} {split}: file not found")
                continue

            sents, tokens = count_conllu_stats(filepath)
            split_stats[split] = (sents, tokens)
            typer.echo(f"  ✓ {treebank} {split}: {sents:,} sentences, {tokens:,} tokens")

        if split_stats:
            results.append((treebank, split_stats))

    # Sort results by total tokens (descending)
    results_with_totals = []
    for treebank, split_stats in results:
        train_sents, train_tokens = split_stats.get("train", (0, 0))
        dev_sents, dev_tokens = split_stats.get("dev", (0, 0))
        test_sents, test_tokens = split_stats.get("test", (0, 0))
        total_tokens = train_tokens + dev_tokens + test_tokens
        results_with_totals.append((treebank, split_stats, total_tokens))

    # Sort by total tokens descending
    results_with_totals.sort(key=lambda x: x[2], reverse=True)

    # Generate markdown table
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, "w", encoding="utf-8") as f:
        f.write("# LatinCy Treebanks Summary\n\n")
        f.write("| Treebank | Train Sents | Train Tokens | Dev Sents | Dev Tokens | Test Sents | Test Tokens | Total Sents | Total Tokens |\n")
        f.write("|----------|------------:|-------------:|----------:|-----------:|-----------:|------------:|------------:|-------------:|\n")

        total_train_sents = 0
        total_train_tokens = 0
        total_dev_sents = 0
        total_dev_tokens = 0
        total_test_sents = 0
        total_test_tokens = 0

        for treebank, split_stats, _ in results_with_totals:
            train_sents, train_tokens = split_stats.get("train", (0, 0))
            dev_sents, dev_tokens = split_stats.get("dev", (0, 0))
            test_sents, test_tokens = split_stats.get("test", (0, 0))

            total_sents = train_sents + dev_sents + test_sents
            total_tokens = train_tokens + dev_tokens + test_tokens

            # Format with em-dash for missing splits (Perseus has no dev)
            dev_sents_str = f"{dev_sents:,}" if dev_sents > 0 else "—"
            dev_tokens_str = f"{dev_tokens:,}" if dev_tokens > 0 else "—"

            f.write(f"| {treebank} | {train_sents:,} | {train_tokens:,} | {dev_sents_str} | {dev_tokens_str} | {test_sents:,} | {test_tokens:,} | {total_sents:,} | {total_tokens:,} |\n")

            total_train_sents += train_sents
            total_train_tokens += train_tokens
            total_dev_sents += dev_sents
            total_dev_tokens += dev_tokens
            total_test_sents += test_sents
            total_test_tokens += test_tokens

        # Add totals row
        total_all_sents = total_train_sents + total_dev_sents + total_test_sents
        total_all_tokens = total_train_tokens + total_dev_tokens + total_test_tokens

        f.write(f"| **Total** | **{total_train_sents:,}** | **{total_train_tokens:,}** | **{total_dev_sents:,}** | **{total_dev_tokens:,}** | **{total_test_sents:,}** | **{total_test_tokens:,}** | **{total_all_sents:,}** | **{total_all_tokens:,}** |\n")

    total_all_sents = total_train_sents + total_dev_sents + total_test_sents
    total_all_tokens = total_train_tokens + total_dev_tokens + total_test_tokens

    typer.echo(f"\n✅ Summary written to {output_file}")
    typer.echo(f"📊 Total: {total_all_sents:,} sentences, {total_all_tokens:,} tokens")


if __name__ == "__main__":
    typer.run(main)
