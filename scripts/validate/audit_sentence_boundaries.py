#!/usr/bin/env python3
"""Cross-treebank sentence-boundary statistics for the harmonized corpus.

For each processed CoNLL-U file in assets/processed/, report:
- sentence count
- token count
- mean / median / max tokens per sentence
- count of sentences missing # sent_id
- top-N abnormally long sentences (>= --long-threshold tokens)

Used to verify the f7f2379 PROIEL multiword + sent decompose sweep
reached every treebank — flags any treebank with no sent_id markers
or with a long-tail of unsplit paragraph-sentences.

Usage:
    python scripts/validate/audit_sentence_boundaries.py
    python scripts/validate/audit_sentence_boundaries.py --long-threshold 200 --top-n 5
"""

import statistics
import sys
from pathlib import Path

import conllu
import typer


def stats_for_file(path: Path, long_threshold: int, top_n: int) -> dict:
    sents = list(conllu.parse_incr(path.open(encoding="utf-8")))
    lengths = [len(s) for s in sents]
    no_sent_id = sum(1 for s in sents if "sent_id" not in s.metadata)

    long_sents = sorted(
        ((i, len(s), s.metadata.get("sent_id", "?")) for i, s in enumerate(sents) if len(s) >= long_threshold),
        key=lambda x: -x[1],
    )[:top_n]

    return {
        "file": path.name,
        "sents": len(sents),
        "tokens": sum(lengths),
        "mean_tok": statistics.mean(lengths) if lengths else 0,
        "median_tok": statistics.median(lengths) if lengths else 0,
        "max_tok": max(lengths) if lengths else 0,
        "no_sent_id": no_sent_id,
        "long_sents": long_sents,
    }


def main(
    processed_dir: Path = typer.Option(
        Path("assets/processed"),
        "--processed-dir",
        help="Directory of harmonized CoNLL-U files",
    ),
    long_threshold: int = typer.Option(
        150,
        "--long-threshold",
        help="Sentences >= this many tokens are flagged as abnormally long",
    ),
    top_n: int = typer.Option(
        3,
        "--top-n",
        help="Show top-N longest sentences per file",
    ),
) -> None:
    files = sorted(processed_dir.glob("la_*-ud-*.conllu"))
    if not files:
        typer.echo(f"No CoNLL-U files in {processed_dir}", err=True)
        raise typer.Exit(2)

    typer.echo(f"Sentence-boundary stats in {processed_dir} (long_threshold={long_threshold})")
    typer.echo("")
    typer.echo(f"{'file':<35} {'sents':>8} {'tokens':>10} {'mean':>6} {'med':>5} {'max':>6} {'no_id':>6}")
    typer.echo("-" * 80)

    any_no_sent_id = 0
    any_long = []

    for path in files:
        s = stats_for_file(path, long_threshold, top_n)
        typer.echo(
            f"{s['file']:<35} {s['sents']:>8} {s['tokens']:>10} "
            f"{s['mean_tok']:>6.1f} {s['median_tok']:>5.0f} {s['max_tok']:>6} {s['no_sent_id']:>6}"
        )
        any_no_sent_id += s["no_sent_id"]
        for entry in s["long_sents"]:
            any_long.append((s["file"], *entry))

    typer.echo("")
    typer.echo(f"Files with sentences missing # sent_id: {any_no_sent_id}")
    if any_long:
        typer.echo(f"Long sentences (>= {long_threshold} tokens):")
        for file, sent_idx, length, sent_id in any_long:
            typer.echo(f"  {file}  sent#{sent_idx}  {length} tokens  sent_id={sent_id}")
    else:
        typer.echo(f"No sentences >= {long_threshold} tokens.")


if __name__ == "__main__":
    typer.run(main)
