#!/usr/bin/env python3
"""Build the inherent-capital lemma artifact (v3.10.11).

Derives, from the harmonized per-treebank CoNLL-U in ``assets/processed``, the
set of lemmas that are *inherently* capitalized — i.e. capitalized in their FORM
where capitalization is not positionally forced (mid-sentence). Consumed by
``harmonize.casing.normalize_sentence_initial_casing`` to decide which
sentence-initial capitals are positional (strip: ``Sed→sed``, ``Arma→arma``) vs
inherent (keep: proper nouns, and name-derived adjectives like ``Thebana`` /
``Pannonicis`` that POS and lemma-case both fail to catch). ITTB is excluded
(it lowercases everything, so it has no orthographic signal). No hardcoded
gazetteer — re-derived from the data on every build; idempotent because it only
reads mid-sentence forms, which the normalization never rewrites.

Usage:
    python scripts/build_casing_consensus.py
    python scripts/build_casing_consensus.py --processed assets/processed \\
        --out assets/casing_consensus.json --threshold 0.5 --min-count 10
"""

import json
from pathlib import Path

import typer

from harmonize.casing import build_casing_consensus

app = typer.Typer(add_completion=False)


@app.command()
def main(
    processed: Path = typer.Option(Path("assets/processed"), help="Dir of la_*-ud-*.conllu files."),
    out: Path = typer.Option(Path("assets/casing_consensus.json"), help="Output JSON artifact."),
    threshold: float = typer.Option(0.5, help="Min mid-sentence form-capitalization fraction."),
    min_count: int = typer.Option(10, help="Min mid-sentence occurrences for a lemma."),
    show: int = typer.Option(25, help="Print this many top manifest rows."),
) -> None:
    lemmas, manifest = build_casing_consensus(
        processed, threshold=threshold, min_count=min_count
    )

    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "params": {"threshold": threshold, "min_count": min_count},
        "count": len(lemmas),
        "lemmas": sorted(lemmas),
    }
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    typer.echo(f"Inherent-capital lemmas: {len(lemmas)}  ->  {out}")
    typer.echo(f"(threshold={threshold}, min_count={min_count}, ITTB excluded)\n")
    typer.echo(f"Top {min(show, len(manifest))} by count (lemma  cap/total  frac):")
    for row in manifest[:show]:
        typer.echo(
            f"  {row['lemma']:<20} {row['capitalized']:>6}/{row['total']:<6} {row['fraction']:>6.2f}"
        )


if __name__ == "__main__":
    app()
