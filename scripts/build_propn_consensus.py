#!/usr/bin/env python3
"""Build the corpus-consensus proper-noun lemma artifact (v3.10.8).

Derives, from the harmonized per-treebank CoNLL-U in ``assets/processed``, the
set of capitalized lemmas whose corpus-wide UPOS consensus is PROPN, and writes
it to a gitignored JSON artifact consumed by ``harmonize.get_proper_noun`` to
reconcile minority NOUN taggings to PROPN. No hardcoded gazetteer — the set is
re-derived from the data on every build.

Usage:
    python scripts/build_propn_consensus.py
    python scripts/build_propn_consensus.py --processed assets/processed \\
        --out assets/propn_upos_consensus.json --threshold 0.5 --min-count 10
"""

import json
from pathlib import Path

import typer

from harmonize.propn_upos import build_upos_consensus

app = typer.Typer(add_completion=False)


@app.command()
def main(
    processed: Path = typer.Option(Path("assets/processed"), help="Dir of la_*-ud-*.conllu files."),
    out: Path = typer.Option(Path("assets/propn_upos_consensus.json"), help="Output JSON artifact."),
    threshold: float = typer.Option(0.5, help="Min PROPN fraction for a lemma to qualify."),
    min_count: int = typer.Option(10, help="Min total corpus count for a lemma."),
    min_treebanks: int = typer.Option(2, help="Min treebanks attesting PROPN (corroboration)."),
    show: int = typer.Option(25, help="Print this many top manifest rows."),
) -> None:
    lemmas, manifest = build_upos_consensus(
        processed, threshold=threshold, min_count=min_count, min_treebanks=min_treebanks
    )

    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "params": {
            "threshold": threshold,
            "min_count": min_count,
            "min_treebanks": min_treebanks,
        },
        "count": len(lemmas),
        "lemmas": sorted(lemmas),
    }
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    typer.echo(f"Consensus-PROPN lemmas: {len(lemmas)}  ->  {out}")
    typer.echo(f"(threshold={threshold}, min_count={min_count}, min_treebanks={min_treebanks})\n")
    typer.echo(f"Top {min(show, len(manifest))} by count (lemma  total  propn  frac  treebanks):")
    for row in manifest[:show]:
        typer.echo(
            f"  {row['lemma']:<20} {row['total']:>6} {row['propn']:>6} "
            f"{row['fraction']:>6.2f}  {','.join(row['treebanks'])}"
        )


if __name__ == "__main__":
    app()
