#!/usr/bin/env python3
"""Filter Harrington leakage + redundancy, emit the train-only file (Task 9).

Policy (grounded in what each corpus actually provides):
  - LEAKAGE: any Harrington sentence matching a dev/test sentence of ANY
    treebank is removed — non-negotiable (it would contaminate evaluation).
  - REDUNDANCY: a Harrington sentence matching a *syntax-bearing* train
    sentence (PROIEL/Perseus/ITTB/CIRCSE/LLCT/UDante) is removed — the
    dependency arcs already exist there.
  - LASLA is NOT counted as redundancy: it is gold morphology with NO syntax
    (every head/deprel is `_`), so Harrington's arcs for LASLA-overlapping
    sentences are net-new and are KEPT.

Survivors are train-only silver (like LASLA), written back as
`la_harrington-ud-train.conllu`.

Usage:
    python scripts/build/filter_perseus_overlap.py \
        --processed-dir assets/processed
"""

import sys
from pathlib import Path

import typer

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ on path

from validate.audit_corpus_overlap import (
    MIN_FP_LEN,
    build_index,
    fingerprint,
    load_sentences,
)

app = typer.Typer(add_completion=False)

# Treebanks whose train split carries real dependency syntax (LASLA excluded —
# it has none, so it never makes a Harrington sentence redundant).
SYNTAX_TREEBANKS = ("perseus", "proiel", "ittb", "circse", "llct", "udante")


def filter_sentences(harrington_sents, eval_index, syntax_train_index):
    """Drop leakage + syntax-redundancy; keep LASLA-overlap and unique.

    ``eval_index`` / ``syntax_train_index`` are sets (or dict keys) of
    fingerprints. Returns ``(survivors, stats)``.
    """
    survivors = []
    leak = red = kept = 0
    for s in harrington_sents:
        fp = fingerprint(s)
        if len(fp) >= MIN_FP_LEN and fp in eval_index:
            leak += 1
            continue
        if len(fp) >= MIN_FP_LEN and fp in syntax_train_index:
            red += 1
            continue
        survivors.append(s)
        kept += 1
    return survivors, {
        "leakage_dropped": leak,
        "redundancy_dropped": red,
        "kept": kept,
    }


def _index_keys(files):
    return set(build_index(files).keys())


def filter_processed(processed_dir, harrington="la_harrington-ud-train.conllu"):
    """Filter ``<processed_dir>/<harrington>`` in place; return stats (+ ``in``, ``tokens``)."""
    processed_dir = Path(processed_dir)
    harr_path = processed_dir / harrington
    harr_sents = load_sentences(harr_path)

    eval_files = [
        (p.name, p) for p in sorted(processed_dir.glob("la_*-ud-*.conllu"))
        if p.name != harrington and p.name.endswith(("-dev.conllu", "-test.conllu"))
    ]
    syntax_train_files = [
        (f"{tb}-train", processed_dir / f"la_{tb}-ud-train.conllu")
        for tb in SYNTAX_TREEBANKS
    ]
    syntax_train_files = [(l, p) for l, p in syntax_train_files if p.exists()]

    eval_index = _index_keys(eval_files)
    syntax_train_index = _index_keys(syntax_train_files)

    survivors, stats = filter_sentences(harr_sents, eval_index, syntax_train_index)

    harr_path.write_text("".join(s.serialize() for s in survivors))
    stats["in"] = len(harr_sents)
    stats["tokens"] = sum(1 for s in survivors for t in s if isinstance(t["id"], int))
    stats["eval_files"] = len(eval_files)
    return stats


@app.command()
def main(
    processed_dir: Path = typer.Option(Path("assets/processed")),
    harrington: str = typer.Option("la_harrington-ud-train.conllu"),
):
    stats = filter_processed(processed_dir, harrington)
    typer.echo(
        f"in={stats['in']}  leakage_dropped={stats['leakage_dropped']}  "
        f"redundancy_dropped={stats['redundancy_dropped']}  "
        f"kept={stats['kept']} ({stats['tokens']:,} tokens) -> {Path(processed_dir) / harrington}"
    )


if __name__ == "__main__":
    app()
