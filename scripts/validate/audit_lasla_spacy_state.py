#!/usr/bin/env python3
"""Audit LASLA .spacy outputs for null-dep and sentence-boundary correctness.

Verifies that LASLA-sourced docs have:
- dep_ == "" (empty string) on every token — never "_"
- is_sent_start == True only on token index 0 of each Doc

This addresses the prior null-dep-handling concern: an earlier LASLA pipeline
produced .spacy files with dep_="_" (parser-poisoning) and is_sent_start=True
on every token (broken sentence boundaries). The fix is in
scripts/treebanks/lasla.py:_sentence_to_doc(), which builds Doc(vocab,
words=words) per sentence without setting dep/head, so by spaCy default
this should produce empty deps and is_sent_start=True only at token 0.

Usage:
    python scripts/validate/audit_lasla_spacy_state.py
    python scripts/validate/audit_lasla_spacy_state.py --spacy-dir treebanks/corpus/lasla
    python scripts/validate/audit_lasla_spacy_state.py --docs 50  # check first 50 docs

Exits non-zero if any violation is found.
"""

import sys
from pathlib import Path

import spacy
import typer
from spacy.tokens import DocBin


def audit_split(spacy_path: Path, n_docs: int, verbose: bool) -> dict:
    """Audit one .spacy split. Returns {bad_dep, bad_sent_start, total_docs, total_tokens}."""
    nlp = spacy.blank("la")
    docbin = DocBin().from_disk(spacy_path)
    docs = list(docbin.get_docs(nlp.vocab))

    bad_dep = []        # (doc_idx, tok_idx, dep_)
    bad_sent_start = [] # (doc_idx, tok_idx, is_sent_start)
    total_tokens = 0

    docs_to_check = docs if n_docs == 0 else docs[:n_docs]

    for doc_idx, doc in enumerate(docs_to_check):
        for tok_idx, tok in enumerate(doc):
            total_tokens += 1
            if tok.dep_ != "":
                bad_dep.append((doc_idx, tok_idx, tok.dep_))
            expected_sent_start = (tok_idx == 0)
            if bool(tok.is_sent_start) != expected_sent_start:
                bad_sent_start.append((doc_idx, tok_idx, tok.is_sent_start))

    if verbose:
        print(f"  {spacy_path.name}: {len(docs_to_check)}/{len(docs)} docs checked, "
              f"{total_tokens:,} tokens")
        if bad_dep:
            print(f"    BAD dep_ ({len(bad_dep)}): first 5 = {bad_dep[:5]}")
        if bad_sent_start:
            print(f"    BAD is_sent_start ({len(bad_sent_start)}): first 5 = {bad_sent_start[:5]}")

    return {
        "split": spacy_path.name,
        "docs_checked": len(docs_to_check),
        "docs_total": len(docs),
        "tokens_checked": total_tokens,
        "bad_dep": bad_dep,
        "bad_sent_start": bad_sent_start,
    }


def main(
    spacy_dir: Path = typer.Option(
        Path("treebanks/corpus/lasla"),
        "--spacy-dir",
        help="Directory containing LASLA .spacy splits",
    ),
    n_docs: int = typer.Option(
        0,
        "--docs",
        help="Check first N docs per split (0 = all)",
    ),
    verbose: bool = typer.Option(True, "--verbose/--quiet"),
) -> None:
    if not spacy_dir.exists():
        typer.echo(f"Directory not found: {spacy_dir}", err=True)
        raise typer.Exit(2)

    splits = sorted(spacy_dir.glob("*.spacy"))
    if not splits:
        typer.echo(f"No .spacy files in {spacy_dir}", err=True)
        raise typer.Exit(2)

    typer.echo(f"Auditing LASLA .spacy state in {spacy_dir}")
    typer.echo(f"  Splits: {[s.name for s in splits]}")
    typer.echo(f"  Docs per split: {n_docs if n_docs else 'ALL'}")
    typer.echo("")

    results = [audit_split(s, n_docs, verbose) for s in splits]

    total_bad_dep = sum(len(r["bad_dep"]) for r in results)
    total_bad_sent = sum(len(r["bad_sent_start"]) for r in results)
    total_tokens = sum(r["tokens_checked"] for r in results)

    typer.echo("")
    typer.echo("=== Summary ===")
    typer.echo(f"  Tokens checked: {total_tokens:,}")
    typer.echo(f"  Bad dep_ (non-empty): {total_bad_dep}")
    typer.echo(f"  Bad is_sent_start (not True-on-tok0-only): {total_bad_sent}")

    if total_bad_dep == 0 and total_bad_sent == 0:
        typer.echo("PASS: dep_ and is_sent_start are clean.")
        raise typer.Exit(0)
    else:
        typer.echo("FAIL: see violations above.", err=True)
        raise typer.Exit(1)


if __name__ == "__main__":
    typer.run(main)
