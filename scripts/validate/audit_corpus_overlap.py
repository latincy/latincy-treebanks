#!/usr/bin/env python3
"""Sentence-level overlap audit for the Harrington corpus (Gate 3 / Task 8).

Harrington overlaps existing LatinCy corpora at the text level (Caesar BG,
Vergil, Ovid, Cicero, Catullus, ...). Because Harrington is train-only silver,
any Harrington sentence that duplicates a dev/test sentence of ANY treebank
contaminates evaluation — that is the blocking gate. This audit fingerprints
every sentence (tokenisation-/punctuation-/orthography-agnostic) and cross-matches
Harrington against the corpus, emitting:

  - leakage:    Harrington sentences matching any dev/test sentence
  - redundancy: Harrington sentences matching any train sentence
  - a per-source overlap report

The same fingerprint + helpers back the Task-9 filter.

Usage:
    python scripts/validate/audit_corpus_overlap.py \
        --processed-dir assets/processed --harrington la_harrington-ud-train.conllu
"""

import re
from pathlib import Path

import conllu
import typer

app = typer.Typer(add_completion=False)

# Minimum fingerprint length (chars) to count as a match — guards against
# spurious collisions of very short sentences ("Quid?", "Ita.").
MIN_FP_LEN = 16


def _real_tokens(sent):
    return [t for t in sent if isinstance(t["id"], int)]


def fingerprint(sent):
    """Tokenisation-agnostic sentence fingerprint.

    Lowercases, folds v->u and j->i, and keeps only letters — collapsing
    enclitic splits ("arma virum -que" == "arma virumque"), punctuation, and
    orthographic variation to a single comparable string.
    """
    raw = "".join(t["form"] for t in _real_tokens(sent))
    return re.sub(r"[^a-z]", "", raw.lower().replace("v", "u").replace("j", "i"))


def load_sentences(path):
    try:
        return conllu.parse(Path(path).read_text())
    except FileNotFoundError:
        return []


def build_index(files):
    """Map fingerprint -> list of (source_label, sent_id) over the given files."""
    index = {}
    for label, path in files:
        for s in load_sentences(path):
            fp = fingerprint(s)
            if len(fp) < MIN_FP_LEN:
                continue
            index.setdefault(fp, []).append((label, s.metadata.get("sent_id", "?")))
    return index


def split_files(processed_dir, harrington_name):
    """Return (eval_files, train_files) as (label, path) lists, excluding Harrington."""
    processed_dir = Path(processed_dir)
    eval_files, train_files = [], []
    for path in sorted(processed_dir.glob("la_*-ud-*.conllu")):
        if path.name == harrington_name:
            continue
        label = path.name[len("la_"):-len(".conllu")]  # e.g. "perseus-ud-test"
        if path.name.endswith(("-dev.conllu", "-test.conllu")):
            eval_files.append((label, path))
        else:
            train_files.append((label, path))
    return eval_files, train_files


def find_overlap(harrington_sents, index):
    """Return {harrington_sent_id: [(source_label, sent_id), ...]} for matches."""
    overlap = {}
    for s in harrington_sents:
        fp = fingerprint(s)
        if len(fp) < MIN_FP_LEN:
            continue
        hits = index.get(fp)
        if hits:
            overlap[s.metadata.get("sent_id", "?")] = hits
    return overlap


def audit(processed_dir, harrington_name):
    """Run the full audit; return a structured result dict."""
    processed_dir = Path(processed_dir)
    harrington_sents = load_sentences(processed_dir / harrington_name)
    eval_files, train_files = split_files(processed_dir, harrington_name)

    eval_index = build_index(eval_files)
    train_index = build_index(train_files)

    leakage = find_overlap(harrington_sents, eval_index)
    redundancy = find_overlap(harrington_sents, train_index)

    return {
        "harrington_total": len(harrington_sents),
        "leakage": leakage,
        "redundancy": redundancy,
        "eval_files": [lbl for lbl, _ in eval_files],
        "train_files": [lbl for lbl, _ in train_files],
    }


def _by_source(overlap):
    from collections import Counter
    c = Counter()
    for hits in overlap.values():
        for label, _ in hits:
            c[label] += 1
    return c


def render_report(result):
    lines = ["# Harrington corpus overlap audit\n"]
    lines.append(f"- Harrington sentences: **{result['harrington_total']:,}**")
    lines.append(
        f"- **Leakage** (match a dev/test sentence — MUST drop): "
        f"**{len(result['leakage'])}**"
    )
    lines.append(
        f"- **Redundancy** (match a train sentence — drop to dedup): "
        f"**{len(result['redundancy'])}**\n"
    )
    lines.append("## Leakage by eval source\n")
    bs = _by_source(result["leakage"])
    if bs:
        for k, v in bs.most_common():
            lines.append(f"- {k}: {v}")
    else:
        lines.append("- none")
    lines.append("\n## Redundancy by train source\n")
    br = _by_source(result["redundancy"])
    if br:
        for k, v in br.most_common():
            lines.append(f"- {k}: {v}")
    else:
        lines.append("- none")
    return "\n".join(lines) + "\n"


@app.command()
def main(
    processed_dir: Path = typer.Option(Path("assets/processed")),
    harrington: str = typer.Option("la_harrington-ud-train.conllu"),
    output: Path = typer.Option(Path("reports/perseus-overlap/overlap_matrix.md")),
):
    result = audit(processed_dir, harrington)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render_report(result))
    typer.echo(
        f"leakage={len(result['leakage'])} redundancy={len(result['redundancy'])} "
        f"-> {output}"
    )


if __name__ == "__main__":
    app()
