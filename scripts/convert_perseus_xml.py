#!/usr/bin/env python3
"""Batch-convert Harrington Perseus `*.tb.xml` -> UD CoNLL-U.

Finds the Latin Harrington files the site publishes (lattb + misctb listed in
`src/config.json`; Greek grctb excluded), runs
each through `treebanks.perseus_xml.convert_file`, writes one `.conllu` per
source file, and emits a Markdown conversion report (per-file counts, dropped
sentences, the residual `dep` labels we deliberately don't map, and POS / morph /
deprel inventories for a converter-sanity check).

Usage:
    python scripts/convert_perseus_xml.py --source vendor/harrington-trees \
        --output-dir assets/raw/harrington
"""

from collections import Counter
from pathlib import Path

import typer

from treebanks.perseus_xml import convert_file

app = typer.Typer(add_completion=False)

# Pinned upstream commit (keep in sync with fetch_perseus_sources.sh).
PINNED_SHA = "bef859dc41fd5e62104a6752d979770035468fd2"
MIN_FP_LEN = 16  # as build_combined: shorter sentences ("Quid ?") repeat legitimately


def published_doc_ids(source):
    """Doc ids the Harrington site publishes: every ``xml`` path in ``src/config.json``.

    The clone holds 30 Latin documents the site does not list, mostly copies of listed
    passages (lattb.5608.1 = lattb.6043.1, Juvenal 7); converting them repeated 1,560
    sentences (pin bef859d).
    """
    import json  # noqa: PLC0415

    ids = set()

    def walk(node):
        if isinstance(node, dict):
            for k, v in node.items():
                if k == "xml" and isinstance(v, str):
                    ids.add(Path(v).name[: -len(".tb.xml")])
                else:
                    walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(json.loads((Path(source) / "src" / "config.json").read_text(encoding="utf-8")))
    return ids


def find_latin_harrington_files(source):
    """Return sorted Latin Harrington `*.tb.xml` paths (lattb + misctb) the site publishes."""
    source = Path(source)
    published = published_doc_ids(source)
    files = []
    for cls in ("lattb", "misctb"):
        files += source.glob(f"**/{cls}/**/*.tb.xml")
    return sorted(f for f in set(files) if f.name[: -len(".tb.xml")] in published)


def _form_fingerprint(tl):
    """Letters-only, lowercased, v->u, j->i over a sentence's FORMs (as build_combined)."""
    import re  # noqa: PLC0415

    text = "".join(t["form"] for t in tl if isinstance(t["id"], int)).lower()
    return re.sub(r"[^a-z]", "", text.replace("v", "u").replace("j", "i"))


def run_conversion(source, output_dir):
    """Convert every Latin Harrington file; return a report dict.

    Writes ``<output_dir>/<doc_id>.conllu`` per source file and returns
    aggregate stats used to render the Markdown report.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    files = find_latin_harrington_files(source)

    per_file = []
    total_sents = total_tokens = total_dropped = 0
    upos_counts = Counter()
    feat_counts = Counter()
    deprel_counts = Counter()
    dep_labels = Counter()
    combined = []  # all sentences, for the single train-split harmonization input
    # The site publishes overlapping collections (AP Aeneid selections vs full Aeneid 1):
    # a sentence already taken from an earlier document is not repeated in the combined
    # file. Repeats within one document (refrains) are kept.
    first_doc = {}
    cross_doc_dropped = 0

    for path in files:
        doc_id = path.name[: -len(".tb.xml")]
        dropped = []
        sents = convert_file(path, doc_id=doc_id, dropped=dropped)
        ntok = sum(len(tl) for tl in sents)
        (output_dir / f"{doc_id}.conllu").write_text(
            "".join(tl.serialize() for tl in sents)
        )
        for tl in sents:
            fp = _form_fingerprint(tl)
            if len(fp) >= MIN_FP_LEN and first_doc.setdefault(fp, doc_id) != doc_id:
                cross_doc_dropped += 1
                continue
            combined.append(tl)
        for tl in sents:
            for tok in tl:
                upos_counts[tok["upos"]] += 1
                deprel_counts[tok["deprel"]] += 1
                if tok["deprel"] == "dep":
                    dep_labels[tok["form"]] += 1
                if tok["feats"]:
                    for k in tok["feats"]:
                        feat_counts[k] += 1
        per_file.append({
            "doc_id": doc_id,
            "sents": len(sents),
            "tokens": ntok,
            "dropped": len(dropped),
            "drops": dropped,
        })
        total_sents += len(sents)
        total_tokens += ntok
        total_dropped += len(dropped)

    # Single combined train-split file = the harmonization-pipeline input
    # (Harrington is train-only silver, like LASLA).
    (output_dir / "la_harrington-ud-train.conllu").write_text(
        "".join(tl.serialize() for tl in combined)
    )

    return {
        "n_files": len(files),
        "total_sents": total_sents,
        "total_tokens": total_tokens,
        "total_dropped": total_dropped,
        "cross_doc_dropped": cross_doc_dropped,
        "per_file": per_file,
        "upos": upos_counts,
        "feats": feat_counts,
        "deprel": deprel_counts,
        "dep_labels": dep_labels,
    }


def render_report(report, sha=PINNED_SHA):
    """Render the conversion report as Markdown."""
    lines = []
    lines.append("# Harrington -> UD conversion report\n")
    lines.append(
        "Source: `perseids-publications/harrington-trees` "
        f"(CC BY-SA 4.0), pinned at `{sha}`.\n"
    )
    lines.append(
        f"- Files converted: **{report['n_files']}** "
        "(Latin lattb + misctb; Greek grctb excluded)\n"
        f"- Sentences: **{report['total_sents']:,}**  "
        f"Tokens: **{report['total_tokens']:,}**\n"
        f"- Dropped sentences (failed tree validity): "
        f"**{report['total_dropped']}**\n"
        f"- Sentences repeated from an earlier document, left out of the combined "
        f"train file: **{report['cross_doc_dropped']}**\n"
    )

    deprel = report["deprel"]
    n_dep = deprel.get("dep", 0)
    total = report["total_tokens"] or 1
    lines.append(
        f"- `dep` fall-throughs: **{n_dep}** "
        f"({100 * n_dep / total:.2f}%) — unmapped/ambiguous source labels we "
        "deliberately do not guess.\n"
    )

    lines.append("\n## UPOS distribution\n")
    for k, v in report["upos"].most_common():
        lines.append(f"- {k}: {v:,}")
    lines.append("\n## Morphological features present\n")
    for k, v in report["feats"].most_common():
        lines.append(f"- {k}: {v:,}")
    lines.append("\n## Deprel distribution\n")
    for k, v in report["deprel"].most_common():
        lines.append(f"- {k}: {v:,}")

    if report["dep_labels"]:
        lines.append("\n## `dep` fall-through tokens (by surface form)\n")
        for k, v in report["dep_labels"].most_common():
            lines.append(f"- {k!r}: {v}")

    drops = [pf for pf in report["per_file"] if pf["dropped"]]
    lines.append("\n## Dropped sentences\n")
    if drops:
        for pf in drops:
            for sid, reason in pf["drops"]:
                lines.append(f"- `{sid}`: {reason}")
    else:
        lines.append("None — every sentence produced a valid tree.")

    lines.append("\n## Per-file counts\n")
    lines.append("| doc_id | sents | tokens | dropped |")
    lines.append("|---|--:|--:|--:|")
    for pf in report["per_file"]:
        lines.append(
            f"| {pf['doc_id']} | {pf['sents']} | {pf['tokens']} | {pf['dropped']} |"
        )
    return "\n".join(lines) + "\n"


@app.command()
def main(
    source: Path = typer.Option(..., help="Cloned harrington-trees root"),
    output_dir: Path = typer.Option(
        Path("assets/raw/harrington"), help="Where to write .conllu + report"
    ),
):
    report = run_conversion(source, output_dir)
    (output_dir / "conversion_report.md").write_text(render_report(report))
    typer.echo(
        f"Converted {report['n_files']} files -> {report['total_sents']:,} sents / "
        f"{report['total_tokens']:,} tokens "
        f"({report['total_dropped']} dropped). Report: "
        f"{output_dir / 'conversion_report.md'}"
    )


if __name__ == "__main__":
    app()
