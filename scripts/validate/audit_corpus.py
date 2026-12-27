#!/usr/bin/env python3
"""Audit .spacy corpus files for label inventories, null deps, and punctuation.

Loads each .spacy file and reports:
- UPOS/XPOS/DEPREL distributions (counts per label)
- FEATS keys used (which morphological categories appear)
- Sentence punctuation stats (% ending with PUNCT, forms, HEAD/DEPREL of PUNCT)
- Null deps (tokens with dep_=="" or dep_="_" or head==self)
- Token count, sentence count, avg sentence length

Outputs JSON data + readable summary.

Usage:
    python scripts/audit_corpus.py --corpus-dir corpus/
    python scripts/audit_corpus.py --files corpus/train/la_proiel-ud-train.spacy corpus/lasla/all.spacy
    python scripts/audit_corpus.py --all  # Audit all known locations
"""

import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Optional

import spacy
import typer
from spacy.tokens import DocBin

app = typer.Typer()

# Base paths
TREEBANKS_ROOT = Path(__file__).resolve().parent.parent
PIPELINES_ROOT = TREEBANKS_ROOT.parent / "latincy-pipelines"

# Known corpus locations
KNOWN_LOCATIONS = {
    "treebanks_ud": {
        "description": "Individual UD treebank .spacy files",
        "paths": [
            TREEBANKS_ROOT / "corpus" / split / f"la_{tb}-ud-{split}.spacy"
            for tb in ["circse", "ittb", "llct", "proiel", "udante", "perseus"]
            for split in ["train", "dev", "test"]
        ],
    },
    "treebanks_lasla": {
        "description": "LASLA corpus (morph-only, no deps)",
        "paths": [TREEBANKS_ROOT / "corpus" / "lasla" / "all.spacy"],
    },
    "pipelines_combined": {
        "description": "Combined training corpus (UD only)",
        "paths": [
            PIPELINES_ROOT / "corpus" / "combined" / f"{split}.spacy"
            for split in ["train", "dev", "test"]
        ],
    },
    "pipelines_ud_lasla": {
        "description": "Combined training corpus (UD + LASLA)",
        "paths": [
            PIPELINES_ROOT / "corpus" / "ud_lasla_combined" / f"{split}.spacy"
            for split in ["train", "dev", "test"]
        ],
    },
    "pipelines_ner": {
        "description": "NER training data",
        "paths": sorted(PIPELINES_ROOT.glob("corpus/ner/*.spacy"))
        if (PIPELINES_ROOT / "corpus" / "ner").exists()
        else [],
    },
}


def extract_treebank_name(filepath: Path) -> str:
    """Extract treebank identifier from filename."""
    name = filepath.stem
    # la_proiel-ud-train -> proiel
    if name.startswith("la_") and "-ud-" in name:
        return name.split("-ud-")[0].replace("la_", "")
    # all.spacy in lasla/ -> lasla
    if "lasla" in str(filepath):
        return "lasla"
    # combined files -> use parent dir
    return filepath.parent.name + "/" + name


def audit_file(filepath: Path, nlp: spacy.Language) -> dict:
    """Audit a single .spacy file. Returns detailed statistics."""
    if not filepath.exists():
        return {"error": f"File not found: {filepath}", "file": str(filepath)}

    docbin = DocBin().from_disk(filepath)
    docs = list(docbin.get_docs(nlp.vocab))

    stats = {
        "file": str(filepath),
        "treebank": extract_treebank_name(filepath),
        "file_size_bytes": filepath.stat().st_size,
        "n_docs": len(docs),
        "n_sentences": 0,
        "n_tokens": 0,
        "upos": Counter(),
        "xpos": Counter(),
        "deprel": Counter(),
        "feats_keys": Counter(),
        "feats_values": defaultdict(Counter),
        # Null dep tracking
        "null_dep_empty": 0,      # dep_ == ""
        "null_dep_underscore": 0,  # dep_ == "_"
        "null_dep_self_head": 0,   # head == token.i
        "real_dep_count": 0,       # has actual dep label
        # Punctuation tracking
        "punct_stats": {
            "sentences_ending_punct": 0,
            "sentences_not_ending_punct": 0,
            "punct_forms": Counter(),
            "punct_deprels": Counter(),
            "punct_head_is_root": 0,
            "punct_head_is_zero": 0,
            "punct_head_is_other": 0,
            "internal_punct_head_zero": 0,
        },
        # Sentence length distribution
        "sent_lengths": [],
    }

    for doc in docs:
        # Each doc may contain multiple sentences (n_sents grouping)
        sents = list(doc.sents) if doc.has_annotation("SENT_START") else [doc]
        stats["n_sentences"] += len(sents)

        for sent in sents:
            sent_tokens = list(sent)
            sent_len = len(sent_tokens)
            stats["sent_lengths"].append(sent_len)

            for token in sent_tokens:
                stats["n_tokens"] += 1
                stats["upos"][token.pos_] += 1

                tag = token.tag_
                if tag:
                    stats["xpos"][tag] += 1

                # Dep tracking
                dep = token.dep_
                if dep == "":
                    stats["null_dep_empty"] += 1
                elif dep == "_":
                    stats["null_dep_underscore"] += 1
                else:
                    stats["real_dep_count"] += 1
                    stats["deprel"][dep] += 1

                if token.head == token:
                    stats["null_dep_self_head"] += 1

                # Morph features
                morph_dict = token.morph.to_dict()
                for feat_key, feat_val in morph_dict.items():
                    stats["feats_keys"][feat_key] += 1
                    stats["feats_values"][feat_key][feat_val] += 1

            # Punctuation: check last token
            if sent_tokens:
                last = sent_tokens[-1]
                if last.pos_ == 8 or (hasattr(last, 'pos_') and last.pos_ == "PUNCT"):
                    stats["punct_stats"]["sentences_ending_punct"] += 1
                    stats["punct_stats"]["punct_forms"][last.text] += 1
                    # Check HEAD of sentence-final PUNCT
                    if last.dep_ == "root" or last.head == last:
                        stats["punct_stats"]["punct_head_is_root"] += 1
                    else:
                        stats["punct_stats"]["punct_head_is_other"] += 1
                else:
                    stats["punct_stats"]["sentences_not_ending_punct"] += 1

            # Check for sentence-internal PUNCT tokens
            for token in sent_tokens[:-1]:
                if (token.pos_ == 8 or (hasattr(token, 'pos_') and token.pos_ == "PUNCT")):
                    dep = token.dep_
                    if dep == "punct":
                        pass  # normal
                    elif dep == "root" or token.head == token:
                        stats["punct_stats"]["internal_punct_head_zero"] += 1

    # Compute summary stats
    if stats["sent_lengths"]:
        stats["avg_sent_length"] = sum(stats["sent_lengths"]) / len(stats["sent_lengths"])
        stats["min_sent_length"] = min(stats["sent_lengths"])
        stats["max_sent_length"] = max(stats["sent_lengths"])
    else:
        stats["avg_sent_length"] = 0
        stats["min_sent_length"] = 0
        stats["max_sent_length"] = 0

    # Don't include full sent_lengths in output (too large)
    del stats["sent_lengths"]

    return stats


def make_serializable(obj):
    """Convert Counter/defaultdict to plain dict for JSON serialization."""
    if isinstance(obj, (Counter, defaultdict)):
        return {k: make_serializable(v) for k, v in obj.items()}
    if isinstance(obj, dict):
        return {k: make_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [make_serializable(v) for v in obj]
    return obj


def print_file_summary(stats: dict) -> None:
    """Print a one-line summary for a file."""
    if "error" in stats:
        typer.echo(f"  SKIP {stats['file']}: {stats['error']}")
        return

    tb = stats["treebank"]
    n_sent = stats["n_sentences"]
    n_tok = stats["n_tokens"]
    n_dep = stats["real_dep_count"]
    null_e = stats["null_dep_empty"]
    null_u = stats["null_dep_underscore"]
    pct_punct = 0
    total_sents = stats["punct_stats"]["sentences_ending_punct"] + stats["punct_stats"]["sentences_not_ending_punct"]
    if total_sents > 0:
        pct_punct = stats["punct_stats"]["sentences_ending_punct"] / total_sents * 100

    typer.echo(
        f"  {tb:<20s} {n_sent:>8,} sents  {n_tok:>9,} toks  "
        f"{len(stats['upos']):>3} UPOS  {len(stats['deprel']):>3} DEP  "
        f"null_e={null_e:>7,}  null_u={null_u:>6,}  "
        f"punct_end={pct_punct:>5.1f}%"
    )


def print_detailed_report(all_stats: list[dict]) -> str:
    """Generate detailed markdown report. Returns report text."""
    lines = []
    lines.append(f"# Corpus Label Audit Report")
    lines.append(f"")
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append(f"")

    # Summary table
    lines.append("## File Summary")
    lines.append("")
    lines.append("| Treebank | Sents | Tokens | Avg Len | UPOS | XPOS | DEPREL | Null(empty) | Null(_) | Punct End% |")
    lines.append("|----------|-------|--------|---------|------|------|--------|-------------|---------|------------|")

    for s in all_stats:
        if "error" in s:
            continue
        tb = s["treebank"]
        total_sents = s["punct_stats"]["sentences_ending_punct"] + s["punct_stats"]["sentences_not_ending_punct"]
        pct_punct = (s["punct_stats"]["sentences_ending_punct"] / total_sents * 100) if total_sents > 0 else 0
        lines.append(
            f"| {tb} | {s['n_sentences']:,} | {s['n_tokens']:,} | {s['avg_sent_length']:.1f} | "
            f"{len(s['upos'])} | {len(s['xpos'])} | {len(s['deprel'])} | "
            f"{s['null_dep_empty']:,} | {s['null_dep_underscore']:,} | {pct_punct:.1f}% |"
        )

    # UPOS comparison
    lines.append("")
    lines.append("## UPOS Distribution")
    lines.append("")

    # Collect all UPOS tags
    all_upos = set()
    treebank_stats = {}
    for s in all_stats:
        if "error" in s:
            continue
        all_upos.update(s["upos"].keys())
        treebank_stats[s["treebank"]] = s

    treebanks = sorted(treebank_stats.keys())
    header = "| UPOS | " + " | ".join(treebanks) + " |"
    sep = "|------|" + "|".join(["------"] * len(treebanks)) + "|"
    lines.append(header)
    lines.append(sep)

    for upos in sorted(all_upos):
        row = f"| {upos} |"
        for tb in treebanks:
            count = treebank_stats[tb]["upos"].get(upos, 0)
            if count > 0:
                pct = count / treebank_stats[tb]["n_tokens"] * 100
                row += f" {count:,} ({pct:.1f}%) |"
            else:
                row += " - |"
        lines.append(row)

    # DEPREL comparison
    lines.append("")
    lines.append("## DEPREL Distribution")
    lines.append("")

    all_deprels = set()
    for s in all_stats:
        if "error" in s:
            continue
        all_deprels.update(s["deprel"].keys())

    header = "| DEPREL | " + " | ".join(treebanks) + " |"
    sep = "|--------|" + "|".join(["------"] * len(treebanks)) + "|"
    lines.append(header)
    lines.append(sep)

    for deprel in sorted(all_deprels):
        row = f"| {deprel} |"
        for tb in treebanks:
            count = treebank_stats[tb]["deprel"].get(deprel, 0)
            if count > 0:
                row += f" {count:,} |"
            else:
                row += " - |"
        lines.append(row)

    # Flag rare labels
    lines.append("")
    lines.append("## Rare Labels (appear in <=2 treebanks)")
    lines.append("")

    for label_type, label_key in [("DEPREL", "deprel"), ("UPOS", "upos"), ("XPOS", "xpos")]:
        all_labels = set()
        for s in all_stats:
            if "error" not in s:
                all_labels.update(s[label_key].keys())

        rare = []
        for label in sorted(all_labels):
            present_in = [tb for tb in treebanks if treebank_stats[tb][label_key].get(label, 0) > 0]
            if len(present_in) <= 2 and len(treebanks) > 2:
                rare.append((label, present_in))

        if rare:
            lines.append(f"### {label_type}")
            lines.append("")
            for label, tbs in rare:
                lines.append(f"- **{label}**: only in {', '.join(tbs)}")
            lines.append("")

    # LASLA null-dep verification
    lines.append("")
    lines.append("## LASLA Null-Dep Verification")
    lines.append("")

    lasla_stats = [s for s in all_stats if s.get("treebank") == "lasla" and "error" not in s]
    if lasla_stats:
        s = lasla_stats[0]
        lines.append(f"- Total tokens: {s['n_tokens']:,}")
        lines.append(f"- Tokens with dep_==\"\" (correct null): {s['null_dep_empty']:,}")
        lines.append(f"- Tokens with dep_==\"_\" (BAD - literal underscore): {s['null_dep_underscore']:,}")
        lines.append(f"- Tokens with real dep label: {s['real_dep_count']:,}")
        lines.append(f"- Tokens with head==self: {s['null_dep_self_head']:,}")

        if s["real_dep_count"] > 0:
            lines.append(f"")
            lines.append(f"**CRITICAL BUG: {s['real_dep_count']:,} LASLA tokens have real dep labels!**")
            lines.append(f"Labels found: {dict(s['deprel'])}")
        elif s["null_dep_underscore"] > 0:
            lines.append(f"")
            lines.append(f"**WARNING: {s['null_dep_underscore']:,} tokens have dep_='_' (literal underscore).**")
            lines.append(f"These should be empty string, not underscore.")
        else:
            lines.append(f"")
            lines.append(f"**OK: All LASLA tokens have null deps (dep_==\"\").**")
    else:
        lines.append("No LASLA data found in audit.")

    # Punctuation audit
    lines.append("")
    lines.append("## Punctuation Audit")
    lines.append("")
    lines.append("| Treebank | Sents w/ PUNCT | Sents w/o PUNCT | % w/ PUNCT | End Forms | Internal PUNCT@root |")
    lines.append("|----------|----------------|-----------------|------------|-----------|---------------------|")

    for s in all_stats:
        if "error" in s:
            continue
        ps = s["punct_stats"]
        total = ps["sentences_ending_punct"] + ps["sentences_not_ending_punct"]
        pct = ps["sentences_ending_punct"] / total * 100 if total > 0 else 0
        forms = ", ".join(f"{f}({c})" for f, c in sorted(ps["punct_forms"].items(), key=lambda x: -x[1])[:5])
        lines.append(
            f"| {s['treebank']} | {ps['sentences_ending_punct']:,} | {ps['sentences_not_ending_punct']:,} | "
            f"{pct:.1f}% | {forms} | {ps['internal_punct_head_zero']} |"
        )

    # Punctuation DEPREL detail
    lines.append("")
    lines.append("### Punctuation DEPREL Distribution")
    lines.append("")
    for s in all_stats:
        if "error" in s:
            continue
        if s["punct_stats"]["punct_deprels"]:
            lines.append(f"**{s['treebank']}**: {dict(s['punct_stats']['punct_deprels'])}")

    # FEATS keys comparison
    lines.append("")
    lines.append("## Morphological Feature Keys")
    lines.append("")

    all_feats = set()
    for s in all_stats:
        if "error" not in s:
            all_feats.update(s["feats_keys"].keys())

    header = "| Feature | " + " | ".join(treebanks) + " |"
    sep = "|---------|" + "|".join(["------"] * len(treebanks)) + "|"
    lines.append(header)
    lines.append(sep)

    for feat in sorted(all_feats):
        row = f"| {feat} |"
        for tb in treebanks:
            count = treebank_stats[tb]["feats_keys"].get(feat, 0)
            if count > 0:
                row += f" {count:,} |"
            else:
                row += " - |"
        lines.append(row)

    return "\n".join(lines)


@app.command()
def audit(
    corpus_dir: Optional[Path] = typer.Option(
        None, "--corpus-dir", "-d",
        help="Directory to recursively scan for .spacy files"
    ),
    files: Optional[list[Path]] = typer.Argument(
        None,
        help="Specific .spacy files to audit"
    ),
    all_known: bool = typer.Option(
        False, "--all", "-a",
        help="Audit all known corpus locations"
    ),
    output_json: Optional[Path] = typer.Option(
        None, "--json", "-j",
        help="Save raw results as JSON"
    ),
    output_report: Optional[Path] = typer.Option(
        None, "--report", "-r",
        help="Save markdown report"
    ),
    lang: str = typer.Option("la", "--lang", "-l", help="Language code for blank model"),
):
    """Audit .spacy corpus files for label inventories and data quality."""

    # Collect files to audit
    target_files = []

    if all_known:
        for group_name, group in KNOWN_LOCATIONS.items():
            for p in group["paths"]:
                if p.exists():
                    target_files.append(p)
                else:
                    typer.echo(f"  SKIP (not found): {p}")
    elif corpus_dir:
        target_files = sorted(corpus_dir.rglob("*.spacy"))
    elif files:
        target_files = [f for f in files if f.exists()]
    else:
        typer.echo("Specify --all, --corpus-dir, or pass file paths.", err=True)
        raise typer.Exit(1)

    if not target_files:
        typer.echo("No .spacy files found to audit.", err=True)
        raise typer.Exit(1)

    typer.echo(f"Auditing {len(target_files)} .spacy files...")
    nlp = spacy.blank(lang)

    all_stats = []
    for filepath in target_files:
        typer.echo(f"  Loading {filepath.name}...", nl=False)
        stats = audit_file(filepath, nlp)
        all_stats.append(stats)
        if "error" not in stats:
            typer.echo(f" {stats['n_sentences']:,} sents, {stats['n_tokens']:,} toks")
        else:
            typer.echo(f" ERROR: {stats['error']}")

    typer.echo("")

    # Print summary
    for s in all_stats:
        print_file_summary(s)

    # Generate report
    report = print_detailed_report(all_stats)

    # Save outputs
    if output_json:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        with open(output_json, "w") as f:
            json.dump(make_serializable(all_stats), f, indent=2)
        typer.echo(f"\nJSON saved: {output_json}")

    if output_report:
        output_report.parent.mkdir(parents=True, exist_ok=True)
        with open(output_report, "w") as f:
            f.write(report)
        typer.echo(f"Report saved: {output_report}")

    # Print report to stdout if no file output specified
    if not output_report:
        typer.echo("\n" + report)


if __name__ == "__main__":
    app()
