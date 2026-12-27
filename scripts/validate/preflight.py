#!/usr/bin/env python3
"""Pre-harmonization treebank preflight check.

Inspects raw CoNLL-U files BEFORE any processing to document what the
treebank contains. This establishes a baseline so we know exactly what
harmonization needs to do.

Checks:
- Orthography: u/v, i/j, macrons, accents, ligatures (ae/oe), long-s
- Capitalization: sentence-initial caps, all-lowercase forms
- Punctuation: final punct, internal punct, punct forms
- Dependencies: full, partial, or none
- XPOS scheme: tag inventory
- FEATS inventory: which features, non-standard ones
- MWT (multi-word tokens): count and examples
- Basic stats: sentence count, token count, avg length

Usage:
    python scripts/preflight.py --input-dir assets/raw/UD_Latin-CIRCSE
    python scripts/preflight.py --input-dir assets/raw/UD_Latin-CIRCSE --output-json reports/circse-preflight.json --output-md reports/circse-preflight.md
"""

import json
import re
import unicodedata
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Optional

import typer

app = typer.Typer()

MACRON_CHARS = set("āēīōūȳĀĒĪŌŪȲ")
LIGATURE_CHARS = {"æ", "Æ", "œ", "Œ"}
LONG_S = {"ſ"}
ACCENT_CATEGORIES = {"Mn"}  # Unicode combining marks


def has_accents(text: str) -> bool:
    """Check if text contains diacritical marks (beyond macrons/ligatures)."""
    for c in text:
        if unicodedata.category(c) in ACCENT_CATEGORIES:
            return True
    return False


def analyze_file(filepath: Path) -> dict:
    """Analyze a single CoNLL-U file."""
    stats = {
        "file": filepath.name,
        "sentences": 0,
        "tokens": 0,
        "sent_lengths": [],
        # Orthography
        "forms_with_v": Counter(),
        "forms_with_j": Counter(),
        "forms_with_macron": Counter(),
        "forms_with_accent": Counter(),
        "forms_with_ligature": Counter(),
        "forms_with_long_s": Counter(),
        "forms_with_upper_v": Counter(),
        # Capitalization
        "sent_initial_upper": 0,
        "sent_initial_lower": 0,
        "all_upper_forms": Counter(),
        # Punctuation
        "has_final_punct": 0,
        "no_final_punct": 0,
        "final_punct_forms": Counter(),
        "internal_punct_forms": Counter(),
        # Dependencies
        "tokens_with_dep": 0,
        "tokens_without_dep": 0,
        "dep_labels": Counter(),
        "root_count": 0,
        # XPOS
        "xpos_tags": Counter(),
        # UPOS
        "upos_tags": Counter(),
        # FEATS
        "feat_keys": Counter(),
        "feat_key_values": {},
        # MWT
        "mwt_count": 0,
        "mwt_examples": [],
    }

    current_sentence_tokens = []
    current_sentence_text = ""

    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")

            if line.startswith("# text = "):
                current_sentence_text = line[9:]
                continue

            if line.startswith("#"):
                continue

            if line == "":
                if current_sentence_tokens:
                    _process_sentence(stats, current_sentence_tokens, current_sentence_text)
                    current_sentence_tokens = []
                    current_sentence_text = ""
                continue

            parts = line.split("\t")
            if len(parts) < 10:
                continue

            current_sentence_tokens.append(parts)

        # Last sentence
        if current_sentence_tokens:
            _process_sentence(stats, current_sentence_tokens, current_sentence_text)

    return stats


def _process_sentence(stats: dict, tokens: list, text: str) -> None:
    """Process a single sentence's tokens."""
    stats["sentences"] += 1

    # Separate MWT range lines from real tokens
    real_tokens = []
    for parts in tokens:
        token_id = parts[0]

        # MWT range line (e.g., "19-20")
        if "-" in token_id:
            stats["mwt_count"] += 1
            if len(stats["mwt_examples"]) < 20:
                stats["mwt_examples"].append({
                    "id": token_id,
                    "form": parts[1],
                    "components": [],
                })
            continue

        # Skip empty nodes (e.g., "1.1")
        if "." in token_id:
            continue

        real_tokens.append(parts)

    # Fill in MWT component info
    for parts in tokens:
        if "-" not in parts[0] and "." not in parts[0]:
            for mwt in stats["mwt_examples"]:
                id_range = mwt["id"].split("-")
                tok_id = parts[0]
                if int(id_range[0]) <= int(tok_id) <= int(id_range[1]):
                    if len(mwt["components"]) < 5:
                        mwt["components"].append(parts[1])

    stats["tokens"] += len(real_tokens)
    stats["sent_lengths"].append(len(real_tokens))

    if not real_tokens:
        return

    # Capitalization: check first real token
    first_form = real_tokens[0][1]
    if first_form and first_form[0].isupper():
        stats["sent_initial_upper"] += 1
    elif first_form and first_form[0].islower():
        stats["sent_initial_lower"] += 1

    # Check each token
    for parts in real_tokens:
        form = parts[1]
        upos = parts[3]
        xpos = parts[4]
        feats = parts[5]
        head = parts[6]
        deprel = parts[7]

        # Orthography checks on form
        if any(c in form.lower() for c in "v"):
            stats["forms_with_v"][form] += 1
        if "V" in form:
            stats["forms_with_upper_v"][form] += 1
        if any(c in form.lower() for c in "j"):
            stats["forms_with_j"][form] += 1
        if any(c in form for c in MACRON_CHARS):
            stats["forms_with_macron"][form] += 1
        if any(c in form for c in LIGATURE_CHARS):
            stats["forms_with_ligature"][form] += 1
        if any(c in form for c in LONG_S):
            stats["forms_with_long_s"][form] += 1
        if has_accents(form):
            stats["forms_with_accent"][form] += 1

        # All-uppercase
        if form.isupper() and len(form) > 1:
            stats["all_upper_forms"][form] += 1

        # UPOS / XPOS
        stats["upos_tags"][upos] += 1
        if xpos and xpos != "_":
            stats["xpos_tags"][xpos] += 1

        # FEATS
        if feats and feats != "_":
            for pair in feats.split("|"):
                if "=" in pair:
                    key, val = pair.split("=", 1)
                    stats["feat_keys"][key] += 1
                    if key not in stats["feat_key_values"]:
                        stats["feat_key_values"][key] = Counter()
                    stats["feat_key_values"][key][val] += 1

        # Dependencies
        if deprel and deprel != "_" and head and head != "_":
            stats["tokens_with_dep"] += 1
            stats["dep_labels"][deprel] += 1
            if deprel == "root":
                stats["root_count"] += 1
        else:
            stats["tokens_without_dep"] += 1

    # Punctuation: check last token
    last_upos = real_tokens[-1][3]
    last_form = real_tokens[-1][1]
    if last_upos == "PUNCT":
        stats["has_final_punct"] += 1
        stats["final_punct_forms"][last_form] += 1
    else:
        stats["no_final_punct"] += 1

    # Internal punctuation
    for parts in real_tokens[:-1]:
        if parts[3] == "PUNCT":
            stats["internal_punct_forms"][parts[1]] += 1


def make_serializable(obj):
    """Convert Counter to dict for JSON."""
    if isinstance(obj, Counter):
        return dict(obj.most_common())
    if isinstance(obj, dict):
        return {k: make_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [make_serializable(v) for v in obj]
    return obj


def generate_report(combined: dict) -> str:
    """Generate markdown report from combined stats."""
    lines = []
    lines.append(f"# Preflight Report: {combined['treebank']}")
    lines.append(f"")
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append(f"")

    # Basic stats
    lines.append("## Basic Stats")
    lines.append("")
    lines.append("| Split | Sentences | Tokens | Avg Length |")
    lines.append("|-------|-----------|--------|------------|")
    for fs in combined["files"]:
        avg = sum(fs["sent_lengths"]) / len(fs["sent_lengths"]) if fs["sent_lengths"] else 0
        lines.append(f"| {fs['file']} | {fs['sentences']:,} | {fs['tokens']:,} | {avg:.1f} |")
    total_sents = sum(f["sentences"] for f in combined["files"])
    total_toks = sum(f["tokens"] for f in combined["files"])
    lines.append(f"| **TOTAL** | **{total_sents:,}** | **{total_toks:,}** | |")

    # Orthography
    lines.append("")
    lines.append("## Orthography")
    lines.append("")

    v_count = sum(sum(f["forms_with_v"].values()) for f in combined["files"])
    v_types = set()
    for f in combined["files"]:
        v_types.update(f["forms_with_v"].keys())

    j_count = sum(sum(f["forms_with_j"].values()) for f in combined["files"])
    j_types = set()
    for f in combined["files"]:
        j_types.update(f["forms_with_j"].keys())

    macron_count = sum(sum(f["forms_with_macron"].values()) for f in combined["files"])
    accent_count = sum(sum(f["forms_with_accent"].values()) for f in combined["files"])
    ligature_count = sum(sum(f["forms_with_ligature"].values()) for f in combined["files"])
    long_s_count = sum(sum(f["forms_with_long_s"].values()) for f in combined["files"])
    upper_v_count = sum(sum(f["forms_with_upper_v"].values()) for f in combined["files"])

    lines.append("| Check | Count | Status |")
    lines.append("|-------|-------|--------|")
    lines.append(f"| Forms with lowercase `v` | {v_count:,} ({len(v_types)} types) | {'NEEDS NORMALIZATION' if v_count > 0 else 'CLEAN'} |")
    lines.append(f"| Forms with uppercase `V` | {upper_v_count:,} | {'NEEDS NORMALIZATION' if upper_v_count > 0 else 'CLEAN'} |")
    lines.append(f"| Forms with `j`/`J` | {j_count:,} ({len(j_types)} types) | {'NEEDS NORMALIZATION' if j_count > 0 else 'CLEAN'} |")
    lines.append(f"| Forms with macrons | {macron_count:,} | {'NEEDS NORMALIZATION' if macron_count > 0 else 'CLEAN'} |")
    lines.append(f"| Forms with accents | {accent_count:,} | {'NEEDS NORMALIZATION' if accent_count > 0 else 'CLEAN'} |")
    lines.append(f"| Forms with ligatures (ae/oe) | {ligature_count:,} | {'NEEDS NORMALIZATION' if ligature_count > 0 else 'CLEAN'} |")
    lines.append(f"| Forms with long-s (ſ) | {long_s_count:,} | {'NEEDS NORMALIZATION' if long_s_count > 0 else 'CLEAN'} |")

    if v_count > 0:
        examples = sorted(v_types)[:20]
        lines.append(f"")
        lines.append(f"**v examples**: {', '.join(examples)}")

    if j_count > 0:
        examples = sorted(j_types)[:20]
        lines.append(f"")
        lines.append(f"**j examples**: {', '.join(examples)}")

    # Capitalization
    lines.append("")
    lines.append("## Capitalization")
    lines.append("")
    init_upper = sum(f["sent_initial_upper"] for f in combined["files"])
    init_lower = sum(f["sent_initial_lower"] for f in combined["files"])
    lines.append(f"- Sentences starting with uppercase: {init_upper:,}")
    lines.append(f"- Sentences starting with lowercase: {init_lower:,}")
    if total_sents > 0:
        pct = init_upper / total_sents * 100
        lines.append(f"- Uppercase rate: {pct:.1f}%")

    # Punctuation
    lines.append("")
    lines.append("## Punctuation")
    lines.append("")
    final_punct = sum(f["has_final_punct"] for f in combined["files"])
    no_final = sum(f["no_final_punct"] for f in combined["files"])
    lines.append(f"- Sentences with final PUNCT: {final_punct:,}")
    lines.append(f"- Sentences without final PUNCT: {no_final:,}")

    final_forms = Counter()
    internal_forms = Counter()
    for f in combined["files"]:
        final_forms.update(f["final_punct_forms"])
        internal_forms.update(f["internal_punct_forms"])

    if final_forms:
        lines.append(f"- Final PUNCT forms: {dict(final_forms.most_common(10))}")
    if internal_forms:
        lines.append(f"- Internal PUNCT forms: {dict(internal_forms.most_common(10))}")

    # Dependencies
    lines.append("")
    lines.append("## Dependencies")
    lines.append("")
    with_dep = sum(f["tokens_with_dep"] for f in combined["files"])
    without_dep = sum(f["tokens_without_dep"] for f in combined["files"])
    roots = sum(f["root_count"] for f in combined["files"])
    lines.append(f"- Tokens with dependency: {with_dep:,}")
    lines.append(f"- Tokens without dependency: {without_dep:,}")
    lines.append(f"- Root tokens: {roots:,}")
    if total_toks > 0:
        pct = with_dep / total_toks * 100
        lines.append(f"- Coverage: {pct:.1f}%")

    dep_labels = Counter()
    for f in combined["files"]:
        dep_labels.update(f["dep_labels"])
    lines.append(f"- Unique DEPREL labels: {len(dep_labels)}")
    lines.append(f"- Labels: {', '.join(sorted(dep_labels.keys()))}")

    # MWT
    lines.append("")
    lines.append("## Multi-Word Tokens")
    lines.append("")
    mwt_total = sum(f["mwt_count"] for f in combined["files"])
    lines.append(f"- Total MWTs: {mwt_total:,}")

    if mwt_total > 0:
        all_examples = []
        for f in combined["files"]:
            all_examples.extend(f["mwt_examples"])
        seen = set()
        lines.append("")
        lines.append("| Surface | Components |")
        lines.append("|---------|------------|")
        for ex in all_examples:
            if ex["form"] not in seen:
                seen.add(ex["form"])
                comps = " + ".join(ex["components"])
                lines.append(f"| {ex['form']} | {comps} |")
            if len(seen) >= 15:
                break

    # UPOS
    lines.append("")
    lines.append("## UPOS Tags")
    lines.append("")
    upos = Counter()
    for f in combined["files"]:
        upos.update(f["upos_tags"])
    lines.append(f"Unique: {len(upos)}")
    lines.append("")
    lines.append("| UPOS | Count | % |")
    lines.append("|------|-------|---|")
    for tag, count in upos.most_common():
        pct = count / total_toks * 100
        lines.append(f"| {tag} | {count:,} | {pct:.1f}% |")

    # XPOS
    lines.append("")
    lines.append("## XPOS Tags")
    lines.append("")
    xpos = Counter()
    for f in combined["files"]:
        xpos.update(f["xpos_tags"])
    lines.append(f"Unique: {len(xpos)}")
    lines.append("")
    lines.append("| XPOS | Count |")
    lines.append("|------|-------|")
    for tag, count in xpos.most_common():
        lines.append(f"| {tag} | {count:,} |")

    # FEATS
    lines.append("")
    lines.append("## Morphological Features")
    lines.append("")
    feat_keys = Counter()
    for f in combined["files"]:
        feat_keys.update(f["feat_keys"])
    lines.append(f"Unique feature keys: {len(feat_keys)}")
    lines.append("")
    lines.append("| Feature | Count |")
    lines.append("|---------|-------|")
    for key, count in feat_keys.most_common():
        lines.append(f"| {key} | {count:,} |")

    return "\n".join(lines)


@app.command()
def preflight(
    input_dir: Path = typer.Option(
        ..., "--input-dir", "-i",
        help="Directory containing raw CoNLL-U files"
    ),
    output_json: Optional[Path] = typer.Option(
        None, "--output-json", "-j",
        help="Save results as JSON"
    ),
    output_md: Optional[Path] = typer.Option(
        None, "--output-md", "-m",
        help="Save markdown report"
    ),
):
    """Run pre-harmonization checks on raw treebank data."""

    conllu_files = sorted(input_dir.glob("*.conllu"))
    if not conllu_files:
        typer.echo(f"No .conllu files in {input_dir}", err=True)
        raise typer.Exit(1)

    typer.echo(f"Preflight check: {input_dir.name} ({len(conllu_files)} files)")

    combined = {
        "treebank": input_dir.name,
        "timestamp": datetime.now().isoformat(),
        "files": [],
    }

    for filepath in conllu_files:
        typer.echo(f"  Scanning {filepath.name}...")
        stats = analyze_file(filepath)
        combined["files"].append(stats)

    # Summary to stdout
    total_sents = sum(f["sentences"] for f in combined["files"])
    total_toks = sum(f["tokens"] for f in combined["files"])
    v_count = sum(sum(f["forms_with_v"].values()) for f in combined["files"])
    j_count = sum(sum(f["forms_with_j"].values()) for f in combined["files"])
    macron_count = sum(sum(f["forms_with_macron"].values()) for f in combined["files"])
    final_punct = sum(f["has_final_punct"] for f in combined["files"])
    mwt_total = sum(f["mwt_count"] for f in combined["files"])
    with_dep = sum(f["tokens_with_dep"] for f in combined["files"])

    typer.echo(f"\n  {total_sents:,} sents, {total_toks:,} tokens")
    typer.echo(f"  v={v_count}  j={j_count}  macrons={macron_count}  final_punct={final_punct}/{total_sents}  mwt={mwt_total}  deps={with_dep}/{total_toks}")

    # Save outputs
    if output_json:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        with open(output_json, "w") as f:
            json.dump(make_serializable(combined), f, indent=2)
        typer.echo(f"\n  JSON: {output_json}")

    if output_md:
        report = generate_report(combined)
        output_md.parent.mkdir(parents=True, exist_ok=True)
        with open(output_md, "w") as f:
            f.write(report)
        typer.echo(f"  Report: {output_md}")

    if not output_md:
        typer.echo("")
        typer.echo(generate_report(combined))


if __name__ == "__main__":
    app()
