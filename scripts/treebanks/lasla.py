"""LASLA treebank configuration and processing.

LASLA provides morphological annotations only (no dependencies).
Input format is CoNLL-U-P (15 columns); output is both .spacy DocBin
and standard .conllu with null deps.

Strategy: Use for morph/tagger/lemmatizer training with frozen parser.
"""

import json
from pathlib import Path
from typing import Optional
from collections import defaultdict
from datetime import datetime

import typer
import spacy
from spacy.tokens import Doc, DocBin

from ._base import TreebankConfig
from harmonize.constants import UPOS_TO_XPOS
from harmonize.gender import (
    build_kaikki_noun_lookup,
    build_lasla_lookups,
    resolve_gender_cascading,
)
from harmonize.normalize import latin_norm
from harmonize.standardize import apply_all_standardization, finalize_feats
from harmonize.closed_class import harmonize_closed_class
from harmonize.gerund import harmonize_gerunds
from harmonize.xpos import refine_xpos, refine_xpos_sentence
from correct.apply import apply_token_overrides
from correct.lasla import LASLA_OVERRIDES
from restructure.conllup import (
    CIRCSE_OVERLAP_FILES,
    parse_conllup_file,
    repair_broken_mwts,
    validate_token_ids,
    expand_mwts,
    add_end_punctuation,
    export_conllu,
    serialize_feats,
    split_files,
)


def _standardize_sentence(sentence: dict) -> None:
    """Apply shared UD+LASLA standardization to all tokens in a sentence."""
    sent_id = sentence.get("metadata", {}).get("sent_id", "")
    for token in sentence["tokens"]:
        if token.get("_is_mwt"):
            continue
        # LASLA upstream fixes: sent_id-keyed overrides
        apply_token_overrides(token, sent_id, LASLA_OVERRIDES)
        # Latin normalization (v->u, j->i) on form and lemma
        form = token.get("form", "")
        if form and form != "_":
            token["form"] = latin_norm(form)
        lemma = token.get("lemma", "")
        if lemma and lemma != "_":
            token["lemma"] = latin_norm(lemma)
        # Initialize XPOS from UPOS (LASLA raw XPOS is CATTEX format;
        # apply_all_standardization expects LatinCy XPOS scheme)
        upos = token.get("upos", "_")
        if upos and upos != "_":
            token["xpos"] = UPOS_TO_XPOS.get(upos, "unknown")
        # Shared standardization pipeline (same as all UD treebanks)
        apply_all_standardization(token, treebank="LASLA", feats_policy=False)
        # Closed-class UPOS to the pooled UD convention (autem/igitur/uero PART, ...)
        if harmonize_closed_class(token, "lasla"):
            token["xpos"] = UPOS_TO_XPOS.get(token["upos"], "unknown")
        # Rich features + FEATS policy on the final UPOS (reliquus/uniuersus ADJ->DET above)
        finalize_feats(token)
        # Second pass: XPOS expansion (overlays refined tags)
        refine_xpos(token)

    # Third pass: sentence-level XPOS refinement for dual-case prepositions
    non_mwt = [t for t in sentence["tokens"] if not t.get("_is_mwt")]
    refine_xpos_sentence(non_mwt)
    # LASLA has no syntax: its own Ger/Gdv labels stand; features are normalized.
    harmonize_gerunds(non_mwt)


def _apply_silver_annotations(
    sentences: list[dict],
    model_nlp: spacy.Language,
    source_file: str = "",
) -> dict:
    """Apply model-based silver Gender annotations.

    LASLA annotates underspecified Gender as comma-separated values
    (e.g., Fem,Masc,Neut). Uses model to predict the single correct
    value from the set of candidates.
    """
    gender_changes = []

    for sent_idx, sentence in enumerate(sentences):
        tokens = [t for t in sentence["tokens"] if not t.get("_is_mwt")]
        needs_model = any(
            t.get("feats") and "Gender" in t["feats"] and "," in t["feats"]["Gender"]
            for t in tokens
        )
        if not needs_model:
            continue

        words = [t["form"] for t in tokens]
        doc = Doc(model_nlp.vocab, words=words)
        for name, proc in model_nlp.pipeline:
            doc = proc(doc)

        for i, token in enumerate(tokens):
            feats = token.get("feats")
            if not (feats and "Gender" in feats and "," in feats["Gender"]):
                continue

            old_gender = feats["Gender"]
            valid_values = set(old_gender.split(","))
            predicted_gender = doc[i].morph.to_dict().get("Gender", "")

            if predicted_gender in valid_values:
                new_gender = predicted_gender
                method = "model"
            else:
                new_gender = old_gender.split(",")[0]
                method = "fallback"

            feats["Gender"] = new_gender
            gender_changes.append({
                "file": source_file,
                "sent_idx": sent_idx,
                "form": token["form"],
                "lemma": token.get("lemma", "_"),
                "old_gender": old_gender,
                "new_gender": new_gender,
                "method": method,
            })

    return {"gender_changes": gender_changes}


def _sentence_to_doc(nlp: spacy.Language, sentence: dict) -> Optional[Doc]:
    """Convert parsed sentence to spaCy Doc.

    LASLA has no dependencies, so we only set text, lemma, pos, tag, morph.
    """
    tokens = [t for t in sentence["tokens"] if not t["_is_mwt"]]
    if not tokens:
        return None

    words = [t["form"] for t in tokens]
    doc = Doc(nlp.vocab, words=words)

    for i, (token, spacy_token) in enumerate(zip(tokens, doc)):
        lemma = token.get("lemma", "_")
        if lemma and lemma != "_":
            spacy_token.lemma_ = lemma

        upos = token.get("upos", "_")
        if upos and upos != "_":
            spacy_token.pos_ = upos
            # Use refined xpos (set by _standardize_sentence → refine_xpos),
            # not the base UPOS_TO_XPOS map which lacks slash-delimited tags
            spacy_token.tag_ = token.get("xpos", UPOS_TO_XPOS.get(upos, "unknown"))

        feats = token.get("feats")
        if feats:
            spacy_token.set_morph(serialize_feats(feats))

    return doc


def _generate_report(stats: dict, output_dir: Path):
    """Generate processing report."""
    report_path = output_dir / "lasla_processing_report.md"

    with open(report_path, "w") as f:
        f.write("# LASLA Processing Report\n\n")
        f.write(f"Generated: {datetime.now().isoformat()}\n\n")

        f.write("## Overview\n\n")
        f.write(f"- **Total files**: {stats['total_files']}\n")
        f.write(f"- **Total sentences**: {stats['total_sentences']:,}\n")
        f.write(f"- **Total tokens**: {stats['total_tokens']:,}\n\n")

        f.write("## Split Statistics\n\n")
        f.write("| Split | Files | Sentences | Tokens |\n")
        f.write("|-------|-------|-----------|--------|\n")
        for split in ["train", "dev", "test"]:
            f.write(f"| {split} | {stats[f'{split}_files']} | "
                    f"{stats[f'{split}_sentences']:,} | {stats[f'{split}_tokens']:,} |\n")

        f.write("\n## POS Distribution\n\n")
        f.write("| POS | Count | % |\n")
        f.write("|-----|-------|---|\n")
        total_pos = sum(stats["pos_counts"].values())
        for pos, count in sorted(stats["pos_counts"].items(),
                                  key=lambda x: -x[1])[:15]:
            pct = count / total_pos * 100
            f.write(f"| {pos} | {count:,} | {pct:.1f}% |\n")

        f.write("\n## Feature Distribution\n\n")
        f.write("| Feature | Values |\n")
        f.write("|---------|--------|\n")
        for feat, values in sorted(stats["feat_counts"].items()):
            val_str = ", ".join(f"{v}({c})" for v, c in
                               sorted(values.items(), key=lambda x: -x[1])[:5])
            f.write(f"| {feat} | {val_str} |\n")

    typer.echo(f"  Report: {report_path}")


def process_lasla(
    config: "TreebankConfig",
    input_dir: Optional[Path],
    output_dir: Optional[Path],
    verbose: bool,
    force: bool,
    model: Optional[str] = None,
    seed: int = 42,
    spacy_output_dir: Optional[Path] = None,
    kaikki_path: Optional[Path] = None,
) -> None:
    """Process LASLA conllup files into spaCy corpus and CoNLL-U.

    This is the custom_processor for the LASLA TreebankConfig, called by
    process_treebank.py when --treebank lasla is specified.
    """
    if input_dir is None:
        input_dir = config.default_input_dir
    conllu_output_dir = output_dir if output_dir else Path("assets/processed")
    if spacy_output_dir is None:
        spacy_output_dir = Path("corpus/lasla")

    typer.echo("Processing LASLA corpus")
    typer.echo(f"   Input: {input_dir}")
    typer.echo(f"   Output (spaCy): {spacy_output_dir}")
    typer.echo(f"   Output (CoNLL-U): {conllu_output_dir}")

    # Find all conllup files, excluding CIRCSE overlap texts
    all_conllup = sorted(input_dir.glob("*.conllup"))
    conllup_files = [f for f in all_conllup if f.name not in CIRCSE_OVERLAP_FILES]
    excluded = len(all_conllup) - len(conllup_files)
    typer.echo(f"   Found {len(all_conllup)} files, excluded {excluded} (CIRCSE overlap)")
    typer.echo(f"   Processing {len(conllup_files)} files")

    if not conllup_files:
        typer.echo("No .conllup files found!", err=True)
        raise typer.Exit(1)

    # Load model for silver annotations (Gender flattening)
    model_nlp = None
    if model:
        typer.echo(f"   Loading model: {model}")
        model_nlp = spacy.load(model, disable=["parser", "ner"])
        typer.echo(f"   Model loaded ({model})")

    # Build Gender resolution lookups (used when no model is loaded)
    kaikki_lookup = {}
    lasla_l1 = {}
    lasla_l2 = {}
    if not model:
        if kaikki_path and kaikki_path.exists():
            typer.echo(f"   Building kaikki Gender lookup from {kaikki_path.name}...")
            kaikki_lookup = build_kaikki_noun_lookup(kaikki_path)
            typer.echo(f"   Kaikki: {len(kaikki_lookup):,} noun lemmas")
        typer.echo("   Building LASLA Gender lookups from unambiguous tokens...")
        lasla_l1, lasla_l2 = build_lasla_lookups(conllup_files)
        typer.echo(f"   LASLA L1: {len(lasla_l1):,} lemmas, L2: {len(lasla_l2):,} entries")

    # Create output directories
    spacy_output_dir.mkdir(parents=True, exist_ok=True)
    conllu_output_dir.mkdir(parents=True, exist_ok=True)

    # Split files
    splits = split_files(conllup_files, seed=seed)
    typer.echo(f"   Split: train={len(splits['train'])}, "
               f"dev={len(splits['dev'])}, test={len(splits['test'])}")

    # Initialize spaCy
    nlp = spacy.blank("la")

    # Statistics
    stats = {
        "total_files": len(conllup_files),
        "total_sentences": 0,
        "total_tokens": 0,
        "pos_counts": defaultdict(int),
        "feat_counts": defaultdict(lambda: defaultdict(int)),
        "mwt_repairs": 0,
        "id_filtered": 0,
        "mwts_expanded": 0,
    }

    all_gender_changes = []

    for split_name, files in splits.items():
        typer.echo(f"\n   Processing {split_name} ({len(files)} files)...")

        docbin = DocBin()
        split_sentences = 0
        split_tokens = 0
        all_conllu_sentences = []

        for filepath in files:
            if verbose:
                typer.echo(f"   {filepath.name}")

            sentences = parse_conllup_file(filepath)

            # Repair broken MWTs
            mwt_stats = repair_broken_mwts(sentences)
            if mwt_stats["total"] > 0:
                stats["mwt_repairs"] += mwt_stats["total"]
                if verbose:
                    typer.echo(f"     Repaired {mwt_stats['total']} broken MWTs")

            # Filter corrupted token ID sequences
            id_stats = validate_token_ids(sentences, verbose=verbose)
            if id_stats["filtered"] > 0:
                stats["id_filtered"] += id_stats["filtered"]
                if verbose:
                    typer.echo(f"     Filtered {id_stats['filtered']} malformed sentences")

            # Gender resolution: model-based or heuristic cascading
            if model_nlp is not None:
                silver_result = _apply_silver_annotations(
                    sentences, model_nlp, source_file=filepath.name
                )
                all_gender_changes.extend(silver_result["gender_changes"])
            else:
                resolved = resolve_gender_cascading(
                    sentences, lasla_l1, lasla_l2, kaikki_lookup
                )
                stats["gender_resolved"] = stats.get("gender_resolved", 0) + resolved

            # Shared standardization pipeline
            for sentence in sentences:
                _standardize_sentence(sentence)

            # Force end punctuation (for senter signal)
            for sentence in sentences:
                add_end_punctuation(sentence)

            for sentence in sentences:
                doc = _sentence_to_doc(nlp, sentence)
                if doc and len(doc) > 0:
                    docbin.add(doc)
                    split_sentences += 1
                    split_tokens += len(doc)

                    for token in doc:
                        stats["pos_counts"][token.pos_] += 1
                        morph_dict = token.morph.to_dict()
                        for feat, val in morph_dict.items():
                            stats["feat_counts"][feat][val] += 1

            all_conllu_sentences.extend(sentences)

        # Save spaCy docbin
        output_path = spacy_output_dir / f"{split_name}.spacy"
        docbin.to_disk(output_path)

        # Export CoNLL-U (expand MWTs). HEAD/DEPREL stay '_': LASLA has no
        # syntax. The spaCy segmentation scaffold is applied only on the way into
        # `spacy convert` (convert_treebanks.py, restructure/segmentation_scaffold).
        mwts_expanded = expand_mwts(all_conllu_sentences)
        stats["mwts_expanded"] += mwts_expanded

        conllu_path = conllu_output_dir / f"la_lasla-ud-{split_name}.conllu"
        export_conllu(all_conllu_sentences, conllu_path)

        stats[f"{split_name}_files"] = len(files)
        stats[f"{split_name}_sentences"] = split_sentences
        stats[f"{split_name}_tokens"] = split_tokens
        stats["total_sentences"] += split_sentences
        stats["total_tokens"] += split_tokens

        typer.echo(f"   {split_sentences:,} sentences, {split_tokens:,} tokens -> {output_path}")
        typer.echo(f"   CoNLL-U -> {conllu_path}")

    # Save silver annotation reports
    if all_gender_changes:
        report_path = spacy_output_dir / "silver_gender_annotations.json"
        with open(report_path, "w") as f:
            json.dump(all_gender_changes, f, indent=2)
        model_count = sum(1 for c in all_gender_changes if c["method"] == "model")
        fallback_count = len(all_gender_changes) - model_count
        typer.echo(f"   Silver Gender: {len(all_gender_changes):,} flattened "
                   f"(model: {model_count:,}, fallback: {fallback_count:,})")

    typer.echo("\n   Generating report...")
    _generate_report(stats, spacy_output_dir)

    typer.echo(f"\n   LASLA processing complete!")
    typer.echo(f"   Total: {stats['total_sentences']:,} sentences, {stats['total_tokens']:,} tokens")
    if stats["mwt_repairs"] > 0:
        typer.echo(f"   MWT repairs: {stats['mwt_repairs']:,} broken tokens fixed")
    if stats["mwts_expanded"] > 0:
        typer.echo(f"   MWTs expanded: {stats['mwts_expanded']:,} range lines removed")
    if stats["id_filtered"] > 0:
        typer.echo(f"   Filtered: {stats['id_filtered']} malformed sentences (corrupted token IDs)")
    if stats.get("gender_resolved", 0) > 0:
        typer.echo(f"   Gender resolved (heuristic): {stats['gender_resolved']:,} multi-valued tokens")


config = TreebankConfig(
    name="lasla",
    display_name="LASLA",
    default_input_dir=Path("assets/raw/LASLA"),
    splits=["train", "dev", "test"],
    input_filename_pattern="*.conllup",
    output_filename_pattern="la_lasla-ud-{split}.conllu",
    train_only=True,
    custom_processor=process_lasla,
    processing_notes=[
        "- CoNLL-U-P input (15 columns -> 10 standard)",
        "- File-based random split (80/10/10)",
        "- MWT repair for broken LASLA conversion bug",
        "- No dependency annotations (morph/tagger/lemmatizer only)",
        "- Dual output: .spacy DocBin + .conllu",
        "- Optional silver Gender annotation via model",
    ],
)
