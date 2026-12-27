#!/usr/bin/env python3
"""Unified treebank processor for LatinCy.

Replaces the six individual process_*.py scripts with a single entry point
driven by the treebank_rules/ registry.

Usage:
    python scripts/process_treebank.py --treebank proiel --verbose --force
    python scripts/process_treebank.py --treebank all --verbose --force
"""

from pathlib import Path
from typing import Optional
import typer
import conllu

from harmonize.normalize import clean_text, latin_norm, validate_token, normalize_xpos, log_xpos_mismatch
from harmonize.standardize import apply_all_standardization
from harmonize.xpos import refine_xpos, refine_xpos_sentence
from harmonize.oblique_args import reinstate_oblique_args
from harmonize.gerund import harmonize_gerunds
from harmonize.pipeline import run_treebank_processor, sort_feats
from harmonize.closed_class import (demote_retagged_subordinators, harmonize_closed_class,
                                    restore_nonleaf_policy_det, subordinating_quatenus)
from harmonize.standardize import finalize_feats
from treebanks import get_treebank_config, list_treebanks, TreebankConfig


def build_token_processor(config: TreebankConfig):
    """Build a token processor function from a TreebankConfig.

    The processing order matches the original per-treebank scripts:

    For treebanks with validate_and_clean=True (PROIEL, CIRCSE):
        1. pre_processor hook (e.g., CIRCSE pronoun lemma handling)
        2. validate_token -> filter invalid
        3. clean_text + latin_norm on form/lemma
        4. Treebank-specific upos_rules (in order)
        5. normalize_xpos (AFTER upos rules — reflects corrected UPOS)
        6. log_xpos_mismatch
        7. apply_all_standardization

    For treebanks with validate_and_clean=False (ITTB, LLCT, Perseus, UDante):
        1. apply_all_standardization
        2. Treebank-specific upos_rules (in order)
        3. normalize_xpos (AFTER upos rules)
        4. log_xpos_mismatch
    """
    treebank_name = config.display_name

    def process_token(token: conllu.Token) -> Optional[conllu.Token]:
        if config.validate_and_clean:
            # PROIEL/CIRCSE path: validate, clean, then standardize
            if config.pre_processor:
                token = config.pre_processor(token)

            if not validate_token(token):
                return None

            if token.get("form"):
                token["form"] = clean_text(latin_norm(token["form"]))
            if token.get("lemma"):
                token["lemma"] = clean_text(latin_norm(token["lemma"]))

            # Treebank-specific UPOS rules, then the closed-class map
            for rule in config.upos_rules:
                token = rule(token)
            harmonize_closed_class(token, config.name)

            # Normalize XPOS (after UPOS rules so it reflects corrected UPOS)
            upos = token.get("upos", "_")
            xpos = normalize_xpos(upos)
            token["xpos"] = xpos

            # Log mismatches
            log_xpos_mismatch(treebank_name, upos, xpos, token)

            # Shared standardization
            token = apply_all_standardization(token)

            # Second pass: XPOS expansion (overlays refined tags)
            token = refine_xpos(token)
        else:
            # ITTB/LLCT/Perseus/UDante path: normalize v→u/j→i, then standardize
            if token.get("form"):
                token["form"] = latin_norm(token["form"])
            if token.get("lemma"):
                token["lemma"] = latin_norm(token["lemma"])

            token = apply_all_standardization(token, feats_policy=False)

            # Treebank-specific UPOS rules, then the closed-class map
            for rule in config.upos_rules:
                token = rule(token)
            harmonize_closed_class(token, config.name)
            # Rich features + FEATS policy on the final UPOS (ordinals NOUN->ADJ,
            # Perseus unus NUM->DET, Harrington duo ADJ->NUM)
            token = finalize_feats(token)

            # Normalize XPOS (after UPOS rules)
            upos = token.get("upos", "_")
            xpos = normalize_xpos(upos)
            token["xpos"] = xpos

            # Log mismatches
            log_xpos_mismatch(treebank_name, upos, xpos, token)

            # Second pass: XPOS expansion (overlays refined tags)
            token = refine_xpos(token)

        return token

    return process_token


def process_single_treebank(
    name: str,
    input_dir: Optional[Path],
    output_dir: Optional[Path],
    verbose: bool,
    force: bool,
    **kwargs,
) -> None:
    """Process a single treebank using its registry config."""
    config = get_treebank_config(name)

    # Treebanks with custom_processor (e.g., LASLA) handle their own pipeline
    if config.custom_processor is not None:
        config.custom_processor(
            config=config,
            input_dir=input_dir,
            output_dir=output_dir,
            verbose=verbose,
            force=force,
            **kwargs,
        )
        return

    token_processor = build_token_processor(config)

    # Chain shared XPOS refinement, oblique-arg reinstatement, and any
    # treebank-specific post-processor.
    def combined_post_processor(tokens: list) -> None:
        demote_retagged_subordinators(tokens)
        restore_nonleaf_policy_det(tokens, config.name)
        subordinating_quatenus(tokens)
        refine_xpos_sentence(tokens)
        reinstate_oblique_args(tokens)
        if config.sentence_post_processor:
            config.sentence_post_processor(tokens)
        # Gerund vs gerundive needs the tree (agreement, sum, prepositions), so it
        # runs per sentence after the token-level harmonization.
        harmonize_gerunds(tokens)

    # Use provided dirs or config defaults
    effective_input = input_dir if input_dir else config.default_input_dir
    effective_output = output_dir if output_dir else Path("assets/processed")

    run_treebank_processor(
        treebank_name=config.name,
        default_input_dir=config.default_input_dir,
        splits=config.splits,
        filename_pattern=config.input_filename_pattern,
        output_filename_pattern=config.output_filename_pattern,
        token_processor=token_processor,
        sentence_processor=config.sentence_processor,
        sentence_post_processor=combined_post_processor,
        sentence_splitter=config.sentence_splitter,
        processing_notes=config.processing_notes,
        input_dir=effective_input,
        output_dir=effective_output,
        verbose=verbose,
        force=force,
    )


def finalize_harrington(output_dir: Optional[Path], verbose: bool = False) -> dict:
    """Harrington post-steps that need every other processed file: leakage/redundancy
    filter, then LASLA gold-morph synthesis, both in place on the processed file.

    Runs after the per-treebank loop (``--treebank all``) and after ``--treebank
    harrington``, so the released file is always the filtered, synthesized one —
    never a raw re-process (which leaked 370 dev/test sentences in 3.10.10-3.10.13).
    """
    from filter_perseus_overlap import filter_processed  # noqa: PLC0415
    from synthesize_lasla_harrington import synthesize_processed  # noqa: PLC0415

    out = output_dir if output_dir else Path("assets/processed")
    harr = out / "la_harrington-ud-train.conllu"
    needed = [harr, out / "la_lasla-ud-train.conllu"] + [
        out / f"la_{tb}-ud-{split}.conllu"
        for tb in list_treebanks() if not get_treebank_config(tb).train_only
        for split in ("dev", "test")
        if split in get_treebank_config(tb).splits
    ]
    missing = [str(p) for p in needed if not p.exists()]
    if missing:
        typer.echo(f"Harrington finalize: missing processed inputs: {missing}", err=True)
        raise typer.Exit(1)
    f = filter_processed(out)
    s = synthesize_processed(out)
    bad = _drop_invalid_trees(harr)
    typer.echo(
        f"Harrington finalize: in={f['in']} leakage_dropped={f['leakage_dropped']} "
        f"redundancy_dropped={f['redundancy_dropped']} kept={f['kept']}; "
        f"synthesized={s['synthesized']} hard={s['replaced']} no_twin={s['passthrough']}; "
        f"invalid_trees_dropped={bad}"
    )
    return {"filter": f, "synthesis": s, "invalid_trees_dropped": bad}


def _drop_invalid_trees(path: Path) -> int:
    """Drop sentences that are not a single-rooted, acyclic tree (silver residue
    of sentence decomposition); returns the number dropped."""
    sents = conllu.parse(path.read_text(encoding="utf-8"))
    kept = []
    for s in sents:
        toks = [t for t in s if isinstance(t["id"], int)]
        heads = {t["id"]: t["head"] for t in toks}
        ok = sum(1 for h in heads.values() if h == 0) == 1 and all(
            h == 0 or h in heads for h in heads.values())
        if ok:
            for start in heads:
                seen, cur = set(), start
                while cur != 0 and ok:
                    if cur in seen:
                        ok = False
                    seen.add(cur)
                    cur = heads.get(cur, 0)
        if ok:
            sort_feats(s)
            kept.append(s)
    path.write_text("".join(s.serialize() for s in kept), encoding="utf-8")
    return len(sents) - len(kept)


def main(
    treebank: str = typer.Option(
        ...,
        "--treebank",
        "-t",
        help="Treebank to process (circse, proiel, ittb, llct, perseus, udante, lasla, or 'all')",
    ),
    input_dir: Optional[Path] = typer.Option(
        None,
        "--input-dir",
        "-i",
        help="Override input directory",
    ),
    output_dir: Optional[Path] = typer.Option(
        None,
        "--output-dir",
        "-o",
        help="Override output directory",
    ),
    verbose: bool = typer.Option(
        False, "--verbose", "-v", help="Enable verbose output"
    ),
    force: bool = typer.Option(
        False, "--force", "-f", help="Overwrite existing processed files"
    ),
    model: Optional[str] = typer.Option(
        None, "--model",
        help="spaCy model for silver Gender annotation (LASLA only)",
    ),
    kaikki: Optional[Path] = typer.Option(
        None, "--kaikki",
        help="Path to kaikki JSONL for heuristic Gender resolution (LASLA only)",
    ),
    seed: int = typer.Option(42, "--seed", help="Random seed for file split (LASLA only)"),
) -> None:
    """Unified treebank processor for LatinCy.

    Processes treebank data with cleaning, normalization, UPOS harmonization,
    XPOS standardization, and punctuation post-processing.
    """
    treebank = treebank.lower()

    # Extra kwargs passed through to custom_processor (e.g., LASLA)
    kwargs = {}
    if model is not None:
        kwargs["model"] = model
    if kaikki is not None:
        kwargs["kaikki_path"] = kaikki
    if seed != 42:
        kwargs["seed"] = seed

    if treebank == "all":
        for name in list_treebanks():
            process_single_treebank(name, input_dir, output_dir, verbose, force, **kwargs)
        finalize_harrington(output_dir, verbose)
    else:
        process_single_treebank(treebank, input_dir, output_dir, verbose, force, **kwargs)
        if treebank == "harrington":
            finalize_harrington(output_dir, verbose)


if __name__ == "__main__":
    typer.run(main)
