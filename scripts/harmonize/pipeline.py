"""Core processing pipeline for treebank data.

Processing order (per file):
  1. sentence_splitter: 1-to-many decomposition (e.g., UDante ;/: splits)
  2. Sentence structure fixes (automatic, all treebanks):
     a. Add final punctuation if missing
     b. Reattach head=0 punct to sentence root word
  3. sentence_processor: per-treebank sentence-level transforms
  4. token_processor: per-token normalization/harmonization
  5. sentence_post_processor: cross-token refinement (e.g., XPOS)
"""

from pathlib import Path
from typing import Dict, Optional, Callable, Union
from datetime import datetime
import typer
import conllu

from restructure.postprocess import (
    add_end_punctuation,
    reattach_root_punct,
    remove_crux_tokens,
)
from harmonize.casing import normalize_sentence_initial_casing, load_casing_consensus


def rebuild_text(tokens) -> str:
    """Sentence text from FORMs: a multiword-token range row stands in for the
    words it covers, empty nodes are skipped, and SpaceAfter=No joins tokens."""
    parts = []
    covered_to = 0
    for tok in tokens:
        tid = tok["id"]
        if isinstance(tid, tuple):
            if len(tid) == 3 and tid[1] == "-":
                parts.append(tok)
                covered_to = tid[2]
            continue  # empty node (n.m)
        if tid <= covered_to:
            continue
        parts.append(tok)
    out = []
    for i, tok in enumerate(parts):
        out.append(tok["form"])
        misc = tok.get("misc") or {}
        if i < len(parts) - 1 and not (isinstance(misc, dict) and misc.get("SpaceAfter") == "No"):
            out.append(" ")
    return "".join(out)


def sort_feats(sentence) -> None:
    """UD requires FEATS sorted by feature name, case-insensitively."""
    for tok in sentence:
        feats = tok.get("feats")
        if isinstance(feats, dict) and feats:
            tok["feats"] = dict(sorted(feats.items(), key=lambda kv: kv[0].lower()))


def process_conllu_file(
    input_file: Path,
    output_file: Path,
    token_processor: Callable[[conllu.Token], Optional[conllu.Token]],
    sentence_processor: Optional[
        Callable[[conllu.TokenList], Optional[conllu.TokenList]]
    ] = None,
    sentence_post_processor: Optional[Callable[[list], None]] = None,
    sentence_splitter: Optional[
        Callable[[conllu.TokenList], list[conllu.TokenList]]
    ] = None,
    verbose: bool = False,
) -> Dict[str, int]:
    """Process a CoNLL-U file with custom token and sentence processors.

    Args:
        input_file: Path to input CoNLL-U file
        output_file: Path to output CoNLL-U file
        token_processor: Function to process individual tokens
        sentence_processor: Optional function to process entire sentences
        verbose: Enable verbose output

    Returns:
        Dictionary with processing statistics
    """
    if verbose:
        typer.echo(f"  Processing {input_file.name}")

    stats = {
        "input_sentences": 0,
        "input_tokens": 0,
        "output_sentences": 0,
        "output_tokens": 0,
        "filtered_sentences": 0,
    }

    try:
        with open(input_file, "r", encoding="utf-8") as f:
            sentences = conllu.parse(f.read())
    except Exception as e:
        typer.echo(f"  Error reading {input_file}: {e}", err=True)
        raise typer.Exit(1)

    # Apply sentence splitter (1-to-many) before processing
    if sentence_splitter:
        expanded = []
        split_count = 0
        for sent in sentences:
            result = sentence_splitter(sent)
            if len(result) > 1:
                split_count += 1
            expanded.extend(result)
        if verbose and split_count > 0:
            typer.echo(
                f"    Sentence decomposition: {split_count} sentences split "
                f"({len(sentences)} -> {len(expanded)} sentences)"
            )
        stats["sentences_decomposed"] = split_count
        sentences = expanded

    # Step 2: Sentence structure fixes (automatic, all treebanks)
    casing_consensus = load_casing_consensus()
    punct_added_count = 0
    casing_fixed_count = 0
    crux_removed_count = 0
    for sentence in sentences:
        # 2a. Drop LLCT charter crux '+' scribal marks (renumber + fix heads).
        _, n_crux = remove_crux_tokens(sentence)
        crux_removed_count += n_crux
        sentence, added = add_end_punctuation(sentence)
        if added:
            punct_added_count += 1
        reattach_root_punct(sentence)
        # 2c. Strip sentence-initial positional capitalization (v3.10.11): the
        # converse of standardize.py's PROPN .title() — lowercase a capitalized
        # sentence-initial common word unless it is inherently capital. Fixes the
        # capital⟺PROPN over-fit (Arma=PROPN / Sed at sentence start).
        _, cased = normalize_sentence_initial_casing(sentence, casing_consensus)
        if cased:
            casing_fixed_count += 1
    if verbose and punct_added_count > 0:
        typer.echo(
            f"    Sentence structure: added final punct to {punct_added_count} "
            f"of {len(sentences)} sentences"
        )
    if verbose and casing_fixed_count > 0:
        typer.echo(
            f"    Sentence structure: stripped sentence-initial caps on "
            f"{casing_fixed_count} of {len(sentences)} sentences"
        )
    if verbose and crux_removed_count > 0:
        typer.echo(f"    Sentence structure: removed {crux_removed_count} crux '+' tokens")
    stats["punctuation_added"] = punct_added_count
    stats["casing_normalized"] = casing_fixed_count
    stats["crux_removed"] = crux_removed_count

    processed_sentences = []

    for sentence in sentences:
        stats["input_sentences"] += 1
        stats["input_tokens"] += len(sentence)

        # Process sentence if processor provided
        if sentence_processor:
            sentence = sentence_processor(sentence)
            if sentence is None:
                stats["filtered_sentences"] += 1
                continue

        # Process individual tokens
        processed_tokens = []
        for token in sentence:
            # Skip multiword tokens (they have ranges like "1-2")
            if isinstance(token["id"], tuple):
                continue

            processed_token = token_processor(token)
            if processed_token is not None:
                processed_tokens.append(processed_token)

        # Skip sentences with no valid tokens
        if not processed_tokens:
            stats["filtered_sentences"] += 1
            continue

        # Sentence-level post-processing (e.g., cross-token XPOS refinement)
        if sentence_post_processor:
            sentence_post_processor(processed_tokens)

        # Recreate TokenList with metadata
        processed_sentence = conllu.TokenList(processed_tokens)
        if hasattr(sentence, "metadata"):
            processed_sentence.metadata = dict(sentence.metadata)
            # Rebuild text from processed token forms (latin_norm may have
            # changed v→u, j→i, etc.): multiword-token surface forms stand in
            # for their words and SpaceAfter=No is honored (UD validator L2).
            processed_sentence.metadata["text"] = rebuild_text(processed_tokens)

        processed_sentences.append(processed_sentence)
        stats["output_sentences"] += 1
        stats["output_tokens"] += len(processed_sentence)

    # Write output
    try:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, "w", encoding="utf-8") as f:
            for sentence in processed_sentences:
                sort_feats(sentence)
                f.write(sentence.serialize())

        if verbose:
            typer.echo(
                f"    Saved {len(processed_sentences)} sentences to {output_file.name}"
            )

    except Exception as e:
        typer.echo(f"    Error writing {output_file}: {e}", err=True)
        raise typer.Exit(1)

    return stats


def validate_directories(
    input_dir: Path, output_dir: Path, force: bool = False, verbose: bool = False
) -> None:
    """Validate input and output directories.

    Args:
        input_dir: Input directory path
        output_dir: Output directory path
        force: Whether to overwrite existing files
        verbose: Enable verbose output
    """
    if not input_dir.exists():
        typer.echo(f"Input directory not found: {input_dir}")
        raise typer.Exit(1)

    if not output_dir.exists():
        output_dir.mkdir(parents=True, exist_ok=True)
        if verbose:
            typer.echo(f"Created output directory: {output_dir}")

    # Check for existing processed files
    existing_files = list(output_dir.glob("*.conllu"))
    if existing_files and not force:
        typer.echo("Processed files already exist. Use --force to overwrite.")
        raise typer.Exit(1)


def process_splits(
    input_dir: Path,
    output_dir: Path,
    splits: list[str],
    input_filename_pattern: str,
    output_filename_pattern: str,
    token_processor: Callable[[conllu.Token], Optional[conllu.Token]],
    sentence_processor: Optional[
        Callable[[conllu.TokenList], Optional[conllu.TokenList]]
    ] = None,
    sentence_post_processor: Optional[Callable[[list], None]] = None,
    sentence_splitter: Optional[
        Callable[[conllu.TokenList], list[conllu.TokenList]]
    ] = None,
    verbose: bool = False,
) -> Dict[str, Dict[str, int]]:
    """Process train/dev/test splits with custom processors.

    Args:
        input_dir: Input directory containing splits
        output_dir: Output directory for processed files
        splits: List of split names (e.g., ["train", "dev", "test"])
        input_filename_pattern: Pattern with {split} placeholder for input filenames
        output_filename_pattern: Pattern with {split} placeholder for output filenames
        token_processor: Function to process individual tokens
        sentence_processor: Optional function to process entire sentences
        sentence_post_processor: Optional function for cross-token refinement
        verbose: Enable verbose output

    Returns:
        Dictionary mapping split names to processing statistics
    """
    all_stats = {}

    for split in splits:
        input_file = input_dir / input_filename_pattern.format(split=split)
        output_file = output_dir / output_filename_pattern.format(split=split)

        if not input_file.exists():
            if verbose:
                typer.echo(f"  {split} file not found: {input_file}")
            continue

        stats = process_conllu_file(
            input_file, output_file, token_processor, sentence_processor,
            sentence_post_processor, sentence_splitter, verbose
        )
        all_stats[split] = stats

    return all_stats


def generate_report(
    output_dir: Path,
    treebank_name: str,
    total_stats: Union[Dict[str, int], Dict[str, Dict[str, int]]],
    processing_notes: Optional[list[str]] = None,
) -> Path:
    """Generate a processing report.

    Args:
        output_dir: Directory to save the report (not used, reports go to reports/)
        treebank_name: Name of the treebank (e.g., "proiel", "circse")
        total_stats: Processing statistics
        processing_notes: Optional list of processing notes

    Returns:
        Path to the generated report file
    """
    # Save reports to reports/ directory instead of output_dir
    reports_dir = Path("reports")
    reports_dir.mkdir(exist_ok=True)
    report_path = reports_dir / f"{treebank_name}_processing_report.txt"
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    report_lines = [
        f"{treebank_name.upper()} Treebank Processing Report",
        "=" * 50,
        f"Generated: {timestamp}",
        "",
        "Processing Statistics:",
    ]

    # Handle both flat stats (PROIEL) and nested stats (CIRCSE)
    if isinstance(total_stats, dict) and all(
        isinstance(v, dict) for v in total_stats.values()
    ):
        # Nested stats (CIRCSE format)
        for split, stats in total_stats.items():
            if isinstance(stats, dict):
                report_lines.extend(
                    [
                        f"  {split.capitalize()}:",
                        f"    Input: {stats.get('input_sentences', 0)} sentences, {stats.get('input_tokens', 0)} tokens",
                        f"    Output: {stats.get('final_sentences', stats.get('output_sentences', 0))} sentences, {stats.get('final_tokens', stats.get('output_tokens', 0))} tokens",
                        f"    Punctuation added: {stats.get('punctuation_added', 0)}",
                    ]
                )
    else:
        # Flat stats (PROIEL format)
        if isinstance(total_stats, dict):
            report_lines.extend(
                [
                    f"  Input: {total_stats.get('input_sentences', 0)} sentences, {total_stats.get('input_tokens', 0)} tokens",
                    f"  Output: {total_stats.get('output_sentences', 0)} sentences, {total_stats.get('output_tokens', 0)} tokens",
                ]
            )

            input_sentences = total_stats.get("input_sentences", 0)
            output_sentences = total_stats.get("output_sentences", 0)
            if (
                isinstance(input_sentences, int)
                and isinstance(output_sentences, int)
                and input_sentences > 0
            ):
                retention_rate = (output_sentences / input_sentences) * 100
                report_lines.append(f"  Retention rate: {retention_rate:.1f}%")

    if processing_notes:
        report_lines.extend(
            [
                "",
                "Processing Notes:",
            ]
            + [f"  {note}" for note in processing_notes]
        )

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))

    return report_path


def run_treebank_processor(
    treebank_name: str,
    default_input_dir: Path,
    splits: list[str],
    filename_pattern: str,
    token_processor: Callable[[conllu.Token], Optional[conllu.Token]],
    sentence_processor: Optional[
        Callable[[conllu.TokenList], Optional[conllu.TokenList]]
    ] = None,
    sentence_post_processor: Optional[Callable[[list], None]] = None,
    sentence_splitter: Optional[
        Callable[[conllu.TokenList], list[conllu.TokenList]]
    ] = None,
    processing_notes: Optional[list[str]] = None,
    input_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    output_filename_pattern: Optional[str] = None,
    verbose: bool = False,
    force: bool = False,
) -> None:
    """Main entry point for treebank processing.

    Args:
        treebank_name: Name of the treebank (e.g., "proiel", "circse")
        default_input_dir: Default input directory if none provided
        splits: List of split names to process
        filename_pattern: Pattern with {split} placeholder for input filenames
        token_processor: Function to process individual tokens
        sentence_processor: Optional function to process entire sentences
        sentence_post_processor: Optional function for cross-token refinement
        processing_notes: Optional list of processing notes for the report
        input_dir: Input directory (uses default if None)
        output_dir: Output directory (uses assets/processed if None)
        output_filename_pattern: Pattern for output filenames (uses filename_pattern if None)
        verbose: Enable verbose output
        force: Overwrite existing files
    """
    if input_dir is None:
        input_dir = default_input_dir
    if output_dir is None:
        output_dir = Path("assets/processed")
    if output_filename_pattern is None:
        output_filename_pattern = filename_pattern

    if verbose:
        typer.echo(f"Processing {treebank_name.upper()} treebank data...")
        typer.echo(f"Input directory: {input_dir}")
        typer.echo(f"Output directory: {output_dir}")

    validate_directories(input_dir, output_dir, force, verbose)

    total_stats = process_splits(
        input_dir,
        output_dir,
        splits,
        filename_pattern,
        output_filename_pattern,
        token_processor,
        sentence_processor,
        sentence_post_processor,
        sentence_splitter,
        verbose,
    )

    report_path = generate_report(
        output_dir, treebank_name, total_stats, processing_notes
    )

    if verbose:
        # Calculate totals for summary
        if isinstance(total_stats, dict) and all(
            isinstance(v, dict) for v in total_stats.values()
        ):
            total_sentences = sum(
                stats.get("final_sentences", stats.get("output_sentences", 0))
                for stats in total_stats.values()
            )
            total_tokens = sum(
                stats.get("final_tokens", stats.get("output_tokens", 0))
                for stats in total_stats.values()
            )
        else:
            total_sentences = total_stats.get("output_sentences", 0)
            total_tokens = total_stats.get("output_tokens", 0)

        typer.echo("\nTotal Processing Results:")
        typer.echo(
            f"  Processed {total_sentences:,} sentences with {total_tokens:,} tokens"
        )
        typer.echo(f"Report saved to: {report_path}")

    typer.echo(f"{treebank_name.upper()} processing complete!")
