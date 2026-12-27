#!/usr/bin/env python3
"""Structural validation for CoNLL-U files.

Validates all la_*-ud-*.conllu files in assets/processed/ for:
- Sequential token IDs (1, 2, 3, ...)
- No MWT range lines (no X-Y IDs)
- No double blank lines
- No empty sentences
- Dependency checks (UD treebanks only, skip LASLA):
  - Exactly one root per sentence
  - All HEAD references point to valid token IDs
  - No orphan tokens (HEAD must be 0 or valid ID)
  - No dependency cycles (head chain must reach root)

Reads raw file lines to catch issues the conllu library might normalize.
"""

import re
import sys
from pathlib import Path

import typer

app = typer.Typer()

# LASLA has synthetic deps, skip dep-structure checks
SKIP_DEP_CHECK_TREEBANKS = {"lasla"}


def validate_file(filepath: Path) -> dict:
    """Validate a single CoNLL-U file.

    Returns dict with:
        - errors: list of (line_no, error_type, message)
        - sentences: total sentence count
        - tokens: total token count
    """
    errors = []
    sentences = 0
    tokens = 0

    treebank = _extract_treebank(filepath.name)
    skip_deps = treebank in SKIP_DEP_CHECK_TREEBANKS

    with open(filepath, "r", encoding="utf-8") as f:
        lines = f.readlines()

    # Check for double blank lines
    prev_blank = False
    for line_no, line in enumerate(lines, 1):
        stripped = line.rstrip("\n")
        if stripped == "":
            if prev_blank:
                errors.append((line_no, "double_blank", "Double blank line"))
            prev_blank = True
        else:
            prev_blank = False

    # Parse sentences
    current_tokens = []
    current_start_line = 0

    for line_no, line in enumerate(lines, 1):
        stripped = line.rstrip("\n")

        if stripped == "":
            if current_tokens:
                sentences += 1
                tokens += len(current_tokens)
                _validate_sentence(
                    current_tokens, current_start_line, errors, skip_deps
                )
                current_tokens = []
            continue

        if stripped.startswith("#"):
            if not current_tokens:
                current_start_line = line_no
            continue

        # Token line
        if not current_tokens:
            current_start_line = line_no

        parts = stripped.split("\t")
        if len(parts) < 10:
            errors.append((line_no, "bad_columns", f"Expected 10 columns, got {len(parts)}"))
            continue

        token_id = parts[0]

        # Check for MWT range lines
        if re.match(r"^\d+-\d+$", token_id):
            errors.append((line_no, "mwt_range", f"MWT range line found: {token_id}"))
            continue

        # Skip empty node IDs (e.g., 1.1)
        if "." in token_id:
            continue

        current_tokens.append((line_no, parts))

    # Last sentence (if no trailing newline)
    if current_tokens:
        sentences += 1
        tokens += len(current_tokens)
        _validate_sentence(current_tokens, current_start_line, errors, skip_deps)

    # Check for empty file
    if sentences == 0:
        errors.append((0, "empty_file", "No sentences found"))

    return {"errors": errors, "sentences": sentences, "tokens": tokens}


def _extract_treebank(filename: str) -> str:
    """Extract treebank name from filename like la_proiel-ud-train.conllu."""
    match = re.match(r"la_(\w+)-ud-", filename)
    return match.group(1) if match else ""


def _validate_sentence(
    tokens: list[tuple[int, list[str]]],
    start_line: int,
    errors: list,
    skip_deps: bool,
) -> None:
    """Validate a single sentence's token structure."""
    if not tokens:
        errors.append((start_line, "empty_sentence", "Empty sentence"))
        return

    # Check sequential IDs
    for i, (line_no, parts) in enumerate(tokens):
        expected_id = i + 1
        try:
            actual_id = int(parts[0])
        except ValueError:
            errors.append((line_no, "bad_id", f"Non-integer token ID: {parts[0]}"))
            continue

        if actual_id != expected_id:
            errors.append((
                line_no, "non_sequential_id",
                f"Expected ID {expected_id}, got {actual_id}"
            ))

    if skip_deps:
        return

    # Dependency checks (UD treebanks only)
    valid_ids = set()
    for _, parts in tokens:
        try:
            valid_ids.add(int(parts[0]))
        except ValueError:
            pass

    root_count = 0
    for line_no, parts in tokens:
        head_str = parts[6]
        deprel = parts[7]

        if head_str == "_" or deprel == "_":
            continue

        try:
            head = int(head_str)
        except ValueError:
            errors.append((line_no, "bad_head", f"Non-integer HEAD: {head_str}"))
            continue

        if head == 0:
            if deprel == "root":
                root_count += 1
        elif head not in valid_ids:
            errors.append((
                line_no, "invalid_head",
                f"HEAD {head} not a valid token ID"
            ))

    if root_count == 0:
        errors.append((start_line, "no_root", "No root token in sentence"))
    elif root_count > 1:
        errors.append((start_line, "multiple_roots", f"{root_count} root tokens in sentence"))

    # Cycle detection: follow head chains, check for loops
    head_map = {}
    for _, parts in tokens:
        try:
            tid = int(parts[0])
            head_str = parts[6]
            if head_str != "_":
                head_map[tid] = int(head_str)
        except ValueError:
            pass

    for tid in head_map:
        visited = set()
        cur = tid
        while cur in head_map and cur != 0:
            if cur in visited:
                cycle_ids = sorted(visited)
                errors.append((
                    start_line, "dep_cycle",
                    f"Dependency cycle involving tokens {cycle_ids}"
                ))
                break
            visited.add(cur)
            cur = head_map[cur]


@app.command()
def validate(
    input_dir: Path = typer.Option(
        Path("assets/processed"),
        help="Directory containing CoNLL-U files"
    ),
    pattern: str = typer.Option(
        "la_*-ud-*.conllu",
        help="Glob pattern for files to validate"
    ),
    verbose: bool = typer.Option(False, "-v", "--verbose"),
    output: Path = typer.Option(None, "-o", "--output", help="Write report to file"),
):
    """Validate structural integrity of CoNLL-U files."""

    files = sorted(input_dir.glob(pattern))
    if not files:
        typer.echo(f"No files matching {pattern} in {input_dir}", err=True)
        raise typer.Exit(1)

    lines = []
    lines.append(f"Validating {len(files)} CoNLL-U files in {input_dir}\n")

    total_errors = 0
    total_sentences = 0
    total_tokens = 0

    header = f"{'File':<40} {'Sents':>7} {'Tokens':>8} {'Errors':>7} {'Status':>8}"
    lines.append(header)
    lines.append("-" * 72)

    for filepath in files:
        result = validate_file(filepath)
        n_errors = len(result["errors"])
        total_errors += n_errors
        total_sentences += result["sentences"]
        total_tokens += result["tokens"]

        status = "PASS" if n_errors == 0 else "FAIL"
        lines.append(
            f"{filepath.name:<40} {result['sentences']:>7,} {result['tokens']:>8,} "
            f"{n_errors:>7} {status:>8}"
        )

        if verbose and n_errors > 0:
            for line_no, error_type, message in result["errors"]:
                lines.append(f"  L{line_no}: [{error_type}] {message}")

    lines.append("-" * 72)
    lines.append(
        f"{'TOTAL':<40} {total_sentences:>7,} {total_tokens:>8,} "
        f"{total_errors:>7} {'PASS' if total_errors == 0 else 'FAIL':>8}"
    )

    if total_errors > 0:
        lines.append(f"\n{total_errors} error(s) found. Use -v for details.")
    else:
        lines.append(f"\nAll {len(files)} files passed validation.")

    report = "\n".join(lines)
    typer.echo(report)

    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(report)

    if total_errors > 0:
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
