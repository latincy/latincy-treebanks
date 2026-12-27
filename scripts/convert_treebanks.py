#!/usr/bin/env python3
"""Convert processed treebank files to spaCy format and organize them into train/dev/test directories."""

import subprocess
import sys
import tempfile
from typing import Optional
from pathlib import Path
import typer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from restructure.segmentation_scaffold import scaffold_null_heads  # noqa: E402


def convert_conllu_to_spacy(
    input_file: Path, output_dir: Path, n_sents: int = 10
) -> Optional[Path]:
    """Convert a single CoNLL-U file to spaCy format.

    Args:
        input_file: Path to input CoNLL-U file
        output_dir: Directory to save the converted spaCy file
        n_sents: Number of sentences per document

    Returns:
        Path to the converted spaCy file or None if conversion failed
    """
    # Null-HEAD sentences (LASLA) get a flat segmentation scaffold, in a temp copy
    # only — shared CoNLL-U keeps '_' (see restructure/segmentation_scaffold.py).
    text = input_file.read_text(encoding="utf-8")
    scaffolded, n_scaffolded = scaffold_null_heads(text)
    tmpdir = None
    if n_scaffolded:
        tmpdir = tempfile.TemporaryDirectory()
        input_file = Path(tmpdir.name) / input_file.name
        input_file.write_text(scaffolded, encoding="utf-8")
        print(f"  🧱 segmentation scaffold on {n_scaffolded} null-head sentences")

    cmd = [
        sys.executable,
        "-m",
        "spacy",
        "convert",
        str(input_file),
        str(output_dir),
        "--converter",
        "conllu",
        "--n-sents",
        str(n_sents),
        "--merge-subtokens",
    ]

    print(f"  🔄 Converting {input_file.name}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if tmpdir is not None:
        tmpdir.cleanup()

    if result.returncode != 0:
        print(f"  ❌ Error converting {input_file.name}: {result.stderr}")
        return None

    # Return the expected output file path
    output_file = output_dir / f"{input_file.stem}.spacy"
    return output_file if output_file.exists() else None


def convert_and_organize_treebanks(
    processed_dir: Path = Path("assets/processed"),
    corpus_dir: Path = Path("corpus"),
    n_sents: int = 10,
    verbose: bool = False,
) -> None:
    """Convert processed treebank files and organize them into train/dev/test structure.

    Args:
        processed_dir: Directory containing processed CoNLL-U files
        corpus_dir: Output directory for corpus files
        n_sents: Number of sentences per document
        verbose: Enable verbose output
    """
    if verbose:
        print("🔧 Converting treebank files to spaCy format...")
        print(f"📁 Input directory: {processed_dir}")
        print(f"📁 Output directory: {corpus_dir}")

    # Create output directories
    train_dir = corpus_dir / "train"
    dev_dir = corpus_dir / "dev"
    test_dir = corpus_dir / "test"

    for directory in [train_dir, dev_dir, test_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    # Find all processed CoNLL-U files (all harmonized v3.9+ treebanks)
    conllu_files = sorted(processed_dir.glob("*.conllu"))

    if not conllu_files:
        print(f"❌ No CoNLL-U files found in {processed_dir}")
        return

    # Convert files to appropriate directories
    converted_count = 0
    failed: list[str] = []

    for file_path in conllu_files:
        if "train" in file_path.name:
            if verbose:
                print(f"📋 Found train file: {file_path.name}")
            converted_file = convert_conllu_to_spacy(file_path, train_dir, n_sents)
            if converted_file:
                converted_count += 1
            else:
                failed.append(file_path.name)
        elif "dev" in file_path.name:
            if verbose:
                print(f"📋 Found dev file: {file_path.name}")
            converted_file = convert_conllu_to_spacy(file_path, dev_dir, n_sents)
            if converted_file:
                converted_count += 1
            else:
                failed.append(file_path.name)
        elif "test" in file_path.name:
            if verbose:
                print(f"📋 Found test file: {file_path.name}")
            converted_file = convert_conllu_to_spacy(file_path, test_dir, n_sents)
            if converted_file:
                converted_count += 1
            else:
                failed.append(file_path.name)

    if failed:
        print(f"\n❌ {len(failed)} conversion(s) failed: {failed}")
        raise typer.Exit(1)
    print("\n✅ Conversion complete!")
    print(
        f"📁 {converted_count} files organized in {corpus_dir}/train/, {corpus_dir}/dev/, {corpus_dir}/test/"
    )
    print("🎯 Ready for spaCy training on directory inputs")


def main(
    processed_dir: Path = typer.Option(
        Path("assets/processed"),
        "--processed-dir",
        "-p",
        help="Directory containing processed CoNLL-U files",
    ),
    corpus_dir: Path = typer.Option(
        Path("corpus"),
        "--corpus-dir",
        "-c",
        help="Output directory for corpus files",
    ),
    n_sents: int = typer.Option(
        10,
        "--n-sents",
        "-n",
        help="Number of sentences per document",
    ),
    verbose: bool = typer.Option(
        False, "--verbose", "-v", help="Enable verbose output"
    ),
) -> None:
    """Convert processed treebank files to spaCy format and organize them into directories."""
    convert_and_organize_treebanks(
        processed_dir=processed_dir,
        corpus_dir=corpus_dir,
        n_sents=n_sents,
        verbose=verbose,
    )


if __name__ == "__main__":
    typer.run(main)
