"""Ephemeral investigation and analysis scripts.

Shared utilities for loading CoNLL-U files across analysis scripts.
"""

import conllu
from pathlib import Path


PROCESSED_DIR = Path("assets/processed")

TREEBANK_SPLITS = {
    "CIRCSE": ["train", "dev", "test"],
    "ITTB": ["train", "dev", "test"],
    "LLCT": ["train", "dev", "test"],
    "Perseus": ["train", "test"],
    "PROIEL": ["train", "dev", "test"],
    "UDante": ["train", "dev", "test"],
}


def load_conllu(file_path):
    """Load and parse a CoNLL-U file, returning list of sentences."""
    with open(file_path, "r", encoding="utf-8") as f:
        return conllu.parse(f.read())


def iter_treebank_files(processed_dir=None):
    """Yield (treebank_name, split, file_path) for all treebank files.

    Args:
        processed_dir: Path to processed directory. Defaults to assets/processed.

    Yields:
        Tuples of (treebank_name, split, file_path) for existing files.
    """
    if processed_dir is None:
        processed_dir = PROCESSED_DIR

    processed_dir = Path(processed_dir)

    for treebank, splits in TREEBANK_SPLITS.items():
        tb_lower = treebank.lower()
        for split in splits:
            file_path = processed_dir / f"la_{tb_lower}-ud-{split}.conllu"
            if file_path.exists():
                yield treebank, split, file_path
