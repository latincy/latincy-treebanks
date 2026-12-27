"""Base configuration for treebank processing."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional
import conllu


@dataclass
class TreebankConfig:
    """Configuration for processing a single treebank.

    Each treebank defines only what's unique. Everything else (XPOS mapping,
    standardization, Stage 4 post-processing) is handled by the unified processor.
    """

    name: str
    """Lowercase identifier (e.g., 'proiel')."""

    display_name: str
    """Human-readable name (e.g., 'PROIEL')."""

    default_input_dir: Path
    """Default directory for raw treebank files."""

    splits: list[str]
    """Split names to process (e.g., ['train', 'dev', 'test'])."""

    input_filename_pattern: str
    """Pattern with {split} placeholder for input filenames."""

    output_filename_pattern: str
    """Pattern with {split} placeholder for output filenames."""

    upos_rules: list[Callable[[conllu.Token], conllu.Token]] = field(default_factory=list)
    """Treebank-specific UPOS transform functions, applied in order."""

    sentence_processor: Optional[Callable[[conllu.TokenList], Optional[conllu.TokenList]]] = None
    """Optional sentence-level processor (e.g., length filter)."""

    sentence_splitter: Optional[Callable[[conllu.TokenList], list[conllu.TokenList]]] = None
    """Optional 1-to-many sentence splitter (e.g., UDante decomposition).
    Runs BEFORE sentence_processor and token_processor."""

    sentence_post_processor: Optional[Callable[[list], None]] = None
    """Optional post-processor run after token processing on the token list.
    Used for cross-token refinement (e.g., PROIEL deprel subtyping).
    Chained AFTER the shared refine_xpos_sentence."""

    pre_processor: Optional[Callable[[conllu.Token], conllu.Token]] = None
    """Optional pre-processing step (e.g., CIRCSE pronoun lemma handling)."""

    validate_and_clean: bool = True
    """Whether to run validate_token + clean_text + latin_norm.
    PROIEL and CIRCSE use this; ITTB/LLCT/Perseus/UDante do not."""

    train_only: bool = False
    """If True, this treebank feeds the combined TRAIN split only; its dev/test
    are excluded from the canonical (UD-pure) eval. LASLA (gold morph, no real
    split) and Harrington (silver syntax) are train-only. See
    .claude/plans/2026-06-15-canonical-corpus-ssot-design.md."""

    reference_tagset: dict = field(default_factory=dict)
    """Documentation-only reference tagset mapping."""

    processing_notes: list[str] = field(default_factory=list)
    """Notes included in the processing report."""

    custom_processor: Optional[Callable[..., None]] = None
    """Optional callable that replaces the standard run_treebank_processor path.
    Used for treebanks with non-standard input formats (e.g., LASLA CoNLL-U-P).
    Signature: (config, input_dir, output_dir, verbose, force, **kwargs) -> None"""
