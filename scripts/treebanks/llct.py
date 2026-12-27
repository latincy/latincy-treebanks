"""LLCT treebank configuration.

LLCT-specific harmonization (2026-02-02):

UPOS Harmonization: `qui` DET -> PRON
- LLCT tags `qui` as DET in 27% of cases (1,116/4,200).
- Other treebanks use PRON 94%+ of the time.
- Decision: Harmonize to PRON for cross-treebank consistency.

See: .claude/DEV_PLAN.md "Deep Dive Findings" section
"""

from pathlib import Path
import conllu

from ._base import TreebankConfig


def harmonize_qui(token: conllu.Token) -> conllu.Token:
    """Harmonize LLCT qui DET -> PRON."""
    if token.get("lemma", "").lower() == "qui" and token.get("upos") == "DET":
        token["upos"] = "PRON"
    return token


config = TreebankConfig(
    name="llct",
    display_name="LLCT",
    default_input_dir=Path("assets/raw/UD_Latin-LLCT"),
    splits=["train", "dev", "test"],
    input_filename_pattern="la_llct-ud-{split}.conllu",
    output_filename_pattern="la_llct-ud-{split}.conllu",
    upos_rules=[harmonize_qui],
    validate_and_clean=False,
    processing_notes=[
        "- UPOS harmonization: qui DET -> PRON (~1,116 tokens)",
        "- LatinCy standard XPOS tagset with maximal UPOS alignment",
    ],
)
