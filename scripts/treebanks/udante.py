"""UDante treebank configuration.

No custom UPOS harmonization rules.
Sentence decomposition: split at clean punctuation boundaries (;/:/./?/!).
"""

from pathlib import Path

from ._base import TreebankConfig
from restructure.sent_decompose import decompose_sentence

config = TreebankConfig(
    name="udante",
    display_name="UDante",
    default_input_dir=Path("assets/raw/UD_Latin-UDante"),
    splits=["train", "dev", "test"],
    input_filename_pattern="la_udante-ud-{split}.conllu",
    output_filename_pattern="la_udante-ud-{split}.conllu",
    upos_rules=[],
    validate_and_clean=False,
    sentence_splitter=decompose_sentence,
    processing_notes=[
        "- LatinCy standard XPOS tagset with maximal UPOS alignment",
        "- No treebank-specific UPOS rules",
        "- Sentence decomposition: split at ;/:/./?/! with clean conj boundaries",
    ],
)
