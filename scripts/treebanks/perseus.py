"""Perseus treebank configuration.

No custom UPOS harmonization rules. Perseus only has train + test splits.
MWT merging: nec/neque MWTs (ne+c/que) merged into single CCONJ tokens.
"""

from pathlib import Path

from ._base import TreebankConfig
from restructure.merge_mwt import merge_nec_mwts

PERSEUS_REFERENCE_TAGSET = {
    "n": {"latincy": "noun", "perseus": "noun"},
    "v": {"latincy": "verb", "perseus": "verb"},
    "t": {"latincy": "verb", "perseus": "participle"},
    "a": {"latincy": "adjective", "perseus": "adjective"},
    "d": {"latincy": "adverb", "perseus": "adverb"},
    "c": {"latincy": "conjunction", "perseus": "conjunction"},
    "r": {"latincy": "preposition", "perseus": "preposition"},
    "p": {"latincy": "pronoun", "perseus": "pronoun"},
    "m": {"latincy": "number", "perseus": "numeral"},
    "i": {"latincy": "interjection", "perseus": "interjection"},
    "e": {"latincy": "interjection", "perseus": "exclamation"},
    "u": {"latincy": "punc", "perseus": "punctuation"},
}

config = TreebankConfig(
    name="perseus",
    display_name="Perseus",
    default_input_dir=Path("assets/raw/UD_Latin-Perseus"),
    splits=["train", "test"],
    input_filename_pattern="la_perseus-ud-{split}.conllu",
    output_filename_pattern="la_perseus-ud-{split}.conllu",
    upos_rules=[],
    validate_and_clean=False,
    sentence_processor=merge_nec_mwts,
    reference_tagset=PERSEUS_REFERENCE_TAGSET,
    processing_notes=[
        "- LatinCy standard XPOS tagset with maximal UPOS alignment",
        "- No treebank-specific UPOS rules",
        "- nec/neque MWTs merged into single CCONJ tokens (100 tokens)",
    ],
)
