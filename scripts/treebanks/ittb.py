"""ITTB treebank configuration.

ITTB-specific harmonization (2026-02-06):

UPOS Harmonization: Ordinals NOUN -> ADJ
- ~326 tokens: tertius, secundus, quartus, quintus, sextus, septimus, octauus, nonus
- All other treebanks tag these consistently as ADJ.

UPOS Harmonization: `amplus` NOUN -> ADJ
- 427 of 436 cases tagged NOUN in ITTB, all other treebanks use ADJ.

Sentence decomposition: split at clean punctuation boundaries (;/:/./?/!).

See: .claude/reference/NOUN-ADJ-INVESTIGATION.md
"""

from pathlib import Path
import conllu

from ._base import TreebankConfig
from restructure.sent_decompose import decompose_sentence

ITTB_ORDINAL_LEMMAS = {
    "tertius", "secundus", "quartus", "quintus",
    "sextus", "septimus", "octauus", "nonus",
}


def harmonize_ordinals(token: conllu.Token) -> conllu.Token:
    """Harmonize ITTB ordinals NOUN -> ADJ."""
    if token.get("lemma", "").lower() in ITTB_ORDINAL_LEMMAS and token.get("upos") == "NOUN":
        token["upos"] = "ADJ"
    return token


def harmonize_amplus(token: conllu.Token) -> conllu.Token:
    """Harmonize ITTB amplus NOUN -> ADJ."""
    if token.get("lemma", "").lower() == "amplus" and token.get("upos") == "NOUN":
        token["upos"] = "ADJ"
    return token


config = TreebankConfig(
    name="ittb",
    display_name="ITTB",
    default_input_dir=Path("assets/raw/UD_Latin-ITTB"),
    splits=["train", "dev", "test"],
    input_filename_pattern="la_ittb-ud-{split}.conllu",
    output_filename_pattern="la_ittb-ud-{split}.conllu",
    upos_rules=[harmonize_ordinals, harmonize_amplus],
    validate_and_clean=False,
    sentence_splitter=decompose_sentence,
    processing_notes=[
        "- UPOS harmonization: ordinals NOUN -> ADJ (~326 tokens)",
        "- UPOS harmonization: amplus NOUN -> ADJ (~427 tokens)",
        "- LatinCy standard XPOS tagset with maximal UPOS alignment",
        "- Sentence decomposition: split at ;/:/./?/! with clean conj boundaries",
    ],
)
