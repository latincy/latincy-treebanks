"""CIRCSE treebank configuration.

CIRCSE-specific processing:
- Pronoun lemma handling (nos/uos preservation before latin_norm)
- Manual corrections for known data errors
- LASLA reference tagset documentation

See: process_circse.py original for full notes.
"""

from pathlib import Path
import conllu

from ._base import TreebankConfig

# LASLA reference tagset (documentation only)
LASLA_REFERENCE_TAGSET = {
    "A": {"latincy": "noun", "lasla": "Substantif"},
    "B": {"latincy": "verb", "lasla": "Verbe"},
    "C": {"latincy": "adjective", "lasla": "Adjectif"},
    "D": {"latincy": "number", "lasla": "Numerel"},
    "E": {"latincy": "pronoun", "lasla": "Pronom personnel"},
    "F": {"latincy": "pronoun", "lasla": "Pronom possessif"},
    "G": {"latincy": "pronoun", "lasla": "Pronom reflexif"},
    "H": {"latincy": "pronoun", "lasla": "Pronom possessif reflexif"},
    "I": {"latincy": "pronoun", "lasla": "Pronom demonstratif"},
    "J": {"latincy": "pronoun", "lasla": "Pronom relatif"},
    "K": {"latincy": "pronoun", "lasla": "Pronom interrogatif"},
    "L": {"latincy": "pronoun", "lasla": "Pronom indefini"},
    "M": {"latincy": "adverb", "lasla": "Adverbe"},
    "N": {"latincy": "adverb", "lasla": "Adverbe relatif"},
    "O": {"latincy": "adverb", "lasla": "Adverbe interrogatif"},
    "P": {"latincy": "adverb", "lasla": "Adverbe negatif"},
    "Q": {"latincy": "adverb", "lasla": "Adverbe interrogatif-negatif"},
    "R": {"latincy": "preposition", "lasla": "Preposition"},
    "S": {"latincy": "conjunction/coordinating", "lasla": "Conjonction de coordination"},
    "T": {"latincy": "conjunction/subordinating", "lasla": "Conjonction de subordination"},
    "U": {"latincy": "interjection", "lasla": "Interjection"},
    "Y": {"latincy": "verb", "lasla": "Verbe (forme particuliere)"},
    "Z": {"latincy": "verb", "lasla": "Auxiliaire (forme particuliere)"},
    "#": {"latincy": "verb", "lasla": "Verbe auxiliaire"},
}


def circse_pre_processor(token: conllu.Token) -> conllu.Token:
    """CIRCSE-specific pre-processing: pronoun lemma handling.

    Must run BEFORE latin_norm so nos/uos are preserved correctly.
    """
    original_lemma = token.get("lemma", "")
    if token.get("upos") == "PRON":
        if original_lemma == "nos":
            token["lemma"] = "nos"
        elif original_lemma == "uos":
            token["lemma"] = "uos"
    return token


config = TreebankConfig(
    name="circse",
    display_name="CIRCSE",
    default_input_dir=Path("assets/raw/UD_Latin-CIRCSE"),
    splits=["train", "dev", "test"],
    input_filename_pattern="la_circse-ud-{split}.conllu",
    output_filename_pattern="la_circse-ud-{split}.conllu",
    upos_rules=[],
    pre_processor=circse_pre_processor,
    reference_tagset=LASLA_REFERENCE_TAGSET,
    processing_notes=[
        "- Manual corrections for known data errors (in-line)",
        "- Latin text normalization (v->u, j->i)",
        "- LatinCy standard XPOS tagset with maximal UPOS alignment",
        "- Pronoun lemma consistency",
        "- No filtering during refactoring phase",
    ],
)
