"""Shared constants for Latin treebank processing."""

# Strict 1:1 UPOS-to-XPOS mapping — the single source of truth.
# Previously duplicated in every process_*.py file.
UPOS_TO_XPOS = {
    "ADJ": "adjective",
    "ADP": "preposition",
    "ADV": "adverb",
    "AUX": "verb",
    "CCONJ": "conjunction",
    "DET": "determiner",
    "INTJ": "interjection",
    "NOUN": "noun",
    "NUM": "number",
    "PART": "particle",
    "PRON": "pronoun",
    "PROPN": "proper_noun",
    "PUNCT": "punc",
    "SCONJ": "conjunction",
    "VERB": "verb",
    "X": "unknown",
}
