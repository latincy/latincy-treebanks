"""Tests for sentence-initial casing normalization (v3.10.11).

Locks the ruled convention: strip positional capitals at the sentence-initial
position only; leave all mid-sentence capitals untouched; never lowercase an
inherently-capital token (PROPN / numeral / capitalized-lemma / consensus).
"""
import sys
from pathlib import Path

import conllu
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from harmonize.casing import (  # noqa: E402
    normalize_sentence_initial_casing,
    build_casing_consensus,
    _is_roman_numeral_form,
)

# A tiny fixed consensus so tests don't depend on the built artifact.
CONSENSUS = frozenset({"thebanus", "pannonicus", "romanus"})


def _sent(tokens):
    return conllu.TokenList([
        {"id": i + 1, "form": f, "lemma": l, "upos": u, "xpos": "_",
         "feats": None, "head": 0, "deprel": "_", "deps": None, "misc": None}
        for i, (f, l, u) in enumerate(tokens)
    ])


@pytest.mark.parametrize("form,lemma,upos,expect", [
    ("Sed", "sed", "CCONJ", "sed"),          # positional strip
    ("Pontifex", "pontifex", "NOUN", "pontifex"),  # title-noun still strips
    ("Arma", "arma", "NOUN", "arma"),        # the original bug
    ("Ego", "ego", "PRON", "ego"),
    ("Asiam", "Asia", "PROPN", "Asiam"),     # PROPN kept
    ("Gallia", "Gallia", "PROPN", "Gallia"),
    ("Thebana", "thebanus", "ADJ", "Thebana"),  # consensus name-derived kept
    ("Titius", "Titius", "ADJ", "Titius"),   # capitalized lemma kept
    ("XV", "XV", "NUM", "XV"),               # numeral kept
])
def test_sentence_initial(form, lemma, upos, expect):
    sent = _sent([(form, lemma, upos), ("post", "post", "ADV")])
    normalize_sentence_initial_casing(sent, CONSENSUS)
    assert sent[0]["form"] == expect


def test_mid_sentence_untouched():
    # reverential Dei, mid-sentence proper noun Io, verse-line-ish Et: all kept.
    sent = _sent([("credo", "credo", "VERB"), ("Dei", "deus", "NOUN"),
                  ("Io", "Io", "PROPN"), ("Et", "et", "CCONJ")])
    normalize_sentence_initial_casing(sent, CONSENSUS)
    assert [t["form"] for t in sent] == ["credo", "Dei", "Io", "Et"]


def test_already_lowercase_noop():
    sent = _sent([("uenio", "uenio", "VERB"), ("nunc", "nunc", "ADV")])
    _, changed = normalize_sentence_initial_casing(sent, CONSENSUS)
    assert changed is False and sent[0]["form"] == "uenio"


def test_roman_numeral_shape():
    assert _is_roman_numeral_form("XV")
    assert _is_roman_numeral_form("VII")
    assert _is_roman_numeral_form("MM.")
    assert not _is_roman_numeral_form("Marcus")
    assert not _is_roman_numeral_form("Livi")  # has non-numeral letters


def test_consensus_separates_known_lemmas():
    """The mid-sentence-distribution consensus keeps derived-adjective caps and
    drops ordinary words — the property POS and lemma-case both fail to give."""
    lemmas, _ = build_casing_consensus(
        Path(__file__).resolve().parent.parent / "assets" / "processed"
    )
    for inherent in ("thebanus", "pannonicus", "argolicus", "romanus"):
        assert inherent in lemmas, f"{inherent} should be inherent-capital"
    for ordinary in ("sed", "arma", "pontifex", "et"):
        assert ordinary not in lemmas, f"{ordinary} should be ordinary"
