"""Tests for the sentence-overlap fingerprint (Gate 3 / Task 8)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import conllu

from validate.audit_corpus_overlap import fingerprint


def _sent(text):
    # build a minimal TokenList from a whitespace-tokenised string
    toks = []
    for i, form in enumerate(text.split(), start=1):
        toks.append({
            "id": i, "form": form, "lemma": "_", "upos": "_", "xpos": "_",
            "feats": None, "head": 0, "deprel": "_", "deps": None, "misc": None,
        })
    return conllu.TokenList(toks)


def test_enclitic_tokenisation_fingerprints_equal():
    # same sentence, different -que tokenisation -> identical fingerprint
    a = _sent("arma virum -que cano")
    b = _sent("arma virumque cano")
    assert fingerprint(a) == fingerprint(b)


def test_uv_ij_normalised():
    a = _sent("uirum iam")
    b = _sent("virum jam")
    assert fingerprint(a) == fingerprint(b)


def test_punctuation_ignored():
    a = _sent("gallia est omnis divisa .")
    b = _sent("Gallia , est omnis divisa")
    assert fingerprint(a) == fingerprint(b)


def test_distinct_sentences_differ():
    a = _sent("arma virumque cano")
    b = _sent("tityre tu patulae recubans")
    assert fingerprint(a) != fingerprint(b)
