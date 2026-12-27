"""Tests for LASLA-morph + Harrington-syntax synthesis (Gate 3 / Task 10)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import conllu

from synthesize_lasla_harrington import align_tokens, synthesize_sentence


def _tl(rows):
    """rows: list of (form, lemma, upos, feats, head, deprel)."""
    toks = []
    for i, (form, lemma, upos, feats, head, deprel) in enumerate(rows, start=1):
        toks.append({
            "id": i, "form": form, "lemma": lemma, "upos": upos, "xpos": "_",
            "feats": feats, "head": head, "deprel": deprel, "deps": None,
            "misc": None,
        })
    return conllu.TokenList(toks)


def test_align_identical():
    pairs = align_tokens(["arma", "uirum", "cano"], ["arma", "uirum", "cano"])
    assert pairs == [(0, 0), (1, 1), (2, 2)]


def test_align_enclitic_split():
    # Harrington splits "uirumque" -> "uirum" + "-que"; LASLA keeps it merged.
    pairs = align_tokens(["arma", "uirum", "-que", "cano"], ["arma", "uirumque", "cano"])
    # host aligns to the merged LASLA token; enclitic is unmatched (None)
    assert (1, 1) in pairs
    assert (2, None) in pairs
    assert (3, 2) in pairs


def test_synthesize_grafts_lasla_morph_onto_harrington_arcs():
    harr = _tl([
        ("arma", "arma_h", "NOUN", None, 3, "obj"),
        ("uirum", "uir_h", "NOUN", None, 3, "obj"),
        ("cano", "cano_h", "VERB", None, 0, "root"),
    ])
    lasla = _tl([
        ("arma", "arma", "NOUN", "Case=Acc|Number=Plur", 0, "_"),
        ("uirum", "uir", "NOUN", "Case=Acc|Number=Sing", 0, "_"),
        ("cano", "cano", "VERB", "Mood=Ind|Person=1", 0, "_"),
    ])
    out = synthesize_sentence(harr, lasla, min_coverage=0.9)
    assert out is not None
    # morph (lemma/upos/feats) comes from LASLA gold
    assert out[0]["lemma"] == "arma" and str(out[0]["feats"]) and "Acc" in str(out[0]["feats"])
    assert out[1]["lemma"] == "uir"
    # syntax (head/deprel) stays Harrington
    assert out[1]["head"] == 3 and out[1]["deprel"] == "obj"
    assert out[2]["head"] == 0 and out[2]["deprel"] == "root"


def test_coverage_excludes_punctuation():
    # A sentence where punctuation (normalises to "") would drag coverage below
    # 0.85 if counted — but all lexical tokens align perfectly.
    # Harrington: uideo auctorem , uideo  (4 tokens; 1 punct)
    # LASLA:      uideo auctorem   uideo  (3 tokens; 0 punct)
    # Lexical coverage = 3/3 = 1.0 → should synthesize, not fall back.
    harr = _tl([
        ("uideo", "uideo_h", "VERB", None, 0, "root"),
        ("auctorem", "auctor_h", "NOUN", None, 1, "obj"),
        (",", "punc_h", "PUNCT", None, 1, "punct"),
        ("uideo", "uideo_h", "VERB", None, 1, "conj"),
    ])
    lasla = _tl([
        ("uideo", "uideo", "VERB", "Mood=Ind", 0, "_"),
        ("auctorem", "auctor", "NOUN", "Case=Acc", 0, "_"),
        ("uideo", "uideo", "VERB", "Mood=Ind", 0, "_"),
    ])
    out = synthesize_sentence(harr, lasla, min_coverage=0.85)
    assert out is not None, "should synthesize when all lexical tokens align"
    # comma must keep its own Harrington morph (no LASLA match)
    comma = out[2]
    assert comma["form"] == ","
    assert comma["lemma"] == "punc_h"   # unchanged — LASLA never touched it


def test_align_punct_not_merged_with_next_word():
    # Comma normalises to "" which must NOT trigger the enclitic-merge branch.
    # Before fix: ("," + "uideo") == "uideo" caused the comma to steal the LASLA
    # uideo token's morph.
    pairs = align_tokens(
        ["uideo", "auctorem", ",", "uideo"],
        ["uideo", "auctorem", "uideo"],
    )
    # comma must be unmatched; the second uideo must pair with LASLA's third token
    assert (2, None) in pairs        # comma → no LASLA match
    assert (3, 2) in pairs           # second uideo → LASLA uideo


def test_synthesize_falls_back_when_alignment_poor():
    harr = _tl([("alpha", "a", "X", None, 0, "root"), ("beta", "b", "X", None, 1, "dep")])
    lasla = _tl([("gamma", "g", "X", "Case=Nom", 0, "_"), ("delta", "d", "X", "Case=Acc", 0, "_")])
    assert synthesize_sentence(harr, lasla, min_coverage=0.9) is None
