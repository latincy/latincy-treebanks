"""Tests for merge_cum_clitic — merges PRON + -cum into tecum/mecum/secum etc."""

import sys
from collections import OrderedDict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import conllu

from restructure.merge_mwt import merge_cum_clitic


def _make_sent(rows, text=""):
    """rows: list of (id, form, lemma, upos, feats, head, deprel)."""
    toks = []
    for id_, form, lemma, upos, feats, head, deprel in rows:
        toks.append(OrderedDict([
            ("id", id_), ("form", form), ("lemma", lemma), ("upos", upos),
            ("xpos", "_"), ("feats", feats), ("head", head), ("deprel", deprel),
            ("deps", None), ("misc", None),
        ]))
    sent = conllu.TokenList(toks)
    sent.metadata = {"text": text or " ".join(r[1] for r in rows)}
    return sent


# Harrington-style inverted structure: PRON.head == -cum.id
_TECUM_LOQUI = _make_sent([
    (1, "Eum",    "is",     "PRON", "Case=Acc|Gender=Masc|Number=Sing", 5, "nsubj"),
    (2, "putato", "puto",   "VERB", "Mood=Imp",                         0, "root"),
    (3, "te",     "tu",     "PRON", "Case=Abl|Number=Sing",             4, "obl"),
    (4, "-cum",   "cum",    "ADP",  None,                               5, "case"),
    (5, "loqui",  "loquor", "VERB", "VerbForm=Inf",                     2, "ccomp"),
], "Eum putato te -cum loqui")


def test_tecum_merged_form():
    out = merge_cum_clitic(_TECUM_LOQUI)
    forms = [t["form"] for t in out if isinstance(t["id"], int)]
    assert "tecum" in forms
    assert "-cum" not in forms


def test_tecum_lemma_from_pronoun():
    out = merge_cum_clitic(_TECUM_LOQUI)
    toks = [t for t in out if isinstance(t["id"], int)]
    tecum = next(t for t in toks if t["form"] == "tecum")
    assert tecum["lemma"] == "tu"
    assert tecum["upos"] == "PRON"


def test_tecum_head_points_to_governing_verb():
    # Before: te(3).head=4(-cum), -cum(4).head=5(loqui)
    # After merge: tecum(3).head should point to loqui (renumbered to 4)
    out = merge_cum_clitic(_TECUM_LOQUI)
    toks = [t for t in out if isinstance(t["id"], int)]
    tecum = next(t for t in toks if t["form"] == "tecum")
    loqui = next(t for t in toks if t["form"] == "loqui")
    assert tecum["head"] == loqui["id"]
    assert tecum["deprel"] == "obl"


def test_tecum_sentence_has_correct_token_count():
    out = merge_cum_clitic(_TECUM_LOQUI)
    real = [t for t in out if isinstance(t["id"], int)]
    assert len(real) == 4  # was 5; -cum removed


def test_other_heads_renumbered_correctly():
    out = merge_cum_clitic(_TECUM_LOQUI)
    toks = {t["form"]: t for t in out if isinstance(t["id"], int)}
    # Eum was nsubj of loqui (5→4 after renumber)
    assert toks["Eum"]["head"] == toks["loqui"]["id"]
    # loqui was ccomp of putato (2→2, no change)
    assert toks["loqui"]["head"] == toks["putato"]["id"]


def test_no_cum_split_leaves_sentence_unchanged():
    sent = _make_sent([
        (1, "arma",   "arma",  "NOUN", "Case=Acc", 3, "obj"),
        (2, "uirum",  "uir",   "NOUN", "Case=Acc", 3, "obj"),
        (3, "cano",   "cano",  "VERB", "Mood=Ind",  0, "root"),
    ])
    out = merge_cum_clitic(sent)
    assert [t["form"] for t in out if isinstance(t["id"], int)] == ["arma", "uirum", "cano"]


def test_mecum_and_secum_also_merged():
    for pron_form, pron_lemma in [("me", "ego"), ("se", "sui")]:
        sent = _make_sent([
            (1, "uixit",  "uiuo", "VERB", "Mood=Ind", 0, "root"),
            (2, pron_form, pron_lemma, "PRON", "Case=Abl", 3, "obl"),
            (3, "-cum",   "cum",  "ADP",  None,       1, "case"),
        ])
        out = merge_cum_clitic(sent)
        forms = [t["form"] for t in out if isinstance(t["id"], int)]
        assert pron_form + "cum" in forms, f"expected {pron_form}cum in {forms}"
