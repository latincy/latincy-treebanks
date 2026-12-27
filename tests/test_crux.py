"""Tests for LLCT charter crux '+' removal (v3.10.11).

Locks: crux dropped, integer IDs renumbered contiguously, HEADs repaired,
MWT range endpoints remapped, no-op when no crux present.
"""
import sys
from pathlib import Path

import conllu

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from restructure.postprocess import remove_crux_tokens  # noqa: E402


def _mk(rows):
    """rows: (id, form, upos, head, deprel) — id may be int or tuple (MWT)."""
    return conllu.TokenList([
        {"id": i, "form": f, "lemma": f.lower() if isinstance(f, str) else f,
         "upos": u, "xpos": "_", "feats": None, "head": h, "deprel": d,
         "deps": None, "misc": None}
        for (i, f, u, h, d) in rows
    ])


def test_leading_crux_renumbered_and_heads_fixed():
    s = _mk([(1, "+", "PUNCT", 3, "punct"),
             (2, "Ego", "PRON", 3, "nsubj"),
             (3, "subscripsi", "VERB", 0, "root")])
    _, n = remove_crux_tokens(s)
    assert n == 1
    assert [(t["id"], t["form"], t["head"]) for t in s] == [
        (1, "Ego", 2), (2, "subscripsi", 0)]


def test_noop_without_crux():
    s = _mk([(1, "ego", "PRON", 2, "nsubj"), (2, "sum", "AUX", 0, "root")])
    _, n = remove_crux_tokens(s)
    assert n == 0
    assert [t["id"] for t in s] == [1, 2]


def test_only_symbol_plus_is_removed_not_other_punct():
    # a normal comma must survive
    s = _mk([(1, "+", "SYM", 2, "punct"),
             (2, "res", "NOUN", 0, "root"),
             (3, ",", "PUNCT", 2, "punct")])
    _, n = remove_crux_tokens(s)
    assert n == 1
    forms = [t["form"] for t in s]
    assert "+" not in forms and "," in forms


def test_mwt_range_endpoints_remapped():
    # crux at 1; MWT range 2-3 (populusque) after it -> should become 1-2
    s = _mk([(1, "+", "PUNCT", 4, "punct"),
             ((2, "-", 3), "populusque", "_", None, None),
             (2, "populus", "NOUN", 4, "nsubj"),
             (3, "que", "CCONJ", 2, "cc"),
             (4, "adest", "VERB", 0, "root")])
    _, n = remove_crux_tokens(s)
    assert n == 1
    ids = [t["id"] for t in s]
    assert ids == [(1, "-", 2), 1, 2, 3]
