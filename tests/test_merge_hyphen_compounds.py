"""Tests for merge_hyphen_compounds — merge Harrington's host + leading-hyphen
fragment for the fixed compounds nec (ne + -c) and nisi (ni + -si).

Harrington's Perseus-XML conversion splits these lexicalized function words into
two tokens with a leading-hyphen fragment (`ne` + `-c`, `ni` + `-si`), whose
pieces carry inconsistent lemma/upos/deprel and land the debris on `orphan`/
`mark`/`cc`. Every other treebank keeps nec/nisi whole. The merge imposes
canonical values (nec→CCONJ/neque, nisi→SCONJ/nisi) and must NEVER touch
productive enclitics (-que/-ve/-ne on arbitrary hosts) — those are held for
the v3.11 MWT/tokenization work.
"""
import sys
from collections import OrderedDict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import conllu

from restructure.merge_mwt import merge_hyphen_compounds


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


# nec: real Harrington shape — host ne(ADV,advmod) + -c(SCONJ,cc) both -> 7
_NEC = _make_sent([
    (1, "quid",   "quis",  "PRON", None, 2, "obj"),
    (2, "agamus", "ago",   "VERB", None, 0, "root"),
    (3, "ne",     "ne",    "ADV",  None, 5, "advmod"),
    (4, "-c",     "-c",    "SCONJ", None, 5, "cc"),
    (5, "crimen", "crimen","NOUN", None, 2, "obj"),
], "quid agamus ne -c crimen")

# nisi: real shape — host ni(ADV,advcl) + -si(SCONJ,mark) with differing heads
_NISI = _make_sent([
    (1, "dicam",      "dico",     "VERB", None, 0, "root"),
    (2, "ni",         "ni",       "ADV",  None, 4, "advcl"),
    (3, "-si",        "si",       "SCONJ", None, 4, "mark"),
    (4, "depellendi", "depello",  "VERB", None, 1, "advcl"),
], "dicam ni -si depellendi")

# Capitalized host at sentence start
_NEC_CAP = _make_sent([
    (1, "Ne",   "ne",    "ADV",  None, 3, "advmod"),
    (2, "-c",   "-c",    "SCONJ", None, 3, "cc"),
    (3, "erat", "sum",   "VERB", None, 0, "root"),
], "Ne -c erat")

# Productive enclitic — must be LEFT SPLIT (boundary guard)
_QUE = _make_sent([
    (1, "senatus", "senatus", "NOUN",  None, 3, "nsubj"),
    (2, "-que",    "que",     "CCONJ", None, 1, "cc"),
    (3, "venit",   "venio",   "VERB",  None, 0, "root"),
], "senatus -que venit")


def _ints(sent):
    return [t for t in sent if isinstance(t["id"], int)]


def test_nec_merged_to_single_token():
    out = merge_hyphen_compounds(_NEC)
    forms = [t["form"] for t in _ints(out)]
    assert "nec" in forms
    assert "-c" not in forms and "ne" not in forms


def test_nec_canonical_upos_lemma():
    out = merge_hyphen_compounds(_NEC)
    nec = next(t for t in _ints(out) if t["form"] == "nec")
    assert nec["upos"] == "CCONJ"
    assert nec["lemma"] == "neque"


def test_nisi_merged_to_single_token():
    out = merge_hyphen_compounds(_NISI)
    forms = [t["form"] for t in _ints(out)]
    assert "nisi" in forms
    assert "-si" not in forms and "ni" not in forms


def test_nisi_canonical_upos_lemma():
    out = merge_hyphen_compounds(_NISI)
    nisi = next(t for t in _ints(out) if t["form"] == "nisi")
    assert nisi["upos"] == "SCONJ"
    assert nisi["lemma"] == "nisi"


def test_capitalized_host_preserved():
    out = merge_hyphen_compounds(_NEC_CAP)
    forms = [t["form"] for t in _ints(out)]
    assert "Nec" in forms


def test_productive_enclitic_not_merged():
    """senatus + -que must stay split — only nec/nisi are merged in v3.10."""
    out = merge_hyphen_compounds(_QUE)
    forms = [t["form"] for t in _ints(out)]
    assert "-que" in forms and "senatusque" not in forms


def test_tree_valid_no_self_cycle_and_contiguous_ids():
    """Merged sentence must have contiguous 1..n ids and no token headed by itself."""
    for sent in (_NEC, _NISI, _NEC_CAP):
        out = merge_hyphen_compounds(sent)
        toks = _ints(out)
        ids = [t["id"] for t in toks]
        assert ids == list(range(1, len(toks) + 1))
        assert all(t["head"] != t["id"] for t in toks)
        # exactly one root
        assert sum(1 for t in toks if t["head"] == 0) == 1


def test_merged_head_points_outside_the_pair():
    """nec adopts the fragment's functional governor (crimen=obj→root=2)."""
    out = merge_hyphen_compounds(_NEC)
    toks = _ints(out)
    nec = next(t for t in toks if t["form"] == "nec")
    # crimen was id5 head2; after removing one token it renumbers to id4 head2
    crimen = next(t for t in toks if t["form"] == "crimen")
    assert nec["head"] == crimen["id"]
