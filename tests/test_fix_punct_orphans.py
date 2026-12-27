"""Tests for fix_punct_orphans — retag PUNCT tokens mislabeled deprel=orphan.

Harrington's Perseus-XML conversion dumped unassignable relations onto `orphan`,
including ~986 punctuation marks. A PUNCT token is ALWAYS `punct` in UD (never
`orphan`). The fix must also keep the tree valid: a punct must be a leaf (lift
any children) and must not be headed by another punct.
"""
import sys
from collections import OrderedDict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import conllu

from restructure.fix_orphans import fix_punct_orphans, drop_multi_orphan_sentence


def _make_sent(rows, text=""):
    """rows: list of (id, form, lemma, upos, head, deprel)."""
    toks = []
    for id_, form, lemma, upos, head, deprel in rows:
        toks.append(OrderedDict([
            ("id", id_), ("form", form), ("lemma", lemma), ("upos", upos),
            ("xpos", "_"), ("feats", None), ("head", head), ("deprel", deprel),
            ("deps", None), ("misc", None),
        ]))
    sent = conllu.TokenList(toks)
    sent.metadata = {"text": text or " ".join(r[1] for r in rows)}
    return sent


def _ints(sent):
    return [t for t in sent if isinstance(t["id"], int)]


def test_punct_orphan_retagged_and_head_kept():
    # "?" PUNCT orphan headed by root(1) -> punct, head unchanged
    s = _make_sent([
        (1, "cognatus", "cognatus", "ADJ",   0, "root"),
        (2, "?",        "punc",     "PUNCT", 1, "orphan"),
    ])
    out = _ints(fix_punct_orphans(s))
    q = next(t for t in out if t["form"] == "?")
    assert q["deprel"] == "punct"
    assert q["head"] == 1


def test_punct_headed_by_punct_reattached_to_nonpunct():
    # comma orphan headed by another punct -> reattach up to the non-punct root
    s = _make_sent([
        (1, "a",     "a",   "NOUN",  0, "root"),
        (2, ".",     "punc","PUNCT", 1, "punct"),
        (3, ",",     "punc","PUNCT", 2, "orphan"),  # headed by punct id2
    ])
    out = _ints(fix_punct_orphans(s))
    c = next(t for t in out if t["id"] == 3)
    assert c["deprel"] == "punct"
    assert out[c["head"] - 1]["upos"] != "PUNCT"  # no longer punct-headed


def test_punct_orphan_children_are_lifted():
    # a punct orphan (id2) with a child (id3) -> child reattached, punct is a leaf
    s = _make_sent([
        (1, "verbum", "verbum", "NOUN",  0, "root"),
        (2, ";",      "punc",   "PUNCT", 1, "orphan"),
        (3, "et",     "et",     "CCONJ", 2, "cc"),   # child of the punct
    ])
    out = _ints(fix_punct_orphans(s))
    semi = next(t for t in out if t["id"] == 2)
    child = next(t for t in out if t["id"] == 3)
    assert semi["deprel"] == "punct"
    assert child["head"] != 2                      # lifted off the punct
    assert not any(t["head"] == 2 for t in out)    # punct is now a leaf


def test_nonpunct_orphan_untouched():
    # a coordinator orphan must NOT be changed by the punct fix
    s = _make_sent([
        (1, "x",  "x",     "NOUN",  0, "root"),
        (2, "ac", "atque", "CCONJ", 1, "orphan"),
    ])
    out = _ints(fix_punct_orphans(s))
    ac = next(t for t in out if t["form"] == "ac")
    assert ac["deprel"] == "orphan"


def test_existing_punct_untouched():
    s = _make_sent([
        (1, "x", "x",    "NOUN",  0, "root"),
        (2, ".", "punc", "PUNCT", 1, "punct"),
    ])
    out = _ints(fix_punct_orphans(s))
    assert next(t for t in out if t["form"] == ".")["deprel"] == "punct"


def _sent_with_orphans(n_orphans, total=6):
    rows = [(1, "root", "root", "VERB", 0, "root")]
    for i in range(2, total + 1):
        dep = "orphan" if i - 1 <= n_orphans else "obj"
        rows.append((i, f"w{i}", f"w{i}", "NOUN", 1, dep))
    return _make_sent(rows)


def test_drop_two_or_more_orphans_returns_none():
    assert drop_multi_orphan_sentence(_sent_with_orphans(2)) is None
    assert drop_multi_orphan_sentence(_sent_with_orphans(3)) is None


def test_keep_single_orphan_sentence():
    s = _sent_with_orphans(1)
    assert drop_multi_orphan_sentence(s) is s  # kept unchanged


def test_keep_orphan_free_sentence():
    s = _sent_with_orphans(0)
    assert drop_multi_orphan_sentence(s) is s


def test_drop_threshold_is_configurable():
    # with max_orphans=1, even a single orphan is dropped
    assert drop_multi_orphan_sentence(_sent_with_orphans(1), max_orphans=1) is None


def test_result_valid_no_cycle_no_selfloop():
    s = _make_sent([
        (1, "a",  "a",    "NOUN",  0, "root"),
        (2, "b",  "b",    "NOUN",  1, "conj"),
        (3, ",",  "punc", "PUNCT", 2, "orphan"),
        (4, ".",  "punc", "PUNCT", 3, "orphan"),  # punct headed by punct-orphan
    ])
    out = _ints(fix_punct_orphans(s))
    assert all(t["head"] != t["id"] for t in out)
    # reachability: every token reaches root, no cycle
    head = {t["id"]: t["head"] for t in out}
    for start in head:
        seen, cur = set(), start
        while cur != 0:
            assert cur not in seen, "cycle"
            seen.add(cur); cur = head[cur]
