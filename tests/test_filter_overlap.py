"""Tests for the leakage/redundancy filter (Gate 3 / Task 9)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import conllu

from filter_perseus_overlap import filter_sentences
from validate.audit_corpus_overlap import fingerprint


def _sent(sid, text):
    toks = [{
        "id": i, "form": f, "lemma": "_", "upos": "_", "xpos": "_",
        "feats": None, "head": 0, "deprel": "_", "deps": None, "misc": None,
    } for i, f in enumerate(text.split(), start=1)]
    tl = conllu.TokenList(toks)
    tl.metadata = {"sent_id": sid, "text": text}
    return tl


def test_filter_drops_leakage_and_syntax_redundancy_keeps_rest():
    leak = _sent("h1", "arma uirumque cano troiae qui primus")          # in eval
    syn_red = _sent("h2", "gallia est omnis diuisa in partes tres")      # in syntax-train
    lasla_only = _sent("h3", "tandem uenit amor qualem texisse pudori")  # only LASLA twin
    unique = _sent("h4", "ne tibi sim cerinthe mea lux aeque")           # no twin

    eval_index = {fingerprint(leak)}
    # syntax-bearing train (LASLA excluded by construction)
    syntax_train_index = {fingerprint(syn_red)}

    survivors, stats = filter_sentences(
        [leak, syn_red, lasla_only, unique], eval_index, syntax_train_index
    )
    kept_ids = {s.metadata["sent_id"] for s in survivors}

    assert kept_ids == {"h3", "h4"}            # LASLA-overlap + unique survive
    assert stats["leakage_dropped"] == 1
    assert stats["redundancy_dropped"] == 1
    assert stats["kept"] == 2


def test_filter_keeps_everything_when_no_overlap():
    sents = [_sent("a", "arma virumque cano troiae qui primus")]
    survivors, stats = filter_sentences(sents, set(), set())
    assert len(survivors) == 1
    assert stats["leakage_dropped"] == 0 and stats["redundancy_dropped"] == 0
