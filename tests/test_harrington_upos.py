"""Harrington closed-class UPOS map (harmonize/harrington_upos.py)."""

import conllu
import pytest

from harmonize import harrington_upos as hu


def tok(lemma, upos, deprel="nsubj"):
    return conllu.Token({"id": 1, "form": lemma, "lemma": lemma, "upos": upos, "xpos": None,
                         "feats": None, "head": 0, "deprel": deprel, "deps": None, "misc": None})


@pytest.fixture
def table(tmp_path, monkeypatch):
    path = tmp_path / "map.tsv"
    path.write_text("# comment\nlemma\tfrom_upos\tdeprel\tto_upos\tn_aligned\tperseus_share\tpooled_ud\n"
                    "ille\tPRON\t*\tDET\t164\t1.000\tDET 1.000 n=4242\n"
                    "ut\tADV\tmark\tSCONJ\t19\t1.000\tSCONJ 0.881 n=5990\n", encoding="utf-8")
    monkeypatch.setattr(hu, "MAP_PATH", path)
    monkeypatch.delenv("LATINCY_HARRINGTON_UPOS_MAP", raising=False)
    yield


def test_lemma_wide_entry(table):
    assert hu.harmonize_harrington_upos(tok("ille", "PRON"))["upos"] == "DET"


def test_deprel_conditioned_entry(table):
    assert hu.harmonize_harrington_upos(tok("ut", "ADV", "mark"))["upos"] == "SCONJ"
    assert hu.harmonize_harrington_upos(tok("ut", "ADV", "advmod"))["upos"] == "ADV"


def test_unlisted_and_already_correct_untouched(table):
    assert hu.harmonize_harrington_upos(tok("ille", "DET"))["upos"] == "DET"
    assert hu.harmonize_harrington_upos(tok("rex", "NOUN"))["upos"] == "NOUN"


def test_env_off_disables(table, monkeypatch):
    monkeypatch.setenv("LATINCY_HARRINGTON_UPOS_MAP", "off")
    assert hu.harmonize_harrington_upos(tok("ille", "PRON"))["upos"] == "PRON"


def test_committed_map_entries_are_pooled_ud_confirmed():
    """Every committed entry names a pooled-UD majority equal to its target."""
    rows = hu.load_map.__wrapped__(str(hu.MAP_PATH))
    assert rows, "committed map missing"
    text = hu.MAP_PATH.read_text(encoding="utf-8").splitlines()
    for line in text:
        if line.startswith("#") or line.startswith("lemma\t"):
            continue
        lemma, frm, dep, to, n, share, pooled = line.split("\t")
        assert pooled.split()[0] == to, line
        assert float(pooled.split()[1]) >= 0.85, line
