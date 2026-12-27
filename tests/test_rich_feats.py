"""Feature-rich FEATS harmonization (harmonize/rich_feats.py), release 0.4."""

import conllu
import pytest

from harmonize import rich_feats as rf
from harmonize.standardize import limit_features


def tok(form, lemma, upos, feats=None):
    return conllu.Token({"id": 1, "form": form, "lemma": lemma, "upos": upos, "xpos": None,
                         "feats": dict(feats) if feats else None, "head": 0, "deprel": "root",
                         "deps": None, "misc": None})


@pytest.fixture
def lexicon(tmp_path, monkeypatch):
    p = tmp_path / "rich.tsv"
    p.write_text("# t\nkind\tupos\tkey\tfeature\tvalue\tshare\tn\n"
                 "lemma\tDET\tille\tPronType\tDem\t1.0\t100\n"
                 "lemma\tPRON\tqui\tPronType\tRel\t0.98\t100\n"
                 "lemma\tADV\tsemel\tNumType\tMult\t1.0\t50\n"
                 "lemma\tADV\tibi\tAdvType\tLoc\t1.0\t50\n"
                 "lemma\tADJ\tfortis\tDegree\tPos*\t1.0\t50\n"
                 "lemma\tADV\tbene\tDegree\tPos*\t1.0\t50\n"
                 "form\tADJ\tmaior\tDegree\tCmp\t1.0\t50\n"
                 "form\tADV\tetiam\tDegree\tPos\t1.0\t50\n", encoding="utf-8")
    rf.load_lexicon.cache_clear()
    monkeypatch.setattr(rf, "LEXICON", p)
    monkeypatch.delenv("LATINCY_RICH_FEATS", raising=False)
    yield
    rf.load_lexicon.cache_clear()


def test_rich_features_survive_limit_features(lexicon):
    t = limit_features(tok("illa", "ille", "DET", {"Case": "Nom", "PronType": "Dem", "InflClass": "IndEurO"}))
    assert t["feats"] == {"Case": "Nom", "PronType": "Dem"}


def test_lemma_table_fills_missing_prontype(lexicon):          # PROIEL DET carries no PronType
    assert limit_features(tok("illa", "ille", "DET", {"Case": "Nom"}))["feats"]["PronType"] == "Dem"


def test_nonstandard_value_dropped_then_filled(lexicon):        # ITTB PronType=Con
    assert limit_features(tok("illa", "ille", "DET", {"PronType": "Con"}))["feats"]["PronType"] == "Dem"


def test_rel_int_kept_from_source(lexicon):                     # context decides qui Rel vs Int
    assert limit_features(tok("quis", "qui", "PRON", {"PronType": "Int"}))["feats"]["PronType"] == "Int"


def test_adverb_keeps_and_gains_rich_features(lexicon):
    t = limit_features(tok("semel", "semel", "ADV", {"Case": "Loc", "Form": "Emp"}))
    assert t["feats"] == {"NumType": "Mult"}
    assert limit_features(tok("ibi", "ibi", "ADV"))["feats"] == {"AdvType": "Loc"}


def test_degree_sup_to_abs_and_form_fill(lexicon):
    assert limit_features(tok("fortissimus", "fortis", "ADJ", {"Degree": "Sup"}))["feats"]["Degree"] == "Abs"
    assert limit_features(tok("maior", "magnus", "ADJ", {"Case": "Nom"}))["feats"]["Degree"] == "Cmp"


def test_degree_pos_only_on_gradable_lemma_and_positive_form(lexicon):
    assert limit_features(tok("fortis", "fortis", "ADJ", {"Case": "Nom"}))["feats"]["Degree"] == "Pos"
    assert "Degree" not in (limit_features(tok("fortior", "fortis", "ADJ", {"Case": "Nom"}))["feats"] or {})
    assert limit_features(tok("bene", "bene", "ADV"))["feats"] == {"Degree": "Pos"}
    assert limit_features(tok("tum", "tum", "ADV"))["feats"] is None


def test_raw_mode_keeps_source_values_without_table(lexicon, monkeypatch):
    monkeypatch.setenv("LATINCY_RICH_FEATS", "raw")
    assert "PronType" not in (limit_features(tok("illa", "ille", "DET", {"Case": "Nom"}))["feats"] or {})
    assert limit_features(tok("ibi", "ibi", "ADV", {"AdvType": "Loc"}))["feats"] == {"AdvType": "Loc"}


def test_off_mode_restores_pre_04_stripping(lexicon, monkeypatch):
    monkeypatch.setenv("LATINCY_RICH_FEATS", "off")
    assert limit_features(tok("semel", "semel", "ADV", {"NumType": "Mult"}))["feats"] is None


def test_no_degree_on_ordinals_or_nongradable_adverbs(lexicon):
    t = limit_features(tok("primus", "primus", "ADJ", {"Degree": "Pos", "NumType": "Ord"}))
    assert "Degree" not in t["feats"] and t["feats"]["NumType"] == "Ord"
    assert limit_features(tok("ibi", "ibi", "ADV", {"Degree": "Pos"}))["feats"] == {"AdvType": "Loc"}
    assert limit_features(tok("bene", "bene", "ADV", {"Degree": "Pos"}))["feats"] == {"Degree": "Pos"}


def test_form_table_pos_needs_gradable_lemma(lexicon):
    assert limit_features(tok("etiam", "etiam", "ADV"))["feats"] is None
