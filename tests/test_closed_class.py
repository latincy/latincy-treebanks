"""Train-only closed-class UPOS map (harmonize/closed_class.py)."""

import pytest

from harmonize import closed_class as cc


@pytest.fixture
def table(tmp_path, monkeypatch):
    path = tmp_path / "map.tsv"
    path.write_text("# c\nsource\tlemma\tto_upos\tpooled_share\tn_pooled\tsource_majority\tn_source\tbasis\n"
                    "lasla\tautem\tPART\t1.000\t7700\tCCONJ\t1862\tpooled_ud\n", encoding="utf-8")
    monkeypatch.setattr(cc, "MAP_PATH", path)
    monkeypatch.delenv("LATINCY_CLOSED_CLASS_MAP", raising=False)


def test_maps_listed_source_lemma(table):
    tok = {"lemma": "autem", "upos": "CCONJ"}
    assert cc.harmonize_closed_class(tok, "lasla") and tok["upos"] == "PART"


def test_other_source_untouched(table):
    tok = {"lemma": "autem", "upos": "CCONJ"}
    assert not cc.harmonize_closed_class(tok, "ittb") and tok["upos"] == "CCONJ"


def test_env_off(table, monkeypatch):
    monkeypatch.setenv("LATINCY_CLOSED_CLASS_MAP", "off")
    tok = {"lemma": "autem", "upos": "CCONJ"}
    assert not cc.harmonize_closed_class(tok, "lasla")


def test_committed_entries_have_a_basis():
    """pooled_ud rows are train-only and strong; UD-source rows must be PJB policy."""
    import csv
    with open(cc.MAP_PATH, encoding="utf-8") as fh:
        rows = list(csv.DictReader((ln for ln in fh if not ln.startswith("#")), delimiter="\t"))
    assert rows
    for r in rows:
        if r["basis"] == "pooled_ud":
            assert r["source"] in ("lasla", "harrington"), r
            assert float(r["pooled_share"]) >= 0.90, r
        elif r["basis"] == "pooled_ud_absent":
            assert r["source"] in ("lasla", "harrington"), r
            assert float(r["pooled_share"]) > 0.5, r
        else:
            assert r["basis"].startswith("pjb_policy_"), r


def test_sconj_retag_moves_advmod_to_mark(tmp_path, monkeypatch):
    path = tmp_path / "map.tsv"
    path.write_text("source\tlemma\tto_upos\tpooled_share\tn_pooled\tsource_majority\tn_source\tbasis\n"
                    "proiel\tnisi\tSCONJ\t0.846\t1698\tADV\t226\tpjb_policy_2026-10-13\n", encoding="utf-8")
    monkeypatch.setattr(cc, "MAP_PATH", path)
    monkeypatch.delenv("LATINCY_CLOSED_CLASS_MAP", raising=False)
    t = {"lemma": "nisi", "upos": "ADV", "deprel": "advmod"}
    assert cc.harmonize_closed_class(t, "proiel") and (t["upos"], t["deprel"]) == ("SCONJ", "mark")


def test_retagged_nisi_governing_content_is_demoted():
    import conllu
    sent = conllu.parse(
        "1\tnemo\tnemo\tPRON\t_\t_\t2\tnsubj\t_\t_\n"
        "2\tuenit\tuenio\tVERB\t_\t_\t0\troot\t_\t_\n"
        "3\tnisi\tnisi\tSCONJ\t_\t_\t2\tmark\t_\t_\n"
        "4\tper\tper\tADP\t_\t_\t5\tcase\t_\t_\n"
        "5\tme\tego\tPRON\t_\t_\t3\tobl\t_\t_\n\n")[0]
    assert cc.demote_retagged_subordinators(list(sent)) == 1
    by = {t["form"]: t for t in sent}
    assert (by["me"]["head"], by["me"]["deprel"]) == (2, "obl")
    assert (by["nisi"]["head"], by["nisi"]["deprel"]) == (5, "mark")


def test_builder_absent_tag_rule_and_genuine_readings():
    """itaque-like: source tag absent from the gold maps to the gold majority; quantum is never mapped;
    ubi-like (source tag present in the gold at >= 5%) is left alone."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import build_closed_class_map as b

    def blk(src, lemma, upos, n):
        return [(src, "x", [[str(i + 1), lemma, lemma, upos]]) for i in range(n)]
    data = (blk("proiel", "itaque", "ADV", 83) + blk("ittb", "itaque", "PART", 17) + blk("lasla", "itaque", "CCONJ", 50)
            + blk("ittb", "quantum", "ADV", 95) + blk("lasla", "quantum", "PRON", 50)
            + blk("ittb", "ubi", "ADV", 91) + blk("ittb", "ubi", "SCONJ", 9) + blk("lasla", "ubi", "SCONJ", 50))
    orig = b.blocks
    b.blocks = lambda path: iter(data) if path.name.endswith("train.conllu") else iter(())
    try:
        rows = b.derive(Path("x"), {"sources": {"lasla": {"train_only": True}}},
                        {"itaque": {"ADV", "PART"}, "quantum": {"ADV"}, "ubi": {"ADV"}})
    finally:
        b.blocks = orig
    got = {(r["lemma"], r["to_upos"], r["basis"]) for r in rows}
    assert got == {("itaque", "ADV", "pooled_ud_absent")}, got


@pytest.fixture
def policy_table(tmp_path, monkeypatch):
    path = tmp_path / "map.tsv"
    path.write_text(
        "source\tlemma\tto_upos\tpooled_share\tn_pooled\tsource_majority\tn_source\tbasis\tdeprel_scope\n"
        "proiel\tmultus\tDET\t0.518\t1208\tADJ\t554\tpjb_policy_2026-10-28\t!advmod\n"
        "proiel\tunus\tDET\t0.811\t2744\tNUM\t466\tpjb_policy_2026-10-28\t!advmod\n"
        "proiel\tat\tCCONJ\t0.164\t189\tADV\t158\tpjb_policy_2026-10-28\tdiscourse\n"
        "proiel\tsicut\tSCONJ\t0.890\t3372\tADV\t303\tpjb_policy_2026-10-28\tmark\n"
        "proiel\tnam\tPART\t0.739\t1050\tADV\t271\tpjb_policy_2026-10-28\t\n", encoding="utf-8")
    monkeypatch.setattr(cc, "MAP_PATH", path)
    monkeypatch.delenv("LATINCY_CLOSED_CLASS_MAP", raising=False)


@pytest.mark.parametrize("lemma,upos,deprel,want", [
    ("multus", "ADJ", "amod", ("DET", "det")),         # ADJ -> DET takes det
    ("multus", "ADJ", "nsubj", ("DET", "nsubj")),      # argument relations stay
    ("multus", "ADJ", "advmod", ("ADJ", "advmod")),    # !advmod: adverbial multum untouched
    ("unus", "NUM", "nummod", ("DET", "det")),
    ("at", "ADV", "discourse", ("CCONJ", "cc")),
    ("at", "ADV", "amod", ("ADV", "amod")),            # scope discourse only
    ("sicut", "ADV", "mark", ("SCONJ", "mark")),
    ("sicut", "ADV", "advcl", ("ADV", "advcl")),       # scope mark only: advcl sicut deferred
    ("nam", "ADV", "discourse", ("PART", "discourse")),
])
def test_policy_scope_and_followed_relation(policy_table, lemma, upos, deprel, want):
    t = {"lemma": lemma, "upos": upos, "deprel": deprel}
    cc.harmonize_closed_class(t, "proiel")
    assert (t["upos"], t["deprel"]) == want


def test_nonleaf_policy_det_keeps_amod(policy_table):
    import conllu
    sent = conllu.parse(
        "1\tunus\tunus\tDET\t_\t_\t4\tdet\t_\t_\n"
        "2\tex\tex\tADP\t_\t_\t3\tcase\t_\t_\n"
        "3\this\thic\tPRON\t_\t_\t1\tnmod\t_\t_\n"
        "4\tmilites\tmiles\tNOUN\t_\t_\t0\troot\t_\t_\n"
        "5\tmulti\tmultus\tDET\t_\t_\t4\tdet\t_\t_\n\n")[0]
    assert cc.restore_nonleaf_policy_det(list(sent), "proiel") == 1
    by = {t["form"]: t for t in sent}
    assert by["unus"]["deprel"] == "amod" and by["multi"]["deprel"] == "det"


def test_extra_upos_from_profile_unioned_with_seed():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from validate.conformance import load_closed_class
    table = load_closed_class()
    assert "ADV" in table["hic"] and "ADV" in table["quin"]


def test_subordinating_quatenus():
    import conllu
    sent = conllu.parse(
        "1\tnon\tnon\tPART\t_\t_\t2\tadvmod\t_\t_\n"
        "2\tpotest\tpossum\tVERB\t_\t_\t0\troot\t_\t_\n"
        "3\tnisi\tnisi\tSCONJ\t_\t_\t5\tmark\t_\t_\n"
        "4\tquatenus\tquatenus\tADV\t_\tPronType=Rel\t5\tadvmod\t_\t_\n"
        "5\trepugnat\trepugno\tVERB\t_\t_\t2\tadvcl\t_\t_\n"
        "6\tquatenus\tquatenus\tADV\t_\t_\t7\tadvmod\t_\t_\n"
        "7\tdifferant\tdiffero\tVERB\t_\t_\t2\tccomp\t_\t_\n\n")[0]
    assert cc.subordinating_quatenus(list(sent)) == 1
    assert (sent[3]["upos"], sent[3]["deprel"], sent[3]["feats"]) == ("SCONJ", "mark", None)
    assert (sent[5]["upos"], sent[5]["deprel"]) == ("ADV", "advmod")     # indirect question


def test_pronominal_retag_skips_adverbs_and_function_deprels(monkeypatch):
    """rc3: Harrington locative hic (ADV orphan) and Perseus qui mark stay as the source tagged them."""
    monkeypatch.delenv("LATINCY_CLOSED_CLASS_MAP", raising=False)
    hic = {"lemma": "hic", "upos": "ADV", "deprel": "orphan"}
    assert not cc.harmonize_closed_class(hic, "harrington") and hic["upos"] == "ADV"
    qui = {"lemma": "qui", "upos": "SCONJ", "deprel": "mark"}
    assert not cc.harmonize_closed_class(qui, "perseus") and qui["upos"] == "SCONJ"
    det = {"lemma": "hic", "upos": "ADJ", "deprel": "det"}
    assert cc.harmonize_closed_class(det, "harrington") and det["upos"] == "DET"


def _det_with_child(child_deprel):
    return [
        {"id": 1, "form": "multi", "lemma": "multus", "upos": "DET", "deprel": "det", "head": 2, "feats": None},
        {"id": 2, "form": "homines", "lemma": "homo", "upos": "NOUN", "deprel": "root", "head": 0, "feats": None},
        {"id": 3, "form": "x", "lemma": "x", "upos": "ADV", "deprel": child_deprel, "head": 1, "feats": None},
    ]


@pytest.mark.parametrize("child", ["advmod", "conj", "cc", "punct", "case"])
def test_nonleaf_det_keeps_det_for_children_the_validator_allows(child):
    sent = _det_with_child(child)
    assert cc.restore_nonleaf_policy_det(sent, "proiel") == 0
    assert sent[0]["deprel"] == "det"


@pytest.mark.parametrize("child", ["nmod", "appos", "acl:relcl"])
def test_nonleaf_det_becomes_amod_for_children_the_validator_forbids(child):
    sent = _det_with_child(child)
    assert cc.restore_nonleaf_policy_det(sent, "proiel") == 1
    assert sent[0]["deprel"] == "amod"
