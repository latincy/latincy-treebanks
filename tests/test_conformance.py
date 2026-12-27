"""Conformance gate (scripts/validate/conformance.py): each known defect class must FAIL."""

import sys
from pathlib import Path

import srsly

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts" / "validate"))
import conformance as cf  # noqa: E402

PROFILE = srsly.read_yaml(cf.PROFILE)


def row(i, form, lemma, upos, head, deprel):
    return f"{i}\t{form}\t{lemma}\t{upos}\t_\t_\t{head}\t{deprel}\t_\t_"


def sent(sid, rows):
    return f"# sent_id = {sid}\n" + "\n".join(row(*r) for r in rows) + "\n\n"


# UD-shaped PP: "dicam de re" -> re obl dicam, de case re
GOOD_PP = [(1, "dicam", "dico", "VERB", 0, "root"), (2, "de", "de", "ADP", 3, "case"),
           (3, "re", "res", "NOUN", 1, "obl")]
# AGDT-shaped PP: de case -> dicam, re obl -> de
BAD_PP = [(1, "dicam", "dico", "VERB", 0, "root"), (2, "de", "de", "ADP", 1, "case"),
          (3, "re", "res", "NOUN", 2, "obl")]


def write_combined(tmp_path, train_blocks, dev_blocks=None, test_blocks=None):
    d = tmp_path / "combined"
    d.mkdir()
    for split, blocks in (("train", train_blocks), ("dev", dev_blocks or {}), ("test", test_blocks or {})):
        text = "".join(f"# source_treebank = {src}\n" + "".join(sents) for src, sents in blocks.items())
        (d / f"la_latincy-ud-{split}.conllu").write_text(text, encoding="utf-8")
        dep = "".join(f"# source_treebank = {src}\n" + "".join(sents) for src, sents in blocks.items()
                      if src != "lasla")
        (d / f"la_latincydep-ud-{split}.conllu").write_text(dep, encoding="utf-8")
    return d


def checks(tmp_path, train, dev=None, test=None, closed=None):
    d = write_combined(tmp_path, train, dev, test)
    findings, _ = cf.audit(d, PROFILE, closed or {})
    return {(f.source, f.check) for f in findings if f.status == "FAIL"}


def test_clean_ud_source_passes(tmp_path):
    train = {"ittb": [sent(f"t{i}", GOOD_PP) for i in range(120)]}
    assert checks(tmp_path, train) == set()


def test_uninverted_pp_fails(tmp_path):
    train = {"harrington": [sent(f"h{i}", BAD_PP) for i in range(120)]}
    got = checks(tmp_path, train)
    assert ("harrington", "case_to_predicate") in got
    assert ("harrington", "leaf_case") in got
    assert ("harrington", "content_under_function_word") in got


def test_placeholder_stars_and_unmasked_syntax_fail(tmp_path):
    star = [(1, "arma", "arma", "NOUN", 0, "root"), (2, "uirum", "uir", "NOUN", 1, "dep"),
            (3, "cano", "cano", "VERB", 1, "dep")]
    got = checks(tmp_path, {"lasla": [sent(f"l{i}", star) for i in range(30)]})
    assert ("lasla", "syntax_not_masked") in got
    assert ("lasla", "placeholder_trees") in got


def test_masked_lasla_passes(tmp_path):
    masked = [(1, "arma", "arma", "NOUN", "_", "_"), (2, "cano", "cano", "VERB", "_", "_")]
    assert checks(tmp_path, {"lasla": [sent(f"l{i}", masked) for i in range(30)]}) == set()


def test_no_root_fails(tmp_path):
    noroot = [(1, "a", "a", "NOUN", 2, "nmod"), (2, "b", "b", "NOUN", 1, "nmod")]
    assert ("ittb", "tree_no_root") in checks(tmp_path, {"ittb": [sent("x", noroot)]})


def test_leakage_fails(tmp_path):
    long = [(1, "gallia", "gallia", "PROPN", 0, "root"), (2, "est", "sum", "AUX", 1, "cop"),
            (3, "omnisdiuisa", "omnis", "ADJ", 1, "amod")]
    got = checks(tmp_path, {"harrington": [sent("h", long)]}, test={"perseus": [sent("p", long)]})
    assert ("harrington", "leakage") in got


def test_train_only_source_in_eval_fails(tmp_path):
    got = checks(tmp_path, {"ittb": [sent("t", GOOD_PP)]}, dev={"harrington": [sent("h", GOOD_PP)]})
    assert ("harrington", "train_only_in_dev") in got


def test_closed_class_majority_off_fails_and_policy_is_strict(tmp_path):
    ille = [(1, "ille", "ille", "PRON", 0, "root")]
    est = [(1, "est", "sum", "VERB", 0, "root")]
    train = {"harrington": [sent(f"i{i}", ille) for i in range(25)],
             "ittb": [sent(f"s{i}", est) for i in range(1)] + [sent(f"a{i}", [(1, "est", "sum", "AUX", 0, "root")])
                                                             for i in range(40)]}
    got = checks(tmp_path, train, closed={"ille": {"DET"}})
    assert ("harrington", "closed_class_upos") in got
    assert ("ittb", "closed_class_upos") in got   # policy: sum AUX, zero tolerance


def test_allowlist_caps_count(tmp_path):
    f = cf.Finding("lasla", "closed_class_upos", 62, "iuxta")
    cf.apply_allowlist([f], {("lasla", "closed_class_upos"): 62})
    assert f.status == "ALLOWED"
    g = cf.Finding("lasla", "closed_class_upos", 63, "iuxta")
    cf.apply_allowlist([g], {("lasla", "closed_class_upos"): 62})
    assert g.status == "FAIL"


def test_relation_inventory_rejects_unknown(tmp_path):
    rows = [(1, "dicam", "dico", "VERB", 0, "root"), (2, "x", "x", "X", 1, "nonsense")]
    assert ("ittb", "relation_inventory") in checks(tmp_path, {"ittb": [sent("t", rows)]})


def feats_sent(sid, lemma_feats):
    """Root VERB + one dependent token per (form, lemma, upos, feats)."""
    rows = [f"1\tdicit\tdico\tVERB\t_\tMood=Ind\t0\troot\t_\t_"]
    for i, (form, lemma, upos, feats) in enumerate(lemma_feats, start=2):
        rows.append(f"{i}\t{form}\t{lemma}\t{upos}\t_\t{feats}\t1\tobj\t_\t_")
    return f"# sent_id = {sid}\n" + "\n".join(rows) + "\n\n"


def feats_findings(tmp_path, train, profile=PROFILE):
    d = write_combined(tmp_path, train)
    findings, _ = cf.audit(d, profile, {})
    return {(f.source, f.check, f.status) for f in findings if f.check.startswith("feats_")}


def test_feats_split_same_lemma_is_review(tmp_path):
    # same lemma + slot: proiel omits Aspect on the infinitive, ittb marks it
    inf_with = ("dicere", "dico", "VERB", "Aspect=Imp|VerbForm=Inf|Voice=Act")
    inf_without = ("dicere", "dico", "VERB", "VerbForm=Inf|Voice=Act")
    train = {"ittb": [feats_sent(f"i{k}", [inf_with]) for k in range(150)],
             "proiel": [feats_sent(f"p{k}", [inf_without]) for k in range(150)]}
    undecided = {**PROFILE, "feats_policy": {}}
    assert ("*", "feats_split_VERB/Inf_Aspect", "REVIEW") in feats_findings(tmp_path, train, undecided)


def test_feats_genre_difference_is_not_a_split(tmp_path):
    # different lemmas carry different features: no lemma-controlled split
    train = {"llct": [feats_sent(f"l{k}", [("ego", "ego", "PRON", "Case=Nom|Number=Sing|Person=1")])
                      for k in range(150)],
             "ittb": [feats_sent(f"i{k}", [("quod", "qui", "PRON", "Case=Nom|Gender=Neut|Number=Sing")])
                      for k in range(150)]}
    assert not any(c.startswith("feats_split") for _, c, _ in feats_findings(tmp_path, train))


def test_feats_policy_fails_violating_source(tmp_path):
    inf_with = ("dicere", "dico", "VERB", "Aspect=Imp|VerbForm=Inf|Voice=Act")
    inf_without = ("dicere", "dico", "VERB", "VerbForm=Inf|Voice=Act")
    train = {"ittb": [feats_sent(f"i{k}", [inf_with]) for k in range(150)],
             "proiel": [feats_sent(f"p{k}", [inf_without]) for k in range(150)]}
    profile = {**PROFILE, "feats_policy": {"VERB/Inf": {"Aspect": "required"}}}
    got = feats_findings(tmp_path, train, profile)
    assert ("proiel", "feats_policy_VERB/Inf_Aspect", "FAIL") in got
    assert not any(s == "ittb" for s, _, _ in got)
    assert not any(c.startswith("feats_split") for _, c, _ in got)   # decided -> no longer REVIEW


def test_feats_policy_lemma_scope(tmp_path):
    # Number required on NUM except indeclinable cardinals: decem may omit it, duo may not
    duo_no = ("duo", "duo", "NUM", "Case=Nom|Gender=Masc|NumType=Card")
    decem = ("decem", "decem", "NUM", "NumType=Card")
    train = {"ittb": [feats_sent(f"i{k}", [duo_no, decem]) for k in range(150)]}
    rule = {"NUM": {"Number": {"rule": "required", "except_lemmas": ["decem"]}}}
    got = feats_findings(tmp_path, train, {**PROFILE, "feats_policy": rule})
    assert got == {("ittb", "feats_policy_NUM_Number", "FAIL")}
    only = {"NUM": {"Number": {"rule": "required", "lemmas": ["decem"]}}}
    (tmp_path / "b").mkdir()
    assert ("ittb", "feats_policy_NUM_Number", "FAIL") in feats_findings(tmp_path / "b", train,
                                                                          {**PROFILE, "feats_policy": only})


def test_seed_takes_open_class_majority_when_train_only_source_is_closed_class(tmp_path, monkeypatch):
    """ergo: pooled UD ADV, LASLA CCONJ -> in scope (allowed ADV); an ADV lemma no source tags
    closed-class stays out."""
    def blk(src, lemma, upos, n):
        return [(src, "x", [[str(i + 1), lemma, lemma, upos]]) for i in range(n)]
    data = blk("ittb", "ergo", "ADV", 99) + blk("lasla", "ergo", "CCONJ", 60) + blk("ittb", "bene", "ADV", 99)
    monkeypatch.setattr(cf, "blocks", lambda path: iter(data))
    out = tmp_path / "cc.tsv"
    cf.seed_closed_class(tmp_path, {"sources": {"lasla": {"train_only": True}}}, out)
    rows = {l.split("\t")[0]: l.split("\t")[1] for l in out.read_text().splitlines() if not l.startswith(("#", "lemma"))}
    assert rows == {"ergo": "ADV"}


def test_seed_allows_a_ud_treebanks_own_majority(tmp_path, monkeypatch):
    """ubi: pool ADV 91%, but ITTB's own majority is SCONJ -> SCONJ allowed."""
    def blk(src, lemma, upos, n):
        return [(src, "x", [[str(i + 1), lemma, lemma, upos]]) for i in range(n)]
    data = blk("proiel", "ubi", "ADV", 800) + blk("ittb", "ubi", "SCONJ", 40) + blk("ittb", "ubi", "ADV", 30) \
        + blk("lasla", "ubi", "SCONJ", 60)
    monkeypatch.setattr(cf, "blocks", lambda path: iter(data))
    out = tmp_path / "cc.tsv"
    cf.seed_closed_class(tmp_path, {"sources": {"lasla": {"train_only": True}}}, out)
    rows = {l.split("\t")[0]: l.split("\t")[1] for l in out.read_text().splitlines() if not l.startswith(("#", "lemma"))}
    assert rows == {"ubi": "ADV,SCONJ"}
