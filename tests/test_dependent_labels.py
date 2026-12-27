"""Harrington converter: clausal vs nominal dependent labels (perseus_xml._refine_dependent_labels)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from treebanks import perseus_xml as px  # noqa: E402


def tree(*toks):
    """toks: (form, upos, feats, head, deprel)."""
    return {i + 1: {"id": i + 1, "form": f, "upos": u, "feats": fe, "head": h, "deprel": d}
            for i, (f, u, fe, h, d) in enumerate(toks)}


def rels(nodes):
    px._refine_dependent_labels(nodes)
    return [n["deprel"] for n in nodes.values()]


def test_case_marked_noun_under_adv_is_obl():
    # gladio pugnat: AGDT ADV on an ablative noun
    assert rels(tree(("gladio", "NOUN", {"Case": "Abl"}, 2, "advmod"), ("pugnat", "VERB", {"VerbForm": "Fin"}, 0, "root")))[0] == "obl"


def test_prepositional_obj_is_obl():
    # in urbem uenit: noun took AuxP's OBJ slot, keeps its case child
    got = rels(tree(("in", "ADP", {}, 2, "case"), ("urbem", "NOUN", {"Case": "Acc"}, 3, "obj"),
                    ("uenit", "VERB", {"VerbForm": "Fin"}, 0, "root")))
    assert got[1] == "obl"


def test_dative_obj_is_obl_ablative_obj_stays():
    assert rels(tree(("mihi", "PRON", {"Case": "Dat"}, 2, "obj"), ("placet", "VERB", {"VerbForm": "Fin"}, 0, "root")))[0] == "obl"
    assert rels(tree(("gladio", "NOUN", {"Case": "Abl"}, 2, "obj"), ("utitur", "VERB", {"VerbForm": "Fin"}, 0, "root")))[0] == "obj"


def test_verbal_adv_is_advcl():
    # si egebis: finite verb under ADV
    assert rels(tree(("si", "SCONJ", {}, 2, "mark"), ("egebis", "VERB", {"VerbForm": "Fin"}, 3, "advmod"),
                     ("dabo", "VERB", {"VerbForm": "Fin"}, 0, "root")))[1] == "advcl"


def test_infinitive_obj_xcomp_without_subject_ccomp_with():
    assert rels(tree(("uolo", "VERB", {"VerbForm": "Fin"}, 0, "root"), ("ire", "VERB", {"VerbForm": "Inf"}, 1, "obj")))[1] == "xcomp"
    got = rels(tree(("dico", "VERB", {"VerbForm": "Fin"}, 0, "root"), ("eum", "PRON", {"Case": "Acc"}, 3, "nsubj"),
                    ("uenisse", "VERB", {"VerbForm": "Inf"}, 1, "obj")))
    assert got[2] == "ccomp"


def test_finite_attribute_is_relcl_and_infinitive_subject_is_csubj():
    got = rels(tree(("homo", "NOUN", {"Case": "Nom"}, 0, "root"), ("quem", "PRON", {"Case": "Acc"}, 3, "obj"),
                    ("uidi", "VERB", {"VerbForm": "Fin"}, 1, "nmod")))
    assert got[2] == "acl:relcl"
    assert rels(tree(("errare", "VERB", {"VerbForm": "Inf"}, 2, "nsubj"), ("est", "AUX", {"VerbForm": "Fin"}, 0, "root")))[0] == "csubj"


def test_plain_adverb_untouched_and_vocative():
    assert rels(tree(("bene", "ADV", {}, 2, "advmod"), ("dicit", "VERB", {"VerbForm": "Fin"}, 0, "root")))[0] == "advmod"
    assert rels(tree(("Marce", "PROPN", {"Case": "Voc"}, 2, "orphan"), ("ueni", "VERB", {"VerbForm": "Fin"}, 0, "root")))[0] == "vocative"


def test_no_relabel_under_function_words_and_nominal_head_gives_nmod():
    # tantus ... ut: clause under a det stays advmod (attachment problem, not a label one)
    got = rels(tree(("tantus", "DET", {"Case": "Nom"}, 2, "det"), ("timor", "NOUN", {"Case": "Nom"}, 0, "root"),
                    ("fugerent", "VERB", {"VerbForm": "Fin"}, 1, "advmod")))
    assert got[2] == "advmod"
    # case-marked noun under a noun: nmod, not obl
    got = rels(tree(("amor", "NOUN", {"Case": "Nom"}, 0, "root"), ("patriae", "NOUN", {"Case": "Dat"}, 1, "obj")))
    assert got[1] == "nmod"
    # coordinator with a dependent is not made cc
    got = rels(tree(("et", "CCONJ", {}, 3, "advmod"), (",", "PUNCT", {}, 1, "punct"), ("uenit", "VERB", {"VerbForm": "Fin"}, 0, "root")))
    assert got[0] == "advmod"
