"""Gerund vs gerundive harmonization (scripts/harmonize/gerund.py): one test per construction."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from harmonize.gerund import harmonize_gerunds  # noqa: E402

PART = "Aspect=Prosp|Case={c}|Gender={g}|Number={n}|VerbForm=Part|Voice=Pass"


def f(s):
    return dict(x.split("=", 1) for x in s.split("|")) if s else None


def t(i, form, lemma, upos, feats, head, deprel):
    return {"id": i, "form": form, "lemma": lemma, "upos": upos, "feats": f(feats),
            "head": head, "deprel": deprel}


def nd(i, form, case, gender, number, head, deprel, lemma="facio"):
    return t(i, form, lemma, "VERB", PART.format(c=case, g=gender, n=number), head, deprel)


def vf(tok):
    return tok["feats"]["VerbForm"]


def test_prepositional_gerundive_noun_under_it():
    # ad urbem capiendam: capiendam heads, urbem nsubj:pass agreeing
    s = [t(1, "ad", "ad", "ADP", None, 3, "case"),
         t(2, "urbem", "urbs", "NOUN", "Case=Acc|Gender=Fem|Number=Sing", 3, "nsubj:pass"),
         nd(3, "capiendam", "Acc", "Fem", "Sing", 0, "root", "capio")]
    harmonize_gerunds(s)
    assert vf(s[2]) == "Gdv" and s[2]["feats"]["Voice"] == "Pass" and s[2]["feats"]["Gender"] == "Fem"


def test_prepositional_gerundive_neuter_noun_under_it():
    # ad bellum gerendum: neuter singular, identical in form to a gerund; agreement decides
    s = [t(1, "ad", "ad", "ADP", None, 3, "case"),
         t(2, "bellum", "bellum", "NOUN", "Case=Acc|Gender=Neut|Number=Sing", 3, "obj"),
         nd(3, "gerendum", "Acc", "Neut", "Sing", 0, "root", "gero")]
    harmonize_gerunds(s)
    assert vf(s[2]) == "Gdv"


def test_gerundive_attached_to_its_noun():
    s = [t(1, "propositum", "propositum", "NOUN", "Case=Acc|Gender=Neut|Number=Sing", 0, "root"),
         nd(2, "ostendendum", "Acc", "Neut", "Sing", 1, "amod", "ostendo")]
    harmonize_gerunds(s)
    assert vf(s[1]) == "Gdv"


def test_prepositional_gerund():
    s = [t(1, "ad", "ad", "ADP", None, 2, "case"),
         nd(2, "pugnandum", "Acc", "Neut", "Sing", 0, "root", "pugno")]
    harmonize_gerunds(s)
    assert s[1]["feats"] == {"Case": "Acc", "Number": "Sing", "VerbForm": "Ger"}


def test_gerund_governing_object():
    # ad destruendum errores: errores (Acc Plur) does not agree with the form -> gerund
    s = [t(1, "ad", "ad", "ADP", None, 2, "case"),
         nd(2, "destruendum", "Acc", "Neut", "Sing", 0, "root", "destruo"),
         t(3, "errores", "error", "NOUN", "Case=Acc|Gender=Masc|Number=Plur", 2, "obj")]
    harmonize_gerunds(s)
    assert vf(s[1]) == "Ger"


def test_passive_periphrastic_and_impersonal():
    s = [t(1, "Carthago", "Carthago", "PROPN", "Case=Nom|Gender=Fem|Number=Sing", 2, "nsubj:pass"),
         nd(2, "delenda", "Nom", "Fem", "Sing", 0, "root", "deleo"),
         t(3, "est", "sum", "AUX", "Mood=Ind|Number=Sing|Person=3|VerbForm=Fin", 2, "aux:pass")]
    harmonize_gerunds(s)
    assert vf(s[1]) == "Gdv"
    imp = [nd(1, "pugnandum", "Nom", "Neut", "Sing", 0, "root", "pugno"),
           t(2, "est", "sum", "AUX", "VerbForm=Fin", 1, "cop")]
    harmonize_gerunds(imp)
    assert vf(imp[0]) == "Gdv"          # impersonal periphrastic: gerundive (school grammar)


def test_periphrastic_with_esse_elided():
    s = [t(1, "putaui", "puto", "VERB", "VerbForm=Fin", 0, "root"),
         nd(2, "edicendum", "Acc", "Neut", "Sing", 1, "ccomp", "edico")]
    harmonize_gerunds(s)
    assert vf(s[1]) == "Gdv"


def test_genitive_gerund_with_noun_head():
    # ars scribendi: genitive modifier of a nominative noun -> gerund
    s = [t(1, "ars", "ars", "NOUN", "Case=Nom|Gender=Fem|Number=Sing", 0, "root"),
         nd(2, "scribendi", "Gen", "Neut", "Sing", 1, "acl", "scribo")]
    harmonize_gerunds(s)
    assert vf(s[1]) == "Ger"


def test_conjunct_without_evidence_inherits():
    s = [t(1, "curabo", "curo", "VERB", "VerbForm=Fin", 0, "root"),
         nd(2, "edicendum", "Acc", "Neut", "Sing", 1, "ccomp", "edico"),
         t(3, "et", "et", "CCONJ", None, 4, "cc"),
         nd(4, "proponendum", "Acc", "Neut", "Sing", 2, "conj", "propono")]
    harmonize_gerunds(s)
    assert vf(s[1]) == vf(s[3]) == "Gdv"


def test_no_syntax_keeps_source_labels():
    s = [t(1, "dicendi", "dico", "VERB", "Aspect=Prosp|Case=Gen|Number=Sing|VerbForm=Ger|Voice=Pass", "_", "_")]
    harmonize_gerunds(s)
    assert s[0]["feats"] == {"Case": "Gen", "Number": "Sing", "VerbForm": "Ger"}


def test_future_active_participle_untouched():
    s = [t(1, "uenturus", "uenio", "VERB", "Aspect=Prosp|Case=Nom|Gender=Masc|Number=Sing|VerbForm=Part|Voice=Act",
           0, "root")]
    harmonize_gerunds(s)
    assert vf(s[0]) == "Part"


def test_off_switch(monkeypatch):
    monkeypatch.setenv("LATINCY_FEATS_POLICY", "off")
    s = [t(1, "ad", "ad", "ADP", None, 2, "case"), nd(2, "pugnandum", "Acc", "Neut", "Sing", 0, "root")]
    harmonize_gerunds(s)
    assert vf(s[1]) == "Part"


def test_string_ids_lasla_reader():
    # the LASLA reader keeps ids/heads as strings and has no syntax
    s = [{"id": "1", "form": "faciendam", "lemma": "facio", "upos": "VERB", "head": "_", "deprel": "_",
          "feats": f("Aspect=Prosp|Case=Acc|Gender=Fem|Number=Sing|VerbForm=Gdv|Voice=Pass")}]
    harmonize_gerunds(s)
    assert s[0]["feats"]["VerbForm"] == "Gdv" and s[0]["feats"]["Voice"] == "Pass"


def test_impersonal_gerundive_gets_neuter_singular():
    # PROIEL labels the impersonal periphrastic a gerund, with no Gender/Number
    s = [t(1, "dixit", "dico", "VERB", "VerbForm=Fin", 0, "root"),
         t(2, "cauendum", "caueo", "VERB", "Case=Acc|VerbForm=Ger", 1, "ccomp")]
    harmonize_gerunds(s)
    assert s[1]["feats"] == {"Aspect": "Prosp", "Case": "Acc", "Gender": "Neut", "Number": "Sing",
                             "VerbForm": "Gdv", "Voice": "Pass"}


def test_source_labelled_forms_outside_the_pattern_are_normalized():
    voc = [t(1, "miserande", "miseror", "VERB", "Case=Voc|Gender=Masc|Number=Sing|VerbForm=Gdv", 0, "root")]
    harmonize_gerunds(voc)
    assert voc[0]["feats"]["Voice"] == "Pass" and voc[0]["feats"]["Aspect"] == "Prosp"
    arch = [{"id": "1", "form": "uiuondo", "lemma": "uiuo", "upos": "VERB", "head": "_", "deprel": "_",
             "feats": f("Aspect=Prosp|Case=Abl|Number=Sing|VerbForm=Ger|Voice=Pass")}]
    harmonize_gerunds(arch)
    assert arch[0]["feats"] == {"Case": "Abl", "Number": "Sing", "VerbForm": "Ger"}
