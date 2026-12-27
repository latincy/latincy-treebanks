"""LatinCy FEATS conventions (scripts/harmonize/feats_policy.py): one test per rule."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from harmonize.feats_policy import apply_feats_policy  # noqa: E402
from harmonize.standardize import apply_all_standardization  # noqa: E402


def tok(form, lemma, upos, feats=None, deprel="dep"):
    return {"id": 1, "form": form, "lemma": lemma, "upos": upos, "xpos": "_",
            "feats": dict(feats) if feats else None, "head": 0, "deprel": deprel}


def feats(t):
    return apply_feats_policy(t)["feats"] or {}


# Aspect on infinitives and participles (PROIEL omits the predictable present Aspect)
def test_present_infinitive_gets_imp():
    assert feats(tok("dicere", "dico", "VERB", {"VerbForm": "Inf", "Voice": "Act"}))["Aspect"] == "Imp"


def test_perfect_infinitive_kept():
    assert feats(tok("dixisse", "dico", "VERB", {"Aspect": "Perf", "VerbForm": "Inf"}))["Aspect"] == "Perf"


def test_present_participle_gets_imp_future_gets_prosp():
    assert feats(tok("dicentem", "dico", "VERB", {"VerbForm": "Part", "Case": "Acc"}))["Aspect"] == "Imp"
    assert feats(tok("uenturus", "uenio", "VERB", {"VerbForm": "Part", "Case": "Nom"}))["Aspect"] == "Prosp"
    assert feats(tok("futuram", "sum", "AUX", {"VerbForm": "Part", "Case": "Acc"}))["Aspect"] == "Prosp"


def test_ambiguous_participle_left_unfilled():
    assert "Aspect" not in feats(tok("spoliatum", "spolio", "VERB", {"VerbForm": "Part"}))


# Person on possessive determiners (lexical), on no other DET
def test_possessive_person_filled_other_det_stripped():
    assert feats(tok("meus", "meus", "DET", {"Case": "Nom"}))["Person"] == "1"
    assert feats(tok("uestra", "uester", "DET", {"Case": "Nom"}))["Person"] == "2"
    assert feats(tok("suam", "suus", "DET", {"Case": "Acc"}))["Person"] == "3"
    assert "Person" not in feats(tok("illa", "ille", "DET", {"Case": "Nom", "Person": "3"}))


# Polarity=Neg on lexically negative words only
def test_polarity_on_negative_words():
    for form, lemma, upos in [("neque", "neque", "CCONJ"), ("nisi", "nisi", "SCONJ"),
                              ("nihil", "nihil", "PRON"), ("nullus", "nullus", "DET"),
                              ("nemo", "nemo", "PRON"), ("non", "non", "PART")]:
        assert feats(tok(form, lemma, upos))["Polarity"] == "Neg", lemma


def test_polarity_ne_only_when_negative():
    assert feats(tok("ne", "ne", "SCONJ"))["Polarity"] == "Neg"
    assert "Polarity" not in feats(tok("ne", "ne", "PART", deprel="discourse"))   # -ne enclitic


def test_polarity_stripped_elsewhere():
    assert "Polarity" not in feats(tok("an", "an", "PART", {"Polarity": "Neg"}))
    assert "Polarity" not in feats(tok("impossibilis", "impossibilis", "ADJ", {"Polarity": "Neg", "Case": "Nom"}))


# Person only on personal + reflexive pronouns; no Number on sui
def test_pronoun_person():
    assert feats(tok("ego", "ego", "PRON", {"Case": "Nom"}))["Person"] == "1"
    assert "Person" not in feats(tok("eum", "is", "PRON", {"Case": "Acc", "Person": "3"}))


def test_sui_number_stripped():
    assert "Number" not in feats(tok("se", "sui", "PRON", {"Case": "Acc", "Number": "Sing"}))


# Adverbs carry no features (closes the satis ADV Gender/Number fill)
def test_adverb_featureless():
    assert apply_feats_policy(tok("satis", "satis", "ADV", {"Gender": "Neut", "Number": "Sing"}))["feats"] is None


# Indeclinables
def test_indeclinable_cardinal_stripped_declinable_filled():
    assert feats(tok("decem", "decem", "NUM", {"Case": "Acc", "Number": "Plur", "NumType": "Card"})) \
        .keys().isdisjoint({"Case", "Gender", "Number"})
    assert feats(tok("mille", "mille", "NUM", {"Number": "Sing"})).get("Number") is None
    assert feats(tok("milia", "mille", "NUM", {"Case": "Acc", "Number": "Plur"}))["Number"] == "Plur"
    assert feats(tok("duo", "duo", "NUM", {"Case": "Nom"}))["Number"] == "Plur"


def test_indeclinable_det_and_no_case_lemmas():
    assert feats(tok("quot", "quot", "DET", {"Case": "Nom", "Gender": "Masc", "Number": "Plur"})) == {}
    f = feats(tok("nihil", "nihil", "PRON", {"Case": "Acc", "Gender": "Neut", "Number": "Sing"}))
    assert "Case" not in f and f["Gender"] == "Neut"


def test_nemo_lexical_fill():
    f = feats(tok("nemo", "nemo", "PRON", {"Case": "Nom"}))
    assert f["Gender"] == "Masc" and f["Number"] == "Sing" and f["Case"] == "Nom"


# Abbreviations are left as they are
def test_abbreviation_untouched():
    t = tok("C.", "Gaius", "PROPN")
    assert apply_feats_policy(t)["feats"] is None


# Wired into the shared standardization path, after systematic harmonization
def test_runs_in_apply_all_standardization():
    t = tok("neque", "neque", "CCONJ")
    assert apply_all_standardization(t, "PROIEL")["feats"]["Polarity"] == "Neg"


def test_off_switch_for_baseline_builds(monkeypatch):
    monkeypatch.setenv("LATINCY_FEATS_POLICY", "off")
    t = tok("eum", "is", "PRON", {"Case": "Acc", "Person": "3"})
    assert apply_feats_policy(t)["feats"]["Person"] == "3"


def test_ne_without_syntax_trusts_source_polarity():
    # LASLA: no deprel; negative PART ne carries Polarity=Neg, the enclitic does not
    assert feats(tok("ne", "ne", "PART", {"Polarity": "Neg"}, deprel="_"))["Polarity"] == "Neg"
    assert "Polarity" not in feats(tok("ne", "ne", "PART", None, deprel="_"))


def test_more_negatives_and_non_negatives():
    for lemma, upos in [("necne", "CCONJ"), ("necdum", "CCONJ"), ("nedum", "SCONJ"), ("necubi", "SCONJ")]:
        assert feats(tok(lemma, lemma, upos))["Polarity"] == "Neg", lemma
    for lemma, upos in [("an", "PART"), ("num", "PART"), ("sin", "SCONJ"), ("necnon", "CCONJ")]:
        assert "Polarity" not in feats(tok(lemma, lemma, upos, {"Polarity": "Neg"})), lemma


# Degree=Pos on ADJ unless a numeral adjective; NumType=Card on NUM (PJB 2026-10-28)
def test_bare_adj_gets_degree_pos():
    assert feats(tok("possibilis", "possibilis", "ADJ", {"Case": "Nom"}))["Degree"] == "Pos"


def test_numeral_adj_gets_no_degree():
    assert "Degree" not in feats(tok("primus", "primus", "ADJ", {"NumType": "Ord", "Case": "Nom"}))


def test_existing_degree_kept():
    assert feats(tok("maior", "magnus", "ADJ", {"Degree": "Cmp"}))["Degree"] == "Cmp"


def test_num_gets_card_and_keeps_existing():
    assert feats(tok("iii", "iii", "NUM"))["NumType"] == "Card"
    assert feats(tok("tres", "tres", "NUM", {"NumType": "Card", "Case": "Nom"}))["NumType"] == "Card"


def test_bare_ordinal_gets_numtype_and_no_degree():
    f = feats(tok("tertium", "tertius", "ADJ", {"Case": "Acc"}))
    assert f["NumType"] == "Ord" and "Degree" not in f


def test_distributive_gets_dist():
    assert feats(tok("binos", "bini", "ADJ", {"Case": "Acc"}))["NumType"] == "Dist"


def test_finalize_feats_rederives_rich_features_after_retag():
    """ADJ omnis standardized, then retagged DET: PronType filled, Degree dropped."""
    from harmonize.standardize import finalize_feats
    t = tok("omnis", "omnis", "ADJ", {"Case": "Nom", "Degree": "Pos"})
    t["upos"] = "DET"
    f = finalize_feats(t)["feats"]
    assert f.get("PronType") == "Tot" and "Degree" not in f


def test_finalize_feats_drops_adj_degree_on_retag_to_num():
    from harmonize.standardize import finalize_feats
    t = tok("duas", "duo", "ADJ", {"Case": "Acc", "Degree": "Pos"})
    t["upos"] = "NUM"
    f = finalize_feats(t)["feats"]
    assert "Degree" not in f and f["NumType"] == "Card"


def test_substantive_quantum_collapses_to_quantus_det_adverb_kept():
    from harmonize.standardize import norm_pronoun_lemmas
    t = norm_pronoun_lemmas(tok("quanti", "quantum", "PRON", {"Case": "Gen"}))
    assert (t["lemma"], t["upos"]) == ("quantus", "DET")
    t = norm_pronoun_lemmas(tok("tanti", "tantum", "DET", {"Case": "Gen"}))
    assert (t["lemma"], t["upos"]) == ("tantus", "DET")
    t = norm_pronoun_lemmas(tok("quantum", "quantum", "ADV"))
    assert (t["lemma"], t["upos"]) == ("quantum", "ADV")


def test_numtype_vocabulary_where_sources_tie():
    assert feats(tok("quantum", "quantum", "ADV"))["NumType"] == "Card"
    assert "NumType" not in feats(tok("quanto", "quanto", "ADV", {"NumType": "Card"}))
    assert feats(tok("secundo", "secundo", "ADV"))["NumType"] == "Ord"
    assert feats(tok("septiens", "septiens", "ADV"))["NumType"] == "Mult"
    assert feats(tok("complures", "complures", "DET", {"Case": "Nom"}))["NumType"] == "Card"
    assert "NumType" not in feats(tok("secundo", "secundo", "VERB", {"VerbForm": "Fin"}))


def test_adv_prontype_vocabulary():
    assert "PronType" not in feats(tok("tunc", "tunc", "ADV", {"PronType": "Dem"}))
    assert "PronType" not in feats(tok("aliquando", "aliquando", "ADV", {"PronType": "Rel"}))
    assert feats(tok("utrum", "utrum", "ADV"))["PronType"] == "Int"
    assert feats(tok("ita", "ita", "ADV", {"PronType": "Dem"}))["PronType"] == "Dem"     # untouched
    assert feats(tok("ubi", "ubi", "ADV", {"PronType": "Rel"}))["PronType"] == "Rel"     # contextual, source kept


def test_det_prontype_vocabulary():
    assert "PronType" not in feats(tok("solus", "solus", "DET", {"PronType": "Emp", "Case": "Nom"}))
    assert feats(tok("complures", "complures", "DET", {"Case": "Nom"}))["PronType"] == "Ind"


def test_locative_adverb_lemma_fixes():
    from harmonize.standardize import norm_pronoun_lemmas
    t = norm_pronoun_lemmas(tok("ibi", "ubi", "ADV", {"PronType": "Rel"}))
    assert t["lemma"] == "ibi" and "PronType" not in feats(t)
    assert norm_pronoun_lemmas(tok("illuc", "illic", "ADV"))["lemma"] == "illuc"
    assert norm_pronoun_lemmas(tok("ubi", "ubi", "ADV"))["lemma"] == "ubi"     # real ubi untouched
    assert norm_pronoun_lemmas(tok("quam", "qui", "ADV"))["lemma"] == "quam"
    assert norm_pronoun_lemmas(tok("quam", "qui", "PRON"))["lemma"] == "qui"   # relative pronoun kept
    assert norm_pronoun_lemmas(tok("illuc", "illic", "DET"))["lemma"] == "illic"  # demonstrative kept
