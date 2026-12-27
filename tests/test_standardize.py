#!/usr/bin/env python3
"""Tests for standardize.py and harmonization modules.

Run with: python3 -m pytest tests/test_standardize.py -v
From the latincy-treebanks root directory.
"""

import sys
from pathlib import Path

import pytest

# Add scripts directory to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import conllu
from restructure.postprocess import add_end_punctuation, reattach_root_punct
from restructure.conllup import add_end_punctuation as add_end_punctuation_conllup
from harmonize.standardize import (
    DEPREL_COLLAPSE,
    CORE_MORPH_FEATURES,
    normalize_deprel,
    limit_features,
    apply_all_standardization,
    update_numbers,
    update_participles,
    update_sum,
    update_det,
    update_part,
    get_proper_noun,
    update_punct,
    norm_form,
    norm_nec,
    norm_ac,
    norm_au,
    norm_seu_neu,
    norm_short_adp,
    norm_pronoun_lemmas,
    norm_greek,
    fill_predictable_aspect,
)
from harmonize.systematic import (
    harmonize_indefinite_pronouns,
    harmonize_aliquis_context,
    harmonize_personal_pronouns,
    harmonize_indefinite_determiners,
    harmonize_totality_determiners,
    harmonize_demonstratives,
    harmonize_discourse_particles,
    harmonize_iri_aux,
    harmonize_neque,
    harmonize_aux_restriction,
    apply_all_systematic_harmonization,
)


def make_token(**kwargs):
    """Helper to create a conllu.Token with sensible defaults."""
    defaults = {
        "id": 1,
        "form": "test",
        "lemma": "test",
        "upos": "NOUN",
        "xpos": "noun",
        "feats": None,
        "head": 0,
        "deprel": "root",
        "deps": None,
        "misc": None,
    }
    defaults.update(kwargs)
    return conllu.Token(defaults)


# ===========================================================================
# DEPREL COLLAPSE (standardize.py)
# ===========================================================================

class TestDeprelCollapse:
    """Tests for deprel subtype collapse mapping."""

    def test_tier1_rare_labels_collapse(self):
        """Tier 1 labels (<60 tokens) collapse to base relation."""
        tier1_collapses = {
            "advcl:relcl": "advcl",
            "ccomp:relcl": "ccomp",
            "cop:outer": "cop",
            "csubj:cleft": "csubj",
            "csubj:outer": "csubj",
            "csubj:relcl": "csubj",
            "csubj:reported": "csubj",
            "det:numgov": "det",
            "dislocated:ccomp": "dislocated",
            "dislocated:obl": "dislocated",
            "flat:gov": "flat",
            "flat:redup": "flat",
            "nmod:poss": "nmod",
            "nsubj:cleft": "nsubj",
            "obl:cmp": "obl",
            "orphan:missing": "orphan",
            "parataxis:rep": "parataxis",
            "parataxis:reporting": "parataxis",
            "xcomp:relcl": "xcomp",
        }
        for source, target in tier1_collapses.items():
            token = make_token(deprel=source)
            result = normalize_deprel(token)
            assert result["deprel"] == target, f"{source} should collapse to {target}"

    def test_tier1_expl_pass_to_nsubj_pass(self):
        """expl:pass maps to nsubj:pass (not expl)."""
        token = make_token(deprel="expl:pass")
        result = normalize_deprel(token)
        assert result["deprel"] == "nsubj:pass"

    def test_tier2_high_impact_collapses(self):
        """Tier 2 high-impact inconsistent labels collapse.

        Note: obl:arg is no longer collapsed here — it passes through to
        reinstate_oblique_args() which assigns it from verb valency.
        """
        tier2_collapses = {
            "xcomp:pred": "xcomp",
            "advcl:pred": "advcl",
            "dislocated:obj": "dislocated",
            "dislocated:nsubj": "dislocated",
            "dislocated:csubj": "dislocated",
            "dislocated:advcl": "dislocated",
            "obl:lmod": "obl",
            "obl:tmod": "obl",
            "flat:foreign": "flat",
            "ccomp:reported": "ccomp",
        }
        for source, target in tier2_collapses.items():
            token = make_token(deprel=source)
            result = normalize_deprel(token)
            assert result["deprel"] == target, f"{source} should collapse to {target}"

    def test_obl_arg_passes_through_normalize_deprel(self):
        """obl:arg is no longer collapsed — it passes through for sentence-level assignment."""
        token = make_token(deprel="obl:arg")
        result = normalize_deprel(token)
        assert result["deprel"] == "obl:arg"

    def test_iobj_passes_through(self):
        """iobj is no longer collapsed — passes through for sentence-level iobj assignment."""
        token = make_token(deprel="iobj")
        result = normalize_deprel(token)
        assert result["deprel"] == "iobj"

    def test_tier2b_inconsistent_coverage_collapses(self):
        """Tier 2b: subtypes with poor cross-treebank coverage collapse."""
        tier2b_collapses = {
            # obl:agent intentionally absent — v3.10+ assigns via reinstate_oblique_args()
            "flat:name": "flat",      # 607 tokens; ITTB=0, LLCT=0
            "conj:expl": "conj",      # 983 tokens; PROIEL=5, LLCT=5
            "nsubj:outer": "nsubj",   # 227 tokens; CIRCSE=0, LLCT=0
            "compound": "flat",       # 3 tokens; ITTB only
        }
        for source, target in tier2b_collapses.items():
            token = make_token(deprel=source)
            result = normalize_deprel(token)
            assert result["deprel"] == target, f"{source} should collapse to {target}"

    def test_obl_agent_passes_through_normalize_deprel(self):
        """obl:agent is no longer collapsed — passes through for structural assignment."""
        token = make_token(deprel="obl:agent")
        result = normalize_deprel(token)
        assert result["deprel"] == "obl:agent"

    def test_tier3_preserved(self):
        """Tier 3 well-attested subtypes (all 6 treebanks) are NOT collapsed."""
        preserved = [
            "nsubj:pass", "csubj:pass", "aux:pass",
            "advmod:neg", "advmod:emph", "advmod:lmod", "advmod:tmod",
            "acl:relcl", "advcl:abs", "advcl:cmp",
        ]
        for deprel in preserved:
            token = make_token(deprel=deprel)
            result = normalize_deprel(token)
            assert result["deprel"] == deprel, f"{deprel} should be preserved"

    def test_base_relations_unchanged(self):
        """Base relations without subtypes pass through unchanged."""
        base_rels = [
            "root", "nsubj", "obj", "obl", "advmod", "amod", "nmod",
            "det", "case", "mark", "cc", "conj", "punct", "cop",
            "aux", "xcomp", "ccomp", "advcl", "acl", "flat",
            "parataxis", "appos", "nummod", "vocative", "discourse",
            "fixed", "orphan", "dep", "dislocated", "csubj",
        ]
        for deprel in base_rels:
            token = make_token(deprel=deprel)
            result = normalize_deprel(token)
            assert result["deprel"] == deprel, f"{deprel} should pass through"

    def test_none_deprel_handled(self):
        """Tokens with None deprel don't crash."""
        token = make_token(deprel=None)
        result = normalize_deprel(token)
        assert result["deprel"] is None


# ===========================================================================
# MORPH FEATURE LIMITING (standardize.py)
# ===========================================================================

class TestLimitFeatures:
    """Tests for morphological feature limiting."""

    def test_core_features_preserved(self):
        """All 9 core features are preserved on a VERB token."""
        feats = {
            "Gender": "Masc", "Number": "Sing", "Case": "Nom",
            "VerbForm": "Fin", "Person": "3", "Tense": "Pres",
            "Mood": "Ind", "Voice": "Act", "Aspect": "Imp",
        }
        token = make_token(upos="VERB", feats=feats)
        result = limit_features(token)
        assert result["feats"] == feats

    def test_non_core_features_stripped(self):
        """Non-core features (InflClass, PronType, Degree, etc.) are stripped."""
        feats = {
            "Gender": "Masc", "Number": "Sing",
            "InflClass": "LatX", "PronType": "Dem", "Degree": "Pos",
            "NumType": "Card", "Polarity": "Neg",
        }
        token = make_token(feats=feats)
        result = limit_features(token)
        assert "Gender" in result["feats"]
        assert "Number" in result["feats"]
        assert "InflClass" not in result["feats"]
        assert "PronType" not in result["feats"]
        assert "Degree" not in result["feats"]

    def test_empty_feats_after_stripping(self):
        """If all features are non-core, feats becomes None."""
        feats = {"InflClass": "LatX", "PronType": "Dem"}
        token = make_token(feats=feats)
        result = limit_features(token)
        assert result["feats"] is None

    def test_none_feats_handled(self):
        """Tokens with None feats don't crash."""
        token = make_token(feats=None)
        result = limit_features(token)
        assert result["feats"] is None

    def test_aspect_is_core(self):
        """Aspect is explicitly in core features (for remorpher)."""
        assert "Aspect" in CORE_MORPH_FEATURES

    def test_aux_voice_stripped(self):
        """Voice is stripped from AUX tokens for cross-treebank consistency."""
        feats = {
            "Mood": "Ind", "Number": "Sing", "Person": "3",
            "Tense": "Pres", "VerbForm": "Fin", "Voice": "Act",
            "Aspect": "Imp",
        }
        token = make_token(upos="AUX", feats=feats)
        result = limit_features(token)
        assert "Voice" not in result["feats"]
        assert "Mood" in result["feats"]

    def test_verb_voice_preserved(self):
        """Voice is NOT stripped from VERB tokens."""
        feats = {
            "Mood": "Ind", "Number": "Sing", "Person": "3",
            "Tense": "Pres", "VerbForm": "Fin", "Voice": "Act",
            "Aspect": "Imp",
        }
        token = make_token(upos="VERB", feats=feats)
        result = limit_features(token)
        assert result["feats"]["Voice"] == "Act"

    def test_indeclinable_nihil_gets_gender_number(self):
        """nihil gets Gender=Neut, Number=Sing filled in."""
        feats = {"InflClass": "Ind", "PronType": "Neg"}
        token = make_token(lemma="nihil", upos="PRON", feats=feats)
        result = limit_features(token)
        assert result["feats"]["Gender"] == "Neut"
        assert result["feats"]["Number"] == "Sing"

    def test_indeclinable_nefas_gets_gender_number(self):
        """nefas gets Gender=Neut, Number=Sing filled in."""
        feats = {"Gender": "Neut", "InflClass": "Ind"}
        token = make_token(lemma="nefas", upos="NOUN", feats=feats)
        result = limit_features(token)
        assert result["feats"]["Gender"] == "Neut"
        assert result["feats"]["Number"] == "Sing"

    def test_indeclinable_gender_overrides_incorrect_annotation(self):
        """Indeclinable Gender is always forced — LASLA annotates fas/nefas as Fem (error)."""
        feats = {"Gender": "Fem", "Number": "Sing"}
        token = make_token(lemma="fas", upos="NOUN", feats=feats)
        result = limit_features(token)
        assert result["feats"]["Gender"] == "Neut"

    def test_indeclinable_number_not_overwritten(self):
        """Number on indeclinables is not overridden (only Gender is forced)."""
        feats = {"Gender": "Fem", "Number": "Plur"}
        token = make_token(lemma="nihil", upos="PRON", feats=feats)
        result = limit_features(token)
        assert result["feats"]["Gender"] == "Neut"
        assert result["feats"]["Number"] == "Plur"

    def test_indeclinable_satis_gets_features(self):
        """Indeclinable adjective satis gets Gender=Neut, Number=Sing."""
        feats = {"Degree": "Pos", "InflClass": "Ind"}
        token = make_token(lemma="satis", upos="ADJ", feats=feats)
        result = limit_features(token)
        assert result["feats"]["Gender"] == "Neut"
        assert result["feats"]["Number"] == "Sing"

    def test_indeclinable_empty_feats_gets_filled(self):
        """Indeclinable with None feats still gets Gender/Number."""
        token = make_token(lemma="fas", upos="NOUN", feats=None)
        result = limit_features(token)
        assert result["feats"]["Gender"] == "Neut"
        assert result["feats"]["Number"] == "Sing"

    def test_indeclinable_nihil_empty_feats_pron(self):
        """nihil as PRON with no feats gets Gender/Number filled."""
        token = make_token(lemma="nihil", upos="PRON", feats=None)
        result = limit_features(token)
        assert result["feats"]["Gender"] == "Neut"
        assert result["feats"]["Number"] == "Sing"

    def test_non_indeclinable_empty_feats_stays_none(self):
        """Non-indeclinable with None feats stays None."""
        token = make_token(lemma="rex", upos="NOUN", feats=None)
        result = limit_features(token)
        assert result["feats"] is None

    def test_personal_pronoun_gender_stripped_ego(self):
        """Gender stripped from ego (1st person, no grammatical gender)."""
        feats = {"Case": "Nom", "Gender": "Masc", "Number": "Sing", "Person": "1"}
        token = make_token(lemma="ego", upos="PRON", feats=feats)
        result = limit_features(token)
        assert "Gender" not in result["feats"]
        assert result["feats"]["Case"] == "Nom"

    def test_personal_pronoun_gender_stripped_tu(self):
        """Gender stripped from tu (2nd person, no grammatical gender)."""
        feats = {"Case": "Acc", "Gender": "Fem", "Number": "Sing", "Person": "2"}
        token = make_token(lemma="tu", upos="PRON", feats=feats)
        result = limit_features(token)
        assert "Gender" not in result["feats"]

    def test_personal_pronoun_gender_stripped_sui(self):
        """Gender stripped from sui (reflexive, no grammatical gender)."""
        feats = {"Case": "Dat", "Gender": "Masc", "Number": "Sing"}
        token = make_token(lemma="sui", upos="PRON", feats=feats)
        result = limit_features(token)
        assert "Gender" not in result["feats"]

    def test_third_person_pronoun_keeps_gender(self):
        """is (3rd person) retains Gender — it inflects for gender."""
        feats = {"Case": "Nom", "Gender": "Masc", "Number": "Sing"}
        token = make_token(lemma="is", upos="PRON", feats=feats)
        result = limit_features(token)
        assert result["feats"]["Gender"] == "Masc"


class TestPropnGenderFill:
    """Tests for PROPN Gender fill from curated lookup."""

    def test_curated_hit_fills_gender(self):
        """Known PROPN lemma gets Gender filled when missing."""
        feats = {"Case": "Nom", "Number": "Sing"}
        token = make_token(lemma="Ioseph", upos="PROPN", feats=feats)
        result = limit_features(token)
        assert result["feats"]["Gender"] == "Masc"

    def test_curated_miss_no_gender(self):
        """Unknown PROPN lemma stays without Gender."""
        feats = {"Case": "Nom", "Number": "Sing"}
        token = make_token(lemma="Zzyzx", upos="PROPN", feats=feats)
        result = limit_features(token)
        assert "Gender" not in result["feats"]

    def test_existing_gender_not_overwritten(self):
        """PROPN with existing Gender is not overwritten by curated lookup."""
        feats = {"Case": "Nom", "Gender": "Fem", "Number": "Sing"}
        token = make_token(lemma="Ierusalem", upos="PROPN", feats=feats)
        result = limit_features(token)
        assert result["feats"]["Gender"] == "Fem"  # kept, not replaced

    def test_curated_propn_no_feats_gets_gender(self):
        """PROPN with feats=None must still get Gender from curated lookup."""
        token = make_token(lemma="Ioseph", upos="PROPN", feats=None)
        result = limit_features(token)
        assert result["feats"] is not None
        assert result["feats"]["Gender"] == "Masc"

    def test_non_propn_not_filled(self):
        """NOUN with same lemma as curated PROPN doesn't get filled."""
        feats = {"Case": "Nom", "Number": "Sing"}
        token = make_token(lemma="Ioseph", upos="NOUN", feats=feats)
        result = limit_features(token)
        assert "Gender" not in result["feats"]


class TestAdvFeatureStrip:
    """ADV keeps only harmonized rich features (release 0.4); inflectional ones are stripped."""

    def test_adv_case_loc_stripped(self):
        """Case=Loc on locative adverb is stripped; the rich table adds PronType/AdvType."""
        token = make_token(form="hic", lemma="hic", upos="ADV",
                           feats={"Case": "Loc"})
        feats = limit_features(token)["feats"]
        assert "Case" not in feats
        assert feats.get("PronType") == "Dem" and feats.get("AdvType") == "Loc"

    def test_adv_verbform_stripped(self):
        """VerbForm on adverbialized participle is stripped."""
        token = make_token(form="inmediate", lemma="immediate", upos="ADV",
                           feats={"VerbForm": "Part"})
        result = limit_features(token)
        assert result["feats"] is None

    def test_adv_no_feats_unchanged(self):
        """ADV with no features stays None."""
        token = make_token(form="non", lemma="non", upos="ADV", feats=None)
        result = limit_features(token)
        assert result["feats"] is None


# ===========================================================================
# SYSTEMATIC HARMONIZATION (systematic.py)
# ===========================================================================

class TestIndefinitePronouns:
    """Tests for indefinite pronoun harmonization."""

    def test_nihil_adj_to_pron(self):
        token = make_token(lemma="nihil", upos="ADJ", xpos="adjective")
        result = harmonize_indefinite_pronouns(token, "PROIEL")
        assert result["upos"] == "PRON"
        assert result["xpos"] == "pronoun"

    def test_nihil_noun_to_pron(self):
        token = make_token(lemma="nihil", upos="NOUN", xpos="noun")
        result = harmonize_indefinite_pronouns(token, "Perseus")
        assert result["upos"] == "PRON"

    def test_nemo_adj_to_pron(self):
        token = make_token(lemma="nemo", upos="ADJ", xpos="adjective")
        result = harmonize_indefinite_pronouns(token, "PROIEL")
        assert result["upos"] == "PRON"

    def test_quisquis_det_to_pron(self):
        token = make_token(lemma="quisquis", upos="DET", xpos="determiner")
        result = harmonize_indefinite_pronouns(token, "CIRCSE")
        assert result["upos"] == "PRON"

    def test_nihil_pron_unchanged(self):
        """Already PRON stays PRON."""
        token = make_token(lemma="nihil", upos="PRON", xpos="pronoun")
        result = harmonize_indefinite_pronouns(token, "ITTB")
        assert result["upos"] == "PRON"


class TestAliquiContext:
    """Tests for aliquis/aliqui context-aware harmonization."""

    def test_aliquis_adj_to_pron(self):
        token = make_token(lemma="aliquis", upos="ADJ", xpos="adjective")
        result = harmonize_aliquis_context(token, "PROIEL")
        assert result["upos"] == "PRON"

    def test_aliquis_det_to_pron(self):
        token = make_token(lemma="aliquis", upos="DET", xpos="determiner")
        result = harmonize_aliquis_context(token, "CIRCSE")
        assert result["upos"] == "PRON"

    def test_aliqui_pron_to_det_in_llct(self):
        token = make_token(lemma="aliqui", upos="PRON", xpos="pronoun")
        result = harmonize_aliquis_context(token, "LLCT")
        assert result["upos"] == "DET"

    def test_aliqui_pron_unchanged_in_other_treebanks(self):
        token = make_token(lemma="aliqui", upos="PRON", xpos="pronoun")
        result = harmonize_aliquis_context(token, "ITTB")
        assert result["upos"] == "PRON"  # Only LLCT gets fixed


class TestPersonalPronouns:
    """Tests for personal pronoun harmonization."""

    def test_se_lemma_becomes_sui(self):
        token = make_token(lemma="se", upos="PRON", xpos="pronoun")
        result = harmonize_personal_pronouns(token, "UDante")
        assert result["lemma"] == "sui"

    def test_se_x_to_pron(self):
        token = make_token(lemma="se", upos="X", xpos="foreign")
        result = harmonize_personal_pronouns(token, "UDante")
        assert result["upos"] == "PRON"
        assert result["lemma"] == "sui"

    def test_ego_stays_pron(self):
        token = make_token(lemma="ego", upos="PRON", xpos="pronoun")
        result = harmonize_personal_pronouns(token, "ITTB")
        assert result["upos"] == "PRON"

    @pytest.mark.parametrize("lemma,expected_person", [
        ("ego", "1"), ("nos", "1"),
        ("tu", "2"), ("uos", "2"),
        ("sui", "3"),
    ])
    def test_person_filled_when_missing(self, lemma, expected_person):
        # Harrington's Perseus source omits Person on personal pronouns;
        # gold treebanks + LASLA mark it 100%. Fill when absent.
        token = make_token(lemma=lemma, upos="PRON", xpos="pronoun",
                           feats={"Case": "Nom", "Number": "Sing"})
        result = harmonize_personal_pronouns(token, "Harrington")
        assert result["feats"]["Person"] == expected_person

    def test_person_not_overwritten_when_present(self):
        # If the source already marks Person, keep it (don't clobber).
        token = make_token(lemma="sui", upos="PRON", xpos="pronoun",
                           feats={"Case": "Acc", "Number": "Plur", "Person": "3"})
        result = harmonize_personal_pronouns(token, "PROIEL")
        assert result["feats"]["Person"] == "3"

    def test_person_fill_handles_none_feats(self):
        token = make_token(lemma="ego", upos="PRON", xpos="pronoun", feats=None)
        result = harmonize_personal_pronouns(token, "Harrington")
        assert result["feats"]["Person"] == "1"

    def test_is_does_not_get_person_filled(self):
        # 'is' is 3rd-person anaphoric but LASLA convention leaves Person off;
        # the fill targets only ego/tu/sui/nos/uos, not is.
        token = make_token(lemma="is", upos="PRON", xpos="pronoun",
                           feats={"Case": "Nom", "Gender": "Masc", "Number": "Sing"})
        result = harmonize_personal_pronouns(token, "Harrington")
        assert "Person" not in (result["feats"] or {})


class TestSuusPossessive:
    """Possessive suus mis-tagged as reflexive sui/PRON -> suus/DET (LASLA)."""

    @pytest.mark.parametrize("form", ["suos", "suis", "suorum", "sua", "suam",
                                      "suae", "suas", "suum", "suo", "suarum"])
    def test_possessive_form_becomes_suus_det(self, form):
        token = make_token(form=form, lemma="sui", upos="PRON", xpos="pronoun",
                           feats={"Case": "Acc", "Gender": "Masc", "Number": "Plur"})
        result = norm_pronoun_lemmas(token)
        assert result["lemma"] == "suus"
        assert result["upos"] == "DET"
        assert result["xpos"] == "determiner"

    def test_gender_preserved_for_relemmatized_possessive(self):
        # suus/DET carries Gender in every gold treebank; relemmatising before
        # limit_features must keep it (lemma no longer genderless 'sui').
        token = make_token(form="suos", lemma="sui", upos="PRON",
                           feats={"Case": "Acc", "Gender": "Masc", "Number": "Plur"})
        result = norm_pronoun_lemmas(token)
        assert result["feats"]["Gender"] == "Masc"

    def test_no_person_added(self):
        token = make_token(form="suis", lemma="sui", upos="PRON",
                           feats={"Case": "Abl", "Number": "Plur"})
        result = norm_pronoun_lemmas(token)
        assert "Person" not in (result["feats"] or {})

    @pytest.mark.parametrize("form", ["se", "sese", "sibi", "secum", "semet"])
    def test_reflexive_forms_untouched(self, form):
        token = make_token(form=form, lemma="sui", upos="PRON", xpos="pronoun",
                           feats={"Case": "Acc"})
        result = norm_pronoun_lemmas(token)
        assert result["lemma"] == "sui"
        assert result["upos"] == "PRON"

    def test_genitive_sui_form_untouched(self):
        # form 'sui' in the GENITIVE is the reflexive pronoun (or ambiguous) —
        # leave it as the source tagged it.
        token = make_token(form="sui", lemma="sui", upos="PRON", xpos="pronoun",
                           feats={"Case": "Gen"})
        result = norm_pronoun_lemmas(token)
        assert result["lemma"] == "sui"
        assert result["upos"] == "PRON"

    def test_sui_form_no_case_untouched(self):
        # conservative: no Case -> cannot disambiguate, leave as PRON.
        token = make_token(form="sui", lemma="sui", upos="PRON", xpos="pronoun",
                           feats={"Number": "Sing"})
        result = norm_pronoun_lemmas(token)
        assert result["lemma"] == "sui"
        assert result["upos"] == "PRON"

    @pytest.mark.parametrize("case", ["Nom", "Acc", "Abl", "Dat"])
    def test_nongenitive_sui_form_is_possessive(self, case):
        # The reflexive pronoun is genitive-only (no Nom); a non-genitive 'sui'
        # (e.g. Nom pl 'his men') is the substantive possessive suus.
        token = make_token(form="sui", lemma="sui", upos="PRON", xpos="pronoun",
                           feats={"Case": case, "Number": "Plur"})
        result = norm_pronoun_lemmas(token)
        assert result["lemma"] == "suus"
        assert result["upos"] == "DET"

    def test_existing_suus_det_idempotent(self):
        token = make_token(form="suos", lemma="suus", upos="DET", xpos="determiner",
                           feats={"Case": "Acc", "Gender": "Masc", "Number": "Plur"})
        result = norm_pronoun_lemmas(token)
        assert result["lemma"] == "suus"
        assert result["upos"] == "DET"


class TestPredictableAspect:
    """Fill predictable Aspect on finite verbs that omit it (PROIEL gap)."""

    @pytest.mark.parametrize("tense,expected", [
        ("Pres", "Imp"),
        ("Fut", "Imp"),
        ("Pqp", "Perf"),
    ])
    def test_fills_missing_aspect(self, tense, expected):
        token = make_token(lemma="amo", upos="VERB", feats={
            "Mood": "Ind", "Tense": tense, "VerbForm": "Fin", "Voice": "Act"})
        result = fill_predictable_aspect(token)
        assert result["feats"]["Aspect"] == expected

    def test_past_left_alone(self):
        # Past imperf/perf is not predictable from Tense — do not guess.
        token = make_token(lemma="amo", upos="VERB", feats={
            "Mood": "Ind", "Tense": "Past", "VerbForm": "Fin", "Voice": "Act"})
        result = fill_predictable_aspect(token)
        assert "Aspect" not in result["feats"]

    def test_existing_aspect_not_overwritten(self):
        token = make_token(lemma="amo", upos="VERB", feats={
            "Mood": "Ind", "Tense": "Pres", "Aspect": "Inch", "VerbForm": "Fin"})
        result = fill_predictable_aspect(token)
        assert result["feats"]["Aspect"] == "Inch"

    def test_nonfinite_left_alone(self):
        # Participles/infinitives are handled at the converter; don't touch here.
        token = make_token(lemma="amo", upos="VERB", feats={
            "Tense": "Pres", "VerbForm": "Inf", "Voice": "Act"})
        result = fill_predictable_aspect(token)
        assert "Aspect" not in result["feats"]

    def test_none_feats_left_alone(self):
        token = make_token(lemma="rex", upos="NOUN", feats=None)
        result = fill_predictable_aspect(token)
        assert result["feats"] is None

    def test_finite_aux_filled(self):
        # esse finite forms missing Aspect also get filled.
        token = make_token(lemma="sum", upos="AUX", feats={
            "Mood": "Ind", "Tense": "Fut", "VerbForm": "Fin"})
        result = fill_predictable_aspect(token)
        assert result["feats"]["Aspect"] == "Imp"


class TestDiscourseParticles:
    """Tests for discourse particle harmonization."""

    def test_autem_cconj_to_part(self):
        token = make_token(lemma="autem", upos="CCONJ", xpos="conjunction", deprel="cc")
        result = harmonize_discourse_particles(token, "PROIEL")
        assert result["upos"] == "PART"
        assert result["xpos"] == "particle"
        assert result["deprel"] == "discourse"

    def test_autem_adv_to_part(self):
        token = make_token(lemma="autem", upos="ADV", xpos="adverb")
        result = harmonize_discourse_particles(token, "LLCT")
        assert result["upos"] == "PART"

    def test_enim_cconj_to_part(self):
        token = make_token(lemma="enim", upos="CCONJ", xpos="conjunction")
        result = harmonize_discourse_particles(token, "PROIEL")
        assert result["upos"] == "PART"

    def test_etiam_adv_stays_adv(self):
        """etiam is genuinely adverbial (97.9% advmod in data) — NOT a particle."""
        token = make_token(lemma="etiam", upos="ADV", xpos="adverb")
        result = harmonize_discourse_particles(token, "ITTB")
        assert result["upos"] == "ADV"  # Should NOT change

    def test_tamen_adv_stays_adv(self):
        """tamen is genuinely adverbial (92.5% advmod in data) — NOT a particle."""
        token = make_token(lemma="tamen", upos="ADV", xpos="adverb")
        result = harmonize_discourse_particles(token, "UDante")
        assert result["upos"] == "ADV"  # Should NOT change

    def test_vero_adv_becomes_part(self):
        """uero is 98.4% discourse in data — genuine particle."""
        token = make_token(lemma="uero", upos="ADV", xpos="adverb")
        result = harmonize_discourse_particles(token, "PROIEL")
        assert result["upos"] == "PART"


class TestTotalityDeterminers:
    """Tests for totality determiner harmonization."""

    def test_uniuersus_adj_to_det(self):
        token = make_token(lemma="uniuersus", upos="ADJ")
        result = harmonize_totality_determiners(token, "CIRCSE")
        assert result["upos"] == "DET"

    def test_ambo_noun_to_det(self):
        token = make_token(lemma="ambo", upos="NOUN")
        result = harmonize_totality_determiners(token, "ITTB")
        assert result["upos"] == "DET"

    def test_omnis_det_unchanged(self):
        token = make_token(lemma="omnis", upos="DET")
        result = harmonize_totality_determiners(token, "UDante")
        assert result["upos"] == "DET"


class TestDemonstratives:
    """Tests for demonstrative harmonization."""

    def test_is_adj_to_pron(self):
        token = make_token(lemma="is", upos="ADJ")
        result = harmonize_demonstratives(token, "PROIEL")
        assert result["upos"] == "PRON"

    def test_is_pron_unchanged(self):
        token = make_token(lemma="is", upos="PRON")
        result = harmonize_demonstratives(token, "ITTB")
        assert result["upos"] == "PRON"


class TestIriAux:
    """Tests for iri auxiliary harmonization."""

    def test_iri_aux_pass_becomes_aux(self):
        token = make_token(form="iri", lemma="eo", upos="VERB", deprel="aux:pass")
        result = harmonize_iri_aux(token, "PROIEL")
        assert result["upos"] == "AUX"

    def test_iri_xcomp_becomes_verb(self):
        token = make_token(form="iri", lemma="eo", upos="AUX", deprel="xcomp")
        result = harmonize_iri_aux(token, "ITTB")
        assert result["upos"] == "VERB"

    def test_non_iri_form_of_eo_unchanged(self):
        token = make_token(form="it", lemma="eo", upos="VERB", deprel="root")
        result = harmonize_iri_aux(token, "PROIEL")
        assert result["upos"] == "VERB"


# ===========================================================================
# BASIC STANDARDIZATION (standardize.py)
# ===========================================================================

class TestBasicStandardization:
    """Tests for core standardize.py functions."""

    def test_num_gets_number_xpos(self):
        token = make_token(upos="NUM", xpos="numeral")
        result = update_numbers(token)
        assert result["xpos"] == "number"

    def test_verb_gets_verb_xpos(self):
        token = make_token(upos="VERB", xpos="participle")
        result = update_participles(token)
        assert result["xpos"] == "verb"

    def test_sum_lemma_becomes_aux(self):
        token = make_token(lemma="sum", upos="VERB")
        result = update_sum(token)
        assert result["upos"] == "AUX"
        assert result["xpos"] == "verb"

    def test_non_particle_becomes_part(self):
        token = make_token(lemma="non", upos="ADV")
        result = update_part(token)
        assert result["upos"] == "PART"
        assert result["xpos"] == "particle"

    def test_nec_lemma_becomes_neque(self):
        token = make_token(form="nec", lemma="nec")
        result = norm_nec(token)
        assert result["lemma"] == "neque"

    def test_ac_lemma_becomes_atque(self):
        token = make_token(form="ac", lemma="ac")
        result = norm_ac(token)
        assert result["lemma"] == "atque"

    def test_ac_does_not_touch_other_lemmas(self):
        token = make_token(form="ac", lemma="atque")
        result = norm_ac(token)
        assert result["lemma"] == "atque"

    def test_au_lemma_becomes_aut(self):
        token = make_token(form="au", lemma="au", upos="CCONJ")
        result = norm_au(token)
        assert result["lemma"] == "aut"

    def test_au_does_not_touch_non_cconj(self):
        token = make_token(form="au", lemma="au", upos="INTERJ")
        result = norm_au(token)
        assert result["lemma"] == "au"

    def test_seu_lemma_becomes_siue(self):
        token = make_token(form="seu", lemma="seu")
        result = norm_seu_neu(token)
        assert result["lemma"] == "siue"

    def test_neu_lemma_becomes_neue(self):
        token = make_token(form="neu", lemma="neu")
        result = norm_seu_neu(token)
        assert result["lemma"] == "neue"

    def test_short_adp_a_becomes_ab(self):
        token = make_token(form="a", lemma="a", upos="ADP")
        result = norm_short_adp(token)
        assert result["lemma"] == "ab"

    def test_short_adp_e_becomes_ex(self):
        token = make_token(form="e", lemma="e", upos="ADP")
        result = norm_short_adp(token)
        assert result["lemma"] == "ex"

    def test_short_adp_a_does_not_touch_interj(self):
        token = make_token(form="a", lemma="a", upos="INTERJ")
        result = norm_short_adp(token)
        assert result["lemma"] == "a"

    def test_short_adp_e_does_not_touch_cconj(self):
        token = make_token(form="e", lemma="e", upos="CCONJ")
        result = norm_short_adp(token)
        assert result["lemma"] == "e"

    def test_nos_lemma_fixed_from_ego(self):
        token = make_token(form="nos", lemma="ego", upos="PRON")
        result = norm_pronoun_lemmas(token)
        assert result["lemma"] == "nos"

    def test_nobis_lemma_fixed_from_ego(self):
        token = make_token(form="nobis", lemma="ego", upos="PRON")
        result = norm_pronoun_lemmas(token)
        assert result["lemma"] == "nos"

    def test_uos_lemma_fixed_from_tu(self):
        token = make_token(form="uos", lemma="tu", upos="PRON")
        result = norm_pronoun_lemmas(token)
        assert result["lemma"] == "uos"

    def test_uobis_lemma_fixed_from_tu(self):
        token = make_token(form="uobis", lemma="tu", upos="PRON")
        result = norm_pronoun_lemmas(token)
        assert result["lemma"] == "uos"

    def test_se_lemma_renamed_to_sui(self):
        """norm_pronoun_lemmas() must rename se→sui so limit_features() strips Gender correctly."""
        token = make_token(form="se", lemma="se", upos="PRON")
        result = norm_pronoun_lemmas(token)
        assert result["lemma"] == "sui"

    def test_sibi_with_lemma_se_renamed_to_sui(self):
        """Dative sibi (lemma=se) must also map to sui."""
        token = make_token(form="sibi", lemma="se", upos="PRON")
        result = norm_pronoun_lemmas(token)
        assert result["lemma"] == "sui"

    def test_ego_singular_not_changed(self):
        """ego/me/mihi with lemma 'ego' should NOT be changed."""
        token = make_token(form="me", lemma="ego", upos="PRON")
        result = norm_pronoun_lemmas(token)
        assert result["lemma"] == "ego"

    def test_tu_singular_not_changed(self):
        """tu/te/tibi with lemma 'tu' should NOT be changed."""
        token = make_token(form="te", lemma="tu", upos="PRON")
        result = norm_pronoun_lemmas(token)
        assert result["lemma"] == "tu"

    def test_nos_capitalized_form_fixed(self):
        """Sentence-initial 'Nos' should still be fixed."""
        token = make_token(form="Nos", lemma="ego", upos="PRON")
        result = norm_pronoun_lemmas(token)
        assert result["lemma"] == "nos"

    def test_greek_detected_as_foreign(self):
        token = make_token(form="λόγος", lemma="λόγος")
        result = norm_greek(token)
        assert result["upos"] == "X"
        assert result["xpos"] == "foreign"
        assert result["lemma"] == "greek.expression"

    def test_punct_normalized(self):
        token = make_token(upos="PUNCT", xpos="unknown")
        result = update_punct(token)
        assert result["xpos"] == "punc"

    @pytest.mark.parametrize("form,bad_lemma", [
        (",", "punc"),
        (",", "comma"),
        (".", "punc"),
        (".", "period"),
        (";", "semicolon"),
        (":", "colon"),
        ("?", "question"),
        ("?", "."),
        ("!", "punc"),
    ])
    def test_punct_lemma_normalized_to_form(self, form, bad_lemma):
        token = make_token(form=form, lemma=bad_lemma, upos="PUNCT", xpos="punc")
        result = update_punct(token)
        assert result["lemma"] == form

    def test_proper_noun_capitalized(self):
        token = make_token(form="roma", lemma="Roma", upos="PROPN", xpos="proper_noun")
        result = get_proper_noun(token)
        assert result["form"] == "Roma"
        assert result["lemma"] == "Roma"


# ===========================================================================
# INTEGRATION TEST
# ===========================================================================

class TestIntegration:
    """Test full pipeline application."""

    def test_apply_all_standardization_runs_without_error(self):
        token = make_token(
            form="autem", lemma="autem", upos="CCONJ",
            xpos="conjunction", deprel="cc",
            feats={"PronType": "Ind", "Number": "Sing"},
        )
        result = apply_all_standardization(token, treebank="PROIEL")
        # autem should become PART
        assert result["upos"] == "PART"
        # PronType should be stripped, Number preserved
        assert result["feats"] == {"Number": "Sing"}

    def test_se_pron_gender_stripped_in_full_pipeline(self):
        """Tokens with lemma=se must not retain Gender after full standardization (ordering bug)."""
        feats = {"Case": "Gen", "Gender": "Masc", "Number": "Sing"}
        token = make_token(form="sui", lemma="se", upos="PRON", feats=feats)
        result = apply_all_standardization(token, treebank="PROIEL")
        assert result["lemma"] == "sui"
        assert "Gender" not in (result["feats"] or {})

    def test_obl_arg_passes_through_full_pipeline(self):
        """obl:arg passes through apply_all_standardization (not collapsed)."""
        token = make_token(
            form="Romam", lemma="Roma", upos="NOUN",
            deprel="obl:arg",
        )
        result = apply_all_standardization(token, treebank="PROIEL")
        assert result["deprel"] == "obl:arg"

    def test_multiword_token_skipped_by_systematic(self):
        """Multiword tokens (id=(1,2)) should be skipped."""
        token = make_token(form="corporique")
        token["id"] = (1, 2)
        result = apply_all_systematic_harmonization(token, "ITTB")
        # Should pass through unchanged
        assert result["form"] == "corporique"


# ===========================================================================
# NEW HARMONIZATION: neque UPOS (v3.9.0 dep-harmonization)
# ===========================================================================

class TestNequeHarmonization:
    """Tests for neque UPOS harmonization.

    Data: PROIEL neque is 100% ADV (68 tokens, 0 CCONJ).
    All other treebanks: CCONJ dominant. ITTB has 327 ADV / 1059 CCONJ.
    Decision: Fix PROIEL ADV→CCONJ only (clear outlier, no CCONJ at all).
    """

    def test_neque_proiel_adv_to_cconj(self):
        """PROIEL neque ADV → CCONJ (68 tokens, 0 CCONJ in PROIEL)."""
        token = make_token(lemma="neque", upos="ADV", xpos="adverb")
        result = harmonize_neque(token, "PROIEL")
        assert result["upos"] == "CCONJ"

    def test_neque_ittb_adv_unchanged(self):
        """ITTB neque ADV stays ADV (327 tokens, legitimate variation)."""
        token = make_token(lemma="neque", upos="ADV", xpos="adverb")
        result = harmonize_neque(token, "ITTB")
        assert result["upos"] == "ADV"

    def test_neque_cconj_unchanged(self):
        """neque already CCONJ stays CCONJ."""
        token = make_token(lemma="neque", upos="CCONJ", xpos="conjunction")
        result = harmonize_neque(token, "CIRCSE")
        assert result["upos"] == "CCONJ"

    def test_neque_non_proiel_adv_unchanged(self):
        """Non-PROIEL treebanks with ADV neque are untouched."""
        for tb in ["CIRCSE", "Perseus", "UDante", "LLCT"]:
            token = make_token(lemma="neque", upos="ADV", xpos="adverb")
            result = harmonize_neque(token, tb)
            assert result["upos"] == "ADV", f"{tb} neque ADV should stay ADV"


# ===========================================================================
# NEW HARMONIZATION: habeo AUX restriction (v3.9.0 dep-harmonization)
# ===========================================================================

class TestHabeoRestriction:
    """Tests for habeo AUX→VERB restriction.

    Data: Only LLCT tags habeo as AUX (14 tokens out of 1008).
    All other treebanks: 0 AUX, all VERB.
    UD Latin docs: only 'sum' is primary auxiliary.
    Decision: LLCT habeo AUX→VERB.
    """

    def test_habeo_aux_to_verb(self):
        """habeo AUX → VERB (only sum should be AUX per UD Latin)."""
        token = make_token(lemma="habeo", upos="AUX", xpos="verb")
        result = harmonize_aux_restriction(token, "LLCT")
        assert result["upos"] == "VERB"

    def test_habeo_verb_unchanged(self):
        """habeo already VERB stays VERB."""
        token = make_token(lemma="habeo", upos="VERB", xpos="verb")
        result = harmonize_aux_restriction(token, "ITTB")
        assert result["upos"] == "VERB"

    def test_sum_aux_unchanged(self):
        """Auxiliary sum (deprel=aux) is correct and should NOT be changed.

        (Previously this passed a deprel-less token, which defaulted to
        deprel=root — i.e. it asserted the AUX-as-root anomaly was fine.
        Fixed to test a genuine auxiliary use.)
        """
        token = make_token(lemma="sum", upos="AUX", xpos="verb", deprel="aux")
        result = harmonize_aux_restriction(token, "ITTB")
        assert result["upos"] == "AUX"

    def test_non_sum_aux_to_verb(self):
        """Any non-sum AUX should become VERB."""
        token = make_token(lemma="facio", upos="AUX", xpos="verb")
        result = harmonize_aux_restriction(token, "ITTB")
        assert result["upos"] == "VERB"

    # --- sum is AUX whatever its deprel (LatinCy policy, release 0.4) ---
    # The former clause-heading -> VERB rule tracked each source's cop-vs-head
    # convention (perseus 0.3% ... harrington 32.7% clause-heading), not usage,
    # and could not apply to LASLA (no trees). sum is now AUX everywhere.

    @pytest.mark.parametrize("deprel", ["root", "conj", "advcl", "ccomp", "acl:relcl", "xcomp"])
    def test_clause_heading_sum_stays_aux(self, deprel):
        """Existential/predicative sum heading its clause stays AUX."""
        token = make_token(lemma="sum", upos="AUX", xpos="verb", deprel=deprel)
        assert harmonize_aux_restriction(token, "harrington")["upos"] == "AUX"

    def test_sum_cop_stays_aux(self):
        """Copular sum (deprel=cop) is a genuine AUX — must NOT change."""
        token = make_token(lemma="sum", upos="AUX", xpos="verb", deprel="cop")
        result = harmonize_aux_restriction(token, "ITTB")
        assert result["upos"] == "AUX"

    def test_sum_aux_pass_stays_aux(self):
        """Passive-auxiliary sum (deprel=aux:pass) is a genuine AUX — must NOT change."""
        token = make_token(lemma="sum", upos="AUX", xpos="verb", deprel="aux:pass")
        result = harmonize_aux_restriction(token, "ITTB")
        assert result["upos"] == "AUX"

    def test_sum_aux_null_dep_unchanged(self):
        """sum AUX with deprel '_' (no syntax, e.g. LASLA morph-only) stays AUX.

        Without a dependency relation we cannot tell copular from existential,
        so the rule must NOT blanket-convert to VERB. LASLA has ~50k sum-AUX
        tokens all with deprel '_'; converting them would corrupt the corpus.
        """
        token = make_token(lemma="sum", upos="AUX", xpos="verb", deprel="_")
        assert harmonize_aux_restriction(token, "LASLA")["upos"] == "AUX"
        token_empty = make_token(lemma="sum", upos="AUX", xpos="verb", deprel="")
        assert harmonize_aux_restriction(token_empty, "LASLA")["upos"] == "AUX"


# ===========================================================================
# PUNCT REATTACHMENT (postprocess.py)
# ===========================================================================

def make_sentence(tokens_data):
    """Helper to create a conllu.TokenList from a list of token dicts."""
    tokens = [conllu.Token(t) for t in tokens_data]
    return conllu.TokenList(tokens)


class TestReattachRootPunct:
    """Tests for reattaching head=0 punct to the sentence root word."""

    def test_proiel_style_punct_reattached(self):
        """PROIEL: period at head=0, deprel=punct → reattach to root word."""
        sentence = make_sentence([
            {"id": 1, "form": "beati", "lemma": "beatus", "upos": "ADJ",
             "xpos": "adj", "feats": None, "head": 0, "deprel": "root",
             "deps": None, "misc": None},
            {"id": 2, "form": "mites", "lemma": "mitis", "upos": "ADJ",
             "xpos": "adj", "feats": None, "head": 1, "deprel": "nsubj",
             "deps": None, "misc": None},
            {"id": 3, "form": ".", "lemma": ".", "upos": "PUNCT",
             "xpos": "punc", "feats": None, "head": 0, "deprel": "punct",
             "deps": None, "misc": None},
        ])
        result = reattach_root_punct(sentence)
        assert result[2]["head"] == 1  # reattached to "beati" (the root word)
        assert result[2]["deprel"] == "punct"  # deprel unchanged

    def test_ittb_style_punct_unchanged(self):
        """ITTB: period already attached to root word → no change."""
        sentence = make_sentence([
            {"id": 1, "form": "quod", "lemma": "qui", "upos": "PRON",
             "xpos": "pron", "feats": None, "head": 0, "deprel": "root",
             "deps": None, "misc": None},
            {"id": 2, "form": ".", "lemma": ".", "upos": "PUNCT",
             "xpos": "punc", "feats": None, "head": 1, "deprel": "punct",
             "deps": None, "misc": None},
        ])
        result = reattach_root_punct(sentence)
        assert result[1]["head"] == 1  # already correct, unchanged

    def test_multiple_punct_all_reattached(self):
        """Multiple punct tokens at head=0 all get reattached."""
        sentence = make_sentence([
            {"id": 1, "form": "ueritatem", "lemma": "ueritas", "upos": "NOUN",
             "xpos": "noun", "feats": None, "head": 2, "deprel": "obj",
             "deps": None, "misc": None},
            {"id": 2, "form": "meditabitur", "lemma": "meditor", "upos": "VERB",
             "xpos": "verb", "feats": None, "head": 0, "deprel": "root",
             "deps": None, "misc": None},
            {"id": 3, "form": ",", "lemma": ",", "upos": "PUNCT",
             "xpos": "punc", "feats": None, "head": 0, "deprel": "punct",
             "deps": None, "misc": None},
            {"id": 4, "form": ".", "lemma": ".", "upos": "PUNCT",
             "xpos": "punc", "feats": None, "head": 0, "deprel": "punct",
             "deps": None, "misc": None},
        ])
        result = reattach_root_punct(sentence)
        assert result[2]["head"] == 2  # comma → "meditabitur"
        assert result[3]["head"] == 2  # period → "meditabitur"

    def test_root_token_not_reattached(self):
        """The actual root word (head=0, deprel=root) is NOT touched."""
        sentence = make_sentence([
            {"id": 1, "form": "beati", "lemma": "beatus", "upos": "ADJ",
             "xpos": "adj", "feats": None, "head": 0, "deprel": "root",
             "deps": None, "misc": None},
            {"id": 2, "form": ".", "lemma": ".", "upos": "PUNCT",
             "xpos": "punc", "feats": None, "head": 0, "deprel": "punct",
             "deps": None, "misc": None},
        ])
        result = reattach_root_punct(sentence)
        assert result[0]["head"] == 0  # root word stays at head=0
        assert result[0]["deprel"] == "root"

    def test_no_root_word_no_change(self):
        """If no root word found, sentence passes through unchanged."""
        sentence = make_sentence([
            {"id": 1, "form": ".", "lemma": ".", "upos": "PUNCT",
             "xpos": "punc", "feats": None, "head": 0, "deprel": "punct",
             "deps": None, "misc": None},
        ])
        result = reattach_root_punct(sentence)
        assert result[0]["head"] == 0  # can't fix without a root word

    def test_empty_sentence(self):
        """Empty sentence doesn't crash."""
        sentence = conllu.TokenList([])
        result = reattach_root_punct(sentence)
        assert len(result) == 0


# ===========================================================================
# ADD END PUNCTUATION (postprocess.py)
# ===========================================================================

class TestAddEndPunctuation:
    """Tests for adding final punctuation to sentences."""

    def test_adds_period_to_sentence_without_punct(self):
        """Sentence ending with a content word gets a period appended."""
        sentence = make_sentence([
            {"id": 1, "form": "beati", "lemma": "beatus", "upos": "ADJ",
             "xpos": "adj", "feats": None, "head": 0, "deprel": "root",
             "deps": None, "misc": None},
            {"id": 2, "form": "mites", "lemma": "mitis", "upos": "ADJ",
             "xpos": "adj", "feats": None, "head": 1, "deprel": "nsubj",
             "deps": None, "misc": None},
        ])
        result, added = add_end_punctuation(sentence)
        assert added is True
        assert len(result) == 3
        punct = result[2]
        assert punct["id"] == 3
        assert punct["form"] == "."
        assert punct["upos"] == "PUNCT"
        assert punct["xpos"] == "punc"
        assert punct["deprel"] == "punct"

    def test_attaches_to_root_word(self):
        """New punct token HEAD points to the root word, not 0."""
        sentence = make_sentence([
            {"id": 1, "form": "mites", "lemma": "mitis", "upos": "ADJ",
             "xpos": "adj", "feats": None, "head": 2, "deprel": "nsubj",
             "deps": None, "misc": None},
            {"id": 2, "form": "beati", "lemma": "beatus", "upos": "ADJ",
             "xpos": "adj", "feats": None, "head": 0, "deprel": "root",
             "deps": None, "misc": None},
        ])
        result, added = add_end_punctuation(sentence)
        assert added is True
        assert result[2]["head"] == 2  # root word is token 2

    def test_no_change_if_ends_with_period(self):
        """Sentence already ending with period is unchanged."""
        sentence = make_sentence([
            {"id": 1, "form": "beati", "lemma": "beatus", "upos": "ADJ",
             "xpos": "adj", "feats": None, "head": 0, "deprel": "root",
             "deps": None, "misc": None},
            {"id": 2, "form": ".", "lemma": ".", "upos": "PUNCT",
             "xpos": "punc", "feats": None, "head": 1, "deprel": "punct",
             "deps": None, "misc": None},
        ])
        result, added = add_end_punctuation(sentence)
        assert added is False
        assert len(result) == 2

    def test_no_change_if_ends_with_question_mark(self):
        """Sentence ending with ? is unchanged."""
        sentence = make_sentence([
            {"id": 1, "form": "quid", "lemma": "quis", "upos": "PRON",
             "xpos": "pron", "feats": None, "head": 0, "deprel": "root",
             "deps": None, "misc": None},
            {"id": 2, "form": "?", "lemma": "?", "upos": "PUNCT",
             "xpos": "punc", "feats": None, "head": 1, "deprel": "punct",
             "deps": None, "misc": None},
        ])
        result, added = add_end_punctuation(sentence)
        assert added is False

    def test_no_change_if_ends_with_abbreviation_period(self):
        """Sentence ending in an abbreviation form (e.g. 'Quint.') is unchanged.

        The form already ends in a terminal period, so appending another '.'
        would yield a doubled period ('Quint.' '.') that the senter then splits.
        Regression: PROIEL date abbreviations (Kal./Non./Quint.) and Greek
        quotations gained +4 doubled periods (raw=0 -> processed=4).
        """
        sentence = make_sentence([
            {"id": 1, "form": "Non.", "lemma": "Nonae", "upos": "NOUN",
             "xpos": "noun", "feats": None, "head": 0, "deprel": "root",
             "deps": None, "misc": None},
            {"id": 2, "form": "Quint.", "lemma": "Quintilis", "upos": "ADJ",
             "xpos": "adj", "feats": None, "head": 1, "deprel": "amod",
             "deps": None, "misc": None},
        ])
        result, added = add_end_punctuation(sentence)
        assert added is False
        assert len(result) == 2

    def test_mwt_id_calculation(self):
        """With MWT range tokens, new ID is max(integer IDs) + 1, not len(sentence) + 1."""
        # Simulate: token 1, MWT range (2,3), token 2, token 3 = 4 items in list
        # but max integer ID is 3, so new punct should be ID 4
        sentence = conllu.TokenList([
            conllu.Token({"id": 1, "form": "demit", "lemma": "demitto", "upos": "VERB",
             "xpos": "verb", "feats": None, "head": 0, "deprel": "root",
             "deps": None, "misc": None}),
            conllu.Token({"id": (2, "-", 3), "form": "demitque", "lemma": "_", "upos": "_",
             "xpos": "_", "feats": None, "head": None, "deprel": None,
             "deps": None, "misc": None}),
            conllu.Token({"id": 2, "form": "demit", "lemma": "demitto", "upos": "VERB",
             "xpos": "verb", "feats": None, "head": 0, "deprel": "root",
             "deps": None, "misc": None}),
            conllu.Token({"id": 3, "form": "que", "lemma": "que", "upos": "CCONJ",
             "xpos": "conjunction", "feats": None, "head": 2, "deprel": "cc",
             "deps": None, "misc": None}),
        ])
        result, added = add_end_punctuation(sentence)
        assert added is True
        punct = result[-1]
        assert punct["id"] == 4  # max int ID (3) + 1, not len(5) + 1

    def test_empty_sentence(self):
        """Empty sentence returns unchanged."""
        sentence = conllu.TokenList([])
        result, added = add_end_punctuation(sentence)
        assert added is False
        assert len(result) == 0

    def test_fallback_head_zero_when_no_root(self):
        """If no root token found, punct attaches to head=0."""
        sentence = make_sentence([
            {"id": 1, "form": "beati", "lemma": "beatus", "upos": "ADJ",
             "xpos": "adj", "feats": None, "head": 2, "deprel": "amod",
             "deps": None, "misc": None},
            {"id": 2, "form": "mites", "lemma": "mitis", "upos": "ADJ",
             "xpos": "adj", "feats": None, "head": 1, "deprel": "nsubj",
             "deps": None, "misc": None},
        ])
        result, added = add_end_punctuation(sentence)
        assert added is True
        assert result[2]["head"] == 0  # fallback


# ===========================================================================
# ADD END PUNCTUATION (conllup.py — dict-based, used by the LASLA processor)
# ===========================================================================

class TestConllupAddEndPunctuation:
    """conllup (dict-based) add_end_punctuation: the LASLA-processor variant."""

    def _sent(self, *forms_upos):
        return {"tokens": [
            {"id": str(i + 1), "form": f, "lemma": f, "upos": u, "xpos": "_",
             "feats": None, "head": None, "deprel": None, "deps": None,
             "misc": None, "_is_mwt": False}
            for i, (f, u) in enumerate(forms_upos)]}

    def test_adds_period_to_unpunctuated_sentence(self):
        """Plain content-final sentence gets a terminal '.' (senter signal)."""
        sent = self._sent(("beati", "ADJ"), ("mites", "ADJ"))
        added = add_end_punctuation_conllup(sent)
        assert added is True
        assert sent["tokens"][-1]["form"] == "."
        assert sent["tokens"][-1]["upos"] == "PUNCT"

    def test_no_double_after_abbreviation(self):
        """Sentence ending in an abbreviation form (e.g. 'coss.') is unchanged.

        LASLA encodes abbreviations as forms carrying their own dot ('coss.',
        'Febr.', 'p.'). The form already supplies the terminal mark; appending
        another '.' doubles it (24 train + 1 test occurrences before the fix).
        """
        sent = self._sent(("a", "ADP"), ("duobus", "NUM"), ("coss.", "NOUN"))
        added = add_end_punctuation_conllup(sent)
        assert added is False
        assert len(sent["tokens"]) == 3


# ===========================================================================
# PIPELINE INTEGRATION: SENTENCE STRUCTURE FIRST
# ===========================================================================

class TestSentenceStructureOrder:
    """Verify that sentence structure ops run before token normalization."""

    def test_punct_added_before_token_processing(self):
        """End punctuation should exist before tokens are processed.

        This is a structural test: we verify that processing a sentence
        without final punct results in output WITH final punct, and
        that the punct token has LatinCy-standard tags.
        """
        # A raw CIRCSE-like sentence: no final punct, has root
        sentence = make_sentence([
            {"id": 1, "form": "terram", "lemma": "terra", "upos": "NOUN",
             "xpos": "A1", "feats": None, "head": 2, "deprel": "obj",
             "deps": None, "misc": None},
            {"id": 2, "form": "possident", "lemma": "possideo", "upos": "VERB",
             "xpos": "B3", "feats": None, "head": 0, "deprel": "root",
             "deps": None, "misc": None},
        ])
        # Step 1: add punct
        result, added = add_end_punctuation(sentence)
        assert added is True
        # Step 2: reattach (should be no-op since we attached to root directly)
        result = reattach_root_punct(result)
        assert len(result) == 3
        assert result[2]["form"] == "."
        assert result[2]["head"] == 2  # attached to root word "possident"


# ===========================================================================
# UD-validator format conformance (text rebuild, feats order, NFC)
# ===========================================================================

def test_rebuild_text_uses_mwt_surface_and_spaceafter():
    from harmonize.pipeline import rebuild_text
    sent = conllu.parse(
        "1-2\tnec\t_\t_\t_\t_\t_\t_\t_\t_\n"
        "1\tne\tne\tPART\t_\t_\t3\tadvmod\t_\t_\n"
        "2\tc\tque\tCCONJ\t_\t_\t3\tcc\t_\t_\n"
        "3\tuenit\tuenio\tVERB\t_\t_\t0\troot\t_\tSpaceAfter=No\n"
        "4\t.\t.\tPUNCT\t_\t_\t3\tpunct\t_\t_\n\n")[0]
    assert rebuild_text(list(sent)) == "nec uenit."


def test_sort_feats_case_insensitive():
    from harmonize.pipeline import sort_feats
    sent = conllu.parse("1\tnon\tnon\tPART\t_\tPolarity=Neg|Gender=Neut\t0\troot\t_\t_\n\n")[0]
    sort_feats(sent)
    assert list(sent[0]["feats"]) == ["Gender", "Polarity"]


def test_latin_norm_nfc():
    from harmonize.normalize import latin_norm
    decomposed = "é"  # e + combining acute
    assert latin_norm(decomposed) == "é"
