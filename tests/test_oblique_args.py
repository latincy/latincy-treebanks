#!/usr/bin/env python3
"""Tests for scripts/harmonize/oblique_args.py.

Run with: python3 -m pytest tests/test_oblique_args.py -v
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import conllu
from harmonize.oblique_args import reinstate_oblique_args, _head_is_passive


def make_token(id, form, lemma, upos="NOUN", deprel="obl", head=1, feats=None):
    return conllu.Token({
        "id": id, "form": form, "lemma": lemma, "upos": upos,
        "xpos": "noun", "feats": feats, "head": head,
        "deprel": deprel, "deps": None, "misc": None,
    })


def make_verb(id, lemma, upos="VERB", head=0, deprel="root", feats=None):
    return conllu.Token({
        "id": id, "form": lemma, "lemma": lemma, "upos": upos,
        "xpos": "verb", "feats": feats, "head": head,
        "deprel": deprel, "deps": None, "misc": None,
    })


def make_adp(id, lemma, head, deprel="case"):
    return conllu.Token({
        "id": id, "form": lemma, "lemma": lemma, "upos": "ADP",
        "xpos": "preposition", "feats": None, "head": head,
        "deprel": deprel, "deps": None, "misc": None,
    })


# ===========================================================================
# obl:arg ASSIGNMENT — LEXICON HITS
# ===========================================================================

class TestOblArgAssignment:
    """Governed obliques of lexicon verbs become obl:arg."""

    def test_dat_verb_bare_dative_becomes_obl_arg(self):
        """utor-class dative: obl with Dat under lexicon verb → obl:arg."""
        # noceo takes Dat: nocet legibus → legibus is obl:arg
        verb = make_verb(1, "noceo")
        noun = make_token(2, "legibus", "lex", feats={"Case": "Dat"}, head=1)
        tokens = [verb, noun]
        reinstate_oblique_args(tokens)
        assert noun["deprel"] == "obl:arg"

    def test_abl_verb_bare_ablative_becomes_obl_arg(self):
        """utor takes Abl: utitur re → re is obl:arg."""
        verb = make_verb(1, "utor")
        noun = make_token(2, "re", "res", feats={"Case": "Abl"}, head=1)
        tokens = [verb, noun]
        reinstate_oblique_args(tokens)
        assert noun["deprel"] == "obl:arg"

    def test_already_obl_arg_source_kept_for_lexicon_verb(self):
        """obl:arg from a well-annotated treebank is kept under lexicon verb."""
        verb = make_verb(1, "pareo")
        noun = make_token(2, "legibus", "lex", deprel="obl:arg",
                          feats={"Case": "Dat"}, head=1)
        tokens = [verb, noun]
        reinstate_oblique_args(tokens)
        assert noun["deprel"] == "obl:arg"

    def test_wrong_case_not_promoted(self):
        """noceo (Dat) with Acc dependent stays obl, not promoted."""
        verb = make_verb(1, "noceo")
        noun = make_token(2, "rem", "res", feats={"Case": "Acc"}, head=1)
        tokens = [verb, noun]
        reinstate_oblique_args(tokens)
        assert noun["deprel"] == "obl"

    def test_non_lexicon_verb_obl_unchanged(self):
        """obl under a verb not in the lexicon stays obl."""
        verb = make_verb(1, "eo")
        noun = make_token(2, "Romam", "Roma", feats={"Case": "Acc"}, head=1)
        tokens = [verb, noun]
        reinstate_oblique_args(tokens)
        assert noun["deprel"] == "obl"

    def test_non_lexicon_verb_obl_arg_kept(self):
        """obl:arg from source treebank under non-lexicon verb is preserved."""
        verb = make_verb(1, "venio")
        noun = make_token(2, "legibus", "lex", deprel="obl:arg",
                          feats={"Case": "Dat"}, head=1)
        tokens = [verb, noun]
        reinstate_oblique_args(tokens)
        assert noun["deprel"] == "obl:arg"

    def test_perseus_style_obl_upgraded_to_obl_arg(self):
        """Perseus annotates utor+Abl as plain obl — should become obl:arg."""
        verb = make_verb(1, "utor")
        # Perseus labels it obl, not obl:arg
        noun = make_token(2, "re", "res", deprel="obl", feats={"Case": "Abl"}, head=1)
        tokens = [verb, noun]
        reinstate_oblique_args(tokens)
        assert noun["deprel"] == "obl:arg"


# ===========================================================================
# PREPOSITIONAL PHRASE GUARD
# ===========================================================================

class TestPrepGuard:
    """Obliques with a case/ADP child stay obl (prepositional adjuncts)."""

    def test_prep_phrase_under_lexicon_verb_stays_obl(self):
        """Even under utor, an ADP child means it's prepositional → obl."""
        verb = make_verb(1, "utor")
        noun = make_token(2, "re", "res", feats={"Case": "Abl"}, head=1)
        prep = conllu.Token({
            "id": 3, "form": "de", "lemma": "de", "upos": "ADP",
            "xpos": "preposition", "feats": None,
            "head": 2, "deprel": "case", "deps": None, "misc": None,
        })
        tokens = [verb, noun, prep]
        reinstate_oblique_args(tokens)
        assert noun["deprel"] == "obl"

    def test_no_prep_child_not_blocked(self):
        """Absence of ADP child does not block promotion."""
        verb = make_verb(1, "utor")
        noun = make_token(2, "re", "res", feats={"Case": "Abl"}, head=1)
        tokens = [verb, noun]
        reinstate_oblique_args(tokens)
        assert noun["deprel"] == "obl:arg"

    def test_non_case_child_doesnt_block(self):
        """A non-ADP/case child doesn't trigger the prep guard."""
        verb = make_verb(1, "noceo")
        noun = make_token(2, "legibus", "lex", feats={"Case": "Dat"}, head=1)
        # adjective modifier, not a preposition
        adj = conllu.Token({
            "id": 3, "form": "nostris", "lemma": "noster", "upos": "ADJ",
            "xpos": "adjective", "feats": None,
            "head": 2, "deprel": "amod", "deps": None, "misc": None,
        })
        tokens = [verb, noun, adj]
        reinstate_oblique_args(tokens)
        assert noun["deprel"] == "obl:arg"


# ===========================================================================
# PURPOSE DATIVE STOPLIST
# ===========================================================================

class TestPurposeDativeStoplist:
    """Known purpose-dative nouns are not promoted to obl:arg."""

    def test_auxilio_not_promoted(self):
        """auxilio (purpose dative) stays obl even under a Dat-governing verb."""
        verb = make_verb(1, "sum")
        noun = make_token(2, "auxilio", "auxilium", feats={"Case": "Dat"}, head=1)
        tokens = [verb, noun]
        reinstate_oblique_args(tokens)
        assert noun["deprel"] == "obl"

    def test_usui_not_promoted(self):
        verb = make_verb(1, "sum")
        noun = make_token(2, "usui", "usus", feats={"Case": "Dat"}, head=1)
        tokens = [verb, noun]
        reinstate_oblique_args(tokens)
        assert noun["deprel"] == "obl"


# ===========================================================================
# iobj ASSIGNMENT — PATH A (double-accusative)
# ===========================================================================

class TestIobjDoubleAcc:
    """Path A: person-acc of double-acc verbs becomes iobj."""

    def test_doceo_pron_acc_becomes_iobj(self):
        """doceo te grammaticam → te (PRON Acc) becomes iobj."""
        verb = make_verb(1, "doceo")
        pron = make_token(2, "te", "tu", upos="PRON", deprel="obj",
                          feats={"Case": "Acc"}, head=1)
        noun = make_token(3, "grammaticam", "grammatica", deprel="obj",
                          feats={"Case": "Acc"}, head=1)
        tokens = [verb, pron, noun]
        reinstate_oblique_args(tokens, iobj_mode="double_acc")
        assert pron["deprel"] == "iobj"
        assert noun["deprel"] == "obj"

    def test_doceo_propn_acc_becomes_iobj(self):
        """doceo Marcum grammaticam → Marcum (PROPN Acc) becomes iobj."""
        verb = make_verb(1, "doceo")
        propn = make_token(2, "Marcum", "Marcus", upos="PROPN", deprel="obj",
                           feats={"Case": "Acc"}, head=1)
        noun = make_token(3, "grammaticam", "grammatica", deprel="obj",
                          feats={"Case": "Acc"}, head=1)
        tokens = [verb, propn, noun]
        reinstate_oblique_args(tokens, iobj_mode="double_acc")
        assert propn["deprel"] == "iobj"

    def test_non_double_acc_verb_no_iobj(self):
        """Two Acc dependents under a non-DOUBLE_ACC verb: no iobj assigned."""
        verb = make_verb(1, "amo")
        dep1 = make_token(2, "te", "tu", upos="PRON", deprel="obj",
                          feats={"Case": "Acc"}, head=1)
        dep2 = make_token(3, "rem", "res", deprel="obj",
                          feats={"Case": "Acc"}, head=1)
        tokens = [verb, dep1, dep2]
        reinstate_oblique_args(tokens, iobj_mode="double_acc")
        assert dep1["deprel"] == "obj"
        assert dep2["deprel"] == "obj"

    def test_single_acc_no_iobj(self):
        """Only one Acc dependent: iobj not assigned."""
        verb = make_verb(1, "doceo")
        pron = make_token(2, "te", "tu", upos="PRON", deprel="obj",
                          feats={"Case": "Acc"}, head=1)
        tokens = [verb, pron]
        reinstate_oblique_args(tokens, iobj_mode="double_acc")
        assert pron["deprel"] == "obj"

    def test_two_noun_accs_no_iobj(self):
        """Two Acc NOUNs under double-acc verb: no iobj (no animate signal)."""
        verb = make_verb(1, "doceo")
        n1 = make_token(2, "rem", "res", deprel="obj", feats={"Case": "Acc"}, head=1)
        n2 = make_token(3, "artem", "ars", deprel="obj", feats={"Case": "Acc"}, head=1)
        tokens = [verb, n1, n2]
        reinstate_oblique_args(tokens, iobj_mode="double_acc")
        assert n1["deprel"] == "obj"
        assert n2["deprel"] == "obj"

    def test_iobj_mode_off_no_iobj(self):
        """iobj_mode='off' suppresses iobj assignment entirely."""
        verb = make_verb(1, "doceo")
        pron = make_token(2, "te", "tu", upos="PRON", deprel="obj",
                          feats={"Case": "Acc"}, head=1)
        noun = make_token(3, "grammaticam", "grammatica", deprel="obj",
                          feats={"Case": "Acc"}, head=1)
        tokens = [verb, pron, noun]
        reinstate_oblique_args(tokens, iobj_mode="off")
        assert pron["deprel"] == "obj"
        assert noun["deprel"] == "obj"


# ===========================================================================
# iobj NORMALIZATION — PASS 0 (demote source-native iobj, v3.10.12)
# ===========================================================================

class TestIobjNativeDemotion:
    """Source-native iobj is not trusted: Pass 0 demotes it by case, then
    Path A (Pass 2) is the sole re-assigner. Covers the Harrington (dative
    recipient) and LLCT (charter Nom/Acc) leaks."""

    def test_native_dative_iobj_becomes_obl_arg(self):
        """Harrington-style dative recipient tagged iobj → obl:arg.

        commodo (lend) is not in OBL_ARG_VERBS, so Pass 1 keeps the demoted
        obl:arg source label — the Latin-conventional recipient analysis.
        """
        verb = make_verb(1, "commodo")
        rec = make_token(2, "Caelio", "Caelius", upos="PROPN", deprel="iobj",
                         feats={"Case": "Dat"}, head=1)
        obj = make_token(3, "aurum", "aurum", deprel="obj",
                         feats={"Case": "Acc"}, head=1)
        tokens = [verb, rec, obj]
        reinstate_oblique_args(tokens)
        assert rec["deprel"] == "obl:arg"
        assert obj["deprel"] == "obj"

    def test_native_nominative_iobj_becomes_obl(self):
        """LLCT-style charter Nom iobj (passive-subject artifact) → obl."""
        verb = make_verb(1, "debeo")
        tok = make_token(2, "vos", "vos", upos="PRON", deprel="iobj",
                         feats={"Case": "Nom"}, head=1)
        tokens = [verb, tok]
        reinstate_oblique_args(tokens)
        assert tok["deprel"] == "obl"

    def test_native_acc_iobj_non_double_acc_becomes_obj(self):
        """Acc iobj under a non-double-acc verb → obj (no re-promotion)."""
        verb = make_verb(1, "amo")
        tok = make_token(2, "te", "tu", upos="PRON", deprel="iobj",
                         feats={"Case": "Acc"}, head=1)
        tokens = [verb, tok]
        reinstate_oblique_args(tokens)
        assert tok["deprel"] == "obj"

    def test_native_acc_iobj_double_acc_repromoted(self):
        """Acc iobj under a double-acc verb round-trips: Pass 0 → obj, then
        Path A (Pass 2) re-promotes the animate accusative back to iobj."""
        verb = make_verb(1, "doceo")
        person = make_token(2, "te", "tu", upos="PRON", deprel="iobj",
                            feats={"Case": "Acc"}, head=1)
        thing = make_token(3, "grammaticam", "grammatica", deprel="obj",
                           feats={"Case": "Acc"}, head=1)
        tokens = [verb, person, thing]
        reinstate_oblique_args(tokens, iobj_mode="double_acc")
        assert person["deprel"] == "iobj"
        assert thing["deprel"] == "obj"

    def test_native_iobj_fully_suppressed_when_mode_off(self):
        """With iobj_mode='off', a native iobj is demoted and never restored."""
        verb = make_verb(1, "doceo")
        person = make_token(2, "te", "tu", upos="PRON", deprel="iobj",
                            feats={"Case": "Acc"}, head=1)
        thing = make_token(3, "grammaticam", "grammatica", deprel="obj",
                           feats={"Case": "Acc"}, head=1)
        tokens = [verb, person, thing]
        reinstate_oblique_args(tokens, iobj_mode="off")
        assert person["deprel"] == "obj"
        assert thing["deprel"] == "obj"


# ===========================================================================
# EDGE CASES
# ===========================================================================

class TestLexiconExtended:
    """Data-driven lexicon extensions from cross-treebank scan."""

    def test_do_dat_becomes_obl_arg(self):
        """do+Dat (give to): 1,731 tokens, 99%, 5 treebanks — biggest miss."""
        verb = make_verb(1, "do")
        noun = make_token(2, "mihi", "ego", upos="PRON",
                          feats={"Case": "Dat"}, head=1)
        tokens = [verb, noun]
        reinstate_oblique_args(tokens)
        assert noun["deprel"] == "obl:arg"

    def test_dico_dat_becomes_obl_arg(self):
        """dico+Dat (say to): 937 tokens, 99%, 5 treebanks."""
        verb = make_verb(1, "dico")
        noun = make_token(2, "ei", "is", upos="PRON",
                          feats={"Case": "Dat"}, head=1)
        tokens = [verb, noun]
        reinstate_oblique_args(tokens)
        assert noun["deprel"] == "obl:arg"

    def test_praecipio_dat_becomes_obl_arg(self):
        """praecipio+Dat: 53 tokens, 98%, 4 treebanks — should have been in original list."""
        verb = make_verb(1, "praecipio")
        noun = make_token(2, "ei", "is", upos="PRON",
                          feats={"Case": "Dat"}, head=1)
        tokens = [verb, noun]
        reinstate_oblique_args(tokens)
        assert noun["deprel"] == "obl:arg"

    def test_respondeo_dat_becomes_obl_arg(self):
        """respondeo+Dat: 132 tokens, 99%, 3 treebanks."""
        verb = make_verb(1, "respondeo")
        noun = make_token(2, "ei", "is", upos="PRON",
                          feats={"Case": "Dat"}, head=1)
        tokens = [verb, noun]
        reinstate_oblique_args(tokens)
        assert noun["deprel"] == "obl:arg"

    def test_v_form_lemma_matched_after_normalization(self):
        """v-form token lemma (e.g. 'servio') is matched via loader normalization."""
        # After latin_norm in the pipeline, 'servio' → 'seruio'; both should hit
        verb_v = make_verb(1, "servio")   # as it might appear pre-norm
        verb_u = make_verb(1, "seruio")   # as it appears post-norm in pipeline
        noun_v = make_token(2, "ei", "is", feats={"Case": "Dat"}, head=1)
        noun_u = make_token(2, "ei", "is", feats={"Case": "Dat"}, head=1)
        reinstate_oblique_args([verb_v, noun_v])
        reinstate_oblique_args([verb_u, noun_u])
        assert noun_v["deprel"] == "obl:arg", "v-form servio must match"
        assert noun_u["deprel"] == "obl:arg", "u-form seruio must match"


class TestNomVocGuard:
    """obl:arg with Nom or Voc case is demoted to obl (passive-subject mislabels)."""

    def test_nom_case_obl_arg_demoted(self):
        """obl:arg with Case=Nom → obl (cannot be an oblique argument)."""
        verb = make_verb(1, "rogo")
        noun = make_token(2, "puer", "puer", deprel="obl:arg",
                          feats={"Case": "Nom"}, head=1)
        tokens = [verb, noun]
        reinstate_oblique_args(tokens)
        assert noun["deprel"] == "obl"

    def test_voc_case_obl_arg_demoted(self):
        """obl:arg with Case=Voc → obl (vocatives are never arguments)."""
        verb = make_verb(1, "rogo")
        noun = make_token(2, "puer", "puer", deprel="obl:arg",
                          feats={"Case": "Voc"}, head=1)
        tokens = [verb, noun]
        reinstate_oblique_args(tokens)
        assert noun["deprel"] == "obl"

    def test_nom_case_plain_obl_unchanged(self):
        """Plain obl with Nom stays obl (no double-demotion)."""
        verb = make_verb(1, "sum")
        noun = make_token(2, "puer", "puer", deprel="obl",
                          feats={"Case": "Nom"}, head=1)
        tokens = [verb, noun]
        reinstate_oblique_args(tokens)
        assert noun["deprel"] == "obl"

    def test_dat_case_obl_arg_under_lexicon_verb_not_affected(self):
        """Dat obl:arg under a lexicon verb is unaffected by the Nom/Voc guard."""
        verb = make_verb(1, "noceo")
        noun = make_token(2, "legibus", "lex", deprel="obl:arg",
                          feats={"Case": "Dat"}, head=1)
        tokens = [verb, noun]
        reinstate_oblique_args(tokens)
        assert noun["deprel"] == "obl:arg"


class TestEdgeCases:
    """Robustness: missing fields, root tokens, empty sentences."""

    def test_root_token_not_touched(self):
        """Token with head=0 (root) is not processed as an oblique."""
        verb = make_verb(1, "utor", head=0, deprel="root")
        verb["deprel"] = "root"
        tokens = [verb]
        reinstate_oblique_args(tokens)
        assert verb["deprel"] == "root"

    def test_no_feats_does_not_crash(self):
        """Token with feats=None under a lexicon verb stays obl."""
        verb = make_verb(1, "noceo")
        noun = make_token(2, "legibus", "lex", feats=None, head=1)
        tokens = [verb, noun]
        reinstate_oblique_args(tokens)
        assert noun["deprel"] == "obl"

    def test_empty_token_list(self):
        """Empty token list does not crash."""
        reinstate_oblique_args([])

    def test_non_obl_deprels_unchanged(self):
        """nsubj, obj, advmod etc. are never touched."""
        verb = make_verb(1, "noceo")
        subj = make_token(2, "puer", "puer", deprel="nsubj",
                          feats={"Case": "Nom"}, head=1)
        tokens = [verb, subj]
        reinstate_oblique_args(tokens)
        assert subj["deprel"] == "nsubj"


# ===========================================================================
# obl:agent ASSIGNMENT — PASSIVE AGENT CONSTRUCTION
# ===========================================================================

class TestOblAgentAssignment:
    """Ablative agents of passive verbs (ab/a + Abl) become obl:agent."""

    def _make_passive_sentence(self, prep_lemma="ab", source_deprel="obl"):
        """Helper: passive verb + ablative NP with ab/a preposition."""
        # amatur a puero → puer (Abl) with ab → obl:agent
        verb = make_verb(1, "amo", feats={"Voice": "Pass"})
        noun = make_token(2, "puero", "puer", deprel=source_deprel,
                          feats={"Case": "Abl"}, head=1)
        prep = make_adp(3, prep_lemma, head=2)
        return [verb, noun, prep], noun

    def test_ab_abl_passive_becomes_obl_agent(self):
        """Classic passive agent: ab + Abl + Voice=Pass → obl:agent."""
        tokens, noun = self._make_passive_sentence("ab")
        reinstate_oblique_args(tokens)
        assert noun["deprel"] == "obl:agent"

    def test_a_abl_passive_becomes_obl_agent(self):
        """a (prevocalic form) also triggers obl:agent."""
        tokens, noun = self._make_passive_sentence("a")
        reinstate_oblique_args(tokens)
        assert noun["deprel"] == "obl:agent"

    def test_abs_abl_passive_becomes_obl_agent(self):
        """abs (archaic form) also triggers obl:agent."""
        tokens, noun = self._make_passive_sentence("abs")
        reinstate_oblique_args(tokens)
        assert noun["deprel"] == "obl:agent"

    def test_source_obl_agent_preserved_when_valid(self):
        """Source obl:agent (from treebank) is preserved when structure matches."""
        tokens, noun = self._make_passive_sentence("ab", source_deprel="obl:agent")
        reinstate_oblique_args(tokens)
        assert noun["deprel"] == "obl:agent"

    def test_source_obl_agent_demoted_if_not_passive(self):
        """Source obl:agent under active head is demoted to obl."""
        verb = make_verb(1, "amo")   # active, no Voice=Pass
        noun = make_token(2, "puero", "puer", deprel="obl:agent",
                          feats={"Case": "Abl"}, head=1)
        prep = make_adp(3, "ab", head=2)
        tokens = [verb, noun, prep]
        reinstate_oblique_args(tokens)
        assert noun["deprel"] == "obl"

    def test_passive_via_aux_pass(self):
        """Passive signalled by aux:pass child (not Voice feats) → obl:agent."""
        verb = make_verb(1, "amo")   # no Voice=Pass in feats
        noun = make_token(2, "puero", "puer", deprel="obl",
                          feats={"Case": "Abl"}, head=1)
        prep = make_adp(3, "ab", head=2)
        aux = conllu.Token({
            "id": 4, "form": "est", "lemma": "sum", "upos": "AUX",
            "xpos": "verb", "feats": None, "head": 1,
            "deprel": "aux:pass", "deps": None, "misc": None,
        })
        tokens = [verb, noun, prep, aux]
        reinstate_oblique_args(tokens)
        assert noun["deprel"] == "obl:agent"

    def test_passive_but_non_ab_prep_stays_obl(self):
        """Passive head but non-ab preposition (e.g. cum) → obl, not obl:agent."""
        verb = make_verb(1, "amo", feats={"Voice": "Pass"})
        noun = make_token(2, "puero", "puer", deprel="obl",
                          feats={"Case": "Abl"}, head=1)
        prep = make_adp(3, "cum", head=2)
        tokens = [verb, noun, prep]
        reinstate_oblique_args(tokens)
        assert noun["deprel"] == "obl"

    def test_active_verb_ab_abl_stays_obl(self):
        """Active head with ab + Abl → obl (separative, not agent)."""
        verb = make_verb(1, "fugio")  # active
        noun = make_token(2, "hoste", "hostis", deprel="obl",
                          feats={"Case": "Abl"}, head=1)
        prep = make_adp(3, "ab", head=2)
        tokens = [verb, noun, prep]
        reinstate_oblique_args(tokens)
        assert noun["deprel"] == "obl"

    def test_passive_ab_acc_stays_obl(self):
        """ab + Acc (rare but possible in late Latin) does not become obl:agent."""
        verb = make_verb(1, "amo", feats={"Voice": "Pass"})
        noun = make_token(2, "puerum", "puer", deprel="obl",
                          feats={"Case": "Acc"}, head=1)
        prep = make_adp(3, "ab", head=2)
        tokens = [verb, noun, prep]
        reinstate_oblique_args(tokens)
        assert noun["deprel"] == "obl"

    def test_obl_agent_does_not_block_obl_arg_on_same_verb(self):
        """A verb can have both obl:agent and obl:arg simultaneously."""
        # docetur grammatica a magistro → magistro=obl:agent, (no Dat here)
        # Test the agent is assigned; other obl:arg assignment unaffected.
        verb = make_verb(1, "doceo", feats={"Voice": "Pass"})
        agent = make_token(2, "magistro", "magister", deprel="obl",
                           feats={"Case": "Abl"}, head=1)
        prep = make_adp(3, "a", head=2)
        tokens = [verb, agent, prep]
        reinstate_oblique_args(tokens)
        assert agent["deprel"] == "obl:agent"


class TestHeadIsPassive:
    """Unit tests for the _head_is_passive helper."""

    def test_voice_pass_feats(self):
        verb = make_verb(1, "amo", feats={"Voice": "Pass"})
        assert _head_is_passive(verb, [verb]) is True

    def test_voice_act_feats(self):
        verb = make_verb(1, "amo", feats={"Voice": "Act"})
        assert _head_is_passive(verb, [verb]) is False

    def test_no_feats(self):
        verb = make_verb(1, "amo")
        assert _head_is_passive(verb, [verb]) is False

    def test_aux_pass_child(self):
        verb = make_verb(1, "amo")
        aux = conllu.Token({
            "id": 2, "form": "est", "lemma": "sum", "upos": "AUX",
            "xpos": "verb", "feats": None, "head": 1,
            "deprel": "aux:pass", "deps": None, "misc": None,
        })
        assert _head_is_passive(verb, [verb, aux]) is True

    def test_aux_non_pass_child(self):
        verb = make_verb(1, "amo")
        aux = conllu.Token({
            "id": 2, "form": "est", "lemma": "sum", "upos": "AUX",
            "xpos": "verb", "feats": None, "head": 1,
            "deprel": "aux", "deps": None, "misc": None,
        })
        assert _head_is_passive(verb, [verb, aux]) is False
