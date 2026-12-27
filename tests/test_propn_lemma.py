#!/usr/bin/env python3
"""Tests for harmonize.propn_lemma (v3.10.9 mislemmatized proper-noun lemmas).

Run with: python3 -m pytest tests/test_propn_lemma.py -v
From the latincy-treebanks root directory.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import conllu
from harmonize.propn_lemma import (
    _load_map,
    LEMMA_MAP_TSV,
    lookup_nominative,
    normalize_proper_lemma,
    reset_map,
)
from harmonize.standardize import get_proper_noun


def make_token(**kwargs):
    defaults = {
        "id": 1, "form": "test", "lemma": "test", "upos": "NOUN",
        "xpos": "noun", "feats": None, "head": 0, "deprel": "root",
        "deps": None, "misc": None,
    }
    defaults.update(kwargs)
    return conllu.Token(defaults)


# ---------------------------------------------------------------------------
# Map integrity
# ---------------------------------------------------------------------------
class TestMapIntegrity:
    def test_map_file_exists(self):
        assert LEMMA_MAP_TSV.exists(), f"missing committed map: {LEMMA_MAP_TSV}"

    def test_map_loads_nonempty(self):
        assert len(_load_map()) >= 40

    def test_all_targets_capitalized(self):
        assert all(nom[:1].isupper() for nom in _load_map().values())

    def test_all_keys_capitalized(self):
        assert all(form[:1].isupper() for form in _load_map())

    def test_no_identity_entries(self):
        # a form must never map to itself (that would be a no-op / wrong scope)
        assert all(form != nom for form, nom in _load_map().items())

    @pytest.mark.parametrize("form,nom", [
        ("Italiam", "Italia"),   # lookup, acc
        ("Iunonis", "Iuno"),     # lookup, gen
        ("Caesarem", "Caesar"),  # lookup, acc
        ("Aenean", "Aeneas"),    # lookup, Greek acc
        ("Iouis", "Iuppiter"),   # supplement, suppletive stem
        ("Troiae", "Troia"),     # supplement, gen
        ("Galliam", "Gallia"),   # supplement, acc
        ("Sequanis", "Sequani"), # supplement, tribe abl pl
    ])
    def test_known_entries(self, form, nom):
        assert lookup_nominative(form) == nom

    @pytest.mark.parametrize("excluded", [
        "XIIII", "XIII", "C.", "T.", "Q.",   # numerals / abbreviations
        "Idalium", "Chalcidicum", "Graeculis",  # ADJ / common-noun targets
        "Andromache", "Pansa", "Lupercal", "Albis",  # nom==oblique (correct)
        "Hecube",  # valid Greek nominative-singular headword (gate skips Nom+Sing)
    ])
    def test_deliberate_exclusions_absent(self, excluded):
        assert lookup_nominative(excluded) is None


# ---------------------------------------------------------------------------
# Gate correctness (normalize_proper_lemma, unit level)
# ---------------------------------------------------------------------------
class TestGate:
    def test_oblique_real_error_corrected(self):
        t = make_token(form="Italiam", lemma="Italiam", upos="NOUN",
                       feats={"Case": "Acc"})
        assert normalize_proper_lemma(t) is True
        assert t["lemma"] == "Italia"

    def test_supplement_entry_corrected(self):
        t = make_token(form="Iouis", lemma="Iouis", upos="NOUN",
                       feats={"Case": "Gen"})
        assert normalize_proper_lemma(t) is True
        assert t["lemma"] == "Iuppiter"

    def test_nominative_singular_untouched(self):
        # correct headword: lemma==form, Case=Nom, Number=Sing -> never touched
        t = make_token(form="Roma", lemma="Roma", upos="PROPN",
                       feats={"Case": "Nom", "Number": "Sing"})
        assert normalize_proper_lemma(t) is False
        assert t["lemma"] == "Roma"

    def test_nominative_plural_corrected(self):
        # nom PLURAL of a singular-headword name is still mislemmatized
        # (Galliae nom pl "the Gauls" -> headword Gallia)
        t = make_token(form="Galliae", lemma="Galliae", upos="NOUN",
                       feats={"Case": "Nom", "Number": "Plur"})
        assert normalize_proper_lemma(t) is True
        assert t["lemma"] == "Gallia"

    def test_featureless_untouched(self):
        t = make_token(form="Italiam", lemma="Italiam", upos="NOUN", feats=None)
        assert normalize_proper_lemma(t) is False
        assert t["lemma"] == "Italiam"

    def test_lemma_differs_from_form_untouched(self):
        # already correctly lemmatized (form oblique, lemma nominative)
        t = make_token(form="Italiam", lemma="Italia", upos="NOUN",
                       feats={"Case": "Acc"})
        assert normalize_proper_lemma(t) is False
        assert t["lemma"] == "Italia"

    def test_lowercase_lemma_untouched(self):
        t = make_token(form="italiam", lemma="italiam", upos="NOUN",
                       feats={"Case": "Acc"})
        assert normalize_proper_lemma(t) is False

    def test_non_noun_propn_untouched(self):
        # an ADJ that happens to satisfy the surface pattern is out of scope
        t = make_token(form="Italiam", lemma="Italiam", upos="ADJ",
                       feats={"Case": "Acc"})
        assert normalize_proper_lemma(t) is False
        assert t["lemma"] == "Italiam"

    def test_form_not_in_map_untouched(self):
        # a capitalized oblique lemma==form NOT in the map is left alone
        # (e.g. plurale-tantum / abl=nom homograph false positives)
        t = make_token(form="Marcia", lemma="Marcia", upos="PROPN",
                       feats={"Case": "Voc"})
        assert normalize_proper_lemma(t) is False
        assert t["lemma"] == "Marcia"

    def test_idempotent(self):
        # after one pass lemma != form, so a second pass is a no-op
        t = make_token(form="Italiam", lemma="Italiam", upos="NOUN",
                       feats={"Case": "Acc"})
        assert normalize_proper_lemma(t) is True
        assert normalize_proper_lemma(t) is False
        assert t["lemma"] == "Italia"


# ---------------------------------------------------------------------------
# Integration with get_proper_noun (lemma fix + UPOS promotion + titling)
# ---------------------------------------------------------------------------
class TestIntegration:
    def test_mislemmatized_noun_promoted_to_propn(self):
        t = make_token(form="Italiam", lemma="Italiam", upos="NOUN",
                       xpos="noun", feats={"Case": "Acc"})
        r = get_proper_noun(t)
        assert r["lemma"] == "Italia"
        assert r["upos"] == "PROPN"
        assert r["xpos"] == "proper_noun"

    def test_supplement_noun_promoted(self):
        t = make_token(form="Troiae", lemma="Troiae", upos="NOUN",
                       xpos="noun", feats={"Case": "Gen"})
        r = get_proper_noun(t)
        assert r["lemma"] == "Troia"
        assert r["upos"] == "PROPN"

    def test_plain_noun_unaffected(self):
        # ordinary common noun untouched by the whole get_proper_noun path
        t = make_token(form="mensam", lemma="mensa", upos="NOUN",
                       xpos="noun", feats={"Case": "Acc"})
        r = get_proper_noun(t)
        assert r["lemma"] == "mensa"
        assert r["upos"] == "NOUN"

    def test_homonym_lowercase_common_noun_safe(self):
        # gallus (rooster) must never be promoted; only Gallus (Gaul) would be
        t = make_token(form="gallum", lemma="gallus", upos="NOUN",
                       xpos="noun", feats={"Case": "Acc"})
        r = get_proper_noun(t)
        assert r["upos"] == "NOUN"
        assert r["lemma"] == "gallus"


class TestAllTreebanksInvariant:
    """The map must never override a gold lemma in any non-Harrington treebank.

    The class is a Harrington silver defect; LASLA/PROIEL/etc. carry gold morph.
    If a map key appears there as lemma==form in an eligible (non Nom-Sing)
    position, the map would rewrite a gold lemma (and possibly a dev/test token).
    Guards against a future map addition (e.g. Tartara) reintroducing that.
    """

    PROCESSED = Path(__file__).resolve().parent.parent / "assets" / "processed"

    def test_no_map_key_collides_with_gold(self):
        if not self.PROCESSED.exists():
            pytest.skip("assets/processed not present")
        mp = _load_map()
        offenders = []
        for path in sorted(self.PROCESSED.glob("la_*-ud-*.conllu")):
            if "harrington" in path.name:
                continue
            for line in open(path, encoding="utf-8"):
                if not line.strip() or line.startswith("#"):
                    continue
                p = line.rstrip("\n").split("\t")
                if len(p) < 6 or "-" in p[0] or "." in p[0]:
                    continue
                form, lemma, upos, feats = p[1], p[2], p[3], p[5]
                if form not in mp or lemma != form or upos not in ("NOUN", "PROPN"):
                    continue
                case = num = None
                if feats and feats != "_":
                    for kv in feats.split("|"):
                        if kv.startswith("Case="):
                            case = kv.split("=", 1)[1]
                        elif kv.startswith("Number="):
                            num = kv.split("=", 1)[1]
                if case and not (case == "Nom" and num == "Sing"):
                    offenders.append((path.name, form))
        assert not offenders, f"map keys collide with gold lemmas: {offenders[:10]}"


def teardown_module(module):
    reset_map()
