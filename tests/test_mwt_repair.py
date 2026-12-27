#!/usr/bin/env python3
"""Tests for LASLA data repair and validation logic.

Tests cover:
- MWT repair: detection, form derivation, lookup table, edge cases
- Token ID validation: sequential check, filtering, edge cases
"""

import sys
from pathlib import Path
from collections import defaultdict

# Add scripts directory to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from restructure.conllup import (
    BROKEN_MWT_REPAIRS,
    repair_broken_mwts,
    validate_token_ids,
    parse_conllup_line,
)


def make_token(id_, form, lemma="lemma", upos="NOUN", is_mwt=False):
    """Helper to create a minimal token dict."""
    return {
        "id": id_,
        "form": form,
        "lemma": lemma,
        "upos": upos,
        "xpos": "_",
        "feats": None,
        "head": None,
        "deprel": None,
        "deps": None,
        "misc": "_",
        "_is_mwt": is_mwt,
    }


def make_broken_mwt(start, end, surface, second_form, second_lemma, second_upos):
    """Helper to create a broken MWT token sequence (range + 2 duplicates)."""
    mwt = make_token(f"{start}-{end}", surface, is_mwt=True)
    dup1 = make_token(str(end), second_form, second_lemma, second_upos)
    dup2 = make_token(str(end), second_form, second_lemma, second_upos)
    return [mwt, dup1, dup2]


def make_correct_mwt(start, end, surface, first_form, first_lemma, first_upos,
                     second_form, second_lemma, second_upos):
    """Helper to create a correct MWT token sequence (range + sequential IDs)."""
    mwt = make_token(f"{start}-{end}", surface, is_mwt=True)
    tok1 = make_token(str(start), first_form, first_lemma, first_upos)
    tok2 = make_token(str(end), second_form, second_lemma, second_upos)
    return [mwt, tok1, tok2]


# --- Detection tests ---

def test_detects_broken_mwt():
    """Broken MWT (duplicate IDs) is detected and repaired."""
    tokens = [
        make_token("1", "ubi", "ubi", "SCONJ"),
        *make_broken_mwt(2, 3, "etsi", "si", "si", "SCONJ"),
        make_token("4", "optimum", "bonus", "ADJ"),
    ]
    sentences = [{"tokens": tokens}]
    stats = repair_broken_mwts(sentences)

    assert stats["total"] == 1
    assert stats["forms"]["etsi"] == 1
    # First component should be repaired
    assert tokens[2]["id"] == "2"
    assert tokens[2]["form"] == "et"
    assert tokens[2]["lemma"] == "et"
    assert tokens[2]["upos"] == "CCONJ"
    # Second component unchanged
    assert tokens[3]["id"] == "3"
    assert tokens[3]["form"] == "si"


def test_correct_mwt_not_touched():
    """Correct MWT (sequential IDs) is left alone."""
    tokens = [
        make_token("1", "Caesar", "caesar", "PROPN"),
        *make_correct_mwt(2, 3, "rursusque",
                          "rursus", "rursus", "ADV",
                          "que", "que", "CCONJ"),
        make_token("4", "terga", "tergum", "NOUN"),
    ]
    sentences = [{"tokens": tokens}]
    stats = repair_broken_mwts(sentences)

    assert stats["total"] == 0
    # Tokens unchanged
    assert tokens[2]["id"] == "2"
    assert tokens[2]["form"] == "rursus"
    assert tokens[3]["id"] == "3"
    assert tokens[3]["form"] == "que"


def test_multiple_broken_mwts_in_sentence():
    """Multiple broken MWTs in same sentence are all repaired."""
    tokens = [
        make_token("1", "word1", "word1", "NOUN"),
        *make_broken_mwt(2, 3, "nonne", "ne", "ne", "PART"),
        make_token("4", "word2", "word2", "NOUN"),
        *make_broken_mwt(5, 6, "quidnam", "nam", "nam", "PART"),
        make_token("7", "word3", "word3", "NOUN"),
    ]
    sentences = [{"tokens": tokens}]
    stats = repair_broken_mwts(sentences)

    assert stats["total"] == 2
    # tokens: [0]=word1, [1]=MWT 2-3, [2]=repaired, [3]=ne, [4]=word2,
    #          [5]=MWT 5-6, [6]=repaired, [7]=nam, [8]=word3
    assert tokens[2]["form"] == "non"
    assert tokens[2]["upos"] == "PART"
    assert tokens[6]["form"] == "quid"
    assert tokens[6]["upos"] == "PRON"
    assert tokens[6]["lemma"] == "quis"


def test_mixed_broken_and_correct():
    """Mix of broken and correct MWTs — only broken ones are repaired."""
    tokens = [
        *make_correct_mwt(1, 2, "senatusque",
                          "senatus", "senatus", "NOUN",
                          "que", "que", "CCONJ"),
        *make_broken_mwt(3, 4, "numquid", "quid", "quis", "PRON"),
    ]
    sentences = [{"tokens": tokens}]
    stats = repair_broken_mwts(sentences)

    assert stats["total"] == 1
    # Correct MWT untouched
    assert tokens[1]["id"] == "1"
    assert tokens[1]["form"] == "senatus"
    # Broken MWT repaired
    assert tokens[4]["id"] == "3"
    assert tokens[4]["form"] == "num"
    assert tokens[4]["upos"] == "PART"


# --- Lookup table coverage tests ---

def test_all_known_forms_in_lookup():
    """All 25 known broken forms have entries in the lookup table."""
    known_forms = [
        "nonne", "etsi", "numquid", "quidni", "etiamsi", "quidnam",
        "quonam", "siquidem", "quandoquidem", "quisnam", "anne",
        "quaenam", "iusiurandum", "quanam", "quinam", "iureiurando",
        "quibusnam", "quemnam", "cuinam", "quodnam",
        "iurisiurandi", "praesentiarum", "susque", "deque", "acamisso",
    ]
    for form in known_forms:
        assert form in BROKEN_MWT_REPAIRS, f"Missing lookup for: {form}"


def test_form_derivation_consistent():
    """For each lookup entry, verify the first_form + second_form reconstructs surface.

    Exception: praesentiarum doesn't concatenate cleanly (praesentia + rerum overlap).
    """
    non_concatenating = {"praesentiarum"}

    for surface, (first_form, _, _) in BROKEN_MWT_REPAIRS.items():
        if surface in non_concatenating:
            continue
        # The second form is surface[len(first_form):]
        second_part = surface[len(first_form):]
        reconstructed = first_form + second_part
        assert reconstructed == surface, (
            f"Form mismatch: {first_form} + {second_part} != {surface}"
        )


# --- Specific compound tests ---

def test_etsi_repair():
    """etsi → et + si"""
    tokens = make_broken_mwt(6, 7, "etsi", "si", "si", "SCONJ")
    sentences = [{"tokens": tokens}]
    repair_broken_mwts(sentences)
    assert tokens[1]["form"] == "et"
    assert tokens[1]["lemma"] == "et"
    assert tokens[1]["upos"] == "CCONJ"
    assert tokens[1]["id"] == "6"


def test_nonne_repair():
    """nonne → non + ne"""
    tokens = make_broken_mwt(1, 2, "nonne", "ne", "ne", "PART")
    sentences = [{"tokens": tokens}]
    repair_broken_mwts(sentences)
    assert tokens[1]["form"] == "non"
    assert tokens[1]["lemma"] == "non"
    assert tokens[1]["upos"] == "PART"


def test_iusiurandum_repair():
    """iusiurandum → ius + iurandum"""
    tokens = make_broken_mwt(11, 12, "iusiurandum", "iurandum", "iuro", "VERB")
    sentences = [{"tokens": tokens}]
    repair_broken_mwts(sentences)
    assert tokens[1]["form"] == "ius"
    assert tokens[1]["lemma"] == "ius"
    assert tokens[1]["upos"] == "NOUN"


def test_iurisiurandi_repair():
    """iurisiurandi → iuris + iurandi (genitive)"""
    tokens = make_broken_mwt(11, 12, "iurisiurandi", "iurandi", "iuro", "VERB")
    sentences = [{"tokens": tokens}]
    repair_broken_mwts(sentences)
    assert tokens[1]["form"] == "iuris"
    assert tokens[1]["lemma"] == "ius"
    assert tokens[1]["upos"] == "NOUN"


def test_praesentiarum_repair():
    """praesentiarum → praesentia + rerum (non-concatenating)"""
    tokens = make_broken_mwt(25, 26, "praesentiarum", "rerum", "res", "NOUN")
    sentences = [{"tokens": tokens}]
    repair_broken_mwts(sentences)
    assert tokens[1]["form"] == "praesentia"
    assert tokens[1]["lemma"] == "praesentia"
    assert tokens[1]["upos"] == "NOUN"


def test_acamisso_repair():
    """acamisso → ac + amisso (crasis)"""
    tokens = make_broken_mwt(4, 5, "acamisso", "amisso", "amitto", "VERB")
    sentences = [{"tokens": tokens}]
    repair_broken_mwts(sentences)
    assert tokens[1]["form"] == "ac"
    assert tokens[1]["lemma"] == "atque"
    assert tokens[1]["upos"] == "CCONJ"


def test_susque_repair():
    """susque → sus + que"""
    tokens = make_broken_mwt(22, 23, "susque", "que", "que", "CCONJ")
    sentences = [{"tokens": tokens}]
    repair_broken_mwts(sentences)
    assert tokens[1]["form"] == "sus"
    assert tokens[1]["lemma"] == "sus"
    assert tokens[1]["upos"] == "ADV"


def test_pronoun_nam_compound():
    """quemnam → quem (PRON, lemma quis→qui) + nam"""
    tokens = make_broken_mwt(5, 6, "quemnam", "nam", "nam", "PART")
    sentences = [{"tokens": tokens}]
    repair_broken_mwts(sentences)
    assert tokens[1]["form"] == "quem"
    assert tokens[1]["lemma"] == "qui"
    assert tokens[1]["upos"] == "PRON"


# --- Edge case tests ---

def test_unknown_form_fallback():
    """Unknown MWT form: derives first_form from surface, UPOS = X."""
    tokens = make_broken_mwt(1, 2, "foobar", "bar", "bar", "NOUN")
    sentences = [{"tokens": tokens}]
    stats = repair_broken_mwts(sentences)
    assert stats["total"] == 1
    assert tokens[1]["form"] == "foo"
    assert tokens[1]["lemma"] == "foo"
    assert tokens[1]["upos"] == "X"


def test_no_mwts_at_all():
    """Sentence with no MWTs returns zero repairs."""
    tokens = [
        make_token("1", "Roma", "Roma", "PROPN"),
        make_token("2", "aeterna", "aeternus", "ADJ"),
    ]
    sentences = [{"tokens": tokens}]
    stats = repair_broken_mwts(sentences)
    assert stats["total"] == 0


def test_empty_sentences():
    """Empty input returns zero repairs."""
    stats = repair_broken_mwts([])
    assert stats["total"] == 0


def test_repaired_feats_cleared():
    """Repaired first component gets feats set to None."""
    tokens = make_broken_mwt(3, 4, "quidnam", "nam", "nam", "PART")
    # Give the duplicate some features it shouldn't have after repair
    tokens[1]["feats"] = {"Case": "Nom"}
    sentences = [{"tokens": tokens}]
    repair_broken_mwts(sentences)
    assert tokens[1]["feats"] is None


def test_across_multiple_sentences():
    """Repairs work across multiple sentences."""
    s1 = {"tokens": [
        make_token("1", "word", "word", "NOUN"),
        *make_broken_mwt(2, 3, "etsi", "si", "si", "SCONJ"),
    ]}
    s2 = {"tokens": [
        *make_broken_mwt(1, 2, "nonne", "ne", "ne", "PART"),
        make_token("3", "word", "word", "NOUN"),
    ]}
    stats = repair_broken_mwts([s1, s2])
    assert stats["total"] == 2
    assert s1["tokens"][2]["form"] == "et"
    assert s2["tokens"][1]["form"] == "non"


# --- Token ID validation tests ---

def test_valid_sentence_passes():
    """Sentence with sequential IDs passes validation."""
    tokens = [
        make_token("1", "Roma", "Roma", "PROPN"),
        make_token("2", "aeterna", "aeternus", "ADJ"),
        make_token("3", "est", "sum", "AUX"),
    ]
    sentences = [{"tokens": tokens, "metadata": {"sent_id": "test-1"}}]
    stats = validate_token_ids(sentences)
    assert stats["filtered"] == 0
    assert len(sentences) == 1


def test_valid_sentence_with_mwt_passes():
    """Sentence with correct MWT (sequential IDs) passes validation."""
    tokens = [
        make_token("1", "Caesar", "caesar", "PROPN"),
        *make_correct_mwt(2, 3, "rursusque",
                          "rursus", "rursus", "ADV",
                          "que", "que", "CCONJ"),
        make_token("4", "dixit", "dico", "VERB"),
    ]
    sentences = [{"tokens": tokens, "metadata": {"sent_id": "test-2"}}]
    stats = validate_token_ids(sentences)
    assert stats["filtered"] == 0


def test_skipped_id_filtered():
    """Sentence with skipped token ID is filtered out."""
    tokens = [
        make_token("1", "word1", "word1", "NOUN"),
        make_token("2", "word2", "word2", "NOUN"),
        # token 3 missing
        make_token("4", "word4", "word4", "NOUN"),
    ]
    sentences = [{"tokens": tokens, "metadata": {"sent_id": "bad-1"}}]
    stats = validate_token_ids(sentences)
    assert stats["filtered"] == 1
    assert len(sentences) == 0
    assert "bad-1" in stats["sent_ids"]


def test_duplicate_id_filtered():
    """Sentence with duplicate token IDs (no MWT range) is filtered."""
    tokens = [
        make_token("1", "e", "ex", "ADP"),
        make_token("3", "publica", "publicus", "ADJ"),
        make_token("3", "publica", "publicus", "ADJ"),
        make_token("4", "nominis", "nomen", "NOUN"),
    ]
    sentences = [{"tokens": tokens, "metadata": {"sent_id": "bad-2"}}]
    stats = validate_token_ids(sentences)
    assert stats["filtered"] == 1


def test_catastrophic_id_jump_filtered():
    """Sentence with ID jump (e.g., 7→50) is filtered."""
    tokens = [
        make_token("1", "non", "non", "PART"),
        make_token("2", "illa", "ille", "DET"),
        make_token("50", "in", "in", "ADP"),
        make_token("4", "arte", "ars", "NOUN"),
    ]
    sentences = [{"tokens": tokens, "metadata": {"sent_id": "bad-3"}}]
    stats = validate_token_ids(sentences)
    assert stats["filtered"] == 1


def test_mixed_valid_and_invalid():
    """Only invalid sentences are filtered; valid ones remain."""
    good = {"tokens": [
        make_token("1", "Roma", "Roma", "PROPN"),
        make_token("2", "est", "sum", "AUX"),
    ], "metadata": {"sent_id": "good"}}
    bad = {"tokens": [
        make_token("1", "word", "word", "NOUN"),
        make_token("3", "dup", "dup", "NOUN"),
        make_token("3", "dup", "dup", "NOUN"),
    ], "metadata": {"sent_id": "bad"}}
    sentences = [good, bad]
    stats = validate_token_ids(sentences)
    assert stats["filtered"] == 1
    assert len(sentences) == 1
    assert sentences[0]["metadata"]["sent_id"] == "good"


def test_id_not_starting_at_1_filtered():
    """Sentence with first token ID != 1 is filtered."""
    tokens = [
        make_token("2", "word", "word", "NOUN"),
        make_token("3", "word", "word", "NOUN"),
    ]
    sentences = [{"tokens": tokens, "metadata": {"sent_id": "bad-4"}}]
    stats = validate_token_ids(sentences)
    assert stats["filtered"] == 1


def test_mwt_repair_then_validation_chain():
    """MWT repair + validation works as a pipeline: repaired sentences pass validation."""
    # A broken MWT that repair_broken_mwts will fix
    tokens = [
        make_token("1", "word", "word", "NOUN"),
        *make_broken_mwt(2, 3, "etsi", "si", "si", "SCONJ"),
        make_token("4", "word", "word", "NOUN"),
    ]
    sentences = [{"tokens": tokens, "metadata": {"sent_id": "repaired"}}]

    repair_broken_mwts(sentences)
    stats = validate_token_ids(sentences)

    assert stats["filtered"] == 0
    assert len(sentences) == 1


# --- Runner ---

def run_all_tests():
    """Run all test functions and report results."""
    test_functions = [
        v for k, v in sorted(globals().items())
        if k.startswith("test_") and callable(v)
    ]

    passed = 0
    failed = 0

    for test in test_functions:
        try:
            test()
            passed += 1
            print(f"  PASS  {test.__name__}")
        except Exception as e:
            failed += 1
            print(f"  FAIL  {test.__name__}: {e}")

    print(f"\n{passed} passed, {failed} failed, {passed + failed} total")
    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
