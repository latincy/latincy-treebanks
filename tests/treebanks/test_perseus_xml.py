"""Tests for the Perseus-XML -> UD converter (Harrington/AGLDT).

Promotes the validated spike (exploration/harrington/convert_spike.py) to
tested production code. Task 1: morphology (9-char postag -> UPOS + FEATS).
"""

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from treebanks.perseus_xml import (
    OBSERVED_BASES,
    assert_contiguous_ids,
    assert_no_cycles,
    assert_single_root,
    convert_file,
    convert_sentence,
    convert_tree_to_conllu,
    map_relation,
    parse_postag,
    refine_adnominal,
    strip_suffix,
)

DATA = Path(__file__).parent / "data" / "res_gestae.harrington.tb.xml"


def load_sentence(sent_id):
    """Return the <sentence> element with the given id from the fixture."""
    root = ET.parse(DATA).getroot()
    for s in root.findall(".//sentence"):
        if s.get("id") == str(sent_id):
            return s
    raise KeyError(f"sentence {sent_id} not found")


def by_form(toks, form):
    matches = [t for t in toks if t["form"] == form]
    assert len(matches) == 1, f"expected exactly one {form!r}, got {len(matches)}"
    return matches[0]


@pytest.mark.parametrize(
    "tag,lemma,upos,feats",
    [
        # Noun: res (Gen Fem Sing)
        ("n-s---fg-", "res", "NOUN", {"Case": "Gen", "Gender": "Fem", "Number": "Sing"}),
        # Finite verb: 3sg perfect indicative active
        # UD v2: perfect tense = Tense=Past + Aspect=Perf (not Tense=Perf)
        (
            "v3sria---",
            "subicio",
            "VERB",
            {
                "Aspect": "Perf",
                "Mood": "Ind",
                "Number": "Sing",
                "Person": "3",
                "Tense": "Past",
                "VerbForm": "Fin",
                "Voice": "Act",
            },
        ),
        # Perfect passive participle: Gen Fem Plur.
        # UD v2: non-finite perfect = Aspect=Perf only (no Tense — tense is
        # contextual for non-finite forms; Tense=Perf is not a valid UD value).
        (
            "v-prppfg-",
            "gero",
            "VERB",
            {
                "Aspect": "Perf",
                "Case": "Gen",
                "Gender": "Fem",
                "Number": "Plur",
                "VerbForm": "Part",
                "Voice": "Pass",
            },
        ),
        # Finite imperfect: Tense=Past + Aspect=Imp
        (
            "v3siia---",
            "sum",
            "VERB",
            {"Aspect": "Imp", "Mood": "Ind", "Number": "Sing", "Person": "3",
             "Tense": "Past", "VerbForm": "Fin", "Voice": "Act"},
        ),
        # Finite future perfect: Tense=Fut + Aspect=Perf
        (
            "v3stia---",
            "facio",
            "VERB",
            {"Aspect": "Perf", "Mood": "Ind", "Number": "Sing", "Person": "3",
             "Tense": "Fut", "VerbForm": "Fin", "Voice": "Act"},
        ),
        # Finite present: Tense=Pres + Aspect=Imp (consensus: 6/7 sources mark
        # Aspect=Imp on present finite verbs; the converter must too).
        (
            "v3spia---",
            "amo",
            "VERB",
            {"Aspect": "Imp", "Mood": "Ind", "Number": "Sing", "Person": "3",
             "Tense": "Pres", "VerbForm": "Fin", "Voice": "Act"},
        ),
        # Finite future (simple): Tense=Fut + Aspect=Imp
        (
            "v3sfia---",
            "amo",
            "VERB",
            {"Aspect": "Imp", "Mood": "Ind", "Number": "Sing", "Person": "3",
             "Tense": "Fut", "VerbForm": "Fin", "Voice": "Act"},
        ),
        # Finite pluperfect: Tense=Pqp + Aspect=Perf
        (
            "v3slia---",
            "amo",
            "VERB",
            {"Aspect": "Perf", "Mood": "Ind", "Number": "Sing", "Person": "3",
             "Tense": "Pqp", "VerbForm": "Fin", "Voice": "Act"},
        ),
        # Present active participle (Number=Sing at pos 2): Aspect=Imp, no Tense
        (
            "v-sppa---",
            "amo",
            "VERB",
            {"Aspect": "Imp", "Number": "Sing", "VerbForm": "Part", "Voice": "Act"},
        ),
        # Future active participle (Number=Sing at pos 2): Aspect=Prosp, no Tense
        (
            "v-sfpa---",
            "amo",
            "VERB",
            {"Aspect": "Prosp", "Number": "Sing", "VerbForm": "Part", "Voice": "Act"},
        ),
        # Adjective with positive degree (position 9 = 'p') -> degree unmarked
        ("a-s---mgp", "Romanus", "ADJ", {"Case": "Gen", "Gender": "Masc", "Number": "Sing"}),
        # Preposition
        ("r--------", "in", "ADP", {}),
        # Punctuation
        ("u--------", "punc", "PUNCT", {}),
        # 'c' POS resolves by lemma: coordinating vs subordinating
        ("c--------", "et", "CCONJ", {}),
        ("c--------", "cum", "SCONJ", {}),
    ],
)
def test_parse_postag(tag, lemma, upos, feats):
    u, f = parse_postag(tag, lemma)
    assert u == upos
    assert f == feats


# --- Task 2: relation -> deprel ----------------------------------------------

def test_relation_map_covers_all_observed():
    """Coverage contract: every Harrington base seen in the corpus maps."""
    unmapped = [b for b in OBSERVED_BASES if map_relation(b, upos="NOUN") is None]
    assert unmapped == [], f"unmapped relation bases: {unmapped}"


def test_map_relation_returns_none_for_unknown():
    assert map_relation("TOTALLY-MADE-UP", upos="NOUN") is None


@pytest.mark.parametrize(
    "base,upos,dep",
    [
        # core args
        ("N-SUBJ", "NOUN", "nsubj"),
        ("A-SUBJ", "NOUN", "nsubj"),            # acc subject of infinitive
        ("N-PRED", "NOUN", "nsubj"),            # predicate nom (copula debt: see module)
        ("A-DO", "NOUN", "obj"),
        ("A-INTOBJ", "NOUN", "obj"),            # internal/cognate object
        ("D-IO", "NOUN", "obl:arg"),           # governed dative -> obl:arg (v3.10.12)
        # datives
        ("D-INTER", "NOUN", "obl:arg"),
        ("D-REFER", "NOUN", "obl"),
        ("D-POSS", "NOUN", "nmod"),
        ("D-AGENT", "NOUN", "obl:agent"),
        # genitives -> nmod
        ("G-POSS", "NOUN", "nmod"),
        ("G-PART", "NOUN", "nmod"),
        ("G-OBJEC", "NOUN", "nmod"),
        ("G-DESC", "NOUN", "nmod"),
        # ablatives -> obl
        ("AB-MEANS", "NOUN", "obl"),
        ("AB-LOCAT", "NOUN", "obl"),
        ("AB-SEPAR", "NOUN", "obl"),
        ("AB-RESPECT", "NOUN", "obl"),
        ("AB-PRICE", "NOUN", "obl"),
        ("AB-AGENT", "NOUN", "obl:agent"),
        ("AB-ABSOL", "VERB", "advcl"),          # ablative absolute -> clause
        # accusative adverbials + locative
        ("A-ORIENT", "NOUN", "obl"),
        ("A-EXTENT", "NOUN", "obl"),
        ("A-ADVERB", "ADV", "advmod"),
        ("A-PRED", "ADJ", "xcomp"),
        ("L-LOCAT", "NOUN", "obl"),
        # relative clauses
        ("ADJ-RC", "VERB", "acl:relcl"),
        ("ADJ-RC_SBJ", "VERB", "acl:relcl"),
        ("ADJ-RC_OBJ", "VERB", "acl:relcl"),
        ("ADJ-RCCHAR", "VERB", "acl:relcl"),
        # adverbs vs adverbial clauses
        ("ADV", "ADV", "advmod"),
        ("ADV-COMPAR", "ADV", "advmod"),
        ("ADV-TEMPOR", "ADV", "advmod"),
        ("ADV-PURP", "VERB", "advcl"),
        ("ADV-CAUSAL", "VERB", "advcl"),
        ("ADV-RESULT", "VERB", "advcl"),
        ("ADV-CONCESS", "VERB", "advcl"),
        ("ADV-PROTAS", "VERB", "advcl"),
        ("ADV-RCPURP", "VERB", "advcl"),
        ("ADV-CIRCUMS", "VERB", "advcl"),
        # nominal/substantive clauses
        ("NOM-INDSTAT", "VERB", "ccomp"),
        ("NOM-INDSTAT_OBJ", "VERB", "ccomp"),
        ("NOM-INDSTAT_SBJ", "VERB", "csubj"),
        ("NOM-SUBST_OBJ", "VERB", "ccomp"),
        ("NOM-SUBST_SUBJ", "VERB", "csubj"),
        ("INF-COMP", "VERB", "xcomp"),
        # ATR refined by child UPOS: adjectival -> amod, nominal -> nmod
        ("ATR", "ADJ", "amod"),
        ("ATR", "NUM", "amod"),
        ("ATR", "DET", "amod"),
        ("ATR", "NOUN", "nmod"),
        ("ATR", "PROPN", "nmod"),
        ("ATR", "PRON", "nmod"),
        # structural / aux
        ("APOS", "NOUN", "appos"),
        ("COORD", "CCONJ", "cc"),
        ("PRED", "VERB", "root"),
        ("AuxP", "ADP", "case"),
        ("AuxC", "SCONJ", "mark"),
        ("AuxV", "AUX", "aux"),
        ("AuxX", "PUNCT", "punct"),
        ("AuxK", "PUNCT", "punct"),
        ("AuxG", "PUNCT", "punct"),
        ("AuxY", "ADV", "advmod"),
    ],
)
def test_map_relation(base, upos, dep):
    assert map_relation(base, upos=upos) == dep


# --- Task 2b: full-corpus families + role-suffix normalization ----------------

@pytest.mark.parametrize(
    "base,dep",
    [
        # mood-marked main predicates -> root (root logic demotes non-roots)
        ("PRED-HORT", "root"),
        ("PRED-POTENT", "root"),
        ("PRED-DELIB", "root"),
        ("PRED-OPT", "root"),
        ("PRED-DELIB_OBJ", "root"),
        # nominal / direct-speech clauses: role decides ccomp vs csubj
        ("NOM-DIRSTAT", "ccomp"),
        ("NOM-DIRSTAT_OBJ", "ccomp"),
        ("NOM-DIRSTAT_SBJ", "csubj"),
        ("NOM-DIRSTAT_SUBJ", "csubj"),
        ("NOM-INDQUES", "ccomp"),
        ("NOM-INDQUES_SUBJ", "csubj"),
        ("NOM-FEARCL_OBJ", "ccomp"),
        ("NOM-DS-HORT_OBJ", "ccomp"),
        ("NOM-DS-POTENT_OBJ", "ccomp"),
        ("NOM-SUBST_SBJ", "csubj"),
        # relative clauses (all subtypes / gap roles) -> acl:relcl
        ("ADJ-RCINDSTAT", "acl:relcl"),
        ("ADJ-RCCHAR_OBJ", "acl:relcl"),
        ("ADJ-RC_SUBJ", "acl:relcl"),
        ("ADJ-RC_PRED", "acl:relcl"),
        # parentheticals / interjections
        ("PARENTH", "parataxis"),
        ("INTRJ", "discourse"),
        ("INTERJ", "discourse"),
        # genitive functions -> nmod
        ("G-CHAR", "nmod"),
        ("G-CHARGE", "nmod"),
        ("G-MATER", "nmod"),
        ("G-VALUE", "nmod"),
        # adverbial clauses -> advcl
        ("ADV-CONSEC", "advcl"),
        ("ADV-PROVISO", "advcl"),
        ("ADV-RCRESULT", "advcl"),
        ("ADV-RCCONDIT", "advcl"),
        # accusative/dative adverbials
        ("A-RESPECT", "obl"),
        ("D-PURP", "obl"),
        # infinitive constructions
        ("INF-PURP", "advcl"),
        ("INF-COMP_OBJ", "xcomp"),       # role suffix stripped to INF-COMP
        # Prague / typo bleed
        ("SBJ", "nsubj"),
        ("OBJ", "obj"),
        ("N-SBJ", "nsubj"),
        ("PNOM", "nsubj"),
        # redundant role suffix on an already-functional base -> strip it
        ("A-DO_OBJ", "obj"),
        ("A-ORIENT_OBJ", "obl"),
        ("N-SUBJ_OBJ", "nsubj"),
    ],
)
def test_map_relation_families(base, dep):
    assert map_relation(base, upos="NOUN") == dep


def test_relative_clause_role_suffix_does_not_break_subject_base():
    # N-SUBJ must stay nsubj (its trailing 'SUBJ' is not a role suffix)
    assert map_relation("N-SUBJ", upos="NOUN") == "nsubj"


def test_known_noise_still_unmapped():
    # genuine garbage stays None (caller emits `dep` / drops); we don't guess.
    for junk in ("BASIC", "UNDEFINED", "adverbial clause", "dative_PRED"):
        assert map_relation(junk, upos="NOUN") is None


@pytest.mark.parametrize(
    "rel,base,suffix",
    [
        ("A-DO", "A-DO", ""),
        ("AB-MANN_CO", "AB-MANN", "CO"),
        ("G-POSS_AP", "G-POSS", "AP"),
        # stacked projection suffixes -> strip all; keep the OUTERMOST marker
        ("A-DO_AP_CO", "A-DO", "CO"),
        ("N-SUBJ_AP_CO", "N-SUBJ", "CO"),
        # role suffixes are NOT projection suffixes -> untouched
        ("ADJ-RC_SBJ", "ADJ-RC_SBJ", ""),
    ],
)
def test_strip_suffix(rel, base, suffix):
    assert strip_suffix(rel) == (base, suffix)


def test_aukx_typo_maps_to_punct():
    assert map_relation("AukX", upos="PUNCT") == "punct"


# --- determiner / numeral refinement (corpus-consistency: det/nummod) ----------

@pytest.mark.parametrize(
    "lemma,upos,base,expected",
    [
        # adnominal determiners -> DET / det
        ("hic", "PRON", "ATR", ("DET", "det")),
        ("ille", "ADJ", "ATR", ("DET", "det")),
        ("ipse", "PRON", "ATR", ("DET", "det")),
        ("omnis", "ADJ", "ATR", ("DET", "det")),
        ("suus", "ADJ", "ATR", ("DET", "det")),
        ("qui", "PRON", "ATR", ("DET", "det")),       # adnominal qui ("qua re")
        ("nullus", "ADJ", "ATR", ("DET", "det")),
        ("idem", "PRON", "ATR", ("DET", "det")),
        # adnominal numeral -> nummod (UPOS unchanged)
        ("duo", "NUM", "ATR", ("NUM", "nummod")),
        # NOT adnominal: substantive pronoun keeps its analysis (no override)
        ("hic", "PRON", "N-SUBJ", None),
        ("ipse", "PRON", "A-DO", None),
        # adnominal non-determiner adjective: unchanged (stays amod via map)
        ("bonus", "ADJ", "ATR", None),
        # determiner lemma but heading a relative clause: not adnominal -> no override
        ("qui", "PRON", "ADJ-RC", None),
    ],
)
def test_refine_adnominal(lemma, upos, base, expected):
    assert refine_adnominal(lemma, upos, base) == expected


# --- Task 3: coordination / apposition / copula restructure -------------------

def test_coordination_first_conjunct_head():
    """Res Gestae sent 2: 'privato consilio et privata impensa'.

    Prague: consilio + impensa both attach to the coordinator 'et' (COORD),
    which attaches to the verb 'comparavi'. UD: consilio is the obl head,
    impensa is a conj of consilio, et is cc of impensa.
    """
    toks = convert_sentence(load_sentence(2))
    consilio = by_form(toks, "consilio")
    impensa = by_form(toks, "impensa")
    et = by_form(toks, "et")
    comparavi = by_form(toks, "comparavi")

    # first conjunct takes the coordinator's attachment + the shared function
    assert consilio["head"] == comparavi["id"]
    assert consilio["deprel"] == "obl"          # AB-MANN base -> obl
    # later conjunct chains to the first
    assert impensa["head"] == consilio["id"]
    assert impensa["deprel"] == "conj"
    # coordinator attaches to the following conjunct with cc
    assert et["deprel"] == "cc"
    assert et["head"] == impensa["id"]
    # shared modifier 'privato' stays on its own conjunct
    assert by_form(toks, "privato")["head"] == consilio["id"]


def test_copula_inversion():
    """Res Gestae sent 9: '... fuerunt circiter quingenta'.

    Prague: 'fuerunt' (esse) is PRED/root; 'quingenta' is N-PRED of fuerunt;
    'Millia' is N-SUBJ of fuerunt. UD: the predicate 'quingenta' becomes root,
    'fuerunt' becomes cop, 'Millia' becomes nsubj of the predicate.
    """
    toks = convert_sentence(load_sentence(9))
    quingenta = by_form(toks, "quingenta")
    fuerunt = by_form(toks, "fuerunt")
    millia = by_form(toks, "Millia")

    assert quingenta["head"] == 0 and quingenta["deprel"] == "root"
    assert fuerunt["head"] == quingenta["id"] and fuerunt["deprel"] == "cop"
    assert millia["head"] == quingenta["id"] and millia["deprel"] == "nsubj"


def test_preposition_inverted_under_its_noun():
    """Res Gestae sent 9: '... sub sacramento meo ...'.

    Prague: the preposition 'sub' (AuxP) heads 'sacramento'. UD: 'sacramento'
    takes the preposition's attachment and 'sub' hangs on it as `case`.
    """
    toks = convert_sentence(load_sentence(9))
    sub = by_form(toks, "sub")
    sacramento = by_form(toks, "sacramento")
    assert sub["head"] == sacramento["id"] and sub["deprel"] == "case"
    assert sacramento["head"] != sub["id"] and sacramento["deprel"] == "obl"
    assert by_form(toks, "meo")["head"] == sacramento["id"]


def test_subordinator_inverted_under_its_clause():
    """Res Gestae sent 11: '... praeter eas, si quae minores quam triremes fuerunt'.

    'si' (AuxC) must hang on its clause head as `mark`, and the clause head takes
    the subordinator's attachment; 'praeter eas' inverts like any PP.
    """
    toks = convert_sentence(load_sentence(11))
    si = by_form(toks, "si")
    minores = by_form(toks, "minores")
    assert si["head"] == minores["id"] and si["deprel"] == "mark"
    assert minores["deprel"] == "advcl" and minores["head"] != si["id"]
    praeter, eas = by_form(toks, "praeter"), by_form(toks, "eas")
    assert praeter["head"] == eas["id"] and praeter["deprel"] == "case"
    assert eas["head"] == by_form(toks, "cepi")["id"]


def test_no_function_word_heads_content_in_fixture():
    """After the restructure no `case`/`mark` token governs a content word."""
    content = {"NOUN", "PROPN", "PRON", "ADJ", "NUM", "DET", "VERB", "AUX"}
    for tl in convert_file(DATA):
        toks = list(tl)
        by_id = {t["id"]: t for t in toks}
        for t in toks:
            head = by_id.get(t["head"])
            if head and head["deprel"] in ("case", "mark"):
                assert t["upos"] not in content, (tl.metadata["sent_id"], t["form"], head["form"])


@pytest.mark.parametrize("sent_id", [1, 2, 3, 4, 5, 9, 10, 20, 30])
def test_convert_sentence_is_valid_tree(sent_id):
    toks = convert_sentence(load_sentence(sent_id))
    assert_single_root(toks)
    assert_no_cycles(toks)
    assert_contiguous_ids(toks)


# sentences containing artificial="elliptic" nodes (parenthesised reconstructions)
@pytest.mark.parametrize("sent_id", [5, 31, 34, 40, 41, 43, 46, 50, 104])
def test_artificial_nodes_dropped(sent_id):
    """Elided/artificial nodes ((creavit), [ ], [0], (quam)) are not real surface
    tokens — they must be removed and the tree renumbered + kept valid."""
    toks = convert_sentence(load_sentence(sent_id))
    bad = [t["form"] for t in toks if t["form"][:1] in ("(", "[")]
    assert bad == [], f"artificial tokens leaked: {bad}"
    assert_single_root(toks)
    assert_no_cycles(toks)
    assert_contiguous_ids(toks)


# --- Task 4: file driver + CoNLL-U emission ----------------------------------

def test_convert_tree_to_conllu_shape():
    toks = convert_sentence(load_sentence(2))
    tl = convert_tree_to_conllu(toks, "res_gestae@2", "privato consilio et")
    assert tl.metadata["sent_id"] == "res_gestae@2"
    assert tl.metadata["text"] == "privato consilio et"
    lines = [l for l in tl.serialize().splitlines() if l and not l.startswith("#")]
    # every data row has all 10 CoNLL-U columns
    assert all(len(l.split("\t")) == 10 for l in lines)


def test_convert_file_counts():
    sents = convert_file(DATA)
    assert len(sents) == 116
    # 3038 raw words - 65 artificial (elliptic) nodes dropped = 2973
    assert sum(len(tl) for tl in sents) == 2973


def test_convert_file_all_valid_trees():
    for tl in convert_file(DATA):
        toks = list(tl)
        assert_single_root(toks)
        assert_no_cycles(toks)
        assert_contiguous_ids(toks)


def test_convert_file_dep_fallthroughs_are_known_noise():
    # `dep` survivors: 'Flaminium' (truncated 'Aux' relation, sent 59) and
    # 'regis' (promoted dependent of an elided node whose own relation was
    # unmapped, so it inherits `dep`). The '[ ]' lacuna is dropped (artificial).
    dep = [t["form"] for tl in convert_file(DATA) for t in tl if t["deprel"] == "dep"]
    assert sorted(dep) == ["Flaminium", "regis"]


def test_gapping_produces_orphan():
    # Res Gestae sent 5 has an elided predicate '(creavit)' with two dependents;
    # dropping it must promote one and mark the other `orphan` (UD gapping).
    toks = convert_sentence(load_sentence(5))
    assert any(t["deprel"] == "orphan" for t in toks)
    assert all(t["form"][:1] not in ("(", "[") for t in toks)


def test_convert_file_sent_ids_unique_and_prefixed():
    sents = convert_file(DATA)
    ids = [tl.metadata["sent_id"] for tl in sents]
    assert len(ids) == len(set(ids))
    assert all(i.startswith("res_gestae.harrington@") for i in ids)


def test_convert_file_reports_drops():
    dropped = []
    sents = convert_file(DATA, dropped=dropped)
    # Res Gestae converts cleanly: 116 kept, nothing dropped.
    assert len(sents) == 116
    assert dropped == []
