"""Perseus-XML (Harrington) -> UD CoNLL-U converter.

Promoted from the validated spike (exploration/harrington/convert_spike.py).
Built TDD, task-by-task per docs/plans/2026-06-10-harrington-aldt-v311-integration.md.

Pipeline: parse_postag (morphology) -> map_relation (relation -> deprel, with
role-suffix/family dispatch) -> convert_sentence (coordination/apposition/copula
restructure) -> convert_file (CoNLL-U emission with tree-validity drops).

Perseus 9-position tag layout::

    0  part of speech
    1  person
    2  number
    3  tense
    4  mood        (finite mood OR non-finite verb form)
    5  voice
    6  gender
    7  case
    8  degree

Positive degree (position 8 = 'p') is left UNMARKED, matching the UD-Perseus
convention (we do not fill Degree=Pos).
"""

import re
import xml.etree.ElementTree as ET
from collections import OrderedDict, defaultdict
from pathlib import Path

from conllu import TokenList

# --- position 0: part of speech -> UPOS --------------------------------------
POS2UPOS = {
    "n": "NOUN", "v": "VERB", "a": "ADJ", "d": "ADV", "c": "CCONJ",
    "r": "ADP", "p": "PRON", "m": "NUM", "i": "INTJ", "e": "INTJ",
    "u": "PUNCT", "-": "X", "": "X",
}

# 'c'-tagged tokens split by lemma: coordinating -> CCONJ, else -> SCONJ.
CCONJ_LEMMAS = {
    "et", "-que", "que", "atque", "ac", "aut", "vel", "-ve", "ve",
    "nec", "neque", "sed", "autem", "nam", "enim", "at",
}

# --- positional feature tables -----------------------------------------------
PERSON = {"1": "1", "2": "2", "3": "3"}
NUM = {"s": "Sing", "p": "Plur"}
MOOD = {"i": "Ind", "s": "Sub", "m": "Imp"}            # finite moods only
VERBFORM = {"n": "Inf", "p": "Part", "d": "Ger", "g": "Gdv"}  # non-finite forms


def _decode_tense_aspect(tense_char, is_finite, feats):
    """Set Tense and/or Aspect on feats from a Perseus tense position char.

    UD v2 distinguishes tense (Pres/Past/Fut/Pqp) from aspect (Imp/Perf/Prosp).
    For finite forms: perfect → Tense=Past+Aspect=Perf; imperfect → Tense=Past+Aspect=Imp.
    For non-finite forms (Part/Inf): tense is contextual — encode aspect only.
    """
    if is_finite:
        # Tense+Aspect per the LatinCy consensus (6/7 sources mark Aspect on
        # finite verbs; present/future = Imp, perfect/futperf/pluperf = Perf).
        if tense_char == "p":
            feats["Tense"] = "Pres"; feats["Aspect"] = "Imp"
        elif tense_char == "i":
            feats["Tense"] = "Past"; feats["Aspect"] = "Imp"
        elif tense_char == "r":
            feats["Tense"] = "Past"; feats["Aspect"] = "Perf"
        elif tense_char == "f":
            feats["Tense"] = "Fut"; feats["Aspect"] = "Imp"
        elif tense_char == "t":
            feats["Tense"] = "Fut"; feats["Aspect"] = "Perf"
        elif tense_char == "l":
            feats["Tense"] = "Pqp"; feats["Aspect"] = "Perf"
    else:
        # Non-finite: aspect only, no absolute tense
        if tense_char in ("i", "p"):
            feats["Aspect"] = "Imp"
        elif tense_char in ("r", "t", "l"):
            feats["Aspect"] = "Perf"
        elif tense_char == "f":
            feats["Aspect"] = "Prosp"
VOICE = {"a": "Act", "p": "Pass", "d": "Act"}          # deponent surface -> Act
GENDER = {"m": "Masc", "f": "Fem", "n": "Neut"}
CASE = {"n": "Nom", "g": "Gen", "d": "Dat", "a": "Acc", "b": "Abl",
        "v": "Voc", "l": "Loc"}
DEGREE = {"c": "Cmp", "s": "Sup"}                      # positive ('p') omitted


def parse_postag(tag, lemma):
    """Decode a Perseus 9-char postag into ``(upos, feats)``.

    Args:
        tag: The Perseus morphological code (padded/truncated to 9 chars).
        lemma: Surface lemma, used to disambiguate 'c' POS into CCONJ vs SCONJ.

    Returns:
        ``(upos, feats)`` where ``upos`` is a UD UPOS string and ``feats`` is a
        ``dict`` of UD morphological features (empty for featureless tokens).
    """
    t = (tag + "---------")[:9]
    p = t[0]
    upos = POS2UPOS.get(p, "X")
    if p == "c":
        upos = "CCONJ" if lemma.lower() in CCONJ_LEMMAS else "SCONJ"

    feats = {}
    if PERSON.get(t[1]):
        feats["Person"] = PERSON[t[1]]
    if NUM.get(t[2]):
        feats["Number"] = NUM[t[2]]
    m = t[4]
    is_finite = m in MOOD
    if is_finite:
        feats["Mood"] = MOOD[m]
        feats["VerbForm"] = "Fin"
    elif m in VERBFORM:
        feats["VerbForm"] = VERBFORM[m]
    if t[3] != "-":
        _decode_tense_aspect(t[3], is_finite, feats)
    if p == "v" and VOICE.get(t[5]):
        feats["Voice"] = VOICE[t[5]]
    if GENDER.get(t[6]):
        feats["Gender"] = GENDER[t[6]]
    if CASE.get(t[7]):
        feats["Case"] = CASE[t[7]]
    if DEGREE.get(t[8]):
        feats["Degree"] = DEGREE[t[8]]
    return upos, feats


# =============================================================================
# Task 2: Harrington relation label -> UD deprel
# =============================================================================
# Harrington encodes the case-FUNCTION in the relation label (richer than UD),
# so the map is mostly deterministic many-to-one. We map the BASE label (after
# stripping the `_CO`/`_AP` coordination/apposition projection suffixes; the
# member's own deprel comes from this base — the conj/appos attachment itself is
# applied by the Task-3 restructure).
#
# Canonical AGLDT (the Prague SBJ/OBJ/ATR/ADV/PNOM scheme) is intentionally NOT
# handled here: it is already in-corpus as UD_Latin-Perseus (see the plan's
# AUDIT section), and its PNOM/COORD/ExD require copula/coordination
# restructuring rather than relabeling.
#
# KNOWN LIMITATION (copula): `N-PRED` (predicate nominative) is flat-mapped to
# `nsubj` here, mirroring the spike. UD-correct handling would restructure the
# predicate to `root` with the copula as `cop` (the Harrington twin of Prague
# PNOM). Deferred to the Task-3 recursive transform.

REL2DEP = {
    # --- predicate / root ---
    "PRED": "root",
    # --- subjects ---
    "N-SUBJ": "nsubj",
    "A-SUBJ": "nsubj",          # accusative subject of an infinitive
    "N-PRED": "nsubj",          # predicate nominative (copula debt — see above)
    # --- objects ---
    "A-DO": "obj",              # accusative direct object
    "A-INTOBJ": "obj",          # internal / cognate object
    "D-IO": "obl:arg",          # dative indirect object → obl:arg (Latin
                                # indirective alignment: governed dative recipients
                                # are obl:arg, not iobj — UD-Latin convention, and
                                # consistent with the ~4,397 recipient-as-obl:arg
                                # annotations across the other treebanks. iobj is
                                # reserved for the double-accusative person-object
                                # and is assigned solely by reinstate_oblique_args()
                                # Path A. (v3.10.12)
    # --- dative functions ---
    "D-INTER": "obl:arg",       # dative of interest, argumental
    "D-REFER": "obl",           # dative of reference
    "D-POSS": "nmod",           # dative of possession
    "D-AGENT": "obl:agent",     # dative of agent (with gerundive)
    # --- genitive functions -> nmod (UD collapses the distinctions) ---
    "G-POSS": "nmod",
    "G-PART": "nmod",
    "G-OBJEC": "nmod",
    "G-DESC": "nmod",
    "G-CHARG": "nmod",
    "G-CHAR": "nmod",
    "G-CHARGE": "nmod",         # genitive of the charge (legal)
    "G-MATER": "nmod",          # genitive of material
    "G-VALUE": "nmod",          # genitive of value/price
    "G-INDEFV": "nmod",
    # --- ablative functions -> obl (UD collapses the distinctions) ---
    "AB-LOCAT": "obl",
    "AB-MEANS": "obl",
    "AB-MANN": "obl",
    "AB-CAUSE": "obl",
    "AB-ACCOMP": "obl",
    "AB-ORIENT": "obl",
    "AB-COMPAR": "obl",
    "AB-SEPAR": "obl",
    "AB-RESPECT": "obl",
    "AB-PRICE": "obl",
    "AB-DEGDIF": "obl",         # ablative of degree of difference
    "AB-DECRIP": "obl",         # (Harrington 'description' ablative; rare)
    "AB-ABSOL": "advcl",        # ablative absolute -> subordinate clause
    "AB-AGENT": "obl:agent",
    # --- accusative adverbials + locative ---
    "A-ORIENT": "obl",          # accusative of goal / orientation
    "A-EXTENT": "obl",          # extent of space/time
    "A-RESPECT": "obl",         # accusative of respect (Greek accusative)
    "A-ADVERB": "advmod",       # adverbial accusative
    "A-PRED": "xcomp",          # predicative accusative
    "L-LOCAT": "obl",           # locative
    "D-PURP": "obl",            # dative of purpose (double dative)
    # --- attributes (ATR refined by child UPOS in map_relation) ---
    "ATR": "amod",
    # --- adverbs (single-word modifiers) ---
    "ADV": "advmod",
    "ADV-COMPAR": "advmod",
    "ADV-TEMPOR": "advmod",
    # --- adverbial CLAUSES ---
    "ADV-PURP": "advcl",
    "ADV-CAUSAL": "advcl",
    "ADV-RESULT": "advcl",
    "ADV-CONCESS": "advcl",
    "ADV-PROTAS": "advcl",      # protasis of a conditional
    "ADV-RCPURP": "advcl",      # relative clause of purpose
    "ADV-CIRCUMS": "advcl",     # circumstantial clause
    # --- relative clauses ---
    "ADJ-RC": "acl:relcl",
    "ADJ-RCCHAR": "acl:relcl",  # relative clause of characteristic
    "ADJ-RC_SBJ": "acl:relcl",
    "ADJ-RC_OBJ": "acl:relcl",
    # --- nominal / substantive clauses ---
    "NOM-INDSTAT": "ccomp",         # indirect statement
    "NOM-INDSTAT_OBJ": "ccomp",
    "NOM-INDSTAT_SBJ": "csubj",
    "NOM-DIRSTAT_OBJ": "ccomp",     # direct statement as object
    "NOM-INDQUES_OBJ": "ccomp",     # indirect question as object
    "NOM-SUBST_OBJ": "ccomp",       # substantive clause as object
    "NOM-SUBST_SUBJ": "csubj",      # substantive clause as subject
    "INF-COMP": "xcomp",            # complementary infinitive
    # --- vocative ---
    "V-VOC": "vocative",
    # --- discourse-level ---
    "INTRJ": "discourse",       # interjection
    "INTERJ": "discourse",      # (spelling variant)
    "PARENTH": "parataxis",     # parenthetical clause
    # --- Prague / typo bleed (bare analytical labels in a few files) ---
    "SBJ": "nsubj",
    "OBJ": "obj",
    "N-SBJ": "nsubj",           # typo for N-SUBJ
    "PNOM": "nsubj",            # Prague predicate nominal (no copula restructure)
    # --- apposition / coordination (structure applied in Task 3) ---
    "APOS": "appos",
    "COORD": "cc",
    # --- Prague auxiliary tags (shared with Harrington) ---
    "AuxP": "case",     # preposition
    "AuxC": "mark",     # subordinating conjunction
    "AuxX": "punct",    # comma
    "AuxK": "punct",    # terminal punctuation
    "AuxG": "punct",    # other graphic punctuation
    "AuxV": "aux",      # auxiliary verb
    "AuxY": "advmod",   # sentence adverbs / particles
    "AuxZ": "advmod",   # emphasizing particles
    "AukX": "punct",    # typo for AuxX (comma)
    # --- ellipsis ---
    "ExD": "orphan",
}

# Coverage contract: the relation bases observed across the full 138-file Latin
# Harrington corpus (pinned SHA in the Task-5 fetch script) that map to a UD
# deprel. The coverage test (test_relation_map_covers_all_observed) fails if any
# of these stops mapping. A small residue of genuinely ambiguous/corrupt labels
# (A-EXCLAM, INF-EXPL/EXCLAM/HIST, ~10 typos) is deliberately excluded and emitted
# as `dep` — 115/140,981 tokens = 0.08%; see the Task-5 conversion report.
OBSERVED_BASES = frozenset({
    "A-ADVERB", "A-DO", "A-DO_OBJ", "A-EXTENT", "A-INTOBJ", "A-ORIENT",
    "A-ORIENT_OBJ", "A-ORIENT_PRED", "A-PRED", "A-RESPECT", "A-SUBJ",
    "AB-ABSOL", "AB-ACCOMP", "AB-AGENT", "AB-CAUSE", "AB-COMPAR",
    "AB-DECRIP", "AB-DEGDIF", "AB-LOCAT", "AB-MANN", "AB-MEANS",
    "AB-ORIENT", "AB-PRICE", "AB-RESPECT", "AB-SEPAR", "ADJ-RC",
    "ADJ-RCCHAR", "ADJ-RCCHAR_OBJ", "ADJ-RCCHAR_PRED", "ADJ-RCCHAR_SBJ",
    "ADJ-RCCHAR_SUBJ", "ADJ-RCINDSTAT", "ADJ-RCINDSTAT_OBJ",
    "ADJ-RCINDSTAT_PRED", "ADJ-RCINDSTAT_SBJ", "ADJ-RCINDSTAT_SUBJ",
    "ADJ-RC_OBJ", "ADJ-RC_PRED", "ADJ-RC_SBJ", "ADJ-RC_SUBJ", "ADJ-RC_VOC",
    "ADV", "ADV-CAUSAL", "ADV-CIRCUMS", "ADV-COMPAR", "ADV-COMPAR_OBJ",
    "ADV-CONCESS", "ADV-CONSEC", "ADV-PROTAS", "ADV-PROTAS_OBJ",
    "ADV-PROVISO", "ADV-PURP", "ADV-PURP_OBJ", "ADV-RCCONDIT", "ADV-RCPURP",
    "ADV-RCPURP_OBJ", "ADV-RCPURP_SBJ", "ADV-RCPURP_SUBJ", "ADV-RCRESULT",
    "ADV-RESULT", "ADV-TEMPOR", "ADV-TEMPOR_SUBJ", "APOS", "ATR", "AukX",
    "AuxC", "AuxG", "AuxK", "AuxP", "AuxV", "AuxX", "AuxY", "COORD",
    "D-AGENT", "D-INTER", "D-IO", "D-POSS", "D-PURP", "D-REFER", "ExD",
    "G-CHAR", "G-CHARGE", "G-DESC", "G-MATER", "G-OBJEC", "G-PART",
    "G-POSS", "G-VALUE", "INF-COMP", "INF-COMP_OBJ", "INF-PURP", "INTERJ",
    "INTRJ", "INTRJ_OBJ", "L-LOCAT", "N-PRED", "N-PRED_PRED", "N-SBJ",
    "N-SUBJ", "N-SUBJ_OBJ", "N-SUBJ_SBJ", "NOM-DIRSTAT", "NOM-DIRSTAT_OBJ",
    "NOM-DIRSTAT_PRED", "NOM-DIRSTAT_SBJ", "NOM-DIRSTAT_SUBJ",
    "NOM-DS-DELIB", "NOM-DS-DELIB_OBJ", "NOM-DS-HORT", "NOM-DS-HORT_OBJ",
    "NOM-DS-HORT_SBJ", "NOM-DS-OPT_OBJ", "NOM-DS-POTENT",
    "NOM-DS-POTENT_OBJ", "NOM-FEARCL_OBJ", "NOM-FEARCL_SBJ", "NOM-INDQUES",
    "NOM-INDQUES_OBJ", "NOM-INDQUES_PRED", "NOM-INDQUES_SBJ",
    "NOM-INDQUES_SUBJ", "NOM-INDSTAT", "NOM-INDSTAT_OBJ",
    "NOM-INDSTAT_PRED", "NOM-INDSTAT_SBJ", "NOM-INDSTAT_SUBJ", "NOM-SUBST",
    "NOM-SUBST_OBJ", "NOM-SUBST_PRED", "NOM-SUBST_SBJ", "NOM-SUBST_SUBJ",
    "OBJ", "PARENTH", "PNOM", "PRED", "PRED-DELIB", "PRED-DELIB_OBJ",
    "PRED-HORT", "PRED-HORT_OBJ", "PRED-OPT", "PRED-POTENT",
    "PRED-POTENT_OBJ", "SBJ", "V-VOC", "V-VOC_OBJ",
})

# UPOS values that take `amod` (adjectival modifier) rather than `nmod` when the
# Harrington relation is the generic attribute `ATR`.
_ADJECTIVAL_UPOS = {"ADJ", "NUM", "DET"}

# Clause gap-role / external-role markers (distinct from the _CO/_AP coordination
# suffixes). For relative clauses they mark the gap role and are ignorable; for
# nominal clauses they mark the clause's external function (subject vs object).
_ROLE_RE = re.compile(r"_(OBJ|SBJ|SUBJ|PRED|VOC)$")

# Infinitive constructions -> UD. Argument/complement infinitives are xcomp;
# purpose is an adverbial clause. (Historical/explanatory infinitives are left
# unmapped — judgment calls flagged in the Task-5 report.)
_INF_MAP = {
    "INF-COMP": "xcomp",
    "INF-PURP": "advcl",
}


def _split_role(base):
    """Split a trailing clause-role marker: ``"NOM-DIRSTAT_OBJ"`` -> ``(core, "OBJ")``."""
    m = _ROLE_RE.search(base)
    return (base[: m.start()], m.group(1)) if m else (base, None)


# UD-Latin determiner lemmas (demonstratives, quantifiers, indefinites,
# possessives, adnominal relative/interrogative). When one of these is in
# ADNOMINAL function (Harrington `ATR`), it is a determiner: UPOS DET, deprel
# `det` — matching the rest of the LatinCy corpus (ITTB/LLCT/PROIEL all use
# `det`/`nummod`; Harrington alone had zero). Personal pronouns (ego/tu) are
# excluded; the ATR gate keeps substantive uses (nsubj/obj) untouched anyway.
DETERMINER_LEMMAS = frozenset({
    # demonstratives / identity
    "hic", "ille", "iste", "is", "idem", "ipse",
    # relative / interrogative (adnominal only — ATR-gated)
    "qui", "quis", "qualis",
    # universal / quantifier
    "omnis", "cunctus", "universus", "totus", "uterque", "neuter", "ambo",
    # negative / indefinite
    "ullus", "nullus", "nonnullus", "alius", "alter", "ceterus", "reliquus",
    "unus", "solus", "quidam", "aliqui", "aliquis", "quisque", "quilibet",
    "quivis", "quisquam", "plerusque", "tantus", "talis", "tot",
    # possessives
    "meus", "tuus", "suus", "noster", "uester", "vester",
})


def refine_adnominal(lemma, upos, base):
    """Determiner / numeral refinement for adnominal (`ATR`) tokens.

    Returns an ``(upos, deprel)`` override, or ``None`` to leave the token as
    the relation map decided. Only fires for ``ATR`` (adnominal modifier), so
    substantive pronouns and relative-clause heads are untouched.
    """
    if base != "ATR":
        return None
    if lemma in DETERMINER_LEMMAS:
        return ("DET", "det")
    if upos == "NUM":
        return (upos, "nummod")
    return None


def map_relation(base, upos):
    """Map a Harrington relation BASE label to a UD deprel.

    Args:
        base: The relation base (already stripped of `_CO`/`_AP` suffixes).
        upos: The token's UD UPOS, used to refine the generic `ATR` attribute
            (adjectival -> ``amod``, nominal -> ``nmod``).

    Returns:
        The UD deprel string, or ``None`` if ``base`` is unknown (the caller
        drops such tokens/sentences — train-only silver policy).
    """
    if base == "ATR":
        return "amod" if upos in _ADJECTIVAL_UPOS else "nmod"
    # Exact match first — preserves every explicitly-tabled mapping.
    if base in REL2DEP:
        return REL2DEP[base]

    core, role = _split_role(base)

    # Relative clauses: all subtypes (RCINDSTAT/RCCHAR/…) and gap roles -> acl:relcl.
    if core.startswith("ADJ-RC"):
        return "acl:relcl"
    # Nominal / substantive / direct-speech clauses: role picks ccomp vs csubj.
    if core.startswith("NOM"):
        return "csubj" if role in ("SBJ", "SUBJ") else "ccomp"
    # Mood-marked main predicates (PRED-HORT/POTENT/DELIB/OPT) -> root.
    if core.startswith("PRED"):
        return "root"
    # Infinitive constructions.
    if core.startswith("INF"):
        return _INF_MAP.get(core)
    # Adverbial-clause subtypes not individually tabled (CONSEC/PROVISO/RC*…).
    if core.startswith("ADV-"):
        return REL2DEP.get(core, "advcl")
    # A redundant role suffix on an otherwise-functional base: strip and retry.
    if role is not None:
        if core == "ATR":
            return "amod" if upos in _ADJECTIVAL_UPOS else "nmod"
        return REL2DEP.get(core)
    return None


# =============================================================================
# Task 3: coordination / apposition / copula restructure
# =============================================================================
# Prague is coordinator-headed: the conjuncts attach to a COORD node (the
# coordinator word, e.g. "et"), which carries the group's attachment. UD is
# first-conjunct-headed: the first conjunct takes the attachment, later
# conjuncts attach to it with `conj`, and the coordinator attaches to the
# following conjunct with `cc`. Apposition (`_AP`/APOS) is identical with
# `appos`. Copula clauses (Harrington `N-PRED`, the twin of Prague PNOM) invert:
# the predicate is promoted to the clause's head and the copula becomes `cop`.
#
# Scope: the deterministic single-level cases (~94% of members point explicitly
# at a COORD/APOS head). Nested/asyndetic residue is left to form whatever tree
# it forms; the Task-4/5 validity check drops sentences that aren't clean trees
# (train-only silver policy).

# Coordination/apposition projection suffixes (underscore is canonical; a stray
# hyphen variant -CO appears in the data, so accept either separator).
_SUFFIX_RE = re.compile(r"[-_](CO|AP|PA|ELL)$")

# Lemmas (homonym-digit stripped) that act as the copula for N-PRED inversion.
_COPULA_LEMMAS = {"sum", "esse"}


def strip_suffix(rel):
    """Return ``(base, suffix)`` splitting `_CO`/`_AP`/`_PA`/`_ELL` markers.

    Projection suffixes can stack (e.g. ``A-DO_AP_CO`` — an apposition member
    that is also a coordination member); all are stripped and the OUTERMOST
    marker (the rightmost, which governs the immediate attachment) is returned.
    ``suffix`` is the bare marker (``"CO"``, ``"AP"``, …) or ``""`` if none.
    Role markers like ``_SBJ``/``_OBJ`` on ``ADJ-RC``/``NOM-*`` are NOT
    projection suffixes — they stay part of the base.
    """
    suffix = ""
    while True:
        m = _SUFFIX_RE.search(rel)
        if not m:
            return rel, suffix
        if not suffix:
            suffix = m.group(1)
        rel = rel[: m.start()]


def _parse_words(sent_el):
    """Parse a <sentence> element into ``(nodes_by_id, id_order)``."""
    nodes = {}
    order = []
    for w in sent_el.findall("word"):
        wid = int(w.get("id"))
        lemma_raw = w.get("lemma") or "_"
        lemma = lemma_raw.rstrip("0123456789") or lemma_raw
        upos, feats = parse_postag(w.get("postag", ""), lemma)
        form = w.get("form") or "_"
        if upos == "X" and form != "_" and not any(ch.isalnum() for ch in form):
            upos, feats = "PUNCT", {}  # punctuation with an empty/unknown postag
        base, suffix = strip_suffix(w.get("relation") or "")
        try:
            head = int(w.get("head") or "0")
        except ValueError:
            head = 0
        nodes[wid] = {
            "id": wid,
            "form": form,
            "lemma": lemma,
            "upos": upos,
            "feats": feats,
            "head": head,
            "base": base,
            "suffix": suffix,
            "deprel": None,
            # artificial="elliptic" nodes are editorial reconstructions of elided
            # words, not surface tokens — dropped after the restructure.
            "artificial": bool(w.get("artificial")),
        }
        order.append(wid)
    return nodes, order


def _depth(nodes, nid):
    """Distance from ``nid`` to the root via original heads (cycle-safe)."""
    d = 0
    seen = set()
    while nid != 0 and nid in nodes and nid not in seen:
        seen.add(nid)
        nid = nodes[nid]["head"]
        d += 1
    return d


def _restructure_coordination(nodes):
    """Prague coordinator-head -> UD first-conjunct-head, bottom-up."""
    groups = defaultdict(list)
    for n in nodes.values():
        if n["suffix"] in ("CO", "AP") and n["head"] in nodes:
            groups[n["head"]].append(n)

    # Process deepest groups first so inner coordinations resolve before outer.
    for pid in sorted(groups, key=lambda p: _depth(nodes, p), reverse=True):
        coordinator = nodes[pid]
        members = sorted(groups[pid], key=lambda x: x["id"])
        link = "conj" if members[0]["suffix"] == "CO" else "appos"
        first = members[0]
        group_dep = map_relation(first["base"], first["upos"]) or "dep"
        member_ids = {m["id"] for m in members}

        # Shared dependents of the coordinator move onto the first conjunct.
        for n in nodes.values():
            if n["head"] == pid and n["id"] not in member_ids and n["id"] != pid:
                n["head"] = first["id"]

        # First conjunct inherits the coordinator's attachment + the function.
        first["head"] = coordinator["head"]
        first["deprel"] = group_dep
        # Remaining conjuncts chain to the first.
        for m in members[1:]:
            m["head"] = first["id"]
            m["deprel"] = link

        if coordinator["base"] in ("COORD", "APOS"):
            # The coordinator word attaches to the conjunct it introduces.
            following = [m for m in members if m["id"] > coordinator["id"]]
            target = following[0] if following else first
            coordinator["head"] = target["id"]
            coordinator["deprel"] = "punct" if _is_punct(coordinator) else "cc"
        else:
            # Structural parent (e.g. a shared AuxP preposition): keep its own
            # deprel (case/mark/...) but hang it on the first conjunct.
            coordinator["head"] = first["id"]


#: Prague function-word heads -> the UD relation they take once demoted. COORD
#: here only ever meets coordinators left with content children after the
#: coordination restructure (no ``_CO``/``_AP`` members: a source annotation slip).
_FUNCTION_HEADS = {"AuxP": "case", "AuxC": "mark", "COORD": "cc"}


def _is_punct(node):
    return node["upos"] == "PUNCT" or not any(ch.isalnum() for ch in node["form"])
#: Dependents of a function-word head that never become the phrase head.
_NON_CONTENT_BASES = {"AuxX", "AuxK", "AuxG", "AukX", "AuxY", "AuxZ"}


def _restructure_function_heads(nodes, by_deprel=False):
    """Prague function-word head -> UD content head, deepest first.

    AGDT makes a preposition (AuxP) or subordinator (AuxC) the head of its
    phrase: verb -> AuxP -> noun. UD makes the content word the head and hangs
    the function word on it: verb -> noun -> ADP (`case`) / SCONJ (`mark`).
    The content child takes the function word's attachment (its own deprel,
    already mapped from its typed relation, is kept); the function word and its
    other dependents (punctuation, particles) re-attach to the content child.
    Runs after coordination, so a coordinated object is already headed by its
    first conjunct; a function word left with no content child is not touched.
    With ``by_deprel`` (second pass, after artificial-node removal) any token
    already labelled case/mark/cc that still governs content is demoted the same
    way: elided AGDT nodes can re-route a phrase onto its function word.
    """
    if by_deprel:
        heads = [n for n in nodes.values() if n["deprel"] in ("case", "mark", "cc")]
    else:
        heads = [n for n in nodes.values() if n["base"] in _FUNCTION_HEADS]
    for fw in sorted(heads, key=lambda n: _depth(nodes, n["id"]), reverse=True):
        kids = sorted((n for n in nodes.values() if n["head"] == fw["id"]),
                      key=lambda n: n["id"])
        content = [k for k in kids
                   if k["upos"] != "PUNCT" and k["base"] not in _NON_CONTENT_BASES
                   and k["deprel"] not in ("case", "mark", "cc", "punct")]
        if not content:
            continue
        # Prefer a non-artificial content child, then the first in word order.
        promoted = next((k for k in content if not k["artificial"]), content[0])
        promoted["head"] = fw["head"]
        if fw["head"] == 0:
            promoted["deprel"] = "root"
        for k in kids:
            if k["id"] != promoted["id"]:
                k["head"] = promoted["id"]
        fw["head"] = promoted["id"]
        if not by_deprel:
            fw["deprel"] = "punct" if _is_punct(fw) else _FUNCTION_HEADS[fw["base"]]


def _restructure_predicatives(nodes):
    """Predicate nominals not governed by a copula -> `xcomp`.

    After the copula restructure, an N-PRED/PNOM still attached to a non-copular
    verb (fio, uideor, appellor, ...) is a predicative complement: UD `xcomp`,
    not the `nsubj` placeholder the relation map gives it.
    """
    for n in nodes.values():
        if (n["base"] in ("N-PRED", "PNOM") and n["deprel"] == "nsubj"
                and not n.get("copula_head")):
            n["deprel"] = "xcomp"


def _restructure_copula(nodes):
    """Promote an N-PRED/PNOM predicate to head; demote esse to `cop`."""
    for pred in [n for n in nodes.values()
                 if n["base"] in ("N-PRED", "PNOM") and n["head"] in nodes]:
        cop = nodes[pred["head"]]
        if cop["lemma"] not in _COPULA_LEMMAS:
            continue
        # Predicate takes the copula's slot.
        pred["head"], pred["deprel"] = cop["head"], cop["deprel"]
        pred["copula_head"] = True
        # The copula's other dependents (subject, adverbs) move to the predicate.
        for n in nodes.values():
            if n["head"] == cop["id"] and n["id"] != pred["id"]:
                n["head"] = pred["id"]
        # The copula attaches to the predicate as `cop`.
        cop["head"], cop["deprel"] = pred["id"], "cop"


def _finalize_root(nodes):
    """Ensure exactly one head==0 root; re-point stray root-level tokens."""
    roots = [n for n in nodes.values() if n["head"] == 0]
    if not roots:
        return
    content = [n for n in roots if n["upos"] != "PUNCT"]
    root = content[0] if content else roots[0]
    root["head"], root["deprel"] = 0, "root"
    for n in roots:
        if n["id"] == root["id"]:
            continue
        n["head"] = root["id"]
        if n["upos"] == "PUNCT":
            n["deprel"] = "punct"
        elif n["suffix"] == "CO":
            n["deprel"] = "conj"
        else:
            n["deprel"] = "parataxis"

    # Invariant: only the head==0 node may be labelled `root`. A non-root PRED
    # (coordinated/asyndetic main clause, or an embedded copula whose `root`
    # deprel propagated) keeps a nonzero head — relabel it. `_CO` members are
    # coordination -> `conj`; bare juxtaposed clauses -> `parataxis`.
    for n in nodes.values():
        if n["deprel"] == "root" and n["head"] != 0:
            n["deprel"] = "conj" if n["suffix"] == "CO" else "parataxis"


# UD promotion hierarchy for head ellipsis (gapping): when a head is elided, the
# highest-ranked surviving dependent is promoted into its slot; the rest become
# `orphan`. Lower rank = promoted first. (UD: nsubj > obj > iobj > obl > advmod …)
_PROMOTE_RANK = {
    "nsubj": 0, "nsubj:pass": 0,
    "obj": 1, "iobj": 2,
    "ccomp": 3, "xcomp": 3, "csubj": 3,
    "obl": 4, "obl:arg": 4, "obl:agent": 4,
    "advmod": 5, "advcl": 5,
    "nmod": 6, "amod": 6, "appos": 6,
}


def _drop_artificial(nodes, order):
    """Remove artificial (elliptic) nodes via UD orphan-promotion; renumber 1..n.

    Runs AFTER the restructure (elided coordinators have already promoted their
    conjuncts -> asyndetic `conj`). For any remaining elided head, UD models the
    gap by promotion, not by a literal `(word)` token: the highest-ranked
    surviving dependent takes the elided node's attachment + relation, and the
    other dependents attach to it with `orphan`. Ids are then compacted to 1..n.
    """
    art = {nid for nid, n in nodes.items() if n["artificial"]}
    if not art:
        return

    def surviving_head(h):
        seen = set()
        while h in art and h not in seen:
            seen.add(h)
            h = nodes[h]["head"]
        return 0 if h in art else h

    # Group the surviving (non-artificial) direct children of each artificial node.
    kids_of = defaultdict(list)
    for n in nodes.values():
        if not n["artificial"] and n["head"] in art:
            kids_of[n["head"]].append(n)

    for aid, kids in kids_of.items():
        elided = nodes[aid]
        kids.sort(key=lambda k: (_PROMOTE_RANK.get(k["deprel"], 8), k["id"]))
        promoted = kids[0]
        promoted["head"] = surviving_head(elided["head"])
        promoted["deprel"] = elided["deprel"]  # inherits the elided node's role
        for k in kids[1:]:
            k["head"] = promoted["id"]
            k["deprel"] = "orphan"

    survivors = [nid for nid in order if nid not in art]
    remap = {old: i + 1 for i, old in enumerate(survivors)}
    rebuilt = {}
    for old in survivors:
        n = nodes[old]
        n["id"] = remap[old]
        n["head"] = remap.get(n["head"], 0) if n["head"] != 0 else 0
        rebuilt[n["id"]] = n
    nodes.clear()
    nodes.update(rebuilt)
    order[:] = sorted(nodes)



# Clausal vs nominal dependents. AGDT ADV/OBJ/ATR/SBJ say nothing about the dependent's
# category; UD does (advcl vs obl vs advmod, ccomp/xcomp vs obj, acl vs nmod, csubj vs
# nsubj). Measured against processed UD-Perseus (scripts/validate/harrington_reference.py,
# 2026-10-14: heads 94% right, labels 69%): Perseus obl <- our advmod (case-marked nouns),
# xcomp <- obj (subjectless infinitives), obl <- obj (dative, prepositional),
# advcl <- advmod (verbs), acl <- nmod (finite verbs). Each rule is also UD well-formedness.
_NOMINAL_UPOS = {"NOUN", "PROPN", "PRON", "NUM", "DET"}
_FUNCTIONAL_RELS = {"det", "cc", "case", "mark", "aux", "cop", "punct", "fixed", "flat"}
_OBLIQUE_CASES = {"Dat"}   # ablative objects (utor, fruor) stay obj, as in UD-Perseus


def _refine_dependent_labels(nodes):
    kids = defaultdict(list)
    for n in nodes.values():
        kids[n["head"]].append(n)
    for n in nodes.values():
        rel, upos, feats = n["deprel"], n["upos"], n.get("feats") or {}
        head = nodes.get(n["head"])
        # Under a function word (det/cc/case/mark/...) the attachment, not the label, is the
        # problem: relabelling there only trades one validator finding for a leaf-* one.
        if head is not None and head["deprel"].split(":")[0] in _FUNCTIONAL_RELS:
            continue
        verbform = feats.get("VerbForm")
        child_rels = {k["deprel"].split(":")[0] for k in kids[n["id"]]}
        verbal = upos in ("VERB", "AUX")
        oblique = "nmod" if head is not None and head["upos"] in _NOMINAL_UPOS else "obl"
        if rel == "advmod":
            if verbal:
                n["deprel"] = "advcl"
            elif upos in _NOMINAL_UPOS or "case" in child_rels:
                n["deprel"] = oblique
            elif upos == "CCONJ" and not kids[n["id"]]:
                n["deprel"] = "cc"
        elif rel == "obj":
            if verbal:
                if verbform == "Inf":
                    n["deprel"] = "ccomp" if "nsubj" in child_rels else "xcomp"
                elif verbform == "Part":
                    n["deprel"] = "xcomp"
                else:
                    n["deprel"] = "ccomp"
            elif "case" in child_rels or feats.get("Case") in _OBLIQUE_CASES:
                n["deprel"] = oblique
        elif rel == "nmod" and verbal:
            n["deprel"] = {"Fin": "acl:relcl", "Part": "amod", "Gdv": "amod"}.get(verbform, "acl")
        elif rel == "nsubj" and verbal and verbform == "Inf":
            n["deprel"] = "csubj"
        elif rel in ("orphan", "dep") and feats.get("Case") == "Voc":
            n["deprel"] = "vocative"


def convert_sentence(sent_el):
    """Convert a Perseus <sentence> element into a list of UD token dicts.

    Each token dict has: ``id, form, lemma, upos, feats, head, deprel``.
    Applies postag/relation conversion, the coordination/apposition/copula
    restructure, and artificial-node removal. The result is not guaranteed to be
    a valid tree for every input (degenerate source annotations exist); callers
    should validate and drop.
    """
    nodes, order = _parse_words(sent_el)
    for n in nodes.values():
        n["deprel"] = "root" if n["head"] == 0 else (
            map_relation(n["base"], n["upos"]) or "dep"
        )
        override = refine_adnominal(n["lemma"], n["upos"], n["base"])
        if override is not None:
            n["upos"], n["deprel"] = override
    _restructure_coordination(nodes)
    _restructure_function_heads(nodes)
    _restructure_copula(nodes)
    _restructure_predicatives(nodes)
    _finalize_root(nodes)
    _drop_artificial(nodes, order)
    _restructure_function_heads(nodes, by_deprel=True)
    _finalize_root(nodes)  # re-establish a single root if an artificial one was removed
    _refine_dependent_labels(nodes)
    return [nodes[i] for i in order]


# --- tree-validity helpers (used by tests and the Task-4/5 drop logic) -------

def assert_single_root(toks):
    """Exactly one token has head==0, and it is labelled `root`."""
    roots = [t for t in toks if t["head"] == 0]
    assert len(roots) == 1, (
        f"expected 1 root, got {len(roots)}: {[t['form'] for t in roots]}"
    )
    assert roots[0]["deprel"] == "root", f"root deprel is {roots[0]['deprel']!r}"
    # The `root` label must belong only to the head==0 token.
    mislabelled = [t["form"] for t in toks if t["deprel"] == "root" and t["head"] != 0]
    assert not mislabelled, f"root-labelled tokens with nonzero head: {mislabelled}"


def assert_no_cycles(toks):
    """Every head chain terminates at 0 with no repeats and no dangling head."""
    by_id = {t["id"]: t for t in toks}
    for t in toks:
        seen = set()
        cur = t["id"]
        while cur != 0:
            assert cur not in seen, f"cycle reaching {t['form']!r}"
            seen.add(cur)
            assert cur in by_id, f"dangling head {cur} from {t['form']!r}"
            cur = by_id[cur]["head"]


def assert_contiguous_ids(toks):
    """Token ids are 1..n with no gaps, in order."""
    ids = [t["id"] for t in toks]
    assert ids == list(range(1, len(ids) + 1)), f"non-contiguous ids: {ids}"


# =============================================================================
# Task 4: file-level driver + CoNLL-U emission
# =============================================================================

def convert_tree_to_conllu(toks, sent_id, text):
    """Build a `conllu.TokenList` from converted token dicts.

    Emits the 10 standard CoNLL-U columns. XPOS/DEPS/MISC are left empty
    (filled later by the harmonization pipeline); FEATS is sorted ``k=v|...``.
    """
    rows = []
    for t in toks:
        feats = t["feats"]
        feat_field = OrderedDict(sorted(feats.items())) if feats else None
        rows.append(OrderedDict([
            ("id", t["id"]),
            ("form", t["form"]),
            ("lemma", t["lemma"]),
            ("upos", t["upos"]),
            ("xpos", None),
            ("feats", feat_field),
            ("head", t["head"]),
            ("deprel", t["deprel"]),
            ("deps", None),
            ("misc", None),
        ]))
    tl = TokenList(rows)
    tl.metadata = OrderedDict([("sent_id", sent_id), ("text", text)])
    return tl


def _doc_id_from_path(path):
    """Derive a sentence-id document prefix from a source filename."""
    name = Path(path).name
    for suffix in (".tb.xml", ".xml"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return Path(path).stem


def convert_file(path, doc_id=None, dropped=None):
    """Convert a Perseus `*.tb.xml` file to a list of `conllu.TokenList`.

    Each sentence is converted, validated as a tree, and emitted with
    ``# sent_id = <doc_id>@<n>`` and ``# text``. Sentences that fail the tree
    invariants are skipped (train-only silver policy); if ``dropped`` is a list,
    ``(sent_id, reason)`` is appended for each skip so callers can report.
    """
    doc_id = doc_id or _doc_id_from_path(path)
    root = ET.parse(path).getroot()
    out = []
    for sent_el in root.findall(".//sentence"):
        sid = sent_el.get("id")
        toks = convert_sentence(sent_el)
        try:
            assert_single_root(toks)
            assert_no_cycles(toks)
            assert_contiguous_ids(toks)
        except AssertionError as exc:
            if dropped is not None:
                dropped.append((f"{doc_id}@{sid}", str(exc)))
            continue
        text = " ".join(t["form"] for t in toks)
        out.append(convert_tree_to_conllu(toks, f"{doc_id}@{sid}", text))
    return out

