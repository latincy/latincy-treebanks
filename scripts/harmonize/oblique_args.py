"""Sentence-level harmonization for obl:arg and iobj (v3.10+).

Replaces the collapse-based approach (obl:arg→obl, iobj→obl) with
positive assignment from verb valency + structural guards.  Operates
over a fully-processed token list (integer IDs only, MWT tokens already
removed).
"""

from pathlib import Path
from typing import List

# latin_norm normalises v→u, j→i — the same transform applied to all token
# lemmas in the pipeline.  Keys are normalised at load time so the TSV can
# store canonical v-forms (servio) or u-forms (seruio) interchangeably.
from harmonize.normalize import latin_norm


# ---------------------------------------------------------------------------
# Load lexicons from data/valency/ (relative to repo root)
# ---------------------------------------------------------------------------

_DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "valency"


def _load_obl_arg_verbs() -> dict:
    """Return {normalised_lemma: gov_case} from data/valency/obl_arg_verbs.tsv.

    Keys are passed through latin_norm so v-form entries (servio) and
    u-form entries (seruio) both resolve correctly against pipeline lemmas.
    """
    tsv = _DATA_DIR / "obl_arg_verbs.tsv"
    result = {}
    with open(tsv, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("lemma"):
                continue
            parts = line.split("\t")
            if len(parts) >= 2:
                result[latin_norm(parts[0])] = parts[1]
    return result


def _load_double_acc_verbs() -> set:
    """Return {lemma} from data/valency/double_acc_verbs.tsv."""
    tsv = _DATA_DIR / "double_acc_verbs.tsv"
    result = set()
    with open(tsv, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("lemma"):
                continue
            parts = line.split("\t")
            if parts:
                result.add(parts[0])
    return result


OBL_ARG_VERBS: dict = _load_obl_arg_verbs()
DOUBLE_ACC_VERBS: set = _load_double_acc_verbs()

# Dative lemmas that are purpose/double-dative constructions, not governed args.
PURPOSE_DATIVE_STOP = {"auxilium", "usus", "praesidium", "honos", "honor", "exemplum"}
# Inflected forms also caught at the form level.
_PURPOSE_DATIVE_FORMS = {"auxilio", "usui", "praesidio", "honori", "exemplo"}

# Preposition lemmas that mark an ablative agent in passive constructions.
_AB_LEMMAS = {"a", "ab", "abs"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _has_prep_child(token, tokens) -> bool:
    """Return True if token has an ADP child with deprel='case'."""
    tid = token["id"]
    for t in tokens:
        if t.get("head") == tid and t.get("deprel") == "case" and t.get("upos") == "ADP":
            return True
    return False


def _is_ab_pp(token, tokens) -> bool:
    """Return True if token has an ab/a/abs ADP case child."""
    tid = token["id"]
    for t in tokens:
        if (t.get("head") == tid
                and t.get("deprel") == "case"
                and t.get("upos") == "ADP"
                and (t.get("lemma") or "").lower() in _AB_LEMMAS):
            return True
    return False


def _head_is_passive(head, tokens) -> bool:
    """Return True if head verb is in passive voice.

    Checks Voice=Pass in morph features (PROIEL/CIRCSE convention) OR
    an aux:pass dependent (standard UD passive auxiliary construction).
    """
    if (head.get("feats") or {}).get("Voice") == "Pass":
        return True
    head_id = head.get("id")
    for t in tokens:
        if t.get("head") == head_id and t.get("deprel") == "aux:pass":
            return True
    return False


def _is_purpose_dative(token) -> bool:
    """Return True if token looks like a purpose/double-dative, not an argument."""
    form = (token.get("form") or "").lower()
    lemma = (token.get("lemma") or "").lower()
    return form in _PURPOSE_DATIVE_FORMS or lemma in PURPOSE_DATIVE_STOP


def _is_animate_acc(token) -> bool:
    """Return True if accusative token is likely person/animate (iobj candidate)."""
    upos = token.get("upos", "")
    # All pronouns are considered animate/personal for double-acc detection
    if upos == "PRON":
        return True
    # Proper nouns are typically people in the relevant contexts
    if upos == "PROPN":
        return True
    # Explicit animacy feature
    if (token.get("feats") or {}).get("Animacy") == "Anim":
        return True
    return False


def _demote_native_iobj(tokens: List) -> None:
    """Neutralize source-native ``iobj`` labels by case (Pass 0, v3.10.12).

    ``iobj`` is not trusted from the source: Latin-UD uses indirective
    alignment (governed dative recipients are ``obl:arg``, not ``iobj``), and
    the only coherent Latin ``iobj`` — the person-accusative of a double-
    accusative verb — is assigned positively in Pass 2.  This pass rewrites any
    incoming ``iobj`` to a neutral base label so Pass 1/Pass 2 can re-derive it:

      Nom/Voc → obl      (passive-subject / charter artifacts; mirrors the
                          Nom/Voc guard in Pass 1)
      Acc     → obj      (second-object base; Pass 2 re-promotes genuine
                          double-acc person-objects to iobj)
      Dat/Abl → obl:arg  (governed argument; Pass 1 refines/keeps)
      else    → obl

    Modifies tokens in-place.  Runs before Pass 1 so the demoted Dat/Abl land in
    Pass 1's ``obl:arg`` handling and the demoted Acc are visible to Pass 2.
    """
    for token in tokens:
        if token.get("deprel") != "iobj":
            continue
        case = (token.get("feats") or {}).get("Case", "")
        if case in ("Nom", "Voc"):
            token["deprel"] = "obl"
        elif case == "Acc":
            token["deprel"] = "obj"
        elif case in ("Dat", "Abl"):
            token["deprel"] = "obl:arg"
        else:
            token["deprel"] = "obl"


# ---------------------------------------------------------------------------
# Main pass
# ---------------------------------------------------------------------------

def reinstate_oblique_args(tokens: List, iobj_mode: str = "double_acc") -> None:
    """Assign obl:arg and iobj uniformly across all treebanks.

    Modifies tokens in-place.  Operates on integer-id tokens only (MWT
    range tokens must be pre-filtered by the caller).

    Algorithm (§3 of HANDOFF-obl_arg-iobj-2026-05-31):

    For each token with deprel in {obl, obl:arg}:
      1. If it has an ADP 'case' child → obl (prepositional adjunct).
      2. Elif its head lemma is in OBL_ARG_VERBS and case matches the
         governing case → obl:arg (uniform assignment).
      3. Else → keep source label unchanged.

    iobj_mode controls Path A / B (§4):
      "off"        — no iobj assigned
      "double_acc" — iobj for person-acc of DOUBLE_ACC_VERBS (Path A, default)

    Pass 0 (v3.10.12) normalizes away any source-native ``iobj`` first, so Path A
    (Pass 2) is the *sole* producer of ``iobj`` across every treebank.  Without
    this, native ``iobj`` from a source (Harrington's dative recipients, LLCT's
    charter mislabels) leaked through untouched, contradicting UD-Latin's
    indirective analysis and this module's own "assign, don't trust the source
    label" premise.

    Args:
        tokens: List of conllu.Token objects (integer IDs only).
        iobj_mode: "off" | "double_acc"
    """
    if not tokens:
        return

    # Build id → token index
    idx = {t["id"]: t for t in tokens}

    # Pass 0: neutralize any pre-existing (source-native) iobj by case, so that
    # iobj is fully re-derived below rather than trusted from the source.
    _demote_native_iobj(tokens)

    # Pass 1: obl / obl:arg / obl:agent assignment
    for token in tokens:
        deprel = token.get("deprel", "")
        if deprel not in ("obl", "obl:arg", "obl:agent"):
            continue

        head_id = token.get("head")
        if head_id is None or head_id == 0:
            continue

        head = idx.get(head_id)
        if head is None:
            continue

        case = (token.get("feats") or {}).get("Case", "")

        # Guard: Nom/Voc cannot be oblique arguments — passive-subject mislabels
        # (LLCT: 279 tokens, ITTB: 77). Demote any source obl:arg to obl.
        if case in ("Nom", "Voc"):
            token["deprel"] = "obl"
            continue

        # Agent PP: ab/a/abs + Abl + passive head → obl:agent.
        # Checked before the blanket prep-guard so that agent PPs are not
        # collapsed to plain obl. Covers all treebanks, including those that
        # annotated these as plain obl (Perseus, ITTB).
        if case == "Abl" and _is_ab_pp(token, tokens) and _head_is_passive(head, tokens):
            token["deprel"] = "obl:agent"
            continue

        # Guard: prepositional phrase → obl (v3.10 consistency choice).
        #
        # This is a known simplification: some PPs ARE subcategorized arguments
        # by UD criteria (pertineo ad bonum, dependeo de re, consisto in aliquo)
        # and should be obl:arg. ITTB annotates them correctly; PROIEL/CIRCSE
        # do not. The blanket guard harmonises to PROIEL/CIRCSE convention for
        # cross-treebank consistency, at the cost of UD fidelity.
        #
        # TODO (next version): replace with a PP-argument lexicon
        # (data/valency/obl_arg_pps.tsv — verb, preposition, pp_case) so that
        # subcategorised PPs like pertineo/ad/Acc are assigned obl:arg while
        # free adjuncts (place, time, manner) stay obl.
        if _has_prep_child(token, tokens):
            token["deprel"] = "obl"
            continue

        head_lemma = latin_norm((head.get("lemma") or "").lower())

        # Positive assignment: verb in lexicon + case matches
        gov_case = OBL_ARG_VERBS.get(head_lemma)
        if gov_case and case == gov_case and not _is_purpose_dative(token):
            token["deprel"] = "obl:arg"
        # else: keep source label (obl:arg from well-annotated treebanks preserved)

    # Pass 2: iobj assignment
    if iobj_mode == "double_acc":
        _assign_iobj_double_acc(tokens, idx)


def _assign_iobj_double_acc(tokens: List, idx: dict) -> None:
    """Path A: assign iobj for person-accusative of double-accusative verbs.

    Requires exactly 2+ Acc dependents under a DOUBLE_ACC_VERBS head,
    with at least one being animate/personal (PRON or PROPN).
    """
    for token in tokens:
        if token.get("upos") not in ("VERB", "AUX"):
            continue
        lemma = latin_norm((token.get("lemma") or "").lower())
        if lemma not in DOUBLE_ACC_VERBS:
            continue

        verb_id = token["id"]
        acc_deps = [
            t for t in tokens
            if t.get("head") == verb_id
            and t.get("deprel") in ("obj", "obl", "obl:arg")
            and (t.get("feats") or {}).get("Case") == "Acc"
        ]

        if len(acc_deps) < 2:
            continue

        # Find first animate/personal accusative → iobj
        for dep in acc_deps:
            if _is_animate_acc(dep):
                dep["deprel"] = "iobj"
                break
