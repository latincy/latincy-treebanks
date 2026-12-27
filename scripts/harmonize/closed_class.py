"""Closed-class UPOS harmonization, per source (all splits — "harmonize everywhere").

Where a source's majority UPOS for a closed-class lemma is outside what the pooled UD
sources allow, every token of that lemma in that source is retagged. Two bases:
``pooled_ud`` rows (train-only sources; LASLA ``autem``/``igitur`` CCONJ vs UD PART at
100%) are built from data; ``pjb_policy_<date>`` rows are PJB decisions for UD sources
whose dev/test gold changes with them (LLCT/PROIEL ``nisi`` -> SCONJ, PROIEL ``uterque``
-> DET, 2026-10-13; PROIEL ``multus``/``alter``/``ceterus``/``tantus``/``quicumque``/``unus``
-> DET, ``nam``/``etenim`` -> PART, ``at`` -> CCONJ, subordinating ``sicut``/``tamquam`` ->
SCONJ, Perseus/CIRCSE ``unus`` -> DET, 2026-10-28).

Optional column ``deprel_scope`` limits a row to some relations: ``mark`` (only tokens
attached as mark) or ``!advmod`` (all but advmod: adverbial ``multum``/``ceterum`` stay
ADJ rather than becoming an advmod DET). Empty = every token of the lemma.

Table: ``data/upos/closed_class_map.tsv``; pooled_ud rows are built (additively) by
``scripts/build_closed_class_map.py`` from a combined build. Set
``LATINCY_CLOSED_CLASS_MAP=off`` to disable (needed when rebuilding the table).
"""

from __future__ import annotations

import csv
import os
from functools import lru_cache
from pathlib import Path

import conllu

MAP_PATH = Path(__file__).resolve().parents[2] / "data" / "upos" / "closed_class_map.tsv"


@lru_cache(maxsize=4)
def load_map(path: str) -> dict[tuple[str, str], tuple[str, str]]:
    """(source, lemma) -> (to_upos, deprel_scope)."""
    p = Path(path)
    if not p.exists():
        return {}
    with open(p, encoding="utf-8") as fh:
        rows = csv.DictReader((ln for ln in fh if not ln.startswith("#")), delimiter="\t")
        return {(r["source"], r["lemma"]): (r["to_upos"], r.get("deprel_scope") or "")
                for r in rows}


def _in_scope(deprel: str, scope: str) -> bool:
    if not scope:
        return True
    if scope.startswith("!"):
        return deprel != scope[1:]
    return deprel == scope


#: UD relation that follows a policy retag (validator rel-upos): the source's relation
#: for the old tag -> the relation the other sources use for the new one.
_FOLLOW_DEPREL = {
    "SCONJ": {"advmod": "mark"},          # PROIEL "except" nisi
    "DET": {"amod": "det", "nummod": "det"},   # PROIEL multus/alter/... ADJ, unus NUM
    "CCONJ": {"discourse": "cc"},         # PROIEL at
}


_PRONOMINAL = {"DET", "PRON"}
_FUNCTION_DEPRELS = {"mark", "case", "cc"}


def harmonize_closed_class(token: conllu.Token | dict, source: str) -> bool:
    """Retag ``token`` per the table; return True if UPOS changed."""
    if os.environ.get("LATINCY_CLOSED_CLASS_MAP", "").lower() == "off":
        return False
    entry = load_map(str(MAP_PATH)).get((source, token.get("lemma")))
    if not entry:
        return False
    target, scope = entry
    base = (token.get("deprel") or "").split(":")[0]
    if token.get("upos") in (None, "_", "PUNCT", target) or not _in_scope(base, scope):
        return False
    # A pronominal retag never takes an adverb (Harrington locative hic, 5 orphan) or a
    # function-word attachment (Perseus qui mark -> PRON fails UD rel-upos-mark).
    if target in _PRONOMINAL and (token.get("upos") == "ADV" or base in _FUNCTION_DEPRELS):
        return False
    token["upos"] = target
    follow = _FOLLOW_DEPREL.get(target, {}).get(base)
    if follow:
        token["deprel"] = follow
    return True



# udtools level3 leaf-det: children a det may have and stay a leaf determiner.
_LEAF_DET_OK = frozenset("det case advmod obl clf goeswith fixed flat compound reparandum "
                         "discourse parataxis conj cc punct".split())
_LEAF_DET_POSS_OK = frozenset({"appos", "acl", "nmod"})   # allowed under Poss=Yes


def restore_nonleaf_policy_det(tokens: list, source: str) -> int:
    """A policy DET relabelled det (from amod/nummod) that governs words is not a
    determiner leaf (validator leaf-det; e.g. PROIEL "unus ex his"): it keeps amod,
    the modifier relation. Only lemmas this source's policy rows map to DET.
    Returns the number restored."""
    table = load_map(str(MAP_PATH))
    words = [t for t in tokens if isinstance(t["id"], int)]
    by_id = {t["id"]: t for t in words}
    # A det may govern exactly what udtools leaf-det allows (level3 `leaf-det`);
    # only a child OUTSIDE that set makes the DET a non-leaf. Counting every
    # non-punct child relabelled 50 validator-clean tokens (PROIEL multus+advmod,
    # unus+conj, ...) to the non-UD reading DET amod (review 2026-11-06).
    def _nonleaf(tid: int) -> bool:
        poss = (by_id[tid].get("feats") or {}).get("Poss") == "Yes"
        for c in words:
            if c["head"] != tid:
                continue
            base = (c.get("deprel") or "").split(":", 1)[0]
            if base in _LEAF_DET_OK or (poss and base in _LEAF_DET_POSS_OK):
                continue
            return True
        return False
    n = 0
    for t in words:
        entry = table.get((source, t.get("lemma")))
        if (entry and entry[0] == "DET" and t.get("upos") == "DET"
                and t.get("deprel") == "det" and _nonleaf(t["id"])):
            t["deprel"] = "amod"
            n += 1
    return n


def subordinating_quatenus(tokens: list) -> int:
    """quatenus introducing an adverbial clause is SCONJ mark (PJB 2026-10-28; the
    majority for "insofar as" / charter "so that"): tokens already attached as mark
    (LLCT CCONJ/ADV in "quatenus ut", 7), and ADV advmod leaves whose head is an advcl
    verb (ITTB "nisi quatenus", 3). Under ccomp (indirect question "how far") it stays
    ADV. Returns the number retagged."""
    words = [t for t in tokens if isinstance(t["id"], int)]
    by_id = {t["id"]: t for t in words}
    n = 0
    for t in words:
        if t.get("lemma") != "quatenus" or t.get("upos") == "SCONJ":
            continue
        deprel = (t.get("deprel") or "").split(":")[0]
        head = by_id.get(t["head"])
        leaf = not any(k["head"] == t["id"] and k.get("deprel") not in ("punct", "fixed")
                       for k in words)
        if deprel == "mark" or (t.get("upos") == "ADV" and deprel == "advmod" and leaf
                                and head and (head.get("deprel") or "").split(":")[0] == "advcl"):
            t["upos"], t["deprel"], t["feats"] = "SCONJ", "mark", None
            n += 1
    return n


#: Sentence-level structure that follows a token-level policy retag to SCONJ.
_NONCONTENT = {"punct", "cc", "discourse", "fixed", "flat", "goeswith"}


def demote_retagged_subordinators(tokens: list) -> int:
    """A subordinator retagged by policy (PROIEL 'except' nisi, advmod -> mark) that
    governs content is demoted UD-style: its first content dependent takes its head
    and relation, and it hangs on that dependent as mark (validator leaf-mark-case).
    Returns the number of tokens demoted."""
    words = [t for t in tokens if isinstance(t["id"], int)]
    n = 0
    for fw in words:
        if fw.get("deprel") != "mark" or fw.get("upos") != "SCONJ" or fw.get("lemma") != "nisi":
            continue
        kids = [k for k in words if k["head"] == fw["id"]]
        content = [k for k in kids if (k.get("deprel") or "").split(":")[0] not in _NONCONTENT
                   and k.get("upos") != "PUNCT"]
        if not content:
            continue
        promoted = content[0]
        promoted["head"], promoted["deprel"] = fw["head"], (
            "root" if fw["head"] == 0 else promoted["deprel"])
        for k in kids:
            if k is not promoted:
                k["head"] = promoted["id"]
        fw["head"] = promoted["id"]
        n += 1
    return n
