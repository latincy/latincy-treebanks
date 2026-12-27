"""Gerund vs gerundive: one LatinCy encoding (VerbForm=Ger / VerbForm=Gdv) for every source.

ITTB, LLCT, Perseus and UDante encode every -nd- form as a participle
(``VerbForm=Part|Aspect=Prosp|Voice=Pass``); PROIEL, LASLA, Harrington and CIRCSE
distinguish gerund and gerundive, with different feature sets. PJB 2026-10-13: keep
the distinction Latinists use, which UD supports ("Latinist approved—move forward").

- Gerund: verbal noun, active, neuter singular, oblique cases only.
  -> ``Case|Number=Sing|VerbForm=Ger``
- Gerundive: verbal adjective, passive/prospective, agrees with a noun in every case
  and number; attributive (ad urbem capiendam), predicative (passive periphrastic,
  incl. impersonal -ndum est, and esse elided in indirect statement).
  -> ``Aspect=Prosp|Case|Gender|Number|VerbForm=Gdv|Voice=Pass``

Classification needs the tree, so it runs per sentence on sources with syntax; a source
without syntax (LASLA) keeps its own Ger/Gdv labels and only has its features normalized.
Validated against PROIEL's labels (hidden): 98.1% agreement on 726 tokens; most of the
rest are PROIEL labelling the impersonal periphrastic Ger (school grammar: gerundive) or
PROIEL errors (potestatem dimittendi peccata = gerund + object).
"""

from __future__ import annotations

import os
import re

ND = re.compile(r"[aeou]nd(us|a|um|i|o|e|ae|am|os|as|is|orum|arum)$")   # -and-/-end-/-iend-/-und-, archaic -ond- (uiuondo); voc. -nde
NOMINAL = {"NOUN", "PROPN", "PRON", "DET", "ADJ", "NUM"}
ARGS = {"nsubj", "nsubj:pass", "obj", "obl", "iobj", "nmod"}
GDV_KEEP = ("Case", "Gender", "Number")


def _feats(tok) -> dict:
    return dict(tok.get("feats") or {})


def _int(v):
    """Token id / head as int: conllu gives ints, the LASLA reader gives strings;
    multiword ranges, empty nodes and '_' are None."""
    if isinstance(v, int):
        return v
    return int(v) if isinstance(v, str) and v.isdigit() else None


def is_nd_form(tok) -> bool:
    """A gerund/gerundive: labelled Ger/Gdv by the source (any form), or an -nd-
    form encoded as a prospective, non-active participle."""
    if tok.get("upos") not in ("VERB", "AUX"):
        return False
    f = _feats(tok)
    vf = f.get("VerbForm")
    if vf in ("Ger", "Gdv"):
        return True
    return (vf == "Part" and f.get("Aspect") == "Prosp" and f.get("Voice") != "Act"
            and bool(ND.search((tok.get("form") or "").lower())))


def agrees(a: dict, b: dict) -> bool:
    """Case and Gender present and equal (a genderless pronoun like `me` is not an
    agreeing noun); Number equal when both carry it."""
    if not a.get("Case") or a.get("Case") != b.get("Case"):
        return False
    if not a.get("Gender") or a.get("Gender") != b.get("Gender"):
        return False
    return a.get("Number") == b.get("Number") if "Number" in a and "Number" in b else True


def classify(d: dict, head, deprel: str, kids: list) -> tuple[str, str]:
    """d: the form's feats; head: (upos, feats) or None; kids: [(upos, lemma, deprel, feats)].

    Returns (Ger|Gdv, reason). Order matters: form evidence, then agreement, then the
    gerund signals (own object, preposition), then the periphrastic.
    """
    if d.get("Case") in ("Nom", "Voc"):
        return "Gdv", "nominative"                          # gerund has no nominative
    if d.get("Gender") in ("Masc", "Fem"):
        return "Gdv", "gender"
    if d.get("Number") == "Plur":
        return "Gdv", "plural"
    if any(u in NOMINAL and r in ARGS and agrees(d, f) for u, _, r, f in kids):
        return "Gdv", "agreeing dependent"                  # ad urbem capiendam (noun under it)
    if head and head[0] in NOMINAL and deprel.split(":")[0] in ("amod", "acl") and agrees(d, head[1]):
        return "Gdv", "agreeing head"                       # urbem <- capiendam (it under the noun)
    if any(r == "obj" and u in NOMINAL and not agrees(d, f) for u, _, r, f in kids):
        return "Ger", "governs object"                      # arma capiendi, tribuendo suum
    if any(u == "ADP" and r == "case" for u, _, r, _ in kids):
        return "Ger", "prepositional"                       # ad pugnandum, in accipiendo
    if any(l == "sum" and r.split(":")[0] in ("cop", "aux") for _, l, r, _ in kids):
        return "Gdv", "periphrastic"                        # incl. impersonal -ndum est
    if d.get("Case") == "Acc" and deprel.split(":")[0] in ("ccomp", "xcomp"):
        return "Gdv", "periphrastic (esse elided)"          # persequendum putaremus
    return "Ger", "no agreeing nominal"


def normalize(tok, label: str) -> None:
    """Set the LatinCy feature set for a gerund or gerundive (in place)."""
    f = _feats(tok)
    if label == "Gdv":
        out = {k: f[k] for k in GDV_KEEP if k in f}
        # Impersonal gerundive (-ndum est, -ndum in indirect statement) is neuter
        # singular; sources that labelled it a gerund (PROIEL) gave no Gender/Number.
        form = (tok.get("form") or "").lower()
        if "Gender" not in out and out.get("Case") in ("Nom", "Acc") and form.endswith("ndum"):
            out.setdefault("Number", "Sing")
            if out["Number"] == "Sing":
                out["Gender"] = "Neut"
        out.update({"Aspect": "Prosp", "VerbForm": "Gdv", "Voice": "Pass"})
    else:
        out = {"Number": "Sing", "VerbForm": "Ger"}
        if "Case" in f:
            out["Case"] = f["Case"]
    tok["feats"] = out


def _has_syntax(tokens) -> bool:
    return any(t.get("deprel") not in (None, "_") and _int(t.get("head")) is not None for t in tokens)


def harmonize_gerunds(tokens) -> dict:
    """Classify and normalize every -nd- form in one sentence (list of token dicts).

    Returns {"Ger": n, "Gdv": n, "changed": n} for logging. LATINCY_FEATS_POLICY=off
    disables it (same-code baseline builds).
    """
    stats = {"Ger": 0, "Gdv": 0, "changed": 0}
    if os.environ.get("LATINCY_FEATS_POLICY", "").lower() == "off":
        return stats
    targets = [t for t in tokens if _int(t.get("id")) is not None and is_nd_form(t)]
    if not targets:
        return stats
    if not _has_syntax(tokens):
        for t in targets:                                   # LASLA: trust the source label
            vf = _feats(t).get("VerbForm")
            if vf in ("Ger", "Gdv"):
                normalize(t, vf)
                stats[vf] += 1
        return stats
    by_id = {_int(t.get("id")): t for t in tokens if _int(t.get("id")) is not None}
    label_of: dict[int, str] = {}
    # conjuncts after their heads, so a conjunct with no evidence can inherit
    for t in sorted(targets, key=lambda t: (t.get("deprel") or "").startswith("conj")):
        d = _feats(t)
        before = d.get("VerbForm")
        if before == "Ger" and "Gender" not in d:
            d.update({"Gender": "Neut", "Number": "Sing"})  # a gerund's inherent features
        tid = _int(t.get("id"))
        h = by_id.get(_int(t.get("head")))
        kids = [(k.get("upos"), (k.get("lemma") or "").lower(), k.get("deprel") or "", _feats(k))
                for k in tokens if _int(k.get("id")) is not None and _int(k.get("head")) == tid]
        label, reason = classify(d, (h.get("upos"), _feats(h)) if h else None, t.get("deprel") or "", kids)
        if reason == "no agreeing nominal" and (t.get("deprel") or "").startswith("conj") \
                and _int(t.get("head")) in label_of:
            label = label_of[_int(t.get("head"))]
        label_of[tid] = label
        normalize(t, label)
        stats[label] += 1
        stats["changed"] += before != label
    return stats
