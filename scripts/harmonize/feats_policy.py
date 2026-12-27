"""LatinCy FEATS conventions: one feature set per (lemma, UPOS, VerbForm), every source.

PJB 2026-10-13: "the resulting treebanks should have LatinCy personality, the
individual quirks of the different treebanks I could do without"; "Maximally
consistency and conformity across resulting treebanks". Each rule below closes a
lemma-controlled split reported by the conformance gate (``feats_split_*``) and is
enforced afterwards by ``feats_policy`` in ``data/conformance/latincy.yaml``.
Default direction: the pooled-UD majority (counts are the 0.4 candidate,
scratch/build-3.10.14rc, all splits). Applies to every source and split (dev/test
gold included: "harmonize everywhere").

Abbreviations (form ending in '.', e.g. ``C.``, ``rom.``) are left alone: their
features are not recoverable from the token.

Choice of convention balances what Latinists want against UD (PJB: "if something
is present in *any* published treebank, it is likely compliant on some level"):
Person on possessives (PROIEL), Polarity=Neg on negative words (LASLA, ITTB).

Runs last in ``apply_all_standardization`` (after systematic harmonization), so
nothing later re-adds a feature it removed.
"""

from __future__ import annotations

import os
import re

import conllu

# Personal + reflexive pronouns carry Person (lexical); other PRON do not.
# UD sources split on `is` (ITTB/LLCT mark Person=3, LASLA/Harrington don't).
PERSONAL_PERSON = {"ego": "1", "nos": "1", "tu": "2", "uos": "2", "sui": "3"}

# Possessive determiners carry the possessor's Person (UD: Person on possessives;
# Latinists read meus/noster as 1st person). Lexical, so filled everywhere; PROIEL
# already marks it, the other sources omit it. Other DET carry no Person.
POSSESSIVE_PERSON = {"meus": "1", "noster": "1", "tuus": "2", "uester": "2", "suus": "3"}

# Polarity=Neg on lexically negative words, everywhere; nowhere else. Published
# treebanks mark it on these (LASLA all; ITTB nihil/nullus; UD non/haud). Release 0.4
# keeps rich features on ADV (harmonize/rich_feats.py), so negative adverbs are marked
# too (PROIEL/LASLA/CIRCSE already do).
NEG_LEMMAS = {"non", "haud", "neque", "nec", "neue", "neu", "nisi", "ni",
              "nemo", "nihil", "nil", "nihilum", "nullus", "neuter",
              "necne", "necdum", "nedum", "necubi",
              "numquam", "nusquam", "nequaquam", "haudquaquam", "neutiquam", "nullatenus"}
# Not negative, though some sources mark them: an, num, sin, necnon ("and also"),
# asseverative quin, derivational negatives (in- adjectives: impossibilis, iniustus;
# nescio; negotium) — UDante marks those, no other source does.


def _negative(token, lemma: str, had_neg: bool) -> bool:
    if lemma in NEG_LEMMAS:
        return True
    upos, deprel = token.get("upos"), token.get("deprel") or ""
    if lemma == "ne":
        # Purpose/prohibitive ne and ne ... quidem; never the interrogative enclitic
        # -ne. Without syntax (LASLA) the source's own Polarity=Neg is the
        # disambiguator: LASLA marks the negative PART ne (1,779) and not the
        # enclitic (1,715).
        return upos == "SCONJ" or deprel == "advmod:neg" or had_neg
    if lemma == "quin":    # "that not / but that"; not the asseverative particle
        return upos == "SCONJ"
    return False

# Indeclinable cardinals: no Case/Gender/Number (UD sources mark them on 0-19%).
INDECLINABLE_NUM = {
    "quattuor", "quinque", "sex", "septem", "octo", "nouem", "decem", "undecim",
    "duodecim", "tredecim", "quattuordecim", "quindecim", "sedecim", "septendecim",
    "duodeuiginti", "undeuiginti", "uiginti", "triginta", "quadraginta",
    "quinquaginta", "sexaginta", "septuaginta", "octoginta", "nonaginta", "centum",
}
# mille is indeclinable in the singular only (milia/milium/milibus decline).
INDECLINABLE_FORM_ONLY = {"mille": {"mille"}}
# Declinable plural-only cardinals: Number=Plur when missing.
PLURAL_NUM = {
    "duo", "tres", "ambo", "ducenti", "trecenti", "quadringenti", "quingenti",
    "sescenti", "septingenti", "octingenti", "nongenti", "milia",
}
# Indeclinable correlatives (DET): no Case/Gender/Number.
INDECLINABLE_DET = {"quot", "tot", "aliquot", "totidem", "quotquot", "quotcumque"}
# Indeclinables with lexical Gender/Number (standardize._INDECLINABLE_FEATURES)
# but no Case: PROIEL alone marks Case on nihil.
NO_CASE_LEMMAS = {"nihil", "nil", "fas", "nefas", "necesse", "satis", "nequam", "frugi"}
# Degree=Pos on every ADJ without Degree, except numeral adjectives (NumType: primus,
# singulus): the LASLA/PROIEL/Perseus/CIRCSE convention; no source marks Degree on
# NumType adjectives (0/7,824 in the rc2 gate build). ITTB/LLCT/UDante left 32-44% of
# ADJ bare (possibilis, -alis, christus). PJB 2026-10-28.
# NumType=Card on NUM without it: NUM is cardinal-only in every source; ITTB leaves
# digits and Roman numerals bare (1,294), PROIEL some number words. PJB 2026-10-28.
# NumType on numeral adjectives, filled when missing so the Degree rule exempts every
# token of the lemma: ordinals the sources mark Ord on 91-99% of tokens (ITTB/LLCT/
# Perseus leave the rest bare), distributives scattered (bini 2/29). PJB 2026-10-28.
ADJ_NUMTYPE = {
    **{l: "Ord" for l in ("primus", "secundus", "tertius", "quartus", "quintus", "sextus",
                          "septimus", "octauus", "nonus", "decimus", "prior",
                          "quartusdecimus", "quintusdecimus")},
    **{l: "Dist" for l in ("singulus", "singuli", "bini", "terni", "quaterni", "quini", "seni",
                           "octonus", "deni", "duodeni", "uiceni", "treceni", "quadrageni",
                           "quinquageni", "sexageni", "quadringeni")},
}
# NumType by vocabulary where the sources tie (the data-built rich lexicon leaves these
# split), PJB 2026-10-28. Quantity correlatives follow their demonstrative: quantum like
# tantum (Card in every source), quanto like tanto/multo/paulo (no source marks them);
# complures/quantuscumque Card like aliquot/quantus; secundo/quarto Ord like primo/
# tertio; septiens Mult like semel/bis. None = no NumType. ADV only, so the ablatives of
# secundus ADJ and the verb secundo are untouched; ADV secundo "favourably" is the known
# risk (watch downstream reports).
NUMTYPE_VOCAB = {
    ("ADV", "quantum"): "Card", ("ADV", "quanto"): None,
    ("DET", "complures"): "Card", ("DET", "quantuscumque"): "Card",
    ("ADV", "secundo"): "Ord", ("ADV", "quarto"): "Ord", ("ADV", "septiens"): "Mult",
}
# PronType by vocabulary (PJB 2026-10-28). ADV: the sources mark PronType on adverbs
# only in the interrogative/relative series (ubi, unde, quando, cur) and on ita (Dem);
# demonstrative/temporal/indefinite adverbs are bare everywhere (tum, ibi, inde, nunc,
# sic, semper). UDante alone marked tunc/praeterea/tanto Dem and aliquando/quasi/ubique/
# quippe/quodammodo Rel; LLCT numquam Neg (Polarity=Neg carries it). Interrogative
# particles utrum/num/an take Int, like cur. None = no PronType. Rel vs Int on the
# contextual series (qua, quot, ubi, unde, quando) is left to the source: a systematic
# Rel/Int review is a separate task. DET: solus bare like alius/alter/ceterus (LASLA
# alone marked Emp); complures/uterlibet Ind like aliquot/alteruter. DET quis (LASLA
# Rel) goes to the Rel/Int review.
PRONTYPE_VOCAB = {
    **{("ADV", l): None for l in ("tunc", "praeterea", "tanto", "aliquando", "quasi",
                                  "ubique", "quippe", "quodammodo", "numquam")},
    **{("ADV", l): "Int" for l in ("utrum", "num", "an")},
    ("DET", "solus"): None, ("DET", "complures"): "Ind", ("DET", "uterlibet"): "Ind",
    ("ADV", "ibi"): None,   # LLCT ibi carried ubi's Rel (lemma fixed in standardize)
}

# Lexical features filled when missing.
LEXICAL_FILL = {("nemo", "PRON"): {"Gender": "Masc", "Number": "Sing"}}

# PROIEL leaves the predictable Aspect off present infinitives and participles
# (fill_predictable_aspect covers finite verbs only). Every other UD source marks
# Aspect on all Inf/Part: Inf Imp/Perf, Part Imp/Perf/Prosp.
_PRES_PART = re.compile(r"(n[st]|nt(is|i|em|es|ium|ibus|e|ia|a|um|o)?)$")
_FUT_PART = re.compile(r"[ts]ur(us|a|um|i|ae|o|os|as|is|orum|arum|am|em)$")


def _abbreviation(token) -> bool:
    form = token.get("form") or ""
    return len(form) > 1 and form.endswith(".")


def _fill_nonfinite_aspect(token, feats: dict) -> None:
    if token.get("upos") not in ("VERB", "AUX") or "Aspect" in feats:
        return
    vf = feats.get("VerbForm")
    if vf == "Inf":
        # Perfect infinitives already carry Aspect=Perf in every source.
        feats["Aspect"] = "Imp"
    elif vf == "Part":
        form = (token.get("form") or "").lower()
        if _FUT_PART.search(form):
            feats["Aspect"] = "Prosp"
        elif _PRES_PART.search(form):
            feats["Aspect"] = "Imp"


def apply_feats_policy(token: conllu.Token) -> conllu.Token:
    """Bring one token's FEATS to the LatinCy convention (in place).

    ``LATINCY_FEATS_POLICY=off`` disables it: a same-code baseline build for
    scripts/validate/feats_report.py and the pre/post-harmonization ablation.
    """
    if os.environ.get("LATINCY_FEATS_POLICY", "").lower() == "off" or _abbreviation(token):
        return token
    feats = dict(token.get("feats") or {})
    upos = token.get("upos")
    lemma = (token.get("lemma") or "").lower()
    form = (token.get("form") or "").lower()

    _fill_nonfinite_aspect(token, feats)

    if upos == "DET":
        person = POSSESSIVE_PERSON.get(lemma)
        if person:
            feats["Person"] = person
        else:
            feats.pop("Person", None)
    if _negative(token, lemma, feats.get("Polarity") == "Neg"):
        feats["Polarity"] = "Neg"
    else:
        feats.pop("Polarity", None)
    if upos == "PRON":
        person = PERSONAL_PERSON.get(lemma)
        if person:
            feats["Person"] = person
        else:
            feats.pop("Person", None)
        if lemma == "sui":
            feats.pop("Number", None)                   # se/sibi are number-neutral
    if upos == "ADV":
        # Adverbs keep only their rich features (rich_feats.py) and Polarity.
        feats = {k: v for k, v in feats.items()
                 if k in ("Degree", "PronType", "NumType", "AdvType", "Polarity")}
    if (upos, lemma) in PRONTYPE_VOCAB:
        value = PRONTYPE_VOCAB[(upos, lemma)]
        if value:
            feats["PronType"] = value
        else:
            feats.pop("PronType", None)
    if (upos, lemma) in NUMTYPE_VOCAB:
        value = NUMTYPE_VOCAB[(upos, lemma)]
        if value:
            feats["NumType"] = value
        else:
            feats.pop("NumType", None)
    if upos == "ADJ" and lemma in ADJ_NUMTYPE:
        feats.setdefault("NumType", ADJ_NUMTYPE[lemma])
    if upos == "ADJ" and "Degree" not in feats and "NumType" not in feats:
        feats["Degree"] = "Pos"
    if upos == "NUM":
        feats.setdefault("NumType", "Card")
        if lemma in INDECLINABLE_NUM or form in INDECLINABLE_FORM_ONLY.get(lemma, ()):
            for k in ("Case", "Gender", "Number"):
                feats.pop(k, None)
        elif lemma in PLURAL_NUM and "Number" not in feats:
            feats["Number"] = "Plur"
    if upos == "DET" and lemma in INDECLINABLE_DET:
        for k in ("Case", "Gender", "Number"):
            feats.pop(k, None)
    if lemma in NO_CASE_LEMMAS:
        feats.pop("Case", None)
    for k, v in LEXICAL_FILL.get((lemma, upos), {}).items():
        feats.setdefault(k, v)

    token["feats"] = feats or None
    return token
