"""Feature-rich FEATS harmonization: Degree, PronType, NumType, AdvType (release 0.4).

PJB 2026-10-13: harmonize toward the feature-rich annotation the sources carry rather
than flattening it ("Let's just get this all right for v0.4"). Until 0.4 ``limit_features``
stripped these to a 9-category core because sources annotate them unevenly (raw survey,
2026-10-13: Degree on ADJ 87-99% in LASLA/PROIEL/CIRCSE but only Cmp/Abs elsewhere;
PronType ~100% on PRON/DET except PROIEL DET 0%; NumType on NUM 0-100%; AdvType only in
the UD sources). This module keeps each source's values, normalizes them, and fills or
corrects them from data-built tables so every source ends up on one convention:

- values: Degree Sup -> Abs (UD Latin), Dim dropped; values outside the UD inventory
  dropped (ITTB/UDante PronType=Con);
- lemma table (``data/feats/rich_lexicon.tsv``, kind=lemma; one vote per source, see
  scripts/build_rich_lexicon.py) — a value, or ``-`` (the lemma does not carry it).
  Missing -> filled; differing -> table wins, except Rel vs Int (``qui``, ``ubi``:
  context decides, the source is kept);
- Degree: a form table (kind=form) from the sources that mark Degree fully fills a missing
  value (LLCT ``maior`` -> Cmp); a lemma flagged degree-capable (kind=lemma, value
  ``Pos*``) gets Pos when its form is in no table and does not look comparative/superlative;
  Degree is dropped on tokens with NumType (ordinals) and source Pos on non-gradable ADV/DET.

``LATINCY_RICH_FEATS=raw`` keeps normalized source values only (no table) — the build
``scripts/build_rich_lexicon.py`` reads; ``=off`` restores the pre-0.4 stripping.
"""

from __future__ import annotations

import csv
import os
import re
from functools import lru_cache
from pathlib import Path

import conllu

LEXICON = Path(__file__).resolve().parents[2] / "data" / "feats" / "rich_lexicon.tsv"

#: Features kept per UPOS beyond the morphological core.
RICH_BY_UPOS: dict[str, set[str]] = {
    "ADJ": {"Degree", "NumType"},
    "ADV": {"Degree", "PronType", "NumType", "AdvType"},
    "PRON": {"PronType"},
    "DET": {"Degree", "PronType", "NumType"},
    "NUM": {"NumType"},
}
LEMMA_FEATURES = ("PronType", "NumType", "AdvType")
VALID = {
    "PronType": {"Art", "Dem", "Emp", "Exc", "Ind", "Int", "Neg", "Prs", "Rcp", "Rel", "Tot"},
    "NumType": {"Card", "Ord", "Mult", "Dist", "Frac", "Sets", "Range"},
    "AdvType": {"Loc", "Tim", "Man", "Cau", "Deg", "Mod", "Sta", "Ex", "Adadj"},
    "Degree": {"Pos", "Cmp", "Abs"},
}
CONTEXTUAL = {"Rel", "Int"}
_CMP_SUP = re.compile(r"(ior|ius|iores|iora|ioris|iori|iorem|ioribus|issim|errim|illim|"
                      r"^(maior|minor|melior|peior|plus|plur|optim|pessim|maxim|minim|plurim|"
                      r"magis|potius|prius|ultra|citra))", re.I)


def mode() -> str:
    return os.environ.get("LATINCY_RICH_FEATS", "harmonize").lower()


@lru_cache(maxsize=2)
def load_lexicon(path: str) -> tuple[dict, dict]:
    """-> (lemma_table {(upos, lemma, feature): value}, form_table {(upos, form): degree})."""
    lemma, form = {}, {}
    p = Path(path)
    if not p.exists():
        return lemma, form
    with open(p, encoding="utf-8") as fh:
        for r in csv.DictReader((ln for ln in fh if not ln.startswith("#")), delimiter="\t"):
            if r["kind"] == "lemma":
                lemma[(r["upos"], r["key"], r["feature"])] = r["value"]
            else:
                form[(r["upos"], r["key"])] = r["value"]
    return lemma, form


def normalize(feats: dict, upos: str) -> dict:
    """Keep only this UPOS's rich features, with values mapped into the UD inventory."""
    out = {}
    for k in RICH_BY_UPOS.get(upos, ()):
        v = feats.get(k)
        if v is None:
            continue
        if k == "Degree":
            v = {"Sup": "Abs"}.get(v, v)
        if v in VALID[k]:
            out[k] = v
    return out


def apply_rich_feats(token: conllu.Token, source_feats: dict | None) -> None:
    """Merge harmonized rich features into ``token['feats']`` (in place).

    ``source_feats`` are the token's FEATS before ``limit_features`` reduced them to the
    morphological core.
    """
    upos = token.get("upos")
    if mode() == "off" or upos not in RICH_BY_UPOS:
        return
    rich = normalize(dict(source_feats or {}), upos)
    if mode() != "raw":
        lemma_t, form_t = load_lexicon(str(LEXICON))
        lemma = (token.get("lemma") or "").lower()
        form = (token.get("form") or "").lower()
        for f in LEMMA_FEATURES:
            if f not in RICH_BY_UPOS[upos]:
                continue
            want = lemma_t.get((upos, lemma, f))
            if want is None:
                continue
            have = rich.get(f)
            if want == "-":
                if have and not (f == "PronType" and have in CONTEXTUAL):
                    del rich[f]
            elif have is None or (have != want and not (f == "PronType" and {have, want} <= CONTEXTUAL)):
                rich[f] = want
        if "Degree" in RICH_BY_UPOS[upos]:
            gradable = lemma_t.get((upos, lemma, "Degree")) == "Pos*"
            # Ordinals/distributives (NumType) are not graded; LASLA's blanket
            # Degree=Pos on non-gradable ADV/DET (ibi, totus, reliquus) is dropped.
            if "NumType" in rich or (rich.get("Degree") == "Pos" and upos in ("ADV", "DET")
                                     and not gradable):
                rich.pop("Degree", None)
            elif "Degree" not in rich:
                by_form = form_t.get((upos, form))
                if by_form == "Pos" and upos in ("ADV", "DET") and not gradable:
                    by_form = None          # the form table inherits LASLA's blanket ADV Pos
                if by_form:
                    rich["Degree"] = by_form
                elif gradable and not _CMP_SUP.search(form):
                    rich["Degree"] = "Pos"
    if rich:
        feats = dict(token.get("feats") or {})
        feats.update(rich)
        token["feats"] = feats
