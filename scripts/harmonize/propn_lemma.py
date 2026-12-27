"""Mislemmatized proper-noun lemma normalization (v3.10.9).

Some source treebanks (chiefly Harrington) kept a proper noun's oblique SURFACE
FORM as its lemma instead of the nominative headword, and tagged it NOUN rather
than PROPN -- e.g. ``form=Italiam lemma=Italiam upos=NOUN Case=Acc`` where the
lemma should be ``Italia`` / PROPN. The v3.10.8 corpus-consensus NOUN->PROPN
reconciliation (harmonize.propn_upos) structurally cannot catch these: it keys
on the correct nominative lemma (``Italia``), but the stray token carries the
inflected form as its lemma, so the consensus never matches.

This module carries a small, committed, hand-verified map (``data/lemma/
propn_lemma_map.tsv``) from oblique surface form -> nominative lemma, and rewrites
the lemma in place. The map was derived by consulting the ``la_latincy_lookups``
lemmatizer (1.5M form->lemma entries) under a corpus-PROPN corroboration filter
(mirroring v3.10.8: only trust a nominative the corpus attests as PROPN), plus a
curated supplement for forms absent from the lookup (filed upstream separately).

Gate (``normalize_proper_lemma``): UPOS in {NOUN, PROPN}, capitalized lemma,
lemma == form, a Case feature is present, and it is NOT nominative-singular.
Rationale: ``lemma == form`` is legitimate only for a nominative-singular
headword (e.g. Greek ``Hecube``); every other inflection -- oblique, or the
nominative *plural* of a singular-headword name (``Galliae`` -> ``Gallia``) --
is a mislemmatization. Featureless tokens are skipped (no morphological evidence),
and the map -- containing only verified-wrong forms -- is the real safety
boundary. On a hit the caller (get_proper_noun) additionally promotes UPOS to
PROPN, since every mapped form is a proper noun by construction.
"""

from __future__ import annotations

import csv
from pathlib import Path

# Committed reference data (NOT under gitignored assets/**); mirrors data/valency.
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
LEMMA_MAP_TSV = _REPO_ROOT / "data" / "lemma" / "propn_lemma_map.tsv"

# Process-global cache of the loaded map (form -> nominative lemma).
_MAP: dict[str, str] | None = None


def _load_map(path: str | Path | None = None) -> dict[str, str]:
    """Parse the form->nominative TSV (skip ``#`` comments and blank lines).

    Returns an empty dict when the file is absent (cold-start safe: the
    normalizer then no-ops and standardization falls back to legacy behavior).
    Pass an explicit ``path`` to bypass the process cache (tests).
    """
    global _MAP
    if path is None and _MAP is not None:
        return _MAP

    p = Path(path) if path is not None else LEMMA_MAP_TSV
    mapping: dict[str, str] = {}
    if p.exists():
        with open(p, encoding="utf-8") as f:
            for row in csv.reader(f, delimiter="\t"):
                if not row or row[0].startswith("#") or len(row) < 2:
                    continue
                form, nom = row[0].strip(), row[1].strip()
                if form and nom:
                    mapping[form] = nom

    if path is None:
        _MAP = mapping
    return mapping


def lookup_nominative(form: str | None) -> str | None:
    """Return the corrected nominative lemma for a mislemmatized surface form."""
    if not form:
        return None
    return _load_map().get(form)


def _is_nominative_singular(token) -> bool:
    """True iff the token carries an explicit Case=Nom, Number=Sing.

    This is the only inflection for which ``lemma == form`` is legitimate on a
    proper noun (the nominative-singular headword). A token with no Case feature
    returns False here but is skipped separately (no morphological evidence).
    """
    feats = token.get("feats")
    if not feats:
        return False
    return feats.get("Case") == "Nom" and feats.get("Number") == "Sing"


def normalize_proper_lemma(token) -> bool:
    """Rewrite a mislemmatized proper-noun lemma to its nominative, in place.

    Returns True iff a correction was applied (so the caller can promote UPOS to
    PROPN). No-ops unless the token is in the class:
      UPOS in {NOUN, PROPN}, capitalized lemma, lemma == form, a Case feature is
      present and it is not nominative-singular, and the surface form is in the
      committed map.
    """
    lemma = token.get("lemma")
    form = token.get("form")
    if not lemma or not form or lemma != form or not lemma[0].isupper():
        return False
    if token.get("upos") not in ("NOUN", "PROPN"):
        return False
    feats = token.get("feats")
    if not feats or feats.get("Case") is None:  # need morphological evidence
        return False
    if _is_nominative_singular(token):  # legitimate headword -> leave alone
        return False

    nom = lookup_nominative(form)
    if nom and nom != lemma:
        token["lemma"] = nom
        return True
    return False


def reset_map() -> None:
    """Clear the process-global cache (for tests / re-derivation)."""
    global _MAP
    _MAP = None
