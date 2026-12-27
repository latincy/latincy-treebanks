"""VERB lemma citation-form normalization (v3.10.10).

Some source tokens tagged ``UPOS=VERB`` carry a lemma that is not a 1sg-present
citation form: a participle used as the lemma (``dictum``, ``missus``), an
infinitive (``facere``), a self-lemmatized finite form (``facit``, ``faciam``),
or a stray inflection / typo (``posum``, ``pro-sum``). By the standard Latin
lexicographic convention -- and by each source treebank's own stated convention
-- a VERB lemma should be the 1sg present (active ``-o`` / deponent ``-or`` /
defective ``-i``, plus the irregular sum-family and impersonals). These strays
are harmonisation defects; ``audit_verb_lemma.conforms()`` flags them.

This module carries a small, committed, hand-verified map (``data/lemma/
verb_lemma_map.tsv``) from the stray lemma -> the correct citation form, and
rewrites the lemma in place. It mirrors ``harmonize.propn_lemma``:

Gate (``normalize_verb_lemma``): ``UPOS == VERB`` and the lemma (with any
trailing punctuation stripped, so a converter artifact like ``dictum,`` still
matches) is a key in the committed map. The map -- containing only verified-wrong
lemma strings that never occur as a *correct* VERB lemma -- is the real safety
boundary. Homonym keys (``futurus``/``natus``/``solitus``/``dictum`` also exist
as ADJ/NOUN lemmas) are safe because the ``UPOS == VERB`` gate leaves non-VERB
tokens untouched.

Ordering note: this runs early in ``apply_all_standardization`` (before
``update_sum``), so a rewrite to ``sum`` (``est``/``esse``/``futurus``) then
flows through ``update_sum`` -> AUX exactly as a natively ``sum``-lemma token
would, rather than leaving a VERB whose lemma is ``sum``.
"""

from __future__ import annotations

import csv
from pathlib import Path

# Committed reference data (NOT under gitignored assets/**); mirrors data/valency
# and data/lemma/propn_lemma_map.tsv.
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
LEMMA_MAP_TSV = _REPO_ROOT / "data" / "lemma" / "verb_lemma_map.tsv"

# Trailing punctuation to tolerate on a stray lemma before map lookup (Perseus
# converter artifact, e.g. ``dictum,``). The general strip in normalize handles
# non-map cases; stripping here too closes the map+punctuation overlap.
_TRAILING_PUNCT = ",;:."

# Process-global cache of the loaded map (wrong_lemma -> citation lemma).
_MAP: dict[str, str] | None = None


def _load_map(path: str | Path | None = None) -> dict[str, str]:
    """Parse the wrong->citation TSV (skip ``#`` comments and blank lines).

    Returns an empty dict when the file is absent (cold-start safe: the
    normalizer then no-ops). Pass an explicit ``path`` to bypass the cache.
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
                wrong, right = row[0].strip(), row[1].strip()
                if wrong and right:
                    mapping[wrong] = right

    if path is None:
        _MAP = mapping
    return mapping


def lookup_citation(lemma: str | None) -> str | None:
    """Return the corrected citation-form lemma for a stray VERB lemma, or None.

    Trailing punctuation is stripped before lookup so a converter artifact
    (``dictum,``) resolves the same as the clean key (``dictum``).
    """
    if not lemma:
        return None
    key = lemma.rstrip(_TRAILING_PUNCT)
    return _load_map().get(key)


def normalize_verb_lemma(token) -> bool:
    """Rewrite a stray VERB lemma to its citation form, in place.

    Returns True iff a correction was applied. No-ops unless the token is
    ``UPOS == VERB`` and its (punctuation-stripped) lemma is in the committed map.
    """
    if token.get("upos") != "VERB":
        return False
    lemma = token.get("lemma")
    citation = lookup_citation(lemma)
    if citation and citation != lemma:
        token["lemma"] = citation
        return True
    return False


def reset_map() -> None:
    """Clear the process-global cache (for tests / re-derivation)."""
    global _MAP
    _MAP = None
