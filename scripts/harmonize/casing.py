"""Sentence-initial casing normalization (v3.10.11).

The corpus mixes two orthographic regimes: lemma-cased sources (LASLA, ITTB, …)
lowercase sentence-initial common words, while edition-cased sources (UDante,
Perseus, Harrington) capitalize them. ~94% of the corpus lowercases
sentence-initials, so corpus-wide ``capital ⟺ PROPN`` is nearly a law — the
tagger over-learns it and mistags capitalized sentence-initial common words
(``Arma``) at edition inference.

The existing casing pass in ``standardize.py`` is a HALF-PASS: it ``.title()``s
proper nouns (PROPN ⇒ Capital) but has no converse. This module supplies the
converse **at the sentence-initial position only**:

    strip the capital of the sentence-initial token UNLESS it is inherently
    capitalized — tagged PROPN, a numeral, a capitalized-lemma name (``Titius``,
    ``Caesar``), or a consensus-capitalized name-derived form (``Thebana``,
    ``Pannonicis``). Everything mid-sentence is left exactly as the source has
    it (``Dei``, ``Io``, verse-line ``Et`` all untouched).

The inherent-capital signal cannot be POS (``Romanus``/``Thebanus`` are ADJ) nor
lemma-case (``Thebana→thebanus`` — capital form, lowercase lemma). It is a
DISTRIBUTION: a lemma is inherent-capital iff it appears capitalized where
capitalization is not positionally forced, i.e. **mid-sentence**. This module
derives that consensus, mirroring ``propn_upos``. Because normalization only
rewrites sentence-initial forms and the consensus is measured mid-sentence, the
consensus is a fixed point across the transform (idempotent by construction).
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
# Derived, gitignored build product (assets/** is ignored). Never committed.
CASING_ARTIFACT = _REPO_ROOT / "assets" / "casing_consensus.json"

# ITTB lowercases *everything* including proper nouns (0% native capitalization),
# so it has no orthographic signal and must not vote on inherent capitalization.
_EXCLUDE_FROM_CONSENSUS = {"ittb"}

_CONSENSUS: frozenset[str] | None = None


def _treebank_of(path: Path) -> str:
    """la_harrington-ud-train.conllu -> 'harrington'."""
    return Path(path).name.split("-")[0].removeprefix("la_")


def _iter_sentences(path: Path) -> Iterator[list[tuple[str, str, str]]]:
    """Yield each sentence as a list of (form, lemma, upos), skipping comments
    and MWT/empty-id lines. Sentences are blank-line separated."""
    cur: list[tuple[str, str, str]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                if cur:
                    yield cur
                    cur = []
                continue
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                continue
            tok_id = parts[0]
            if "-" in tok_id or "." in tok_id:
                continue
            cur.append((parts[1], parts[2], parts[3]))  # form, lemma, upos
    if cur:
        yield cur


def build_casing_consensus(
    processed_dir: str | Path,
    threshold: float = 0.5,
    min_count: int = 10,
) -> tuple[set[str], list[dict]]:
    """Build the inherent-capital lemma set from mid-sentence form casing.

    For each lemma, over all **non-sentence-initial** occurrences in the
    native-cased sources (ITTB excluded), measure the fraction whose FORM is
    capitalized. A lemma qualifies as inherent-capital iff that fraction is
    >= ``threshold`` with total >= ``min_count``. Mid-sentence capitalization is
    not positionally forced, so a high rate means the capital is lexical
    (``Thebana``, ``Pannonicis``, proper nouns) rather than positional (``Et``
    line-initial, capitalized only ~a few % of the time -> below threshold).

    Returns (lemmas, manifest) — manifest sorted by descending count, for audit.
    """
    processed_dir = Path(processed_dir)
    cap: dict[str, int] = defaultdict(int)
    tot: dict[str, int] = defaultdict(int)

    for path in sorted(processed_dir.glob("la_*-ud-*.conllu")):
        if _treebank_of(path) in _EXCLUDE_FROM_CONSENSUS:
            continue
        for sent in _iter_sentences(path):
            for i, (form, lemma, _upos) in enumerate(sent):
                if i == 0:  # skip the sentence-initial (positionally forced) token
                    continue
                if not lemma or not form:
                    continue
                tot[lemma] += 1
                if form[0].isupper():
                    cap[lemma] += 1

    lemmas: set[str] = set()
    manifest: list[dict] = []
    for lemma, total in tot.items():
        if total < min_count:
            continue
        frac = cap[lemma] / total
        if frac < threshold:
            continue
        lemmas.add(lemma)
        manifest.append({
            "lemma": lemma,
            "total": total,
            "capitalized": cap[lemma],
            "fraction": round(frac, 4),
        })
    manifest.sort(key=lambda r: (-r["total"], r["lemma"]))
    return lemmas, manifest


def load_casing_consensus(path: str | Path | None = None) -> frozenset[str]:
    """Load the inherent-capital lemma set from the JSON artifact.

    Empty frozenset when absent (cold-start safe: normalize_sentence_initial_casing
    then protects only PROPN/numeral/capitalized-lemma, still never corrupting a
    proper noun). Default-path result cached; pass ``path`` to bypass (tests)."""
    global _CONSENSUS
    if path is None and _CONSENSUS is not None:
        return _CONSENSUS
    p = Path(path) if path is not None else CASING_ARTIFACT
    fs: frozenset[str] = frozenset()
    if p.exists():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            lemmas = data["lemmas"] if isinstance(data, dict) else data
            fs = frozenset(lemmas)
        except (json.JSONDecodeError, OSError, KeyError, TypeError):
            fs = frozenset()
    if path is None:
        _CONSENSUS = fs
    return fs


def is_inherent_capital(lemma: str | None) -> bool:
    """True iff ``lemma`` is in the inherent-capital consensus set."""
    if not lemma:
        return False
    return lemma in load_casing_consensus()


def reset_casing_consensus() -> None:
    """Clear the process-global cache (for tests / re-derivation)."""
    global _CONSENSUS
    _CONSENSUS = None


# --- numeral detection -------------------------------------------------------
# Roman numerals are uppercase by orthographic convention (XV, VII, MMXXIV) and
# must be preserved even at the sentence-initial position. Guard on UPOS==NUM
# plus an all-uppercase-letters shape so we don't lowercase e.g. a capitalized
# spelled-out number that is genuinely positional.
def _is_roman_numeral_form(form: str) -> bool:
    letters = form.replace(".", "")
    return bool(letters) and all(c in "IVXLCDM" for c in letters)


def normalize_sentence_initial_casing(sentence, consensus: frozenset[str] | None = None):
    """Lowercase the sentence-initial token's form iff its capital is positional.

    Mutates the conllu TokenList in place; returns (sentence, changed: bool).
    Leaves everything mid-sentence untouched. Inherent-capital exemptions:
    PROPN, numeral (NUM / Roman-numeral shape), capitalized lemma, or a lemma in
    the mid-sentence casing consensus.
    """
    if consensus is None:
        consensus = load_casing_consensus()

    # First real (non-MWT) token is the sentence-initial one.
    first = None
    for tok in sentence:
        if isinstance(tok["id"], tuple):  # MWT range line
            continue
        first = tok
        break
    if first is None:
        return sentence, False

    form = first.get("form") or ""
    if not form or not form[0].isupper():
        return sentence, False

    upos = first.get("upos")
    lemma = first.get("lemma") or ""

    # Inherent-capital exemptions — keep the capital.
    if upos in ("PROPN", "NUM"):
        return sentence, False
    if _is_roman_numeral_form(form):
        return sentence, False
    if lemma and lemma[0].isupper():
        return sentence, False
    if lemma in consensus:
        return sentence, False

    # Positional capital on a common word -> strip. Lowercase only the first
    # character (preserve internal casing of the rare compound form).
    first["form"] = form[0].lower() + form[1:]
    return sentence, True
