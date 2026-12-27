"""Prefix-assimilation + trailing-comma lemma repair (v3.10.10, §9 data-quality).

Two mechanical lemma-format fixes for the defects recorded in
``docs/lemmatization-guidelines.md`` §9 (they are corruption, NOT convention calls):

1. **Analytic prefix-hyphen / underscore lemmas** (`in-pono`, `con-loco`,
   `ad-specio`, `de_-rego`) -> the canonical **assimilated 1sg-present** solid form
   (`impono`, `colloco`, `aspicio`, `dirigo`). Per §1, assimilated is canonical
   (corpus attests it >=99%: `impono`:`inpono` 693:5). The map
   ``data/lemma/prefix_assimilation_map.tsv`` is corpus-grounded — each target is the
   majority clean-VERB lemma the corpus already assigns to that verb's surface forms
   (68 auto-resolved) plus 6 hand-fills. Keyed ``from_lemma -> to_lemma``; the corrupt
   hyphen lemma is unique, so the mapping is source-independent. VERB-gated and
   **fails closed**: rewrites only when ``UPOS==VERB`` and the lemma is an exact map key.

2. **Trailing-comma lemmas** (`expello,`, `poto,` — 15 tokens, all Perseus test):
   strip a stray trailing ``,`` from any non-PUNCT lemma. Pure corruption.

Excluded here (separate follow-ups, see §9): ``necesse-esse`` (ITTB copula MWE,
form==lemma), the ``_``/``[uerb]`` placeholder lemmas (null-lemma class), and the
adverb-lemma-on-VERB cases (``improuide``/``explicate``, per-case).
"""

from __future__ import annotations

import csv
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
PREFIX_MAP_TSV = _REPO_ROOT / "data" / "lemma" / "prefix_assimilation_map.tsv"

_MAP: dict[str, str] | None = None


def _load_map(path: str | Path | None = None) -> dict[str, str]:
    """Parse the ``from_lemma -> to_lemma`` TSV (skip ``#`` and header).

    Empty dict when the file is absent (cold-start safe). Pass ``path`` to bypass the
    process cache (tests).
    """
    global _MAP
    if path is None and _MAP is not None:
        return _MAP

    p = Path(path) if path is not None else PREFIX_MAP_TSV
    mapping: dict[str, str] = {}
    if p.exists():
        with open(p, encoding="utf-8") as f:
            for row in csv.reader(f, delimiter="\t"):
                if not row or row[0].startswith("#") or row[0] == "from_lemma":
                    continue
                if len(row) < 2:
                    continue
                frm, to = row[0].strip(), row[1].strip()
                if frm and to and frm != to:
                    mapping[frm] = to

    if path is None:
        _MAP = mapping
    return mapping


def normalize_prefix_lemma(token) -> bool:
    """Rewrite an analytic prefix-hyphen VERB lemma to its assimilated solid form.

    Returns True iff a rewrite was applied. No-ops unless ``UPOS==VERB`` and the lemma
    is an exact key in the prefix-assimilation map (fails closed).
    """
    if token.get("upos") != "VERB":
        return False
    lemma = token.get("lemma")
    if not lemma:
        return False
    to = _load_map().get(lemma)
    if to is not None and to != lemma:
        token["lemma"] = to
        return True
    return False


def strip_lemma_comma(token) -> bool:
    """Strip a stray trailing comma from a non-PUNCT lemma. Returns True if changed."""
    if token.get("upos") == "PUNCT":
        return False
    lemma = token.get("lemma")
    if lemma and len(lemma) > 1 and lemma.endswith(","):
        token["lemma"] = lemma.rstrip(",")
        return True
    return False


def reset_map() -> None:
    """Clear the process-global cache (for tests / re-derivation)."""
    global _MAP
    _MAP = None
