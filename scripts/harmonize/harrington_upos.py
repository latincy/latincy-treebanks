"""Harrington closed-class UPOS harmonization (lemma/UPOS[/deprel] -> UPOS map).

Harrington's UPOS comes from the Perseus 9-char postag (``p`` -> PRON, ...), with no
lemma-level conventions, so ``ille``/``hic``/``iste`` arrive as PRON, ``etiam`` as
SCONJ, ``nam`` as CCONJ, where every UD source agrees on DET / ADV / PART.

The map is a committed, reproducible artifact built by
``scripts/build_harrington_upos_map.py`` from the AGDT-vs-processed-Perseus alignment
(``scripts/validate/harrington_reference.py``): an entry exists only where processed
Perseus AND the pooled UD sources agree on the target UPOS. Entries with a deprel are
context-conditioned (``ut``: mark -> SCONJ, advmod -> ADV).

Set ``LATINCY_HARRINGTON_UPOS_MAP=off`` to disable (the builder does, to measure the
unmapped converter).
"""

from __future__ import annotations

import csv
import os
from functools import lru_cache
from pathlib import Path

import conllu

MAP_PATH = Path(__file__).resolve().parents[2] / "data" / "upos" / "harrington_upos_map.tsv"


@lru_cache(maxsize=1)
def load_map(path: str = str(MAP_PATH)) -> dict[tuple[str, str, str], str]:
    """(lemma, from_upos, deprel_base or '*') -> to_upos."""
    p = Path(path)
    if not p.exists():
        return {}
    with open(p, encoding="utf-8") as fh:
        rows = csv.DictReader((line for line in fh if not line.startswith("#")), delimiter="\t")
        return {(r["lemma"], r["from_upos"], r["deprel"]): r["to_upos"] for r in rows}


def harmonize_harrington_upos(token: conllu.Token) -> conllu.Token:
    """Apply the Harrington UPOS map (deprel-specific entry first, then '*')."""
    if os.environ.get("LATINCY_HARRINGTON_UPOS_MAP", "").lower() == "off":
        return token
    table = load_map(str(MAP_PATH))
    if not table:
        return token
    lemma, upos = token.get("lemma"), token.get("upos")
    deprel = (token.get("deprel") or "").split(":")[0]
    target = table.get((lemma, upos, deprel)) or table.get((lemma, upos, "*"))
    if target:
        token["upos"] = target
    return token
