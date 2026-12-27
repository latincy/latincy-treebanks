"""Corpus-consensus proper-noun UPOS reconciliation (v3.10.8).

Programmatic NOUN->PROPN reconciliation with **no hardcoded gazetteer**.

The same proper-noun lemma is tagged PROPN in some source treebanks
(LASLA-Mod, CIRCSE) but NOUN in others (Harrington tags Gallia/Troia — *with
capitalized lemmas* — as NOUN). A case-blind tagger (Latin BERT / trf) then
learns contradictory labels. This module derives, from signals already in the
data, which capitalized lemmas the corpus consensus treats as proper nouns, so
`get_proper_noun` (standardize.py) can promote the minority NOUN tokens to PROPN.

Signal (validated on assets/processed):
  - Proper nouns carry a **capitalized lemma** (0 PROPN-with-lowercase-lemma
    exceptions corpus-wide); common nouns and denominal adjectives do not
    (`gallus` rooster, `corinthius` Corinthian, `deus` God -> lowercase lemma).
  - Keying on the *lemma's* case — not the form's — sidesteps verse line-initial,
    post-punctuation, and denominal-adjective capitalization noise.

A capitalized lemma qualifies as consensus-PROPN iff (conservative gate):
  - total corpus count >= ``min_count`` (ignore rare/noisy lemmas),
  - PROPN fraction >= ``threshold`` AND PROPN is the plurality UPOS, and
  - PROPN is attested in >= ``min_treebanks`` treebanks (cross-treebank
    corroboration — no single source can unilaterally promote a lemma).

Promotion is NOUN-only and promote-only; because it moves labels toward the
existing majority, re-deriving the consensus on the fixed corpus is a fixed
point (idempotent). Mirrors the bootstrap pattern in ``propn_gender``.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator

# Derived, gitignored build product (assets/** is ignored). Never committed.
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CONSENSUS_ARTIFACT = _REPO_ROOT / "assets" / "propn_upos_consensus.json"

# Process-global cache of the loaded consensus set (see load_consensus).
_CONSENSUS: frozenset[str] | None = None


def _iter_lemma_upos(path: Path) -> Iterator[tuple[str, str]]:
    """Yield (lemma, upos) for each real token (skip comments, MWT/empty ids)."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 6:
                continue
            tok_id = parts[0]
            if "-" in tok_id or "." in tok_id:
                continue
            yield parts[2], parts[3]  # lemma, upos


def _treebank_of(path: Path) -> str:
    """la_harrington-ud-train.conllu -> 'harrington'."""
    return Path(path).name.split("-")[0].removeprefix("la_")


def build_upos_consensus(
    processed_dir: str | Path,
    threshold: float = 0.5,
    min_count: int = 10,
    min_treebanks: int = 2,
) -> tuple[set[str], list[dict]]:
    """Build the consensus-PROPN lemma set and a per-lemma detail manifest.

    Streams every ``la_*-ud-*.conllu`` under ``processed_dir`` (the union of all
    treebanks/splits, so Harrington and LASLA are both counted — unlike the
    hardcoded treebank lists elsewhere). Counts UPOS per **capitalized** lemma.

    Returns:
        (lemmas, manifest) where ``lemmas`` is the qualifying set and
        ``manifest`` is a list of dicts (lemma, total, propn, fraction,
        treebanks) for the qualifying lemmas, sorted by descending count — for
        auditability, never a hardcoded list.
    """
    processed_dir = Path(processed_dir)
    counts: dict[str, Counter] = defaultdict(Counter)
    propn_tbs: dict[str, set[str]] = defaultdict(set)

    for path in sorted(processed_dir.glob("la_*-ud-*.conllu")):
        tb = _treebank_of(path)
        for lemma, upos in _iter_lemma_upos(path):
            if not lemma or not lemma[0].isupper():
                continue
            counts[lemma][upos] += 1
            if upos == "PROPN":
                propn_tbs[lemma].add(tb)

    lemmas: set[str] = set()
    manifest: list[dict] = []
    for lemma, c in counts.items():
        total = sum(c.values())
        if total < min_count:
            continue
        propn = c.get("PROPN", 0)
        if propn / total < threshold:
            continue
        # PROPN must be the strict plurality (handles a threshold<=0.5 tie).
        if c.most_common(1)[0][0] != "PROPN":
            continue
        if len(propn_tbs[lemma]) < min_treebanks:
            continue
        lemmas.add(lemma)
        manifest.append({
            "lemma": lemma,
            "total": total,
            "propn": propn,
            "fraction": round(propn / total, 4),
            "treebanks": sorted(propn_tbs[lemma]),
        })

    manifest.sort(key=lambda r: (-r["total"], r["lemma"]))
    return lemmas, manifest


def build_upos_consensus_lookup(
    processed_dir: str | Path,
    threshold: float = 0.5,
    min_count: int = 10,
    min_treebanks: int = 2,
) -> set[str]:
    """Convenience wrapper returning only the consensus-PROPN lemma set."""
    lemmas, _ = build_upos_consensus(
        processed_dir, threshold=threshold, min_count=min_count, min_treebanks=min_treebanks
    )
    return lemmas


def load_consensus(path: str | Path | None = None) -> frozenset[str]:
    """Load the consensus-PROPN lemma set from the JSON artifact.

    Returns an **empty** frozenset when the artifact is absent (cold-start
    safe: ``is_consensus_propn`` then returns False and standardize.py falls
    back to its legacy behavior to seed a corpus). The default-path result is
    cached process-wide; pass an explicit ``path`` to bypass the cache (tests).
    """
    global _CONSENSUS
    if path is None and _CONSENSUS is not None:
        return _CONSENSUS

    p = Path(path) if path is not None else CONSENSUS_ARTIFACT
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


def is_consensus_propn(lemma: str | None) -> bool:
    """True iff ``lemma`` is in the corpus consensus-PROPN set."""
    if not lemma:
        return False
    return lemma in load_consensus()


def reset_consensus() -> None:
    """Clear the process-global cache (for tests / re-derivation)."""
    global _CONSENSUS
    _CONSENSUS = None
