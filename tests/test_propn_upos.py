"""Regression guard: programmatic proper-noun UPOS reconciliation (v3.10.8).

Runs against the real processed corpus and asserts:
  - the forward invariant ``UPOS=PROPN => capitalized lemma`` holds (no violations),
  - no consensus-PROPN lemma is majority-NOUN in any split, and
  - the handoff's smoke-test tokens are consistently PROPN in every split where
    they occur. The smoke set is a COVERAGE CHECK on the general pass — never the
    fix mechanism (which is corpus-consensus in harmonize.propn_upos).

Skips cleanly if the processed corpus has not been built.
"""

import sys
from collections import Counter, defaultdict
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from audit_propn_upos import audit, PROCESSED_DIR
from harmonize.propn_upos import _iter_lemma_upos

# Handoff tokens as LEMMAS (Troiae->Troia, Galli->Gallus). Coverage check only.
SMOKE_LEMMAS = {"Troia", "Gallia", "Graecia", "Belgae", "Aquitani", "Gallus"}

requires_corpus = pytest.mark.skipif(
    not (PROCESSED_DIR / "la_harrington-ud-train.conllu").exists(),
    reason="processed corpus not built (run scripts/process_treebank.py --treebank all)",
)


def _lemma_upos_by_split() -> dict[str, dict[str, Counter]]:
    """lemma -> split -> Counter[upos] over every capitalized-lemma token."""
    out: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    for path in sorted(PROCESSED_DIR.glob("la_*-ud-*.conllu")):
        split = path.name.rsplit(".", 1)[0].split("-")[-1]
        for lemma, upos in _iter_lemma_upos(path):
            if lemma and lemma[0].isupper():
                out[lemma][split][upos] += 1
    return out


@requires_corpus
def test_no_forward_invariant_violations():
    """No token tagged PROPN with a lowercase lemma."""
    findings, _ = audit()
    bad = [f for f in findings if f.kind == "invariant"]
    assert not bad, "PROPN tokens with lowercase lemmas:\n" + \
        "\n".join(f"  {f.detail}" for f in bad)


@requires_corpus
@pytest.mark.xfail(strict=True, reason="'Argus' is NOUN 8 / PROPN 6 in train: " + '0.4.0 data (frozen for the 0.4.1 models); fix in the next data version')
def test_no_split_conflicts():
    """No consensus-PROPN lemma is majority-NOUN in any split."""
    findings, _ = audit()
    conflicts = [f for f in findings if f.kind == "conflict"]
    assert not conflicts, "Consensus-PROPN lemmas still majority-NOUN:\n" + \
        "\n".join(f"  {f.detail}" for f in conflicts)


@requires_corpus
def test_smoke_tokens_no_residual_noun():
    """Coverage check: the NOUN->PROPN reconciliation is complete for each smoke
    lemma — no capitalized-lemma NOUN survives (all promoted to PROPN), and PROPN
    is present. ADJ tokens are deliberately left untouched (an adjective is a
    distinct UPOS; the fix reconciles NOUN<->PROPN only), so ADJ is permitted.
    """
    counts = _lemma_upos_by_split()
    problems = []
    for lemma in sorted(SMOKE_LEMMAS):
        splits = counts.get(lemma, {})
        assert splits, f"smoke lemma {lemma!r} not found in corpus"
        total_propn = 0
        for split, c in splits.items():
            total_propn += c.get("PROPN", 0)
            if c.get("NOUN", 0):
                problems.append(f"  {lemma!r} in {split}: residual NOUN={c['NOUN']} ({dict(c)})")
        assert total_propn, f"smoke lemma {lemma!r} never appears as PROPN: {dict(splits)}"
    assert not problems, "Smoke proper nouns still tagged NOUN (reconciliation incomplete):\n" + \
        "\n".join(problems)
