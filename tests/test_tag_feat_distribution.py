"""Regression guard: Harrington agrees with the harmonized corpus.

Runs the cross-treebank distribution audit against the real processed corpus
and asserts Harrington has no ALIEN feature-values (the Tense=Perf class of
converter bug) and no large per-UPOS rate divergences at the default threshold.
Skips cleanly if the processed corpus has not been built.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from audit_tag_feat_distribution import audit, ALL_TREEBANKS, PROCESSED_DIR

REFERENCE = [tb for tb in ALL_TREEBANKS if tb not in ("harrington", "lasla")]

requires_corpus = pytest.mark.skipif(
    not (PROCESSED_DIR / "la_harrington-ud-train.conllu").exists(),
    reason="processed Harrington corpus not built (run scripts/build_harrington.sh)",
)


@requires_corpus
@pytest.mark.xfail(strict=True, reason="Harrington PronType=Emp (98 tokens) not in any UD treebank: " + '0.4.0 data (frozen for the 0.4.1 models); fix in the next data version')
def test_harrington_no_alien_feature_values():
    """No feature value present in Harrington but absent from every gold treebank."""
    findings = audit("harrington", REFERENCE, rate_threshold=25.0, missing_threshold=0.10)
    alien = [f for f in findings if f.kind == "alien"]
    assert not alien, "Harrington emits feature values no gold treebank uses:\n" + \
        "\n".join(f"  {f.detail}" for f in alien)


@requires_corpus
@pytest.mark.xfail(strict=True, reason="Harrington PronType=Emp (98 tokens) not in any UD treebank: " + '0.4.0 data (frozen for the 0.4.1 models); fix in the next data version')
def test_harrington_agrees_at_default_threshold():
    """No ERROR-severity divergence from the gold consensus at 25pp."""
    findings = audit("harrington", REFERENCE, rate_threshold=25.0, missing_threshold=0.10)
    errors = [f for f in findings if f.severity == "ERROR"]
    assert not errors, "Harrington distribution diverges from gold consensus:\n" + \
        "\n".join(f"  [{f.kind}] {f.detail}" for f in errors)
