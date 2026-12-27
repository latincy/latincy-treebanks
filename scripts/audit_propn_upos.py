#!/usr/bin/env python3
"""Proper-noun UPOS consistency audit / regression-lock gate (v3.10.8).

Verifies the corpus-consensus NOUN->PROPN reconciliation (harmonize.propn_upos)
against the real processed corpus. Three checks:

  A. INVARIANT (ERROR) — any token tagged PROPN whose lemma is lowercase.
     Enforces the forward invariant ``UPOS=PROPN => capitalized lemma``.
  B. CONFLICT (ERROR) — a consensus-PROPN lemma that is still majority-NOUN in
     some split (train/dev/test). After reconciliation this must be empty.
  C. RESIDUAL (WARN) — a consensus-PROPN lemma still tagged NOUN anywhere
     (per treebank/split). Visible-impact list: "did the general pass catch it?"

Runs on ``assets/processed`` (the per-treebank harmonized CoNLL-U, pre-combine —
before build_combined's sentence-initial-lowercase augmentation).

Usage:
    python scripts/audit_propn_upos.py
    python scripts/audit_propn_upos.py --strict         # exit 1 on any ERROR
    python scripts/audit_propn_upos.py --show 40
"""

import sys
from collections import Counter, defaultdict
from pathlib import Path

# Reuse the shared Finding dataclass + processed-corpus location.
from audit_tag_feat_distribution import Finding, PROCESSED_DIR
from harmonize.propn_upos import build_upos_consensus, _iter_lemma_upos


def _tb_split(path: Path) -> tuple[str, str]:
    """la_harrington-ud-train.conllu -> ('harrington', 'train')."""
    stem = path.name.rsplit(".", 1)[0]  # la_harrington-ud-train
    parts = stem.split("-")
    return parts[0].removeprefix("la_"), parts[-1]


def audit(
    processed_dir: Path = PROCESSED_DIR,
    threshold: float = 0.5,
    min_count: int = 10,
    min_treebanks: int = 2,
) -> tuple[list[Finding], list[dict]]:
    processed_dir = Path(processed_dir)
    consensus, manifest = build_upos_consensus(
        processed_dir, threshold=threshold, min_count=min_count, min_treebanks=min_treebanks
    )

    # lemma -> split -> Counter[upos]   and   lemma -> {(tb,split): noun_count}
    split_counts: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    residual_noun: dict[str, Counter] = defaultdict(Counter)
    invariant_hits: Counter = Counter()  # lemma -> count of PROPN-with-lowercase-lemma

    for path in sorted(processed_dir.glob("la_*-ud-*.conllu")):
        tb, split = _tb_split(path)
        for lemma, upos in _iter_lemma_upos(path):
            if upos == "PROPN" and lemma and lemma[0].islower():
                invariant_hits[lemma] += 1
            if not lemma or not lemma[0].isupper():
                continue
            split_counts[lemma][split][upos] += 1
            if lemma in consensus and upos == "NOUN":
                residual_noun[lemma][(tb, split)] += 1

    findings: list[Finding] = []

    # Check A — forward invariant: PROPN => capitalized lemma.
    for lemma, n in sorted(invariant_hits.items(), key=lambda x: -x[1]):
        findings.append(Finding(
            "invariant",
            f"PROPN with lowercase lemma: {lemma!r} x{n}",
            "ERROR",
        ))

    # Check B — a consensus-PROPN lemma majority-NOUN in some split.
    for lemma in sorted(consensus):
        for split, c in split_counts.get(lemma, {}).items():
            if c.get("NOUN", 0) > c.get("PROPN", 0):
                findings.append(Finding(
                    "conflict",
                    f"{lemma!r} majority-NOUN in {split}: "
                    f"NOUN={c.get('NOUN',0)} PROPN={c.get('PROPN',0)}",
                    "ERROR",
                ))

    # Check C — residual NOUN taggings of a consensus-PROPN lemma (visible impact).
    for lemma in sorted(residual_noun):
        locs = residual_noun[lemma]
        detail = ", ".join(f"{tb}/{sp}={n}" for (tb, sp), n in sorted(locs.items()))
        findings.append(Finding(
            "residual",
            f"{lemma!r} still NOUN in: {detail} (total {sum(locs.values())})",
            "WARN",
        ))

    return findings, manifest


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--min-count", type=int, default=10)
    ap.add_argument("--min-treebanks", type=int, default=2)
    ap.add_argument("--show", type=int, default=25, help="top consensus lemmas to print")
    ap.add_argument("--strict", action="store_true", help="exit non-zero on any ERROR")
    args = ap.parse_args()

    if not (PROCESSED_DIR / "la_harrington-ud-train.conllu").exists():
        print(f"Processed corpus not built at {PROCESSED_DIR}", file=sys.stderr)
        sys.exit(1)

    findings, manifest = audit(
        PROCESSED_DIR, args.threshold, args.min_count, args.min_treebanks
    )

    errors = [f for f in findings if f.severity == "ERROR"]
    warns = [f for f in findings if f.severity == "WARN"]

    print(f"PROPN UPOS consistency audit  (consensus lemmas: {len(manifest)})")
    print(f"  gate: threshold={args.threshold}, min_count={args.min_count}, "
          f"min_treebanks={args.min_treebanks}\n")

    by_kind = {
        "invariant": ("A. INVARIANT  PROPN => capitalized lemma", "ERROR"),
        "conflict":  ("B. CONFLICT   consensus-PROPN majority-NOUN in a split", "ERROR"),
        "residual":  ("C. RESIDUAL   consensus-PROPN still tagged NOUN", "WARN"),
    }
    for kind, (title, sev) in by_kind.items():
        items = [f for f in findings if f.kind == kind]
        status = "PASS" if not items else f"{len(items)} finding(s)"
        print(f"  [{'OK ' if not items else sev}] {title}: {status}")
        for f in items[:args.show]:
            print(f"         - {f.detail}")
        if len(items) > args.show:
            print(f"         ... and {len(items) - args.show} more")
        print()

    print("=" * 64)
    print(f"RESULT: {len(errors)} error(s), {len(warns)} warning(s)")
    if args.strict and errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
