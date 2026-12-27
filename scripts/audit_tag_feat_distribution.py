#!/usr/bin/env python3
"""Cross-treebank tag/feature distribution audit.

Verifies that a target treebank (default: Harrington) "agrees" in its UPOS,
XPOS, and morphological-feature distributions with the consensus of the other
harmonized treebanks. Surfaces anomalies a per-token invariant check would miss
— e.g. an invalid feature value that the converter emits at high frequency but
that NO gold treebank uses (the Tense=Perf class of bug), or a feature the gold
treebanks mark almost universally that the target omits (the PRON Person gap).

Three checks:
  1. ALIEN feature-values  — (feat=value) present in target but in 0 reference
     treebanks. Almost always a converter/encoding error.
  2. MISSING feature-values — (feat=value) common across reference treebanks
     (>= --missing-threshold of reference tokens, present in >= 2 reference
     treebanks) but absent from the target. Likely a gap.
  3. RATE divergence — for each (UPOS, feature-key), the fraction of that UPOS's
     tokens carrying the feature diverges from the reference mean by more than
     --rate-threshold percentage points. Catches "marked at the wrong rate"
     (the PRON Person gap: 16% vs 50%).

Reference set = all harmonized treebanks except the target and (by default)
LASLA, since LASLA is gold-morph but carries its own conventions on a few
features; pass --include-lasla to fold it into the reference consensus.

Usage:
    python scripts/audit_tag_feat_distribution.py
    python scripts/audit_tag_feat_distribution.py --target harrington --verbose
    python scripts/audit_tag_feat_distribution.py --rate-threshold 20
"""

import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "assets" / "processed"

# Treebanks whose train splits form the harmonized corpus. LASLA is listed but
# excluded from the reference consensus by default (see module docstring).
ALL_TREEBANKS = ["perseus", "proiel", "ittb", "llct", "circse", "udante", "lasla"]

# Minimum token count for a UPOS within a treebank before its per-UPOS feature
# rates are trusted (avoids noise from a handful of tokens).
MIN_UPOS_TOKENS = 50


def _parse_feats(raw: str) -> dict:
    if raw == "_":
        return {}
    out = {}
    for pair in raw.split("|"):
        if "=" in pair:
            k, v = pair.split("=", 1)
            out[k] = v
    return out


def iter_tokens(path: Path) -> Iterator[tuple[str, str, str, dict]]:
    """Yield (upos, xpos, lemma, feats) for each real token (skip MWT/empty)."""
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
            yield parts[3], parts[4], parts[2], _parse_feats(parts[5])


@dataclass
class TreebankStats:
    name: str
    n_tokens: int = 0
    featval: Counter = field(default_factory=Counter)      # (feat, val) -> count
    upos_n: Counter = field(default_factory=Counter)       # upos -> count
    upos_featkey: dict = field(default_factory=lambda: defaultdict(Counter))  # upos -> Counter(featkey)

    def add(self, upos: str, xpos: str, lemma: str, feats: dict) -> None:
        self.n_tokens += 1
        self.upos_n[upos] += 1
        for k, v in feats.items():
            self.featval[(k, v)] += 1
            self.upos_featkey[upos][k] += 1


def load_stats(treebank: str) -> TreebankStats | None:
    path = PROCESSED_DIR / f"la_{treebank}-ud-train.conllu"
    if not path.exists():
        return None
    st = TreebankStats(treebank)
    for upos, xpos, lemma, feats in iter_tokens(path):
        st.add(upos, xpos, lemma, feats)
    return st


@dataclass
class Finding:
    kind: str          # "alien" | "missing" | "rate"
    detail: str
    severity: str      # "ERROR" | "WARN"


def audit(
    target: str,
    reference: list[str],
    rate_threshold: float,
    missing_threshold: float,
) -> list[Finding]:
    tgt = load_stats(target)
    if tgt is None:
        print(f"Target treebank {target!r} not found in {PROCESSED_DIR}", file=sys.stderr)
        sys.exit(1)

    refs = [s for s in (load_stats(tb) for tb in reference) if s is not None]
    if not refs:
        print("No reference treebanks found.", file=sys.stderr)
        sys.exit(1)

    ref_tokens = sum(s.n_tokens for s in refs)
    ref_featval = Counter()
    ref_featval_tbs = defaultdict(set)      # (feat,val) -> set of ref treebanks
    for s in refs:
        ref_featval += s.featval
        for key in s.featval:
            ref_featval_tbs[key].add(s.name)

    findings: list[Finding] = []

    # --- Check 1: ALIEN feature-values (in target, in 0 reference treebanks) ---
    for (k, v), n in sorted(tgt.featval.items(), key=lambda x: -x[1]):
        if (k, v) not in ref_featval:
            pct = n / tgt.n_tokens * 100
            findings.append(Finding(
                "alien",
                f"{k}={v}  target={n:,} ({pct:.2f}%)  reference=0  "
                f"(not in any of {len(refs)} ref treebanks)",
                "ERROR",
            ))

    # --- Check 2: MISSING feature-values (common in reference, absent in target) ---
    for (k, v), n in sorted(ref_featval.items(), key=lambda x: -x[1]):
        ref_pct = n / ref_tokens * 100
        n_tbs = len(ref_featval_tbs[(k, v)])
        if ref_pct >= missing_threshold and n_tbs >= 2 and (k, v) not in tgt.featval:
            findings.append(Finding(
                "missing",
                f"{k}={v}  reference={ref_pct:.2f}% (in {n_tbs}/{len(refs)} tbs)  target=0",
                "WARN",
            ))

    # --- Check 3: per-(UPOS, feature-key) presence-rate divergence ---
    # Reference mean rate per (upos, featkey), averaged over every ref tb that
    # has that UPOS in sufficient quantity. A treebank that has the UPOS but
    # never marks the feature counts as 0% (NOT skipped) — otherwise a feature
    # that one treebank marks and five omit gets an inflated mean and the
    # target is wrongly flagged for agreeing with the five-treebank majority.
    upos_featkeys: dict = defaultdict(set)   # upos -> set of featkeys seen anywhere
    for s in refs:
        for upos in s.upos_n:
            for featkey in s.upos_featkey[upos]:
                upos_featkeys[upos].add(featkey)

    ref_rates: dict = defaultdict(list)
    for s in refs:
        for upos, n in s.upos_n.items():
            if n < MIN_UPOS_TOKENS:
                continue
            for featkey in upos_featkeys[upos]:
                c = s.upos_featkey[upos].get(featkey, 0)
                ref_rates[(upos, featkey)].append(c / n)

    keys = set(ref_rates) | {
        (u, k) for u in tgt.upos_featkey for k in tgt.upos_featkey[u]
    }
    rate_rows = []
    for (upos, featkey) in keys:
        if tgt.upos_n.get(upos, 0) < MIN_UPOS_TOKENS:
            continue
        gvals = ref_rates.get((upos, featkey), [])
        if not gvals:
            continue  # alien-on-UPOS is caught by check 1 at the value level
        gmean = sum(gvals) / len(gvals)
        trate = tgt.upos_featkey[upos][featkey] / tgt.upos_n[upos]
        delta = abs(trate - gmean) * 100
        if delta > rate_threshold:
            rate_rows.append((delta, upos, featkey, trate, gmean, len(gvals), len(refs)))
    for delta, upos, featkey, trate, gmean, ntbs, nref in sorted(rate_rows, reverse=True):
        findings.append(Finding(
            "rate",
            f"{upos} {featkey}: target={trate*100:.1f}%  ref_mean={gmean*100:.1f}% "
            f"(in {ntbs}/{nref} tbs)  delta={delta:.1f}pp",
            "WARN",
        ))

    return findings


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", default="harrington")
    ap.add_argument("--include-lasla", action="store_true",
                    help="fold LASLA into the reference consensus")
    ap.add_argument("--rate-threshold", type=float, default=25.0,
                    help="per-UPOS feature presence-rate divergence (pp) to flag")
    ap.add_argument("--missing-threshold", type=float, default=0.10,
                    help="min reference %% for a missing feat-value to be flagged")
    ap.add_argument("--verbose", "-v", action="store_true")
    ap.add_argument("--strict", action="store_true",
                    help="exit non-zero if any ERROR-severity finding is present")
    args = ap.parse_args()

    reference = [tb for tb in ALL_TREEBANKS if tb != args.target]
    if not args.include_lasla:
        reference = [tb for tb in reference if tb != "lasla"]

    findings = audit(args.target, reference, args.rate_threshold, args.missing_threshold)

    print(f"Tag/feature distribution audit: target={args.target!r}")
    print(f"Reference: {', '.join(reference)}\n")

    errors = [f for f in findings if f.severity == "ERROR"]
    warns = [f for f in findings if f.severity == "WARN"]

    by_kind = {
        "alien":   ("ALIEN feature-values (in target, in 0 reference tbs)", "ERROR"),
        "missing": ("MISSING feature-values (common in reference, absent in target)", "WARN"),
        "rate":    ("RATE divergence (per-UPOS feature presence rate)", "WARN"),
    }
    for kind, (title, sev) in by_kind.items():
        items = [f for f in findings if f.kind == kind]
        status = "PASS" if not items else f"{len(items)} finding(s)"
        print(f"  [{ 'OK ' if not items else sev}] {title}: {status}")
        for f in items:
            print(f"         - {f.detail}")
        print()

    print("=" * 64)
    print(f"RESULT: {len(errors)} error(s), {len(warns)} warning(s)")
    if errors:
        print("  ERROR-severity findings indicate likely converter/encoding bugs.")
    if args.strict and errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
