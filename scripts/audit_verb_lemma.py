#!/usr/bin/env python3
"""VERB lemma citation-form audit / regression-lock gate.

Convention (standard Latin lexicography): a token tagged ``UPOS=VERB`` should be
lemmatised to the **1st person singular present indicative** — active for normal
verbs (``dico``, ``furo``, ``capio``), passive/deponent (``sequor``, ``loquor``),
with the usual defective/irregular exceptions (``coepi``, ``memini``, ``odi``,
``sum`` and its compounds, ``inquam``). A VERB whose lemma is still a participle
(``agens``), a supine/participial nominal (``missum``, ``significatum``), or an
infinitive (``-re``) is a harmonisation defect — the ``furens`` (VERB) -> ``furo``
case.

The six harmonised UD treebanks already conform ~99.8-100%; this gate keeps it
that way and emits the residual cleanup list for the harmonisation workflow. It is
NOT a sweeping change — it targets < 0.2% of VERB tokens.

Runs on ``assets/processed`` (per-treebank harmonised CoNLL-U, pre-combine).

Usage:
    python scripts/audit_verb_lemma.py
    python scripts/audit_verb_lemma.py --strict          # exit 1 on any violation
    python scripts/audit_verb_lemma.py --show 40
    python scripts/audit_verb_lemma.py --out reports/verb-lemma-violations.tsv
"""

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

from audit_tag_feat_distribution import Finding, PROCESSED_DIR, _parse_feats

# Closed set of irregular 1sg present lemmas that do not end in -o/-or/-i.
IRREGULAR_OK = {
    "sum", "adsum", "assum", "absum", "desum", "insum", "intersum", "praesum",
    "prosum", "subsum", "supersum", "obsum", "possum", "inquam",
}

# Impersonal verbs are 3sg-only; their conventional lemma IS the 3sg form
# (no *oporteo). These roots (with their prefixed compounds: dedecet, collibet,
# pertaedet, dispudet, ...) are legitimate, not violations of the 1sg rule.
IMPERSONAL_ROOTS = (
    "oportet", "licet", "decet", "libet", "lubet", "piget", "pudet", "taedet",
    "miseret", "refert", "interest", "liquet", "constat", "paenitet", "penitet",
)


def _tb_split(path: Path) -> tuple[str, str]:
    stem = path.name.rsplit(".", 1)[0]           # la_perseus-ud-train
    parts = stem.split("-")
    return parts[0].removeprefix("la_"), parts[-1]


def conforms(lemma: str) -> bool:
    """True if `lemma` looks like a 1sg-present verb citation form."""
    if not lemma or lemma == "_":
        return True                              # missing lemma is a different audit
    if lemma in IRREGULAR_OK:
        return True
    if lemma.endswith(IMPERSONAL_ROOTS):         # oportet, dedecet, collibet, ...
        return True
    return lemma.endswith(("o", "or", "i"))      # active / deponent / defective-perf


def violation_class(lemma: str) -> str:
    if lemma.endswith(("ns", "ntis")):
        return "participle(-ns)"
    if lemma.endswith(("tus", "sus", "xus")):
        return "perf_participle(-tus)"
    if lemma.endswith(("um", "us", "a", "e", "is", "er", "os")):
        return "nominal/adjective"
    if lemma.endswith(("re", "ri", "rier", "ari", "iri")):
        return "infinitive(-re)"
    return "other"


def iter_verb_rows(path: Path):
    """Yield (sent_id, tok_id, form, lemma, xpos, feats) for UPOS=VERB tokens."""
    sent_id = ""
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("# sent_id"):
                sent_id = line.split("=", 1)[1].strip()
                continue
            if line.startswith("#") or not line.strip():
                continue
            p = line.rstrip("\n").split("\t")
            if len(p) < 6 or "-" in p[0] or "." in p[0]:
                continue
            if p[3] != "VERB":
                continue
            yield sent_id, p[0], p[1], p[2], p[4], _parse_feats(p[5])


def audit(processed_dir: Path = PROCESSED_DIR):
    rows = []                                    # detailed violation records
    per_tb = defaultdict(lambda: [0, 0])         # tb -> [verb_tokens, violations]
    by_lemma = defaultdict(lambda: [0, set()])   # lemma -> [count, {treebanks}]
    by_class = Counter()

    for path in sorted(processed_dir.glob("la_*-ud-*.conllu")):
        tb, split = _tb_split(path)
        for sent_id, tok_id, form, lemma, xpos, feats in iter_verb_rows(path):
            per_tb[tb][0] += 1
            if conforms(lemma):
                continue
            per_tb[tb][1] += 1
            cls = violation_class(lemma)
            by_class[cls] += 1
            by_lemma[lemma][0] += 1
            by_lemma[lemma][1].add(tb)
            rows.append({
                "treebank": tb, "split": split, "sent_id": sent_id, "tok_id": tok_id,
                "form": form, "lemma": lemma, "xpos": xpos,
                "verbform": feats.get("VerbForm", ""), "class": cls,
            })

    findings = [
        Finding("verb_lemma",
                f"{lemma!r} x{n} on VERB tokens ({', '.join(sorted(tbs))})",
                "WARN")
        for lemma, (n, tbs) in sorted(by_lemma.items(), key=lambda x: -x[1][0])
    ]
    return findings, rows, per_tb, by_class


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--show", type=int, default=25)
    ap.add_argument("--strict", action="store_true", help="exit 1 on any violation")
    ap.add_argument("--out", type=Path, default=Path("reports/verb-lemma-violations.tsv"))
    args = ap.parse_args()

    if not PROCESSED_DIR.exists():
        print(f"Processed corpus not found at {PROCESSED_DIR}", file=sys.stderr)
        sys.exit(1)

    findings, rows, per_tb, by_class = audit()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    cols = ["treebank", "split", "sent_id", "tok_id", "form", "lemma",
            "xpos", "verbform", "class"]
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write("\t".join(cols) + "\n")
        for r in rows:
            fh.write("\t".join(str(r[c]) for c in cols) + "\n")

    total_verbs = sum(v[0] for v in per_tb.values())
    total_viol = sum(v[1] for v in per_tb.values())
    print("VERB lemma citation-form audit  (rule: lemma = 1sg present)\n")
    print(f"  {'treebank':<12}{'VERB toks':>10}{'violations':>12}{'%conform':>10}")
    for tb in sorted(per_tb):
        n, v = per_tb[tb]
        if n:
            print(f"  {tb:<12}{n:>10}{v:>12}{100*(n-v)/n:>9.2f}%")
    print(f"  {'-'*44}")
    print(f"  {'ALL':<12}{total_verbs:>10}{total_viol:>12}"
          f"{100*(total_verbs-total_viol)/total_verbs:>9.2f}%")

    print("\n  violation classes:")
    for cls, n in by_class.most_common():
        print(f"    {cls:<22}{n:>6}")

    print(f"\n  top offending lemmas (up to {args.show}):")
    for f in findings[:args.show]:
        print(f"    - {f.detail}")
    if len(findings) > args.show:
        print(f"    ... and {len(findings) - args.show} more")

    print(f"\n  wrote review queue: {args.out}  ({len(rows)} rows)")
    print("=" * 64)
    print(f"RESULT: {total_viol} violation(s) across {len(findings)} lemma(s)")
    if args.strict and total_viol:
        sys.exit(1)


if __name__ == "__main__":
    main()
