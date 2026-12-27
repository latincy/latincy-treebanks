#!/usr/bin/env python3
"""Content-consistency gate for a combined CoNLL-U split (closure audit, P0 check 7).

``audit_combined`` enforces routing and assembly. It cannot see content defects
that every downstream framework inherits. The 2026-10-12 Perseus investigation
found three, all of which passed it
(``.claude/reports/perseus-regression-2026-10-12.md``):

1. Un-inverted AGDT phrases. Harrington's converter relabels ``AuxP``/``AuxC`` to
   ``case``/``mark`` without moving heads, so prepositions and subordinators hang
   on the verb and govern their noun or clause.
2. Unharmonized closed-class UPOS. Harrington tags ``ille`` PRON and ``ut`` ADV,
   where every UD treebank has DET and SCONJ.
3. Placeholder trees. LASLA's segmentation scaffold (every token ``dep`` to the
   first) passes the null-HEAD filter, so the dep-filtered file is no longer
   dependency-filtered.

All checks run per ``# source_treebank`` block and report per source. The
REFERENCE for closed-class UPOS is the pooled non-``train_only`` (UD) sources.

    python scripts/validate/audit_consistency.py assets/combined/la_latincy-ud-train.conllu
    python scripts/validate/audit_consistency.py <file> --json report.json

Exit 1 if any check fails, 0 if clean.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

_MARKER = re.compile(r"#\s*source_treebank\s*=\s*(.+?)\s*$", re.IGNORECASE)

#: Thresholds. UD-proper treebanks measure 0-4.2% case->VERB/AUX and ~0 for the
#: two inversion counts (3.10.5/3.10.13); Harrington measures 84-85%.
MAX_CASE_TO_PREDICATE = 0.10
MAX_UNDER_FUNCTION_WORD = 0.02      # share of case/mark tokens that govern a content word
MAX_FLAT_DEP_SENTS = 0.05        # share of sentences that are flat `dep` stars
MIN_FORM_COUNT = 20                 # closed-class form must occur this often in a source
#: A train_only source's closed-class UPOS fails the gate only where the UD sources
#: themselves agree this strongly; weaker consensus (quod PRON/SCONJ, ne SCONJ/PART)
#: is a convention question, reported as REVIEW and not failing.
MIN_UD_CONSENSUS = 0.85
#: Closed-class forms whose UPOS the release must agree on across sources.
CLOSED_CLASS = (
    "ille", "illa", "illud", "illum", "hic", "haec", "hoc", "iste", "ista", "istud", "ipse", "idem",
    "is", "ea", "id", "qui", "quae", "quod", "ut", "uti", "ne", "cum", "si", "nisi", "quia",
    "quoniam", "tamquam", "tanquam", "et", "sed", "aut", "uel", "nec", "neque",
    "in", "ad", "ab", "ex", "de", "per", "sine", "esse", "est", "sunt", "erat", "fuit",
)
_CONTENT = {"NOUN", "PROPN", "PRON", "ADJ", "NUM", "DET", "VERB", "AUX"}


@dataclass
class SourceStats:
    sents: int = 0
    tokens: int = 0
    null_heads: int = 0
    case_mark: int = 0
    case: int = 0
    case_to_predicate: int = 0
    content_under_function_word: int = 0
    placeholder_sents: int = 0
    forms: dict = field(default_factory=lambda: defaultdict(Counter))


def _blocks(path: Path):
    """Yield (source, rows) per sentence; rows = list of 10-column token lines."""
    source, rows = None, []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line:
                if rows:
                    yield source, rows
                rows = []
                continue
            if line.startswith("#"):
                m = _MARKER.match(line)
                if m:
                    source = m.group(1).strip().lower()
                continue
            cols = line.split("\t")
            if len(cols) == 10 and cols[0].isdigit():
                rows.append(cols)
    if rows:
        yield source, rows


def collect(path: Path) -> dict[str, SourceStats]:
    stats: dict[str, SourceStats] = defaultdict(SourceStats)
    for source, rows in _blocks(path):
        s = stats[source or "?"]
        s.sents += 1
        s.tokens += len(rows)
        heads = [r[6] for r in rows]
        if any(h == "_" for h in heads):
            s.null_heads += sum(h == "_" for h in heads)
            for r in rows:
                if r[1].lower() in CLOSED_CLASS:
                    s.forms[r[1].lower()][r[3]] += 1
            continue
        nonroot = [r for r in rows if r[6] != "0"]
        if len(rows) > 2 and nonroot and all(r[7] == "dep" for r in nonroot) and len({r[6] for r in nonroot}) == 1:
            s.placeholder_sents += 1
        for r in rows:
            if r[1].lower() in CLOSED_CLASS:
                s.forms[r[1].lower()][r[3]] += 1
            rel = r[7].split(":")[0]
            if rel in ("case", "mark"):
                s.case_mark += 1
                if rel == "case":
                    s.case += 1
                    h = int(r[6])
                    if h and rows[h - 1][3] in ("VERB", "AUX"):
                        s.case_to_predicate += 1
            h = int(r[6])
            if h:
                head = rows[h - 1]
                if head[7].split(":")[0] in ("case", "mark") and r[3] in _CONTENT:
                    s.content_under_function_word += 1
    return stats


def _reference_sources(sources) -> set[str]:
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from treebanks import get_treebank_config  # noqa: PLC0415
        return {s for s in sources if not get_treebank_config(s).train_only}
    except Exception:  # noqa: BLE001 - registry unavailable: UD names by convention
        return {s for s in sources if s not in ("lasla", "harrington")}


def audit(path: Path) -> dict:
    stats = collect(path)
    ref = _reference_sources(stats)
    pooled: dict[str, Counter] = defaultdict(Counter)
    for src in ref:
        for form, c in stats[src].forms.items():
            pooled[form].update(c)
    ref_major = {f: (c.most_common(1)[0][0], c.most_common(1)[0][1] / sum(c.values()))
                 for f, c in pooled.items() if sum(c.values()) >= MIN_FORM_COUNT}

    violations, review, per_source = [], [], {}
    for src, s in sorted(stats.items()):
        row = {"sents": s.sents, "tokens": s.tokens, "null_heads": s.null_heads,
               "placeholder_sents": s.placeholder_sents}
        if s.case:
            row["case_to_predicate"] = round(s.case_to_predicate / s.case, 4)
            if s.case_to_predicate / s.case > MAX_CASE_TO_PREDICATE:
                violations.append(f"{src}: {s.case_to_predicate}/{s.case} case tokens attach to VERB/AUX "
                                  f"(> {MAX_CASE_TO_PREDICATE:.0%}): prepositional phrases not inverted")
        if s.case_mark:
            row["content_under_function_word"] = s.content_under_function_word
            if s.content_under_function_word / s.case_mark > MAX_UNDER_FUNCTION_WORD:
                violations.append(f"{src}: {s.content_under_function_word} content words headed by a case/mark "
                                  f"token ({s.case_mark} case/mark): function words govern their phrase")
        if s.sents and s.placeholder_sents / s.sents > MAX_FLAT_DEP_SENTS:
            violations.append(f"{src}: {s.placeholder_sents}/{s.sents} sentences are flat `dep` stars "
                              "(placeholder trees pass the null-HEAD filter)")
        diverge, soft = [], []
        for form, (major, share) in sorted(ref_major.items()):
            c = s.forms.get(form)
            if src in ref or not c or sum(c.values()) < MIN_FORM_COUNT:
                continue
            mine = c.most_common(1)[0][0]
            if mine != major:
                item = f"{form}: {mine} {c[mine]}/{sum(c.values())} (UD {major} {share:.0%})"
                (diverge if share >= MIN_UD_CONSENSUS else soft).append(item)
        if diverge:
            row["upos_divergence"] = diverge
            violations.append(f"{src}: closed-class UPOS diverges where UD sources agree >= "
                              f"{MIN_UD_CONSENSUS:.0%} on {len(diverge)} forms: "
                              + "; ".join(diverge[:8]) + (" …" if len(diverge) > 8 else ""))
        if soft:
            row["upos_review"] = soft
            review.append(f"{src}: UPOS differs on weak-consensus forms: " + "; ".join(soft))
        per_source[src] = row
    return {"file": str(path), "reference_sources": sorted(ref), "per_source": per_source,
            "violations": violations, "review": review}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("conllu", type=Path, nargs="+")
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args(argv)
    reports = [audit(p) for p in a.conllu]
    bad = 0
    for r in reports:
        print(f"== {r['file']}  (reference: {', '.join(r['reference_sources'])})")
        for v in r["violations"]:
            print(f"  FAIL {v}")
        for v in r["review"]:
            print(f"  REVIEW {v}")
        bad += len(r["violations"])
        if not r["violations"]:
            print("  OK")
    if a.json:
        a.json.write_text(json.dumps(reports, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
