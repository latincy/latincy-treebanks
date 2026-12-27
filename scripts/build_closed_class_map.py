#!/usr/bin/env python3
"""Build the pooled_ud rows of data/upos/closed_class_map.tsv from a combined build (additive).

For each train-only source, a closed-class lemma (``data/conformance/closed_class_upos.tsv``)
gets an entry when the source's majority UPOS is outside the allowed set AND the pooled
UD sources (all splits) agree on one UPOS with share >= MIN_POOLED_SHARE and use the
source's majority UPOS < MAX_POOLED_ALT (else it is a real alternative reading); or, basis
``pooled_ud_absent``, the source's majority UPOS never occurs in the pooled UD and their top
UPOS is a majority (LASLA itaque CCONJ: UD gold ADV 0.83 / PART 0.17, CCONJ 0).
GENUINE_READINGS are never mapped. Existing rows
are kept (the table is additive) unless ``--rebuild``; a rebuild must read a combined
build made with ``LATINCY_CLOSED_CLASS_MAP=off``.

    .venv/bin/python scripts/build_closed_class_map.py scratch/build/combined
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "validate"))

from harmonize.closed_class import MAP_PATH  # noqa: E402
from conformance import PROFILE, blocks, load_closed_class  # noqa: E402

import srsly  # noqa: E402

MIN_POOLED_SHARE = 0.90
#: When the source's tag never occurs in the gold, any gold reading beats it: the gold majority.
MIN_POOLED_SHARE_ABSENT = 0.5
#: Lemmas whose train-only tag is a reading the gold barely samples, so the pooled
#: majority would mistag it (checked on examples with PJB, 2026-10-14).
GENUINE_READINGS = {
    # LASLA PRON = partitive "auri quantum uellet" (Plautus); UD's 94% ADV is ITTB "quantum ad";
    # the one partitive in UD gold is DET (CIRCSE "quantum malorum"), not ADV.
    "quantum",
}
MIN_POOLED_N = 50
MIN_SOURCE_N = 20
#: Skip when the pooled UD sources themselves use the source's majority UPOS this
#: often: a genuine alternative reading (iuxta/contra ADV vs ADP), not a convention.
MAX_POOLED_ALT = 0.05
FIELDS = ("source", "lemma", "to_upos", "pooled_share", "n_pooled", "source_majority", "n_source", "basis",
          "deprel_scope")


def derive(combined: Path, profile: dict, closed: dict[str, set[str]]) -> list[dict]:
    train_only = {s for s, c in profile.get("sources", {}).items() if c.get("train_only")}
    pooled: dict[str, Counter] = defaultdict(Counter)
    per_source: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    for split in ("train", "dev", "test"):
        for src, _sid, rows in blocks(combined / f"la_latincy-ud-{split}.conllu"):
            for r in rows:
                if src in train_only:
                    per_source[src][r[2]][r[3]] += 1
                else:
                    pooled[r[2]][r[3]] += 1
    out = []
    for src in sorted(per_source):
        for lemma, allowed in sorted(closed.items()):
            c = per_source[src].get(lemma)
            if not c or sum(c.values()) < MIN_SOURCE_N:
                continue
            major = c.most_common(1)[0][0]
            if major in allowed:
                continue
            pc = pooled.get(lemma)
            if not pc or sum(pc.values()) < MIN_POOLED_N:
                continue
            if lemma in GENUINE_READINGS:
                continue
            target, k = pc.most_common(1)[0]
            share = k / sum(pc.values())
            if pc[major] == 0 and share >= MIN_POOLED_SHARE_ABSENT:
                basis = "pooled_ud" if share >= MIN_POOLED_SHARE else "pooled_ud_absent"
            elif share >= MIN_POOLED_SHARE and pc[major] / sum(pc.values()) < MAX_POOLED_ALT:
                basis = "pooled_ud"
            else:
                continue
            out.append({"source": src, "lemma": lemma, "to_upos": target, "pooled_share": f"{share:.3f}",
                        "n_pooled": str(sum(pc.values())), "source_majority": major,
                        "n_source": str(sum(c.values())), "basis": basis})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("combined", type=Path)
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args(argv)
    # Policy rows are never rebuilt away; --rebuild replaces only pooled_ud rows.
    rows = {k: r for k, r in _existing().items()
            if not a.rebuild or not r.get("basis", "pooled_ud").startswith("pooled_ud")}
    for r in derive(a.combined, srsly.read_yaml(PROFILE), load_closed_class()):
        rows.setdefault((r["source"], r["lemma"]), r)
    MAP_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MAP_PATH, "w", encoding="utf-8") as fh:
        fh.write("# Closed-class UPOS map, all sources. basis=pooled_ud: built by scripts/build_closed_class_map.py\n")
        fh.write(f"# (additive; train-only source majority outside closed_class_upos.tsv, pooled UD share >= "
                 f"{MIN_POOLED_SHARE}, n >= {MIN_POOLED_N}); basis=pooled_ud_absent: the source's tag never occurs in "
                 f"the UD gold, mapped to the gold majority; basis=pjb_policy_<date>: PJB decision, all splits.\n")
        w = csv.DictWriter(fh, FIELDS, delimiter="\t", lineterminator="\n", restval="")
        w.writeheader()
        for key in sorted(rows):
            w.writerow(rows[key])
    print(f"{len(rows)} entries -> {MAP_PATH}")
    return 0


def _existing() -> dict:
    if not MAP_PATH.exists():
        return {}
    with open(MAP_PATH, encoding="utf-8") as fh:
        return {(r["source"], r["lemma"]): r
                for r in csv.DictReader((ln for ln in fh if not ln.startswith("#")), delimiter="\t")}


if __name__ == "__main__":
    sys.exit(main())
