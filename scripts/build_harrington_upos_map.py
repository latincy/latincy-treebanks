#!/usr/bin/env python3
"""Build data/upos/harrington_upos_map.tsv (reproducible; mirrors build_casing_consensus.py).

Aligns the Harrington converter + harmonization (map disabled) over AGDT v2.1 with
processed UD-Perseus (``scripts/validate/harrington_reference.py``), then keeps a
(lemma, from_upos[, deprel]) -> to_upos entry only when:

- processed Perseus gives ``to_upos`` for >= MIN_SHARE of the aligned tokens (n >= MIN_N),
- the pooled UD sources (circse/ittb/llct/proiel/udante) also have ``to_upos`` as the
  lemma's majority with share >= MIN_POOLED_SHARE (n >= MIN_POOLED) — Perseus alone
  never sets a convention (it is an older treebank this repo harmonizes away from).

A lemma-wide entry (deprel ``*``) is tried first; if it fails the share test, entries
conditioned on the token's deprel base are tried instead.

    .venv/bin/python scripts/build_harrington_upos_map.py
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "validate"))

from harmonize.harrington_upos import MAP_PATH  # noqa: E402
import harrington_reference as ref  # noqa: E402

MIN_N = 5
MIN_SHARE = 0.90
MIN_POOLED = 20
MIN_POOLED_SHARE = 0.85


def collect(ours, reference):
    """(lemma, our_upos, deprel_base) -> Counter(perseus_upos) over form-identical sentences."""
    groups: dict[tuple[str, str, str], Counter] = defaultdict(Counter)
    for sid in set(ours) & set(reference):
        a, b = ours[sid], reference[sid]
        if [t.form.lower() for t in a] != [t.form.lower() for t in b]:
            continue
        for x, y in zip(a, b):
            groups[(x.lemma, x.upos, x.deprel.split(":")[0])][y.upos] += 1
    return groups


def derive(groups, pooled):
    by_lemma: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for (lemma, upos, _), c in groups.items():
        by_lemma[(lemma, upos)].update(c)

    def accept(lemma, upos, c):
        n = sum(c.values())
        if n < MIN_N:
            return None
        target, k = c.most_common(1)[0]
        if target == upos or k / n < MIN_SHARE:
            return None
        pu = pooled.get(lemma)
        if not pu or pu[2] < MIN_POOLED or pu[1] < MIN_POOLED_SHARE or pu[0] != target:
            return None
        return target, n, k / n, pu

    rows = []
    for (lemma, upos), c in sorted(by_lemma.items()):
        hit = accept(lemma, upos, c)
        if hit:
            rows.append((lemma, upos, "*", *hit))
            continue
        for (l2, u2, dep), c2 in sorted(groups.items()):
            if (l2, u2) == (lemma, upos):
                hit = accept(lemma, upos, c2)
                if hit:
                    rows.append((lemma, upos, dep, *hit))
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agdt", type=Path, default=ref.DEFAULT_AGDT)
    ap.add_argument("--processed", type=Path, default=ref.PROCESSED)
    ap.add_argument("--out", type=Path, default=MAP_PATH)
    a = ap.parse_args(argv)
    os.environ["LATINCY_HARRINGTON_UPOS_MAP"] = "off"
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "raw" / "la_harrington-ud-train.conllu"
        raw.parent.mkdir()
        ref.convert_agdt(a.agdt, raw)
        ours = ref.read_conllu(ref.harmonize_as_harrington(raw, Path(tmp) / "out"))
    reference = {}
    for split in ("train", "dev", "test"):
        p = a.processed / f"la_perseus-ud-{split}.conllu"
        if p.exists():
            reference.update(ref.read_conllu(p))
    rows = derive(collect(ours, reference), ref.pooled_upos(a.processed))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.write("# Built by scripts/build_harrington_upos_map.py — do not edit by hand.\n")
        fh.write(f"# Source: AGDT v2.1 (vendor/agdt-v2.1/latin, PIN file) vs processed UD-Perseus; "
                 f"MIN_N={MIN_N} MIN_SHARE={MIN_SHARE} MIN_POOLED={MIN_POOLED} "
                 f"MIN_POOLED_SHARE={MIN_POOLED_SHARE}\n")
        fh.write("lemma\tfrom_upos\tdeprel\tto_upos\tn_aligned\tperseus_share\tpooled_ud\n")
        for lemma, frm, dep, to, n, share, pu in rows:
            fh.write(f"{lemma}\t{frm}\t{dep}\t{to}\t{n}\t{share:.3f}\t{pu[0]} {pu[1]:.3f} n={pu[2]}\n")
    print(f"wrote {len(rows)} entries -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
