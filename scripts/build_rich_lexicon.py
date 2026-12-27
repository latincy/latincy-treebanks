#!/usr/bin/env python3
"""Build data/feats/rich_lexicon.tsv from a processed build made with LATINCY_RICH_FEATS=raw.

The raw-mode build keeps every source's own Degree/PronType/NumType/AdvType (normalized to
the UD inventory) on harmonized lemmas and forms. From it:

- **lemma rows** (PronType, NumType, AdvType): the candidate value is the plurality among
  all marked tokens of (UPOS, lemma, feature). Each source with >= MIN_SRC_TOKENS tokens of
  the lemma whose own scheme uses that value casts ONE vote (marks the lemma on >= half
  its tokens, or not) — token volume never decides, and a source whose scheme lacks the
  value (LASLA marks ADV PronType only Int/Rel) does not vote. Majority yes -> the value
  (fill/override); majority no -> ``-`` (remove the minority source's marking: LASLA
  NumType on paucus); tie -> no row. PJB 2026-10-13: maximal consistency, overcorrection
  acceptable ("easy enough to roll back here-and-there errors post hoc").
- **Degree, degree-capable lemmas** (value ``Pos*``): lemmas carrying Degree on >= MIN_SHARE
  of their tokens in the sources that mark Degree fully (coverage >= FULL_DEGREE); for ADV
  and DET also attested as Cmp/Abs >= max(3, 2% of its tokens) (gradable), since LASLA marks
  Pos on every adverb and on quantifier determiners (totus, reliquus).
- **Degree, form rows**: (UPOS, lowercased form) -> Degree from those same full sources,
  share >= MIN_SHARE, n >= MIN_N_FORM; plus Cmp/Abs forms from every source that marks them.

    LATINCY_RICH_FEATS=raw <build>  ->  .venv/bin/python scripts/build_rich_lexicon.py <processed>
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harmonize.rich_feats import LEXICON, LEMMA_FEATURES, RICH_BY_UPOS  # noqa: E402

ANNOTATES = 0.02
FULL_DEGREE = 0.80
MIN_SHARE = 0.95
MIN_N_LEMMA = 10
MIN_N_FORM = 3
MIN_SRC_TOKENS = 5
_NAME = re.compile(r"^la_(.+)-ud-(train|dev|test)\.conllu$")


def read(processed: Path):
    for p in sorted(processed.glob("la_*-ud-*.conllu")):
        m = _NAME.match(p.name)
        if not m:
            continue
        src = m.group(1)
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                c = line.rstrip("\n").split("\t")
                if len(c) == 10 and c[0].isdigit() and c[3] in RICH_BY_UPOS:
                    feats = dict(x.split("=", 1) for x in c[5].split("|") if "=" in x) if c[5] != "_" else {}
                    yield src, c[3], c[2].lower(), c[1].lower(), feats


def build(processed: Path) -> list[tuple]:
    n = Counter()                                        # (src, upos)
    cov = Counter()                                      # (src, upos, feature)
    toks = []
    for src, upos, lemma, form, feats in read(processed):
        n[(src, upos)] += 1
        for f in RICH_BY_UPOS[upos]:
            if f in feats:
                cov[(src, upos, f)] += 1
        toks.append((src, upos, lemma, form, feats))
    annot = {(s, u, f) for (s, u, f), k in cov.items() if k / n[(s, u)] >= ANNOTATES}
    full = {(s, u) for (s, u, f), k in cov.items() if f == "Degree" and k / n[(s, u)] >= FULL_DEGREE}

    lemma_votes: dict = defaultdict(lambda: defaultdict(Counter))   # (upos, lemma, f) -> src -> values
    deg_lemma: dict = defaultdict(Counter)
    deg_form: dict = defaultdict(Counter)
    graded: Counter = Counter()                          # (upos, lemma) seen Cmp/Abs anywhere
    for src, upos, lemma, form, feats in toks:
        if feats.get("Degree") in ("Cmp", "Abs"):
            graded[(upos, lemma)] += 1
    for src, upos, lemma, form, feats in toks:
        for f in LEMMA_FEATURES:
            if f in RICH_BY_UPOS[upos] and (src, upos, f) in annot:
                lemma_votes[(upos, lemma, f)][src][feats.get(f, "-")] += 1
        if "Degree" in RICH_BY_UPOS[upos]:
            if (src, upos) in full:
                deg_lemma[(upos, lemma)]["yes" if "Degree" in feats else "no"] += 1
                deg_form[(upos, form)][feats.get("Degree", "-")] += 1
            elif feats.get("Degree") in ("Cmp", "Abs"):
                deg_form[(upos, form)][feats["Degree"]] += 1

    rows = []
    # Source-level scheme: the values each source uses for (UPOS, feature) at all.
    scheme: dict = defaultdict(set)
    for (upos, lemma, f), per_src in lemma_votes.items():
        for src, c in per_src.items():
            scheme[(src, upos, f)].update(v for v in c if v != "-")
    for (upos, lemma, f), per_src in sorted(lemma_votes.items()):
        marked = Counter()
        for c in per_src.values():
            marked.update({v: k for v, k in c.items() if v != "-"})
        if not marked:
            continue
        value, _ = marked.most_common(1)[0]
        # One vote per source with enough tokens whose scheme uses this value; token
        # volume never decides (LASLA outnumbers every other source together).
        voters = {s: c for s, c in per_src.items()
                  if sum(c.values()) >= MIN_SRC_TOKENS and value in scheme[(s, upos, f)]}
        if not voters:
            continue
        yes = sum(1 for c in voters.values() if (sum(c.values()) - c["-"]) / sum(c.values()) >= 0.5)
        m = sum(marked.values())
        share = marked[value] / m
        if yes * 2 > len(voters) and m >= MIN_N_LEMMA:
            rows.append(("lemma", upos, lemma, f, value, round(share, 3), m))
        elif yes * 2 < len(voters):
            rows.append(("lemma", upos, lemma, f, "-", round(1 - yes / len(voters), 3), len(voters)))
    for (upos, lemma), c in sorted(deg_lemma.items()):
        tot = sum(c.values())
        # ADV/DET: LASLA marks Degree=Pos on nearly every adverb (ibi, tum, semper); only a
        # lemma attested in a comparative/superlative form somewhere is gradable.
        if upos in ("ADV", "DET") and graded[(upos, lemma)] < max(3, 0.02 * sum(c.values())):
            continue
        if tot >= MIN_N_LEMMA and c["yes"] / tot >= MIN_SHARE:
            rows.append(("lemma", upos, lemma, "Degree", "Pos*", round(c["yes"] / tot, 3), tot))
    for (upos, form), c in sorted(deg_form.items()):
        tot = sum(c.values())
        v, k = c.most_common(1)[0]
        if v != "-" and tot >= MIN_N_FORM and k / tot >= MIN_SHARE:
            rows.append(("form", upos, form, "Degree", v, round(k / tot, 3), tot))
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("processed", type=Path)
    ap.add_argument("--out", type=Path, default=LEXICON)
    a = ap.parse_args(argv)
    rows = build(a.processed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.write("# Built by scripts/build_rich_lexicon.py from a LATINCY_RICH_FEATS=raw build — do not edit.\n")
        fh.write(f"# ANNOTATES={ANNOTATES} FULL_DEGREE={FULL_DEGREE} MIN_SHARE={MIN_SHARE} "
                 f"MIN_N_LEMMA={MIN_N_LEMMA} MIN_N_FORM={MIN_N_FORM}\n")
        fh.write("kind\tupos\tkey\tfeature\tvalue\tshare\tn\n")
        for r in rows:
            fh.write("\t".join(map(str, r)) + "\n")
    kinds = Counter((r[0], r[3]) for r in rows)
    print(f"{len(rows)} rows -> {a.out}: " + ", ".join(f"{k}/{f} {v}" for (k, f), v in sorted(kinds.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
