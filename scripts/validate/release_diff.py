#!/usr/bin/env python3
"""Drift gate: per-source change between the previous release and a candidate.

Compares combined splits (``la_latincy-ud-{train,dev,test}.conllu``) of the previous
snapshot tarball with a candidate combined directory, per ``# source_treebank``:

- sentences / tokens (relative change)
- null-HEAD tokens (syntax masked or unmasked)
- closed-class lemma majority UPOS (any flip)
- deprel distribution (total variation distance over base relations)
- UPOS distribution (total variation distance)

A source whose change exceeds a threshold must be named in the CHANGELOG section
being minted (``## v<version>``); otherwise the gate fails. This catches silent
content changes like Harrington's 3.10.5 -> 3.10.11 UPOS flip, which no changelog
entry mentioned.

    .venv/bin/python scripts/validate/release_diff.py \
        --previous assets/snapshots/treebanks-3.10.13.tar.gz \
        --candidate scratch/build/combined --version 0.4.0
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from conformance import load_closed_class  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CHANGELOG = ROOT / "CHANGELOG.md"
_MARKER = re.compile(r"#\s*source_treebank\s*=\s*(.+?)\s*$", re.IGNORECASE)
MAX_SIZE_CHANGE = 0.01      # relative change in sentences or tokens
MAX_TVD = 0.01              # total variation distance, deprel or UPOS distribution
MIN_LEMMA_N = 20


def _profile(lines) -> dict[str, dict]:
    prof: dict[str, dict] = defaultdict(lambda: {"sents": 0, "tokens": 0, "null_heads": 0,
                                                 "deprel": Counter(), "upos": Counter(),
                                                 "lemma_upos": defaultdict(Counter)})
    src, in_sent = "?", False
    for line in lines:
        line = line.rstrip("\n")
        if not line:
            in_sent = False
            continue
        if line.startswith("#"):
            m = _MARKER.match(line)
            if m:
                src = m.group(1).strip().lower()
            continue
        c = line.split("\t")
        if len(c) != 10 or not c[0].isdigit():
            continue
        p = prof[src]
        if not in_sent:
            p["sents"] += 1
            in_sent = True
        p["tokens"] += 1
        p["null_heads"] += c[6] == "_"
        p["deprel"][c[7].split(":")[0]] += 1
        p["upos"][c[3]] += 1
        p["lemma_upos"][c[2]][c[3]] += 1
    return prof


def load_previous(tar_path: Path) -> dict[str, dict[str, dict]]:
    out = {}
    with tarfile.open(tar_path) as tf:
        for split in ("train", "dev", "test"):
            f = tf.extractfile(f"combined/la_latincy-ud-{split}.conllu")
            out[split] = _profile(io.TextIOWrapper(f, encoding="utf-8"))
    return out


def load_candidate(combined: Path) -> dict[str, dict[str, dict]]:
    out = {}
    for split in ("train", "dev", "test"):
        with open(combined / f"la_latincy-ud-{split}.conllu", encoding="utf-8") as fh:
            out[split] = _profile(fh)
    return out


def _tvd(a: Counter, b: Counter) -> float:
    na, nb = sum(a.values()) or 1, sum(b.values()) or 1
    return 0.5 * sum(abs(a[k] / na - b[k] / nb) for k in set(a) | set(b))


def diff(prev: dict, cand: dict, closed: dict[str, set[str]]) -> list[dict]:
    changes = []
    for split in ("train", "dev", "test"):
        for src in sorted(set(prev[split]) | set(cand[split])):
            a, b = prev[split].get(src), cand[split].get(src)
            if a is None or b is None:
                changes.append({"split": split, "source": src, "kind": "added" if a is None else "removed"})
                continue
            items = []
            for k in ("sents", "tokens"):
                rel = (b[k] - a[k]) / max(a[k], 1)
                if abs(rel) > MAX_SIZE_CHANGE:
                    items.append(f"{k} {a[k]} -> {b[k]} ({rel:+.1%})")
            if (a["null_heads"] == 0) != (b["null_heads"] == 0) or abs(b["null_heads"] - a["null_heads"]) > 0.01 * max(a["tokens"], 1):
                items.append(f"null_heads {a['null_heads']} -> {b['null_heads']}")
            for k in ("deprel", "upos"):
                t = _tvd(a[k], b[k])
                if t > MAX_TVD:
                    moved = sorted(set(a[k]) | set(b[k]),
                                   key=lambda x: -abs(b[k][x] / max(b["tokens"], 1) - a[k][x] / max(a["tokens"], 1)))[:4]
                    items.append(f"{k} TVD {t:.3f} (" + ", ".join(f"{x} {a[k][x]}->{b[k][x]}" for x in moved) + ")")
            flips = []
            for lemma in closed:
                ca, cb = a["lemma_upos"].get(lemma), b["lemma_upos"].get(lemma)
                if ca and cb and sum(ca.values()) >= MIN_LEMMA_N and sum(cb.values()) >= MIN_LEMMA_N:
                    ma, mb = ca.most_common(1)[0][0], cb.most_common(1)[0][0]
                    if ma != mb:
                        flips.append(f"{lemma} {ma}->{mb}")
            if flips:
                items.append("closed-class majority " + ", ".join(flips[:8]))
            if items:
                changes.append({"split": split, "source": src, "kind": "changed", "items": items})
    return changes


def changelog_section(version: str, path: Path = CHANGELOG) -> str:
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    m = re.search(rf"^## v?{re.escape(version)}\b.*?(?=^## |\Z)", text, re.M | re.S)
    return m.group(0) if m else ""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--previous", type=Path, required=True)
    ap.add_argument("--candidate", type=Path, required=True)
    ap.add_argument("--version", required=True)
    ap.add_argument("--changelog", type=Path, default=CHANGELOG)
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args(argv)
    changes = diff(load_previous(a.previous), load_candidate(a.candidate), load_closed_class())
    section = changelog_section(a.version, a.changelog).lower()
    fails = 0
    print(f"== release diff {a.previous.name} -> {a.candidate} (v{a.version}; "
          f"CHANGELOG section {'found' if section else 'MISSING'})")
    for c in changes:
        named = bool(section) and re.search(rf"\b{re.escape(c['source'])}\b", section) is not None
        c["status"] = "NAMED" if named else "FAIL"
        fails += not named
        print(f"  {c['status']:<6} {c['split']:<5} {c['source']:<11} {c['kind']:<8} " + "; ".join(c.get("items", [])))
    if not changes:
        print("  no source changed beyond thresholds")
    if a.json:
        a.json.write_text(json.dumps(changes, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
