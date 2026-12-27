#!/usr/bin/env python3
"""UD validator gate: official ``udvalidate`` (udtools, level 3, ``--lang la``) per source file.

Runs the validator on every ``la_<source>-ud-<split>.conllu`` in a processed directory,
counts ERROR incidents by (source, split, test id) and compares them with the committed
baseline ``data/conformance/ud_baseline.tsv``: a count above its ceiling, or a test id
with no ceiling, fails. Ceilings may only fall (``--write-baseline`` refuses to raise one
unless ``--allow-raise``). WARNING incidents are counted and reported, never gated.

Sources with ``syntax: false`` in the profile skip the tests that need a tree
(``invalid-head``, ``unknown-head``): LASLA carries HEAD '_' by design.

    .venv/bin/python scripts/validate/ud_validate.py assets/processed --json report.json
    .venv/bin/python scripts/validate/ud_validate.py assets/processed --write-baseline
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import srsly

ROOT = Path(__file__).resolve().parents[2]
PROFILE = ROOT / "data" / "conformance" / "latincy.yaml"
BASELINE = ROOT / "data" / "conformance" / "ud_baseline.tsv"
LEVEL = 3
SYNTAX_TESTS = ("invalid-head", "unknown-head")
_INCIDENT = re.compile(r"\[L(\d) (\w+) ([\w-]+)\]")
_NAME = re.compile(r"^la_(.+)-ud-(train|dev|test)\.conllu$")


def _validator() -> str:
    exe = Path(sys.executable).parent / "udvalidate"
    if exe.exists():
        return str(exe)
    found = shutil.which("udvalidate")
    if not found:
        raise SystemExit("udvalidate not found (pip package udtools==0.2.8, see requirements.txt)")
    return found


def validate_file(path: Path, syntax: bool) -> tuple[Counter, Counter]:
    cmd = [_validator(), "--lang", "la", "--level", str(LEVEL), "--max-err", "0", str(path)]
    if not syntax:
        cmd[1:1] = ["--exclude", *SYNTAX_TESTS]
    out = subprocess.run(cmd, capture_output=True, text=True)
    errors, warnings = Counter(), Counter()
    for line in (out.stdout + out.stderr).splitlines():
        m = _INCIDENT.search(line)
        if m:
            (warnings if m.group(2) == "WARNING" else errors)[m.group(3)] += 1
    return errors, warnings


def run(processed: Path, profile: dict, jobs: int = 4) -> dict[tuple[str, str], dict]:
    sources_cfg = profile.get("sources", {})
    files = []
    for p in sorted(processed.glob("la_*-ud-*.conllu")):
        m = _NAME.match(p.name)
        if m:
            files.append((m.group(1), m.group(2), p))
    with ThreadPoolExecutor(max_workers=jobs) as ex:
        results = ex.map(lambda f: validate_file(f[2], sources_cfg.get(f[0], {}).get("syntax", True) is not False),
                         files)
        return {(src, split): {"errors": e, "warnings": w} for (src, split, _), (e, w) in zip(files, results)}


def load_baseline(path: Path = BASELINE) -> dict[tuple[str, str, str], int]:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as fh:
        rows = csv.DictReader((ln for ln in fh if not ln.startswith("#")), delimiter="\t")
        return {(r["source"], r["split"], r["test"]): int(r["max_count"]) for r in rows}


def compare(results, baseline) -> list[dict]:
    out = []
    for (src, split), r in sorted(results.items()):
        for test, n in sorted(r["errors"].items()):
            cap = baseline.get((src, split, test))
            status = "OK" if cap is not None and n <= cap else "FAIL"
            out.append({"source": src, "split": split, "test": test, "count": n, "max_count": cap,
                        "status": status})
    return out


def write_baseline(results, old, allow_raise: bool, path: Path = BASELINE) -> list[str]:
    raised = []
    rows = []
    for (src, split), r in sorted(results.items()):
        for test, n in sorted(r["errors"].items()):
            cap = old.get((src, split, test))
            if cap is not None and n > cap:
                raised.append(f"{src} {split} {test}: {cap} -> {n}")
                if not allow_raise:
                    n = cap
            rows.append((src, split, test, n))
    if raised and not allow_raise:
        return raised
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f"# UD validator (udtools 0.2.8, level {LEVEL}, --lang la) ERROR ceilings per source/split/test.\n")
        fh.write("# Written by scripts/validate/ud_validate.py --write-baseline. Counts may only fall.\n")
        fh.write("source\tsplit\ttest\tmax_count\n")
        for src, split, test, n in rows:
            fh.write(f"{src}\t{split}\t{test}\t{n}\n")
    return raised


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("processed", type=Path)
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--write-baseline", action="store_true")
    ap.add_argument("--allow-raise", action="store_true")
    a = ap.parse_args(argv)
    results = run(a.processed, srsly.read_yaml(PROFILE), a.jobs)
    baseline = load_baseline()
    if a.write_baseline:
        raised = write_baseline(results, baseline, a.allow_raise)
        if raised and not a.allow_raise:
            print("refusing to raise ceilings (use --allow-raise):\n  " + "\n  ".join(raised))
            return 1
        print(f"baseline written: {BASELINE}")
        return 0
    rows = compare(results, baseline)
    fails = [r for r in rows if r["status"] == "FAIL"]
    warn = Counter()
    for r in results.values():
        warn.update(r["warnings"])
    print(f"== UD validator L{LEVEL} {a.processed}  ({len(fails)} FAIL; warnings: "
          + ", ".join(f"{k} {v}" for k, v in warn.most_common(4)) + ")")
    for r in rows:
        if r["status"] == "FAIL":
            print(f"  FAIL  {r['source']:<11} {r['split']:<5} {r['test']:<28} {r['count']:>7}  (ceiling {r['max_count']})")
    if a.json:
        a.json.write_text(json.dumps({"rows": rows, "warnings": dict(warn)}, indent=2) + "\n", encoding="utf-8")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
