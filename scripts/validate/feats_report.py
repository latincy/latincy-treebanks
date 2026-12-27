#!/usr/bin/env python3
"""Markdown report on FEATS harmonization: before vs after, per treebank.

Compares two processed directories (per-treebank ``la_<tb>-ud-<split>.conllu``) and
writes markdown tables:

1. tokens whose FEATS changed, per treebank;
2. for every ``feats_policy`` entry in the conformance profile, the share of that
   slot's tokens (lemma-scoped where the rule is) carrying the feature, before -> after;
3. the most frequent feature additions/removals per treebank;
4. optionally, the lemma-controlled splits the conformance gate still reports
   (``--conformance-json`` from ``conformance.py --json`` on the after build).

Abbreviations (form ending '.') are excluded, as in the gate.

    python scripts/validate/feats_report.py --before OLD/processed --after NEW/processed \\
        --out report.md [--conformance-json conf.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import srsly

ROOT = Path(__file__).resolve().parents[2]
PROFILE = ROOT / "data" / "conformance" / "latincy.yaml"
SPLITS = ("train", "dev", "test")


def rows(path: Path):
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            cols = line.rstrip("\n").split("\t")
            if len(cols) == 10 and cols[0].isdigit():
                yield cols


def fd(s: str) -> dict:
    return dict(x.split("=", 1) for x in s.split("|") if "=" in x) if s not in ("_", "") else {}


def slot_label(upos: str, feats: dict) -> str:
    vf = feats.get("VerbForm")
    return f"{upos}/{vf}" if vf and upos in ("VERB", "AUX") else upos


def treebanks(d: Path) -> list[str]:
    return sorted({p.name.split("-ud-")[0][3:] for p in d.glob("la_*-ud-*.conllu")})


def norm_rules(policy: dict) -> list[tuple[str, str, str, set]]:
    out = []
    for label, rules in policy.items():
        for key, spec in rules.items():
            spec = {"rule": spec} if isinstance(spec, str) else spec
            out.append((label, key, spec["rule"], {x.lower() for x in spec.get("lemmas", [])}))
    return out


def collect(d: Path, tbs: list[str], rules) -> tuple[dict, dict]:
    """Per treebank: rule -> [slot tokens, with feature]; plus token feature lists for diffing."""
    pres = {tb: defaultdict(lambda: [0, 0]) for tb in tbs}
    feats_seq = {}
    for tb in tbs:
        seq = []
        for split in SPLITS:
            p = d / f"la_{tb}-ud-{split}.conllu"
            if not p.exists():
                continue
            for r in rows(p):
                f = fd(r[5])
                seq.append((r[1], f))
                if len(r[1]) > 1 and r[1].endswith("."):
                    continue
                label, lemma = slot_label(r[3], f), r[2].lower()
                for i, (rl, key, _rule, only) in enumerate(rules):
                    if rl == label and (not only or lemma in only):
                        c = pres[tb][i]
                        c[0] += 1
                        c[1] += key in f
        feats_seq[tb] = seq
    return pres, feats_seq


def verbforms(d: Path, tbs: list[str]) -> dict:
    """Per treebank: VerbForm value -> count, over VERB/AUX tokens."""
    out = {tb: Counter() for tb in tbs}
    for tb in tbs:
        for split in SPLITS:
            p = d / f"la_{tb}-ud-{split}.conllu"
            if p.exists():
                for r in rows(p):
                    if r[3] in ("VERB", "AUX"):
                        out[tb][fd(r[5]).get("VerbForm", "∅")] += 1
    return out


def pct(c) -> str:
    return f"{100 * c[1] / c[0]:.0f}" if c[0] else "–"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--before", type=Path, required=True)
    ap.add_argument("--after", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--profile", type=Path, default=PROFILE)
    ap.add_argument("--conformance-json", type=Path, default=None)
    ap.add_argument("--top", type=int, default=6)
    a = ap.parse_args(argv)

    rules = norm_rules(srsly.read_yaml(a.profile).get("feats_policy") or {})
    tbs = treebanks(a.after)
    before, seq_b = collect(a.before, tbs, rules)
    after, seq_a = collect(a.after, tbs, rules)

    import hashlib
    import subprocess
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip() or "unknown"
    dirty = bool(subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"],
                                capture_output=True, text=True).stdout.strip())
    prof_sha = hashlib.sha256(a.profile.read_bytes()).hexdigest()[:12]
    data = {"before": str(a.before), "after": str(a.after), "code_commit": commit, "dirty": dirty,
            "profile_sha256_12": prof_sha, "changed": {}, "policy": [], "transitions": {}}
    md = ["# FEATS harmonization report", "",
          f"- before: `{a.before}`", f"- after: `{a.after}`",
          f"- code: `{commit}`{' (uncommitted changes)' if dirty else ''}; "
          f"profile `{a.profile.name}` sha256 `{prof_sha}…` ({len(rules)} feats_policy rules)", ""]

    # 1. changed tokens + 3. top transitions
    md += ["## Tokens whose FEATS changed", "",
           "| treebank | tokens | changed | % |", "|---|---:|---:|---:|"]
    trans = {}
    for tb in tbs:
        b, af = seq_b.get(tb, []), seq_a.get(tb, [])
        if len(b) != len(af) or any(x[0] != y[0] for x, y in zip(b, af)):
            md.append(f"| {tb} | {len(af):,} | (token streams differ; not aligned) | |")
            continue
        changed, t = 0, Counter()
        for (_, fb), (_, fa) in zip(b, af):
            if fb != fa:
                changed += 1
                for k in set(fb) | set(fa):
                    if fb.get(k) != fa.get(k):
                        t[f"{k}: {fb.get(k, '∅')} → {fa.get(k, '∅')}"] += 1
        trans[tb] = t
        data["changed"][tb] = {"tokens": len(af), "changed": changed}
        data["transitions"][tb] = dict(t.most_common())
        md.append(f"| {tb} | {len(af):,} | {changed:,} | {100 * changed / max(len(af), 1):.1f} |")

    # 2. policy table
    md += ["", "## Policy features: % of the slot's tokens carrying the feature (before → after)", "",
           "Rule `required` should read 100 after; `forbidden` should read 0. "
           "`–` = treebank has no tokens in the slot.", "",
           "| slot | feature | rule | lemmas | " + " | ".join(tbs) + " |",
           "|---|---|---|---|" + "---:|" * len(tbs)]
    for i, (label, key, rule, only) in enumerate(rules):
        lem = ", ".join(sorted(only)[:5]) + ("…" if len(only) > 5 else "") if only else "all"
        cells = []
        for tb in tbs:
            cb, ca = before[tb][i], after[tb][i]
            cells.append("–" if not ca[0] and not cb[0] else f"{pct(cb)} → {pct(ca)}")
            data["policy"].append({"slot": label, "feature": key, "rule": rule, "lemmas": sorted(only),
                                   "treebank": tb, "before": list(cb), "after": list(ca)})
        md.append(f"| {label} | {key} | {rule} | {lem} | " + " | ".join(cells) + " |")

    vb, va = verbforms(a.before, tbs), verbforms(a.after, tbs)
    forms = sorted({v for c in list(vb.values()) + list(va.values()) for v in c})
    data["verbform"] = {tb: {"before": dict(vb[tb]), "after": dict(va[tb])} for tb in tbs}
    md += ["", "## VerbForm on VERB/AUX tokens (before → after)", "",
           "| treebank | " + " | ".join(forms) + " |", "|---|" + "---:|" * len(forms)]
    for tb in tbs:
        md.append(f"| {tb} | " + " | ".join(
            (f"{vb[tb][v]:,}" if vb[tb][v] == va[tb][v] else f"{vb[tb][v]:,} → {va[tb][v]:,}") for v in forms) + " |")

    md += ["", f"## Most frequent changes per treebank (top {a.top})", ""]
    for tb in tbs:
        if trans.get(tb):
            md.append(f"**{tb}**: " + "; ".join(f"{k} ({v:,})" for k, v in trans[tb].most_common(a.top)))
            md.append("")

    # 4. remaining gate splits
    if a.conformance_json and a.conformance_json.exists():
        conf = json.loads(a.conformance_json.read_text())
        rest = sorted((f for f in conf["findings"] if f["check"].startswith("feats_")),
                      key=lambda f: -f["count"])
        md += ["## Conformance gate after: FEATS findings", "",
               "| status | source | check | tokens | detail |", "|---|---|---|---:|---|"]
        md += [f"| {f['status']} | {f['source']} | {f['check']} | {f['count']:,} | {f['detail']} |" for f in rest]
        if not rest:
            md.append("| – | – | none | – | – |")
        data["gate_after"] = rest
    a.out.write_text("\n".join(md) + "\n", encoding="utf-8")
    a.out.with_suffix(".json").write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {a.out} (+ .json)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
