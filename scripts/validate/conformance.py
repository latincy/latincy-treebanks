#!/usr/bin/env python3
"""Conformance gate: combined splits vs the LatinCy profile (blocking in the mint).

Checks every ``# source_treebank`` block of ``la_latincy-ud-{train,dev,test}.conllu``
(and the dependency-filtered ``la_latincydep-ud-*``) against
``data/conformance/latincy.yaml`` + ``closed_class_upos.tsv``:

- tree validity (one root, valid heads, no cycles) for syntax-bearing sources
- column masking: ``syntax: false`` sources carry HEAD '_' and are absent from the dep file
- train-only sources absent from dev/test; dep file differs from full when a source is masked
- leakage: no train sentence (fingerprint, >= 16 letters) occurs in dev/test
- relation inventory
- structure: `case` attached to predicates, content words under case/mark, flat `dep` stars
- function-word leaves (case/mark/cc/cop/aux/det) and relation->UPOS constraints
- closed-class lemma UPOS (data table + PJB policy)
- FEATS key consistency across sources, lemma-controlled: for one (lemma, UPOS, VerbForm)
  slot, a feature present on >= ``feats_present`` of one source's tokens and on <=
  ``feats_absent`` of another's is a convention split (REVIEW); a slot covered by
  ``feats_policy`` (required | forbidden) FAILs per violating source

Each finding is (source, check, count, detail). ``data/conformance/allowlist.tsv`` caps a
known finding at ``max_count`` (counts may only fall); anything over its cap or not
allowlisted fails. Exit 1 on any failure.

    .venv/bin/python scripts/validate/conformance.py assets/combined --json report.json
    .venv/bin/python scripts/validate/conformance.py assets/combined --seed-closed-class
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import srsly

ROOT = Path(__file__).resolve().parents[2]
PROFILE = ROOT / "data" / "conformance" / "latincy.yaml"
CLOSED_CLASS = ROOT / "data" / "conformance" / "closed_class_upos.tsv"
ALLOWLIST = ROOT / "data" / "conformance" / "allowlist.tsv"
MIN_FP_LEN = 16
_MARKER = re.compile(r"#\s*source_treebank\s*=\s*(.+?)\s*$", re.IGNORECASE)
_CONTENT = {"NOUN", "PROPN", "PRON", "ADJ", "NUM", "DET", "VERB", "AUX"}
#: Closed-class UPOS used to pick the lemmas the seed table covers.
_CLOSED_UPOS = {"DET", "PRON", "ADP", "SCONJ", "CCONJ", "PART", "AUX"}


@dataclass
class Finding:
    source: str
    check: str
    count: int
    detail: str
    status: str = "FAIL"   # FAIL | ALLOWED | REVIEW (reported, never fails)


@dataclass
class Stats:
    sents: int = 0
    tokens: int = 0
    null_head_tokens: int = 0
    tree_errors: Counter = field(default_factory=Counter)
    bad_relations: Counter = field(default_factory=Counter)
    case: int = 0
    case_to_pred: int = 0
    case_mark: int = 0
    content_under_fw: int = 0
    placeholder: int = 0
    leaf: Counter = field(default_factory=Counter)
    leaf_bad: Counter = field(default_factory=Counter)
    rel: dict = field(default_factory=lambda: defaultdict(Counter))
    lemma_upos: dict = field(default_factory=lambda: defaultdict(Counter))
    # (lemma, UPOS, VerbForm) -> token count / Counter of FEATS keys present
    slot_n: Counter = field(default_factory=Counter)
    slot_feats: dict = field(default_factory=lambda: defaultdict(Counter))


def feats_slot(r) -> tuple[tuple[str, str, str], list[str]]:
    """(lemma, UPOS, VerbForm) slot and FEATS keys of one row."""
    feats = dict(x.split("=", 1) for x in r[5].split("|") if "=" in x) if r[5] != "_" else {}
    return (r[2].lower(), r[3], feats.get("VerbForm", "")), list(feats)


def slot_label(upos: str, verbform: str) -> str:
    return f"{upos}/{verbform}" if verbform else upos


def blocks(path: Path):
    """Yield (source, sent_id, rows) per sentence; rows = 10-column integer-id lines."""
    source, sid, rows = "?", None, []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line:
                if rows:
                    yield source, sid, rows
                sid, rows = None, []
                continue
            if line.startswith("#"):
                m = _MARKER.match(line)
                if m:
                    source = m.group(1).strip().lower()
                elif line.startswith("# sent_id"):
                    sid = line.split("=", 1)[1].strip()
                continue
            cols = line.split("\t")
            if len(cols) == 10 and cols[0].isdigit():
                rows.append(cols)
    if rows:
        yield source, sid, rows


def fingerprint(rows) -> str:
    raw = "".join(r[1] for r in rows)
    return re.sub(r"[^a-z]", "", raw.lower().replace("v", "u").replace("j", "i"))


def tree_error(rows) -> str | None:
    ids = {r[0] for r in rows}
    roots = [r for r in rows if r[6] == "0"]
    if len(roots) != 1:
        return "no_root" if not roots else "multi_root"
    heads = {r[0]: r[6] for r in rows}
    for r in rows:
        if r[6] != "0" and r[6] not in ids:
            return "bad_head"
    for start in heads:
        seen, cur = set(), start
        while cur != "0":
            if cur in seen:
                return "cycle"
            seen.add(cur)
            cur = heads.get(cur, "0")
    return None


def collect(path: Path, profile: dict, stats: dict[str, Stats]):
    relations = set(profile["relations"])
    leaf_rel = set(profile["leaf_relations"])
    leaf_ok = set(profile["leaf_allowed_children"])
    rel_upos = profile["rel_upos"]
    for source, _sid, rows in blocks(path):
        s = stats[source]
        s.sents += 1
        s.tokens += len(rows)
        for r in rows:
            s.lemma_upos[r[2]][r[3]] += 1
            if not (len(r[1]) > 1 and r[1].endswith(".")):   # abbreviations: features unrecoverable
                slot, keys = feats_slot(r)
                s.slot_n[slot] += 1
                s.slot_feats[slot].update(keys)
        nulls = sum(r[6] == "_" for r in rows)
        s.null_head_tokens += nulls
        if nulls:
            continue
        err = tree_error(rows)
        if err:
            s.tree_errors[err] += 1
            continue
        nonroot = [r for r in rows if r[6] != "0"]
        if len(rows) > 2 and nonroot and all(r[7] == "dep" for r in nonroot) and len({r[6] for r in nonroot}) == 1:
            s.placeholder += 1
        kids = defaultdict(list)
        for r in rows:
            kids[r[6]].append(r)
        for r in rows:
            if r[7] not in relations:
                s.bad_relations[r[7]] += 1
            base = r[7].split(":")[0]
            head = rows[int(r[6]) - 1] if r[6] != "0" else None
            if base in rel_upos:
                s.rel[base][r[3]] += 1
            if base in ("case", "mark"):
                s.case_mark += 1
            if base == "case":
                s.case += 1
                if head and head[3] in ("VERB", "AUX"):
                    s.case_to_pred += 1
            if head and head[7].split(":")[0] in ("case", "mark") and r[3] in _CONTENT:
                s.content_under_fw += 1
            if base in leaf_rel:
                s.leaf[base] += 1
                if any(k[7].split(":")[0] not in leaf_ok for k in kids[r[0]]):
                    s.leaf_bad[base] += 1


def load_closed_class(path: Path = CLOSED_CLASS, profile_path: Path = PROFILE) -> dict[str, set[str]]:
    """Seeded allowed-UPOS table, plus the profile's ``closed_class_extra_upos`` (PJB
    decisions that a closed-class lemma has a genuine reading in another class: the
    adverb hic "here", quid "why"; kept in the profile so a re-seed does not drop them)."""
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as fh:
        rows = csv.DictReader((ln for ln in fh if not ln.startswith("#")), delimiter="\t")
        table = {r["lemma"]: set(r["allowed_upos"].split(",")) for r in rows}
    if profile_path.exists():
        for lemma, upos in (srsly.read_yaml(profile_path).get("closed_class_extra_upos") or {}).items():
            table.setdefault(lemma, set()).update(upos)
    return table


def load_allowlist(path: Path = ALLOWLIST) -> dict[tuple[str, str], int]:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as fh:
        rows = csv.DictReader((ln for ln in fh if not ln.startswith("#")), delimiter="\t")
        return {(r["source"], r["check"]): int(r["max_count"]) for r in rows}


def audit(combined: Path, profile: dict, closed: dict[str, set[str]]) -> tuple[list[Finding], dict]:
    th = profile["thresholds"]
    sources_cfg = profile.get("sources", {})
    findings: list[Finding] = []
    per_split: dict[str, dict[str, Stats]] = {}
    for split in ("train", "dev", "test"):
        stats: dict[str, Stats] = defaultdict(Stats)
        collect(combined / f"la_latincy-ud-{split}.conllu", profile, stats)
        per_split[split] = stats

    # train-only sources absent from dev/test; masking; dep-file consistency
    for split in ("dev", "test"):
        for src, s in per_split[split].items():
            if sources_cfg.get(src, {}).get("train_only"):
                findings.append(Finding(src, f"train_only_in_{split}", s.sents, "train-only source in eval split"))
    dep_train = combined / "la_latincydep-ud-train.conllu"
    dep_sources = Counter(src for src, _, _ in blocks(dep_train)) if dep_train.exists() else Counter()
    for src, cfg in sources_cfg.items():
        s = per_split["train"].get(src)
        if not s:
            continue
        if cfg.get("syntax") is False:
            masked = s.tokens - s.null_head_tokens
            if masked:
                findings.append(Finding(src, "syntax_not_masked", masked,
                                        "syntax:false source has non-'_' HEAD tokens"))
            if dep_sources.get(src):
                findings.append(Finding(src, "masked_source_in_dep_file", dep_sources[src],
                                        "syntax:false source present in la_latincydep train"))

    # leakage: any train fingerprint in dev/test
    train_fp = {}
    for src, sid, rows in blocks(combined / "la_latincy-ud-train.conllu"):
        fp = fingerprint(rows)
        if len(fp) >= MIN_FP_LEN:
            train_fp.setdefault(fp, src)
    leak = Counter()
    for split in ("dev", "test"):
        for src, sid, rows in blocks(combined / f"la_latincy-ud-{split}.conllu"):
            fp = fingerprint(rows)
            if len(fp) >= MIN_FP_LEN and fp in train_fp:
                leak[(train_fp[fp], f"{src}-{split}")] += 1
    for (train_src, where), n in leak.items():
        findings.append(Finding(train_src, "leakage", n, f"train sentences identical to {where}"))

    # per-source content checks (all splits pooled per source)
    pooled: dict[str, list[Stats]] = defaultdict(list)
    for split, stats in per_split.items():
        for src, s in stats.items():
            pooled[src].append(s)
    policy = {k: set(v) for k, v in (profile.get("upos_by_lemma_policy") or {}).items()}
    allowed_by_lemma = {**closed, **policy}
    for src, parts in sorted(pooled.items()):
        def tot(attr):
            return sum(getattr(p, attr) for p in parts)
        tree = Counter()
        bad_rel = Counter()
        leaf, leaf_bad = Counter(), Counter()
        rel = defaultdict(Counter)
        lemma_upos = defaultdict(Counter)
        for p in parts:
            tree.update(p.tree_errors)
            bad_rel.update(p.bad_relations)
            leaf.update(p.leaf)
            leaf_bad.update(p.leaf_bad)
            for k, c in p.rel.items():
                rel[k].update(c)
            for k, c in p.lemma_upos.items():
                lemma_upos[k].update(c)
        for err, n in tree.items():
            findings.append(Finding(src, f"tree_{err}", n, "sentences with an invalid tree"))
        if bad_rel:
            findings.append(Finding(src, "relation_inventory", sum(bad_rel.values()),
                                    ", ".join(f"{k} {v}" for k, v in bad_rel.most_common(6))))
        case, cmk = tot("case"), tot("case_mark")
        if case >= th["min_cell"] and tot("case_to_pred") / case > th["case_to_predicate_max"]:
            findings.append(Finding(src, "case_to_predicate", tot("case_to_pred"),
                                    f"{tot('case_to_pred')}/{case} case tokens attach to VERB/AUX"))
        if cmk >= th["min_cell"] and tot("content_under_fw") / cmk > th["content_under_function_max"]:
            findings.append(Finding(src, "content_under_function_word", tot("content_under_fw"),
                                    f"content words headed by case/mark ({cmk} case/mark tokens)"))
        sents = tot("sents")
        if sents and tot("placeholder") / sents > th["placeholder_max"]:
            findings.append(Finding(src, "placeholder_trees", tot("placeholder"), f"of {sents} sentences"))
        for r, n in leaf.items():
            if n >= th["min_cell"] and leaf_bad[r] / n > th["leaf_violation_max"]:
                findings.append(Finding(src, f"leaf_{r}", leaf_bad[r], f"{leaf_bad[r]}/{n} {r} tokens have dependents"))
        for r, c in rel.items():
            n = sum(c.values())
            allowed = set(profile["rel_upos"][r])
            off = sum(v for u, v in c.items() if u not in allowed)
            if n >= th["min_cell"] and off / n > th["rel_upos_off_max"]:
                findings.append(Finding(src, f"rel_upos_{r}", off,
                                        f"{off}/{n} {r} not in {sorted(allowed)}: "
                                        + ", ".join(f"{u} {v}" for u, v in c.most_common() if u not in allowed)))
        # Closed-class lemma UPOS. FAIL: a policy lemma off its UPOS at all, or a
        # source whose majority UPOS for the lemma is outside the allowed set
        # (ille PRON, autem CCONJ). REVIEW: off share above closed_class_off_max
        # but majority allowed (contra/post ADP vs ADV) — reported, not failing.
        hard, soft = [], []
        for lemma, allowed in allowed_by_lemma.items():
            c = lemma_upos.get(lemma)
            if not c:
                continue
            n = sum(c.values())
            if n < th["closed_class_min_n"]:
                continue
            off = sum(v for u, v in c.items() if u not in allowed)
            if (lemma in policy and off) or c.most_common(1)[0][0] not in allowed:
                hard.append((lemma, off, n, c))
            elif off / n > th["closed_class_off_max"]:
                soft.append((lemma, off, n, c))

        def fmt(items):
            return "; ".join(f"{l} {o}/{n} ({', '.join(f'{u} {v}' for u, v in c.most_common(3))})"
                             for l, o, n, c in sorted(items, key=lambda x: -x[1])[:10])
        if hard:
            findings.append(Finding(src, "closed_class_upos", sum(o for _, o, _, _ in hard), fmt(hard)))
        if soft:
            findings.append(Finding(src, "closed_class_upos_review", sum(o for _, o, _, _ in soft), fmt(soft),
                                    status="REVIEW"))
    findings.extend(feats_consistency(pooled, profile))
    summary = {split: {src: {"sents": s.sents, "tokens": s.tokens} for src, s in sorted(stats.items())}
               for split, stats in per_split.items()}
    return findings, summary


def feats_consistency(pooled: dict[str, list[Stats]], profile: dict) -> list[Finding]:
    """FEATS key conventions across sources, holding lemma + UPOS + VerbForm fixed.

    Lemma control keeps genre out (charters are 1st person, narrative is perfect
    tense): only a feature that one source marks and another omits *on the same
    lemma in the same slot* is a convention difference. Without a policy entry it
    is REVIEW (a decision for PJB); with one, each violating source FAILs.
    """
    th = profile["thresholds"]
    min_n, hi, lo = th["feats_min_n"], th["feats_present"], th["feats_absent"]
    policy = profile.get("feats_policy") or {}
    n: dict[str, Counter] = {}
    has: dict[str, dict] = {}
    for src, parts in pooled.items():
        n[src], has[src] = Counter(), defaultdict(Counter)
        for p in parts:
            n[src].update(p.slot_n)
            for slot, c in p.slot_feats.items():
                has[src][slot].update(c)

    # REVIEW: lemma-controlled splits, aggregated per (slot label, feature)
    split_tok: Counter = Counter()
    present_in: dict = defaultdict(Counter)
    absent_in: dict = defaultdict(Counter)
    lemmas: dict = defaultdict(Counter)
    for slot in {s for c in n.values() for s in c}:
        srcs = [s for s in n if n[s][slot] >= min_n]
        if len(srcs) < 2:
            continue
        for key in {k for s in srcs for k in has[s][slot]}:
            rate = {s: has[s][slot][key] / n[s][slot] for s in srcs}
            pres = [s for s in srcs if rate[s] >= hi]
            absn = [s for s in srcs if rate[s] <= lo]
            if not (pres and absn):
                continue
            label = (slot_label(slot[1], slot[2]), key)
            split_tok[label] += sum(n[s][slot] for s in srcs)
            lemmas[label][slot[0]] += sum(n[s][slot] for s in srcs)
            for s in pres:
                present_in[label][s] += n[s][slot]
            for s in absn:
                absent_in[label][s] += n[s][slot]
    out = []
    for (label, key), tok in split_tok.items():
        # A decided (slot, feature) is enforced below instead of reported here.
        if tok < th["feats_report_min_tokens"] or key in (policy.get(label) or {}):
            continue

        def fmt(c):
            return ", ".join(f"{s} {v}" for s, v in c.most_common(5))
        out.append(Finding("*", f"feats_split_{label}_{key}", tok,
                           f"present: {fmt(present_in[label, key])} | absent: {fmt(absent_in[label, key])}"
                           f" | lemmas: {', '.join(lem for lem, _ in lemmas[label, key].most_common(5))}",
                           status="REVIEW"))

    # FAIL: policy (PJB decisions), per source, on the tokens the rule covers. A rule is
    # "required" | "forbidden", or {rule, lemmas: [...]} (only those lemmas) /
    # {rule, except_lemmas: [...]} (e.g. indeclinables exempt from Case/Number) /
    # {rule, unless_feature: F} (slots whose tokens mostly carry F are exempt: Degree on
    # ADJ except numeral adjectives, which carry NumType).
    # A list of specs applies each (required on some lemmas, forbidden on others).
    for label, rules in policy.items():
        for key, specs in rules.items():
            for spec in (specs if isinstance(specs, list) else [specs]):
                spec = {"rule": spec} if isinstance(spec, str) else spec
                rule = spec["rule"]
                only = {lem.lower() for lem in spec.get("lemmas", [])}
                skip = {lem.lower() for lem in spec.get("except_lemmas", [])}
                unless = spec.get("unless_feature")
                for src in n:
                    slots = [s for s in n[src] if slot_label(s[1], s[2]) == label
                             and (not only or s[0] in only) and s[0] not in skip
                             and not (unless and has[src][s][unless] >= hi * n[src][s])]
                    tot = sum(n[src][s] for s in slots)
                    if tot < th["min_cell"]:
                        continue
                    with_key = sum(has[src][s][key] for s in slots)
                    bad = tot - with_key if rule == "required" else with_key
                    if bad:
                        out.append(Finding(src, f"feats_policy_{label}_{key}", bad,
                                           f"{bad}/{tot} {label} tokens violate {key}: {rule}"))
    return out


def apply_allowlist(findings: list[Finding], allow: dict[tuple[str, str], int]) -> None:
    for f in findings:
        cap = allow.get((f.source, f.check))
        if f.status == "FAIL" and cap is not None and f.count <= cap:
            f.status = "ALLOWED"


def seed_closed_class(combined: Path, profile: dict, out: Path, min_n: int = 50,
                      min_share: float = 0.85, alt_share: float = 0.10, min_source_n: int = 20) -> int:
    """Write closed_class_upos.tsv from the pooled UD (non-train-only) train sources.

    A lemma is in scope when its pooled UD majority is a closed-class UPOS, or when a
    train-only source's majority for it is one (LASLA ergo/itaque CCONJ, unde SCONJ,
    plerusque DET against pooled ADV/ADJ): the convention is still read off the gold.
    """
    train_only = {s for s, c in profile.get("sources", {}).items() if c.get("train_only")}
    counts: dict[str, Counter] = defaultdict(Counter)
    to_counts: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    ud_counts: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    for src, _sid, rows in blocks(combined / "la_latincy-ud-train.conllu"):
        for r in rows:
            if src in train_only:
                to_counts[src][r[2]][r[3]] += 1
            else:
                counts[r[2]][r[3]] += 1
                ud_counts[src][r[2]][r[3]] += 1
    closed_elsewhere = {lemma for per in to_counts.values() for lemma, c in per.items()
                        if sum(c.values()) >= min_n and c.most_common(1)[0][0] in _CLOSED_UPOS}
    # Lemmas the closed-class map already retags stay in scope (the build read here has the map
    # applied, so LASLA ergo is already ADV and would otherwise drop out of the table).
    from harmonize.closed_class import MAP_PATH, load_map  # noqa: PLC0415
    closed_elsewhere |= {lemma for (_src, lemma) in load_map(str(MAP_PATH))}
    rows_out = []
    for lemma, c in sorted(counts.items()):
        n = sum(c.values())
        major, k = c.most_common(1)[0]
        if n < min_n or k / n < min_share or (major not in _CLOSED_UPOS and lemma not in closed_elsewhere):
            continue
        allowed = {u for u, v in c.items() if v / n >= alt_share}
        # A reading that is some UD treebank's own majority is a genuine reading (ITTB and
        # Perseus ubi SCONJ, UDante quantum SCONJ), even when the pool's share is small.
        for per in ud_counts.values():
            pc = per.get(lemma)
            if pc and sum(pc.values()) >= min_source_n:
                allowed.add(pc.most_common(1)[0][0])
        allowed = sorted(allowed)
        rows_out.append((lemma, ",".join(allowed), n, f"{major} {k / n:.3f}"))
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("# Generated by scripts/validate/conformance.py --seed-closed-class from the pooled UD\n")
        fh.write(f"# train sources (min_n={min_n}, majority share >= {min_share}; the majority, or a train-only "
                 f"source's majority, is a closed-class UPOS; also allowed: any UPOS >= {alt_share}, and any "
                 f"UD treebank's own majority at n >= {min_source_n}). "
                 f"Policy overrides live in latincy.yaml.\n")
        fh.write("lemma\tallowed_upos\tn_pooled\tmajority\n")
        for lemma, allowed, n, major in rows_out:
            fh.write(f"{lemma}\t{allowed}\t{n}\t{major}\n")
    return len(rows_out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("combined", type=Path)
    ap.add_argument("--profile", type=Path, default=PROFILE)
    ap.add_argument("--allowlist", type=Path, default=ALLOWLIST)
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--seed-closed-class", action="store_true")
    a = ap.parse_args(argv)
    profile = srsly.read_yaml(a.profile)
    if a.seed_closed_class:
        n = seed_closed_class(a.combined, profile, CLOSED_CLASS)
        print(f"wrote {n} lemmas -> {CLOSED_CLASS}")
        return 0
    findings, summary = audit(a.combined, profile, load_closed_class())
    apply_allowlist(findings, load_allowlist(a.allowlist))
    fails = [f for f in findings if f.status == "FAIL"]
    print(f"== conformance {a.combined}  ({len(fails)} FAIL, "
          f"{sum(f.status == 'ALLOWED' for f in findings)} ALLOWED, "
          f"{sum(f.status == 'REVIEW' for f in findings)} REVIEW)")
    for f in sorted(findings, key=lambda f: (f.status, f.source, f.check)):
        print(f"  {f.status:<7} {f.source:<11} {f.check:<28} {f.count:>7}  {f.detail}")
    if not findings:
        print("  OK")
    if a.json:
        a.json.write_text(json.dumps({"combined": str(a.combined), "summary": summary,
                                      "findings": [f.__dict__ for f in findings]}, indent=2,
                                     ensure_ascii=False) + "\n", encoding="utf-8")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
