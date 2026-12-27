#!/usr/bin/env python3
"""Build a morphological dictionary from latincy-lexicon in the release-0.4 conventions.

PJB 2026-10-13: UDPipe run C uses a dictionary from latincy-lexicon ("the ecosystem
supporting itself"), registered as a closure input. This derivation expands every lemma
with ``Generator.generate(lemma, include_variants=True)`` from a pinned latincy-lexicon
(tag + unchanged generator code + ``analyzer.json`` sha256) and passes each analysis
through the SAME harmonization the treebanks use — no parallel mapping:

- ``latin_norm`` on form/lemma; ``apply_all_standardization`` (rich features, FEATS
  policy, systematic harmonization); closed-class UPOS from
  ``data/conformance/closed_class_upos.tsv`` (generator ``ille`` PRON -> DET);
  ``normalize_xpos`` + ``refine_xpos`` for the LatinCy XPOS;
- -nd- passive participles -> Gdv (``harmonize.gerund.normalize``); neuter singular
  Gen/Dat/Acc/Abl -nd- forms also get the Ger reading (no context to choose);
- Gender=Com -> one Masc and one Fem row; Mood dropped off non-finite forms.

Rows are ``FORM LEMMA UPOS XPOS FEATS`` (UDPipe ``dictionary_file``), de-duplicated.
``--exclude-train`` drops every form (case-insensitive) attested in a training file:
dictionary entries are appended to the tagger's own lexicon, so extra analyses for known
forms only widen its candidate set. ``--measure`` reports, for dev/test tokens unseen in
training, how often the gold lemma / UPOS / full analysis is among the dictionary's.

    .venv/bin/python scripts/build_lexicon_dictionary.py --lexicon ../latincy-lexicon --lexicon-ref v0.13.0 \\
        --exclude-train <arm>/la_latincy-ud-train.conllu --out <dir>/la_lexicon_dict-0.4.tsv \\
        --measure <combined>/la_latincy-ud-dev.conllu <combined>/la_latincy-ud-test.conllu
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from harmonize.gerund import ND, normalize as gerund_normalize  # noqa: E402
from harmonize.normalize import latin_norm, normalize_xpos  # noqa: E402
from harmonize.standardize import apply_all_standardization  # noqa: E402
from harmonize.xpos import refine_xpos  # noqa: E402

CLOSED_CLASS = ROOT / "data" / "conformance" / "closed_class_upos.tsv"
_GER_CASES = {"Gen", "Dat", "Acc", "Abl"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True).stdout.strip()


def closed_class_majority() -> dict[str, tuple[set[str], str]]:
    with open(CLOSED_CLASS, encoding="utf-8") as fh:
        rows = csv.DictReader((ln for ln in fh if not ln.startswith("#")), delimiter="\t")
        return {r["lemma"]: (set(r["allowed_upos"].split(",")), r["majority"].split()[0]) for r in rows}


def _feats(s: str) -> dict:
    return dict(kv.split("=", 1) for kv in s.split("|") if "=" in kv) if s and s != "_" else {}


def harmonize(form: str, lemma: str, upos: str, feats: dict, closed) -> list[tuple]:
    """One generated analysis -> zero or more harmonized (form, lemma, upos, xpos, feats) rows."""
    genders = ["Masc", "Fem"] if feats.get("Gender") == "Com" else [feats.get("Gender")]
    out = []
    for g in genders:
        f = dict(feats)
        if g:
            f["Gender"] = g
        if f.get("VerbForm") not in (None, "Fin"):
            f.pop("Mood", None)
        tok = {"id": 1, "form": latin_norm(form), "lemma": latin_norm(lemma), "upos": upos, "xpos": None,
               "feats": f, "head": 0, "deprel": "_", "deps": None, "misc": None}
        cc = closed.get(tok["lemma"])
        if cc and tok["upos"] not in cc[0]:
            tok["upos"] = cc[1]
        tok = apply_all_standardization(tok)
        tok["xpos"] = normalize_xpos(tok["upos"])
        tok = refine_xpos(tok)
        readings = [tok]
        tf = tok.get("feats") or {}
        if (tok["upos"] in ("VERB", "AUX") and tf.get("VerbForm") in ("Part", "Gdv")
                and tf.get("Voice") != "Act" and ND.search(tok["form"].lower())):
            ger = dict(tok)
            gerund_normalize(tok, "Gdv")
            if (tf.get("Gender") == "Neut" and tf.get("Number") == "Sing" and tf.get("Case") in _GER_CASES):
                ger["feats"] = dict(tf)
                gerund_normalize(ger, "Ger")
                readings.append(ger)
        for t in readings:
            fs = t.get("feats") or {}
            feat_s = "|".join(f"{k}={v}" for k, v in sorted(fs.items(), key=lambda kv: kv[0].lower())) or "_"
            out.append((t["form"], t["lemma"], t["upos"], t.get("xpos") or "_", feat_s))
    return out


def read_forms(path: Path) -> set[str]:
    forms = set()
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            c = line.split("\t")
            if len(c) == 10 and c[0].isdigit():
                forms.add(c[1].lower())
    return forms


def measure(rows_by_form: dict, train_forms: set[str], evals: list[Path]) -> dict:
    stats = Counter()
    for p in evals:
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                c = line.rstrip("\n").split("\t")
                if len(c) != 10 or not c[0].isdigit() or c[3] == "PUNCT":
                    continue
                if c[1].lower() in train_forms:
                    continue
                stats["unseen"] += 1
                cands = rows_by_form.get(c[1].lower())
                if not cands:
                    continue
                stats["covered"] += 1
                stats["lemma"] += any(r[1] == c[2] for r in cands)
                stats["upos"] += any(r[2] == c[3] for r in cands)
                stats["lemma_upos_feats"] += any(r[1] == c[2] and r[2] == c[3] and r[4] == c[5] for r in cands)
    u = stats["unseen"] or 1
    return {"unseen_tokens": stats["unseen"],
            **{k: round(100 * stats[k] / u, 2) for k in ("covered", "lemma", "upos", "lemma_upos_feats")}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lexicon", type=Path, required=True, help="latincy-lexicon checkout")
    ap.add_argument("--lexicon-ref", required=True, help="tag whose generator code must equal the checkout's")
    ap.add_argument("--exclude-train", type=Path, default=None)
    ap.add_argument("--measure", type=Path, nargs="*", default=[])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)

    src = a.lexicon / "src" / "latincy_lexicon"
    if _git(a.lexicon, "diff", a.lexicon_ref, "--", "src/latincy_lexicon/generator.py"):
        raise SystemExit(f"generator.py differs from {a.lexicon_ref}; check out the tag or pass the right ref")
    analyzer = a.lexicon / "data" / "json" / "analyzer.json"
    sys.path.insert(0, str(src.parent))
    from latincy_lexicon.generator import Generator  # noqa: PLC0415

    gen = Generator.from_json(analyzer)
    closed = closed_class_majority()
    os.environ.setdefault("LATINCY_FEATS_POLICY", "on")
    rows: set[tuple] = set()
    stats = Counter()
    for lemma in sorted(gen._lemma_index):
        try:
            forms = gen.generate(lemma, include_variants=True)
        except Exception:  # noqa: BLE001 - generator gaps are counted, not fatal
            stats["lemma_failures"] += 1
            continue
        stats["lemmas"] += 1
        for f in forms:
            stats["analyses_in"] += 1
            rows.update(harmonize(f.form, f.lemma, f.upos, _feats(f.feats), closed))
    train_forms = read_forms(a.exclude_train) if a.exclude_train else set()
    by_form: dict = defaultdict(list)
    kept = []
    for r in sorted(rows):
        by_form[r[0].lower()].append(r)
        if r[0].lower() not in train_forms:
            kept.append(r)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        for r in kept:
            fh.write("\t".join(r) + "\n")
    os.replace(tmp, a.out)
    manifest = {
        "release": "0.4",
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "lexicon": {"ref": a.lexicon_ref, "commit": _git(a.lexicon, "rev-list", "-n", "1", a.lexicon_ref),
                    "analyzer_sha256": _sha256(analyzer), "analyzer_bytes": analyzer.stat().st_size},
        "treebanks_commit": _git(ROOT, "rev-parse", "HEAD"),
        "exclude_train": {"file": str(a.exclude_train), "sha256": _sha256(a.exclude_train),
                          "forms": len(train_forms)} if a.exclude_train else None,
        "counts": {**stats, "rows_harmonized": len(rows), "forms_harmonized": len(by_form),
                   "rows_written": len(kept), "forms_written": len({r[0].lower() for r in kept})},
        "output": {"file": a.out.name, "sha256": _sha256(a.out)},
        "coverage_unseen_dev_test": measure(by_form, train_forms, a.measure) if a.measure else None,
    }
    a.out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"counts": manifest["counts"], "coverage": manifest["coverage_unseen_dev_test"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
