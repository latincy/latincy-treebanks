#!/usr/bin/env python3
"""Ablation-gate data: a held-out slice of UD train + one training set per arm.

The release's dev/test are UD-only and Perseus has no dev, so the admission test for
train-only sources scores on ``gatedev``: ~10% of every UD source's TRAIN split (20% of
Perseus), chosen by ``sha1(sent_id)`` (deterministic), used only by gate runs. Every
arm's train drops sentences identical to a gatedev sentence, as production drops those
identical to dev/test. Production splits are
unchanged. Each arm is built with ``build_combined`` from the remaining 90% (same
eval-overlap dedup as production) plus the arm's train-only sources:

    base              UD sources only
    lasla_morph       + LASLA (morphology; syntax masked by construction)
    harrington_morph  + LASLA + Harrington with HEAD/DEPREL masked
    harrington_full   + LASLA + Harrington (morphology + syntax)

Comparisons (A -> B): LASLA control = base -> lasla_morph; Harrington morphology =
lasla_morph -> harrington_morph; Harrington syntax = harrington_morph -> harrington_full.
``--harrington-from`` swaps in another processed Harrington file (e.g. the 3.10.13
release) to build a known-positive arm that the gate must reject.

    .venv/bin/python scripts/build_gate_split.py --processed scratch/build/processed --out scratch/gate
"""

from __future__ import annotations

import argparse
import hashlib
import re
import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_combined import (  # noqa: E402
    MIN_FP_LEN, _fingerprint, _sentence_chunks, _strip_global_column_headers, build_combined,
)
from treebanks import get_treebank_config, list_treebanks  # noqa: E402

GATE_MOD = 10   # sha1(sent_id) % GATE_MOD == 0 -> gatedev (10%)
#: Larger held-out share where the default leaves the cells the gate exists for
#: under its 100-token minimum: Perseus at 10% gives case n=84 / mark n=63.
GATE_MOD_BY_SOURCE = {"perseus": 5}   # 20%
ARMS = {
    "base": ([], set()),
    "lasla_morph": (["lasla"], set()),
    "harrington_morph": (["lasla", "harrington"], {"harrington"}),
    "harrington_full": (["lasla", "harrington"], set()),
}


def _sent_id(chunk: str) -> str:
    for ln in chunk.split("\n"):
        if ln.startswith("# sent_id"):
            return ln.split("=", 1)[1].strip()
    return chunk


def in_gatedev(chunk: str, source: str = "") -> bool:
    mod = GATE_MOD_BY_SOURCE.get(source, GATE_MOD)
    return int(hashlib.sha1(_sent_id(chunk).encode("utf-8")).hexdigest(), 16) % mod == 0


def _manifest(arm_dir: Path) -> dict:
    """Snapshot-manifest-shaped ``combined`` block (+ BUILD_REPORT sha) for one arm."""
    files = []
    for fam in ("la_latincy", "la_latincydep"):
        for split in ("train", "dev", "test"):
            f = arm_dir / f"{fam}-ud-{split}.conllu"
            if not f.exists():
                continue
            text = f.read_text(encoding="utf-8")
            tbs = list(dict.fromkeys(m.strip() for m in re.findall(r"^#\s*source_treebank\s*=\s*(.+)$", text, re.M)))
            files.append({"filename": f.name, "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                          "tokens": len(re.findall(r"^\d+\t", text, re.M)),
                          "sentences": len(re.findall(r"^# sent_id", text, re.M)), "treebanks": tbs})
    rep = arm_dir / "BUILD_REPORT.json"
    return {"combined": files, "build_report": {"filename": rep.name,
                                                "sha256": hashlib.sha256(rep.read_bytes()).hexdigest()}}


def build(processed: Path, out: Path, harrington_from: Path | None = None, arms=None) -> dict:
    ud = [n for n in list_treebanks() if not get_treebank_config(n).train_only]
    out.mkdir(parents=True, exist_ok=True)
    report = {"gate_mod": GATE_MOD, "gate_mod_by_source": GATE_MOD_BY_SOURCE, "gatedev": {}, "arms": {}}
    gate_fps: set[str] = set()
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        gate_blocks = []
        for name in ud:
            for split in ("dev", "test"):
                src = processed / f"la_{name}-ud-{split}.conllu"
                if src.exists():
                    shutil.copy(src, stage / src.name)
            src = processed / f"la_{name}-ud-train.conllu"
            if not src.exists():
                continue
            keep, held = [], []
            for chunk in _sentence_chunks(_strip_global_column_headers(src.read_text(encoding="utf-8"))):
                (held if in_gatedev(chunk, name) else keep).append(chunk)
            (stage / src.name).write_text("\n\n".join(keep) + "\n\n", encoding="utf-8")
            gate_fps.update(fp for fp in (_fingerprint(c) for c in held) if len(fp) >= MIN_FP_LEN)
            if held:
                gate_blocks.append(f"# source_treebank = {name}\n" + "\n\n".join(held) + "\n\n")
            report["gatedev"][name] = len(held)
        (out / "gatedev.conllu").write_text("".join(gate_blocks), encoding="utf-8")
        for name in ("lasla", "harrington"):
            src = harrington_from if (name == "harrington" and harrington_from) else \
                processed / f"la_{name}-ud-train.conllu"
            shutil.copy(src, stage / f"la_{name}-ud-train.conllu")
        for arm, (extra, mask) in (arms or ARMS).items():
            written = build_combined(processed_dir=stage, out_dir=out / arm, registry=ud + extra,
                                     mask_syntax=mask, extra_eval_fps=gate_fps)
            (out / arm / "MANIFEST.json").write_text(json.dumps(_manifest(out / arm), indent=2) + "\n",
                                                     encoding="utf-8")
            report["arms"][arm] = {"sources": ud + extra, "mask_syntax": sorted(mask),
                                   "train": str(written["train"]),
                                   "dropped": json.loads(written["report"].read_text())[
                                       "eval_overlap_dropped_from_train"]}
    report["harrington_from"] = str(harrington_from) if harrington_from else None
    (out / "GATE_SPLIT.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processed", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--harrington-from", type=Path, default=None)
    ap.add_argument("--arm", action="append", choices=sorted(ARMS), help="build only these arms")
    a = ap.parse_args(argv)
    arms = {k: ARMS[k] for k in a.arm} if a.arm else None
    r = build(a.processed, a.out, a.harrington_from, arms)
    print(json.dumps({"gatedev": r["gatedev"], "arms": sorted(r["arms"])}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
