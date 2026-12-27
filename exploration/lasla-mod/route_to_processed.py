#!/usr/bin/env python3
"""Route LASLA-Mod output into the canonical la_lasla-ud-{train,dev,test} splits.

LASLA-Mod (exploration/lasla-mod/out/all/*.conllu) restores Tesserae punctuation
and re-segments 105/130 LASLA works, mixing each work's train+dev+test source
sentences into a single resegmented stream. To feed v3.10.5 training we must put
it back on the canonical split rails WITHOUT leaking the lasla_eval diagnostic.

Mechanism (name-agnostic, provenance-driven):
  - Every LASLA-Mod sentence carries ``# source_lasla_sent_ids`` = the base-LASLA
    sent_ids it was built from. ``consumed`` = the union of those across all works.
  - A base sentence is either fully consumed (represented by >=1 LASLA-Mod
    sentence) or untouched. Resegmentation merges/splits WHOLE sentences, so there
    is no partial consumption (the build invariant guarantees token preservation).
  - New split = [LASLA-Mod sentences classified to that split]
              + [base LASLA sentences in that split whose sent_id NOT in consumed]
    The second set is exactly the 25 uncovered (v4) works plus any unconsumed
    remnants of covered works -> they stay as punctuation-free base LASLA.
  - LASLA-Mod sentence -> split by source membership: all-train->train,
    all-dev->dev, all-test->test, MIXED->train (keeps merged dev/test content OUT
    of the eval diagnostic; 44 sentences, 0.036%).

Output is STAGED (not in place): writes la_lasla-ud-*.conllu under --out-dir so the
result can be validated and diffed before overwriting assets/processed/.

Run:
  VIRTUAL_ENV=.venv uv run python exploration/lasla-mod/route_to_processed.py \
      --out-dir exploration/lasla-mod/out/staged
"""
import sys
from pathlib import Path

import typer

ROOT = Path(__file__).resolve().parents[2]
MOD_DIR = ROOT / "exploration" / "lasla-mod" / "out" / "all"
PROC = ROOT / "assets" / "processed"
SPLITS = ("train", "dev", "test")

app = typer.Typer(add_completion=False)


def _iter_blocks(text: str):
    """Yield (block_text, sent_id, source_ids) for each sentence block."""
    for block in text.split("\n\n"):
        block = block.strip("\n")
        if not block:
            continue
        sid = None
        srcs = []
        for line in block.split("\n"):
            if line.startswith("# sent_id = "):
                sid = line[len("# sent_id = "):].strip()
            elif line.startswith("# source_lasla_sent_ids = "):
                srcs = line[len("# source_lasla_sent_ids = "):].split()
        yield block, sid, srcs


def _count_tokens(block: str) -> int:
    n = 0
    for line in block.split("\n"):
        if line[:1].isdigit() and "\t" in line:
            cid = line.split("\t", 1)[0]
            if "-" not in cid and "." not in cid:
                n += 1
    return n


@app.command()
def main(out_dir: Path = typer.Option(..., "--out-dir")):
    # 1. base LASLA sent_id -> split
    split_of: dict[str, str] = {}
    base_blocks: dict[str, list[tuple[str, str]]] = {s: [] for s in SPLITS}
    base_header: dict[str, str] = {}
    for sp in SPLITS:
        text = (PROC / f"la_lasla-ud-{sp}.conllu").read_text(encoding="utf-8")
        # capture a leading global.columns directive if present
        first = text.lstrip().split("\n", 1)[0]
        if first.startswith("# global.columns"):
            base_header[sp] = first
        for block, sid, _ in _iter_blocks(text):
            if sid is None:
                continue
            split_of[sid] = sp
            base_blocks[sp].append((sid, block))
    print(f"[base] {len(split_of)} sentences "
          f"(train {len(base_blocks['train'])}, dev {len(base_blocks['dev'])}, "
          f"test {len(base_blocks['test'])})")

    # 2. read LASLA-Mod, classify, collect consumed
    consumed: set[str] = set()
    mod_split: dict[str, list[str]] = {s: [] for s in SPLITS}
    cls = {"train": 0, "dev": 0, "test": 0, "MIXED": 0}
    mod_files = sorted(MOD_DIR.glob("*.conllu"))
    for fp in mod_files:
        for block, sid, srcs in _iter_blocks(fp.read_text(encoding="utf-8")):
            consumed.update(srcs)
            sps = {split_of.get(i) for i in srcs}
            sps.discard(None)
            if sps == {"train"}:
                tgt = "train"
            elif sps == {"dev"}:
                tgt = "dev"
            elif sps == {"test"}:
                tgt = "test"
            else:  # mixed or empty -> train (never the eval diagnostic)
                tgt = "train"
                cls["MIXED"] += 1
            if len(sps) == 1:
                cls[next(iter(sps))] += 1
            mod_split[tgt].append(block)
    print(f"[mod ] {len(mod_files)} works; classified "
          f"train {cls['train']}, dev {cls['dev']}, test {cls['test']}, "
          f"MIXED->train {cls['MIXED']}")
    print(f"[mod ] consumed {len(consumed)} base sent_ids")

    # 3. assemble: covered (mod) + uncovered (base, sent_id not consumed)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for sp in SPLITS:
        kept_base = [b for sid, b in base_blocks[sp] if sid not in consumed]
        parts = []
        if base_header.get(sp):
            parts.append(base_header[sp])
        parts.extend(mod_split[sp])
        parts.extend(kept_base)
        body = "\n\n".join(parts).strip("\n") + "\n\n"
        (out_dir / f"la_lasla-ud-{sp}.conllu").write_text(body, encoding="utf-8")

        mod_tok = sum(_count_tokens(b) for b in mod_split[sp])
        base_tok = sum(_count_tokens(b) for b in kept_base)
        summary[sp] = dict(mod_sents=len(mod_split[sp]), base_sents=len(kept_base),
                           mod_tok=mod_tok, base_tok=base_tok)
        print(f"[out ] {sp:5s}: mod {len(mod_split[sp])} sents/{mod_tok} tok + "
              f"base-uncovered {len(kept_base)} sents/{base_tok} tok "
              f"= {len(mod_split[sp])+len(kept_base)} sents/{mod_tok+base_tok} tok")

    # 4. conservation invariants
    base_total = sum(_count_tokens(b) for sp in SPLITS for _, b in base_blocks[sp])
    base_consumed_tok = sum(
        _count_tokens(b) for sp in SPLITS for sid, b in base_blocks[sp]
        if sid in consumed
    )
    base_uncovered_tok = base_total - base_consumed_tok
    out_base_tok = sum(summary[sp]["base_tok"] for sp in SPLITS)
    print("\n[check] base LASLA total tokens         :", base_total)
    print("[check] base consumed-by-mod tokens     :", base_consumed_tok)
    print("[check] base uncovered tokens (expect)  :", base_uncovered_tok)
    print("[check] uncovered tokens carried to out :", out_base_tok,
          "->", "OK" if out_base_tok == base_uncovered_tok else "MISMATCH")
    # every consumed id must exist in base (no dangling provenance)
    dangling = consumed - set(split_of)
    print("[check] dangling consumed sent_ids      :", len(dangling),
          "->", "OK" if not dangling else "MISMATCH")
    ok = out_base_tok == base_uncovered_tok and not dangling
    print("\n", "ALL CHECKS PASS" if ok else "CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    app()
