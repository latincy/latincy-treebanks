#!/usr/bin/env python3
"""Reference test for the Harrington converter: AGDT XML vs processed UD-Perseus.

Harrington and UD_Latin-Perseus share a source format (Perseus AGDT XML). UD-Perseus
is that XML converted by its maintainers, then harmonized by this repo. Running the
Harrington path — ``perseus_xml.convert_sentence`` + the Harrington harmonization
config — over the AGDT files that UD-Perseus came from, and comparing the result to
``assets/processed/la_perseus-ud-*.conllu`` sentence by sentence (``sent_id`` =
``<file>.tb.xml@<n>``), measures the converter against the same-tradition reference.

Processed Perseus is not ground truth (an older treebank this repo harmonizes away
from), so every closed-class UPOS disagreement is also checked against the pooled UD
sources (all other non-train_only treebanks): where Perseus is the outlier, the
disagreement is reported as ``perseus_outlier`` and does not count against the
converter.

Harrington's sentence splitter is skipped (sentence boundaries must match the
reference); everything else in the Harrington config runs as in production.

    .venv/bin/python scripts/validate/harrington_reference.py \
        --agdt vendor/agdt-v2.1/latin --json out.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

DEFAULT_AGDT = Path("vendor/agdt-v2.1/latin")  # scripts/treebanks/fetch_agdt_reference.sh
PROCESSED = Path("assets/processed")
POOLED_UD = ("circse", "ittb", "llct", "proiel", "udante")
MIN_POOLED = 20
MIN_POOLED_SHARE = 0.85
#: AGDT relation bases reported individually (everything else is pooled by base).
KEY_LABELS = ("AuxP", "AuxC", "PNOM", "PRED", "SBJ", "OBJ", "ATR", "ADV", "COORD", "APOS", "AuxV",
              "AuxY", "AuxZ", "ExD", "OCOMP", "AtvV", "ATV")


@dataclasses.dataclass
class Tok:
    form: str
    lemma: str
    upos: str
    head: int
    deprel: str
    label: str = "?"


# --------------------------------------------------------------------------- io


def read_conllu(path: Path) -> dict[str, list[Tok]]:
    """sent_id -> tokens (integer ids only). MISC ``AGDT=<label>`` is kept as ``label``."""
    out: dict[str, list[Tok]] = {}
    sid, toks = None, []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line:
                if sid is not None and toks:
                    out[sid] = toks
                sid, toks = None, []
            elif line.startswith("# sent_id"):
                sid = line.split("=", 1)[1].strip()
            elif not line.startswith("#"):
                c = line.split("\t")
                if len(c) == 10 and c[0].isdigit():
                    label = next((m[5:] for m in c[9].split("|") if m.startswith("AGDT=")), "?")
                    head = int(c[6]) if c[6].isdigit() else -1
                    toks.append(Tok(c[1], c[2], c[3], head, c[7], label))
    if sid is not None and toks:
        out[sid] = toks
    return out


def convert_agdt(agdt_dir: Path, out_file: Path) -> dict:
    """Convert every AGDT Latin file with the Harrington converter; write one CoNLL-U.

    sent_ids follow UD-Perseus (``<file>.tb.xml@<n>``); each token's AGDT relation
    base goes to MISC ``AGDT=`` so it survives harmonization.
    """
    from treebanks import perseus_xml as px  # noqa: PLC0415

    files = sorted(agdt_dir.glob("*.xml"))
    stats = Counter()
    with open(out_file, "w", encoding="utf-8") as fh:
        for path in files:
            name = path.name
            root = ET.parse(path).getroot()
            for sent_el in root.findall(".//sentence"):
                stats["agdt_sents"] += 1
                nodes, order = px._parse_words(sent_el)
                labels = [nodes[i]["base"] for i in order if not nodes[i]["artificial"]]
                toks = px.convert_sentence(sent_el)
                try:
                    px.assert_single_root(toks)
                    px.assert_no_cycles(toks)
                    px.assert_contiguous_ids(toks)
                except AssertionError:
                    stats["converter_dropped"] += 1
                    continue
                if len(labels) != len(toks):
                    labels = ["?"] * len(toks)
                tl = px.convert_tree_to_conllu(toks, f"{name}@{sent_el.get('id')}",
                                               " ".join(t["form"] for t in toks))
                for tok, lab in zip(tl, labels):
                    tok["misc"] = {"AGDT": lab or "?"}
                fh.write(tl.serialize())
                stats["converted"] += 1
    stats["files"] = len(files)
    return dict(stats)


def harmonize_as_harrington(raw_file: Path, out_dir: Path) -> Path:
    """Run the production Harrington config on ``raw_file`` minus the sentence splitter."""
    import process_treebank as pt  # noqa: PLC0415
    from harmonize.oblique_args import reinstate_oblique_args  # noqa: PLC0415
    from harmonize.pipeline import run_treebank_processor  # noqa: PLC0415
    from harmonize.xpos import refine_xpos_sentence  # noqa: PLC0415
    from treebanks import get_treebank_config  # noqa: PLC0415

    config = dataclasses.replace(get_treebank_config("harrington"), sentence_splitter=None)
    token_processor = pt.build_token_processor(config)

    def post(tokens: list) -> None:
        refine_xpos_sentence(tokens)
        reinstate_oblique_args(tokens)
        if config.sentence_post_processor:
            config.sentence_post_processor(tokens)

    run_treebank_processor(
        treebank_name=config.name, default_input_dir=raw_file.parent, splits=["train"],
        filename_pattern=raw_file.name, output_filename_pattern=raw_file.name,
        token_processor=token_processor, sentence_processor=config.sentence_processor,
        sentence_post_processor=post, sentence_splitter=None,
        input_dir=raw_file.parent, output_dir=out_dir, force=True,
    )
    return out_dir / raw_file.name


# ---------------------------------------------------------------------- compare


def _base(rel: str) -> str:
    return rel.split(":")[0]


def pooled_upos(processed: Path, sources=POOLED_UD) -> dict[str, tuple[str, float, int]]:
    """lemma -> (majority UPOS, share, n) over the pooled UD train files."""
    counts: dict[str, Counter] = defaultdict(Counter)
    for src in sources:
        path = processed / f"la_{src}-ud-train.conllu"
        if not path.exists():
            continue
        for toks in read_conllu(path).values():
            for t in toks:
                counts[t.lemma][t.upos] += 1
    out = {}
    for lemma, c in counts.items():
        n = sum(c.values())
        upos, k = c.most_common(1)[0]
        out[lemma] = (upos, k / n, n)
    return out


def compare(ours: dict[str, list[Tok]], ref: dict[str, list[Tok]],
            pooled: dict[str, tuple[str, float, int]] | None = None) -> dict:
    """Score ``ours`` against ``ref`` on sentences with identical form sequences."""
    pooled = pooled or {}
    n = Counter()
    by_label: dict[str, Counter] = defaultdict(Counter)
    by_ref_deprel: dict[str, Counter] = defaultdict(Counter)
    upos_conf: dict[str, Counter] = defaultdict(Counter)
    label_conf: dict[str, Counter] = defaultdict(Counter)
    shared = sorted(set(ours) & set(ref))
    n["ours_sents"], n["ref_sents"], n["shared_ids"] = len(ours), len(ref), len(shared)
    for sid in shared:
        a, b = ours[sid], ref[sid]
        if [t.form.lower() for t in a] != [t.form.lower() for t in b]:
            n["form_mismatch"] += 1
            continue
        n["matched_sents"] += 1
        for x, y in zip(a, b):
            n["tokens"] += 1
            uas = x.head == y.head
            las = uas and x.deprel == y.deprel
            lasb = uas and _base(x.deprel) == _base(y.deprel)
            n["uas"] += uas
            n["las"] += las
            n["las_base"] += lasb
            n["upos"] += x.upos == y.upos
            n["lemma"] += x.lemma == y.lemma
            lab = x.label if x.label in KEY_LABELS else ("other" if x.label != "?" else "?")
            for bucket in (by_label[lab], by_ref_deprel[_base(y.deprel)]):
                bucket["n"] += 1
                bucket["uas"] += uas
                bucket["las_base"] += lasb
            if uas and not lasb:
                label_conf[_base(y.deprel)][_base(x.deprel)] += 1
            if x.upos != y.upos:
                upos_conf[y.lemma][f"{x.upos}->{y.upos}"] += 1

    def pct(k, d=n):
        return round(100 * d[k] / d["tokens" if d is n else "n"], 2) if d.get("tokens" if d is n else "n") else None

    summary = {k: n[k] for k in ("ours_sents", "ref_sents", "shared_ids", "form_mismatch", "matched_sents",
                                 "tokens")}
    summary.update({m: pct(m) for m in ("uas", "las", "las_base", "upos", "lemma")})

    def table(d):
        return {k: {"n": v["n"], "uas": round(100 * v["uas"] / v["n"], 2),
                    "las_base": round(100 * v["las_base"] / v["n"], 2)}
                for k, v in sorted(d.items(), key=lambda kv: -kv[1]["n"])}

    upos_rows = []
    for lemma, c in sorted(upos_conf.items(), key=lambda kv: -sum(kv[1].values())):
        total = sum(c.values())
        if total < 5:
            continue
        ref_upos = Counter(pair.split("->")[1] for pair in c.elements()).most_common(1)[0][0]
        pu = pooled.get(lemma)
        outlier = bool(pu and pu[2] >= MIN_POOLED and pu[1] >= MIN_POOLED_SHARE and pu[0] != ref_upos)
        upos_rows.append({"lemma": lemma, "disagreements": total, "pairs": dict(c.most_common(4)),
                          "pooled_ud": f"{pu[0]} {pu[1]:.0%} n={pu[2]}" if pu else None,
                          "perseus_outlier": outlier})
    return {"summary": summary, "by_agdt_label": table(by_label), "by_ref_deprel": table(by_ref_deprel),
            "upos_disagreements": upos_rows[:60],
            "deprel_confusion": {ref: dict(c.most_common(4)) for ref, c in
                                 sorted(label_conf.items(), key=lambda kv: -sum(kv[1].values()))}}


def render(report: dict) -> str:
    s = report["summary"]
    lines = ["## Harrington converter vs processed UD-Perseus", "",
             f"AGDT files {report['convert'].get('files')}, sentences {report['convert'].get('agdt_sents')}, "
             f"converter dropped {report['convert'].get('converter_dropped', 0)}; harmonized "
             f"{s['ours_sents']}; reference {s['ref_sents']}; shared ids {s['shared_ids']}; "
             f"form mismatch {s['form_mismatch']}; **matched {s['matched_sents']} sents / {s['tokens']} tokens**", "",
             "| metric | agreement % |", "|---|---:|"]
    lines += [f"| {m} | {s[m]} |" for m in ("uas", "las", "las_base", "upos", "lemma")]
    for key, title in (("by_agdt_label", "By AGDT relation (source label)"),
                       ("by_ref_deprel", "By reference deprel (base)")):
        lines += ["", f"### {title}", "", "| label | n | UAS | LAS(base) |", "|---|---:|---:|---:|"]
        lines += [f"| {k} | {v['n']} | {v['uas']} | {v['las_base']} |" for k, v in list(report[key].items())[:25]]
    lines += ["", "### Label disagreements where the head agrees (Perseus deprel <- ours)", "",
              "| Perseus | ours (count) |", "|---|---|"]
    lines += [f"| {ref} | " + ", ".join(f"{k} {v}" for k, v in c.items()) + " |"
              for ref, c in list(report["deprel_confusion"].items())[:20]]
    lines += ["", "### UPOS disagreements by lemma (ours->Perseus)", "",
              "| lemma | n | pairs | pooled UD | Perseus outlier |", "|---|---:|---|---|---|"]
    lines += [f"| {r['lemma']} | {r['disagreements']} | "
              + ", ".join(f"{k} {v}" for k, v in r["pairs"].items())
              + f" | {r['pooled_ud'] or '-'} | {'yes' if r['perseus_outlier'] else ''} |"
              for r in report["upos_disagreements"][:30]]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agdt", type=Path, default=DEFAULT_AGDT)
    ap.add_argument("--processed", type=Path, default=PROCESSED)
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--md", type=Path, default=None)
    a = ap.parse_args(argv)
    if not a.agdt.is_dir():
        print(f"AGDT directory not found: {a.agdt}", file=sys.stderr)
        return 2
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "raw" / "la_harrington-ud-train.conllu"
        raw.parent.mkdir()
        conv = convert_agdt(a.agdt, raw)
        out = harmonize_as_harrington(raw, Path(tmp) / "out")
        ours = read_conllu(out)
    ref: dict[str, list[Tok]] = {}
    for split in ("train", "dev", "test"):
        p = a.processed / f"la_perseus-ud-{split}.conllu"
        if p.exists():
            ref.update(read_conllu(p))
    report = compare(ours, ref, pooled_upos(a.processed))
    report["convert"] = conv
    md = render(report)
    print(md)
    if a.json:
        a.json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if a.md:
        a.md.write_text(md, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
