"""LASLA-Mod build, harmonized-sourced + parameterized by work.

Architecture (agreed 2026-06-15): source tokens from the **already-harmonized**
`assets/processed/la_lasla-ud-{split}.conllu` (filtered by sent_id prefix), strip
the synthetic terminal `.`, align to the Tesserae punctuated parallel (global
text-flow alignment, enclitic-aware), project punctuation, and re-segment with the
LatinCy senter. Output matches the harmonized 10-column format automatically
because the lexical rows are copied verbatim from the harmonized source.

This generalizes `build_caesar_bg.py`; it reuses that module's validated aligner
(`align_section`, enclitic merge, flatten, tess tokenizer). First target: Virgil
*Aeneid* (`VerAen`) — verse, to validate the re-segmentation payload (LASLA mashes
hexameter lines into multi-line units; the senter should recover real sentences).

Design: .claude/plans/2026-06-15-lasla-mod-tesserae-punctuation-restoration.md
Safety invariant (hard gate): restored text minus inserted punctuation, casefolded,
== the source LASLA token stream. Only PUNCT tokens are inserted.
"""
from __future__ import annotations

import json
import re
import sys
import traceback
from pathlib import Path

import latincy_preprocess  # noqa: F401  registers uv_normalizer etc.
import spacy
from latincyreaders import TesseraeReader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_caesar_bg import (  # reuse validated primitives
    EMIT_PUNCT, SENTER_DISABLE, align_section, flatten_tess, longest_none_run,
    norm, split_marks, tess_tokenize,
)

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "assets" / "processed"
OUT_DIR = Path(__file__).resolve().parent / "out"
OUT_DIR.mkdir(exist_ok=True)

# ---- work registry -----------------------------------------------------------
# sources: harmonized split files to pull from (sent_id prefix filter).
# tess: Tesserae fileids whose tokens, concatenated in citation order, parallel
# the work's text flow.
WORKS = {
    "VerAen": {
        "name": "Vergil, Aeneid",
        "prefix": "VerAen",
        "splits": ["train", "dev"],
        "tess": [f"texts/vergil.aeneid.part.{i}.tess" for i in range(1, 13)],
        "verse": True,
    },
    "CaesBG": {
        "name": "Caesar, Bellum Gallicum",
        "prefix": "CaesBG",
        "splits": ["train", "test"],
        "tess": [f"texts/caesar.de_bello_gallico.part.{i}.tess" for i in range(1, 8)],
        "verse": False,
    },
}

CIT_LIBER = re.compile(r"Liber_(\d+)")
CIT_UNIT = re.compile(r"(?:Versus|Paragraphus|Capitulum)_(\d+)")
SENTID_TAIL = re.compile(r"(\d+)$")


# ---- harmonized source -------------------------------------------------------
def read_harmonized(prefix, splits):
    """Return work tokens in document order; synthetic PUNCT stripped.

    Each token: dict(form, lemma, upos, xpos, feats, misc, sent_id, order_key).
    Sentences are sorted into canonical order by (Liber, unit, sent_id tail) so
    that train/dev (or train/test) concatenation matches the poem's text flow.
    """
    sents = []  # (order_key, sent_id, [tok,...])
    for split in splits:
        path = PROC / f"la_lasla-ud-{split}.conllu"
        sid = None
        cur = []
        for raw in path.open(encoding="utf-8"):
            line = raw.rstrip("\n")
            if line.startswith("# sent_id"):
                sid = line.split("=", 1)[1].strip()
            elif line.startswith("#"):
                continue
            elif line:
                if sid is None or not sid.startswith(prefix):
                    continue
                c = line.split("\t")
                if "-" in c[0] or "." in c[0]:
                    continue
                if c[3] == "PUNCT":          # strip synthetic terminal '.'
                    continue
                cur.append({
                    "form": c[1], "lemma": c[2], "upos": c[3],
                    "xpos": c[4] if len(c) > 4 else "_",
                    "feats": c[5] if len(c) > 5 else "_",
                    "misc": c[9] if len(c) > 9 else "_",
                    "sent_id": sid,
                })
            else:  # blank -> end of sentence
                if cur and sid and sid.startswith(prefix):
                    sents.append((_order_key(cur[0]["misc"], sid), sid, cur))
                cur = []
        if cur and sid and sid.startswith(prefix):
            sents.append((_order_key(cur[0]["misc"], sid), sid, cur))

    sents.sort(key=lambda x: x[0])
    toks = []
    for _, sid, grp in sents:
        toks.extend(grp)
    return toks, sents


def _order_key(misc, sid):
    lib = CIT_LIBER.search(misc)
    unit = CIT_UNIT.search(misc)
    tail = SENTID_TAIL.search(sid)
    return (int(lib.group(1)) if lib else 0,
            int(unit.group(1)) if unit else 0,
            int(tail.group(1)) if tail else 0)


# ---- Tesserae ----------------------------------------------------------------
TESS_LIBER = re.compile(r"(\d+)\.")


def read_tess_by_liber(reader, fileids):
    """Bucket Tesserae tokens by book number (citation tag `<auth wk B...>`).

    Per-book windows keep the global text-flow alignment fast on long works
    (the full Aeneid is ~60k tokens; book-level difflib is ~5k×5k) while still
    absorbing line/section drift *within* a book. Book boundaries don't drift, so
    they are safe coarse anchors — citations as a guide, text flow as the basis.
    """
    by = {}
    for fid in fileids:
        for cit, txt in reader.texts_by_line(fileids=[fid]):
            m = TESS_LIBER.search(cit)
            lib = int(m.group(1)) if m else 0
            by.setdefault(lib, []).extend(tess_tokenize(txt))
    return by


def _liber_of(misc):
    m = CIT_LIBER.search(misc or "")
    return int(m.group(1)) if m else 0


# ---- restore / segment / emit ------------------------------------------------
def build_restored(toks):
    chunks, starts, pos = [], [], 0
    for t in toks:
        chunk = t["lead"] + t["form"] + t["trail"]
        starts.append(pos + len(t["lead"]))
        chunks.append(chunk)
        pos += len(chunk) + 1
    return " ".join(chunks), starts


def _harm_token_row(rid, t, space_after_no=False):
    misc = t["misc"] if t["misc"] and t["misc"] != "_" else ""
    extra = [f"TessAlign={t['align']}"]
    if t.get("bracketed"):
        extra.append("EditorialStatus=Bracketed")
    if space_after_no:
        extra.append("SpaceAfter=No")
    misc = "|".join([m for m in [misc] if m] + extra)
    return "\t".join([str(rid), t["form"], t["lemma"], t["upos"], t["xpos"],
                      t["feats"] or "_", "_", "_", "_", misc])


def _harm_punct_row(rid, mark, space_after_no=False):
    misc = "SpaceAfter=No" if space_after_no else "_"
    return "\t".join([str(rid), mark, mark, "PUNCT", "punc", "_", "_", "_", "_", misc])


def _emit_rows(bk):
    """Build (rows, text) for one sentence bucket with faithful SpaceAfter=No.

    Whitespace mirrors the Tesserae source: leading punct glues to the word it
    precedes; a word glues to its trailing punct or to its enclitic continuation
    (glue_next, set match-gated in _project_group); the last trailing mark of a
    Tesserae token is followed by a space. `# text` is rebuilt to honour these
    boundaries so it agrees with the SpaceAfter flags below it.
    """
    rid, rows, text = 0, [], []
    for t in bk:
        leads = split_marks(t["lead"])
        trails = split_marks(t["trail"])
        # An abbreviation form carries its own trailing dot (LASLA "M." with
        # Abbr=Yes); the projected Tesserae trail repeats that same mark. Drop
        # the duplicate so the period is emitted once — emitting "M.." makes the
        # senter split mid-sentence (CaesBC1-A-03-7 regression, ~4.3k sents).
        if trails and t["form"].endswith(trails[0]):
            trails = trails[1:]
        for mk in leads:
            rid += 1
            rows.append(_harm_punct_row(rid, mk, True))      # glues to next word
            text.append(mk)
        rid += 1
        word_sa = bool(trails) or bool(t.get("glue_next"))
        rows.append(_harm_token_row(rid, t, word_sa))
        text.append(t["form"] + ("" if word_sa else " "))
        for k, mk in enumerate(trails):
            rid += 1
            not_last = k != len(trails) - 1
            rows.append(_harm_punct_row(rid, mk, not_last))
            text.append(mk + ("" if not_last else " "))
    return rows, "".join(text).rstrip()


def emit_and_segment(toks, nlp, prefix, senter_version):
    restored, starts = build_restored(toks)
    for t, st in zip(toks, starts):
        t["_start"] = st
    doc = nlp(restored)
    spans = [(s.start_char, s.end_char) for s in doc.sents]

    # assign tokens to new sentences by form char-start
    sent_of, si = [], 0
    for t in toks:
        while si + 1 < len(spans) and t["_start"] >= spans[si][1]:
            si += 1
        sent_of.append(si)

    lines, n_sents = [], 0
    new_to_orig = []   # per new sentence: set of source lasla sent_ids
    cur, bucket = None, []

    def flush(bk):
        nonlocal n_sents
        if not bk:
            return
        n_sents += 1
        sid = f"{prefix}-mod-{n_sents}"
        orig = []
        for t in bk:
            if t["sent_id"] not in orig:
                orig.append(t["sent_id"])
        new_to_orig.append(orig)
        rows, text = _emit_rows(bk)
        lines.append(f"# sent_id = {sid}")
        lines.append(f"# text = {text}")
        lines.append(f"# source_lasla_sent_ids = {' '.join(orig)}")
        lines.append(f"# senter_version = {senter_version}")
        lines.extend(rows)
        lines.append("")

    for t, idx in zip(toks, sent_of):
        if cur is None:
            cur = idx
        if idx != cur:
            flush(bucket); bucket = []; cur = idx
        bucket.append(t)
    flush(bucket)
    return "\n".join(lines) + "\n", n_sents, new_to_orig


def boundary_stats(orig_sents, new_to_orig):
    """Compare new boundaries vs original LASLA units.

    merges  = new sentences spanning >1 original unit.
    splits  = original units appearing in >1 new sentence (the verse payload).
    """
    from collections import defaultdict
    orig_in_new = defaultdict(set)
    for ni, origs in enumerate(new_to_orig):
        for o in origs:
            orig_in_new[o].add(ni)
    splits = sum(1 for o, ns in orig_in_new.items() if len(ns) > 1)
    merges = sum(1 for origs in new_to_orig if len(origs) > 1)
    # sample split units (mashed -> multiple sentences) for the validation story
    split_examples = [o for o, ns in orig_in_new.items() if len(ns) > 1][:5]
    return {"orig_units": len(orig_sents), "new_sents": len(new_to_orig),
            "split_units": splits, "merge_sents": merges,
            "split_examples": split_examples}


# ---- main --------------------------------------------------------------------
def run(work_key):
    w = WORKS[work_key]
    print(f"[load] senter...", flush=True)
    nlp = spacy.load("la_core_web_lg", disable=SENTER_DISABLE)
    nlp.max_length = 8_000_000
    senter_version = "%s-%s" % (nlp.meta["name"], nlp.meta["version"])
    reader = TesseraeReader()

    toks, orig_sents = read_harmonized(w["prefix"], w["splits"])
    tess_by_lib = read_tess_by_liber(reader, w["tess"])
    tess_total = sum(len(v) for v in tess_by_lib.values())

    # align per book (Liber): text-flow within, citation as coarse anchor
    from itertools import groupby
    for lib, grp in groupby(toks, key=lambda t: _liber_of(t["misc"])):
        grp = list(grp)
        align_section(grp, tess_by_lib.get(lib, []))

    conllu, n_sents, new_to_orig = emit_and_segment(toks, nlp, w["prefix"], senter_version)

    # safety invariant
    restored, _ = build_restored(toks)
    rmp = "".join(ch for ch in restored if ch not in EMIT_PUNCT and not ch.isspace())
    stream = "".join(t["form"] for t in toks)
    inv_ok = norm(rmp) == norm(stream)

    out = OUT_DIR / f"la_lasla-mod-{w['prefix']}.conllu"
    out.write_text(conllu, encoding="utf-8")

    n_exact = sum(t["align"] == "exact" for t in toks)
    n_fuzzy = sum(t["align"] == "variant" for t in toks)
    n_none = sum(t["align"] == "none" for t in toks)
    n_punct = sum(len(split_marks(t["lead"])) + len(split_marks(t["trail"])) for t in toks)
    bstats = boundary_stats(orig_sents, new_to_orig)
    cov = {
        "work": w["name"], "verse": w["verse"], "tokens": len(toks),
        "tess_tokens": tess_total, "exact": n_exact, "fuzzy": n_fuzzy, "none": n_none,
        "pct_aligned": round(100 * (n_exact + n_fuzzy) / max(1, len(toks)), 2),
        "punct_marks": n_punct, "max_none_run": longest_none_run(toks),
        "invariant_ok": bool(inv_ok), **bstats,
    }
    (OUT_DIR / f"coverage-{w['prefix']}.json").write_text(json.dumps(cov, indent=2))
    print(f"[{w['prefix']}] {w['name']}", flush=True)
    print(f"  tokens={cov['tokens']} aligned={cov['pct_aligned']}% "
          f"(exact={n_exact} fuzzy={n_fuzzy} none={n_none}) maxgap={cov['max_none_run']} "
          f"punct={n_punct} INVARIANT={'OK' if inv_ok else 'FAIL'}", flush=True)
    print(f"  boundaries: orig_units={bstats['orig_units']} -> new_sents={bstats['new_sents']} "
          f"| split_units={bstats['split_units']} merge_sents={bstats['merge_sents']}", flush=True)
    print(f"  output -> {out}", flush=True)
    return cov


if __name__ == "__main__":
    key = sys.argv[1] if len(sys.argv) > 1 else "VerAen"
    try:
        run(key)
    except Exception:
        print(traceback.format_exc(), flush=True)
        sys.exit(1)
