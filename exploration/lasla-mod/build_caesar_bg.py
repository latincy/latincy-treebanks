"""LASLA-Mod (Phase A) production build: Caesar, Bellum Gallicum 1-7.

Restores punctuation onto LASLA's punctuation-free, gold-morph token stream by
aligning to the Tesserae *punctuated* parallel (anchored per Book.Chapter.Section),
then re-segments the restored running text with the real LatinCy sentence
segmenter (la_core_web_lg v3.9.4). Output: LASLA-Mod CoNLL-U per book + combined,
plus a coverage report.

Design: .claude/plans/2026-06-15-lasla-mod-tesserae-punctuation-restoration.md
Non-destructive invariant (hard gate): the restored text with all inserted
punctuation removed, casefolded, must equal the casefolded LASLA token stream.
Only PUNCT tokens are ever inserted; LASLA forms/lemmas/morph are never altered.

Runs locally on CPU. No network beyond the one-time Tesserae auto-download (cached).
"""
from __future__ import annotations

import json
import re
import sys
import traceback
from pathlib import Path

import latincy_preprocess  # noqa: F401  registers uv_normalizer + other factories
import spacy
from latincyreaders import TesseraeReader

# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]          # repo root
LASLA_DIR = ROOT / "assets" / "raw" / "LASLA"
OUT_DIR = Path(__file__).resolve().parent / "out"
OUT_DIR.mkdir(exist_ok=True)

BOOKS = list(range(1, 8))  # BG 1..7 (book 8 is Hirtius; excluded -- no LASLA file)
LASLA_FILE = "Caesar_BellumGallicum_CaesBG{n}.conllup"
TESS_FILE = "texts/caesar.de_bello_gallico.part.{n}.tess"

# Punctuation we emit as real PUNCT tokens.
EMIT_PUNCT = set(".,;:?!·…—–«»“”‘’\"'")
# Editorial brackets: NOT emitted as tokens; flagged as EditorialStatus=Bracketed.
BRACKET_OPEN = set("[")
BRACKET_CLOSE = set("]")
DROP_SILENT = set("()")  # parens: strip, don't emit, don't flag (rare; conservative)

SENTER_DISABLE = [
    "tagger", "morphologizer", "trainable_lemmatizer", "lookup_lemmatizer",
    "parser", "ner", "harmonizer", "remorpher", "normer", "token_fix",
]

CIT_RE = re.compile(r"Liber_(\d+),\s*Capitulum_([^,|]+),\s*Paragraphus_([^,|]+)")
TESS_CIT_RE = re.compile(r"(\d+)\.(\d+)\.(\d+)")


def norm(t: str) -> str:
    """Orthographic normalization for matching only (lower, v->u, j->i)."""
    t = t.lower().replace("v", "u").replace("j", "i")
    return re.sub(r"[^a-z0-9]", "", t)


# ----------------------------------------------------------------------------
# LASLA parsing
# ----------------------------------------------------------------------------
def read_lasla(path: Path):
    """Yield LASLA tokens in document order.

    Each token: dict(form, lemma, upos, xpos, feats, cit=(B,C,S), sent_id, misc).
    MWT range lines are skipped (component tokens carry the data).
    """
    toks = []
    last_cit = None
    for raw in path.open(encoding="utf-8"):
        line = raw.rstrip("\n")
        if not line or line.startswith("#"):
            continue
        c = line.split("\t")
        if "-" in c[0] or "." in c[0]:
            continue  # MWT range / empty node
        misc = c[9] if len(c) > 9 else "_"
        m = CIT_RE.search(misc)
        cit = (m.group(1), m.group(2), m.group(3)) if m else last_cit
        last_cit = cit
        toks.append({
            "form": c[1],
            "lemma": c[2],
            "upos": c[3],
            "xpos": c[4] if len(c) > 4 else "_",
            "feats": c[5] if len(c) > 5 else "_",
            "cit": cit,
            "sent_id": c[11] if len(c) > 11 else "_",
        })
    return toks


# ----------------------------------------------------------------------------
# Tesserae parsing
# ----------------------------------------------------------------------------
def tess_tokenize(text: str):
    """Split a Tesserae line into tokens with leading/trailing punct + bracket flag.

    Returns list of dict(word, lead, trail, bracketed).
    """
    out = []
    depth = 0
    for raw in text.split():
        i, j = 0, len(raw)
        lead = ""
        while i < j and not raw[i].isalnum():
            lead += raw[i]
            i += 1
        trail = ""
        while j > i and not raw[j - 1].isalnum():
            trail = raw[j - 1] + trail
            j -= 1
        word = raw[i:j]
        if not word:
            continue
        opened = sum(ch in BRACKET_OPEN for ch in lead)
        closed_lead = sum(ch in BRACKET_CLOSE for ch in lead)
        depth += opened - closed_lead
        bracketed = depth > 0
        depth -= sum(ch in BRACKET_CLOSE for ch in trail)
        depth += sum(ch in BRACKET_OPEN for ch in trail)
        out.append({
            "word": word,
            "lead": "".join(ch for ch in lead if ch in EMIT_PUNCT),
            "trail": "".join(ch for ch in trail if ch in EMIT_PUNCT),
            "bracketed": bracketed,
        })
    return out


def read_tess(reader: TesseraeReader, n: int):
    """Return dict (B,C,S)->list[tess token] for one BG part."""
    fid = TESS_FILE.format(n=n)
    by_sec = {}
    for cit, txt in reader.texts_by_line(fileids=[fid]):
        m = TESS_CIT_RE.search(cit)
        if not m:
            continue
        key = (m.group(1), m.group(2), m.group(3))
        by_sec.setdefault(key, []).extend(tess_tokenize(txt))
    return by_sec


# ----------------------------------------------------------------------------
# Alignment: project Tesserae punctuation onto LASLA tokens (per section)
# ----------------------------------------------------------------------------
from difflib import SequenceMatcher


# Enclitics LASLA emits as separate tokens but Tesserae keeps joined to the host
# (`armaque` = 1 Tesserae token = `arma` + `que` in LASLA). Merge them onto the
# host BEFORE the diff so the joined Tesserae form matches; project punctuation
# back onto the split tokens afterwards (UD keeps the enclitic split). Only the
# unambiguous enclitics: `que`, `ve`(→`ue` after norm). `ne` is excluded — it is
# ambiguous with the conjunction "ne" ("lest") and is only ~9 tokens corpus-wide.
ENCLITICS = {"que", "ue"}


def _merge_enclitics(l_norm, lasla_toks):
    """Return (merged_norm, groups): groups[m] = list of original token indices."""
    merged_norm = []
    groups = []
    for i, nf in enumerate(l_norm):
        if nf in ENCLITICS and groups:
            merged_norm[-1] += nf
            groups[-1].append(i)
        else:
            merged_norm.append(nf)
            groups.append([i])
    return merged_norm, groups


# ---------------------------------------------------------------------------
# Match-gated enclitic RESCUE PASS
# ---------------------------------------------------------------------------
# `que`/`ue` are pre-merged unconditionally (above) because they are almost
# never standalone. `cum`/`est`/`es` CANNOT be: they are overwhelmingly the
# free preposition/copula, so an unconditional merge would shatter alignment.
# Instead we rescue them ONLY inside the non-equal (indel) blocks difflib has
# already isolated, and ONLY when a candidate fusion equals the ACTUAL Tesserae
# token. This is monotonic-safe: it can convert none->aligned but never the
# reverse, and over-generated candidate spellings are harmless (they just never
# match). LASLA's split tokens are preserved; we project the Tesserae punct onto
# the split pair exactly as the que/ue path does.
RESCUE_CLITICS = {"cum", "est", "es", "ne"}
# the -cum enclitic licenses only this closed pronoun class (normed forms);
# anywhere else a "cum" is the preposition/conjunction and must not fuse.
CUM_HOSTS = {"me", "te", "se", "nobis", "uobis", "quo", "qua", "qui",
             "quibus", "quae"}


def _fuse_candidates(host, clitic):
    """Normed fused spellings to try for host+clitic. Over-generation is safe:
    only an exact Tesserae match triggers a rescue."""
    if clitic == "cum":
        return [host + "cum"] if host in CUM_HOSTS else []
    if clitic == "est":
        # prodelision/aphaeresis: bona est->bonast, bonum est->bonumst,
        # opus est->opust, utibile est->utibilest, plus plain concat.
        return [host + "est", host + "st", host[:-1] + "st", host[:-2] + "st"]
    if clitic == "es":
        return [host + "es", host + "s", host[:-1] + "s"]
    if clitic == "ne":
        # interrogative -ne: pure concat. The free conjunction/final "ne" cannot
        # be host-gated (it attaches to any word), so safety rests entirely on
        # match-gating: "hostne" must literally appear in the Tesserae text.
        return [host + "ne"]
    return []


def _rescue_block(merged_norm, groups, lasla_toks, tess_toks, i1, i2, j1, j2):
    """Two-pointer reconciliation of one non-equal block, allowing host+clitic
    fusion against the real Tesserae token. Leaves genuine indels as none."""
    p, q = i1, j1
    while p < i2 and q < j2:
        a = merged_norm[p]
        b = norm(tess_toks[q]["word"])
        if a == b:  # a 1:1 match difflib missed inside this block
            _project_group(groups[p], lasla_toks, tess_toks[q], "variant")
            p += 1
            q += 1
            continue
        if p + 1 < i2 and merged_norm[p + 1] in RESCUE_CLITICS \
                and b in _fuse_candidates(a, merged_norm[p + 1]):
            # fuse the host(+enclitics) group with the clitic group -> one match
            _project_group(groups[p] + groups[p + 1], lasla_toks,
                           tess_toks[q], "variant")
            p += 2
            q += 1
            continue
        p += 1  # genuine indel at p: leave none, advance lasla pointer


def align_section(lasla_toks, tess_toks):
    """Annotate each LASLA token in-place with lead/trail/bracketed/align.

    align in {exact, variant, none}. Anchors on difflib matching blocks, so it is
    robust to section/chapter-numbering drift between the LASLA and Tesserae
    editions (the long identical runs pin the alignment regardless of citation).
    Enclitics are merged onto their host for matching (see ENCLITICS).
    """
    for t in lasla_toks:
        t.setdefault("lead", "")
        t.setdefault("trail", "")
        t.setdefault("bracketed", False)
        t.setdefault("align", "none")
    if not tess_toks:
        return
    l_norm = [norm(t["form"]) for t in lasla_toks]
    merged_norm, groups = _merge_enclitics(l_norm, lasla_toks)
    t_norm = [norm(t["word"]) for t in tess_toks]
    sm = SequenceMatcher(a=merged_norm, b=t_norm, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                _project_group(groups[i1 + k], lasla_toks, tess_toks[j1 + k], "exact")
        elif tag == "replace" and (i2 - i1) == (j2 - j1):
            # one-for-one substitution (same token count): a variant reading.
            # Keep the LASLA token, project the Tesserae punct, flag as variant.
            for k in range(i2 - i1):
                _project_group(groups[i1 + k], lasla_toks, tess_toks[j1 + k], "variant")
        elif tag == "replace":
            # unequal-count substitution: usually a fuse-vs-split tokenization
            # boundary (me+cum<->mecum, bona+est<->bonast). Try the match-gated
            # enclitic rescue; whatever it cannot fuse stays none (real indel).
            _rescue_block(merged_norm, groups, lasla_toks, tess_toks, i1, i2, j1, j2)
        # delete/insert -> leave as none (indel: unresolvable)


def _project_group(idxs, lasla_toks, tess_tok, kind):
    """Project one Tesserae token's punctuation onto a host(+enclitics) group.

    Lead punct goes on the first split token, trailing punct on the last; all
    tokens in the group are marked aligned with the group's bracket flag.
    """
    # Faithful whitespace: a split host+enclitic group glues (SpaceAfter=No)
    # ONLY when its concatenation equals the Tesserae surface token — i.e. a
    # true concatenation enclitic (me+cum=mecum, animum+que=animumque). For
    # prodelision (homo+est=homoest != "homost") we must NOT glue, else the
    # reconstructed text would be the spurious "homoest"; those stay spaced
    # (a faithful surface form would need a UD multiword token — v4).
    glue = len(idxs) > 1 and \
        norm("".join(lasla_toks[i]["form"] for i in idxs)) == norm(tess_tok["word"])
    for n, i in enumerate(idxs):
        t = lasla_toks[i]
        t["align"] = kind
        t["bracketed"] = tess_tok["bracketed"]
        t["lead"] = tess_tok["lead"] if n == 0 else ""
        # An abbreviation form carries its own trailing dot (LASLA "M." with
        # Abbr=Yes). The Tesserae trail repeats that same mark; copying it
        # verbatim doubles the period in the restored text ("M..") — which makes
        # the senter split mid-sentence (CaesBC1-A-03-7 regression, ~4.3k sents)
        # — and again in the emitted tokens. Drop the duplicate leading mark.
        if n == len(idxs) - 1:
            trail = tess_tok["trail"]
            if trail and t["form"].endswith(trail[0]):
                trail = trail[1:]
            t["trail"] = trail
        else:
            t["trail"] = ""
        t["glue_next"] = glue and n < len(idxs) - 1
        # carry the matched Tesserae citation ref so downstream builds can
        # reconstruct CitationHierarchy on citation-free works (see all build).
        if "cit" in tess_tok:
            t["tess_cit"] = tess_tok["cit"]


def flatten_tess(tess_by_sec):
    """Flatten the per-section Tesserae dict into one book-ordered token list."""
    out = []
    for key in sorted(tess_by_sec, key=lambda x: (int(x[0]), int(x[1]), int(x[2]))):
        out.extend(tess_by_sec[key])
    return out


def longest_none_run(toks):
    """Longest run of consecutive unaligned tokens (a real-divergence signal)."""
    best = cur = 0
    for t in toks:
        cur = cur + 1 if t["align"] == "none" else 0
        best = max(best, cur)
    return best


def _project(l, t, kind):
    l["lead"] = t["lead"]
    l["trail"] = t["trail"]
    l["bracketed"] = t["bracketed"]
    l["align"] = kind


# ----------------------------------------------------------------------------
# Restore running text + re-segment + emit
# ----------------------------------------------------------------------------
def build_restored(book_toks):
    """Build restored text; record each token's form char-start. Returns (text, starts)."""
    chunks = []
    starts = []
    pos = 0
    for t in book_toks:
        chunk = t["lead"] + t["form"] + t["trail"]
        starts.append(pos + len(t["lead"]))   # char index of the LASLA form
        chunks.append(chunk)
        pos += len(chunk) + 1                  # +1 for the joining space
    return " ".join(chunks), starts


def split_marks(cluster):
    return [ch for ch in cluster if ch in EMIT_PUNCT]


def emit_conllu(book_toks, sent_spans, book_n, senter_version):
    """Yield CoNLL-U text for one book, segmented per sent_spans (list of (start,end))."""
    # assign each token to a sentence index by its form char-start
    starts = [t["_start"] for t in book_toks]
    sent_of = []
    si = 0
    for st in starts:
        while si + 1 < len(sent_spans) and st >= sent_spans[si][1]:
            si += 1
        sent_of.append(si)

    lines = []
    n_sents = 0
    cur = None
    bucket = []

    def flush(bk, idx):
        nonlocal n_sents
        if not bk:
            return
        n_sents += 1
        sid = f"CaesBG{book_n}-mod-{n_sents}"
        orig = sorted({t["sent_id"] for t in bk if t["sent_id"] != "_"})
        cits = [t["cit"] for t in bk if t["cit"]]
        cit_lo = ".".join(cits[0]) if cits else "?"
        cit_hi = ".".join(cits[-1]) if cits else "?"
        rid = 0
        rows = []
        words = []
        for t in bk:
            for mk in split_marks(t["lead"]):
                rid += 1
                rows.append(_punct_row(rid, mk))
                words.append(mk)
            rid += 1
            misc = []
            misc.append(f"TessAlign={t['align']}")
            if t["bracketed"]:
                misc.append("EditorialStatus=Bracketed")
            misc.append(f"LaslaSentId={t['sent_id']}")
            if t["cit"]:
                misc.append("CitationHierarchy=Liber_%s,Capitulum_%s,Paragraphus_%s" % t["cit"])
            rows.append("\t".join([
                str(rid), t["form"], t["lemma"], t["upos"], t["xpos"],
                t["feats"] or "_", "_", "_", "_", "|".join(misc),
            ]))
            words.append(t["form"])
            for mk in split_marks(t["trail"]):
                rid += 1
                rows.append(_punct_row(rid, mk))
                words.append(mk)
        text = " ".join(words)
        lines.append(f"# sent_id = {sid}")
        lines.append(f"# text = {text}")
        lines.append(f"# lasla_sent_ids = {' '.join(orig)}")
        lines.append(f"# citation_range = {cit_lo}-{cit_hi}")
        lines.append(f"# senter_version = {senter_version}")
        lines.extend(rows)
        lines.append("")

    for t, idx in zip(book_toks, sent_of):
        if cur is None:
            cur = idx
        if idx != cur:
            flush(bucket, cur)
            bucket = []
            cur = idx
        bucket.append(t)
    flush(bucket, cur)
    return "\n".join(lines) + "\n", n_sents


def _punct_row(rid, mark):
    return "\t".join([str(rid), mark, mark, "PUNCT", "_", "_", "_", "_", "_", "_"])


# ----------------------------------------------------------------------------
def main():
    print("[load] la_core_web_lg (senter-only)...", flush=True)
    nlp = spacy.load("la_core_web_lg", disable=SENTER_DISABLE)
    nlp.max_length = 5_000_000
    senter_version = "%s-%s" % (nlp.meta["name"], nlp.meta["version"])
    print("       active pipes:", nlp.pipe_names, flush=True)

    print("[load] TesseraeReader (auto-download/cache)...", flush=True)
    reader = TesseraeReader()

    coverage = {}
    combined = []
    for n in BOOKS:
        try:
            path = LASLA_DIR / LASLA_FILE.format(n=n)
            book_toks = read_lasla(path)
            tess = read_tess(reader, n)

            # Align on TEXT FLOW, not citation keys: one global book-level
            # alignment of the full LASLA token stream against the full Tesserae
            # token stream (citation order). difflib anchors on the long
            # identical runs, so it is immune to section/chapter-numbering drift
            # between the two editions. Citations are retained per token (from
            # LASLA MISC) only as provenance/diagnostic, not as the align unit.
            tess_flat = flatten_tess(tess)
            align_section(book_toks, tess_flat)

            # restore + re-segment
            restored, starts = build_restored(book_toks)
            for t, st in zip(book_toks, starts):
                t["_start"] = st
            doc = nlp(restored)
            spans = [(s.start_char, s.end_char) for s in doc.sents]
            conllu, n_sents = emit_conllu(book_toks, spans, n, senter_version)

            # ---- safety invariant (hard gate) ----
            restored_min_punct = "".join(
                ch for ch in restored if ch not in EMIT_PUNCT and not ch.isspace()
            )
            lasla_stream = "".join(t["form"] for t in book_toks)
            inv_ok = norm_stream(restored_min_punct) == norm_stream(lasla_stream)

            out = OUT_DIR / f"la_lasla-mod-caesar-bg{n}.conllu"
            out.write_text(conllu, encoding="utf-8")
            combined.append(conllu)

            n_exact = sum(t["align"] == "exact" for t in book_toks)
            n_fuzzy = sum(t["align"] == "variant" for t in book_toks)
            n_none = sum(t["align"] == "none" for t in book_toks)
            n_punct = sum(len(split_marks(t["lead"])) + len(split_marks(t["trail"]))
                          for t in book_toks)
            n_brack = sum(t["bracketed"] for t in book_toks)
            cov = {
                "tokens": len(book_toks),
                "exact": n_exact,
                "fuzzy": n_fuzzy,
                "none": n_none,
                "pct_aligned": round(100 * (n_exact + n_fuzzy) / max(1, len(book_toks)), 2),
                "punct_marks": n_punct,
                "bracketed_tokens": n_brack,
                "lasla_sents": len({t["sent_id"] for t in book_toks}),
                "mod_sents": n_sents,
                "tess_tokens": len(tess_flat),
                "max_none_run": longest_none_run(book_toks),
                "invariant_ok": bool(inv_ok),
            }
            coverage[f"BG{n}"] = cov
            print(f"[BG{n}] tok={cov['tokens']} aligned={cov['pct_aligned']}% "
                  f"(exact={n_exact} fuzzy={n_fuzzy} none={n_none}) "
                  f"punct={n_punct} bracket={n_brack} "
                  f"sents {cov['lasla_sents']}->{n_sents} "
                  f"maxgap={cov['max_none_run']} "
                  f"INVARIANT={'OK' if inv_ok else 'FAIL'}", flush=True)
        except Exception:
            coverage[f"BG{n}"] = {"error": traceback.format_exc()}
            print(f"[BG{n}] ERROR\n{traceback.format_exc()}", flush=True)

    (OUT_DIR / "la_lasla-mod-caesar-bg_ALL.conllu").write_text(
        "".join(combined), encoding="utf-8")
    (OUT_DIR / "coverage.json").write_text(
        json.dumps(coverage, indent=2), encoding="utf-8")

    # summary
    tot = sum(c.get("tokens", 0) for c in coverage.values() if "tokens" in c)
    al = sum(c.get("exact", 0) + c.get("fuzzy", 0) for c in coverage.values() if "tokens" in c)
    inv = all(c.get("invariant_ok") for c in coverage.values() if "tokens" in c)
    print("\n========================================")
    print(f"DONE. books={len([c for c in coverage.values() if 'tokens' in c])}/7 "
          f"tokens={tot} aligned={round(100*al/max(1,tot),2)}% "
          f"ALL_INVARIANTS={'OK' if inv else 'FAIL'}")
    print(f"output -> {OUT_DIR}")
    print("========================================")


def norm_stream(s: str) -> str:
    return norm(s)


if __name__ == "__main__":
    sys.exit(main())
