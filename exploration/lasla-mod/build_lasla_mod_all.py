"""LASLA-Mod whole-collection run (unattended).

Processes EVERY work present in the harmonized `la_lasla-ud-{train,dev,test}`
files: auto-maps each work to its Tesserae parallel (author alias + letters-only
fuzzy title, with a small alias dict for divergent Latin titles), aligns on text
flow (per first-citation-integer bucket), projects punctuation, re-segments with
the LatinCy senter, and emits harmonized-format CoNLL-U.

Everything is logged for adjudication: per-work coverage, invariant pass/fail,
boundary stats, the Tesserae match + confidence, and every work that could NOT be
mapped or processed. Designed to run once in the background with no prompts.

Outputs under exploration/lasla-mod/out/all/:
  <PREFIX>.conllu                per mapped+processed work
  REPORT.json                    full machine-readable report
(console prints a running summary + a final table)
"""
from __future__ import annotations

import json
import re
import sys
import traceback
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path

import latincy_preprocess  # noqa: F401
import spacy
from latincyreaders import TesseraeReader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_caesar_bg import (
    EMIT_PUNCT, SENTER_DISABLE, align_section, flatten_tess, longest_none_run,
    norm, split_marks, tess_tokenize,
)
from build_lasla_mod import (
    boundary_stats, build_restored, emit_and_segment,
)

ROOT = HERE.parents[1]
PROC = ROOT / "assets" / "processed"
RAW = ROOT / "assets" / "raw" / "LASLA"
OUT = HERE / "out" / "all"
OUT.mkdir(parents=True, exist_ok=True)

BIG_WORK_TOKENS = 15000  # above this, align per book-bucket; else whole-work

# LASLA author (lowercased) -> Tesserae author
AUTHOR_ALIAS = {
    "curtius": "curtius_rufus", "horatius": "horace", "juvenalis": "juvenal",
    "livius": "livy", "ovidius": "ovid", "sallustius": "sallust",
    "vergilius": "vergil", "vergil": "vergil", "terentius": "terence",
    "quintilianus": "quintilian", "lucanus": "lucan", "martialis": "martial",
    "hirtius": "caesar",
}
# LASLA prefix -> Tesserae author (overrides author alias where ambiguous)
PREFIX_AUTHOR = {
    "PliNH": "pliny_the_elder", "PliEp": "pliny_the_younger",
    "PlinPane": "pliny_the_younger", "HirtBG": "caesar",
    "BAfr": "caesar", "BAlex": "caesar", "BHisp": "caesar",
}
# LASLA prefix -> Tesserae work string (for divergent Latin titles).
# Values are matched (letters-only) against the Tesserae work_norm; map_work
# trusts an exact alias match over the fuzzy best, so these also DISAMBIGUATE
# near-tie collisions where fuzzy picks a wrong-but-higher-ratio sibling work
# (e.g. Seneca's three consolationes, Cicero's two pro-Rabirio speeches).
TITLE_ALIAS = {
    "CaesBG": "de_bello_gallico", "CaesBC": "de_bello_civili",
    "HirtBG": "de_bello_gallico",
    # --- disambiguation / gap fixes (2026-06-16) ---
    "Catul": "carmina",                       # Catullus, Carmina (title divergence)
    "Cic1Ver": "divinatio_in_c_verrem",       # In Verrem Actio Prima  (part 1)
    "Cic2Ver": "divinatio_in_c_verrem",       # In Verrem Actio Secunda (parts 2-6)
    "CicMScau": "pro_scauro",                 # Pro Scauro (was tying -> pro_murena)
    "CicRabPe": "pro_c_rabirio",              # Pro Rabirio Perduellionis Reo
                                              #   (was -> pro_c_rabirio_postumo)
    "CicRedQ": "cum_populo_gratias_egit",     # Post Reditum ad Quirites
                                              #   (was -> post_reditum_in_senatu)
    "SenMarci": "de_consolatione_ad_marciam", # ad Marciam (was tying -> ad_helviam)
    # --- title-alias gap fixes (2026-06-16, second pass) ---
    "HorCarm": "odes",                        # Carmina = Odes (4 books; was tying -> carmen_saeculare)
    "HorSerm": "satires",                     # Sermones = Satires (2 books; was tying -> odes)
    "JuvSatur": "satires",                    # Saturae = Satires
    "PersiusS": "satires",                    # Satirae = Satires
    "PetronSa": "satyricon",                  # Satiricon = Satyricon (title divergence)
    "PliEp": "letters",                       # Epistulae = Letters (10 books)
    "Propert": "elegies",                     # Elegiae = Elegies
    "SenHelvi": "de_consolatione_ad_helviam", # ad Helviam (disambiguate consolationes)
    "SenPolyb": "de_consolatione_ad_polybium",# ad Polybium (disambiguate consolationes)
    "SalHistF": "histories",                  # Fragmenta Historiarum = Histories (verify coverage)
}
RATIO_THRESHOLD = 0.6


def lonly(s):
    return re.sub(r"[^a-z]", "", s.lower())


# ---- registries --------------------------------------------------------------
def raw_registry():
    """prefix -> (author, title) parsed from raw LASLA filenames."""
    reg = {}
    for f in sorted(RAW.glob("*.conllup")):
        parts = f.stem.split("_")
        if len(parts) < 3:
            continue
        author = parts[0]
        prefix = re.sub(r"\d+$", "", parts[-1])
        title = "".join(parts[1:-1])
        reg.setdefault(prefix, (author, title))
    return reg


def tess_index(reader):
    """tess_author -> list of (work_norm, [fileids]) grouped across parts."""
    groups = defaultdict(lambda: defaultdict(list))
    for fid in reader.fileids():
        b = fid.split("/")[-1][:-5]            # drop texts/ and .tess
        author = b.split(".")[0]
        rest = b[len(author) + 1:]
        work = re.split(r"\.part", rest)[0]
        groups[author][lonly(work)].append(fid)
    return {a: list(w.items()) for a, w in groups.items()}


def map_work(prefix, author, title, tindex):
    tauth = PREFIX_AUTHOR.get(prefix) or AUTHOR_ALIAS.get(author.lower(), author.lower())
    if tauth not in tindex:
        return None, {"reason": "author_not_in_tesserae", "tess_author": tauth}
    target = lonly(TITLE_ALIAS.get(prefix, title))
    best, best_r = None, 0.0
    for work_norm, fids in tindex[tauth]:
        r = SequenceMatcher(None, target, work_norm).ratio()
        if r > best_r:
            best, best_r, best_fids = work_norm, r, fids
    if prefix in TITLE_ALIAS:
        # trust the alias: pick exact/contains match
        for work_norm, fids in tindex[tauth]:
            if work_norm == target:
                return fids, {"tess_author": tauth, "tess_work": work_norm, "ratio": 1.0, "via": "alias"}
    if best_r >= RATIO_THRESHOLD:
        return best_fids, {"tess_author": tauth, "tess_work": best, "ratio": round(best_r, 3), "via": "fuzzy"}
    return None, {"reason": "low_title_ratio", "tess_author": tauth,
                  "best": best, "ratio": round(best_r, 3)}


# ---- read all harmonized LASLA once, bucket by work --------------------------
CIT_FIRST_INT = re.compile(r"_(\d+)")
SENTID_TAIL = re.compile(r"(\d+)$")


def work_prefix_of(sid):
    return re.sub(r"\d+$", "", sid.split("-")[0])


def first_int(misc):
    m = CIT_FIRST_INT.search(misc or "")
    return int(m.group(1)) if m else 0


def read_all_works():
    """prefix -> list of (order_key, sent_id, [tok]) sentences (synthetic '.' stripped)."""
    works = defaultdict(list)
    for split in ("train", "dev", "test"):
        path = PROC / f"la_lasla-ud-{split}.conllu"
        if not path.exists():
            continue
        sid, cur = None, []
        for raw in path.open(encoding="utf-8"):
            line = raw.rstrip("\n")
            if line.startswith("# sent_id"):
                sid = line.split("=", 1)[1].strip()
            elif line.startswith("#"):
                continue
            elif line:
                c = line.split("\t")
                if "-" in c[0] or "." in c[0] or len(c) < 4 or c[3] == "PUNCT":
                    continue
                cur.append({"form": c[1], "lemma": c[2], "upos": c[3],
                            "xpos": c[4] if len(c) > 4 else "_",
                            "feats": c[5] if len(c) > 5 else "_",
                            "misc": c[9] if len(c) > 9 else "_", "sent_id": sid})
            else:
                if cur and sid:
                    pre = work_prefix_of(sid)
                    tail = SENTID_TAIL.search(sid)
                    key = (first_int(cur[0]["misc"]), int(tail.group(1)) if tail else 0)
                    works[pre].append((key, sid, cur))
                cur = []
        if cur and sid:
            pre = work_prefix_of(sid)
            works[pre].append(((first_int(cur[0]["misc"]), 0), sid, cur))
    for pre in works:
        works[pre].sort(key=lambda x: x[0])
    return works


# ---- Tesserae citation -> CitationHierarchy reconstruction (CHANGE 3) --------
# The Tesserae citation tag encodes a per-token structural ref. For works whose
# harmonized LASLA source has LOST its per-token CitationHierarchy (big citation-
# free multi-book works: OvMETAM, PliNH), we rebuild it from the Tesserae ref of
# the token each LASLA token aligns to, mirroring the format used on normal-path
# works (e.g. HorCarm: Liber_1,Carmen_1,Versus_2). The part number is the book.
CIT_NUMS = re.compile(r"(\d+)")


def cit_numbers(cit):
    """Numeric fields of a Tesserae citation tag, in order.

    `<ov. met. 7.12>`   -> [7, 12]      (Liber, Versus)
    `<plin. nat. 2.34>` -> [2, 34]      (Liber, Chapter)
    `<cic. ver. 2.4.1>` -> [2, 4, 1]    (Actio, Liber, Chapter)
    """
    body = cit.split(" ", 2)[-1] if " " in cit else cit
    return [int(n) for n in CIT_NUMS.findall(body)]


def citation_hierarchy(cit, verse):
    """Build a CitationHierarchy MISC value from a Tesserae citation, or None.

    verse -> Liber_<book>,Versus_<line>; prose -> Liber_<book>,Chapter_<n>.
    The book is the FIRST citation number for these single-author multi-book
    works (Met / Pliny NH: `<auth wk B.N>`). Returns None if unparseable.
    """
    nums = cit_numbers(cit)
    if not nums:
        return None
    if verse:
        if len(nums) >= 2:
            return "CitationHierarchy=Liber_%d,Versus_%d" % (nums[0], nums[1])
        return "CitationHierarchy=Liber_%d" % nums[0]
    # prose
    if len(nums) >= 2:
        return "CitationHierarchy=Liber_%d,Chapter_%d" % (nums[0], nums[1])
    return "CitationHierarchy=Liber_%d" % nums[0]


def read_tess_buckets(reader, fileids):
    """(flat tokens in doc order, dict first_int->tokens)."""
    flat, buckets = [], defaultdict(list)
    for fid in fileids:
        for cit, txt in reader.texts_by_line(fileids=[fid]):
            toks = tess_tokenize(txt)
            for t in toks:
                t["cit"] = cit
            m = re.search(r"(\d+)", cit)
            b = int(m.group(1)) if m else 0
            flat.extend(toks)
            buckets[b].extend(toks)
    return flat, buckets


def read_tess_parts(reader, fileids):
    """Return [(fileid, [tess tokens])] in fileid (book/part) order.

    Multi-book works are split across `.part.N` fileids; we keep each part's
    token list separate so a LASLA region that covers only some books can be
    aligned against just the parts it actually contains (the harmonized stream
    has lost per-token Liber citations for some works, so first-int bucketing
    collapses to a single empty bucket -> 0% coverage; probing per part is the
    robust replacement).
    """
    def part_n(fid):
        m = re.search(r"\.part\.(\d+)", fid)
        return int(m.group(1)) if m else 0
    parts = []
    for fid in sorted(fileids, key=part_n):
        toks = []
        for cit, txt in reader.texts_by_line(fileids=[fid]):
            tt = tess_tokenize(txt)
            for t in tt:
                t["cit"] = cit
            toks.extend(tt)
        parts.append((fid, toks))
    return parts


def _probe_coverage(region_toks, part_toks):
    """Cheap one-shot: how many region tokens align against this single part."""
    probe = [{"form": t["form"]} for t in region_toks]
    align_section(probe, part_toks)
    return sum(1 for t in probe if t["align"] != "none")


def align_big_work(region_groups, parts):
    """Align each LASLA raw-file region against only the Tesserae parts it covers.

    `region_groups`: list of token-lists, one per LASLA raw source file (a
    contiguous run of the work, e.g. one or several consecutive books).
    `parts`: [(fileid, [tess toks]), ...] in book order.

    For each region, probe every part; keep the parts with substantial coverage
    (a book the region genuinely contains aligns ~100% of that part; a book it
    does not touch aligns <~10%). Concatenate the kept parts in book order and
    run the real aligner once. This keeps each difflib call small/well-anchored
    AND avoids inserting whole unmatched books as gap noise.
    """
    used = []
    for grp in region_groups:
        kept = []
        for fid, ptoks in parts:
            if not ptoks:
                continue
            cov = _probe_coverage(grp, ptoks)
            # a part the region actually spans matches most of that part's tokens
            if cov >= 0.5 * len(ptoks):
                kept.append((fid, ptoks))
        flat = [t for _, pt in kept for t in pt]
        align_section(grp, flat)
        used.append([fid for fid, _ in kept])
    return used


# ---- CitationHierarchy reconstruction on aligned tokens (CHANGE 3) -----------
# Verse works (Liber+Versus). Everything else reconstructs as Liber+Chapter.
# Only the citation-free big-work-path works actually need this (OvMETAM verse,
# PliNH prose); works that already carry CitationHierarchy keep theirs untouched.
VERSE_PREFIXES = {"OvMETAM"}


def reconstruct_citations(toks, verse):
    """Stamp CitationHierarchy into token MISC where the source LASLA lacks it.

    Derives the hierarchy from each token's matched Tesserae citation ref
    (`tess_cit`, set during alignment). Tokens with no Tesserae match (variant/
    unaligned spots) carry the nearest PRECEDING ref. Never overwrites an
    existing CitationHierarchy (works that have it keep theirs).
    """
    n_added = 0
    last_ch = None
    for t in toks:
        cit = t.get("tess_cit")
        if cit:
            ch = citation_hierarchy(cit, verse)
            if ch:
                last_ch = ch
        # existing CH on the source token -> leave it; just track for carry-over
        misc = t.get("misc") or ""
        if "CitationHierarchy=" in misc:
            m = re.search(r"CitationHierarchy=[^|]+", misc)
            if m:
                last_ch = m.group(0)
            continue
        if last_ch is None:
            continue  # before any ref is known: leave bare
        # inject reconstructed CH as the FIRST MISC field (mirrors normal path)
        t["misc"] = last_ch if misc in ("", "_") else last_ch + "|" + misc
        n_added += 1
    return n_added


# ---- per-source-sentence resolution gate + run-based emit (CHANGE 1) ---------
RETAINED_MISC = "LaslaModStatus=retained_v4review"


def classify_sentences(orig_sents):
    """Split a work's ordered sentences into (status, sent_id, [tok]) records.

    A source sentence is RESOLVABLE iff every aligned opcode touching its tokens
    is `equal` or an equal-length `replace` (one-for-one substitution). After
    align_section, that is exactly: no token left `align == none` (delete /
    unequal-replace / pure-insert leave `none`; pure-insert touches no LASLA
    token so never marks a sentence). UNRESOLVABLE = at least one `none` token.
    Returns ordered list of dicts and a list of review records for the manifest.
    """
    records, review = [], []
    for _key, sid, grp in orig_sents:
        none_toks = [t for t in grp if t.get("align") == "none"]
        if none_toks:
            n_none = len(none_toks)
            detail = "lasla sent has %d tok, %d unaligned (indel)" % (len(grp), n_none)
            records.append({"status": "retained", "sid": sid, "grp": grp})
            review.append({"sent_id": sid, "reason": "indel", "detail": detail})
        else:
            records.append({"status": "resolved", "sid": sid, "grp": grp})
    return records, review


def _verbatim_rows(grp):
    """Emit a retained sentence verbatim: gold rows + original synthetic '.'.

    No Tesserae punctuation, no re-segmentation. Tokens carry the retained
    marker so the sentence is unambiguously identifiable in output.
    """
    rid, rows, words = 0, [], []
    for t in grp:
        rid += 1
        misc = t.get("misc") or ""
        misc = "|".join([m for m in [misc if misc != "_" else ""] if m] + [RETAINED_MISC])
        rows.append("\t".join([str(rid), t["form"], t["lemma"], t["upos"],
                               t["xpos"], t["feats"] or "_", "_", "_", "_", misc]))
        words.append(t["form"])
    # Re-add the synthetic terminal '.' as a boundary signal — UNLESS the last
    # gold form already ends in terminal punctuation (Roman numerals like
    # "LXXII." or abbreviations like "leg." / "s."), where another '.' doubles it.
    if not (grp and (grp[-1].get("form") or "").endswith((".", "!", "?"))):
        rid += 1
        rows.append("\t".join([str(rid), ".", ".", "PUNCT", "punc", "_", "_", "_", "_",
                               RETAINED_MISC]))
        words.append(".")
    return rows, words


def emit_with_gate(records, nlp, prefix, senter_version):
    """Emit a work as ordered resolvable RUNS + verbatim retained sentences.

    Each maximal contiguous run of resolvable sentences goes through the
    punct-projection + senter re-segmentation path (splits/merges allowed only
    WITHIN a run). Retained sentences are emitted verbatim in place, never merged
    with neighbors. Overall sentence order is preserved.
    """
    lines, n_sents = [], 0
    new_to_orig = []

    def emit_sent(rows, orig_ids):
        nonlocal n_sents
        n_sents += 1
        # rebuild `# text` from the rows' own SpaceAfter=No flags so it always
        # agrees with the token stream below it (faithful for resolved rows;
        # all-spaced for verbatim retained rows, which carry no SpaceAfter=No).
        text = "".join(c[1] + ("" if "SpaceAfter=No" in c[9] else " ")
                       for c in (r.split("\t") for r in rows)).rstrip()
        lines.append(f"# sent_id = {prefix}-mod-{n_sents}")
        lines.append(f"# text = {text}")
        lines.append(f"# source_lasla_sent_ids = {' '.join(orig_ids)}")
        lines.append(f"# senter_version = {senter_version}")
        lines.extend(rows)
        lines.append("")

    def flush_run(run_toks):
        if not run_toks:
            return
        sub, _n, sub_to_orig = emit_and_segment(run_toks, nlp, prefix, senter_version)
        # re-number + re-id the segmented block into our running stream
        blocks = sub.strip("\n").split("\n\n")
        for blk, origs in zip(blocks, sub_to_orig):
            rows = [l for l in blk.split("\n") if l and not l.startswith("#")]
            emit_sent(rows, origs)
            new_to_orig.append(origs)

    run = []
    for rec in records:
        if rec["status"] == "resolved":
            run.extend(rec["grp"])
        else:  # retained -> close current run, emit verbatim
            flush_run(run); run = []
            rows, _words = _verbatim_rows(rec["grp"])
            emit_sent(rows, [rec["sid"]])
            new_to_orig.append([rec["sid"]])
    flush_run(run)
    return "\n".join(lines) + "\n", n_sents, new_to_orig


# ---- main --------------------------------------------------------------------
def main():
    # Optional verification filter: `--only PRE1,PRE2` (or env LASLA_ONLY) limits
    # the run to those prefixes and writes a separate REPORT.only.json so a
    # full REPORT.json is never clobbered during spot-checks.
    only = None
    argv = sys.argv[1:]
    if "--only" in argv:
        only = set(argv[argv.index("--only") + 1].split(","))
    elif __import__("os").environ.get("LASLA_ONLY"):
        only = set(__import__("os").environ["LASLA_ONLY"].split(","))

    print("[load] senter + Tesserae index...", flush=True)
    nlp = spacy.load("la_core_web_lg", disable=SENTER_DISABLE)
    nlp.max_length = 12_000_000
    senter_version = "%s-%s" % (nlp.meta["name"], nlp.meta["version"])
    reader = TesseraeReader()
    tindex = tess_index(reader)
    rawreg = raw_registry()

    print("[read] harmonized la_lasla (all splits)...", flush=True)
    works = read_all_works()
    print(f"       {len(works)} works in la_lasla; {len(rawreg)} raw prefixes; "
          f"{len(tindex)} tesserae authors", flush=True)
    if only:
        print(f"[filter] --only {sorted(only)}", flush=True)

    report = {}
    v4_review = {}   # CHANGE 1: per-work list of retained (indel) sentences
    done = 0
    for prefix in sorted(works):
        if only and prefix not in only:
            continue
        entry = {"sentences": len(works[prefix])}
        try:
            if prefix not in rawreg:
                entry["status"] = "skip_no_raw_meta"
                report[prefix] = entry
                continue
            author, title = rawreg[prefix]
            entry.update(author=author, title=title)
            fids, minfo = map_work(prefix, author, title, tindex)
            entry["mapping"] = minfo
            if not fids:
                entry["status"] = "unmapped"
                report[prefix] = entry
                print(f"  [skip] {prefix:10s} unmapped ({minfo.get('reason')})", flush=True)
                continue

            toks = [t for _, _, grp in works[prefix] for t in grp]
            orig_sents = works[prefix]
            parts = read_tess_parts(reader, fids)
            tess_total = sum(len(pt) for _, pt in parts)
            if not tess_total:
                entry["status"] = "no_tess_tokens"
                report[prefix] = entry
                continue

            # Use the region-probe aligner whenever the Tesserae text is split
            # across multiple parts AND is substantially larger than the LASLA
            # stream (i.e. LASLA covers only some books): align each raw-file
            # region against just the parts it spans. This fixes both the big
            # multi-book 0%-coverage works (citation-free MISC -> collapsed
            # buckets) and small partial-coverage works (e.g. Verrines Actio
            # Prima = 1 of 6 parts) without a 5k x 100k whole-work difflib.
            multipart = len(parts) > 1
            partial = tess_total > 1.5 * len(toks)
            if multipart and (len(toks) > BIG_WORK_TOKENS or partial):
                # Region = all tokens of one LASLA raw source file (sent_id before
                # the first '-'). NOTE: when MISC carries no Liber citation the
                # whole-work token order is scrambled across books (read_all_works
                # sorts by sent_id tail only), so books interleave; we therefore
                # group by raw-file id into buckets (preserving each bucket's
                # internal order) rather than by contiguous runs.
                buckets_by_file = {}
                for t in toks:
                    buckets_by_file.setdefault(t["sent_id"].split("-")[0], []).append(t)
                region_groups = list(buckets_by_file.values())
                used = align_big_work(region_groups, parts)
                entry["tess_parts_used"] = sorted(
                    {fid.split("/")[-1] for fids_r in used for fid in fids_r})
            else:
                # Single-part work, or LASLA covers the whole multi-part work:
                # one global difflib pass over the concatenated parts.
                flat = [t for _, pt in parts for t in pt]
                align_section(toks, flat)

            # CHANGE 3: rebuild CitationHierarchy from the aligned Tesserae refs
            # for citation-free works (per-token; never overwrites existing CH).
            n_cit_added = reconstruct_citations(toks, prefix in VERSE_PREFIXES)

            # CHANGE 1: per-source-sentence resolution gate. Resolvable sentences
            # are processed (punct projection + senter); unresolvable (indel)
            # sentences are retained verbatim and logged for v4 review.
            records, review = classify_sentences(orig_sents)
            n_retained = sum(1 for r in records if r["status"] == "retained")
            conllu, n_sents, new_to_orig = emit_with_gate(
                records, nlp, prefix, senter_version)
            if review:
                v4_review[prefix] = review

            # invariant covers only PROCESSED (resolvable) tokens: retained
            # sentences are copied verbatim and never get inserted punctuation.
            proc_toks = [t for r in records if r["status"] == "resolved" for t in r["grp"]]
            restored, _ = build_restored(proc_toks)
            rmp = "".join(ch for ch in restored if ch not in EMIT_PUNCT and not ch.isspace())
            inv_ok = norm(rmp) == norm("".join(t["form"] for t in proc_toks))

            (OUT / f"{prefix}.conllu").write_text(conllu, encoding="utf-8")
            entry["retained_v4review"] = n_retained
            entry["citation_hierarchy_added"] = n_cit_added
            n_exact = sum(t["align"] == "exact" for t in toks)
            n_variant = sum(t["align"] == "variant" for t in toks)
            n_none = sum(t["align"] == "none" for t in toks)
            bstats = boundary_stats(orig_sents, new_to_orig)
            pct = round(100 * (n_exact + n_variant) / max(1, len(toks)), 2)
            entry.update(status="ok", tokens=len(toks), tess_tokens=tess_total,
                         variant=n_variant,
                         pct_aligned=pct, none=n_none, max_none_run=longest_none_run(toks),
                         punct_marks=sum(len(split_marks(t["lead"])) + len(split_marks(t["trail"])) for t in toks),
                         invariant_ok=bool(inv_ok), orig_units=bstats["orig_units"],
                         new_sents=bstats["new_sents"], split_units=bstats["split_units"],
                         merge_sents=bstats["merge_sents"])
            # flags for adjudication
            flags = []
            if not inv_ok:
                flags.append("INVARIANT_FAIL")
            if pct < 85:
                flags.append("LOW_COVERAGE")
            if entry["max_none_run"] >= 40:
                flags.append("LARGE_GAP")
            if minfo.get("ratio", 1) < 0.75:
                flags.append("WEAK_MAPPING")
            entry["flags"] = flags
            report[prefix] = entry
            done += 1
            tag = (" ! " + ",".join(flags)) if flags else ""
            ret = f" retained={n_retained}" if n_retained else ""
            print(f"  [ok]   {prefix:10s} {author[:10]:10s} tok={len(toks):6d} "
                  f"aln={pct:5.1f}% sents {bstats['orig_units']}->{bstats['new_sents']} "
                  f"inv={'OK' if inv_ok else 'FAIL'}{ret}{tag}", flush=True)
        except Exception:
            entry["status"] = "error"
            entry["error"] = traceback.format_exc()
            report[prefix] = entry
            print(f"  [ERR]  {prefix}: {traceback.format_exc().splitlines()[-1]}", flush=True)

    report_name = "REPORT.only.json" if only else "REPORT.json"
    (OUT / report_name).write_text(json.dumps(report, indent=2), encoding="utf-8")

    # ---- v4 review manifest (retained / unresolvable indel sentences) --------
    per_work_counts = {p: len(v) for p, v in v4_review.items()}
    total_retained = sum(per_work_counts.values())
    total_sentences = sum(e.get("sentences", 0) for e in report.values()
                          if e.get("status") == "ok")
    manifest = dict(v4_review)
    manifest["_summary"] = {
        "total_retained": total_retained,
        "total_sentences": total_sentences,
        "per_work_counts": per_work_counts,
    }
    v4_name = "v4_review_sentences.only.json" if only else "v4_review_sentences.json"
    (OUT / v4_name).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[v4-review] retained={total_retained} sentences across "
          f"{len(per_work_counts)} works -> {OUT/v4_name}", flush=True)

    # ---- summary ----
    ok = [p for p, e in report.items() if e.get("status") == "ok"]
    unmapped = [p for p, e in report.items() if e.get("status") == "unmapped"]
    other = [p for p, e in report.items() if e.get("status") not in ("ok", "unmapped")]
    flagged = [p for p in ok if report[p].get("flags")]
    inv_fail = [p for p in ok if not report[p].get("invariant_ok")]
    tot_tok = sum(report[p].get("tokens", 0) for p in ok)
    print("\n" + "=" * 64)
    print(f"DONE. processed={len(ok)} works ({tot_tok} tokens) | "
          f"unmapped={len(unmapped)} | other/err={len(other)}")
    print(f"invariant_fail={len(inv_fail)} flagged={len(flagged)}")
    if inv_fail:
        print("  INVARIANT FAILURES:", inv_fail)
    if flagged:
        print("  FLAGGED:", {p: report[p]["flags"] for p in flagged})
    if unmapped:
        print("  UNMAPPED:", unmapped)
    if other:
        print("  OTHER:", {p: report[p]["status"] for p in other})
    print(f"report -> {OUT/report_name}")
    print("=" * 64)


if __name__ == "__main__":
    main()
