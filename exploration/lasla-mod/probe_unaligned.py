"""Diagnostic probe: characterize the UNALIGNED (align=='none') LASLA tokens in
the retained/indel sentences. Read-only; reuses the production aligner. No emit.

For each target work it re-runs the exact alignment branch from build_lasla_mod_all,
then for sentences carrying >=1 none-token it tabulates:
  - the none-token FORMS (what didn't align)
  - whether they are enclitics / elision / punctuation-fused / content words
  - adjacency: in the dominant "2 unaligned" case, are the two nones a contiguous
    host+clitic pair, or two scattered independent variants?
"""
import collections
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from build_lasla_mod_all import (  # noqa: E402
    BIG_WORK_TOKENS, VERSE_PREFIXES, align_big_work, align_section, map_work,
    raw_registry, read_all_works, read_tess_parts, reconstruct_citations,
    tess_index,
)
from latincyreaders import TesseraeReader  # noqa: E402

ENCLITICS = {"que", "qve", "ue", "ve", "ne", "ce", "st", "est", "cum", "met", "dum"}


def classify_form(f):
    g = f.lower().replace("v", "u").replace("j", "i")
    g = re.sub(r"[^a-z]", "", g)
    if not g:
        return "punct/empty"
    if g in ENCLITICS:
        return "enclitic"
    if len(g) <= 2:
        return "short(<=2ch)"
    return "content"


def align_work(prefix, works, rawreg, tindex, reader):
    author, title = rawreg[prefix]
    fids, _ = map_work(prefix, author, title, tindex)
    if not fids:
        return None
    toks = [t for _, _, grp in works[prefix] for t in grp]
    parts = read_tess_parts(reader, fids)
    tess_total = sum(len(pt) for _, pt in parts)
    if not tess_total:
        return None
    multipart = len(parts) > 1
    partial = tess_total > 1.5 * len(toks)
    if multipart and (len(toks) > BIG_WORK_TOKENS or partial):
        buckets = {}
        for t in toks:
            buckets.setdefault(t["sent_id"].split("-")[0], []).append(t)
        align_big_work(list(buckets.values()), parts)
    else:
        flat = [t for _, pt in parts for t in pt]
        align_section(toks, flat)
    reconstruct_citations(toks, prefix in VERSE_PREFIXES)
    return toks


def probe(prefix, works, rawreg, tindex, reader, n_examples=6):
    toks = align_work(prefix, works, rawreg, tindex, reader)
    if toks is None:
        print(f"  {prefix}: unmapped/no-tess")
        return
    cat = collections.Counter()
    forms = collections.Counter()
    adjacency = collections.Counter()   # for 2-none sentences
    examples = []
    for _, _, grp in works[prefix]:
        nones = [i for i, t in enumerate(grp) if t.get("align") == "none"]
        if not nones:
            continue
        for i in nones:
            c = classify_form(grp[i]["form"])
            cat[c] += 1
            forms[grp[i]["form"].lower()] += 1
        if len(nones) == 2:
            adjacency["contiguous(host+clitic?)" if nones[1] == nones[0] + 1
                      else "scattered(2 variants)"] += 1
        if len(examples) < n_examples and 1 <= len(nones) <= 2:
            ctx = " ".join(
                (f"[[{t['form']}]]" if j in nones else t["form"])
                for j, t in enumerate(grp))
            examples.append(ctx[:200])
    tot = sum(cat.values())
    print(f"\n### {prefix}  (none-tokens={tot})")
    for c, n in cat.most_common():
        print(f"    {n:5d} ({100*n/tot:4.1f}%)  {c}")
    if adjacency:
        at = sum(adjacency.values())
        print(f"    -- of {at} two-none sentences:")
        for a, n in adjacency.most_common():
            print(f"         {n:5d} ({100*n/at:4.1f}%)  {a}")
    print(f"    top none-forms: " +
          ", ".join(f"{f}×{n}" for f, n in forms.most_common(12)))
    print("    examples (unaligned marked [[ ]]):")
    for ex in examples:
        print(f"       · {ex}")


def main():
    targets = sys.argv[1:] or [
        "LucrDRN", "CaesBG", "Cic2Ver", "PlBacch",  # high small-indel
        "PlAmphi", "Propert",                        # high fully-unaligned
    ]
    print("[load] Tesserae index + harmonized LASLA...")
    reader = TesseraeReader()
    tindex = tess_index(reader)
    rawreg = raw_registry()
    works = read_all_works()
    for p in targets:
        if p not in works:
            print(f"  {p}: not in works")
            continue
        probe(p, works, rawreg, tindex, reader)


if __name__ == "__main__":
    main()
