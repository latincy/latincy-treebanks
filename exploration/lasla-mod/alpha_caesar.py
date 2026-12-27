"""ALPHA / feasibility spike (throwaway): LASLA-Mod punctuation restoration.

Aligns LASLA's punctuation-free, gold-morph token stream to the Tesserae
*punctuated* parallel text, projects Tesserae punctuation onto LASLA tokens,
and re-runs sentence segmentation. Proof-of-concept on the first 3 LASLA
sentence-units of Caesar, Bellum Gallicum 1.

Not production code. Demonstrates the core mechanic only.
"""
import re
import sys
from difflib import SequenceMatcher

LASLA = "assets/raw/LASLA/Caesar_BellumGallicum_CaesBG1.conllup"

# Tesserae caesar.de_bello_gallico.tess, lines 1.1.1 + 1.1.2 (verbatim, punctuated).
TESS = (
    "Gallia est omnis divisa in partes tres, quarum unam incolunt Belgae, "
    "aliam Aquitani, tertiam qui ipsorum lingua Celtae, nostra Galli appellantur. "
    "Hi omnes lingua, institutis, legibus inter se differunt. "
    "Gallos ab Aquitanis Garumna flumen, a Belgis Matrona et Sequana dividit."
)


def norm(t):
    """Orthographic normalization for matching only (v->u, j->i, casefold)."""
    t = t.lower().replace("v", "u").replace("j", "i")
    return re.sub(r"[^a-z]", "", t)


def read_lasla(path, n_sents=3):
    sents, cur, sid = [], [], None
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if line.startswith("# sent_id"):
            sid = line.split("=", 1)[1].strip()
        elif line and not line.startswith("#"):
            c = line.split("\t")
            if "-" in c[0]:
                continue  # skip MWT range lines (none in this passage)
            cur.append({"form": c[1], "lemma": c[2], "upos": c[3], "feats": c[5]})
        elif line == "" and cur:
            sents.append((sid, cur)); cur = []
            if len(sents) >= n_sents:
                break
    return sents


def tess_tokens(text):
    """Return [(word, trailing_punct), ...] splitting punctuation off each word."""
    out = []
    for raw in text.split():
        m = re.match(r"^([A-Za-z]+)([.,;:?!]*)$", raw)
        if m:
            out.append((m.group(1), m.group(2)))
        else:
            out.append((re.sub(r"[.,;:?!]", "", raw), "".join(re.findall(r"[.,;:?!]", raw))))
    return out


def main():
    lasla = read_lasla(LASLA)
    flat = [(si, ti, tok) for si, (sid, toks) in enumerate(lasla) for ti, tok in enumerate(toks)]
    l_forms = [norm(tok["form"]) for _, _, tok in flat]

    tess = tess_tokens(TESS)
    t_forms = [norm(w) for w, _ in tess]

    # token-level alignment on normalized forms
    sm = SequenceMatcher(a=l_forms, b=t_forms, autojunk=False)
    punct_after = {}      # lasla flat index -> punctuation string
    matched = replaced = dropped = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                punct_after[i1 + k] = tess[j1 + k][1]; matched += 1
        elif tag == "replace" and (i2 - i1) == (j2 - j1):
            # equal-length substitution (e.g. Garunna/Garumna) -> align positionally
            for k in range(i2 - i1):
                punct_after[i1 + k] = tess[j1 + k][1]; replaced += 1
        else:
            for k in range(i1, i2):
                punct_after[k] = ""; dropped += 1

    # ---- emit LASLA-Mod conllu (punctuation inserted, IDs renumbered) ----
    print("=" * 78)
    print("LASLA-Mod CoNLL-U  (first 3 sentence-units, punctuation restored)")
    print("=" * 78)
    fi = 0
    restored_running = []
    for si, (sid, toks) in enumerate(lasla):
        print(f"# sent_id = {sid}")
        rid = 0
        words = []
        rows = []
        for ti, tok in enumerate(toks):
            rid += 1
            rows.append(f"{rid}\t{tok['form']}\t{tok['lemma']}\t{tok['upos']}\t_\t{tok['feats'] or '_'}")
            words.append(tok["form"])
            p = punct_after.get(fi, "")
            if p:
                rid += 1
                rows.append(f"{rid}\t{p}\t{p}\tPUNCT\t_\t_")
                words[-1] = words[-1] + p
            fi += 1
        print("# text = " + " ".join(words))
        for r in rows:
            print(r)
        print()
        restored_running.append(" ".join(words))

    # ---- coverage report ----
    sys.stderr.write(
        f"[align] lasla_tok={len(flat)} matched={matched} fuzzy={replaced} "
        f"dropped={dropped} punct_projected={sum(1 for v in punct_after.values() if v)}\n"
    )

    # ---- re-segment the restored text and compare to LASLA's unit count ----
    running = " ".join(restored_running)
    try:
        import spacy
        nlp = spacy.blank("la")
        nlp.add_pipe("sentencizer")
        segs = [s.text for s in nlp(running).sents]
        sys.stderr.write(f"[senter] restored->#sents={len(segs)} (LASLA units={len(lasla)})\n")
        for s in segs:
            sys.stderr.write("   | " + s + "\n")
    except Exception as e:
        sys.stderr.write(f"[senter] spaCy unavailable: {e}\n")


if __name__ == "__main__":
    main()
