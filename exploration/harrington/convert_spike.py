#!/usr/bin/env python3
"""
THROWAWAY SPIKE — Harrington/AGLDT treebank XML -> UD CoNLL-U.

Purpose: prove convertibility of the `format="harrington"` Perseus dependency
data into our UD-centric pipeline, and SURFACE the hard cases. This is NOT
production code: coordination handling is simplified, the deprel map is partial,
and unmapped relations fall through to `dep`. Eyeball the output, count the
fall-throughs, decide whether a real converter is worth building.

Run: python convert_spike.py data/res_gestae.harrington.tb.xml > out/res_gestae.conllu
"""
import sys
import xml.etree.ElementTree as ET
from collections import Counter

# --- Perseus 9-char postag -> UPOS ------------------------------------------
POS2UPOS = {
    "n": "NOUN", "v": "VERB", "a": "ADJ", "d": "ADV", "c": "CCONJ",
    "r": "ADP", "p": "PRON", "m": "NUM", "i": "INTJ", "e": "INTJ",
    "u": "PUNCT", "-": "X", "": "X",
}
# coordinating lemmas -> CCONJ, everything else tagged 'c' -> SCONJ
CCONJ_LEMMAS = {"et", "-que", "que", "atque", "ac", "aut", "vel", "-ve", "ve",
                "nec", "neque", "sed", "autem", "nam", "enim", "at"}

NUM = {"s": "Sing", "p": "Plur"}
TENSE = {"p": "Pres", "i": "Imp", "r": "Perf", "l": "Pqp", "t": "FutPerf", "f": "Fut"}
MOOD = {"i": "Ind", "s": "Sub", "m": "Imp"}            # finite moods only
VERBFORM = {"n": "Inf", "p": "Part", "d": "Ger", "g": "Gdv"}  # nonfinite
VOICE = {"a": "Act", "p": "Pass", "d": "Act"}          # deponent surface->Act
GENDER = {"m": "Masc", "f": "Fem", "n": "Neut"}
CASE = {"n": "Nom", "g": "Gen", "d": "Dat", "a": "Acc", "b": "Abl",
        "v": "Voc", "l": "Loc"}
DEGREE = {"c": "Cmp", "s": "Sup"}                      # positive omitted
PERSON = {"1": "1", "2": "2", "3": "3"}


def parse_postag(tag, lemma):
    """Return (upos, feats_dict). tag is the 9-char Perseus code."""
    t = (tag + "---------")[:9]
    p = t[0]
    upos = POS2UPOS.get(p, "X")
    if p == "c":
        upos = "CCONJ" if lemma.lower() in CCONJ_LEMMAS else "SCONJ"
    feats = {}
    if PERSON.get(t[1]):
        feats["Person"] = PERSON[t[1]]
    if NUM.get(t[2]):
        feats["Number"] = NUM[t[2]]
    if TENSE.get(t[3]):
        feats["Tense"] = TENSE[t[3]]
    m = t[4]
    if m in MOOD:
        feats["Mood"] = MOOD[m]
        feats["VerbForm"] = "Fin"
    elif m in VERBFORM:
        feats["VerbForm"] = VERBFORM[m]
    if VOICE.get(t[5]) and p == "v":
        feats["Voice"] = VOICE[t[5]]
    if GENDER.get(t[6]):
        feats["Gender"] = GENDER[t[6]]
    if CASE.get(t[7]):
        feats["Case"] = CASE[t[7]]
    if DEGREE.get(t[8]):
        feats["Degree"] = DEGREE[t[8]]
    return upos, feats


# --- Harrington relation -> UD deprel ---------------------------------------
# Map the BASE label (after stripping _CO / _AP / _AP projection suffixes).
# Many-to-one and mostly deterministic: the case-function detail is richer than
# UD needs, so we collapse it (and thereby document what UD discards).
REL2DEP = {
    "PRED": "root", "PRED_CO": "root",
    "N-SUBJ": "nsubj", "A-SUBJ": "nsubj:acc",   # acc subj of infinitive
    "A-DO": "obj", "NOM-DIRSTAT_OBJ": "ccomp", "NOM-INDSTAT_OBJ": "ccomp",
    "NOM-INDQUES_OBJ": "ccomp", "INF-COMP": "xcomp",
    "D-IO": "iobj", "D-INTER": "obl:arg", "D-REFER": "obl", "D-INTRANS": "obl",
    # genitive functions -> nmod (UD collapses POSS/PART/OBJEC/DESC)
    "G-POSS": "nmod", "G-PART": "nmod", "G-OBJEC": "nmod", "G-DESC": "nmod",
    "G-CHARG": "nmod", "G-INDEFV": "nmod",
    # ablative functions -> obl (UD collapses LOCAT/MEANS/MANN/CAUSE/...)
    "AB-LOCAT": "obl", "AB-MEANS": "obl", "AB-MANN": "obl", "AB-CAUSE": "obl",
    "AB-ACCOMP": "obl", "AB-ORIENT": "obl", "AB-COMPAR": "obl",
    "AB-ABSOL": "advcl",                       # ablative absolute -> clause
    # accusative adverbial functions
    "A-ORIENT": "obl", "A-EXTENT": "obl", "A-ADVERB": "advmod", "A-PRED": "xcomp",
    "ATR": "amod",                             # refined by child UPOS below
    "ADV": "advmod", "ADV-COMPAR": "advmod", "ADV-TEMPOR": "advmod",
    "N-PRED": "nsubj", "A-PRED2": "xcomp",
    "V-VOC": "vocative",
    "APOS": "appos",
    "AuxP": "case", "AuxC": "mark", "AuxX": "punct", "AuxK": "punct",
    "AuxG": "punct", "AuxV": "aux", "AuxY": "advmod", "AuxZ": "advmod",
    "COORD": "cc",
    "ExD": "orphan",
}


def strip_suffix(rel):
    """Return (base, suffix) where suffix in {'', 'CO', 'AP', ...}."""
    for suf in ("_CO", "_AP", "_PA", "_ELL"):
        if rel.endswith(suf):
            return rel[: -len(suf)], suf[1:]
    return rel, ""


def main(path):
    tree = ET.parse(path)
    root = tree.getroot()
    sents = root.findall(".//sentence")
    print(f"# source = {path}")
    print(f"# converter = convert_spike.py (THROWAWAY)")
    fallthrough = Counter()
    n_words = 0
    for sent in sents:
        sid = sent.get("id")
        words = sent.findall("word")
        # index by original id
        wmap = {w.get("id"): w for w in words}
        ids = [w.get("id") for w in words]
        text = " ".join(w.get("form", "") for w in words)
        print(f"# sent_id = res_gestae-{sid}")
        print(f"# text = {text}")
        for w in words:
            n_words += 1
            wid = w.get("id")
            form = w.get("form", "_")
            lemma = w.get("lemma", "_")
            # strip Perseus homonym digit (gero1 -> gero, populus1 -> populus)
            lem = lemma.rstrip("0123456789") or lemma
            postag = w.get("postag", "")
            rel = w.get("relation", "")
            head = w.get("head", "0")
            upos, feats = parse_postag(postag, lem)
            base, suf = strip_suffix(rel)

            # deprel resolution
            if head == "0" or base in ("PRED",):
                dep = "root"
                head = "0"
            elif suf == "CO":
                dep = "conj"          # conjunct member -> conj (simplified)
            elif suf == "AP":
                dep = "appos"
            else:
                dep = REL2DEP.get(base)
                if dep is None:
                    dep = "dep"
                    fallthrough[base] += 1
            # ATR refinement: adjective attribute -> amod, nominal -> nmod
            if base == "ATR" and upos in ("NOUN", "PROPN", "PRON"):
                dep = "nmod"

            featstr = "|".join(f"{k}={feats[k]}" for k in sorted(feats)) or "_"
            print(f"{wid}\t{form}\t{lem}\t{upos}\t_\t{featstr}\t{head}\t{dep}\t_\t_")
        print()
    # spike diagnostics to stderr
    print(f"\n[spike] sentences={len(sents)} words={n_words}", file=sys.stderr)
    print(f"[spike] unmapped relation bases -> 'dep': "
          f"{dict(fallthrough.most_common())}", file=sys.stderr)
    print(f"[spike] total fall-through tokens="
          f"{sum(fallthrough.values())}", file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1])
