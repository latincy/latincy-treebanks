#!/usr/bin/env python3
"""Deep XPOS audit for LASLA pipeline.

Checks:
  A. CATTEX information loss: what does CATTEX encode that we throw away?
  B. Verb subcategory coverage: deponent/semideponent/impersonal accuracy
  C. Preposition resolution: dual-case resolution rate
  D. DET/PRON boundary: I/J/L/H CATTEX -> DET vs PRON decisions
  E. AUX XPOS: Z-codes get UPOS=AUX but xpos="verb" — is that right?
  F. Edge cases: any output XPOS values that look unexpected
"""

import sys
from pathlib import Path
from collections import Counter, defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parent))

from restructure.conllup import (
    parse_conllup_file, repair_broken_mwts, validate_token_ids,
    add_end_punctuation, CIRCSE_OVERLAP_FILES,
)
from treebanks.lasla import _standardize_sentence


def audit_xpos(input_dir: Path, n_files: int = 15, n_sents: int = 200):
    conllup_files = sorted(input_dir.glob("*.conllup"))
    conllup_files = [f for f in conllup_files if f.name not in CIRCSE_OVERLAP_FILES]

    step = max(1, len(conllup_files) // n_files)
    sample = [conllup_files[i * step] for i in range(min(n_files, len(conllup_files)))]

    # --- Collectors ---
    # A: CATTEX semantics
    cattex_detail = defaultdict(list)  # cattex -> [(form, lemma, upos, out_xpos)]

    # B: Verb subcategories
    verb_sub = Counter()  # out_xpos for VERB/AUX tokens
    verb_lemmas_no_sub = Counter()  # VERB lemmas that stayed plain "verb"
    aux_tokens = []  # (form, lemma, cattex, out_xpos)

    # C: Prepositions
    prep_resolution = Counter()  # out_xpos for ADP tokens
    prep_unresolved = []  # (form, lemma, cattex, context)
    prep_dual_case = Counter()  # for in/sub/etc specifically

    # D: DET/PRON boundary
    det_pron_by_cattex = defaultdict(lambda: Counter())  # cattex -> {out_upos: count}
    det_pron_samples = defaultdict(list)

    # E: Edge cases
    unexpected_xpos = []

    total = 0

    for filepath in sample:
        sentences = parse_conllup_file(filepath)
        repair_broken_mwts(sentences)
        validate_token_ids(sentences)
        sentences = sentences[:n_sents]

        for sentence in sentences:
            # Snapshot raw
            raw_data = []
            for t in sentence["tokens"]:
                if t.get("_is_mwt"):
                    continue
                raw_data.append({
                    "form": t.get("form", ""),
                    "lemma": t.get("lemma", ""),
                    "upos": t.get("upos", ""),
                    "xpos": t.get("xpos", ""),
                    "feats": dict(t["feats"]) if t.get("feats") else {},
                })

            _standardize_sentence(sentence)
            add_end_punctuation(sentence)

            out_tokens = [t for t in sentence["tokens"] if not t.get("_is_mwt")]

            for i, token in enumerate(out_tokens):
                total += 1
                out_xpos = token.get("xpos", "_")
                out_upos = token.get("upos", "_")
                out_lemma = token.get("lemma", "")
                out_form = token.get("form", "")

                if i >= len(raw_data):
                    continue  # added punct
                raw = raw_data[i]
                cattex = raw["xpos"]

                # A: Collect CATTEX detail (limit samples)
                if len(cattex_detail[cattex]) < 5:
                    cattex_detail[cattex].append(
                        (raw["form"], raw["lemma"], raw["upos"], out_xpos, out_upos)
                    )

                # B: Verb subcategories
                if out_upos in ("VERB", "AUX"):
                    verb_sub[out_xpos] += 1
                    if out_upos == "VERB" and out_xpos == "verb":
                        verb_lemmas_no_sub[out_lemma] += 1
                    if out_upos == "AUX":
                        if len(aux_tokens) < 15:
                            aux_tokens.append((out_form, out_lemma, cattex, out_xpos))

                # C: Prepositions
                if raw["upos"] == "ADP":
                    prep_resolution[out_xpos] += 1
                    if out_xpos == "preposition":
                        if len(prep_unresolved) < 15:
                            # Get context: next 3 forms
                            ctx_forms = [out_tokens[j].get("form", "?")
                                        for j in range(i+1, min(i+4, len(out_tokens)))]
                            prep_unresolved.append(
                                (out_form, out_lemma, cattex, " ".join(ctx_forms))
                            )
                    if out_lemma in ("in", "sub", "subter", "super", "clam"):
                        prep_dual_case[out_xpos] += 1

                # D: DET/PRON boundary
                if raw["upos"] in ("DET", "PRON") or cattex in ("I", "J", "K", "L", "H", "F", "E", "G"):
                    det_pron_by_cattex[cattex][out_upos] += 1
                    if len(det_pron_samples[cattex]) < 3:
                        det_pron_samples[cattex].append(
                            f"{out_form}/{out_lemma} {raw['upos']}->{out_upos}/{out_xpos}"
                        )

    print(f"\n{'='*70}")
    print(f"LASLA XPOS Deep Audit")
    print(f"{'='*70}")
    print(f"Sample: {len(sample)} files, {total} tokens")

    # --- A: CATTEX codes ---
    print(f"\n{'='*70}")
    print("A. CATTEX CODE SEMANTICS")
    print(f"{'='*70}")
    print("\nCATTEX encodes LASLA-specific subcategories that are DISCARDED:")
    print("  A1-A7: Noun declension class (1st-7th)")
    print("  B1-B6: Verb conjugation class")
    print("  Y1-Y6: Verb special forms (participles, gerunds, supines)")
    print("  Z1-Z6: Auxiliary verb forms")
    print("  C1-C6: Adjective declension")
    print("  D1-D6: Numeral/determiners")
    print("  E-L:   Pronoun subcategories (personal, possessive, reflexive,")
    print("         demonstrative, relative, interrogative, indefinite)")
    print()
    print("Samples per CATTEX code -> output XPOS:")
    for cattex in sorted(cattex_detail.keys()):
        samples = cattex_detail[cattex]
        print(f"\n  {cattex}:")
        for form, lemma, raw_upos, out_xpos, out_upos in samples[:3]:
            print(f"    {form}/{lemma} {raw_upos} -> {out_upos}/{out_xpos}")

    # --- B: Verb subcategories ---
    print(f"\n{'='*70}")
    print("B. VERB SUBCATEGORY COVERAGE")
    print(f"{'='*70}")
    print("\n  Output XPOS for VERB/AUX tokens:")
    for xpos, n in verb_sub.most_common():
        print(f"    {xpos:25s} {n:5d}")

    print(f"\n  Top 20 VERB lemmas that stayed plain 'verb' (no subcategory):")
    for lemma, n in verb_lemmas_no_sub.most_common(20):
        print(f"    {lemma:20s} {n:4d}")

    print(f"\n  AUX token samples (CATTEX Z-codes -> output):")
    for form, lemma, cattex, out_xpos in aux_tokens:
        print(f"    {form:15s} lemma={lemma:10s} CATTEX={cattex:4s} -> {out_xpos}")

    # --- C: Prepositions ---
    print(f"\n{'='*70}")
    print("C. PREPOSITION RESOLUTION")
    print(f"{'='*70}")
    print("\n  Overall ADP XPOS distribution:")
    for xpos, n in prep_resolution.most_common():
        pct = n / sum(prep_resolution.values()) * 100
        print(f"    {xpos:30s} {n:5d} ({pct:5.1f}%)")

    print(f"\n  Dual-case prepositions (in/sub/etc.) resolution:")
    for xpos, n in prep_dual_case.most_common():
        pct = n / sum(prep_dual_case.values()) * 100
        print(f"    {xpos:30s} {n:5d} ({pct:5.1f}%)")

    if prep_unresolved:
        print(f"\n  Unresolved prepositions (stayed 'preposition'):")
        for form, lemma, cattex, ctx in prep_unresolved:
            print(f"    {form} (lemma={lemma}, CATTEX={cattex}) -> '{ctx}'")

    # --- D: DET/PRON boundary ---
    print(f"\n{'='*70}")
    print("D. DET/PRON BOUNDARY BY CATTEX CODE")
    print(f"{'='*70}")
    cattex_labels = {
        "E": "Personal pronoun",
        "F": "Possessive pronoun",
        "G": "Reflexive pronoun",
        "H": "Reflexive possessive",
        "I": "Demonstrative",
        "J": "Relative",
        "K": "Interrogative",
        "L": "Indefinite",
    }
    for cattex in ["E", "F", "G", "H", "I", "J", "K", "L"]:
        if cattex not in det_pron_by_cattex:
            continue
        dist = det_pron_by_cattex[cattex]
        label = cattex_labels.get(cattex, "?")
        total_cat = sum(dist.values())
        dist_str = ", ".join(f"{u}({n})" for u, n in dist.most_common())
        print(f"\n  {cattex} ({label}): {total_cat} tokens -> {dist_str}")
        for s in det_pron_samples[cattex][:3]:
            print(f"    {s}")

    print(f"\n{'='*70}")
    print("END")
    print(f"{'='*70}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=Path("assets/raw/LASLA"))
    parser.add_argument("--n-files", type=int, default=15)
    parser.add_argument("--n-sents", type=int, default=200)
    args = parser.parse_args()
    audit_xpos(args.input_dir, args.n_files, args.n_sents)
