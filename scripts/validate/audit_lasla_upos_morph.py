"""Audit LASLA corpus for UPOS and morphological feature concerns.

Parses all LASLA .conllup files (excluding CIRCSE overlap), repairs MWTs,
validates IDs, then reports:
  1. UPOS distribution + unexpected tags
  2. Morph feature key inventory + unexpected features
  3. Multi-valued features (any feature with commas)
  4. Tokens with missing lemma or missing UPOS
  5. Case, Number, Tense, Mood, Person, VerbForm distributions
"""

from pathlib import Path
from collections import Counter, defaultdict

from restructure.conllup import (
    parse_conllup_file,
    repair_broken_mwts,
    validate_token_ids,
    CIRCSE_OVERLAP_FILES,
)

# UD v2 standard UPOS tags
EXPECTED_UPOS = {
    "ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "INTJ", "NOUN",
    "NUM", "PART", "PRON", "PROPN", "PUNCT", "SCONJ", "SYM", "VERB", "X",
}

# UD v2 standard feature keys (Latin-relevant subset)
EXPECTED_FEATURES = {
    "Abbr", "Aspect", "Case", "Compound", "Definite", "Degree",
    "Foreign", "Gender", "Mood", "NumType", "Number", "Person",
    "Polarity", "Poss", "PronType", "Reflex", "Tense", "Typo",
    "VerbForm", "Voice", "InflClass", "NumForm", "NameType",
    # LASLA-specific or extended
    "Form", "InflClass[nominal]",
}

INPUT_DIR = Path("assets/raw/LASLA")


def main():
    files = sorted(INPUT_DIR.glob("*.conllup"))
    files = [f for f in files if f.name not in CIRCSE_OVERLAP_FILES]
    print(f"Files: {len(files)} (excluded {len(CIRCSE_OVERLAP_FILES)} CIRCSE overlap)")

    # Counters
    upos_counts = Counter()
    feat_key_counts = Counter()
    feat_value_counts = defaultdict(Counter)  # feat_key -> value -> count
    multi_valued = Counter()  # feat_key -> count of comma-containing values
    multi_valued_examples = defaultdict(list)  # feat_key -> [(file, sent_id, form, value)]
    missing_lemma = 0
    missing_upos = 0
    missing_examples_lemma = []
    missing_examples_upos = []
    total_tokens = 0
    total_sentences = 0
    total_mwt_repairs = 0
    total_filtered = 0

    # Distributions for specific features
    detail_features = ["Case", "Number", "Tense", "Mood", "Person", "VerbForm"]
    detail_dist = {f: Counter() for f in detail_features}

    for filepath in files:
        sentences = parse_conllup_file(filepath)
        mwt_stats = repair_broken_mwts(sentences)
        val_stats = validate_token_ids(sentences)
        total_mwt_repairs += mwt_stats["total"]
        total_filtered += val_stats["filtered"]
        total_sentences += len(sentences)

        for sent in sentences:
            sent_id = sent.get("metadata", {}).get("sent_id", "?")
            for tok in sent["tokens"]:
                if tok.get("_is_mwt"):
                    continue
                total_tokens += 1

                # UPOS
                upos = tok.get("upos", "_") or "_"
                upos_counts[upos] += 1
                if upos == "_" or not upos:
                    missing_upos += 1
                    if len(missing_examples_upos) < 5:
                        missing_examples_upos.append(
                            (filepath.name, sent_id, tok.get("form", "?"))
                        )

                # Lemma
                lemma = tok.get("lemma", "_") or "_"
                if lemma == "_" or not lemma:
                    missing_lemma += 1
                    if len(missing_examples_lemma) < 5:
                        missing_examples_lemma.append(
                            (filepath.name, sent_id, tok.get("form", "?"))
                        )

                # Features
                feats = tok.get("feats")
                if feats and isinstance(feats, dict):
                    for key, value in feats.items():
                        feat_key_counts[key] += 1
                        feat_value_counts[key][value] += 1

                        # Check for multi-valued (comma-separated)
                        if "," in str(value):
                            multi_valued[key] += 1
                            if len(multi_valued_examples[key]) < 3:
                                multi_valued_examples[key].append(
                                    (filepath.name, sent_id, tok.get("form", "?"), value)
                                )

                        # Detail distributions
                        if key in detail_dist:
                            detail_dist[key][value] += 1

    # --- Report ---
    print(f"\nTotal tokens: {total_tokens:,}")
    print(f"Total sentences: {total_sentences:,}")
    print(f"MWT repairs: {total_mwt_repairs:,}")
    print(f"Filtered sentences: {total_filtered}")

    # 1. UPOS distribution
    print("\n" + "=" * 60)
    print("1. UPOS DISTRIBUTION")
    print("=" * 60)
    for tag, count in upos_counts.most_common():
        pct = 100 * count / total_tokens
        flag = "" if tag in EXPECTED_UPOS else " *** UNEXPECTED ***"
        print(f"  {tag:8s}  {count:>9,}  ({pct:5.2f}%){flag}")

    unexpected_upos = set(upos_counts.keys()) - EXPECTED_UPOS
    if unexpected_upos:
        print(f"\n  WARNING: Unexpected UPOS tags: {sorted(unexpected_upos)}")
    else:
        print(f"\n  All UPOS tags are standard UD v2.")

    # 2. Morph feature keys
    print("\n" + "=" * 60)
    print("2. MORPH FEATURE KEYS")
    print("=" * 60)
    for key, count in feat_key_counts.most_common():
        pct = 100 * count / total_tokens
        flag = "" if key in EXPECTED_FEATURES else " *** UNEXPECTED ***"
        print(f"  {key:25s}  {count:>9,}  ({pct:5.2f}%){flag}")

    unexpected_feats = set(feat_key_counts.keys()) - EXPECTED_FEATURES
    if unexpected_feats:
        print(f"\n  WARNING: Unexpected feature keys: {sorted(unexpected_feats)}")
    else:
        print(f"\n  All feature keys are expected.")

    # 3. Multi-valued features
    print("\n" + "=" * 60)
    print("3. MULTI-VALUED FEATURES (comma in value)")
    print("=" * 60)
    if multi_valued:
        for key, count in multi_valued.most_common():
            pct = 100 * count / feat_key_counts[key]
            print(f"  {key:25s}  {count:>7,} / {feat_key_counts[key]:>9,}  ({pct:5.2f}%)")
            for fname, sid, form, val in multi_valued_examples[key]:
                print(f"    ex: {fname}  sent={sid}  form={form}  {key}={val}")
    else:
        print("  None found.")

    # 4. Missing lemma / UPOS
    print("\n" + "=" * 60)
    print("4. MISSING VALUES")
    print("=" * 60)
    print(f"  Missing lemma: {missing_lemma:,} / {total_tokens:,}  ({100*missing_lemma/total_tokens:.3f}%)")
    for fname, sid, form in missing_examples_lemma:
        print(f"    ex: {fname}  sent={sid}  form={form}")
    print(f"  Missing UPOS:  {missing_upos:,} / {total_tokens:,}  ({100*missing_upos/total_tokens:.3f}%)")
    for fname, sid, form in missing_examples_upos:
        print(f"    ex: {fname}  sent={sid}  form={form}")

    # 5. Feature value distributions
    print("\n" + "=" * 60)
    print("5. FEATURE VALUE DISTRIBUTIONS")
    print("=" * 60)
    for feat in detail_features:
        dist = detail_dist[feat]
        total_with_feat = sum(dist.values())
        print(f"\n  {feat} ({total_with_feat:,} tokens)")
        for val, count in dist.most_common():
            pct = 100 * count / total_with_feat if total_with_feat else 0
            print(f"    {val:20s}  {count:>9,}  ({pct:5.2f}%)")


if __name__ == "__main__":
    main()
