#!/usr/bin/env python3
"""Show examples of irreducible multi-valued Gender tokens.

For each UPOS category, shows the token in sentence context with
the multi-valued Gender and surrounding tokens' Gender annotations.
"""

import json
import os
import sys
from pathlib import Path
from collections import Counter, defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parent))

from restructure.conllup import (
    parse_conllup_file, repair_broken_mwts, validate_token_ids,
    CIRCSE_OVERLAP_FILES,
)
from audit_lasla_gender_cascade import (
    build_kaikki_noun_lookup, build_lasla_lookups,
    resolve_lexical, resolve_h1,
)


def run(input_dir: Path, kaikki_path: Path, n_examples: int = 8):
    files = sorted(input_dir.glob("*.conllup"))
    files = [f for f in files if f.name not in CIRCSE_OVERLAP_FILES]

    kaikki = build_kaikki_noun_lookup(kaikki_path)
    lasla_l1, lasla_l2 = build_lasla_lookups(files)

    # Collect examples by UPOS
    examples = defaultdict(list)  # upos -> list of context strings
    lemma_counts = defaultdict(Counter)  # upos -> lemma counter

    max_per_upos = n_examples

    for fi, filepath in enumerate(files):
        if all(len(v) >= max_per_upos for v in examples.values()
               if examples) and len(examples) >= 5:
            break

        sentences = parse_conllup_file(filepath)
        repair_broken_mwts(sentences)
        validate_token_ids(sentences)

        for sentence in sentences:
            tokens = [t for t in sentence["tokens"] if not t.get("_is_mwt")]
            sent_id = sentence.get("metadata", {}).get("sent_id", "?")

            # First pass: resolve what we can (to identify residual)
            resolved = {}
            # Round 0: lexical + h1
            for i, t in enumerate(tokens):
                feats = t.get("feats") or {}
                gender = feats.get("Gender", "")
                if "," not in gender:
                    continue
                candidates = set(gender.split(","))
                upos = t.get("upos", "")

                g = ""
                if upos in ("NOUN", "PROPN"):
                    g = resolve_lexical(t, candidates, lasla_l1, lasla_l2, kaikki)
                if not g:
                    g = resolve_h1(tokens, i, resolved)
                if not g:
                    g = resolve_lexical(t, candidates, lasla_l1, lasla_l2, kaikki)
                if g:
                    resolved[i] = g

            # Round 1: cascade
            for i, t in enumerate(tokens):
                if i in resolved:
                    continue
                feats = t.get("feats") or {}
                gender = feats.get("Gender", "")
                if "," not in gender:
                    continue
                g = resolve_h1(tokens, i, resolved)
                if g:
                    resolved[i] = g

            # Now collect unresolved examples
            for i, t in enumerate(tokens):
                if i in resolved:
                    continue
                feats = t.get("feats") or {}
                gender = feats.get("Gender", "")
                if "," not in gender:
                    continue

                upos = t.get("upos", "")
                if len(examples[upos]) >= max_per_upos:
                    continue

                lemma = t.get("lemma", "")
                lemma_counts[upos][lemma] += 1

                # Build context window: 3 tokens before, target, 3 after
                ctx_start = max(0, i - 3)
                ctx_end = min(len(tokens), i + 4)

                ctx_parts = []
                for j in range(ctx_start, ctx_end):
                    tk = tokens[j]
                    f = tk.get("form", "?")
                    u = tk.get("upos", "?")
                    tf = tk.get("feats") or {}
                    g = tf.get("Gender", "-")
                    c = tf.get("Case", "-")
                    n = tf.get("Number", "-")

                    if j == i:
                        ctx_parts.append(f"  >>>{f}<<</{u} Gender={g} Case={c} Num={n}")
                    else:
                        # Show if this token was resolved or unambiguous
                        if j in resolved:
                            g_display = f"{g}->{resolved[j]}"
                        elif "," not in g:
                            g_display = g
                        else:
                            g_display = f"{g}(?)"
                        ctx_parts.append(f"  {f}/{u} Gender={g_display} Case={c} Num={n}")

                # Full sentence text
                text = " ".join(tk.get("form", "?") for tk in tokens)
                if len(text) > 100:
                    # Trim around target
                    words = text.split()
                    target_word = t.get("form", "?")
                    try:
                        wi = words.index(target_word)
                    except ValueError:
                        wi = i
                    start = max(0, wi - 6)
                    end = min(len(words), wi + 7)
                    text = ("..." if start > 0 else "") + " ".join(words[start:end]) + ("..." if end < len(words) else "")

                examples[upos].append({
                    "sent_id": sent_id,
                    "form": t.get("form", "?"),
                    "lemma": lemma,
                    "gender": gender,
                    "case": feats.get("Case", "-"),
                    "number": feats.get("Number", "-"),
                    "text": text,
                    "context": ctx_parts,
                })

    # Report
    for upos in ["NOUN", "ADJ", "DET", "VERB", "PRON", "PROPN", "NUM"]:
        if upos not in examples:
            continue
        print(f"\n{'='*70}")
        print(f"IRREDUCIBLE {upos} ({len(lemma_counts[upos])} unique lemmas)")
        print(f"{'='*70}")

        # Top lemmas
        print(f"\n  Top lemmas:")
        for lemma, n in lemma_counts[upos].most_common(10):
            print(f"    {lemma:20s} {n:5d}")

        print(f"\n  Examples:")
        for ex in examples[upos][:max_per_upos]:
            print(f"\n  --- {ex['sent_id']} ---")
            print(f"  Sentence: {ex['text']}")
            print(f"  Target: {ex['form']}/{ex['lemma']} "
                  f"Gender={ex['gender']} Case={ex['case']} Num={ex['number']}")
            print(f"  Context window:")
            for c in ex["context"]:
                print(f"    {c}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=Path("assets/raw/LASLA"))
    parser.add_argument("--kaikki", type=Path, default=os.environ.get("LATINCY_KAIKKI"),
                        required="LATINCY_KAIKKI" not in os.environ,
                        help="Kaikki Latin dictionary JSONL (kaikki.org-dictionary-Latin-words.jsonl); "
                             "or set LATINCY_KAIKKI")
    parser.add_argument("--n-examples", type=int, default=8)
    args = parser.parse_args()
    run(args.input_dir, args.kaikki, args.n_examples)
