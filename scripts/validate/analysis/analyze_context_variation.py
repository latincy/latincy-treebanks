#!/usr/bin/env python3
"""
Analyze context-dependent POS variation to distinguish:
- Legitimate linguistic variation (different syntactic contexts)
- Annotation inconsistency (same context, different tags)

This analysis examines the SYNTACTIC CONTEXT where lemmas appear with
different UPOS tags to determine if the variation is linguistically justified.
"""

import sys
from pathlib import Path
from collections import defaultdict, Counter
import conllu


def analyze_lemma_contexts(processed_dir: Path, target_lemmas: list, sample_size: int = 200):
    """
    Analyze syntactic contexts for lemmas that have multiple UPOS tags.

    Uses sampling strategy: Only process sentences containing target lemmas
    to reduce computational cost.

    For each lemma+UPOS combination, track:
    - Dependency relation (deprel)
    - Head POS
    - Dependents (children) POS patterns
    - Morphological features
    """

    # Structure: lemma -> upos -> context_signature -> treebank -> count
    contexts = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(int))))

    # Track examples for manual review
    examples = defaultdict(list)

    # Track samples per lemma+treebank to limit processing
    samples_collected = defaultdict(lambda: defaultdict(int))

    for conllu_file in sorted(processed_dir.glob("la_*.conllu")):
        treebank = conllu_file.stem.split("_")[1].upper()

        with open(conllu_file, "r", encoding="utf-8") as f:
            all_sentences = conllu.parse(f.read())

        # SAMPLING: Only process sentences with target lemmas
        sentences = []
        for sentence in all_sentences:
            # Check if sentence contains any target lemma
            if any(token.get("lemma") in target_lemmas
                   for token in sentence
                   if isinstance(token.get("id"), int)):
                sentences.append(sentence)

                # Limit samples per treebank
                if len(sentences) >= sample_size:
                    break

        for sentence in sentences:
            # Build dependency structure
            token_map = {}
            for token in sentence:
                if isinstance(token.get("id"), int):
                    token_map[token["id"]] = token

            for token in sentence:
                if not isinstance(token.get("id"), int):
                    continue

                lemma = token.get("lemma")
                if lemma not in target_lemmas:
                    continue

                upos = token.get("upos")
                deprel = token.get("deprel", "root")
                head_id = token.get("head")

                # Get head UPOS
                head_upos = "ROOT" if head_id == 0 else token_map.get(head_id, {}).get("upos", "UNK")

                # Get children (dependents)
                children = [t for t in sentence if isinstance(t.get("id"), int)
                           and t.get("head") == token["id"]]
                child_deprels = Counter(t.get("deprel") for t in children)
                child_upos = Counter(t.get("upos") for t in children)

                # Get morphological features
                feats = token.get("feats") or {}
                case = feats.get("Case", "") if isinstance(feats, dict) else ""
                number = feats.get("Number", "") if isinstance(feats, dict) else ""
                gender = feats.get("Gender", "") if isinstance(feats, dict) else ""

                # Create context signature
                # Format: deprel | head_UPOS | children_summary | morph
                child_summary = ",".join(sorted([f"{dep}:{ct}" for dep, ct in child_deprels.most_common(3)]))
                morph_summary = f"{case}/{number}/{gender}" if any([case, number, gender]) else "none"

                context_sig = f"{deprel} | head:{head_upos} | children:[{child_summary}] | morph:{morph_summary}"

                contexts[lemma][upos][context_sig][treebank] += 1

                # Save examples (max 3 per context)
                example_key = (lemma, upos, context_sig)
                if len(examples[example_key]) < 3:
                    # Get sentence text
                    sent_text = " ".join([t.get("form", "") for t in sentence if isinstance(t.get("id"), int)])
                    examples[example_key].append({
                        "treebank": treebank,
                        "sentence": sent_text,
                        "form": token.get("form"),
                        "token_id": token.get("id")
                    })

    return contexts, examples


def print_analysis(lemma, contexts, examples):
    """Print detailed analysis for a lemma."""

    print("\n" + "=" * 100)
    print(f"LEMMA: {lemma}")
    print("=" * 100)

    # Get all UPOS tags for this lemma
    upos_tags = sorted(contexts[lemma].keys())

    print(f"\nUPOS tags observed: {', '.join(upos_tags)}")
    print("\nQuestion: Is the UPOS variation due to different syntactic contexts,")
    print("          or the same context tagged differently across treebanks?")

    # Analyze each UPOS tag's contexts
    for upos in upos_tags:
        print(f"\n{'-' * 100}")
        print(f"UPOS: {upos}")
        print(f"{'-' * 100}")

        context_sigs = contexts[lemma][upos]

        # Sort contexts by frequency
        total_count = sum(sum(tb_counts.values()) for tb_counts in context_sigs.values())
        print(f"Total {lemma}/{upos} instances: {total_count}")

        # Group contexts by similarity
        for ctx_sig, tb_counts in sorted(context_sigs.items(),
                                         key=lambda x: sum(x[1].values()), reverse=True):
            ctx_total = sum(tb_counts.values())
            ctx_pct = ctx_total / total_count * 100 if total_count > 0 else 0

            print(f"\n  Context: {ctx_sig}")
            print(f"  Frequency: {ctx_total} instances ({ctx_pct:.1f}% of {upos})")
            print(f"  Treebanks: {dict(tb_counts)}")

            # Show examples
            example_key = (lemma, upos, ctx_sig)
            if example_key in examples and examples[example_key]:
                print(f"  Examples:")
                for ex in examples[example_key][:2]:
                    print(f"    [{ex['treebank']}] {ex['form']} (#{ex['token_id']}): {ex['sentence'][:80]}...")

    # CRITICAL ANALYSIS: Look for same contexts with different UPOS
    print(f"\n{'=' * 100}")
    print(f"CROSS-UPOS CONTEXT COMPARISON: Identifying annotation inconsistencies")
    print(f"{'=' * 100}")

    # Collect all context signatures across all UPOS tags
    all_contexts = {}
    for upos in upos_tags:
        for ctx_sig in contexts[lemma][upos].keys():
            if ctx_sig not in all_contexts:
                all_contexts[ctx_sig] = {}
            all_contexts[ctx_sig][upos] = contexts[lemma][upos][ctx_sig]

    # Find contexts that appear with multiple UPOS tags
    inconsistent_contexts = {ctx: upos_dict for ctx, upos_dict in all_contexts.items()
                            if len(upos_dict) > 1}

    if inconsistent_contexts:
        print(f"\n⚠️  Found {len(inconsistent_contexts)} contexts with MULTIPLE UPOS tags")
        print("These are potential annotation inconsistencies:\n")

        for ctx_sig, upos_dict in sorted(inconsistent_contexts.items(),
                                         key=lambda x: sum(sum(tb.values()) for tb in x[1].values()),
                                         reverse=True):
            print(f"  Context: {ctx_sig}")
            for upos, tb_counts in sorted(upos_dict.items()):
                total = sum(tb_counts.values())
                print(f"    {upos:10s}: {total:4d} instances in {list(tb_counts.keys())}")
            print()
    else:
        print("✅ No contexts found with multiple UPOS tags")
        print("   → Variation is CONTEXT-DEPENDENT (linguistically justified)")

    # Summary recommendation
    print(f"\n{'=' * 100}")
    print(f"HARMONIZATION RECOMMENDATION for '{lemma}':")
    print(f"{'=' * 100}")

    if not inconsistent_contexts:
        print(f"✅ PRESERVE VARIATION - Each UPOS tag used in distinct contexts")
        print(f"   The model should learn these context-dependent patterns.")
    else:
        print(f"⚠️  REQUIRES REVIEW - Same contexts tagged differently")
        print(f"   Examine the {len(inconsistent_contexts)} inconsistent contexts above.")
        print(f"   Decide if these represent:")
        print(f"   - Legitimate ambiguity (→ preserve)")
        print(f"   - Annotation error (→ harmonize to most common/newest treebank)")


def main():
    """Analyze context-dependent variation for harmonization targets."""

    print("=" * 100)
    print("Context-Aware Harmonization Analysis")
    print("=" * 100)
    print("\nObjective: Distinguish legitimate linguistic variation from annotation inconsistency")
    print("Method: Compare syntactic contexts where same lemma has different UPOS tags")

    processed_dir = Path(__file__).parent.parent / "assets" / "processed"

    if not processed_dir.exists():
        print(f"\n❌ Processed directory not found: {processed_dir}")
        return 1

    # Target lemmas with observed UPOS variation
    target_lemmas = ["autem", "igitur", "unus", "aliquis"]

    print(f"\nAnalyzing: {', '.join(target_lemmas)}")
    print("\nProcessing treebanks...")

    contexts, examples = analyze_lemma_contexts(processed_dir, target_lemmas)

    # Analyze each lemma
    for lemma in target_lemmas:
        if lemma in contexts:
            print_analysis(lemma, contexts, examples)

    print("\n" + "=" * 100)
    print("Analysis complete. Review recommendations above to refine harmonization rules.")
    print("=" * 100)

    return 0


if __name__ == "__main__":
    sys.exit(main())
