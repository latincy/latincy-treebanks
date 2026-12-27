#!/usr/bin/env python3
"""
Test harmonization rules on sample data before full pipeline run.

This script validates that harmonization rules work correctly by:
1. Processing a small sample of each treebank
2. Tracking changes made by each harmonization function
3. Reporting statistics to verify expected behavior
"""

import sys
from pathlib import Path
from collections import defaultdict, Counter
import conllu

# Add scripts directory to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from harmonize.systematic import (
    harmonize_discourse_particles,
    harmonize_aliquis_context,
    harmonize_iri_aux,
    apply_all_systematic_harmonization,
)


def test_individual_rules():
    """Test each harmonization rule with mock tokens."""
    print("=" * 60)
    print("Testing Individual Harmonization Rules")
    print("=" * 60)

    # Test autem: CCONJ → PART (via harmonize_discourse_particles)
    print("\n1. Testing autem harmonization:")
    token_autem_cconj = {"id": 1, "form": "autem", "lemma": "autem", "upos": "CCONJ", "xpos": "conjunction", "deprel": "cc"}
    result = harmonize_discourse_particles(conllu.Token(token_autem_cconj), "PROIEL")
    print(f"   Input: autem/CCONJ → Output: autem/{result['upos']}/{result['xpos']}")
    assert result["upos"] == "PART", "Failed: autem should be PART"
    assert result["xpos"] == "particle", "Failed: xpos should be particle"

    token_autem_adv = {"id": 1, "form": "autem", "lemma": "autem", "upos": "ADV", "xpos": "adverb"}
    result = harmonize_discourse_particles(conllu.Token(token_autem_adv), "LLCT")
    print(f"   Input: autem/ADV → Output: autem/{result['upos']}/{result['xpos']}")
    assert result["upos"] == "PART", "Failed: autem should be PART"

    # Test igitur: CCONJ → PART (via harmonize_discourse_particles)
    print("\n2. Testing igitur harmonization:")
    token_igitur = {"id": 1, "form": "igitur", "lemma": "igitur", "upos": "CCONJ", "xpos": "conjunction", "deprel": "cc"}
    result = harmonize_discourse_particles(conllu.Token(token_igitur), "CIRCSE")
    print(f"   Input: igitur/CCONJ → Output: igitur/{result['upos']}/{result['xpos']}")
    assert result["upos"] == "PART", "Failed: igitur should be PART"

    # Test unus: no harmonization rule — passes through unchanged
    print("\n3. Testing unus (no rule, pass-through):")
    token_unus = {"id": 1, "form": "unus", "lemma": "unus", "upos": "DET", "xpos": "determiner"}
    result = apply_all_systematic_harmonization(conllu.Token(token_unus), "UDante")
    print(f"   Input: unus/DET → Output: unus/{result['upos']}/{result['xpos']}")
    assert result["upos"] == "DET", "Failed: unus should pass through unchanged"
    assert result["xpos"] == "determiner", "Failed: xpos should pass through unchanged"

    # Test aliquis: ADJ → PRON (via harmonize_aliquis_context)
    print("\n4. Testing aliquis harmonization:")
    token_aliquis = {"id": 1, "form": "aliquis", "lemma": "aliquis", "upos": "ADJ", "xpos": "adjective"}
    result = harmonize_aliquis_context(conllu.Token(token_aliquis), "PROIEL")
    print(f"   Input: aliquis/ADJ → Output: aliquis/{result['upos']}/{result['xpos']}")
    assert result["upos"] == "PRON", "Failed: aliquis should be PRON"
    assert result["xpos"] == "pronoun", "Failed: xpos should be pronoun"

    # Test iri: context-based
    print("\n5. Testing iri harmonization:")
    token_iri_aux = {"id": 1, "form": "iri", "lemma": "eo", "upos": "VERB", "xpos": "verb", "deprel": "aux:pass"}
    result = harmonize_iri_aux(conllu.Token(token_iri_aux), "PROIEL")
    print(f"   Input: iri/VERB (aux:pass) → Output: iri/{result['upos']} (aux:pass)")
    assert result["upos"] == "AUX", "Failed: iri with aux:pass should be AUX"

    token_iri_verb = {"id": 1, "form": "iri", "lemma": "eo", "upos": "AUX", "xpos": "auxiliary", "deprel": "xcomp"}
    result = harmonize_iri_aux(conllu.Token(token_iri_verb), "PROIEL")
    print(f"   Input: iri/AUX (xcomp) → Output: iri/{result['upos']} (xcomp)")
    assert result["upos"] == "VERB", "Failed: iri with xcomp should be VERB"

    print("\n✅ All individual rule tests passed!")


def run_on_real_data(processed_dir: Path, max_sentences: int = 100):
    """Test harmonization on real treebank data."""
    print("\n" + "=" * 60)
    print(f"Testing on Real Data (first {max_sentences} sentences per treebank)")
    print("=" * 60)

    stats = defaultdict(lambda: {"total": 0, "changed": 0, "examples": []})

    for conllu_file in sorted(processed_dir.glob("la_*.conllu")):
        treebank = conllu_file.stem.split("_")[1].upper()
        print(f"\n--- Processing {treebank} ({conllu_file.name}) ---")

        with open(conllu_file, "r", encoding="utf-8") as f:
            sentences = conllu.parse(f.read())[:max_sentences]

        local_stats = defaultdict(int)

        for sentence in sentences:
            for token in sentence:
                if not isinstance(token.get("id"), int):
                    continue

                lemma = token.get("lemma")
                old_upos = token.get("upos")

                # Track target lemmas
                if lemma in ["autem", "igitur", "unus", "aliquis"]:
                    stats[lemma]["total"] += 1
                    local_stats[f"{lemma}_total"] += 1
                elif lemma == "eo" and token.get("form") == "iri":
                    stats["iri"]["total"] += 1
                    local_stats["iri_total"] += 1

                # Apply harmonization
                result = apply_all_systematic_harmonization(token, treebank)
                new_upos = result.get("upos")

                # Track changes
                if old_upos != new_upos:
                    if lemma in ["autem", "igitur", "unus", "aliquis"]:
                        stats[lemma]["changed"] += 1
                        local_stats[f"{lemma}_changed"] += 1
                        if len(stats[lemma]["examples"]) < 3:
                            stats[lemma]["examples"].append(
                                f"{treebank}: {token.get('form')}/{old_upos}→{new_upos}"
                            )
                    elif lemma == "eo" and token.get("form") == "iri":
                        stats["iri"]["changed"] += 1
                        local_stats["iri_changed"] += 1
                        if len(stats["iri"]["examples"]) < 3:
                            stats["iri"]["examples"].append(
                                f"{treebank}: iri/{old_upos}→{new_upos} ({token.get('deprel')})"
                            )

        # Report for this treebank
        if any(local_stats.values()):
            print(f"   Changes in {treebank}:")
            for lemma in ["autem", "igitur", "unus", "aliquis", "iri"]:
                total = local_stats.get(f"{lemma}_total", 0)
                changed = local_stats.get(f"{lemma}_changed", 0)
                if total > 0:
                    print(f"     {lemma:10s}: {changed:3d}/{total:3d} changed")

    # Overall report
    print("\n" + "=" * 60)
    print("Overall Harmonization Statistics (Sample)")
    print("=" * 60)

    for lemma in ["autem", "igitur", "unus", "aliquis", "iri"]:
        if stats[lemma]["total"] > 0:
            total = stats[lemma]["total"]
            changed = stats[lemma]["changed"]
            pct = changed / total * 100 if total > 0 else 0
            print(f"\n{lemma.upper()}:")
            print(f"   Total instances: {total}")
            print(f"   Changed: {changed} ({pct:.1f}%)")
            if stats[lemma]["examples"]:
                print(f"   Examples:")
                for ex in stats[lemma]["examples"]:
                    print(f"     - {ex}")

    return stats


def main():
    """Run all harmonization tests."""
    print("\n" + "=" * 60)
    print("LatinCy v3.9.0 Harmonization Rule Testing")
    print("=" * 60)

    # Test 1: Individual rule validation
    test_individual_rules()

    # Test 2: Real data sample
    processed_dir = Path(__file__).parent.parent.parent / "assets" / "processed"
    if processed_dir.exists():
        stats = run_on_real_data(processed_dir, max_sentences=100)

        print("\n" + "=" * 60)
        print("✅ All tests completed successfully!")
        print("=" * 60)
        print("\nNext steps:")
        print("1. Review statistics above to verify expected changes")
        print("2. If results look correct, run full pipeline: weasel run build")
        print("3. Generate final harmonization report")
    else:
        print(f"\n❌ Processed directory not found: {processed_dir}")
        print("Run preprocessing first: weasel run process-all")

    return 0


if __name__ == "__main__":
    sys.exit(main())
