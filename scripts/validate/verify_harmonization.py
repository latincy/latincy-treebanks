#!/usr/bin/env python3
"""
Verify harmonization changes applied to processed treebanks.

Counts actual occurrences of target lemmas to verify harmonization effectiveness.
"""

import sys
from pathlib import Path
from collections import defaultdict, Counter
import conllu


def count_target_lemmas(processed_dir: Path):
    """Count occurrences of harmonization target lemmas by UPOS tag."""

    target_lemmas = ["autem", "igitur", "unus", "aliquis", "eo"]

    # Track lemma counts by treebank and tag
    stats = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    totals = defaultdict(lambda: defaultdict(int))

    for conllu_file in sorted(processed_dir.glob("la_*.conllu")):
        treebank = conllu_file.stem.split("_")[1].upper()

        with open(conllu_file, "r", encoding="utf-8") as f:
            sentences = conllu.parse(f.read())

        for sentence in sentences:
            for token in sentence:
                if not isinstance(token.get("id"), int):
                    continue

                lemma = token.get("lemma")
                form = token.get("form")
                upos = token.get("upos")

                # Track target lemmas
                if lemma == "autem":
                    stats[treebank]["autem"][upos] += 1
                    totals["autem"][upos] += 1
                elif lemma == "igitur":
                    stats[treebank]["igitur"][upos] += 1
                    totals["igitur"][upos] += 1
                elif lemma == "unus":
                    stats[treebank]["unus"][upos] += 1
                    totals["unus"][upos] += 1
                elif lemma == "aliquis":
                    stats[treebank]["aliquis"][upos] += 1
                    totals["aliquis"][upos] += 1
                elif lemma == "eo" and form == "iri":
                    stats[treebank]["iri"][upos] += 1
                    totals["iri"][upos] += 1

    return stats, totals


def print_report(stats, totals):
    """Print harmonization verification report."""

    print("=" * 80)
    print("LatinCy v3.9.0 Harmonization Verification Report")
    print("=" * 80)
    print()

    # Report for each lemma
    for lemma in ["autem", "igitur", "unus", "aliquis", "iri"]:
        if lemma not in totals or not totals[lemma]:
            continue

        print(f"\n{lemma.upper()}:")
        print("-" * 40)

        # Overall distribution
        total_count = sum(totals[lemma].values())
        print(f"Total instances: {total_count}")
        print("Distribution by UPOS:")
        for upos, count in sorted(totals[lemma].items(), key=lambda x: -x[1]):
            pct = count / total_count * 100
            print(f"  {upos:10s}: {count:5d} ({pct:5.1f}%)")

        # Expected harmonized tag
        expected_tags = {
            "autem": "PART",
            "igitur": "PART",
            "unus": "NUM",
            "aliquis": "PRON",
            "iri": "AUX or VERB (context-dependent)"
        }

        print(f"\nExpected after harmonization: {expected_tags[lemma]}")

        # Check consistency
        if lemma in ["autem", "igitur", "unus", "aliquis"]:
            expected = expected_tags[lemma]
            if expected in totals[lemma]:
                harmonized = totals[lemma][expected]
                pct_harmonized = harmonized / total_count * 100

                if pct_harmonized == 100.0:
                    print(f"✅ 100% harmonized to {expected}")
                elif pct_harmonized >= 95.0:
                    print(f"✅ {pct_harmonized:.1f}% harmonized to {expected} (within expected range)")
                else:
                    other_tags = {k: v for k, v in totals[lemma].items() if k != expected}
                    print(f"⚠️  Only {pct_harmonized:.1f}% harmonized to {expected}")
                    print(f"   Remaining tags: {other_tags}")

        # Per-treebank breakdown
        print("\nBy treebank:")
        for tb in sorted(stats.keys()):
            if lemma in stats[tb] and stats[tb][lemma]:
                tb_total = sum(stats[tb][lemma].values())
                tag_dist = ", ".join([f"{k}:{v}" for k, v in sorted(stats[tb][lemma].items())])
                print(f"  {tb:10s}: {tb_total:4d} instances ({tag_dist})")

    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)

    all_consistent = True
    for lemma in ["autem", "igitur", "unus", "aliquis"]:
        if lemma not in totals or not totals[lemma]:
            continue

        total_count = sum(totals[lemma].values())
        expected = {"autem": "PART", "igitur": "PART", "unus": "NUM", "aliquis": "PRON"}[lemma]

        if expected in totals[lemma]:
            harmonized = totals[lemma][expected]
            pct = harmonized / total_count * 100
            status = "✅" if pct >= 95.0 else "⚠️ "
            print(f"{status} {lemma:10s}: {harmonized:5d}/{total_count:5d} ({pct:5.1f}%) → {expected}")
            if pct < 95.0:
                all_consistent = False
        else:
            print(f"❌ {lemma:10s}: 0/{total_count} → {expected} (FAILED)")
            all_consistent = False

    # iri special case (context-dependent)
    if "iri" in totals and totals["iri"]:
        total_iri = sum(totals["iri"].values())
        aux_count = totals["iri"].get("AUX", 0)
        verb_count = totals["iri"].get("VERB", 0)
        both = aux_count + verb_count
        pct = both / total_iri * 100 if total_iri > 0 else 0
        status = "✅" if pct >= 95.0 else "⚠️ "
        print(f"{status} iri       : {both:5d}/{total_iri:5d} ({pct:5.1f}%) → AUX or VERB")

    print()
    if all_consistent:
        print("✅ All harmonization targets successfully applied!")
    else:
        print("⚠️  Some harmonization targets may need review")
    print("=" * 80)


def main():
    """Run harmonization verification."""
    processed_dir = Path(__file__).parent.parent / "assets" / "processed"

    if not processed_dir.exists():
        print(f"❌ Processed directory not found: {processed_dir}")
        return 1

    print("Analyzing processed treebanks...")
    stats, totals = count_target_lemmas(processed_dir)
    print_report(stats, totals)

    return 0


if __name__ == "__main__":
    sys.exit(main())
