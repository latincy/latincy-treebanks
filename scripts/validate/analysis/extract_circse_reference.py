#!/usr/bin/env python3
"""
Extract CIRCSE reference patterns for cross-treebank harmonization.
Build contextual UPOS/XPOS mappings using CIRCSE as the reference standard.
"""

import csv
from pathlib import Path
import click
from collections import defaultdict, Counter


def parse_conllu(file_path):
    """Parse CoNLL-U file and yield tokens with dependency context."""
    with open(file_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if line and not line.startswith("#"):
                fields = line.split("\t")
                if len(fields) >= 10:
                    token_id = fields[0]
                    if (
                        "-" not in token_id and "." not in token_id
                    ):  # Skip multiword tokens
                        yield {
                            "file": file_path,
                            "line": line_num,
                            "token_id": token_id,
                            "form": fields[1],
                            "lemma": fields[2],
                            "upos": fields[3],
                            "xpos": fields[4],
                            "features": fields[5],
                            "head": fields[6],
                            "deprel": fields[7],
                            "deps": fields[8],
                            "misc": fields[9],
                        }


@click.command()
@click.option(
    "--output",
    "-o",
    default="reports/circse_reference_patterns.csv",
    help="Output CSV file",
)
def main(output):
    """Extract CIRCSE contextual patterns for harmonization reference."""

    circse_dir = Path("assets/raw/UD_Latin-CIRCSE")
    patterns = defaultdict(lambda: defaultdict(Counter))

    print("🔍 Extracting CIRCSE reference patterns...")

    # Process all CIRCSE files
    for conllu_file in circse_dir.glob("*.conllu"):
        print(f"📂 Processing {conllu_file.name}...")

        for token in parse_conllu(conllu_file):
            lemma = token["lemma"].lower()
            upos = token["upos"]
            xpos = token["xpos"]
            deprel = token["deprel"]

            # Store the pattern: lemma -> dependency context -> (UPOS, XPOS)
            patterns[lemma][deprel][(upos, xpos)] += 1

    # Extract reference mappings for problematic lemmas
    reference_lemmas = [
        "nam",
        "ne",
        "que",
        "et",
        "si",
        "quid",
        "quod",
        "cum",
        "ut",
        "nec",
        "seu",
    ]

    reference_mappings = {}

    print("\n📋 CIRCSE Reference Patterns:")
    for lemma in reference_lemmas:
        if lemma in patterns:
            print(f"\n🔤 {lemma}:")
            reference_mappings[lemma] = {}

            for deprel, pos_combinations in patterns[lemma].items():
                # Get the most common UPOS/XPOS for each dependency context
                most_common = pos_combinations.most_common(1)[0]
                (upos, xpos), count = most_common

                reference_mappings[lemma][deprel] = {
                    "upos": upos,
                    "xpos": xpos,
                    "count": count,
                    "alternatives": list(pos_combinations.keys()),
                }

                print(f"  {deprel}: {upos} → {xpos} ({count} cases)")
                if len(pos_combinations) > 1:
                    alternatives = [
                        f"{u}→{x} ({c})"
                        for (u, x), c in pos_combinations.most_common()[1:]
                    ]
                    print(f"    Alternatives: {', '.join(alternatives)}")

    # Save detailed patterns to CSV
    output_path = Path(output)
    output_path.parent.mkdir(exist_ok=True)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["lemma", "deprel", "upos", "xpos", "count", "alternatives"])

        for lemma, contexts in reference_mappings.items():
            for deprel, mapping in contexts.items():
                alternatives = "|".join(
                    [f"{u}→{x}" for u, x in mapping["alternatives"]]
                )
                writer.writerow(
                    [
                        lemma,
                        deprel,
                        mapping["upos"],
                        mapping["xpos"],
                        mapping["count"],
                        alternatives,
                    ]
                )

    print(f"\n✅ Reference patterns saved to {output_path}")

    # Generate harmonization recommendations
    print(f"\n💡 Key harmonization insights:")

    for lemma in ["nam", "ne", "que"]:
        if lemma in reference_mappings:
            contexts = reference_mappings[lemma]
            if len(contexts) > 1:
                print(f"  📌 {lemma}: Context-dependent mappings")
                for deprel, mapping in contexts.items():
                    print(f"    - {deprel}: {mapping['upos']} → {mapping['xpos']}")
            else:
                deprel, mapping = list(contexts.items())[0]
                print(
                    f"  📌 {lemma}: Consistent {mapping['upos']} → {mapping['xpos']} ({deprel})"
                )


if __name__ == "__main__":
    main()
