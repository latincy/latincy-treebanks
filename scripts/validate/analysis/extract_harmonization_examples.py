#!/usr/bin/env python3
"""
Extract concrete examples of harmonization decisions with sent_id citations.
For use in latincy-guidelines documentation.
"""

import conllu
from pathlib import Path
from collections import defaultdict

# Target lemmas for each category
CATEGORIES = {
    "indefinite_pronouns": ["nihil", "nemo", "ecquis", "quisquis"],
    "aliquis": ["aliquis", "aliqui"],
    "personal_pronouns": ["sui", "ego", "tu", "nos", "vos"],
    "indefinite_determiners": ["reliquus", "quisquam", "aliquot", "quidam", "nullus"],
    "totality_determiners": ["omnis", "totus", "ambo", "cunctus", "uniuersus"],
    "discourse_particles": ["autem", "igitur", "enim", "vero", "quidem"],
}

def extract_examples(treebank_path, lemmas, max_per_lemma=2):
    """Extract example sentences containing target lemmas."""
    examples = defaultdict(list)

    treebank_name = Path(treebank_path).name.replace(".conllu", "")

    with open(treebank_path, 'r', encoding='utf-8') as f:
        sentences = conllu.parse(f.read())

    for sentence in sentences:
        sent_id = sentence.metadata.get('sent_id', 'unknown')
        text = sentence.metadata.get('text', '')

        for token in sentence:
            if not isinstance(token['id'], int):
                continue

            lemma = token.get('lemma', '')
            if lemma in lemmas and len(examples[lemma]) < max_per_lemma:
                example = {
                    'sent_id': sent_id,
                    'treebank': treebank_name,
                    'text': text,
                    'form': token['form'],
                    'lemma': token['lemma'],
                    'upos': token['upos'],
                    'xpos': token.get('xpos', '_'),
                    'deprel': token.get('deprel', '_'),
                    'head': token.get('head', '_'),
                }
                examples[lemma].append(example)

    return examples

def format_example_markdown(example, category_name):
    """Format an example for markdown documentation."""
    lines = []
    lines.append(f"**{example['lemma']}** ({example['treebank']})")
    lines.append(f"> *{example['text']}*")
    lines.append(f"> ")
    lines.append(f"> form=\"{example['form']}\" lemma=\"{example['lemma']}\" upos=\"{example['upos']}\" deprel=\"{example['deprel']}\"")
    lines.append(f"> ")
    lines.append(f"> Citation: `{example['treebank']}/{example['sent_id']}`")
    lines.append("")
    return "\n".join(lines)

def main():
    """Extract examples for all categories from all treebanks."""

    assets_dir = Path("assets/processed")
    treebanks = {
        "PROIEL": assets_dir / "la_proiel-ud-train.conllu",
        "ITTB": assets_dir / "la_ittb-ud-train.conllu",
        "CIRCSE": assets_dir / "la_circse-ud-train.conllu",
        "Perseus": assets_dir / "la_perseus-ud-test.conllu",
        "LLCT": assets_dir / "la_llct-ud-train.conllu",
        "UDante": assets_dir / "la_udante-ud-train.conllu",
    }

    print("# Harmonization Examples for Documentation\n")
    print("Generated from processed treebanks with systematic harmonization applied.\n")

    for category, lemmas in CATEGORIES.items():
        print(f"\n## Category: {category.replace('_', ' ').title()}\n")

        for treebank_name, treebank_path in treebanks.items():
            if not treebank_path.exists():
                continue

            examples = extract_examples(treebank_path, lemmas, max_per_lemma=1)

            for lemma, example_list in examples.items():
                for example in example_list:
                    print(format_example_markdown(example, category))

if __name__ == '__main__':
    main()
