#!/usr/bin/env python3
"""Fix LASLA corpus tags: replace raw XPOS codes with LatinCy standard tags.

The original process_lasla.py copied raw LASLA XPOS codes (A1, A2, B1, etc.)
into tag_. This script patches the processed .spacy files to derive tag_ from
pos_ (UPOS) using the same UPOS_TO_XPOS mapping as the UD treebanks.
"""

from pathlib import Path
from collections import Counter

import spacy
from spacy.tokens import DocBin

# Same mapping as processing/constants.py
UPOS_TO_XPOS = {
    "ADJ": "adjective",
    "ADP": "preposition",
    "ADV": "adverb",
    "AUX": "verb",
    "CCONJ": "conjunction",
    "DET": "determiner",
    "INTJ": "interjection",
    "NOUN": "noun",
    "NUM": "number",
    "PART": "particle",
    "PRON": "pronoun",
    "PROPN": "proper_noun",
    "PUNCT": "punc",
    "SCONJ": "conjunction",
    "VERB": "verb",
    "X": "unknown",
}


def fix_corpus(corpus_dir: Path):
    nlp = spacy.blank("la")

    for split in ["train", "dev", "test"]:
        path = corpus_dir / f"{split}.spacy"
        if not path.exists():
            print(f"  Skipping {split} (not found)")
            continue

        db = DocBin().from_disk(path)
        docs = list(db.get_docs(nlp.vocab))

        fixed = 0
        total = 0
        old_tags = Counter()
        new_tags = Counter()

        for doc in docs:
            for tok in doc:
                total += 1
                old_tag = tok.tag_
                new_tag = UPOS_TO_XPOS.get(tok.pos_, "unknown")
                if old_tag != new_tag:
                    old_tags[old_tag] += 1
                    new_tags[new_tag] += 1
                    tok.tag_ = new_tag
                    fixed += 1

        out_db = DocBin(docs=docs, store_user_data=True)
        out_db.to_disk(path)

        print(f"  {split}: {fixed}/{total} tokens fixed ({len(docs)} docs)")
        if old_tags:
            top_old = old_tags.most_common(10)
            print(f"    Replaced: {', '.join(f'{t}({n})' for t,n in top_old)}")


if __name__ == "__main__":
    import sys
    corpus_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("corpus/lasla")
    print(f"Fixing LASLA tags in {corpus_dir}")
    fix_corpus(corpus_dir)
    print("Done.")
