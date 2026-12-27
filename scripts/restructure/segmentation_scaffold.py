"""spaCy-only segmentation scaffold for sentences without dependency syntax.

``spacy convert`` turns a null HEAD ('_') into a self-head, making every token a
sentence root (is_sent_start=True everywhere) — LASLA's 80k sentences became 1.6M
one-token "sentences" (v3.10.11 #8). A flat tree (first token root, the rest
attached to it) makes convert emit one boundary per sentence.

This is a spaCy-derivation concern, so it is applied only on the way into
``spacy convert`` (``convert_treebanks.py``). Shared CoNLL-U in ``assets/processed``
and ``assets/combined`` keeps HEAD/DEPREL '_' — placeholder trees there passed the
null-HEAD dependency filter in 3.10.13, so every non-spaCy parser saw 81k flat stars.
"""

from __future__ import annotations


def scaffold_null_heads(text: str) -> tuple[str, int]:
    """Give every sentence whose integer-id tokens all have HEAD '_' a flat tree.

    Returns ``(new_text, n_scaffolded)``. Sentences with any real head, MWT range
    lines, empty nodes and comments are left byte-identical.
    """
    out: list[str] = []
    block: list[str] = []
    n = 0

    def flush():
        nonlocal n
        rows = [i for i, ln in enumerate(block)
                if ln and not ln.startswith("#") and ln.split("\t", 1)[0].isdigit()]
        cols = {i: block[i].split("\t") for i in rows}
        if rows and all(len(c) == 10 and c[6] == "_" for c in cols.values()):
            root_id = cols[rows[0]][0]
            for k, i in enumerate(rows):
                c = cols[i]
                c[6], c[7] = ("0", "root") if k == 0 else (root_id, "dep")
                block[i] = "\t".join(c)
            n += 1
        out.extend(block)
        block.clear()

    for line in text.split("\n"):
        if line == "":
            flush()
            out.append("")
        else:
            block.append(line)
    flush()
    return "\n".join(out), n
