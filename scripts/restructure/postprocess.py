"""Sentence structure operations for treebank processing.

These run FIRST in the pipeline, before any token-level normalization:
  0. remove_crux_tokens: drop LLCT charter crux '+' scribal marks
  1. add_end_punctuation: append period to sentences lacking final punct
  2. reattach_root_punct: repoint head=0 punct to actual root word
"""

from typing import Optional
import conllu

# Standalone scribal marks that are tokens but not words: the LLCT charter
# crux/chrismon '+' (4,439 of them). They carry deprel=punct but attach
# inconsistently (root 40% / nsubj 36% / nmod 22%), inject non-generalizing
# arcs (no edition/classical inference text has them), and displace the
# sentence-initial position. Removed at ingest.
_CRUX_FORMS = {"+"}


def remove_crux_tokens(sentence: conllu.TokenList) -> tuple[conllu.TokenList, int]:
    """Drop standalone crux/chrismon symbol tokens, renumbering integer IDs and
    repairing HEAD references (and MWT range endpoints). Mutates in place and
    returns (sentence, n_removed). A no-op on treebanks without crux tokens.
    """
    if not sentence:
        return sentence, 0

    remove_ids = {
        t["id"] for t in sentence
        if isinstance(t["id"], int)
        and (t.get("form") in _CRUX_FORMS)
        and t.get("upos") in ("SYM", "PUNCT")
    }
    if not remove_ids:
        return sentence, 0

    # For any (defensive) dependent of a removed crux, splice its head up to the
    # nearest surviving ancestor. Crux is normally a leaf, so this is a no-op.
    head_of = {t["id"]: t["head"] for t in sentence if isinstance(t["id"], int)}

    def resolve_head(h: int) -> int:
        seen: set[int] = set()
        while h in remove_ids and h not in seen:
            seen.add(h)
            h = head_of.get(h, 0)
        return h

    survivors = [
        t for t in sentence
        if not (isinstance(t["id"], int) and t["id"] in remove_ids)
    ]

    # old integer id -> new sequential integer id (0 = root, unchanged)
    mapping: dict[int, int] = {0: 0}
    new_id = 0
    for t in survivors:
        if isinstance(t["id"], int):
            new_id += 1
            mapping[t["id"]] = new_id

    for t in survivors:
        if isinstance(t["id"], int):
            t["head"] = mapping.get(resolve_head(t["head"]), 0)
            t["id"] = mapping[t["id"]]
        elif isinstance(t["id"], tuple):  # MWT range (a,'-',b) / empty node (a,'.',b)
            a, sep, b = t["id"]
            t["id"] = (mapping.get(a, a), sep, mapping.get(b, b))

    sentence[:] = survivors  # replace contents in place; preserves metadata
    return sentence, len(remove_ids)


def reattach_root_punct(sentence: conllu.TokenList) -> conllu.TokenList:
    """Reattach punctuation tokens from head=0 to the sentence root word.

    In UD CoNLL-U, head=0 means "root of the sentence". PROIEL and CIRCSE
    attach ALL punctuation to head=0 with deprel=punct, but spaCy can't
    represent head=0 + deprel=punct — it auto-labels head=0 tokens as ROOT.
    This creates ~3,116 false deprel errors in evaluation.

    Fix: repoint punct tokens from head=0 to the actual root word's ID,
    so spaCy sees them as dependents of that word (not sentence roots).
    """
    if not sentence:
        return sentence

    # Find the actual root word (head=0, deprel=root)
    root_id = None
    for token in sentence:
        if isinstance(token["id"], int) and token["head"] == 0 and token["deprel"] == "root":
            root_id = token["id"]
            break

    if root_id is None:
        return sentence

    # Reattach any punct tokens that point at head=0
    for token in sentence:
        if (
            isinstance(token["id"], int)
            and token["upos"] == "PUNCT"
            and token["head"] == 0
            and token["deprel"] == "punct"
        ):
            token["head"] = root_id

    return sentence


def add_end_punctuation(sentence: conllu.TokenList) -> tuple[conllu.TokenList, bool]:
    """Add end punctuation to sentences that don't end with punctuation.

    Appends a period token attached to the sentence root word.
    Handles MWT range tokens correctly (uses max integer ID, not list length).

    Args:
        sentence: CoNLL-U sentence to process

    Returns:
        Tuple of (processed sentence, punctuation_added_flag)
    """
    if not sentence:
        return sentence, False

    # Check if sentence already ends with punctuation
    last_token = sentence[-1]
    if isinstance(last_token["id"], int) and last_token["upos"] == "PUNCT":
        return sentence, False
    # A form ending in terminal punctuation already supplies the boundary,
    # including abbreviation forms like "Quint." / "Non." — appending another
    # "." would double the period and make the senter split mid-sentence.
    if (last_token.get("form") or "").endswith((".", "!", "?")):
        return sentence, False

    # Find max integer token ID (skip MWT range tokens)
    max_id = max(
        (t["id"] for t in sentence if isinstance(t["id"], int)),
        default=0,
    )
    if max_id == 0:
        return sentence, False

    # Find root word ID for attachment
    root_id = None
    for token in sentence:
        if isinstance(token["id"], int) and token["head"] == 0 and token["deprel"] == "root":
            root_id = token["id"]
            break
    # Fallback: attach to head=0 (reattach_root_punct will fix if needed)
    if root_id is None:
        root_id = 0

    new_id = max_id + 1
    punct_token = {
        "id": new_id,
        "form": ".",
        "lemma": ".",
        "upos": "PUNCT",
        "xpos": "punc",
        "feats": None,
        "head": root_id,
        "deprel": "punct",
        "deps": None,
        "misc": None,
    }

    sentence.append(punct_token)
    return sentence, True


