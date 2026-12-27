"""Sentence decomposition: split at clean punctuation boundaries.

Phase 1 (v3.10): Split at ;/: where the sole non-punct crossing arcs are conj.
Phase 2 (v3.11): Extend to . ? ! with the same clean-split constraint.
"""

import logging
from collections import OrderedDict
from typing import List

import conllu

logger = logging.getLogger(__name__)


def _is_clean_split(tokens: list[dict], split_pos: int) -> bool:
    """Check if splitting at split_pos only severs conj + punct arcs."""
    for t in tokens:
        if t["head"] == 0:
            continue
        t_side = 0 if t["id"] <= split_pos else 1
        h_side = 0 if t["head"] <= split_pos else 1
        if t_side != h_side and t["deprel"] not in ("conj", "punct"):
            return False
    return True


def _find_clean_splits(tokens: list[dict]) -> list[int]:
    """Find punctuation token IDs where only conj + punct arcs cross."""
    candidates = [
        t["id"]
        for t in tokens
        if t["upos"] == "PUNCT" and t["form"] in (";", ":", ".", "?", "!")
    ]
    return sorted(sp for sp in candidates if _is_clean_split(tokens, sp))


def _validate_tree(tokens: list, sent_id: str) -> bool:
    """Validate that tokens form a valid dependency tree."""
    errors = []

    roots = [t for t in tokens if t["head"] == 0]
    if len(roots) != 1:
        errors.append(f"expected 1 ROOT, found {len(roots)}")

    ids = [t["id"] for t in tokens]
    if ids != list(range(1, len(tokens) + 1)):
        errors.append(f"non-consecutive IDs")

    id_set = set(ids)
    for t in tokens:
        if t["head"] != 0 and t["head"] not in id_set:
            errors.append(
                f"token {t['id']} ({t['form']}) has dangling head={t['head']}"
            )

    if errors:
        for e in errors:
            logger.warning(f"Validation failed for {sent_id}: {e}")
        return False
    return True


def decompose_sentence(sentence: conllu.TokenList) -> List[conllu.TokenList]:
    """Decompose a sentence at clean punctuation boundaries.

    Splits at ; : . ? ! where the sole non-punct crossing arc is conj.

    Returns a list of 1+ TokenList objects. Sentences without clean split
    points are returned unchanged as a single-element list.
    """
    # Extract integer-ID tokens (skip MWT range tokens)
    tokens = [t for t in sentence if isinstance(t["id"], int)]

    if not tokens:
        return [sentence]

    clean_splits = _find_clean_splits(tokens)
    if not clean_splits:
        return [sentence]

    # Partition tokens into segments.
    # The split punct token goes at the END of the preceding segment.
    segments = []
    prev_end = 0
    for sp in clean_splits:
        seg = [t for t in tokens if prev_end < t["id"] <= sp]
        if seg:
            segments.append(seg)
        prev_end = sp
    remaining = [t for t in tokens if t["id"] > prev_end]
    if remaining:
        segments.append(remaining)

    # Merge degenerate segments (all-PUNCT, no content tokens) into
    # the preceding segment. Happens when e.g. ? is followed only by » .
    merged = [segments[0]]
    for seg in segments[1:]:
        if all(t["upos"] == "PUNCT" for t in seg):
            merged[-1].extend(seg)
        else:
            merged.append(seg)
    segments = merged

    if len(segments) <= 1:
        return [sentence]

    orig_sent_id = sentence.metadata.get("sent_id", "unknown")
    result = []

    for seg_idx, seg_tokens in enumerate(segments):
        # Map old IDs to new 1-based IDs
        id_map = {tok["id"]: i + 1 for i, tok in enumerate(seg_tokens)}

        new_tokens = []
        root_id = None
        promote_candidates = []  # conj tokens with head outside segment
        reattach_punct = []  # punct tokens with head outside segment

        for tok in seg_tokens:
            new_tok = OrderedDict(tok)  # shallow copy
            new_tok["id"] = id_map[tok["id"]]
            # Clear enhanced deps (may reference tokens in other segments)
            new_tok["deps"] = None

            if tok["head"] == 0:
                new_tok["head"] = 0
                root_id = new_tok["id"]
            elif tok["head"] in id_map:
                new_tok["head"] = id_map[tok["head"]]
            else:
                # Head is outside this segment
                if tok["deprel"] == "punct":
                    reattach_punct.append(new_tok)
                else:
                    promote_candidates.append(new_tok)
                # Placeholder — resolved below
                new_tok["head"] = -1

            new_tokens.append(new_tok)

        # Establish ROOT for this segment
        if root_id is None and promote_candidates:
            promoted = promote_candidates[0]
            promoted["head"] = 0
            promoted["deprel"] = "root"
            root_id = promoted["id"]

            # Other conj tokens pointing outside: reattach to new root
            for tok in promote_candidates[1:]:
                tok["head"] = root_id
                tok["deprel"] = "conj"
        elif root_id is None:
            # Fallback: promote first content token
            logger.warning(
                f"{orig_sent_id} segment {seg_idx}: "
                f"no ROOT candidate, promoting first token"
            )
            new_tokens[0]["head"] = 0
            new_tokens[0]["deprel"] = "root"
            root_id = new_tokens[0]["id"]

        # Reattach orphaned punct to segment root
        for tok in reattach_punct:
            tok["head"] = root_id

        # Build metadata
        suffix = chr(ord("a") + seg_idx)
        text = " ".join(t["form"] for t in new_tokens)

        new_sentence = conllu.TokenList(new_tokens)
        new_sentence.metadata = dict(sentence.metadata)
        new_sentence.metadata["sent_id"] = f"{orig_sent_id}-{suffix}"
        new_sentence.metadata["text"] = text

        # Validate — if invalid, abort and return original
        if not _validate_tree(new_tokens, f"{orig_sent_id}-{suffix}"):
            logger.error(
                f"Decomposition validation failed for {orig_sent_id}, "
                f"returning original sentence"
            )
            return [sentence]

        result.append(new_sentence)

    logger.debug(
        f"Split {orig_sent_id}: {len(tokens)} tokens -> "
        f"{len(result)} sentences"
    )
    return result
