"""Repair Perseus-XML `orphan` artifacts.

The Perseus-XML -> UD converter used deprel=orphan as a catch-all for relations
it could not assign (punctuation, coordinators, ...), NOT for genuine gapping.
This module repairs the unambiguous subset: PUNCT tokens. In UD a PUNCT is
ALWAYS `punct`, never `orphan`. Coordinator/other orphans are left for a
separate, more nuanced rule.

Only Harrington exhibits PUNCT+orphan (a converter artifact); every other
treebank has zero, so the rule is a no-op elsewhere and safe to apply.
"""


def fix_punct_orphans(sentence):
    """Retag PUNCT tokens with deprel=orphan as `punct`, keeping the tree valid:
    a punct must be a leaf (lift any children to the punct's head) and must not
    be headed by another punct (reattach to the nearest non-punct ancestor, or
    the sentence root). Non-punct orphans are untouched. Modifies deprel/head in
    place — no tokens added or removed, so IDs are unchanged.
    """
    tokens = [t for t in sentence if isinstance(t["id"], int)]
    idx = {t["id"]: t for t in tokens}

    def nearest_nonpunct_head(start_head):
        """Walk up from start_head until a non-punct token (return its id) or 0."""
        h = start_head
        seen = set()
        while h != 0 and h not in seen:
            tok = idx.get(h)
            if tok is None or tok.get("upos") != "PUNCT":
                return h
            seen.add(h)
            h = tok["head"]
        return 0

    # Sentence root to fall back on (prefer a non-punct root).
    root_id = next(
        (t["id"] for t in tokens if t["head"] == 0 and t.get("upos") != "PUNCT"),
        next((t["id"] for t in tokens if t["head"] == 0), 0),
    )

    # Children by head, from the original structure (only read for retagged puncts;
    # children are only ever moved OFF puncts, never onto one, so this stays valid).
    children = {}
    for t in tokens:
        children.setdefault(t["head"], []).append(t["id"])

    for t in tokens:
        if t.get("upos") == "PUNCT" and t.get("deprel") == "orphan":
            new_head = nearest_nonpunct_head(t["head"])
            if new_head in (0, t["id"]):
                new_head = root_id if root_id != t["id"] else 0
            # Lift any children of this punct up to its new head (punct -> leaf).
            for c in children.get(t["id"], []):
                idx[c]["head"] = new_head
            t["head"] = new_head
            t["deprel"] = "punct" if new_head != 0 else "root"
    return sentence


def drop_multi_orphan_sentence(sentence, max_orphans=2):
    """Return None (signals the pipeline to DROP the sentence) if it still carries
    >= max_orphans orphan tokens after the targeted repairs; otherwise return the
    sentence unchanged.

    Harrington's remaining orphans are content-word attachment failures embedded
    in holistically garbled silver trees. Sentences with >=2 orphans are dropped
    (converter garble); single-orphan sentences are kept — that leaves Harrington
    at ~0.54% orphans, in line with the gold treebanks' natural gapping rate,
    rather than over-cleaning below it. v3.11: re-annotate + re-admit the dropped
    sentences (see project_v311_harrington_reannotation memory).
    """
    n = sum(
        1 for t in sentence
        if isinstance(t["id"], int) and t.get("deprel") == "orphan"
    )
    return None if n >= max_orphans else sentence
