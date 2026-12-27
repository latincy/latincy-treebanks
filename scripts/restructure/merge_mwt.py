"""Merge split nec/neque tokens back into single CCONJ tokens.

Perseus and PROIEL split nec/neque into two tokens:
- Perseus: MWT ranges (6-7 nec → 6 ne/ADV + 7 c/CCONJ)
- PROIEL: plain adjacent tokens (5 ne/ADV + 6 c/CCONJ)

All other treebanks treat nec/neque as a single CCONJ token.
This module merges them back, fixing token IDs and head pointers.
"""

import unicodedata
from collections import OrderedDict
from typing import Optional

import conllu


def _strip_accents(s: str) -> str:
    """Strip diacritical marks (é→e, ō→o, etc.)."""
    return "".join(
        c for c in unicodedata.normalize("NFD", s)
        if unicodedata.category(c) != "Mn"
    )


def _renumber_and_rebuild(
    tokens: list,
    removed_ids: set,
    merged_at: dict,
    sentence: conllu.TokenList,
) -> conllu.TokenList:
    """Renumber token IDs after removals and rebuild the sentence.

    Args:
        tokens: list of token dicts (integer IDs only, no MWT ranges)
        removed_ids: set of old IDs that were removed (merged into another)
        merged_at: {old_id_of_removed: old_id_of_kept} for head fixup
        sentence: original sentence for metadata
    """
    # Build old_id -> new_id mapping
    old_to_new = {}
    new_id = 0
    for t in tokens:
        new_id += 1
        old_to_new[t["id"]] = new_id

    # Map removed IDs to the merged token's new ID
    for removed_id, kept_id in merged_at.items():
        if kept_id in old_to_new:
            old_to_new[removed_id] = old_to_new[kept_id]

    # Apply renumbering
    final_tokens = []
    for t in tokens:
        new_tok = OrderedDict(t)
        new_tok["id"] = old_to_new[t["id"]]
        if t["head"] != 0 and t["head"] in old_to_new:
            new_tok["head"] = old_to_new[t["head"]]
        elif t["head"] != 0 and t["head"] not in old_to_new:
            # Head was removed but not mapped — shouldn't happen, but safe fallback
            new_tok["head"] = 0
            new_tok["deprel"] = "root"
        new_tok["deps"] = None
        final_tokens.append(new_tok)

    new_sentence = conllu.TokenList(final_tokens)
    new_sentence.metadata = dict(sentence.metadata)
    new_sentence.metadata["text"] = " ".join(
        t["form"] for t in final_tokens
    )
    return new_sentence


def merge_nec_mwts(sentence: conllu.TokenList) -> Optional[conllu.TokenList]:
    """Merge nec/neque MWT ranges into single CCONJ tokens.

    For Perseus: MWT range tokens (e.g., 6-7 nec) with sub-tokens
    ne (ADV) + c/que (CCONJ).
    """
    tokens = list(sentence)

    # Find MWT ranges for nec/neque
    merge_ranges = []
    for i, t in enumerate(tokens):
        if isinstance(t["id"], tuple) and t["form"].lower() in ("nec", "neque"):
            start_id, _, end_id = t["id"]
            conj_sub = None
            for j in range(i + 1, min(i + 4, len(tokens))):
                if (
                    isinstance(tokens[j]["id"], int)
                    and start_id <= tokens[j]["id"] <= end_id
                    and tokens[j].get("upos") == "CCONJ"
                ):
                    conj_sub = tokens[j]
                    break
            if conj_sub is not None:
                merge_ranges.append((t, start_id, end_id, conj_sub))

    if not merge_ranges:
        return sentence

    # Collect IDs to remove and build merged tokens
    removed_ids = set()
    merged_at = {}  # removed_id -> kept_id
    keep_tokens = []

    mwt_starts = {}  # start_id -> (range_tok, end_id, conj_sub)
    for range_tok, start_id, end_id, conj_sub in merge_ranges:
        mwt_starts[start_id] = (range_tok, end_id, conj_sub)

    for t in tokens:
        if isinstance(t["id"], tuple):
            if t["id"][0] in mwt_starts:
                continue  # skip MWT range token
            continue  # skip all MWT range tokens
        if t["id"] in mwt_starts:
            # First sub-token position — create merged token
            range_tok, end_id, conj_sub = mwt_starts[t["id"]]
            merged = OrderedDict(t)
            merged["form"] = range_tok["form"]
            merged["upos"] = "CCONJ"
            # Use ne's head (first sub-token t) — same rationale as
            # merge_nec_adjacent: que's head often points back to ne,
            # creating cycles after merge.
            merged["deprel"] = "cc"
            merged["head"] = t.get("head", 0)
            merged["lemma"] = conj_sub.get("lemma", "que")
            merged["feats"] = conj_sub.get("feats")
            keep_tokens.append(merged)
            # Mark other sub-tokens as removed
            for sub_id in range(t["id"] + 1, end_id + 1):
                removed_ids.add(sub_id)
                merged_at[sub_id] = t["id"]
        elif t["id"] in removed_ids:
            continue  # consumed by merge
        else:
            keep_tokens.append(t)

    return _renumber_and_rebuild(keep_tokens, removed_ids, merged_at, sentence)


def merge_cum_clitic(sentence: conllu.TokenList) -> Optional[conllu.TokenList]:
    """Merge PRON + -cum pairs into single tokens (tecum, mecum, secum, etc.).

    Harrington splits postposition-cum from its pronoun host: `te -cum`.
    The dependency is inverted (PRON.head == -cum.id) compared to UD convention.
    After merge: merged token keeps PRON lemma/upos/feats; head comes from
    -cum's head (the actual governor), deprel comes from PRON's deprel.
    Only merges when -cum deprel is 'case' (skips orphan/mark edge cases).
    """
    tokens = [t for t in sentence if isinstance(t["id"], int)]
    if len(tokens) < 2:
        return sentence

    merge_pairs = []  # (pron_idx, cum_idx) in tokens list
    seen = set()
    for i in range(len(tokens) - 1):
        t1, t2 = tokens[i], tokens[i + 1]
        if (
            t1.get("upos") == "PRON"
            and t2["form"] == "-cum"
            and t2.get("deprel") == "case"
            and i not in seen
        ):
            merge_pairs.append((i, i + 1))
            seen.add(i + 1)

    if not merge_pairs:
        return sentence

    pron_indices = {pi for pi, _ in merge_pairs}
    cum_indices = {ci for _, ci in merge_pairs}
    pair_map = {pi: ci for pi, ci in merge_pairs}

    removed_ids = set()
    merged_at = {}
    keep_tokens = []

    for idx, t in enumerate(tokens):
        if idx in pron_indices:
            ci = pair_map[idx]
            cum_tok = tokens[ci]
            merged = OrderedDict(t)
            merged["form"] = t["form"] + "cum"
            # Head: inverted case (PRON.head == cum.id) → use cum's governor.
            # Correct case (PRON.head != cum.id) → keep PRON's head as-is.
            if t["head"] == cum_tok["id"]:
                merged["head"] = cum_tok["head"]
            # deprel stays from PRON (the grammatical role: obl, nsubj, etc.)
            keep_tokens.append(merged)
            removed_ids.add(cum_tok["id"])
            merged_at[cum_tok["id"]] = t["id"]
        elif idx in cum_indices:
            continue
        else:
            keep_tokens.append(t)

    return _renumber_and_rebuild(keep_tokens, removed_ids, merged_at, sentence)


def merge_nec_adjacent(sentence: conllu.TokenList) -> Optional[conllu.TokenList]:
    """Merge adjacent ne + c/que token pairs into single nec/neque CCONJ.

    For PROIEL: plain adjacent tokens (not MWT ranges).
    ne (ADV/SCONJ, lemma nec/neque/ne) + c/que (CCONJ, lemma que).
    """
    tokens = [t for t in sentence if isinstance(t["id"], int)]
    if len(tokens) < 2:
        return sentence

    # Find merge pairs
    merge_pairs = []  # (ne_idx, c_idx) in tokens list
    i = 0
    skip = set()
    while i < len(tokens) - 1:
        t1 = tokens[i]
        t2 = tokens[i + 1]
        if (
            _strip_accents(t1["form"].lower()) == "ne"
            and t1.get("lemma", "").lower() in ("nec", "neque", "ne")
            and t1.get("upos") in ("ADV", "SCONJ", "PART")
            and t2["form"].lower() in ("c", "que")
            and t2.get("upos") == "CCONJ"
            and t2.get("lemma", "").lower() == "que"
        ):
            merge_pairs.append((i, i + 1))
            skip.add(i + 1)
            i += 2  # skip past the pair
        else:
            i += 1

    if not merge_pairs:
        return sentence

    # Build new token list
    removed_ids = set()
    merged_at = {}
    keep_tokens = []

    merge_ne_indices = {ne_i for ne_i, _ in merge_pairs}
    merge_c_indices = {c_i for _, c_i in merge_pairs}
    pair_map = {ne_i: c_i for ne_i, c_i in merge_pairs}

    for idx, t in enumerate(tokens):
        if idx in merge_ne_indices:
            # Merge: create nec/neque token
            c_idx = pair_map[idx]
            c_tok = tokens[c_idx]
            merged = OrderedDict(t)
            # Reconstruct original form
            if c_tok["form"].lower() == "c":
                merged["form"] = t["form"][0].upper() + "ec" if t["form"][0].isupper() else "nec"
            else:
                merged["form"] = t["form"][0].upper() + "eque" if t["form"][0].isupper() else "neque"
            merged["upos"] = "CCONJ"
            # Always use ne's head for the merged token. ne carries the
            # syntactic position in the clause; que is an enclitic whose
            # head often points back to ne itself (→ self-cycle) or to a
            # token that points back to ne (→ mutual cycle). Using ne's
            # head avoids both cases and is linguistically correct: the
            # merged neque/nec attaches where ne attached.
            merged["deprel"] = "cc"
            merged["head"] = t.get("head", 0)
            merged["lemma"] = "neque"
            merged["feats"] = None  # CCONJ has no morph features
            keep_tokens.append(merged)
            removed_ids.add(c_tok["id"])
            merged_at[c_tok["id"]] = t["id"]
        elif idx in merge_c_indices:
            continue  # consumed by merge
        else:
            keep_tokens.append(t)

    return _renumber_and_rebuild(keep_tokens, removed_ids, merged_at, sentence)


# Harrington's Perseus-XML conversion splits a handful of FIXED lexical compounds
# into a host + leading-hyphen fragment (e.g. `ne` + `-c` = nec, `ni` + `-si` =
# nisi), leaving inconsistent lemma/upos and orphan/mark/cc debris. Every other
# treebank keeps these whole. Keyed on the (host, fragment) surface pair so it can
# NEVER touch productive enclitics (`-que`/`-ve`/`-ne` on arbitrary hosts) — those
# are held for the v3.11 MWT/tokenization work. Merged tokens get canonical values.
_HYPHEN_COMPOUNDS = {
    ("ne", "-c"):  {"stem": "nec",  "upos": "CCONJ", "lemma": "neque", "deprel": "cc"},
    ("ni", "-si"): {"stem": "nisi", "upos": "SCONJ", "lemma": "nisi",  "deprel": "mark"},
}


def merge_hyphen_compounds(sentence: conllu.TokenList) -> Optional[conllu.TokenList]:
    """Merge Harrington host + leading-hyphen fragment for nec (ne+-c) and nisi
    (ni+-si) into single canonical tokens. Productive enclitics are untouched.
    """
    tokens = [t for t in sentence if isinstance(t["id"], int)]
    if len(tokens) < 2:
        return sentence

    merge_pairs = []  # (host_idx, frag_idx, spec)
    consumed = set()
    for i in range(len(tokens) - 1):
        if i in consumed:
            continue
        host, frag = tokens[i], tokens[i + 1]
        spec = _HYPHEN_COMPOUNDS.get(
            ((host["form"] or "").lower(), (frag["form"] or "").lower())
        )
        if spec is not None:
            merge_pairs.append((i, i + 1, spec))
            consumed.add(i + 1)

    if not merge_pairs:
        return sentence

    host_indices = {hi for hi, _, _ in merge_pairs}
    frag_indices = {fi for _, fi, _ in merge_pairs}
    spec_at = {hi: (fi, spec) for hi, fi, spec in merge_pairs}

    removed_ids = set()
    merged_at = {}
    keep_tokens = []

    for idx, t in enumerate(tokens):
        if idx in host_indices:
            fi, spec = spec_at[idx]
            frag = tokens[fi]
            merged = OrderedDict(t)
            stem = spec["stem"]
            merged["form"] = (
                stem[0].upper() + stem[1:] if (t["form"] or "")[:1].isupper() else stem
            )
            merged["upos"] = spec["upos"]
            merged["lemma"] = spec["lemma"]
            merged["feats"] = None  # closed-class function word, no morph
            merged["deprel"] = spec["deprel"]
            # Adopt the fragment's functional governor (it carries the cc/mark
            # relation); guard against pointing inside the merged pair. Heads are
            # OLD ids here — _renumber_and_rebuild remaps them (frag id -> host id).
            pair = (t["id"], frag["id"])
            fh, hh = frag.get("head", 0), t.get("head", 0)
            merged["head"] = fh if fh not in pair else (hh if hh not in pair else hh)
            keep_tokens.append(merged)
            removed_ids.add(frag["id"])
            merged_at[frag["id"]] = t["id"]
        elif idx in frag_indices:
            continue  # consumed by merge
        else:
            keep_tokens.append(t)

    return _renumber_and_rebuild(keep_tokens, removed_ids, merged_at, sentence)
