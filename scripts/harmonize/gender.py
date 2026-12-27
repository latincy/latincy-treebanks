"""Cascading Gender resolution for multi-valued Gender annotations.

LASLA annotates morphologically ambiguous Gender as comma-separated values
(e.g., "Fem,Masc,Neut"). This module resolves them using:

1. Lexical lookup: LASLA self-bootstrap (unambiguous tokens) + kaikki dictionary
2. H1 proximity agreement: Case+Number match with nearby unambiguous token
3. Iterative cascade: resolved tokens become sources for further resolution

Resolves ~78% of multi-valued tokens. Residual falls through to first-value
fallback in limit_features().
"""

import json
from pathlib import Path
from collections import Counter, defaultdict

from restructure.conllup import (
    parse_conllup_file,
    repair_broken_mwts,
    validate_token_ids,
)


def build_kaikki_noun_lookup(kaikki_path: Path) -> dict[str, str]:
    """Build lemma->Gender from kaikki for nouns/names/pronouns only."""
    gender_map = {"masculine": "Masc", "feminine": "Fem", "neuter": "Neut"}
    lookup = {}
    with open(kaikki_path) as f:
        for line in f:
            d = json.loads(line)
            if d.get("pos") not in ("noun", "name", "pron"):
                continue
            word = d.get("word", "").replace("v", "u").replace("j", "i").lower()
            for form in d.get("forms", []):
                tags = form.get("tags", [])
                if "canonical" not in tags:
                    continue
                genders = [gender_map[t] for t in tags if t in gender_map]
                if len(genders) == 1:
                    lookup[word] = genders[0]
    return lookup


def build_lasla_lookups(files: list[Path]) -> tuple[dict, dict]:
    """Build lemma->Gender and (lemma,Case,Number)->Gender from unambiguous tokens.

    Returns (l1, l2) where:
      l1: lemma -> Gender (majority >60%)
      l2: (lemma, Case, Number) -> Gender (majority >60%)
    """
    lemma_gender = defaultdict(Counter)
    lcn_gender = defaultdict(Counter)

    for filepath in files:
        sentences = parse_conllup_file(filepath)
        repair_broken_mwts(sentences)
        validate_token_ids(sentences)
        for sentence in sentences:
            for token in sentence["tokens"]:
                if token.get("_is_mwt"):
                    continue
                feats = token.get("feats") or {}
                gender = feats.get("Gender", "")
                if not gender or "," in gender:
                    continue
                lemma = token.get("lemma", "")
                case = feats.get("Case", "")
                number = feats.get("Number", "")
                lemma_gender[lemma][gender] += 1
                if case and number and "," not in case and "," not in number:
                    lcn_gender[(lemma, case, number)][gender] += 1

    l1 = {}
    for lemma, counts in lemma_gender.items():
        total = sum(counts.values())
        top, top_n = counts.most_common(1)[0]
        if top_n / total > 0.6:
            l1[lemma] = top

    l2 = {}
    for key, counts in lcn_gender.items():
        total = sum(counts.values())
        top, top_n = counts.most_common(1)[0]
        if top_n / total > 0.6:
            l2[key] = top

    return l1, l2


def _resolve_lexical(token: dict, candidates: set,
                     lasla_l1: dict, lasla_l2: dict,
                     kaikki: dict) -> str:
    """Try lexical resolution: LASLA L2 -> L1 -> kaikki."""
    feats = token.get("feats") or {}
    lemma = token.get("lemma", "")
    case = feats.get("Case", "")
    number = feats.get("Number", "")

    l2_g = lasla_l2.get((lemma, case, number))
    if l2_g and l2_g in candidates:
        return l2_g

    l1_g = lasla_l1.get(lemma)
    if l1_g and l1_g in candidates:
        return l1_g

    norm = lemma.replace("v", "u").replace("j", "i").lower()
    kk_g = kaikki.get(norm)
    if kk_g and kk_g in candidates:
        return kk_g

    return ""


def _resolve_h1(tokens: list, idx: int, resolved: dict,
                window: int = 4) -> str:
    """H1: Case+Number proximity agreement with resolved tokens as sources."""
    target = tokens[idx]
    target_feats = target.get("feats") or {}
    target_case = target_feats.get("Case", "")
    target_number = target_feats.get("Number", "")
    if not target_case or "," in target_case:
        return ""
    if not target_number or "," in target_number:
        return ""

    target_gender_set = set(target_feats.get("Gender", "").split(","))
    target_upos = target.get("upos", "")

    agree_targets = {"NOUN", "PROPN", "PRON", "NUM"}
    if target_upos in ("NOUN", "PROPN", "PRON"):
        agree_targets = {"ADJ", "DET", "VERB", "NUM"}

    for dist in range(1, window + 1):
        for direction in (-1, 1):
            j = idx + dist * direction
            if j < 0 or j >= len(tokens):
                continue
            other = tokens[j]
            if other.get("upos") not in agree_targets:
                continue
            other_feats = other.get("feats") or {}

            other_gender = other_feats.get("Gender", "")
            if "," in other_gender:
                other_gender = resolved.get(j, "")
            if not other_gender:
                continue

            other_case = other_feats.get("Case", "")
            other_number = other_feats.get("Number", "")
            if (other_case == target_case and other_number == target_number
                    and other_gender in target_gender_set):
                return other_gender
    return ""


def resolve_gender_cascading(
    sentences: list[dict],
    lasla_l1: dict,
    lasla_l2: dict,
    kaikki: dict,
    max_rounds: int = 6,
) -> int:
    """Resolve multi-valued Gender in-place using cascading heuristics.

    Modifies token feats directly: "Fem,Masc" -> "Masc" etc.

    Returns the number of tokens resolved.
    """
    # Index sentences with multi-valued Gender
    sent_data = []  # list of (tokens, multi_indices)
    for sentence in sentences:
        tokens = [t for t in sentence["tokens"] if not t.get("_is_mwt")]
        multi_indices = []
        for i, t in enumerate(tokens):
            feats = t.get("feats") or {}
            if "," in feats.get("Gender", ""):
                multi_indices.append(i)
        if multi_indices:
            sent_data.append((tokens, multi_indices))

    if not sent_data:
        return 0

    # Iterative resolution
    resolved_global = {}  # (sent_idx, tok_idx) -> Gender
    total_resolved = 0

    for round_num in range(max_rounds):
        newly_resolved = 0

        for si, (tokens, multi_indices) in enumerate(sent_data):
            sent_resolved = {
                ti: resolved_global[(si, ti)]
                for ti in range(len(tokens))
                if (si, ti) in resolved_global
            }

            for ti in multi_indices:
                if (si, ti) in resolved_global:
                    continue

                token = tokens[ti]
                feats = token.get("feats") or {}
                candidates = set(feats.get("Gender", "").split(","))
                upos = token.get("upos", "")

                gender = ""

                # Lexical for NOUN/PROPN
                if upos in ("NOUN", "PROPN"):
                    gender = _resolve_lexical(
                        token, candidates, lasla_l1, lasla_l2, kaikki
                    )

                # H1 proximity agreement
                if not gender:
                    gender = _resolve_h1(tokens, ti, sent_resolved)

                # Round 0: also try lexical for non-NOUN/PROPN
                if not gender and round_num == 0:
                    gender = _resolve_lexical(
                        token, candidates, lasla_l1, lasla_l2, kaikki
                    )

                if gender:
                    resolved_global[(si, ti)] = gender
                    sent_resolved[ti] = gender
                    newly_resolved += 1

        total_resolved += newly_resolved
        if newly_resolved == 0:
            break

    # Apply resolutions in-place
    for (si, ti), gender in resolved_global.items():
        tokens, _ = sent_data[si]
        tokens[ti]["feats"]["Gender"] = gender

    return total_resolved
