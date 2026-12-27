"""PROIEL treebank configuration.

PROIEL-specific harmonization:

UPOS Harmonization: `quis` ADJ -> PRON
- PROIEL tags `quis` as ADJ in 23% of cases (~246 tokens).
- Decision: Harmonize to PRON for cross-treebank consistency.

UPOS Harmonization: demonstrative PRON -> DET
- PROIEL uses PRON for demonstratives (hic, ille, idem, iste, alius, alter)
  where all other treebanks use DET. ~3,600 tokens.

nec/neque merge: PROIEL force-splits all 757 nec/neque into adjacent
ne (ADV) + c/que (CCONJ) tokens. Merged back into single CCONJ.

Deprel subtyping: PROIEL uses bare deprel labels where other treebanks
use subtypes. Heuristic rules recover ~9,100 subtypes:
- acl -> acl:relcl (relative clauses with qui/quod dependent)
- advcl -> advcl:abs (ablative absolute: participle in ablative)
- advmod -> advmod:neg (negation: non, ne, haud)
- advmod -> advmod:tmod (temporal adverbs)
- advmod -> advmod:lmod (locative adverbs)
- advmod -> advmod:emph (emphatic particles)

Sentence filtering:
- Skip sentences < 2 or > 150 tokens.
"""

from pathlib import Path
from typing import Optional
import conllu

from ._base import TreebankConfig
from restructure.merge_mwt import merge_nec_adjacent


# Demonstrative lemmas that should be DET, not PRON.
# All other treebanks use DET for these. `is` stays PRON. `ipse` is
# already DET in PROIEL.
_DEMONSTRATIVE_DET_LEMMAS = {"hic", "ille", "idem", "iste", "alius", "alter"}

# Negation lemmas for advmod:neg subtyping
_NEG_LEMMAS = {"non", "ne", "haud"}

# Temporal adverb lemmas for advmod:tmod
_TEMPORAL_LEMMAS = {
    "nunc", "tunc", "tum", "iam", "semper", "numquam", "umquam",
    "olim", "mox", "saepe", "interdum", "hodie", "cras", "heri",
    "ante", "post", "prius", "postea", "deinde", "interim", "interea",
    "quando", "quotiens", "quondam", "pridie", "noctu", "interdiu",
    "cottidie", "quotidie",
}

# Locative adverb lemmas for advmod:lmod
_LOCATIVE_LEMMAS = {
    "ibi", "ubi", "hic", "hinc", "inde", "unde", "eo", "quo",
    "usquam", "nusquam", "ubique", "alibi", "passim", "procul",
    "foris", "intus", "longe", "prope", "supra", "infra",
}

# Emphatic particle forms for advmod:emph
_EMPH_FORMS = {"et", "quoque", "quidem", "etiam", "uel", "quippe"}


def harmonize_quis(token: conllu.Token) -> conllu.Token:
    """Harmonize quis ADJ -> PRON."""
    if token.get("lemma", "").lower() == "quis" and token.get("upos") == "ADJ":
        token["upos"] = "PRON"
    return token


def harmonize_demonstratives(token: conllu.Token) -> conllu.Token:
    """Harmonize demonstrative PRON -> DET for cross-treebank consistency."""
    if (
        token.get("upos") == "PRON"
        and (token.get("lemma") or "").lower() in _DEMONSTRATIVE_DET_LEMMAS
    ):
        token["upos"] = "DET"
    return token


def subtype_deprels(tokens: list) -> None:
    """Add deprel subtypes to PROIEL bare labels using heuristic rules.

    Operates on the processed token list (after token_processor).
    """
    # Build head->dependents index
    by_head = {}
    for t in tokens:
        head = t.get("head", 0)
        by_head.setdefault(head, []).append(t)

    for t in tokens:
        deprel = t.get("deprel", "")
        lemma = (t.get("lemma") or "").lower()
        form = (t.get("form") or "").lower()
        feats = t.get("feats") or {}

        if deprel == "acl":
            # acl:relcl — relative clause introduced by qui/quod
            dependents = by_head.get(t["id"], [])
            has_relative = any(
                (d.get("lemma") or "").lower() in ("qui",)
                and d.get("upos") in ("PRON", "DET")
                for d in dependents
            )
            if has_relative:
                t["deprel"] = "acl:relcl"

        elif deprel == "advcl":
            # advcl:abs — ablative absolute (participle in ablative case)
            if feats.get("VerbForm") == "Part" and feats.get("Case") == "Abl":
                t["deprel"] = "advcl:abs"

        elif deprel == "advmod":
            if lemma in _NEG_LEMMAS:
                t["deprel"] = "advmod:neg"
            elif form in _EMPH_FORMS:
                t["deprel"] = "advmod:emph"
            elif lemma in _TEMPORAL_LEMMAS:
                t["deprel"] = "advmod:tmod"
            elif lemma in _LOCATIVE_LEMMAS:
                t["deprel"] = "advmod:lmod"


def process_sentence(sentence: conllu.TokenList) -> Optional[conllu.TokenList]:
    """Merge nec/neque splits, then filter by length."""
    sentence = merge_nec_adjacent(sentence)
    if sentence is None:
        return None
    tokens = [t for t in sentence if isinstance(t["id"], int)]
    if len(tokens) < 2 or len(tokens) > 150:
        return None
    return sentence


config = TreebankConfig(
    name="proiel",
    display_name="PROIEL",
    default_input_dir=Path("assets/raw/UD_Latin-PROIEL"),
    splits=["train", "dev", "test"],
    input_filename_pattern="la_proiel-ud-{split}.conllu",
    output_filename_pattern="la_proiel-ud-{split}.conllu",
    upos_rules=[harmonize_quis, harmonize_demonstratives],
    sentence_processor=process_sentence,
    sentence_post_processor=subtype_deprels,
    processing_notes=[
        "- nec/neque adjacent token merge (757 split pairs -> single CCONJ)",
        "- UPOS harmonization: quis ADJ -> PRON",
        "- UPOS harmonization: demonstratives PRON -> DET (hic, ille, idem, iste, alius, alter)",
        "- Deprel subtyping: acl:relcl, advcl:abs, advmod:neg/tmod/lmod/emph (~9,100 tokens)",
        "- Sentence length filtering (2-150 tokens)",
        "- End punctuation addition",
    ],
)
