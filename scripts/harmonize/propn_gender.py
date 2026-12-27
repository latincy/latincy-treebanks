"""
Proper noun Gender fill for cross-treebank consistency.

Many treebanks inconsistently annotate Gender on proper nouns — especially
Greek-origin names where oblique forms lack Gender. This module provides:

1. A curated fallback table for high-frequency proper nouns with no Gender
   annotation anywhere in the corpus (biblical/mythological names, places).

2. A data-driven bootstrap function that builds a lemma→gender lookup from
   the majority Gender annotation in already-processed corpus data.

The bootstrap + fallback approach means:
- No manual curation needed for 333 lemmas that have SOME annotated tokens
- Only ~32 high-frequency lemmas need manual verification
- 331 low-frequency lemmas (1-2 tokens each) are left unfilled — diminishing returns

Pipeline ordering: this fill runs inside limit_features() in standardize.py,
after all other feature transforms. It only fills MISSING Gender on PROPN
tokens — never overwrites existing annotation.

Generated: 2026-03-07
"""

# Curated Gender for proper noun lemmas that have NO Gender annotation
# anywhere in the combined corpus. Manually verified.
#
# To update: add/change entries as needed. The key is the Title-cased
# lemma as it appears after standardization (get_proper_noun applies .title()).
CURATED_PROPN_GENDER: dict[str, str] = {
    # === Biblical names (from PROIEL New Testament, ITTB) ===
    "Iob": "Masc",              # Job — male biblical figure
    "Ioseph": "Masc",           # Joseph — male biblical figure
    "Isaac": "Masc",            # Isaac — male biblical figure
    "Ieremias": "Masc",         # Jeremiah — male prophet
    "Elisabeth": "Fem",         # Elizabeth — female biblical figure
    "Beelzebub": "Masc",        # Beelzebub — male demon/deity
    "Noe": "Masc",              # Noah — male biblical figure
    "Nathanahel": "Masc",       # Nathanael — male disciple
    "Esau": "Masc",             # Esau — male biblical figure
    "Malachias": "Masc",        # Malachi — male prophet
    "Philo": "Masc",            # Philo — male philosopher
    # === Biblical/Hebrew place names ===
    "Ierusalem": "Fem",         # Jerusalem — feminine city (urbs)
    "Capharnaum": "Neut",       # Capernaum — neuter indeclinable town
    "Nazareth": "Fem",          # Nazareth — feminine indeclinable town
    "Bethleem": "Fem",          # Bethlehem — feminine indeclinable town
    "Sion": "Fem",              # Zion — feminine (mons/arx Sion)
    # === Greek mythological names (from CIRCSE Seneca, PROIEL Ovid) ===
    "Iphis": "Masc",            # Iphis — male (son of Ligdus); also female in Met. 9
    "Ianthe": "Fem",            # Ianthe — female (daughter of Telestes)
    "Caunus": "Masc",           # Caunus — male (twin of Byblis)
    "Aeson": "Masc",            # Aeson — male (father of Jason)
    "Meleagros": "Masc",        # Meleager — male hero
    "Telethusa": "Fem",         # Telethusa — female (mother of Iphis)
    "Canens": "Fem",            # Canens — female nymph (wife of Picus)
    # === Geographic/ethnic names ===
    "Oete": "Fem",              # Oeta (mountain) — feminine
    "Palaepolis": "Fem",        # Palaepolis — feminine (polis = city)
    "Pedum": "Neut",            # Pedum — neuter town name
    # === Ethnic plurals ===
    "Priuernates": "Masc",      # Privernates — masculine plural (people)
    "Antiates": "Masc",         # Antiates — masculine plural (people)
    "Fundani": "Masc",          # Fundani — masculine plural (people)
    "Apuli": "Masc",            # Apuli — masculine plural (people)
    # === Italian (UDante) ===
    "Guinizelli": "Masc",       # Guido Guinizelli — male poet
    "Uitruuius": "Masc",        # Vitruvius — male author
}


def build_propn_gender_lookup(
    curated: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build a combined PROPN gender lookup.

    Returns the curated table (optionally overridden). The data-driven
    bootstrap is separate — see build_bootstrap_lookup() for that.

    Args:
        curated: Optional override for the curated table.

    Returns:
        Dict mapping lemma → Gender string.
    """
    return dict(curated or CURATED_PROPN_GENDER)


def build_bootstrap_lookup(corpus_path: str) -> dict[str, str]:
    """Build a lemma→gender lookup from majority annotation in .spacy corpus.

    For each PROPN lemma, takes the most frequent Gender annotation.
    Only includes lemmas where the majority gender has >60% of annotations
    (to avoid noise from multi-valued Gender flattening artifacts).

    Args:
        corpus_path: Path to a .spacy corpus file.

    Returns:
        Dict mapping lemma → majority Gender string.
    """
    import spacy
    from spacy.tokens import DocBin
    from collections import Counter, defaultdict

    nlp = spacy.blank("la")
    gender_counts: dict[str, Counter] = defaultdict(Counter)

    db = DocBin().from_disk(corpus_path)
    for doc in db.get_docs(nlp.vocab):
        for tok in doc:
            if tok.pos_ != "PROPN":
                continue
            morph = tok.morph.to_dict()
            if "Gender" in morph:
                gender_counts[tok.lemma_][morph["Gender"]] += 1

    lookup = {}
    for lemma, counts in gender_counts.items():
        total = sum(counts.values())
        majority_gender, majority_count = counts.most_common(1)[0]
        if majority_count / total > 0.6:
            lookup[lemma] = majority_gender

    return lookup
