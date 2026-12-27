"""
Token-level overrides for LASLA annotation errors.

Follows the same (sent_id, token_id) keyed pattern as correct/circse.py.
Each correction documents the error, the fix, and the rationale.

These overrides are applied AFTER standardization (latin_norm, XPOS
normalization, limit_features, systematic harmonization) since sent_ids
and token_ids are stable in LASLA (no sentence splitting).
"""

# Morphological/UPOS/lemma overrides keyed by (sent_id, 1-based token_id).
LASLA_OVERRIDES: dict[tuple[str, int], dict] = {
    # "an" mistagged as ADP with wrong lemma "am"
    # Source: Cato, Origines — "arator an terminum"
    # an is the disjunctive conjunction "or" (introduces alternative)
    ("CatOrig-B-02-82", 2): {
        "upos": "CCONJ",
        "lemma": "an",
        "rationale": "an mistagged as ADP with lemma am; an is conjunction 'or'",
    },
    # "unde" with missing lemma (upstream export gap)
    # Source: Horace, Sermones 1 — "nummos unde unde extricat"
    # Token 34 has lemma=_ while token 35 (the second "unde") has the correct lemma
    ("HorSerm1-F-04-135", 34): {
        "lemma": "unde",
        "rationale": "Missing lemma (upstream export gap); unde = relative/interrogative adverb 'whence'",
    },
    # "qua" DET with missing lemma
    # Source: Lucretius, DRN 6 — "qua de causa cumque ferantur"
    # LiLa reference 121165 confirms lemma = qui
    ("LucrDRN6-H-00-1554", 39): {
        "lemma": "qui",
        "rationale": "Missing lemma on DET qua; LiLa ref 121165 confirms qui",
    },
    # "argentei" ADJ with lemma "2" (data entry error)
    # Source: Pliny, Naturalis Historia 37
    ("PliNH37-R-ef-562", 9): {
        "lemma": "argenteus",
        "rationale": "Lemma '2' is data entry error; argentei is gen.sg of argenteus (silver, adj)",
    },
}
