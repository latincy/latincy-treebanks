"""Shared standardization transformations for all treebanks."""

import re
from typing import Optional
import conllu

from .rich_feats import apply_rich_feats

from .feats_policy import apply_feats_policy


# Import systematic harmonization (v3.9.0)
try:
    from .systematic import apply_all_systematic_harmonization
    from .propn_gender import CURATED_PROPN_GENDER
    SYSTEMATIC_HARMONIZATION_AVAILABLE = True
except ImportError:
    SYSTEMATIC_HARMONIZATION_AVAILABLE = False
    CURATED_PROPN_GENDER = {}
    print("WARNING: Systematic harmonization not available")

# Corpus-consensus proper-noun reconciliation (v3.10.8). Degrades to a no-op
# (returns False) when unavailable or when the consensus artifact is absent
# (cold start), so get_proper_noun falls back to legacy xpos-based detection.
try:
    from .propn_upos import is_consensus_propn
except ImportError:
    def is_consensus_propn(lemma):  # type: ignore[misc]
        return False

# Mislemmatized proper-noun lemma normalization (v3.10.9). Degrades to a no-op
# when unavailable or when the map is absent (cold start), so get_proper_noun
# still functions and only the legacy/consensus paths fire.
try:
    from .propn_lemma import normalize_proper_lemma
except ImportError:
    def normalize_proper_lemma(token):  # type: ignore[misc]
        return False

# Prefix-assimilation + trailing-comma lemma repair (v3.10.10, guidelines §9).
# No-op when unavailable or when the map is absent (cold start).
try:
    from .prefix_assimilation import normalize_prefix_lemma, strip_lemma_comma
except ImportError:
    def normalize_prefix_lemma(token):  # type: ignore[misc]
        return False

    def strip_lemma_comma(token):  # type: ignore[misc]
        return False


def update_numbers(token: conllu.Token) -> conllu.Token:
    """Normalize NUM tokens to use 'number' XPOS tag."""
    if token["upos"] == "NUM":
        token["xpos"] = "number"
    return token


def update_participles(token: conllu.Token) -> conllu.Token:
    """Ensure VERB tokens use 'verb' XPOS tag."""
    if token["upos"] == "VERB":
        token["xpos"] = "verb"
    return token


def update_sum(token: conllu.Token) -> conllu.Token:
    """Convert 'sum' lemma to auxiliary verb."""
    if token["lemma"] == "sum":
        token["upos"] = "AUX"
        token["xpos"] = "verb"
    return token


def update_det(token: conllu.Token) -> conllu.Token:
    """Disambiguate pronouns and determiners based on lemma."""
    if token["lemma"] in ["is", "sui"]:
        token["upos"] = "PRON"
        token["xpos"] = "pronoun"
    elif token["lemma"] in ["ipse", "suus"]:
        token["upos"] = "DET"
        token["xpos"] = "determiner"
    return token


def update_part(token: conllu.Token) -> conllu.Token:
    """Ensure 'non' is tagged as particle with Polarity=Neg.

    Also sets Polarity=Neg on 'haud' and prohibitive 'ne' (advmod:neg).
    Subordinating 'ne' (SCONJ, mark) is not affected.
    """
    if token["lemma"] == "non":
        token["upos"] = "PART"
        token["xpos"] = "particle"
        _set_polarity_neg(token)
    elif token["lemma"] == "haud":
        _set_polarity_neg(token)
    elif token["lemma"] == "ne" and token.get("deprel") == "advmod:neg":
        _set_polarity_neg(token)
    return token


def _set_polarity_neg(token: conllu.Token) -> None:
    """Set Polarity=Neg on a token, creating feats dict if needed."""
    if token.get("feats") is None:
        token["feats"] = {}
    token["feats"]["Polarity"] = "Neg"


def get_proper_noun(token: conllu.Token) -> conllu.Token:
    """Identify and normalize proper nouns.

    v3.10.8 adds corpus-consensus NOUN->PROPN reconciliation: a capitalized-lemma
    token tagged NOUN is promoted to PROPN when the lemma is a corpus-consensus
    proper noun (see harmonize.propn_upos). This is programmatic (no gazetteer),
    homonym-safe via lemma case (``gallus`` rooster stays NOUN; ``Gallus`` Gaul ->
    PROPN), and NOUN-only (ADJ is never promoted). When the consensus artifact is
    absent (cold start) is_consensus_propn() returns False and only the legacy
    xpos-based detection below fires, seeding a corpus to derive consensus from.
    """
    # v3.10.9: normalize a mislemmatized proper-noun lemma (oblique surface form
    # kept as the lemma, e.g. Italiam/Italiam/NOUN) -> nominative headword. Runs
    # FIRST so the corrected lemma feeds the consensus check below, and forces
    # PROPN because every mapped form is a proper noun by construction.
    if normalize_proper_lemma(token):
        token["upos"] = "PROPN"
        token["xpos"] = "proper_noun"

    lemma = token.get("lemma")
    cap_lemma = bool(lemma) and lemma[0].isupper()

    # Legacy signal: source XPOS 'noun' with a capitalized lemma -> proper_noun.
    if token["xpos"] == "noun" and cap_lemma:
        token["xpos"] = "proper_noun"

    # Corpus-consensus reconciliation: promote a capitalized-lemma NOUN to PROPN
    # when the lemma's corpus-wide UPOS consensus is PROPN. Keyed on UPOS (not the
    # transient xpos), so it fires uniformly across all treebank paths.
    if token.get("upos") == "NOUN" and cap_lemma and is_consensus_propn(lemma):
        token["upos"] = "PROPN"
        token["xpos"] = "proper_noun"

    # Normalize all proper nouns
    if token["xpos"] == "proper_noun" or token["upos"] == "PROPN":
        token["xpos"] = "proper_noun"
        token["upos"] = "PROPN"
        if token.get("form"):
            token["form"] = token["form"].title()
        if token.get("lemma"):
            token["lemma"] = token["lemma"].title()
    return token


def update_punct(token: conllu.Token) -> conllu.Token:
    """Normalize punctuation tags."""
    if token["upos"] == "PUNCT" or token["xpos"] == "punc":
        token["upos"] = "PUNCT"
        token["xpos"] = "punc"
        token["lemma"] = token["form"]
    return token


def norm_form(token: conllu.Token) -> conllu.Token:
    """Normalize form and lemma fields."""
    # Remove parentheses from lemmas
    if token.get("lemma") and "(" in token["lemma"] and ")" in token["lemma"]:
        token["lemma"] = token["lemma"].replace("(", "").replace(")", "")

    # Normalize specific forms
    if token.get("form") == "s\u00ec":
        token["form"] = "si"
        token["lemma"] = "si"

    # Ensure proper noun capitalization
    if token.get("xpos") == "proper_noun" or token.get("upos") == "PROPN":
        if token.get("form"):
            token["form"] = token["form"].title()
        if token.get("lemma"):
            token["lemma"] = token["lemma"].title()

    return token


def norm_nec(token: conllu.Token) -> conllu.Token:
    """Normalize 'nec' to 'neque' lemma."""
    if (token.get("form") or "").lower() == "nec":
        token["lemma"] = "neque"
    return token


def norm_ac(token: conllu.Token) -> conllu.Token:
    """Normalize 'ac' to 'atque' lemma.

    LASLA preserves 'ac' as its own lemma (~4,857 tokens) while all UD
    treebanks normalize to 'atque'. Like nec/neque, ac/atque are
    phonological variants of the same conjunction.
    """
    if token.get("lemma") == "ac":
        token["lemma"] = "atque"
    return token


def norm_au(token: conllu.Token) -> conllu.Token:
    """Normalize 'au' to 'aut' lemma (CCONJ short-form variant)."""
    if token.get("upos") == "CCONJ" and token.get("lemma") == "au":
        token["lemma"] = "aut"
    return token


def norm_seu_neu(token: conllu.Token) -> conllu.Token:
    """Fold 'seu'/'neu' to the fuller citation forms 'siue'/'neue'.

    Unlike a/e/au, these forms have no competing POS-split sense, so the
    fold is unconditional (matches the lemma canonical map behind la-latincy-lookups).
    """
    lemma = token.get("lemma")
    if lemma == "seu":
        token["lemma"] = "siue"
    elif lemma == "neu":
        token["lemma"] = "neue"
    return token


def norm_short_adp(token: conllu.Token) -> conllu.Token:
    """Fold short-form ADP lemmas 'a'/'e' to their fuller citation form.

    'a' (ADP, from/by) -> 'ab'; 'e' (ADP, from/out-of) -> 'ex'. Gated on
    UPOS=='ADP' so other senses of the same surface form (INTERJ 'a',
    CCONJ 'e') are left untouched -- matches the POS-split relabel done when the
    la-latincy-lookups table is built, so gold corpus and lookup table agree on these two folds.
    """
    if token.get("upos") == "ADP":
        lemma = token.get("lemma")
        if lemma == "a":
            token["lemma"] = "ab"
        elif lemma == "e":
            token["lemma"] = "ex"
    return token


# Pronoun lemma forms that should map to their plural lemma, not singular.
# UDante lemmatizes nos/nobis → "ego" (should be "nos").
# Perseus and UDante lemmatize uos/uobis → "tu" (should be "uos").
_PRONOUN_LEMMA_FIXES = {
    # 1pl forms: lemma must be "nos", not "ego"
    ("nos", "ego"): "nos",
    ("nobis", "ego"): "nos",
    ("nostri", "ego"): "nos",
    ("nostrum", "ego"): "nos",
    # 2pl forms: lemma must be "uos", not "tu"
    ("uos", "tu"): "uos",
    ("uobis", "tu"): "uos",
    ("uestri", "tu"): "uos",
    ("uestrum", "tu"): "uos",
    # Locative adverbs and quam under the wrong lemma (PJB 2026-10-28): LLCT ibi -> ubi in its own
    # release (254, with PronType=Rel); Harrington/Perseus illuc -> illic; LLCT hinc -> hic;
    # Harrington capitalized Hic.
    ("ibi", "ubi"): "ibi",
    ("illuc", "illic"): "illuc",
    ("hinc", "hic"): "hinc",
    ("hic", "Hic"): "hic",
    # Perseus quam under lemma qui (ADV, 3); ITTB quatenus under its etymon qui (3)
    ("quam", "qui"): "quam",
    ("quatenus", "qui"): "quatenus",
}

# Keys whose form is also an inflected pronoun form: quam = acc. sg. fem. of qui (2,927 PRON/DET
# in the rc3 build), illuc = neut. of the demonstrative illic (LASLA DET 14). Apply to ADV only.
_ADV_ONLY_LEMMA_FIXES = {("illuc", "illic"), ("quam", "qui")}

# Possessive DET lemma fixes: declined genitive form used as lemma
# instead of nominative. CIRCSE (3+1 tokens), LASLA (72+91 tokens).
_POSSESSIVE_DET_LEMMA_FIXES = {
    "mei": "meus",
    "tui": "tuus",
}

# Forms of the possessive *suus* that NEVER occur for the reflexive pronoun
# (se/sese/sibi/sui/secum/semet/suimet). LASLA mis-lemmatises these as the
# reflexive `sui`/PRON; every gold treebank treats them as `suus`/DET. The
# ambiguous form `sui` (gen of both) is intentionally excluded — gold splits
# it, so it is left as the source tagged it.
_SUUS_POSSESSIVE_FORMS = {
    "suus", "sua", "suum", "suo", "suae", "suorum", "suarum",
    "suis", "suos", "suas", "suam", "sue", "suapte", "suom",
}


# Predictable aspect by tense for finite verbs. Past is excluded — its
# imperfective/perfective split is not derivable from Tense alone.
_PREDICTABLE_ASPECT = {"Pres": "Imp", "Fut": "Imp", "Pqp": "Perf"}


def fill_predictable_aspect(token: conllu.Token) -> conllu.Token:
    """Fill the predictable Aspect on finite verbs that omit it.

    Most sources mark Aspect on every finite verb, but PROIEL marks it only
    contrastively (the Past imperfect/perfect distinction) and leaves the
    predictable aspect off present, simple-future, and pluperfect forms —
    ~19k tokens, breaking cross-treebank consistency. Fill-if-missing:
    Pres/Fut -> Imp, Pqp -> Perf. Past is left untouched (ambiguous), and an
    aspect already present is never overwritten.
    """
    feats = token.get("feats")
    if not feats or feats.get("VerbForm") != "Fin" or "Aspect" in feats:
        return token
    aspect = _PREDICTABLE_ASPECT.get(feats.get("Tense"))
    if aspect:
        feats["Aspect"] = aspect
    return token


_SUBSTANTIVE_NEUTER_LEMMAS = {"quantum": "quantus", "tantum": "tantus"}


def norm_pronoun_lemmas(token: conllu.Token) -> conllu.Token:
    """Fix pronoun and possessive DET lemma errors across treebanks.

    UDante lemmatizes 1pl pronouns (nos, nobis) as "ego" instead of "nos".
    Perseus and UDante lemmatize 2pl pronouns (uos, uobis) as "tu" instead
    of "uos". All forms are already u-space normalized at this point.

    CIRCSE and LASLA use genitive forms (mei, tui) as possessive DET lemmas
    instead of the correct nominative (meus, tuus).
    """
    form = token.get("form", "")
    lemma = token.get("lemma", "")
    # Lowercase form for matching (forms may be capitalized at sentence start)
    key = (form.lower(), lemma)
    if key in _PRONOUN_LEMMA_FIXES and (key not in _ADV_ONLY_LEMMA_FIXES or token.get("upos") == "ADV"):
        token["lemma"] = _PRONOUN_LEMMA_FIXES[key]
    # Reflexive pronoun: se → sui (all forms). Must happen before limit_features()
    # so Gender is stripped from _GENDERLESS_PRONOUN_LEMMAS check (989 PROIEL tokens).
    if token.get("upos") == "PRON" and lemma == "se":
        token["lemma"] = "sui"
    # Substantive neuter quantum/tantum (partitive, gen. pretii quanti/tanti) under the
    # adjective, as UD lemmatizes it (quantus/tantus DET); LASLA/Harrington had a separate
    # lemma (LASLA quantum PRON 580, quanti 62, tanti 88). The adverbs keep their own
    # lemma (quantum/tantum ADV, every source); L&S puts both under the adjective, a
    # lemma-disambiguation question. PJB 2026-10-28.
    if lemma in _SUBSTANTIVE_NEUTER_LEMMAS and token.get("upos") in ("PRON", "DET", "ADJ"):
        token["lemma"] = lemma = _SUBSTANTIVE_NEUTER_LEMMAS[lemma]
        token["upos"] = "DET"
    # Possessive DET lemma: mei→meus, tui→tuus
    if token.get("upos") == "DET" and lemma in _POSSESSIVE_DET_LEMMA_FIXES:
        token["lemma"] = _POSSESSIVE_DET_LEMMA_FIXES[lemma]
    # Possessive suus mis-tagged as reflexive sui/PRON → suus/DET. Keyed on the
    # form (unambiguous possessive forms never occur for the reflexive pronoun),
    # so genuine reflexives (se/sese/sibi) are untouched. Runs before
    # limit_features so Gender survives (lemma is no longer genderless 'sui').
    # The form 'sui' is shared (reflexive genitive vs. possessive nom-pl etc.),
    # but the reflexive pronoun is genitive-only — so a non-genitive 'sui' is
    # the substantive possessive; a genitive/caseless 'sui' is left untouched.
    fl = form.lower()
    is_possessive = token.get("upos") == "PRON" and (
        fl in _SUUS_POSSESSIVE_FORMS
        or (fl == "sui" and (token.get("feats") or {}).get("Case") not in (None, "Gen"))
    )
    if is_possessive:
        token["lemma"] = "suus"
        token["upos"] = "DET"
        token["xpos"] = "determiner"
    return token


# Deus Case fill: UDante annotates Gender+Number but no Case on 115 tokens.
# 2nd declension masculine, forms are unambiguous.
_DEUS_CASE_MAP = {
    "deus": "Nom", "deo": "Abl", "deum": "Acc",
    "dei": "Gen", "di": "Nom", "deos": "Acc",
    "deis": "Abl", "deorum": "Gen", "dis": "Abl",
}


def fill_deus_case(token: conllu.Token) -> conllu.Token:
    """Fill missing Case on deus NOUN forms.

    UDante annotates Gender+Number but omits Case on 115 deus tokens.
    Forms are unambiguous 2nd declension masculine.
    """
    if (
        token.get("upos") == "NOUN"
        and (token.get("lemma") or "").lower() == "deus"
        and token.get("feats")
        and "Case" not in token["feats"]
    ):
        case = _DEUS_CASE_MAP.get(token["form"].lower())
        if case:
            token["feats"]["Case"] = case
    return token


def norm_caelum(token: conllu.Token) -> conllu.Token:
    """Normalize caelus → caelum lemma (5 stray tokens in UDante)."""
    if token.get("lemma") == "caelus":
        token["lemma"] = "caelum"
    return token


def norm_communis(token: conllu.Token) -> conllu.Token:
    """Normalize comunis → communis lemma (4 stray tokens in UDante)."""
    if token.get("lemma") == "comunis":
        token["lemma"] = "communis"
    return token


def norm_defective_verbs(token: conllu.Token) -> conllu.Token:
    """Normalize defective verb forms."""
    if token.get("lemma") == "coepio":
        token["form"] = "coepi"
    elif token.get("lemma") == "odio":
        token["form"] = "odi"
    return token


def norm_greek(token: conllu.Token) -> conllu.Token:
    """Detect and normalize Greek text as foreign."""
    if token.get("form") and re.search(r"[\u0391-\u03A9\u03B1-\u03C9]", token["form"]):
        token["lemma"] = "greek.expression"
        token["xpos"] = "foreign"
        token["upos"] = "X"
    return token


# Core morphological features for training. Strips inconsistent cross-treebank
# features (InflClass, PronType, Degree, etc.) that cause ~6% MORPH regression.
# Aspect is retained because the remorpher component uses Tense+Aspect to
# reconstruct Latin-specific tenses (e.g., Tense=Past+Aspect=Perf → Perfect,
# Tense=Past+Aspect=Imp → Imperfect).
# Polarity is retained for negative particles (non, ne, haud) — v3.10.0.
CORE_MORPH_FEATURES = {
    "Gender", "Number", "Case",
    "VerbForm", "Person", "Tense", "Mood", "Voice",
    "Aspect",
    "Polarity",
}

# 1st/2nd person pronoun lemmas that should not carry Gender.
# These pronouns don't inflect for gender in Latin. Some treebanks
# annotate referential gender (Masc/Fem based on who is speaking),
# but this is inconsistent: CIRCSE omits it, PROIEL/ITTB add it.
_GENDERLESS_PRONOUN_LEMMAS = {"ego", "tu", "sui", "nos", "uos"}


def limit_features(token: conllu.Token) -> conllu.Token:
    """Limit morphological features to the core categories + harmonized rich features.

    Strips InflClass, Form, Compound, ExtPos, etc. Degree, PronType, NumType and
    AdvType are no longer stripped (release 0.4): harmonize/rich_feats.py normalizes
    them and fills them from data-built tables. Retains Aspect for
    the remorpher component (Latin tense reconstruction).

    Also flattens multi-valued Gender (e.g., 'Fem,Masc,Neut' → 'Fem')
    which appears in UD treebanks (3,823 tokens across PROIEL, LLCT, etc.)
    and any LASLA residuals not caught by silver annotation.
    """
    feats = token.get("feats")
    source_feats = dict(feats) if feats else {}
    if not feats:
        # Even with no features, indeclinable lemmas and curated PROPNs need filling
        limited = {}
        _fill_indeclinable_features(token, limited)
        if token.get("upos") == "PROPN":
            _fill_propn_gender(token, limited)
        if limited:
            token["feats"] = limited
        apply_rich_feats(token, source_feats)
        return token

    limited = {k: v for k, v in feats.items() if k in CORE_MORPH_FEATURES}

    # Normalize inconsistent feature values across treebanks
    if "Number" in limited and limited["Number"] == "Plural":
        limited["Number"] = "Plur"

    # UDante uses VerbForm=Vnoun for infinitives (1,124 tokens); map to standard Inf
    if "VerbForm" in limited and limited["VerbForm"] == "Vnoun":
        limited["VerbForm"] = "Inf"

    # Perseus has 1 VerbForm=Conv (cubitum); Latin has no converbs, this is a supine
    if "VerbForm" in limited and limited["VerbForm"] == "Conv":
        limited["VerbForm"] = "Sup"

    # Fix participles mistagged as infinitives (LASLA, 37 tokens):
    # future active participles in -urus used in indirect discourse
    # (e.g. se facturum esse) tagged VerbForm=Inf but have Case/Number/Gender
    if (token.get("upos") in ("VERB", "AUX")
            and limited.get("VerbForm") == "Inf"
            and ("Case" in limited or "Gender" in limited)):
        limited["VerbForm"] = "Part"

    # Flatten multi-valued Gender to first value
    if "Gender" in limited and "," in limited["Gender"]:
        limited["Gender"] = limited["Gender"].split(",")[0]

    # Flatten multi-valued Case to first value. ITTB uses Acc,Nom on
    # neuter indeclinables (opus, necesse, eidos): 12 tokens.
    if "Case" in limited and "," in limited["Case"]:
        limited["Case"] = limited["Case"].split(",")[0]

    # ADV keeps only its rich features (Degree, PronType, NumType, AdvType; release 0.4,
    # harmonize/rich_feats.py) and Polarity (feats_policy). Case=Loc (CIRCSE, UDante)
    # and VerbForm=Part (UDante) stay stripped: location belongs in the dep label.
    if token.get("upos") == "ADV":
        token["feats"] = {k: v for k, v in limited.items() if k == "Polarity"} or None
        apply_rich_feats(token, source_feats)
        return token

    # Strip VerbForm from non-VERB/AUX — UDante annotates etymological
    # verb origin on NOUN (natura), CCONJ (scilicet), ADP (secundum),
    # ADJ (secundus), SCONJ (licet): 688 tokens. No other treebank does
    # this, creating cross-treebank noise for the morphologizer.
    if token.get("upos") not in ("VERB", "AUX") and "VerbForm" in limited:
        del limited["VerbForm"]

    # Strip Voice from AUX — all UD treebanks treat sum as voice-neutral;
    # only LASLA annotates Voice on 236 AUX tokens, causing inconsistency.
    if token.get("upos") == "AUX" and "Voice" in limited:
        del limited["Voice"]

    # Strip Gender from 1st/2nd person pronouns — these don't inflect for
    # gender in Latin. Some treebanks annotate referential gender (the gender
    # of the person referred to), others don't. CIRCSE consistently omits it.
    # Stripping ensures cross-treebank consistency.
    if token.get("lemma") in _GENDERLESS_PRONOUN_LEMMAS and "Gender" in limited:
        del limited["Gender"]

    # Fill missing Gender on PROPN from curated lookup. Many treebanks
    # inconsistently annotate Gender on Greek/Hebrew proper nouns — e.g.,
    # Alcidae (gen) lacks Gender while Alcides (nom) has it.
    if token.get("upos") == "PROPN" and "Gender" not in limited:
        _fill_propn_gender(token, limited)

    # Fill known lexical features for indeclinable words that lose all
    # features after stripping (InflClass, PronType, etc. removed above).
    _fill_indeclinable_features(token, limited)

    token["feats"] = limited if limited else None
    # Release 0.4: Degree / PronType / NumType / AdvType harmonized, not stripped.
    apply_rich_feats(token, source_feats)
    return token


# Indeclinable lemmas with known lexical Gender/Number.
# These words are morphologically invariant but syntactically occupy
# case positions — Gender and Number are inherent properties of the lemma.
_INDECLINABLE_FEATURES = {
    "nihil": {"Gender": "Neut", "Number": "Sing"},
    "nil": {"Gender": "Neut", "Number": "Sing"},
    "fas": {"Gender": "Neut", "Number": "Sing"},
    "nefas": {"Gender": "Neut", "Number": "Sing"},
    "necesse": {"Gender": "Neut", "Number": "Sing"},
    "satis": {"Gender": "Neut", "Number": "Sing"},
}


def _fill_indeclinable_features(
    token: conllu.Token, feats: dict
) -> None:
    """Fill known Gender/Number for indeclinable lemmas.

    Gender is always forced — it is an inherent lexical property and treebank
    annotation errors exist (LASLA tags fas/nefas as Fem). Number is only
    filled when absent.
    """
    lemma = (token.get("lemma") or "").lower()
    defaults = _INDECLINABLE_FEATURES.get(lemma)
    if not defaults:
        return
    for key, value in defaults.items():
        if key == "Gender" or key not in feats:
            feats[key] = value


def _fill_propn_gender(token: conllu.Token, feats: dict) -> None:
    """Fill missing Gender on PROPN from curated lookup.

    Modifies feats dict in place. Only fills when Gender is absent.
    Uses CURATED_PROPN_GENDER from harmonization/propn_gender.py.

    Coverage: ~32 high-frequency lemmas (biblical, mythological, geographic).
    Data-driven bootstrap for other lemmas is applied separately via
    build_bootstrap_lookup() at corpus combination time.

    Open issues (not yet covered):
    - 331 low-frequency lemmas (1-2 tokens each) with no Gender anywhere
    - Iphis is Masc in Ovid Met. 9 (son of Ligdus) but context-dependent
    - Hierosolyma is Fem/Neut split (27 Fem vs 39 Neut in corpus)
    """
    lemma = token.get("lemma") or ""
    gender = CURATED_PROPN_GENDER.get(lemma)
    if gender:
        feats["Gender"] = gender


## Deprel collapse mapping for cross-treebank harmonization (v3.9.0)
#
# Reduces 75 unique labels to ~41 by collapsing inconsistent subtypes.
#
# Tier 1: Rare/negligible labels (<60 tokens, 1-2 treebanks)
# Tier 2: High-impact collapses (inconsistent across treebanks)
# Tier 2b: Semi-mandatory/language-specific subtypes with poor cross-TB coverage
#
# NOT collapsed (Tier 3 — keep, attested in all 6 treebanks):
#   nsubj:pass, csubj:pass, aux:pass, advmod:neg,
#   advmod:emph, advmod:lmod, advmod:tmod, acl:relcl, advcl:abs,
#   advcl:cmp
DEPREL_COLLAPSE = {
    # === Tier 1: Rare / negligible (< 60 tokens, 1-2 treebanks) ===
    "advcl:relcl": "advcl",           # 36 tokens, CIRCSE only
    "ccomp:relcl": "ccomp",           # 50 tokens, CIRCSE only
    "cop:outer": "cop",               # 12 tokens, UDante only
    "csubj:cleft": "csubj",           # 7 tokens, UDante only
    "csubj:outer": "csubj",           # 2 tokens, UDante only
    "csubj:relcl": "csubj",           # 41 tokens, CIRCSE only
    "csubj:reported": "csubj",        # 20 tokens, UDante only
    "det:numgov": "det",              # 6 tokens, UDante/CIRCSE
    "dislocated:ccomp": "dislocated", # 2 tokens, UDante only
    "dislocated:obl": "dislocated",   # 4 tokens, UDante only
    "expl:pass": "nsubj:pass",        # 2 tokens, UDante only (reflexive passive)
    "flat:gov": "flat",               # 4 tokens, UDante/CIRCSE
    "flat:redup": "flat",             # 23 tokens, CIRCSE only
    "nmod:poss": "nmod",              # 1 token, UDante only
    "nsubj:cleft": "nsubj",           # 1 token, UDante only
    "obl:cmp": "obl",                 # 58 tokens, UDante/CIRCSE
    "orphan:missing": "orphan",       # 9 tokens, LLCT/CIRCSE
    "parataxis:rep": "parataxis",     # 5 tokens, PROIEL/ITTB (deprecated)
    "parataxis:reporting": "parataxis",  # 12 tokens, UDante/CIRCSE
    "xcomp:relcl": "xcomp",          # 1 token, CIRCSE only
    # === Tier 2: High-impact collapses (inconsistent across treebanks) ===
    # NOTE: obl:arg intentionally absent — v3.10+ assigns it from verb valency
    #   via reinstate_oblique_args() in the sentence-level post-processor.
    "xcomp:pred": "xcomp",           # 2,737 tokens; 3/6 treebank split
    "advcl:pred": "advcl",           # 1,729 tokens; 0.1-48.5% rate variation
    "dislocated:obj": "dislocated",   # 695 tokens; mainly LLCT
    "dislocated:nsubj": "dislocated", # 90 tokens; ITTB/LLCT/CIRCSE
    "dislocated:csubj": "dislocated", # 16 tokens; 3 treebanks
    "dislocated:advcl": "dislocated", # ITTB only
    "obl:lmod": "obl",               # 479 tokens; only UDante/CIRCSE
    "obl:tmod": "obl",               # 153 tokens; only 3 treebanks
    "flat:foreign": "flat",           # 437 tokens; only PROIEL/UDante
    "ccomp:reported": "ccomp",        # 171 tokens; only UDante/CIRCSE
    # === Tier 2b: Inconsistent cross-treebank coverage ===
    # NOTE: obl:agent intentionally absent — v3.10+ assigns it from structure
    #   (passive head + ab/a/abs ADP child + Abl case) via reinstate_oblique_args().
    "flat:name": "flat",             # 607 tokens; ITTB=0, LLCT=0 (4/6 only)
    "conj:expl": "conj",            # 983 tokens; PROIEL=5, LLCT=5 (4/6 negligible)
    "nsubj:outer": "nsubj",         # 227 tokens; CIRCSE=0, LLCT=0 (4/6 only)
    "compound": "flat",              # 3 tokens; ITTB only (0.001% of corpus)
    # NOTE: iobj intentionally absent — reinstate_oblique_args() is the sole
    #   authority for iobj: it demotes any source-native iobj (Pass 0, v3.10.12)
    #   and re-assigns it positively for double-accusative person-objects (Path A).
}


def normalize_deprel(token: conllu.Token) -> conllu.Token:
    """Normalize dependency relations for cross-treebank consistency.

    Applies deprel collapse mapping to reduce label noise:
    - Tier 1: Collapse 20 rare/negligible subtypes to base relations
    - Tier 2: Collapse inconsistent subtypes (xcomp:pred, advcl:pred, etc.)

    obl:arg, iobj, and obl:agent are intentionally NOT collapsed here
    (v3.10+); reinstate_oblique_args() is the sole authority for them,
    assigning from structural evidence in the sentence-level post-processor.
    For iobj this includes demoting any source-native label first (v3.10.12),
    so the relation is fully re-derived rather than trusted from the source.

    Preserves well-attested Tier 3 subtypes: nsubj:pass, csubj:pass,
    aux:pass, advmod:neg, acl:relcl, advcl:abs, advcl:cmp, etc.
    """
    deprel = token.get("deprel")
    if deprel and deprel in DEPREL_COLLAPSE:
        token["deprel"] = DEPREL_COLLAPSE[deprel]
    return token


#: Features rich_feats owns (Degree, PronType, NumType, AdvType).
_RICH_KEYS = {"Degree", "PronType", "NumType", "AdvType"}


def finalize_feats(token: conllu.Token) -> conllu.Token:
    """Rich features, then the FEATS policy, on the token's final UPOS.

    limit_features fills rich features for the UPOS it sees, but systematic
    harmonization (PROIEL omnis/totus ADJ -> DET) and the per-treebank UPOS rules and
    closed-class map (Perseus unus NUM -> DET, Harrington duo ADJ -> NUM) retag later,
    leaving features for the old tag. Re-derive them here from the current FEATS.
    """
    feats = dict(token.get("feats") or {})
    token["feats"] = {k: v for k, v in feats.items() if k not in _RICH_KEYS} or None
    apply_rich_feats(token, feats)
    return apply_feats_policy(token)


def apply_all_standardization(token: conllu.Token, treebank: str = "UNKNOWN",
                              feats_policy: bool = True) -> conllu.Token:
    """Apply all standardization transformations in sequence.

    Args:
        token: CoNLL-U token to process
        treebank: Source treebank name (for harmonization)
        feats_policy: finish FEATS here (finalize_feats, last step). Paths that retag
            UPOS after standardization pass False and call finalize_feats after the
            retag, so rich features and the policy see the final UPOS.

    Returns:
        Processed token with all standardization transformations applied
    """
    # Apply all transformations in order
    token = update_numbers(token)
    token = update_participles(token)
    token = update_sum(token)
    token = update_det(token)
    token = update_part(token)
    token = get_proper_noun(token)
    token = update_punct(token)
    token = norm_form(token)
    token = norm_nec(token)
    token = norm_ac(token)
    token = norm_au(token)
    token = norm_seu_neu(token)
    token = norm_short_adp(token)
    token = norm_caelum(token)
    token = norm_communis(token)
    token = norm_pronoun_lemmas(token)
    token = norm_defective_verbs(token)
    token = norm_greek(token)
    token = normalize_deprel(token)
    token = fill_deus_case(token)
    token = limit_features(token)
    token = fill_predictable_aspect(token)

    # v3.10.10 (guidelines §9): lemma data-quality repair — strip stray trailing
    # comma, then rewrite analytic prefix-hyphen VERB lemmas to the assimilated
    # 1sg-present solid form. Both mutate in place and fail closed.
    strip_lemma_comma(token)
    normalize_prefix_lemma(token)

    # v3.9.0: Systematic cross-treebank harmonization (Gamba/Zeman approach)
    if SYSTEMATIC_HARMONIZATION_AVAILABLE:
        token = apply_all_systematic_harmonization(token, treebank)

    # 0.4 (PJB 2026-10-13): one LatinCy FEATS convention per lemma/slot, last so
    # nothing above re-adds a feature it removes (see harmonize/feats_policy.py).
    if feats_policy:
        token = finalize_feats(token)

    return token
