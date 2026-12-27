#!/usr/bin/env python3
"""
Systematic cross-treebank harmonization for LatinCy v3.9.0.

Following Gamba & Zeman's methodology: category-level systematization
rather than word-by-word decisions.

References:
- Gamba & Zeman morphological harmonization scripts
- UD Latin guidelines
- GAMBA-ZEMAN-HARMONIZATION-ANALYSIS.md
"""

from typing import Optional
import conllu


# =============================================================================
# CATEGORY 1: PRONOUNS (Systematic PRON Assignment)
# =============================================================================

def harmonize_indefinite_pronouns(token: conllu.Token, treebank: str) -> conllu.Token:
    """
    Systematically harmonize indefinite pronouns to PRON.

    Based on Gamba/Zeman line 186:
    if node.lemma in ['nihil', 'aliquis', 'nemo', 'ecquis', 'quisquis'] and node.upos == 'DET':
        node.upos = 'PRON'

    Rationale:
    - These are substantive indefinite pronouns, not determiners
    - Can stand alone as arguments: "nihil video" (I see nothing)
    - Cross-treebank data shows PROIEL/Perseus tag as ADJ/NOUN (incorrect)
    - Modern treebanks (CIRCSE, UDante) consistently use PRON

    Data evidence:
    - nihil (1,014 instances): PROIEL 93% ADJ, Perseus 83% NOUN → should be PRON
    - nemo (265 instances): PROIEL 95% ADJ, Perseus 91% NOUN → should be PRON
    - aliquis (2,412 instances): PROIEL 68% ADJ → should be PRON (substantive use)
    - quisquis (259 instances): CIRCSE 98% DET → should be PRON

    Note: aliquis is handled separately with context-awareness (see below).
    """
    lemma = token.get("lemma")
    upos = token.get("upos")

    # Core indefinite pronouns that are ALWAYS PRON
    if lemma in ['nihil', 'nemo', 'ecquis', 'quisquis']:
        if upos in ['DET', 'ADJ', 'NOUN']:
            token["upos"] = "PRON"
            token["xpos"] = "pronoun"

    return token


def harmonize_aliquis_context(token: conllu.Token, treebank: str) -> conllu.Token:
    """
    Context-aware harmonization for aliquis/aliqui.

    Based on Gamba/Zeman lines 200-204:
    if node.lemma in ['aliquis', 'quis'] and node.upos == 'DET':
        if node.parent.upos == 'NOUN':
            node.lemma = node.lemma[:-1]  # aliquis → aliqui (attributive)
        else:
            node.upos = 'PRON'  # substantive use

    Rationale:
    - aliquis (substantive): "aliquis venit" = "someone came" → PRON
    - aliqui (attributive): "aliqui homo" = "some person" → lemma adjustment
    - PROIEL incorrectly tags substantive aliquis as ADJ

    Data evidence:
    - aliquis: 2,412 instances, PROIEL 68% ADJ → should be PRON
    - aliqui: 2,144 instances, LLCT 100% PRON (outlier), others DET (correct)

    Decision:
    - aliquis + substantive (not modifying noun) → PRON
    - aliquis + ADJ/NOUN tag → force PRON (PROIEL error)
    - aliqui stays as-is (DET when attributive)
    """
    lemma = token.get("lemma")
    upos = token.get("upos")

    if lemma == 'aliquis':
        # Force PRON for substantive use (fixes PROIEL ADJ error)
        if upos in ['ADJ', 'DET']:
            token["upos"] = "PRON"
            token["xpos"] = "pronoun"

    # aliqui: Only fix LLCT's PRON → DET
    elif lemma == 'aliqui':
        if upos == 'PRON' and treebank == 'LLCT':
            token["upos"] = "DET"
            token["xpos"] = "pronoun"  # Keep as pronoun in xpos

    return token


def harmonize_personal_pronouns(token: conllu.Token, treebank: str) -> conllu.Token:
    """
    Harmonize personal pronoun lemmas and ensure PRON tag.

    Based on Gamba/Zeman lines 122-123, 216-228:
    - se (reflexive) → lemma 'sui'
    - All personal pronouns → PRON (never ADJ)

    Data evidence:
    - se (3,107 instances): UDante tags 100% as X → should be PRON

    Lemma standardization:
    - se → sui (reflexive pronoun lemma is sui in Latin)
    """
    lemma = token.get("lemma")
    upos = token.get("upos")

    # Fix se → sui lemma
    if lemma == 'se' and upos in ['PRON', 'X']:
        token["lemma"] = "sui"
        if upos == 'X':
            token["upos"] = "PRON"
            token["xpos"] = "pronoun"

    # Ensure personal pronouns are PRON
    if lemma in ['ego', 'tu', 'sui', 'nos', 'uos', 'is']:
        if upos != 'PRON':
            token["upos"] = "PRON"
            token["xpos"] = "pronoun"

    # Fill Person on personal pronouns when the source omits it. The Perseus
    # postag (Harrington) leaves position 1 blank for ego/tu/sui/nos/uos, but
    # every gold treebank and LASLA marks Person 100%. Person by lemma is
    # unambiguous: ego/nos=1, tu/uos=2, sui=3. 'is' is excluded — LASLA leaves
    # Person off the anaphoric 'is', so filling it would diverge from LASLA.
    person = _PERSONAL_PRONOUN_PERSON.get(token.get("lemma"))
    if person is not None:
        if token.get("feats") is None:
            token["feats"] = {}
        token["feats"].setdefault("Person", person)

    return token


# ego/nos = 1st, tu/uos = 2nd, sui (reflexive) = 3rd. 'is' deliberately absent
# (LASLA convention marks no Person on anaphoric 'is').
_PERSONAL_PRONOUN_PERSON = {
    "ego": "1", "nos": "1",
    "tu": "2", "uos": "2",
    "sui": "3",
}


# =============================================================================
# CATEGORY 2: DETERMINERS (Systematic DET Assignment)
# =============================================================================

def harmonize_indefinite_determiners(token: conllu.Token, treebank: str) -> conllu.Token:
    """
    Systematically harmonize indefinite determiners to DET.

    Based on Gamba/Zeman lines 281-288:
    Large list of indefinite determiners that should be DET, not PRON/ADJ/NUM

    Data evidence:
    - reliquus (210 instances): ITTB 71% PRON → should be DET
    - quisquam (161 instances): CIRCSE/ITTB PRON → should be DET

    Note: unus is intentionally EXCLUDED - it has legitimate NUM/DET variation.
    """
    lemma = token.get("lemma")
    upos = token.get("upos")

    # Indefinite determiners (excluding unus - see validation report)
    indefinite_dets = [
        'aliquot', 'quidam', 'quivis', 'nullus', 'nonnullus', 'aliqui',
        'quilibet', 'ullus', 'plures', 'complures', 'quamplures',
        'quisque', 'paucus', 'reliquus', 'plerusque', 'quisquam', 'quispiam'
    ]

    if lemma in indefinite_dets:
        if upos in ['PRON', 'ADJ', 'NUM']:
            token["upos"] = "DET"
            token["xpos"] = "pronoun"
            # Fix deprel if needed
            if token.get("deprel") == "nummod":
                token["deprel"] = "det"

    return token


def harmonize_totality_determiners(token: conllu.Token, treebank: str) -> conllu.Token:
    """
    Systematically harmonize totality determiners to DET.

    Based on Gamba/Zeman lines 291-292:
    elif node.lemma in ['omnis', 'totus', 'ambo', 'cunctus', 'unusquisque', 'uniuersus']:
        node.feats['PronType'] = 'Tot'

    Data evidence:
    - uniuersus (192 instances): CIRCSE 100% ADJ → should be DET
    - ambo (123 instances): ITTB 86% NOUN → should be DET
    """
    lemma = token.get("lemma")
    upos = token.get("upos")

    totality_dets = ['omnis', 'totus', 'ambo', 'cunctus', 'unusquisque', 'uniuersus']

    if lemma in totality_dets:
        if upos in ['PRON', 'ADJ', 'NOUN']:
            token["upos"] = "DET"
            token["xpos"] = "pronoun"

    return token


def harmonize_demonstratives(token: conllu.Token, treebank: str) -> conllu.Token:
    """
    Harmonize demonstrative pronouns/determiners.

    Based on Gamba/Zeman:
    - lines 198-199: 'is' as ADJ → PRON (when pronoun)
    - lines 297-299: Demonstrative list

    Note: Demonstratives can be PRON (substantive) or DET (attributive).
    This is legitimate variation - we only fix clear errors (ADJ tagging).
    """
    lemma = token.get("lemma")
    upos = token.get("upos")

    # Fix 'is' tagged as ADJ → should be PRON or DET
    if lemma == 'is' and upos == 'ADJ':
        # Default to PRON for substantive use
        # Context-aware refinement could check if modifying noun → DET
        token["upos"] = "PRON"
        token["xpos"] = "pronoun"

    return token


# =============================================================================
# CATEGORY 3: PARTICLES & FUNCTION WORDS
# =============================================================================

def harmonize_discourse_particles(token: conllu.Token, treebank: str) -> conllu.Token:
    """
    Systematically harmonize discourse particles to PART.

    Based on:
    - Gamba/Zeman line 209: autem CCONJ → PART
    - Our validation: autem, igitur need PART

    Data-driven particle list (v3.9.0 audit):
    - autem: 99.9% discourse deprel → PART ✓
    - igitur: 99.7% discourse → PART ✓
    - enim: 99.9% discourse → PART ✓
    - uero: 98.4% discourse → PART ✓
    - quidem: 92.8% discourse → PART ✓

    EXCLUDED (genuinely adverbial per data):
    - etiam: 97.9% advmod (2,585/2,641) → stays ADV
    - tamen: 92.5% advmod (1,179/1,274) → stays ADV
    """
    lemma = token.get("lemma")
    upos = token.get("upos")

    discourse_particles = ['autem', 'igitur', 'enim', 'uero', 'quidem']

    if lemma in discourse_particles:
        if upos in ['CCONJ', 'ADV']:
            token["upos"] = "PART"
            token["xpos"] = "particle"
            # Set discourse deprel if currently cc
            if token.get("deprel") == "cc":
                token["deprel"] = "discourse"

    return token


# =============================================================================
# CATEGORY 4: FUNCTION WORD UPOS (neque, ne)
# =============================================================================

def harmonize_neque(token: conllu.Token, treebank: str) -> conllu.Token:
    """
    Harmonize 'neque' UPOS across treebanks.

    Data audit (v3.9.0): 1,794 total tokens
    - PROIEL: ADV=68, CCONJ=0 (100% ADV — clear outlier)
    - ITTB: ADV=327, CCONJ=1059 (24% ADV — may be legitimate variation)
    - CIRCSE: CCONJ=124 (100%)
    - Perseus: CCONJ=58 (100%)
    - UDante: CCONJ=157 (100%)

    Decision: Fix PROIEL only (ADV→CCONJ). PROIEL has zero CCONJ for neque,
    which is clearly a tagset limitation (PROIEL's conversion didn't produce
    CCONJ for this lemma). ITTB's 24% ADV may reflect legitimate adverbial
    uses in scholastic Latin — leave untouched.

    Impact: 68 tokens changed.
    """
    if token.get("lemma") == "neque" and treebank == "PROIEL":
        if token.get("upos") == "ADV":
            token["upos"] = "CCONJ"
            token["xpos"] = "conjunction"
    return token


# =============================================================================
# CATEGORY 5: AUXILIARY RESTRICTION
# =============================================================================

def harmonize_aux_restriction(token: conllu.Token, treebank: str) -> conllu.Token:
    """
    Restrict AUX tag to 'sum' lemma only.

    UD Latin documentation: only 'sum' functions as primary auxiliary.
    Modal verbs are NOT auxiliaries in Latin UD.

    Data audit (v3.9.0):
    - habeo: LLCT AUX=14, VERB=994. All others: 0 AUX.
    - No other non-sum AUX found in audit.

    Decision: Any non-sum token tagged AUX → VERB. This catches:
    - LLCT habeo AUX (14 tokens, periphrastic construction)
    - Any other non-standard AUX usage

    Note: 'eo' (iri) is handled separately by harmonize_iri_aux with
    deprel-based context awareness.

    Impact: ~14 tokens changed.
    """
    lemma = token.get("lemma")
    upos = token.get("upos")

    if upos != "AUX":
        return token

    # Only sum (and eo/iri, handled elsewhere) should be AUX at all.
    if lemma not in ("sum", "eo"):
        token["upos"] = "VERB"
        token["xpos"] = "verb"
        return token

    # 'sum' stays AUX whatever its deprel (LatinCy policy, release 0.4; a documented
    # departure from UD Latin's existential-sum=VERB). The former clause-heading
    # -> VERB rule tracked each source's cop-vs-head convention, not usage
    # (clause-heading share: perseus 0.3% ... harrington 32.7%), and could not
    # apply to LASLA (no trees), so the same construction got AUX in one source
    # and VERB in another. 'eo' is left to harmonize_iri_aux.
    return token


# =============================================================================
# CATEGORY 6: VERB FORMS (iri context-aware)
# =============================================================================

def harmonize_iri_aux(token: conllu.Token, treebank: str) -> conllu.Token:
    """
    Context-aware harmonization for 'iri' (passive infinitive of eo).

    Retained from previous harmonization - model for context-aware rules.
    """
    if token.get("lemma") == "eo" and token.get("form") == "iri":
        deprel = token.get("deprel", "")
        if deprel == "aux:pass" and token.get("upos") != "AUX":
            token["upos"] = "AUX"
        elif deprel in ["csubj", "xcomp"] and token.get("upos") != "VERB":
            token["upos"] = "VERB"
    return token


# =============================================================================
# CATEGORY 7: MORPH FEATURE HARMONIZATION (LASLA conventions)
# =============================================================================

# Hardcoded sum forms — sum is a closed, finite paradigm.
# Features: Aspect, Mood, Number, Person, Tense, VerbForm=Fin
# Applied to ITTB AUX tokens that are missing these features.
SUM_FORM_FEATURES = {
    # Present Indicative (Aspect=Imp)
    "sum":    {"Aspect": "Imp", "Mood": "Ind", "Number": "Sing", "Person": "1", "Tense": "Pres"},
    "es":     {"Aspect": "Imp", "Mood": "Ind", "Number": "Sing", "Person": "2", "Tense": "Pres"},
    "est":    {"Aspect": "Imp", "Mood": "Ind", "Number": "Sing", "Person": "3", "Tense": "Pres"},
    "sumus":  {"Aspect": "Imp", "Mood": "Ind", "Number": "Plur", "Person": "1", "Tense": "Pres"},
    "estis":  {"Aspect": "Imp", "Mood": "Ind", "Number": "Plur", "Person": "2", "Tense": "Pres"},
    "sunt":   {"Aspect": "Imp", "Mood": "Ind", "Number": "Plur", "Person": "3", "Tense": "Pres"},
    # Imperfect Indicative (Aspect=Imp)
    "eram":   {"Aspect": "Imp", "Mood": "Ind", "Number": "Sing", "Person": "1", "Tense": "Past"},
    "eras":   {"Aspect": "Imp", "Mood": "Ind", "Number": "Sing", "Person": "2", "Tense": "Past"},
    "erat":   {"Aspect": "Imp", "Mood": "Ind", "Number": "Sing", "Person": "3", "Tense": "Past"},
    "eramus": {"Aspect": "Imp", "Mood": "Ind", "Number": "Plur", "Person": "1", "Tense": "Past"},
    "eratis": {"Aspect": "Imp", "Mood": "Ind", "Number": "Plur", "Person": "2", "Tense": "Past"},
    "erant":  {"Aspect": "Imp", "Mood": "Ind", "Number": "Plur", "Person": "3", "Tense": "Past"},
    # Future Indicative (Aspect=Imp)
    "ero":    {"Aspect": "Imp", "Mood": "Ind", "Number": "Sing", "Person": "1", "Tense": "Fut"},
    "eris":   {"Aspect": "Imp", "Mood": "Ind", "Number": "Sing", "Person": "2", "Tense": "Fut"},
    "erit":   {"Aspect": "Imp", "Mood": "Ind", "Number": "Sing", "Person": "3", "Tense": "Fut"},
    "erimus": {"Aspect": "Imp", "Mood": "Ind", "Number": "Plur", "Person": "1", "Tense": "Fut"},
    "eritis": {"Aspect": "Imp", "Mood": "Ind", "Number": "Plur", "Person": "2", "Tense": "Fut"},
    "erunt":  {"Aspect": "Imp", "Mood": "Ind", "Number": "Plur", "Person": "3", "Tense": "Fut"},
    # Perfect Indicative (Aspect=Perf)
    "fui":      {"Aspect": "Perf", "Mood": "Ind", "Number": "Sing", "Person": "1", "Tense": "Past"},
    "fuisti":   {"Aspect": "Perf", "Mood": "Ind", "Number": "Sing", "Person": "2", "Tense": "Past"},
    "fuit":     {"Aspect": "Perf", "Mood": "Ind", "Number": "Sing", "Person": "3", "Tense": "Past"},
    "fuimus":   {"Aspect": "Perf", "Mood": "Ind", "Number": "Plur", "Person": "1", "Tense": "Past"},
    "fuistis":  {"Aspect": "Perf", "Mood": "Ind", "Number": "Plur", "Person": "2", "Tense": "Past"},
    "fuerunt":  {"Aspect": "Perf", "Mood": "Ind", "Number": "Plur", "Person": "3", "Tense": "Past"},
    "fuere":    {"Aspect": "Perf", "Mood": "Ind", "Number": "Plur", "Person": "3", "Tense": "Past"},
    # Pluperfect Indicative (Aspect=Perf, Tense=Pqp per LASLA)
    "fueram":   {"Aspect": "Perf", "Mood": "Ind", "Number": "Sing", "Person": "1", "Tense": "Pqp"},
    "fueras":   {"Aspect": "Perf", "Mood": "Ind", "Number": "Sing", "Person": "2", "Tense": "Pqp"},
    "fuerat":   {"Aspect": "Perf", "Mood": "Ind", "Number": "Sing", "Person": "3", "Tense": "Pqp"},
    "fueramus": {"Aspect": "Perf", "Mood": "Ind", "Number": "Plur", "Person": "1", "Tense": "Pqp"},
    "fueratis": {"Aspect": "Perf", "Mood": "Ind", "Number": "Plur", "Person": "2", "Tense": "Pqp"},
    "fuerant":  {"Aspect": "Perf", "Mood": "Ind", "Number": "Plur", "Person": "3", "Tense": "Pqp"},
    # Future Perfect Indicative (Aspect=Perf)
    # NOTE: fuerit/fueris/fuerint are ambiguous (FutPerf Ind vs Perf Sub).
    # LASLA data: ~527 Sub vs ~129 Ind. We use majority class (Perf Sub) below.
    # Only unambiguous future perfect forms listed here.
    "fuero":    {"Aspect": "Perf", "Mood": "Ind", "Number": "Sing", "Person": "1", "Tense": "Fut"},
    "fuerimus": {"Aspect": "Perf", "Mood": "Ind", "Number": "Plur", "Person": "1", "Tense": "Fut"},
    "fueritis": {"Aspect": "Perf", "Mood": "Ind", "Number": "Plur", "Person": "2", "Tense": "Fut"},
    # Present Subjunctive (Aspect=Imp)
    "sim":    {"Aspect": "Imp", "Mood": "Sub", "Number": "Sing", "Person": "1", "Tense": "Pres"},
    "sis":    {"Aspect": "Imp", "Mood": "Sub", "Number": "Sing", "Person": "2", "Tense": "Pres"},
    "sit":    {"Aspect": "Imp", "Mood": "Sub", "Number": "Sing", "Person": "3", "Tense": "Pres"},
    "simus":  {"Aspect": "Imp", "Mood": "Sub", "Number": "Plur", "Person": "1", "Tense": "Pres"},
    "sitis":  {"Aspect": "Imp", "Mood": "Sub", "Number": "Plur", "Person": "2", "Tense": "Pres"},
    "sint":   {"Aspect": "Imp", "Mood": "Sub", "Number": "Plur", "Person": "3", "Tense": "Pres"},
    # Imperfect Subjunctive (Aspect=Imp)
    "essem":  {"Aspect": "Imp", "Mood": "Sub", "Number": "Sing", "Person": "1", "Tense": "Past"},
    "esses":  {"Aspect": "Imp", "Mood": "Sub", "Number": "Sing", "Person": "2", "Tense": "Past"},
    "esset":  {"Aspect": "Imp", "Mood": "Sub", "Number": "Sing", "Person": "3", "Tense": "Past"},
    "essemus": {"Aspect": "Imp", "Mood": "Sub", "Number": "Plur", "Person": "1", "Tense": "Past"},
    "essetis": {"Aspect": "Imp", "Mood": "Sub", "Number": "Plur", "Person": "2", "Tense": "Past"},
    "essent":  {"Aspect": "Imp", "Mood": "Sub", "Number": "Plur", "Person": "3", "Tense": "Past"},
    # Perfect Subjunctive (Aspect=Perf)
    "fuerim":   {"Aspect": "Perf", "Mood": "Sub", "Number": "Sing", "Person": "1", "Tense": "Past"},
    "fueris":   {"Aspect": "Perf", "Mood": "Sub", "Number": "Sing", "Person": "2", "Tense": "Past"},
    "fuerit":   {"Aspect": "Perf", "Mood": "Sub", "Number": "Sing", "Person": "3", "Tense": "Past"},
    "fuerimus": {"Aspect": "Perf", "Mood": "Sub", "Number": "Plur", "Person": "1", "Tense": "Past"},
    "fueritis": {"Aspect": "Perf", "Mood": "Sub", "Number": "Plur", "Person": "2", "Tense": "Past"},
    "fuerint":  {"Aspect": "Perf", "Mood": "Sub", "Number": "Plur", "Person": "3", "Tense": "Past"},
    # Pluperfect Subjunctive (Aspect=Perf, Tense=Pqp per LASLA)
    "fuissem":  {"Aspect": "Perf", "Mood": "Sub", "Number": "Sing", "Person": "1", "Tense": "Pqp"},
    "fuisses":  {"Aspect": "Perf", "Mood": "Sub", "Number": "Sing", "Person": "2", "Tense": "Pqp"},
    "fuisset":  {"Aspect": "Perf", "Mood": "Sub", "Number": "Sing", "Person": "3", "Tense": "Pqp"},
    "fuissemus": {"Aspect": "Perf", "Mood": "Sub", "Number": "Plur", "Person": "1", "Tense": "Pqp"},
    "fuissetis": {"Aspect": "Perf", "Mood": "Sub", "Number": "Plur", "Person": "2", "Tense": "Pqp"},
    "fuissent":  {"Aspect": "Perf", "Mood": "Sub", "Number": "Plur", "Person": "3", "Tense": "Pqp"},
}


def harmonize_morph_features(token: conllu.Token, treebank: str) -> conllu.Token:
    """Enforce LASLA morph conventions across all treebanks."""
    feats = token.get("feats")
    if not feats:
        return token

    # Rule 1: Strip Tense from non-finite VerbForms
    vf = feats.get("VerbForm")
    if vf and vf != "Fin" and "Tense" in feats:
        del feats["Tense"]

    # Rule 2: Fix Aspect=Perf + Tense=Pres → Tense=Past (UDante bug)
    if feats.get("Aspect") == "Perf" and feats.get("Tense") == "Pres":
        feats["Tense"] = "Past"

    # Rule 3: Standardize AUX (sum) features to LASLA convention
    # ITTB strips Tense/Mood/Person/Aspect from 17K AUX tokens (keeps only Number|VerbForm=Fin)
    # PROIEL adds Voice=Act which LASLA omits (sum is intransitive copula, Voice N/A)
    # Fix: restore from lookup if missing, strip Voice from all AUX
    if token.get("upos") == "AUX":
        feats.pop("Voice", None)  # LASLA convention: no Voice on sum
        if feats.get("VerbForm") == "Fin" and "Tense" not in feats:
            form = (token.get("form") or "").lower()
            if form in SUM_FORM_FEATURES:
                feats.update(SUM_FORM_FEATURES[form])

    return token


# =============================================================================
# MAIN ORCHESTRATION
# =============================================================================

def apply_all_systematic_harmonization(token: conllu.Token, treebank: str) -> conllu.Token:
    """
    Apply all systematic harmonization rules.

    Order matters:
    1. Pronouns first (most specific)
    2. Determiners second
    3. Particles third
    4. Function word UPOS (neque)
    5. Auxiliary restriction (before iri check)
    6. Verb forms last (iri context-aware)
    """
    if not isinstance(token.get("id"), int):
        return token  # Skip multiword tokens

    # Category 1: Pronouns
    token = harmonize_indefinite_pronouns(token, treebank)
    token = harmonize_aliquis_context(token, treebank)
    token = harmonize_personal_pronouns(token, treebank)

    # Category 2: Determiners
    token = harmonize_indefinite_determiners(token, treebank)
    token = harmonize_totality_determiners(token, treebank)
    token = harmonize_demonstratives(token, treebank)

    # Category 3: Particles
    token = harmonize_discourse_particles(token, treebank)

    # Category 4: Function word UPOS
    token = harmonize_neque(token, treebank)

    # Category 5: Auxiliary restriction (must come before iri)
    token = harmonize_aux_restriction(token, treebank)

    # Category 6: Verb forms (iri context-aware, after aux restriction)
    token = harmonize_iri_aux(token, treebank)

    # Category 7: Morph feature harmonization (LASLA conventions)
    token = harmonize_morph_features(token, treebank)

    return token


# Statistics tracking
harmonization_stats = {
    "indefinite_pronouns": {"changed": 0, "total": 0},
    "aliquis": {"changed": 0, "total": 0},
    "personal_pronouns": {"changed": 0, "total": 0},
    "indefinite_determiners": {"changed": 0, "total": 0},
    "totality_determiners": {"changed": 0, "total": 0},
    "demonstratives": {"changed": 0, "total": 0},
    "discourse_particles": {"changed": 0, "total": 0},
    "iri": {"changed": 0, "total": 0},
}


def get_harmonization_report() -> str:
    """Generate a report of systematic harmonization changes."""
    report = ["Systematic Harmonization Changes Applied:", "=" * 60]

    categories = {
        "PRONOUNS": ["indefinite_pronouns", "aliquis", "personal_pronouns"],
        "DETERMINERS": ["indefinite_determiners", "totality_determiners", "demonstratives"],
        "PARTICLES": ["discourse_particles"],
        "VERB FORMS": ["iri"],
    }

    for category, items in categories.items():
        report.append(f"\n{category}:")
        for item in items:
            stats = harmonization_stats.get(item, {"changed": 0, "total": 0})
            if stats["total"] > 0:
                pct = stats["changed"] / stats["total"] * 100
                report.append(f"  {item:25s}: {stats['changed']:5d}/{stats['total']:5d} changed ({pct:5.1f}%)")

    return "\n".join(report)
