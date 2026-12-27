"""Second-pass XPOS expansion for Latin UD treebanks.

Overlays functional-distributional subcategories onto the base XPOS tags
assigned by normalize_xpos(). Runs AFTER all harmonization is complete,
using fully normalized {UPOS, FEATS, LEMMA, DEPREL}.

Phase 1: Verb subcategories (verb/deponent, verb/semideponent, verb/impersonal)
Phase 2: Preposition governed case (preposition/accusative, preposition/ablative, etc.)

Design principles (from proposal):
- Full English words, slash-delimited: verb/deponent not VD
- Suppletive, not duplicative: encodes info FEATS cannot express
- Progressive: refines existing tags, doesn't replace them

Lemma lists are starter inventories drawn from LASLA, Allen & Greenough,
and standard grammars. All lemmas are in u-space (v->u, j->i) to match
pipeline normalization.
"""

from typing import Union
import conllu


# =============================================================================
# PHASE 1: VERB SUBCATEGORIES
# =============================================================================

# Deponent verbs: passive morphology, active syntax.
# Source: LASLA corpus, Whitaker's WORDS, Allen & Greenough section 190.
# Consolidated across all conjugations, deduplicated.
DEPONENT_VERBS = frozenset({
    # 1st conjugation (-ari)
    "admiror", "adulor", "aerumnor", "aemulor", "altercor", "amplector",
    "ancillor", "arbitror", "architector", "assentor", "auspicor",
    "auxilior", "auocor", "bacchor", "calumnior", "causor", "celor",
    "cogitor", "comitor", "commentor", "comminiscor", "comprecor",
    "conor", "contemplor", "conuiuor", "criminor", "cunctor", "demiror",
    "depopulor", "deprecor", "detestor", "dignor", "dominor", "eluctor",
    "emulor", "epulor", "exhereditor", "exsecror", "fabricor", "fabulor",
    "faneror", "for", "frustror", "furor", "glorior", "gratulor",
    "hortor", "hospitior", "imitor", "immoror", "imprecor", "indignor",
    "insidior", "interpretor", "iocor", "irascor", "laetor", "lamentor",
    "latrocinor", "luctor", "machinor", "meditor", "mercor", "metor",
    "minitor", "minor", "miror", "misereor", "moderor", "modulor",
    "moror", "mutuor", "negotior", "nidulor", "nugor",
    "obstetricor", "obtrector", "ominor", "opinor", "oscitor", "osculor",
    "pabulor", "palor", "parasitor", "peregrinor", "periclitor",
    "philosophor", "pigneror", "populor", "praedor", "precor",
    "prosternor", "ratiocinor", "rimor", "rusticor", "sciscitor",
    "scrutor", "sector", "sermocinor", "solor", "spatior", "speculor",
    "stipulor", "stomachor", "suffragor", "suspicor", "testificor",
    "testor", "tumultuor", "tutor", "uador", "uagor", "ueneror",
    "uersor", "uociferor",
    # 2nd conjugation (-eri)
    "confiteor", "fateor", "liceor", "mereor", "polliceor", "profiteor",
    "reor", "tueor", "uereor",
    # 3rd conjugation (-i)
    "adipiscor", "complector", "consequor", "defungor", "egredior",
    "eloquor", "experior", "fruor", "fungor", "gradior", "labor",
    "loquor", "morior", "nanciscor", "nascor", "nitor", "obliuiscor",
    "obsequor", "paciscor", "pascor", "patior", "perfruor", "perfungor",
    "persequor", "plector", "proficiscor", "queror", "reminiscor",
    "reuertor", "ringor", "sequor", "ulciscor", "utor", "uescor",
    # 4th conjugation (-iri)
    "assentior", "blandior", "largior", "metior", "molior", "opperior",
    "ordior", "orior", "partior", "potior", "sortior",
})

# Semi-deponent verbs: active infectum, deponent perfectum.
# Source: Allen & Greenough section 192.
# Essentially complete list.
SEMIDEPONENT_VERBS = frozenset({
    "audeo",     # dare
    "fido",      # trust
    "gaudeo",    # rejoice
    "soleo",     # be accustomed
    "confido",   # trust fully
    "diffido",   # distrust
})

# Impersonal verbs: no nominative subject, 3sg only.
# Source: Allen & Greenough sections 207-208.
# See also: lemmatization-guidelines.qmd §Impersonal Verbs.
#
# CONSERVATIVE LIST: Only includes verbs whose primary use is impersonal.
# Verbs with both personal and impersonal uses (placeo, fugio, accido,
# contingo, appareo, consto, praesto, fallo, euenio, attineo, iuuo,
# intersum) are EXCLUDED because their lemma is the 1sg personal form
# and tagging all instances as impersonal would be wrong. These may be
# added later with context-aware disambiguation.
#
# LEMMA CONVENTIONS — two groups exist in the treebank data:
#
# 1. Defective impersonals: lemma = 3sg form (no 1sg exists)
#    taedet, piget, licet, oportet, libet, decet, etc.
#
# 2. Semi-impersonals: lemma = standard -eo/-or form
#    paeniteo (not paenitet) — personal participle paenitens is common
#    pudeo (not pudet) — personal participle pudens, passive pudendus
#    misereor (not miseret) — deponent with personal forms (miserere, etc.)
#
# This set must match BOTH conventions to catch all impersonal tokens.
IMPERSONAL_VERBS = frozenset({
    # Defective impersonals: 3sg-as-lemma (no 1sg citation form exists)
    "taedet",    # it wearies
    "piget",     # it irks
    "decet",     # it is fitting
    "dedecet",   # it is unfitting
    "licet",     # it is permitted
    "libet",     # it is pleasing
    "oportet",   # it is necessary
    "refert",    # it matters (distinct from refero "I bring back")
    # Semi-impersonals: standard verbal lemma (personal forms exist)
    "paeniteo",  # it causes regret (lemma in LASLA, PROIEL, ITTB, etc.)
    "pudeo",     # it causes shame (lemma in LASLA, CIRCSE, ITTB, etc.)
    "misereor",  # it causes pity (deponent; lemma in all treebanks)
    # Compound impersonals
    "pertaedet", # it thoroughly wearies (LASLA, 10 tokens)
    "dispudet",  # it greatly shames (LASLA/UDante, rare)
    "depudet",   # it greatly shames (LASLA, rare)
    # Stray variant lemmas (few tokens, pending lemma harmonization)
    "paenitet",  # variant for paeniteo (UDante, ~2 tokens)
    "pudet",     # variant for pudeo (PROIEL, ~1 token)
    "liceo",     # variant for licet (LASLA/PROIEL, ~11 tokens)
})


# =============================================================================
# PHASE 2: PREPOSITION GOVERNED CASE
# =============================================================================

# Maps preposition lemma -> XPOS tag encoding governed case.
# Source: Allen & Greenough sections 220-221, validated against corpus data.
# All lemmas in u-space (v->u, j->i).
#
# Prepositions not in this table keep the base "preposition" XPOS.
# This includes rare/dubious items, treebank-specific oddities (da, desub
# from LLCT), and words that are arguably adverbs tagged ADP in some
# treebanks (usque, foras, recta).
PREPOSITION_GOVERNED_CASE = {
    # --- Accusative only ---
    "ad":        "preposition/accusative",
    "aduersus":  "preposition/accusative",
    "aduersum":  "preposition/accusative",
    "ante":      "preposition/accusative",
    "apud":      "preposition/accusative",
    "circa":     "preposition/accusative",
    "circum":    "preposition/accusative",
    "circiter":  "preposition/accusative",
    "cis":       "preposition/accusative",
    "citra":     "preposition/accusative",
    "contra":    "preposition/accusative",
    "erga":      "preposition/accusative",
    "extra":     "preposition/accusative",
    "infra":     "preposition/accusative",
    "inter":     "preposition/accusative",
    "intra":     "preposition/accusative",
    "iuxta":     "preposition/accusative",
    "ob":        "preposition/accusative",
    "penes":     "preposition/accusative",
    "per":       "preposition/accusative",
    "pone":      "preposition/accusative",
    "post":      "preposition/accusative",
    "praeter":   "preposition/accusative",
    "prope":     "preposition/accusative",
    "propius":   "preposition/accusative",
    "propter":   "preposition/accusative",
    "secundum":  "preposition/accusative",
    "supra":     "preposition/accusative",
    "trans":     "preposition/accusative",
    "ultra":     "preposition/accusative",
    "uersus":    "preposition/accusative",
    "usque":     "preposition/accusative",   # "all the way to" + acc
    "adusque":   "preposition/accusative",   # compound ad + usque
    "pridie":    "preposition/accusative",   # "the day before" + acc
    "secus":     "preposition/accusative",   # "beside" + acc
    # --- Ablative only ---
    "a":         "preposition/ablative",
    "ab":        "preposition/ablative",
    "absque":    "preposition/ablative",
    "abusque":   "preposition/ablative",     # compound ab + usque
    "coram":     "preposition/ablative",
    "cum":       "preposition/ablative",
    "da":        "preposition/ablative",     # Late Latin (LLCT), variant of de
    "de":        "preposition/ablative",
    "desub":     "preposition/ablative",     # Late Latin (LLCT), "from under"
    "e":         "preposition/ablative",
    "ex":        "preposition/ablative",
    "palam":     "preposition/ablative",
    "prae":      "preposition/ablative",
    "pro":       "preposition/ablative",
    "sine":      "preposition/ablative",
    "tenus":     "preposition/ablative",     # also gen. in some authors; abl default
    "excepto":   "preposition/ablative",     # "except" + abl (LLCT)
    # --- Rare/archaic prepositions (LASLA) ---
    "insuper":   "preposition/accusative",   # "on top of" + acc
    "proxime":   "preposition/accusative",   # "nearest to" + acc
    "supera":    "preposition/accusative",   # variant of super + acc
    "intus":     "preposition/ablative",     # "within" + abl (when ADP)
    "simul":     "preposition/ablative",     # "together with" + abl (when ADP)
    "seorsum":   "preposition/ablative",     # "apart from" + abl (when ADP)
    # --- Postpositions (follow their governed noun) ---
    "ergo":      "postposition/genitive",    # "on account of" + gen (archaic)
    "fine":      "postposition/genitive",    # "at the end of" + gen
    # --- Dual-case (resolved to specific case by refine_xpos_sentence;
    #     falls back to plain "preposition" if unresolvable) ---
    "in":        "preposition",
    "sub":       "preposition",
    "subter":    "preposition",
    "super":     "preposition",
    "clam":      "preposition",
}


def refine_xpos(token: Union[conllu.Token, dict]) -> Union[conllu.Token, dict]:
    """Refine XPOS tag based on fully harmonized token data.

    Second-pass overlay that runs after all UPOS/XPOS harmonization.
    Only modifies XPOS; never touches UPOS, FEATS, or DEPREL.

    Args:
        token: Fully harmonized CoNLL-U token (or plain dict for LASLA)

    Returns:
        Token with refined XPOS (modified in place and returned)
    """
    upos = token.get("upos", "_")
    lemma = token.get("lemma", "")

    # UPOS-only subcategories (no lemma needed)
    # Conjunction split: UPOS already distinguishes these
    if upos == "CCONJ":
        token["xpos"] = "conjunction/coordinating"
        return token
    elif upos == "SCONJ":
        token["xpos"] = "conjunction/subordinating"
        return token
    # Proper noun: slash-delimited for consistency
    elif upos == "PROPN":
        token["xpos"] = "noun/proper"
        return token

    # Lemma-dependent subcategories
    if not lemma or lemma == "_":
        return token

    # Phase 1: Verb subcategories
    if upos == "VERB":
        if lemma in DEPONENT_VERBS:
            token["xpos"] = "verb/deponent"
        elif lemma in SEMIDEPONENT_VERBS:
            token["xpos"] = "verb/semideponent"
        elif lemma in IMPERSONAL_VERBS:
            token["xpos"] = "verb/impersonal"

    # Phase 2: Preposition governed case
    elif upos == "ADP":
        governed = PREPOSITION_GOVERNED_CASE.get(lemma)
        if governed:
            token["xpos"] = governed

    return token


# Dual-case preposition lemmas that need sentence-level resolution.
_DUAL_CASE_PREPS = frozenset({"in", "sub", "subter", "super", "clam"})


def refine_xpos_sentence(tokens: list) -> None:
    """Sentence-level XPOS refinement for dual-case prepositions.

    For dual-case prepositions (in, sub, etc.) tagged as plain
    "preposition", resolves to preposition/accusative or
    preposition/ablative using two strategies:

    1. HEAD-BASED (UD data): Check the head token's Case feature.
       In UD, prepositions attach via deprel=case to the governed noun.

    2. LOOKAHEAD (LASLA / missing deps): Scan forward up to 4 tokens
       for the first token with a Case feature. In Latin, the governed
       NP follows the preposition, so the first case-marked token is
       almost always part of the governed phrase. This resolves ~97%
       of LASLA dual-case prepositions that lack dependency annotation.

    Falls back to plain "preposition" only if neither strategy works.

    Args:
        tokens: List of processed tokens in a sentence (modified in place)
    """
    # Build ID -> token index for head lookup
    id_to_idx = {}
    for i, token in enumerate(tokens):
        token_id = token.get("id")
        if isinstance(token_id, int):
            id_to_idx[token_id] = i

    for i, token in enumerate(tokens):
        if token.get("xpos") != "preposition":
            continue
        # Only resolve dual-case preps (skip already-resolved ones)
        lemma = (token.get("lemma") or "").lower()
        if lemma not in _DUAL_CASE_PREPS:
            continue

        resolved = False

        # Strategy 1: HEAD-BASED (works when dependency data exists)
        head_id = token.get("head")
        if head_id and head_id in id_to_idx:
            head_token = tokens[id_to_idx[head_id]]
            feats = head_token.get("feats")
            if feats and isinstance(feats, dict):
                case = feats.get("Case")
                if case == "Acc":
                    token["xpos"] = "preposition/accusative"
                    resolved = True
                elif case == "Abl":
                    token["xpos"] = "preposition/ablative"
                    resolved = True
                elif feats.get("VerbForm") == "Inf":
                    # Substantivized infinitive as prepositional object
                    # e.g., "de non esse in esse", "in moueri"
                    token["xpos"] = "preposition/accusative"
                    resolved = True

        # Strategy 2: LOOKAHEAD (for LASLA or when head lacks Case)
        # Scan forward up to 4 tokens for the first Acc/Abl token.
        # Latin prepositions govern Acc or Abl, never Gen/Dat/Nom.
        # Dat is treated as Abl because dat/abl forms are always
        # identical in Latin plurals and often in singulars (3rd decl).
        # Gen tokens are skipped — they're modifiers of the governed
        # noun, not the governed noun itself (e.g., "in senatus potestate").
        if not resolved:
            for j in range(i + 1, min(i + 5, len(tokens))):
                candidate = tokens[j]
                if candidate.get("upos") == "PUNCT":
                    continue
                c_feats = candidate.get("feats")
                if not c_feats or not isinstance(c_feats, dict):
                    continue
                case = c_feats.get("Case")
                if case == "Acc":
                    token["xpos"] = "preposition/accusative"
                    resolved = True
                    break
                elif case in ("Abl", "Dat"):
                    # Dat → Abl: prepositions never govern dative;
                    # dat/abl are morphologically identical in Latin
                    token["xpos"] = "preposition/ablative"
                    resolved = True
                    break
                elif case == "Gen":
                    # Skip genitives — likely a modifier, not the
                    # governed noun. Keep scanning.
                    continue
                elif c_feats.get("VerbForm") == "Inf":
                    token["xpos"] = "preposition/accusative"
                    resolved = True
                    break
