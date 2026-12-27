"""
Token-level overrides for CIRCSE annotation errors and ambiguities.

Two override tables:

1. MORPH_OVERRIDES — Feature corrections and fills. Includes:
   - LLM-adjudicated Gender for 49 multi-valued ADJ tokens (CIRCSE Seneca)
   - Missing morphological features found during systematic audit
   Each entry patches specific feature(s) on a single token.

2. LEMMA_OVERRIDES — Lemma corrections for annotation errors.

Format: {(sent_id, token_id): {"feats": {key: val}, "rationale": str}}  (MORPH)
        {(sent_id, token_id): {"lemma": str, "rationale": str}}  (LEMMA)

IMPORTANT — Pipeline ordering:
  1. Sentence-level ops (splitting, punctuation) — can change sent_id/token_id
  2. Token-level harmonization (standardize, limit_features)
  3. Overrides (this file) — keyed by FINAL sent_id/token_id

These overrides MUST be applied AFTER all sentence-level transformations.
If a treebank gains a sentence splitter that changes sent_ids, the keys
here must be regenerated against the post-split output.

CIRCSE currently has no sentence splitting, so sent_ids match the raw data.

Generated: 2026-03-07 by Claude Code
"""

# Morphological feature overrides keyed by (sent_id, 1-based token_id).
# Fills MISSING features or corrects wrong values.
MORPH_OVERRIDES: dict[tuple[str, int], dict] = {
    # === DEV SPLIT: Gender overrides (LLM-adjudicated multi-valued ADJ) ===

    # Case 1: "suoque premitur exemplo nocens" — the guilty one is crushed
    # nocens = substantivized ADJ as nsubj:pass, generic person → Masc
    ("Latin_SenecaYounger_HercF_poetry-279", 12): {
        "feats": {"Gender": "Masc"},
        "rationale": "Substantivized adj, generic/gnomic subject → default Masc",
    },
    # Case 2: "trunca toto puppis Icario natat" — ship swims in Icarian [sea]
    # Icario modifies implied 'mari' (neuter) — the Icarian Sea
    ("Latin_SenecaYounger_Ag_poetry-189", 50): {
        "feats": {"Gender": "Neut"},
        "rationale": "Modifies implied 'mari' (sea) — Icario [mari] natat",
    },
    # Case 3: "occupata rupe furibundum intonat" — thunders furiously
    # Ajax (masc) is implicit subject; furibundum is proleptic accusative
    ("Latin_SenecaYounger_Ag_poetry-207", 4): {
        "feats": {"Gender": "Neut"},
        "rationale": "Adverbial/internal accusative — 'thunders a furious [cry]'",
    },
    # Case 4: "ualles cauae sonuere maestum" — valleys resounded mournfully
    # maestum = adverbial neuter accusative ('mournfully')
    ("Latin_SenecaYounger_Oedip_poetry-175", 8): {
        "feats": {"Gender": "Neut"},
        "rationale": "Adverbial neuter accusative — sonuere maestum = resounded mournfully",
    },

    # === TEST SPLIT ===

    # Case 5: "sis licet segnis" — though you be slow
    # 2nd person, addressee in HercF dramatic context is male
    ("Latin_SenecaYounger_HercF_poetry-320", 3): {
        "feats": {"Gender": "Masc"},
        "rationale": "2nd pers sg, male addressee in HercF dramatic context",
    },
    # Case 6: "te obuium morti ingeris" — you thrust yourself toward death
    # 'senior' (vocative, masc) confirms masculine addressee
    ("Latin_SenecaYounger_HercF_poetry-398", 5): {
        "feats": {"Gender": "Masc"},
        "rationale": "Agrees with 'te'; 'senior' (masc vocative) confirms male addressee",
    },
    # Case 7: "quo pergis amens" — where do you go, madman?
    # HercF, addressed to male character
    ("Latin_SenecaYounger_HercF_poetry-399", 3): {
        "feats": {"Gender": "Masc"},
        "rationale": "2nd pers sg, male addressee in HercF",
    },
    # Case 8: "petas inermem" — you may attack [me] unarmed
    # Speaker says 'nudus asto' (masc) — refers to himself
    ("Latin_SenecaYounger_HercF_poetry-450", 9): {
        "feats": {"Gender": "Masc"},
        "rationale": "Predicative on 1st person; speaker = nudus (masc) confirms male",
    },
    # Case 9: "quisquamne segnis tanta tolerauit mala"
    # quisquam = generic indefinite → grammatically Masc
    ("Latin_SenecaYounger_HercF_poetry-465", 3): {
        "feats": {"Gender": "Masc"},
        "rationale": "Predicative on quisquam (generic indefinite → Masc)",
    },
    # Case 10: "semper absentis pater fructum tui peto"
    # absentis modifies tui but refers to pater (masc)
    ("Latin_SenecaYounger_HercF_poetry-503", 29): {
        "feats": {"Gender": "Masc"},
        "rationale": "Modifies 'tui' in context of 'pater' (masc) — absent father",
    },
    # Case 11: "tristis ostendit dies" — the sad day revealed
    # dies nom.sg = masculine in standard classical usage
    ("Latin_SenecaYounger_Ag_poetry-217", 14): {
        "feats": {"Gender": "Masc"},
        "rationale": "Agrees with dies (masc in nom.sg, standard classical usage)",
    },
    # Case 12: "Bistonis ales" — the Bistonian bird
    # Refers to Procne (female, transformed into bird); garrula (fem) confirms
    ("Latin_SenecaYounger_Ag_poetry-245", 18): {
        "feats": {"Gender": "Fem"},
        "rationale": "Modifies ales referring to Procne (female); garrula (fem) confirms",
    },
    # Case 13: "altior solito caput leuat" — she lifts her head, higher than usual
    # Subject is Cassandra/maenad (fem) — predicative on feminine subject
    ("Latin_SenecaYounger_Ag_poetry-258", 5): {
        "feats": {"Gender": "Fem"},
        "rationale": "Predicative on feminine subject (maenas/Cassandra)",
    },
    # Case 14: "mentis inopem rapitis" — you snatch me bereft of mind
    # Speaker is Cassandra (fem) — 'me' = feminine
    ("Latin_SenecaYounger_Ag_poetry-259", 9): {
        "feats": {"Gender": "Fem"},
        "rationale": "Predicative on 'me' (Cassandra, feminine speaker)",
    },
    # Case 15: "tandem reuertor sospes" — at last I return safe
    # Speaker is Agamemnon (masc)
    ("Latin_SenecaYounger_Ag_poetry-284", 3): {
        "feats": {"Gender": "Masc"},
        "rationale": "Predicative on 1st person; speaker = Agamemnon (masc)",
    },
    # Case 16: "nobilibus ciuibus" — with noble citizens
    # ciues = mixed-gender group → conventional Masc
    ("Latin_SenecaYounger_Ag_poetry-310", 2): {
        "feats": {"Gender": "Masc"},
        "rationale": "Agrees with ciuibus (mixed-gender citizens → conventional Masc plural)",
    },
    # Case 17: "demens te parem nobis putas" — you, madwoman, think...
    # Seneca Ag: Clytemnestra addressing female character (Electra/Cassandra)
    ("Latin_SenecaYounger_Ag_poetry-372", 3): {
        "feats": {"Gender": "Fem"},
        "rationale": "Substantivized nsubj; addressee is female in Seneca Ag context",
    },
    # Case 18: "te parem nobis putas" — you think yourself equal to us
    # Same sentence: 'te' = same female addressee
    ("Latin_SenecaYounger_Ag_poetry-372", 5): {
        "feats": {"Gender": "Fem"},
        "rationale": "Agrees with 'te' (same female addressee as demens above)",
    },
    # Case 19: "tuto quietus regna non metuens" — safe, calm, not fearing
    # Ablative used as predicate/adverbial — neuter ablative of manner
    ("Latin_SenecaYounger_Ag_poetry-381", 1): {
        "feats": {"Gender": "Masc"},
        "rationale": "Root predicate; 'quietus' (masc nom) in parallel confirms masc subject",
    },
    # Case 20: "consors pericli... Aegisthe gradere" — sharer of danger... Aegisthus
    # Aegisthus (masc proper noun) in explicit apposition
    ("Latin_SenecaYounger_Ag_poetry-388", 1): {
        "feats": {"Gender": "Masc"},
        "rationale": "Vocative; Aegisthus (masc) in apposition explicitly",
    },
    # Case 21: "tutior pones loco" — safer, you will set down
    # Oedipus (male) is the addressee
    ("Latin_SenecaYounger_Oedip_poetry-200", 13): {
        "feats": {"Gender": "Masc"},
        "rationale": "Predicative on 2nd pers; addressee = Oedipus (masc)",
    },
    # Case 22: "ab inquieto saepe simulatur quies" — rest is often feigned by the restless one
    # Substantivized adj, generic/gnomic → Masc
    ("Latin_SenecaYounger_Oedip_poetry-203", 14): {
        "feats": {"Gender": "Masc"},
        "rationale": "Substantivized adj (agent), generic/gnomic → default Masc",
    },
    # Case 23: "perfido praestat fides" — trust provides opportunity to the treacherous one
    # Substantivized adj, generic/gnomic → Masc
    ("Latin_SenecaYounger_Oedip_poetry-205", 3): {
        "feats": {"Gender": "Masc"},
        "rationale": "Substantivized adj (dative recipient), generic/gnomic → default Masc",
    },
    # Case 24: "ut nocens causa cadam" — that I fall as guilty
    # Speaker = Oedipus (male)
    ("Latin_SenecaYounger_Oedip_poetry-208", 4): {
        "feats": {"Gender": "Masc"},
        "rationale": "Predicative on 1st person; speaker = Oedipus (masc)",
    },
    # Case 25: "tamen sontes uidemur" — yet we seem guilty
    # 1st plural; Oedipus speaking → conventional Masc
    ("Latin_SenecaYounger_Oedip_poetry-211", 2): {
        "feats": {"Gender": "Masc"},
        "rationale": "Predicative on 1st plural; speaker = Oedipus (masc)",
    },
    # Case 26: "cecidisse obuium" — that someone encountered fell
    # The person struck = Laius (masc)
    ("Latin_SenecaYounger_Oedip_poetry-231", 10): {
        "feats": {"Gender": "Masc"},
        "rationale": "Object of cecidisse; the person struck = Laius (masc)",
    },
    # Case 27: "propior seni" — closer to the old man
    # Describes the appearance of the person killed (Laius, masc)
    ("Latin_SenecaYounger_Oedip_poetry-234", 6): {
        "feats": {"Gender": "Masc"},
        "rationale": "Describes person's appearance; referent = Laius (masc)",
    },
    # Case 28: "teneo nocentem" — I hold the guilty one
    # The guilty one = the killer of Laius (Oedipus himself, masc)
    ("Latin_SenecaYounger_Oedip_poetry-239", 2): {
        "feats": {"Gender": "Masc"},
        "rationale": "Substantivized obj; referent = killer of Laius (masc)",
    },
    # Case 29: "magnum esse quod petitur scias" — know that what is sought is great
    # 'quod' (neut) is the subject → predicate agrees
    ("Latin_SenecaYounger_Oedip_poetry-277", 1): {
        "feats": {"Gender": "Neut"},
        "rationale": "Predicate of 'quod' (neut relative pronoun) — magnum esse [id] quod petitur",
    },
    # Case 30: "nemo fit fato nocens" — no one becomes guilty by fate
    # nemo = generic indefinite → grammatically Masc
    ("Latin_SenecaYounger_Oedip_poetry-380", 8): {
        "feats": {"Gender": "Masc"},
        "rationale": "Predicative on nemo (generic indefinite → Masc)",
    },
    # Case 31: "ingredere praeceps" — enter headlong
    # Imperative to Oedipus (masc)
    ("Latin_SenecaYounger_Oedip_poetry-396", 2): {
        "feats": {"Gender": "Masc"},
        "rationale": "Predicative on 2nd pers imperative; addressee = Oedipus (masc)",
    },

    # === TRAIN SPLIT ===

    # Case 32: "quaeris Alcidae parem" — you seek one equal to Hercules
    # Substantivized: seeking a match for Hercules (masc hero) → Masc
    ("Latin_SenecaYounger_HercF_poetry-28", 3): {
        "feats": {"Gender": "Masc"},
        "rationale": "Substantivized obj; 'equal to Alcides' (Hercules, masc)",
    },
    # Case 33: "ingens montis oppositi specus" — a huge cave
    # specus (4th decl.) is typically masculine in classical Latin
    ("Latin_SenecaYounger_HercF_poetry-34", 13): {
        "feats": {"Gender": "Masc"},
        "rationale": "Agrees with specus (4th decl., typically Masc in classical usage)",
    },
    # Case 34: "a primo statim" — from the very first [moment]
    # Temporal substantivized use — implies neut 'tempore'
    ("Latin_SenecaYounger_HercF_poetry-67", 3): {
        "feats": {"Gender": "Neut"},
        "rationale": "Temporal substantivized abl — a primo [tempore] = from the first moment",
    },
    # Case 35: "uigilis serpentis spolia" — spoils of the watchful serpent
    # The Colchian guardian serpent/dragon → conventionally Masc
    ("Latin_SenecaYounger_HercF_poetry-74", 8): {
        "feats": {"Gender": "Masc"},
        "rationale": "Agrees with serpentis; guardian dragon is conventionally Masc",
    },
    # Case 36: "defende reditu sospes" — defend us, [you who are] safe
    # Vocative addressed to Hercules (masc)
    ("Latin_SenecaYounger_HercF_poetry-96", 14): {
        "feats": {"Gender": "Masc"},
        "rationale": "Vocative addressed to Hercules (masc)",
    },
    # Case 37: "Scylla Siculum iunget Ausonio latus" — Scylla will join the Sicilian side to the Ausonian
    # Ausonio modifies implied 'lateri' or 'litori' (neut) — the Ausonian shore
    ("Latin_SenecaYounger_HercF_poetry-122", 18): {
        "feats": {"Gender": "Neut"},
        "rationale": "Modifies implied neut noun (lateri/litori) — Ausonian [shore/side]",
    },
    # Case 38: "moriere demens" — you will die, madman
    # HercF, addressed to male character (Lycus)
    ("Latin_SenecaYounger_HercF_poetry-154", 2): {
        "feats": {"Gender": "Masc"},
        "rationale": "Vocative; male addressee in HercF (Lycus/antagonist)",
    },
    # Case 39: "famulus est potior tibi" — is a slave more powerful?
    # Predicate of famulus (masc)
    ("Latin_SenecaYounger_HercF_poetry-156", 6): {
        "feats": {"Gender": "Masc"},
        "rationale": "Predicate of famulus (masc nom) — agrees with subject",
    },
    # Case 40: "fortem uocemus" — shall we call [him] brave?
    # Referring to Hercules (masc)
    ("Latin_SenecaYounger_HercF_poetry-183", 1): {
        "feats": {"Gender": "Masc"},
        "rationale": "xcomp referencing Hercules (masc); cuius umeris confirms",
    },
    # Case 41: "fortem uocemus" (second instance) — same referent
    ("Latin_SenecaYounger_HercF_poetry-184", 1): {
        "feats": {"Gender": "Masc"},
        "rationale": "xcomp referencing Hercules (masc); 'qui' (masc) in relative clause",
    },
    # Case 42: "felicem iube" — bid the happy one
    # Substantivized ADJ in gnomic context — generic Masc
    ("Latin_SenecaYounger_HercF_poetry-198", 15): {
        "feats": {"Gender": "Masc"},
        "rationale": "Substantivized obj in gnomic statement about tyranny → default Masc",
    },
    # Case 43: "intonsis Sarmatis" — the unshorn Sarmatians
    # Sarmatae = people/nation name → Masc plural
    ("Latin_SenecaYounger_HercF_poetry-209", 12): {
        "feats": {"Gender": "Masc"},
        "rationale": "Agrees with Sarmatis (Sarmatian people → conventional Masc)",
    },
    # Case 44: "Parcarumque colos non reuocabiles" — the Parcae's spindles, irrevocable
    # colus (spindle) is typically feminine in classical Latin
    ("Latin_SenecaYounger_HercF_poetry-214", 10): {
        "feats": {"Gender": "Fem"},
        "rationale": "Agrees with colos (colus = spindle, typically Fem in classical usage)",
    },
    # Case 45: "in nos fidelis augur" — a faithful augur towards us
    # augur = Calchas/Apollo's priest (male)
    ("Latin_SenecaYounger_Ag_poetry-69", 16): {
        "feats": {"Gender": "Masc"},
        "rationale": "Agrees with augur (male prophet/priest); in captas leuis (Fem) contrasts",
    },
    # Case 46: "quo raperis amens" — where are you carried, madwoman?
    # Seneca Ag: addressed to Cassandra (fem)
    ("Latin_SenecaYounger_Ag_poetry-92", 3): {
        "feats": {"Gender": "Fem"},
        "rationale": "nsubj addressed to Cassandra (fem) in Seneca's Agamemnon",
    },
    # Case 47: "ubi dominus odit fit nocens" — when the master hates, one becomes guilty
    # Generic/gnomic — the person hated → default Masc
    ("Latin_SenecaYounger_Ag_poetry-115", 5): {
        "feats": {"Gender": "Masc"},
        "rationale": "Substantivized xcomp in gnomic statement → default Masc",
    },
    # Case 48: "Thespias hospes comitare choros" — Thespian guest, join our dances
    # hospes = male guest from Thespiae at Hercules's celebration
    ("Latin_SenecaYounger_Ag_poetry-138", 20): {
        "feats": {"Gender": "Masc"},
        "rationale": "Agrees with hospes (male guest from Thespiae); Hercules context",
    },
    # Case 49: "hoc stare fortem gradu" — to stand brave with resolute step
    # Predicative on implicit subject = Oedipus (masc)
    ("Latin_SenecaYounger_Oedip_poetry-33", 22): {
        "feats": {"Gender": "Masc"},
        "rationale": "Predicative on implicit subject; speaker = Oedipus (masc)",
    },

    # === MORPH GAPS (missing features found during audit) ===

    # Missing Number on perf. part.; agrees with pluris (Acc/Masc/Plur)
    ("Latin_Tacitus_Ger_prose-8", 8): {
        "feats": {'Number': 'Plur'},
        "rationale": "Missing Number on perf. part.; agrees with pluris (Acc/Masc/Plur)",
    },
}


# Lemma overrides for annotation errors found during audit.
# Each entry corrects the lemma on a single token.
LEMMA_OVERRIDES: dict[tuple[str, int], dict[str, str]] = {
    # Lemma 'ADU' is a tagging artifact; quid here = interrogative adverb → quis
    ("Latin_SenecaYounger_Ag_poetry-36", 1): {
        "lemma": "quis",
        "rationale": "Lemma 'ADU' is a tagging artifact; quid here = interrogative adverb → quis",
    },
    # Possessive DET mei → meus (3 tokens)
    ("Latin_SenecaYounger_HercF_poetry-453", 4): {
        "lemma": "meus",
        "rationale": "Possessive DET lemma should be meus, not mei",
    },
    ("Latin_SenecaYounger_Ag_poetry-273", 7): {
        "lemma": "meus",
        "rationale": "Possessive DET lemma should be meus, not mei",
    },
    ("Latin_SenecaYounger_Ag_poetry-273", 9): {
        "lemma": "meus",
        "rationale": "Possessive DET lemma should be meus, not mei",
    },
    # Possessive DET tui → tuus (1 token)
    ("Latin_SenecaYounger_HercF_poetry-408", 6): {
        "lemma": "tuus",
        "rationale": "Possessive DET lemma should be tuus, not tui",
    },
    # Truncated lemma iampri → iam
    ("Latin_Tacitus_Ger_prose-81", 15): {
        "lemma": "iam",
        "rationale": "Truncated lemma 'iampri' (from iampridem?) — form is iam, lemma should be iam",
    },
    # DET tantum → tantus: "in tantum" = adverbial, but tagged DET so lemma must be tantus
    ("Latin_Tacitus_Ger_prose-287", 9): {
        "lemma": "tantus",
        "rationale": "DET lemma should be tantus, not tantum (adverb form used as DET lemma)",
    },
    # DET quantum → quantus: "quantum malorum" = how many evils
    ("Latin_SenecaYounger_Oedip_poetry-3", 4): {
        "lemma": "quantus",
        "rationale": "DET lemma should be quantus, not quantum (adverb form used as DET lemma)",
    },
    # Substantivized boni → bonus (declined form used as lemma)
    ("Latin_SenecaYounger_HercF_poetry-78", 16): {
        "lemma": "bonus",
        "rationale": "Substantivized adj 'the good [people]' — lemma should be bonus, not boni",
    },
    ("Latin_SenecaYounger_HercF_poetry-206", 9): {
        "lemma": "bonus",
        "rationale": "Substantivized adj 'to the good [people]' — lemma should be bonus, not boni",
    },
    # DET plus → multus (not multum, which is the ADV lemma)
    ("Latin_Tacitus_Ger_prose-127", 2): {
        "lemma": "multus",
        "rationale": "DET lemma should be multus, not multum (adverb form used as DET lemma)",
    },
}

