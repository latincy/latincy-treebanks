# Lemma normalization guidelines (LatinCy harmonized treebanks)

**Status:** authoritative spec (resolves the long-dangling
`lemmatization-guidelines.qmd` reference). **Draft for review** — the
convention-harmonization mechanism in §7 and the v3.11 remap in §8 are *proposed*
and gated on sign-off; §1–§6 consolidate conventions already implemented in code.

This document is the shared contract between `latincy-treebanks` (gold lemmas) and
`la-latincy-lookups` (the external lookup table). Its purpose is
to make lemma **citation forms** consistent across the eight source treebanks so a
single surface form is not lemmatized two ways — the ceiling-limiting defect that
depresses every framework's lemmatizer and makes the lookup overlay regress.

---

## 1. Orthography

Applied mechanically in `scripts/harmonize/normalize.py:latin_norm()` before all
other standardization:

- **`v → u`, `j → i`** — classical orthography; both resources already agree (0 of
  1.49M table entries contain `v`/`j`).

Two further orthographic citation choices are settled here and enforced by the §7
remap (they are spelling variants of the *same* lemma, so remapping is safe):

- **`e/i` in `-lego`/`-ligo` compounds → `e`**: canonical `intellego`, `neglego`
  (not `intelligo`, `negligo`). LASLA/CIRCSE favor `-igo`; ITTB/PROIEL/UDante favor
  `-ego`; the reference lexicon (`table_lemma`) uses `-ego`.
- **`mp/n` assimilation → unassimilated `mp`**: canonical `tempto` (not `tento`).
  LASLA favors the assimilated `tento`; the lexicon uses `tempto`.
- **Prefix assimilation → assimilated form is canonical**: `impono` (not `inpono`),
  `colloco` (not `conloco`), `aspicio` (not `adspicio`), `immitto`, `effodio`,
  `corrumpo`. Grounded in corpus attestation — the harmonized corpus already uses the
  assimilated form ≥99% of the time (e.g. `impono`:`inpono` = 693:5, `colloco`:`conloco`
  = 342:2, `aspicio`:`adspicio` = 526:0, `corrumpo`:`conrumpo` = 552:1). Applies across
  `ad-`/`con-`/`in-`/`ob-`/`sub-`/`ex-`/`dis-` (with the attendant root vowel-weakening,
  `per-emo` → `perimo`, `ad-specio` → `aspicio`). Analytic prefix-hyphen lemmas
  (`in-pono`, `con-loco`, `ad-specio` — §9) resolve to this assimilated 1sg-present
  solid form via the corpus-grounded lexicon `data/lemma/prefix_assimilation_map.tsv`.

## 2. Verbs — 1sg present indicative

A `UPOS=VERB` token is lemmatized to the **1st person singular present indicative**:
active for normal verbs (`dico`, `furo`, `capio`), passive form for deponents
(`sequor`, `loquor`). Defective/irregular exceptions keep their conventional lemma:
`coepi`, `memini`, `odi`, `inquam`, and `sum` + compounds. A VERB still lemmatized
as a participle (`agens`), supine/participial nominal (`missum`), or infinitive
(`-re`) is a defect — the **`furens` (VERB) → `furo`** archetype.

Enforced/audited by `scripts/audit_verb_lemma.py` (`--strict` regression gate). The
six UD treebanks already conform ~99.8–100%.

## 3. Participle vs. verb lemma

The dominant unsettled convention. A form built on a participle stem may be
lemmatized to the **verb** (`amatus` → `amo`) or kept as a **participle/adjective**
(`amatus`). Rule:

- **Verbal participles → verb lemma** (`animatas` → `animo`, `deformatus` →
  `deformo`). This matches the majority UD convention (share choosing the verb
  lemma by source: `llct 15% · circse 38% · udante 59% · ittb 61% · perseus 63% ·
  proiel 68%`) and the reference lexicon.
- **Lexicalized comparative/superlative adjectives → adjective lemma**
  (`beatior` → `beatus`, `excellentissima` → `excellens`, `exercitatissimi` →
  `exercitatus`). Surface `-ior`/`-issim-` signals a lexicalized adjective, not a
  verbal participle. The lookup table already encodes this split (it picks the verb
  lemma for 45/62 separable participle forms and the adjective lemma for exactly the
  `-ior`/`-issim-` cases), so adopting `table_lemma` (§7) yields the correct choice
  in both directions. *(The UD `Degree` feature is not marked on these tokens in the
  current corpus — 0/624 — so the distinction rides on the surface form, via the
  table, not on feats.)*

## 4. Impersonal verbs

Two conventions coexist and are both retained (see
`scripts/harmonize/xpos.py` `IMPERSONAL_VERBS`):

1. **Defective impersonals → 3sg-as-lemma** (no 1sg exists): `taedet`, `piget`,
   `licet`, `oportet`, `libet`, `decet`, `refert`, …
2. **Semi-impersonals → standard `-eo`/`-or` lemma** (personal forms exist):
   `paeniteo` (not `paenitet`), `pudeo` (not `pudet`), `misereor` (not `miseret`).

Stray variants (`paenitet`, `pudet`, `liceo`; few tokens) are pending cleanup here.

## 5. Proper nouns

Citation form = **nominative singular headword** (`Italiam` → `Italia`). Oblique
surface forms wrongly kept as lemmas are corrected by
`scripts/harmonize/propn_lemma.py` + `data/lemma/propn_lemma_map.tsv` (v3.10.9).

**Deferred (review, not auto-remapped):** gentilic/toponym citation splits
(`Aedui`/`Aeduus`, `Achaici`/`Achaicus`, `Ambracia`/`Ambracius`) and capitalization
drift. These tangle with the propn_lemma pass and the table is itself inconsistent
on them — see §8 review tiers.

## 6. Function-word variant folding

Settled spelling/variant merges already applied in `standardize.py` (e.g.
`nec`/`neque`, `ac`/`atque`). Additional function-word folds (`a`/`ab`,
`tento`/`tempto` covered in §1) are convention calls recorded per form.

---

## 7. Convention-harmonization mechanism (proposed)

**Principle.** For a form the audit flags `convention(citation-form)` — the
homograph-free lookup table maps it to exactly one lemma, and (by the audit's flag
logic) **that `table_lemma` is guaranteed to be one of the attested gold lemmas** —
adopt the lexicon's citation form:

> **canonical lemma := `table_lemma`; remap the source treebanks that disagree.**

This settles the citation form by an independent lexical authority (Whitaker's /
Wiktionary) *and* is exactly the alignment that stops the `la-latincy-lookups`
overlay from regressing.

**Separability (safety precondition).** Grouping each form's lemmas by
`# source_treebank`, a form is:

- **separable** — every source uses a *single* lemma for it, sources disagree
  ⇒ mechanical remap candidate (1,221 forms);
- **noisy** — some single source uses ≥2 lemmas ⇒ genuine intra-source annotation
  noise, human review only (1,813 forms).

**Auto-remap tiering.** Only the intersection of (a) a **verbal/orthographic
pattern whitelist** — participle families (`-atus/-o`, `-ans/-o`, `-ens/-o`,
`-o/-tus`, `-o/-us`, `-eo/-o`), e/i (`-ego/-igo`), assimilation (`-mpto/-nto`) —
and (b) an **all-lowercase guard** (excludes the proper-noun tangle) is auto-remapped.
Everything else is deferred to review.

**Reproducible tooling** (all under `scripts/validate/analysis/`, plus the audit):

| tool | role |
|------|------|
| `cluster_lemma_conventions.py` | pattern classifier + separability split (evidence) |
| `propose_lemma_convention_map.py` | emits the proposed remap + review file |
| `../la-latincy-lookups/scripts/audit_treebank_consistency.py` | before/after inconsistency count (baseline: **4,337**) |

---

## 8. Scope of the v3.11 remap (for approval)

**Auto-remap (proposed):** **200 exact `(form, from_lemma, upos, source)` tuples
across 163 forms** — `data/lemma/lemma_convention_map.proposed.tsv`. By pattern:
e/i 82, assimilation 39, participle→verb 79. Target sources led by LASLA (108),
Harrington (27), then the UD treebanks. Each tuple rewrites only an exact match, so
blast radius is bounded and visible in the corpus diff.

**Deferred to review** (`reports/lemma-convention-review.tsv`, 2,871 rows):

| tier | count | owner / action |
|------|------:|----------------|
| intra-source noisy | 1,813 | treebank QA — per-form annotation review |
| non-whitelisted pattern (PROPN `-i/-us`/`-a/-us`, declension/gender, voice `-∅/-r`, `no-shared-stem`) | 1,055 | settle convention per family, then extend whitelist |
| capitalized within a safe pattern | 3 | PROPN/case rule |

Also handed upstream to `la-latincy-lookups` (separate doc):
`disagree(table not in gold)` 395, `table_bug(degenerate)` 22, `null_lemma` 152,
`capitalization` 734 — these are table-side or annotation-fill issues, not
convention calls.

**Open decisions requested from review:** (1) confirm the participle→verb direction
and the `-ior`/`-issim-` adjective exception; (2) confirm e/i→`-ego` and
assimilation→`-mpto`; (3) approve the lowercase/whitelist guard as the safe boundary
for v3.11, deferring PROPN + declension + voice families to a later pass.

**Decisions confirmed (user, 2026-07-25):** (1) participle→verb direction (§3) and
the `-ior`/`-issim-` adjective exception; VERB→1SPIA also governs the stray
adverb-lemma-on-VERB cases below. (2) e/i→`-ego` and assimilation→`-mpto` (§1) stand.
The lowercase/whitelist guard (3) still awaits explicit sign-off before the v3.11
corpus edit runs.

---

## 9. Data-quality defects — mechanical (recorded 2026-07-25; comma + prefix APPLIED)

Surfaced while validating §7 separability (the corrected sticky-`source_treebank`
attribution in `cluster_lemma_conventions.py` reproduced the 1,221 / 1,813 split).
These are **corruption/format defects, not convention calls**. Mechanism:
`scripts/harmonize/prefix_assimilation.py` (`strip_lemma_comma` + `normalize_prefix_lemma`,
fails-closed, VERB-gated) wired into `apply_all_standardization`, driven by the
corpus-grounded lexicon `data/lemma/prefix_assimilation_map.tsv` (74 entries).

- **Trailing-comma lemmas — APPLIED (15 tokens).** Stray trailing `,` (`expello,`,
  `poto,`, `peruenio,` …), **all in `la_perseus-ud-test.conllu`**; stripped for any
  non-PUNCT lemma. Shrank the §2 VERB gate from **96 → 84** (12 were VERB-tagged).
- **Analytic prefix-hyphen / underscore lemmas — APPLIED (164 processed / 221 combined
  tokens; Harrington 160, Perseus 4, + 12 `de_-…` underscore forms).** Rewritten to the
  canonical **assimilated 1sg-present** solid form (§1) via the lexicon — targets are the
  corpus-majority clean-VERB lemma per surface form (68 auto-resolved) + 6 hand-fills
  (`ad-cumulo→accumulo`, `ad-signo→assigno`, `ad-spiro→aspiro`, `con-bibo→combibo`,
  `op-sto→obsto`, `ad-lego→allego`⚠review). Correctly handles vowel-weakening
  (`per-emo→perimo`, `ad-specio→aspicio`) and de-assimilation. 0 hyphen/underscore VERB
  lemmas remain. Fix was applied as a targeted pass over `processed/`+`combined/` (NOT a
  full pipeline regen — the deferred §8 convention remap was intentionally not triggered).
- **DEFERRED — `necesse-esse`** (35, ITTB; form == lemma, a copula MWE not a prefix-verb)
  and the **`_`/`[uerb]` placeholder lemmas** (null-lemma class, §8) — excluded from the
  lexicon; separate follow-ups.
- **DEFERRED — adverb-shaped lemma on VERB** (`improuide`, `explicate`; still in the 84).
  Per §2 must become 1SPIA; needs per-case verb resolution.

**Not yet done for this fix:** `checksums.sha256` + full-pipeline regeneration are left
for the v3.10.10 consolidation (the corpus is not yet in its final state — the §8
convention remap is unapplied). The `prefix_assimilation` module must be merged onto
whatever branch generates the released corpus, else a full regen would reintroduce these.

Scope note: the participle question — the most salient in §3 — turned out to be the
*smallest* actionable slice. Of the 1,221 separable forms, ~124 are already-correct
ADJ/VERB POS-splits (ADJ keeps the participle, VERB already 1SPIA — a blind remap
would wrongly rewrite the ADJ) and only ~14 forms carry a genuine VERB-side defect,
several of which are the comma/hyphen/adverb bugs above rather than participle drift.
The real remaining convention work is the §8 "1,055 non-whitelisted" families
(`no-shared-stem`, declension `-m/-s`/`-a/-us`, voice `-∅/-r`) — recorded, no work today.

<hr>

Documentation based on code generated by Claude Code; revised and reviewed by [diyclassics](https://github.com/diyclassics). Last updated 2026-12-27.
