# The `iobj` relation (LatinCy harmonized treebanks)

**Status:** authoritative spec + tutorial reference. §1–§2 state settled policy
(shipped as "Path A", v3.10.2; corpus reconciliation v3.10.12); §4–§5 are worked
examples for the treebanking tutorial. Companion to the sibling spec
[`docs/lemmatization-guidelines.md`](lemmatization-guidelines.md).

This document explains what `iobj` means, why LatinCy uses it far more narrowly
than the English-driven intuition suggests, and how it is assigned. The example
sentences in §4–§5 are meant to be lifted directly into teaching material.

---

## 1. What `iobj` is

`iobj` (indirect object) is defined by Universal Dependencies as **a core
argument of the verb that is neither the subject nor the direct object**
([u/dep/iobj](https://universaldependencies.org/u/dep/iobj.html)). The word
*core* is the whole game: an argument the verb structurally requires, not a
loosely-attached modifier. Prototypically, in English, it is the recipient of a
ditransitive verb — *she gave **me** a raise* → `iobj(gave, me)`,
`obj(gave, raise)`.

**Latin is not English here.** The UD Latin guidelines
([la/dep/iobj](https://universaldependencies.org/la/dep/iobj.html)) call `iobj`
"inevitably marginal, if present at all," for a specific structural reason:

- **Latin *do*-type verbs use indirective alignment.** The recipient of *give,
  tell, show, entrust* goes in the **dative**, and Latin UD treats a governed
  dative as **`obl:arg`**, not `iobj` — recipient or not. This is a deliberate,
  case-driven analysis (~4,397 recipient-slot datives are `obl:arg` across the
  corpus; essentially none are `iobj`). So the English reflex "dative = indirect
  object = `iobj`" is **wrong for Latin UD**.
- **The one coherent home for `iobj` is the double-accusative construction.** A
  small closed class of verbs governs *two* accusatives — a person and a thing
  (*doceo puerōs grammaticam*, "I teach the boys grammar"). Here the non-patient
  (person) accusative is a genuine second core object. The UD Latin page even
  suggests the label `sobj` ("second object") would describe it better than
  "indirect object."

So in Latin the only well-defined `iobj` is **the person-accusative of a
double-accusative verb**. Dative recipients are `obl:arg`; prepositional or
adjunct datives/ablatives are `obl`.

## 2. LatinCy policy — Path A

LatinCy assigns `iobj` **only** to the person-accusative of a double-accusative
verb, and assigns it **positively from structure**, never by trusting a source
treebank's label. Concretely:

- **`iobj` = the animate/personal accusative** (a `PRON`, `PROPN`, or
  `Animacy=Anim` token) under a verb in the double-accusative lexicon, when that
  verb has **two or more accusative dependents**. The other accusative stays
  `obj`.
- **Dative recipients → `obl:arg`** (Latin indirective alignment), *not* `iobj`.
- **Ethical / advantage / purpose datives → `obl`.**

This is "Path A" of the design handoff (§4) — the Latin-conventional, internally
consistent choice, as opposed to the cross-linguistic "promote recipients to
`iobj`" analysis (Path B), which LatinCy deliberately does **not** adopt.

The assignment lives in `scripts/harmonize/oblique_args.py`
(`reinstate_oblique_args`, `iobj_mode="double_acc"`), which runs in the
sentence-level post-processor for every treebank. It is the **sole** authority
for `iobj`: as of v3.10.12 it first demotes any source-native `iobj` (Pass 0 —
see §6), then re-derives the relation, so the label means exactly one thing
corpus-wide.

## 3. The double-accusative verb list

The closed class lives in `data/valency/double_acc_verbs.tsv` (16 lemmas), grouped
by traditional category:

- **teaching:** `doceo`, `edoceo`, `dedoceo`
- **asking / demanding:** `rogo`, `interrogo`, `posco`, `reposco`, `flagito`,
  `oro`, `exoro`, `obsecro`, `percontor`
- **concealing:** `celo`
- **reminding:** `moneo`, `admoneo`, `commoneo`

These are the only verbs under which LatinCy will emit `iobj`. Note the person /
thing split is not fixed to one order: with *moneo*-family verbs the **thing**
reminded-of is often the second object, so the animacy signal — not word order —
decides which accusative is `iobj`.

## 4. Worked examples — `iobj` = YES

Notation: `form` (Case, UPOS) — deprel → head.

**(a) `doceo` + two accusatives (the archetype).** *doceō puerōs grammaticam*
("I teach the boys grammar"):

```
doceō        (VERB)              root
puerōs       (Acc, NOUN/anim)    iobj → doceō     ← the person taught
grammaticam  (Acc, NOUN)         obj  → doceō     ← the thing taught
```

**(b) ITTB, real corpus sentence.** *…hanc … vēritātem … scrīptūra nōs docet*
("scripture teaches **us** this truth"):

```
docet     (VERB)         root
scrīptūra (Nom, NOUN)    nsubj → docet
nōs       (Acc, PRON)    iobj  → docet    ← person (pronoun ⇒ animate)
vēritātem (Acc, NOUN)    obj   → docet    ← thing
```

**(c) Perseus, *rogo*.** *ovem rogābat cervus modium trīticī* ("the stag kept
asking the sheep for a peck of wheat"):

```
rogābat  (VERB)        root
cervus   (Nom, NOUN)   nsubj → rogābat
ovem     (Acc, NOUN)   iobj  → rogābat    ← person asked
modium   (Acc, NOUN)   obj   → rogābat    ← thing asked for
```

**(d) `interrogo`, pronoun person-object.** *quid mē interrogās…* ("why do you
ask **me**…"):

```
interrogās (VERB)        root
mē         (Acc, PRON)   iobj → interrogās   ← person questioned
quid       (Acc, PRON)   obj  → interrogās   ← thing questioned about
```

## 5. Contrast — `iobj` = NO (the common learner error)

**(a) Dative recipient is `obl:arg`, not `iobj`.** *dō tibi librum* ("I give you
a book") — the English "indirect object" intuition wants `iobj(dō, tibi)`, but
Latin UD keeps the recipient in its dative slot as a governed argument:

```
dō      (VERB)        root
tibi    (Dat, PRON)   obl:arg → dō     ← recipient — NOT iobj
librum  (Acc, NOUN)   obj     → dō
```

**(b) A treebank that natively tagged the recipient `iobj` is overridden.**
Harrington's source annotated dative indirect objects as `iobj` (e.g. *…aurum
Caelio commodāsse…*, "that he lent the gold to Caelius"). LatinCy realigns this
to policy — `Caeliō` (Dat) → `obl:arg`, not `iobj`. See §6.

**(c) Ethical / advantage datives are `obl`.** *mihi* in *quid mihi Celsus agit?*
("what is Celsus doing — tell me?") is an ethical dative, an adjunct, not a core
argument → `obl`.

**Rule of thumb for the tutorial:** if the candidate is **dative**, it is never
`iobj` in LatinCy (it is `obl:arg` if governed, `obl` if adjunct). Only a
**second accusative under a teaching/asking/concealing/reminding verb** is
`iobj`.

## 6. How `iobj` is assigned (provenance)

`reinstate_oblique_args` is the single source of truth. For each sentence:

1. **Pass 0 — demote source-native `iobj` (v3.10.12).** Any incoming `iobj` is
   neutralized by case so the source label is never trusted: `Dat`/`Abl` →
   `obl:arg`, `Acc` → `obj`, `Nom`/`Voc` → `obl`. This closed two leaks — the
   Harrington converter's `D-IO → iobj` mapping (≈701 dative recipients, now
   `obl:arg`; the converter also now maps `D-IO → obl:arg` directly,
   `scripts/treebanks/perseus_xml.py`) and LLCT's ~28 charter-Latin `iobj`
   mislabels (`Case=Nom`/`Acc`, now `obl`/`obj`).
2. **Pass 2 — assign Path A `iobj`.** Under a `double_acc_verbs.tsv` verb with ≥2
   accusative dependents, the animate/personal accusative → `iobj`.

The net effect: `iobj` is small, high-precision, and uniform — every `iobj` in
the corpus is a `Case=Acc` person-object of a listed double-accusative verb. The
reconciliation took the processed corpus from 773 `iobj` tokens (≈91% of them
Harrington dative recipients) down to **40** — 36 train / 1 dev / 3 test in the
combined splits — with **0** dative or nominative `iobj` remaining in any split
of any treebank.

## 7. Caveats

- **`iobj` is deliberately sparse** (a few dozen tokens corpus-wide). It is a
  high-precision, low-recall label; a parser will under-produce it unless
  oversampled. This is expected, not a defect — see handoff §6.
- **Path A diverges from cross-linguistic UD** (which makes dative recipients
  `iobj`). This is a documented, defensible Latin-UD position; if LatinCy data
  ever flows back upstream, coordinate before promoting recipients (Path B).
- **Animacy fallback.** Where an `Animacy` feature is absent, personhood is
  inferred from `PRON`/`PROPN`; a rare animate common-noun person-object may be
  missed and left as `obj`.

<hr>

Documentation based on code generated by Claude Code; revised and reviewed by [diyclassics](https://github.com/diyclassics). Last updated 2026-12-27.
