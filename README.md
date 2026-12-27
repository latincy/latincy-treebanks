<img src="https://raw.githubusercontent.com/latincy/latincy-treebanks/main/assets/latincy-treebanks-logo.jpg" alt="LatinCy Treebanks" width="400">

[![Version](https://img.shields.io/badge/version-0.4.0-blue.svg)](CHANGELOG.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Universal Dependencies](https://img.shields.io/badge/UD-compatible-brightgreen.svg)](https://universaldependencies.org/)

**Harmonized Latin treebanks for NLP training and evaluation.**

Unified corpus combining eight Latin treebank sources -- six Universal Dependencies treebanks (PROIEL, ITTB, CIRCSE, LLCT, Perseus, UDante), LASLA, and Harrington -- with systematic lemmatization, morphosyntactic, and dependency relation harmonization. Produces training data for [LatinCy](https://huggingface.co/latincy) spaCy models.

<p align="center"><img src="https://raw.githubusercontent.com/latincy/latincy-treebanks/main/assets/latincy-treebanks-v0_4-cover.png" alt="LatinCy Treebanks v0.4, inter arbores: two trees from Gesner's woodcut of the gulo" width="400"></p>
<p align="center"><sub>« Inter arbores » — the trees from "De gulone" in Conrad Gesner's <i>Historiae animalium liber primus de quadrupedibus viviparis</i> (1551), p. 623; <a href="https://archive.org/details/bub_gb_7z8ZzHJ_WRMC/page/623/mode/1up">Internet Archive</a></sub></p>

## Quick Start

```bash
# 1. Fetch the 6 open UD treebanks
weasel assets

# 2. Fetch LASLA and Harrington (not plain UD-GitHub repos, own pinned scripts)
bash scripts/treebanks/fetch_lasla_sources.sh
bash scripts/build_harrington.sh

# 3. Harmonize everything
.venv/bin/python scripts/process_treebank.py --treebank all --force

# 4. Combine into the training corpus
.venv/bin/python scripts/build_combined.py --processed assets/processed --out assets/combined

# Result: harmonized per-treebank CoNLL-U in assets/processed/
# Combined training corpus in assets/combined/
```

No raw or processed treebank data is published in this repo (see LICENSE terms
per source) -- only the code to fetch and reproduce it.

## Treebanks

| Treebank | Source | Train | Dev | Test |
|----------|--------|------:|----:|-----:|
| **PROIEL** | Annotated New Testament + ancient texts | 16,194 | 1,233 | 1,260 |
| **LASLA** | Classical & post-classical prose/verse corpus | 80,938 | -- | -- |
| **ITTB** | Index Thomisticus Treebank (Thomas Aquinas) | 23,774 | 2,155 | 2,190 |
| **CIRCSE** | Current active treebanking (ongoing) | 762 | 70 | 832 |
| **LLCT** | Medieval legal Latin documents | 7,289 | 850 | 884 |
| **Perseus** | Classical texts (Ovid, Cicero, Virgil) | 1,334 | -- | 939 |
| **UDante** | Dante's Latin works | 1,412 | 492 | 606 |
| **Harrington** | Silver treebank (student-annotated, Perseus texts) | 4,895 | -- | -- |
| **Combined** | 0.4.0 training corpus | **136,286** | **4,800** | **6,711** |

Sentence counts in 0.4.0. LASLA and Harrington enter the combined corpus as training data only. When the combined corpus is built, train sentences that repeat a dev or test sentence are dropped.

Combined train is the per-source train sentences (136,598), less the 694 that repeat a dev or test sentence, plus 382 lowercased copies of sentences whose first word is capitalized but not a proper noun (sentence-initial capitals are editorial in Latin, so models should not learn them as a proper-noun signal). Combined dev and test are the sums of the per-source splits.

## Harmonization Features

All treebanks are aligned to a single set of conventions, resolving systematic annotation differences:

### Lemmatization
- **Prefix assimilation** — *adpello* → **appello**, *inritus* → **irritus** (UD standard form)
- **Syncope** — *periclum* → **periculum**, *saeclum* → **saeculum**
- **Greek loanwords** — *cumba* → **cymba** (etymological *y*, not u/y normalization)
- **Function-word folds** — *a* → **ab**, *e* → **ex**, *ac* → **atque**, *nec* → **neque**
- **Verb lemma gate** — All verb lemmas are 1st sg. present indicative (no infinitives, no 3sg for semideponents)

See the [lemmatization guidelines](docs/lemmatization-guidelines.md) for the full specification.

### Morphology
- **Polarity=Neg** for negation particles (*non*, *ne*, *nec*)
- **Person/Number harmonization** — Consistent reflexive pronoun tagging (PRON → *sui*)
- **Aspect markers** — Perfective/imperfective signal in tense/aspect features

### Syntactic Relations
- **Predicative vs. attributive** — *omnis* in *omnis populus* (det) vs. *omnes* as predicate (amod or acl)
- **Adverbial modifiers** — Adverbs on verbs; temporal/locative prepositions on nominals
- **Clitics & enclitics** — Enclitic *-que*, *-ne* attached to preceding token; clitic pronouns as functional heads

## Building

```bash
# Fetch: 6 UD treebanks via weasel, LASLA + Harrington via their own pinned scripts
weasel assets
bash scripts/treebanks/fetch_lasla_sources.sh
bash scripts/build_harrington.sh

# Harmonize each source (standardization, lemma/morph/syntax corrections)
.venv/bin/python scripts/process_treebank.py --treebank all --force

# Combine into the training corpus
.venv/bin/python scripts/build_combined.py --processed assets/processed --out assets/combined

# Validate + snapshot a training-ready version
.venv/bin/python scripts/validate/validate_conllu.py --input-dir assets/processed
.venv/bin/python scripts/validate/audit_combined.py assets/combined
bash scripts/snapshot-treebanks.sh --version <X.Y.Z>
```

Sources are pinned: the six UD treebanks to UD release r2.17 (`project.yml`), LASLA to v1.0.1 and Harrington to commit `bef859dc` (their fetch scripts). Two lemma lists the harmonizer reads, `assets/casing_consensus.json` and `assets/propn_upos_consensus.json`, are kept in the repo at the bytes the release used. `requirements-build.lock.txt` records the Python environment of the build. A rebuild is checked against the release with `shasum -a 256 -c checksums.sha256`; for 0.4.0, a clean clone with freshly fetched sources matches all 27 files.

Pipeline stages:
1. **standardize** — Download raw UD treebanks, split train/dev/test per UD conventions
2. **harmonize** — Apply lemmatization, morphology, and syntactic relation harmonization (see `scripts/harmonize/`)
3. **convert** — Reformat to spaCy DocBin format (`outputs/`)
4. **audit** — Generate reports on harmonization coverage, conflicts resolved

## Testing & QA

```bash
# Run the test suite
.venv/bin/python -m pytest tests

# Audit treebank alignment
weasel run audit
```

Test coverage:
- Regression tests covering lemmatization, morphology and syntactic relations
- Per-treebank conflict audits (e.g., lemma inconsistency across ITTB/PROIEL)
- Form-lemma consistency checks (e.g., *esse* ambiguity between *sum* and *edo*)

## Data Quality

Every change comes from a committed rule or map, on one of four grounds:
1. **Consensus**: the majority reading across the UD gold, or one vote per source.
2. **Known error**: a verified mistake in a source, fixed from a hand-checked map.
3. **LatinCy policy**: a convention chosen where sources disagree with no majority (e.g. one feature set per lemma and UPOS; *sum* is always AUX).
4. **Structure**: sentence-level repairs (final punctuation, root attachment, splits at `;`/`:`).

## Contributing

Issues, bug reports, and harmonization corrections welcome. Please include:
- Treebank name and token ID (if possible)
- Current annotation and proposed change
- Rationale (citation standard, frequency, UD precedent, etc.)

---

**Downstream**: [LatinCy](https://huggingface.co/latincy) spaCy models are trained on this corpus.

**Part of**: LatinCy ecosystem for Latin NLP.

## Credits

This corpus is built from the treebanks below. Each keeps its own license; the harmonized and combined files follow the most restrictive of them (CC BY-NC-SA 4.0) and are not published here.

<!-- credits:start (generated from the LatinCy resource catalog; do not edit by hand) -->
| Source | Rights holder | License | Use |
|---|---|---|---|
| [Ancient Greek and Latin Dependency Treebank 2.1, Latin (PerseusDL/treebank_data)](https://github.com/PerseusDL/treebank_data) | The Perseus Digital Library, Tufts University | CC BY-SA 3.0 | included, evaluation |
| [Gesner, Historiae animalium lib. 1: De quadrupedibus viviparis (Zurich: Froschauer, 1551)](https://archive.org/details/bub_gb_7z8ZzHJ_WRMC) | Conrad Gesner (d. 1565) | Public domain | included |
| [Harrington trees (Perseids)](https://github.com/perseids-publications/harrington-trees) | J. M. Harrington and students; The Perseids Project | CC BY-SA 4.0 | included |
| [LASLA (CIRCSE/LASLA, CoNLL-U-P)](https://github.com/CIRCSE/LASLA) | LASLA, Université de Liège; LiLa / CIRCSE, Università Cattolica del Sacro Cuore | CC BY-NC-SA 4.0 | included |
| [UD_Latin-CIRCSE](https://github.com/UniversalDependencies/UD_Latin-CIRCSE) | Iurescia, Federica; Gamba, Federica; Cecchini, Flavio Massimiliano et al. | CC BY-SA 4.0 | included |
| [UD_Latin-ITTB](https://github.com/UniversalDependencies/UD_Latin-ITTB) | Passarotti, Marco; Testori, Marinella; Zeman, Daniel et al. | CC BY-NC-SA 3.0 | included |
| [UD_Latin-LLCT](https://github.com/UniversalDependencies/UD_Latin-LLCT) | Korkiakangas, Timo; Cecchini, Flavio Massimiliano; Passarotti, Marco | CC BY-SA 4.0 | included |
| [UD_Latin-Perseus](https://github.com/UniversalDependencies/UD_Latin-Perseus) | Celano, Giuseppe G. A.; Zeman, Daniel; Gamba, Federica | CC BY-NC-SA 2.5 | included |
| [UD_Latin-PROIEL](https://github.com/UniversalDependencies/UD_Latin-PROIEL) | Haug, Dag | CC BY-NC-SA 4.0 | included |
| [UD_Latin-UDante](https://github.com/UniversalDependencies/UD_Latin-UDante) | Cecchini, Flavio Massimiliano; Moretti, Giovanni; Passarotti, Marco et al. | CC BY-SA 4.0 | included |
| [Wiktionary (Latin), via Kaikki](https://kaikki.org/dictionary/Latin/) | Wiktionary contributors (Wikimedia Foundation); extraction by Tatu Ylonen (Kaikki/wiktextract) | CC BY-SA 4.0 / GFDL-1.3 | consulted |
<!-- credits:end -->

## Works Cited

- Gamba, Federica, and Daniel Zeman. 2023a. "Universalising Latin Universal Dependencies: A Harmonisation of Latin Treebanks in UD." In *Proceedings of the Sixth Workshop on Universal Dependencies (UDW, GURT/SyntaxFest 2023)*, 7–16. Washington, D.C.: Association for Computational Linguistics. https://aclanthology.org/2023.udw-1.2/.
- Gamba, Federica, and Daniel Zeman. 2023b. "Latin Morphology through the Centuries: Ensuring Consistency for Better Language Processing." In *Proceedings of the Ancient Language Processing Workshop*, 59–67. Varna, Bulgaria: INCOMA Ltd. https://aclanthology.org/2023.alp-1.7/.
- Nivre, Joakim, Marie-Catherine de Marneffe, Filip Ginter, Jan Hajič, Christopher D. Manning, Sampo Pyysalo, Sebastian Schuster, Francis Tyers, and Daniel Zeman. 2020. "Universal Dependencies v2: An Evergrowing Multilingual Treebank Collection." In *Proceedings of the Twelfth Language Resources and Evaluation Conference*, 4034–4043. Marseille: European Language Resources Association. https://aclanthology.org/2020.lrec-1.497/.

## Citation

No formal publication for this corpus yet. If you use it in research, please cite the
repository directly:

```bibtex
@software{burns_latincy_treebanks,
  title = {LatinCy Treebanks},
  author = {Burns, Patrick J.},
  url = {https://github.com/latincy/latincy-treebanks},
  license = {MIT}
}
```

## License

Code: MIT (see [LICENSE](LICENSE)). Data files in this repo derived from the treebanks (the lemma lists under `assets/` and the tables under `data/feats`, `data/upos` and `data/conformance`): CC BY-NC-SA 4.0, following their inputs; see `SOURCES.toml`.

<hr>

Documentation based on code generated by Claude Code; revised and reviewed by [diyclassics](https://github.com/diyclassics). Last updated 2026-12-27.
