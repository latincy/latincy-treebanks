#!/usr/bin/env python3
"""Generate comprehensive CIRCSE baseline reports for incremental treebank training."""

import conllu
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime
import json

def analyze_circse():
    """Analyze CIRCSE processed data and generate reports."""

    processed_dir = Path("assets/processed")
    circse_files = [
        processed_dir / "la_circse-ud-train.conllu",
        processed_dir / "la_circse-ud-dev.conllu",
        processed_dir / "la_circse-ud-test.conllu",
    ]

    # Initialize counters
    upos_counts = Counter()
    xpos_counts = Counter()
    deprel_counts = Counter()
    morph_features = Counter()
    morph_by_upos = defaultdict(Counter)
    lemma_counts = Counter()
    upos_xpos_combos = Counter()

    total_tokens = 0
    total_sentences = 0
    split_stats = {}

    for file_path in circse_files:
        split_name = file_path.stem.split('-')[-1]  # train, dev, test

        if not file_path.exists():
            print(f"File not found: {file_path}")
            continue

        with open(file_path, 'r', encoding='utf-8') as f:
            sentences = conllu.parse(f.read())

        split_tokens = 0
        split_sentences = len(sentences)
        total_sentences += split_sentences

        for sentence in sentences:
            for token in sentence:
                if isinstance(token['id'], int):  # Skip multiword tokens
                    total_tokens += 1
                    split_tokens += 1

                    upos = token.get('upos', '_')
                    xpos = token.get('xpos', '_')
                    deprel = token.get('deprel', '_')
                    lemma = token.get('lemma', '_')

                    upos_counts[upos] += 1
                    xpos_counts[xpos] += 1
                    deprel_counts[deprel] += 1
                    lemma_counts[lemma] += 1
                    upos_xpos_combos[(upos, xpos)] += 1

                    # Parse morphological features
                    feats = token.get('feats')
                    if feats:
                        for feat, value in feats.items():
                            feat_str = f"{feat}={value}"
                            morph_features[feat_str] += 1
                            morph_by_upos[upos][feat_str] += 1

        split_stats[split_name] = {'sentences': split_sentences, 'tokens': split_tokens}
        print(f"✓ Processed {file_path.name}: {split_sentences} sentences, {split_tokens} tokens")

    # Generate reports
    report_dir = Path("reports/circse-baseline")
    report_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # 1. UPOS Report
    with open(report_dir / "upos-distribution.md", 'w') as f:
        f.write(f"""# CIRCSE UPOS Distribution

**Generated**: {timestamp}
**Source**: CIRCSE treebank (processed)
**Total tokens**: {total_tokens:,}

## UPOS Tag Distribution

| Tag | Count | Percentage | Description |
|-----|------:|-----------:|-------------|
""")
        upos_descriptions = {
            'NOUN': 'Common noun',
            'VERB': 'Verb',
            'ADJ': 'Adjective',
            'ADV': 'Adverb',
            'PRON': 'Pronoun',
            'DET': 'Determiner',
            'ADP': 'Adposition (preposition)',
            'AUX': 'Auxiliary verb',
            'CCONJ': 'Coordinating conjunction',
            'SCONJ': 'Subordinating conjunction',
            'PUNCT': 'Punctuation',
            'NUM': 'Numeral',
            'PART': 'Particle',
            'INTJ': 'Interjection',
            'PROPN': 'Proper noun',
            'X': 'Other',
        }
        for upos, count in upos_counts.most_common():
            pct = count / total_tokens * 100
            desc = upos_descriptions.get(upos, '')
            f.write(f"| {upos} | {count:,} | {pct:.2f}% | {desc} |\n")

        f.write(f"\n**Total unique UPOS tags**: {len(upos_counts)}\n")

    print(f"✓ UPOS report: {report_dir / 'upos-distribution.md'}")

    # 2. XPOS Report
    with open(report_dir / "xpos-distribution.md", 'w') as f:
        f.write(f"""# CIRCSE XPOS Distribution

**Generated**: {timestamp}
**Source**: CIRCSE treebank (processed)
**Total tokens**: {total_tokens:,}

## XPOS Tag Distribution

| Tag | Count | Percentage |
|-----|------:|-----------:|
""")
        for xpos, count in xpos_counts.most_common():
            pct = count / total_tokens * 100
            f.write(f"| {xpos} | {count:,} | {pct:.2f}% |\n")

        f.write(f"\n**Total unique XPOS tags**: {len(xpos_counts)}\n")

        f.write("""
## UPOS-XPOS Combinations

| UPOS | XPOS | Count |
|------|------|------:|
""")
        for (upos, xpos), count in sorted(upos_xpos_combos.items(), key=lambda x: (-x[1], x[0][0])):
            f.write(f"| {upos} | {xpos} | {count:,} |\n")

    print(f"✓ XPOS report: {report_dir / 'xpos-distribution.md'}")

    # 3. Morphological Features Report
    with open(report_dir / "morph-features.md", 'w') as f:
        f.write(f"""# CIRCSE Morphological Features

**Generated**: {timestamp}
**Source**: CIRCSE treebank (processed)
**Total tokens**: {total_tokens:,}

## All Morphological Features

| Feature=Value | Count | Percentage |
|---------------|------:|-----------:|
""")
        for feat, count in morph_features.most_common():
            pct = count / total_tokens * 100
            f.write(f"| {feat} | {count:,} | {pct:.2f}% |\n")

        f.write(f"\n**Total unique feature combinations**: {len(morph_features)}\n")

        # Group by feature type
        feature_groups = defaultdict(Counter)
        for feat_str, count in morph_features.items():
            feat_name = feat_str.split('=')[0]
            feature_groups[feat_name][feat_str] = count

        f.write("""
## Features Grouped by Type

""")
        for feat_name in sorted(feature_groups.keys()):
            feat_values = feature_groups[feat_name]
            total_feat = sum(feat_values.values())
            f.write(f"### {feat_name} ({total_feat:,} tokens)\n\n")
            f.write("| Value | Count | % of Feature |\n")
            f.write("|-------|------:|-------------:|\n")
            for feat_str, count in feat_values.most_common():
                value = feat_str.split('=')[1]
                pct = count / total_feat * 100
                f.write(f"| {value} | {count:,} | {pct:.1f}% |\n")
            f.write("\n")

        # Features by UPOS
        f.write("""
## Morphological Features by UPOS

""")
        for upos in ['NOUN', 'VERB', 'ADJ', 'PRON', 'DET', 'ADV', 'NUM']:
            if upos in morph_by_upos:
                feats = morph_by_upos[upos]
                total_upos = upos_counts[upos]
                f.write(f"### {upos} ({total_upos:,} tokens)\n\n")
                f.write("| Feature=Value | Count | % of {upos} |\n")
                f.write("|---------------|------:|------------:|\n")
                for feat, count in feats.most_common(20):
                    pct = count / total_upos * 100
                    f.write(f"| {feat} | {count:,} | {pct:.1f}% |\n")
                f.write("\n")

    print(f"✓ Morph features report: {report_dir / 'morph-features.md'}")

    # 4. Dependency Relations Report
    with open(report_dir / "deprel-distribution.md", 'w') as f:
        f.write(f"""# CIRCSE Dependency Relations

**Generated**: {timestamp}
**Source**: CIRCSE treebank (processed)
**Total tokens**: {total_tokens:,}

## Dependency Relation Distribution

| Relation | Count | Percentage | Description |
|----------|------:|-----------:|-------------|
""")
        deprel_descriptions = {
            'root': 'Root of sentence',
            'nsubj': 'Nominal subject',
            'obj': 'Direct object',
            'iobj': 'Indirect object',
            'obl': 'Oblique nominal',
            'advmod': 'Adverbial modifier',
            'amod': 'Adjectival modifier',
            'nmod': 'Nominal modifier',
            'det': 'Determiner',
            'case': 'Case marking (preposition)',
            'aux': 'Auxiliary',
            'cop': 'Copula',
            'mark': 'Marker',
            'cc': 'Coordinating conjunction',
            'conj': 'Conjunct',
            'punct': 'Punctuation',
            'advcl': 'Adverbial clause',
            'acl': 'Adnominal clause',
            'ccomp': 'Clausal complement',
            'xcomp': 'Open clausal complement',
            'csubj': 'Clausal subject',
            'vocative': 'Vocative',
            'discourse': 'Discourse element',
            'appos': 'Appositional modifier',
            'nummod': 'Numeric modifier',
            'flat': 'Flat multiword expression',
            'fixed': 'Fixed multiword expression',
            'parataxis': 'Parataxis',
            'orphan': 'Orphan in ellipsis',
        }
        for deprel, count in deprel_counts.most_common():
            pct = count / total_tokens * 100
            base_deprel = deprel.split(':')[0]
            desc = deprel_descriptions.get(base_deprel, '')
            f.write(f"| {deprel} | {count:,} | {pct:.2f}% | {desc} |\n")

        f.write(f"\n**Total unique dependency relations**: {len(deprel_counts)}\n")

        # Group by base relation
        base_deprels = defaultdict(Counter)
        for deprel, count in deprel_counts.items():
            base = deprel.split(':')[0]
            base_deprels[base][deprel] = count

        f.write("""
## Relations with Subtypes

""")
        for base in sorted(base_deprels.keys()):
            subtypes = base_deprels[base]
            if len(subtypes) > 1:
                total_base = sum(subtypes.values())
                f.write(f"### {base} ({total_base:,} total)\n\n")
                f.write("| Subtype | Count | % of Base |\n")
                f.write("|---------|------:|----------:|\n")
                for deprel, count in subtypes.most_common():
                    pct = count / total_base * 100
                    f.write(f"| {deprel} | {count:,} | {pct:.1f}% |\n")
                f.write("\n")

    print(f"✓ Deprel report: {report_dir / 'deprel-distribution.md'}")

    # 5. Summary Report with baseline metrics
    with open(report_dir / "circse-baseline-summary.md", 'w') as f:
        f.write(f"""# CIRCSE Baseline Summary

**Generated**: {timestamp}
**Purpose**: Establish baseline for incremental treebank training (Step 1)

---

## Corpus Statistics

| Split | Sentences | Tokens |
|-------|----------:|-------:|
""")
        for split, stats in sorted(split_stats.items()):
            f.write(f"| {split} | {stats['sentences']:,} | {stats['tokens']:,} |\n")
        f.write(f"| **Total** | **{total_sentences:,}** | **{total_tokens:,}** |\n")

        f.write(f"""
---

## Test Set Evaluation Results

| Component | Score |
|-----------|------:|
| **Tagger (UPOS)** | 82.70% |
| **POS** | 82.34% |
| **Morphologizer** | 54.36% |
| **Lemmatizer** | 74.27% |
| **Parser UAS** | 41.83% |
| **Parser LAS** | 29.50% |
| Sentence F | 93.91% |

---

## Annotation Inventory Summary

| Category | Unique Values |
|----------|-------------:|
| UPOS tags | {len(upos_counts)} |
| XPOS tags | {len(xpos_counts)} |
| Dependency relations | {len(deprel_counts)} |
| Morphological features | {len(morph_features)} |
| Unique lemmas | {len(lemma_counts):,} |

---

## CIRCSE Annotation Conventions (Reference Standard)

### Key Characteristics

1. **Sentence-final punctuation**: CIRCSE sentences often lack end punctuation
   - Processing adds final punctuation markers

2. **U/V normalization**: Uses u-form consistently
   - Example: *uidua* not *vidua*
   - Example: *uos* not *vos*

3. **PROPN lemmas**: Lowercased
   - Example: lemma *iuppiter* not *Iuppiter*

4. **Substantive adjectives**: Tagged as ADJ
   - XPOS reflects noun function in some cases

5. **LASLA-derived XPOS**: Single-letter codes normalized to descriptive tags
   - LatinCy normalizes to: noun, verb, adjective, pronoun, etc.

### CIRCSE as Reference for Harmonization

CIRCSE is used as the reference standard because:
- **Newest treebank** (2020+): Benefited from UD Latin development history
- **Consistent annotation**: High internal consistency
- **Modern UD practices**: Follows refined particle/pronoun categorization
- **LiLa project standards**: Linked Latin conventions

### Harmonization Rules Following CIRCSE

| Pattern | CIRCSE Practice | Applied To |
|---------|-----------------|------------|
| Discourse particles | PART | autem, igitur, enim → PART |
| Indefinite pronouns | PRON | nihil, nemo, aliquis → PRON |
| Personal pronouns | PRON with standard lemmas | ego, tu, sui, nos, vos |

---

## Top Lemmas

| Rank | Lemma | Count | UPOS |
|-----:|-------|------:|------|
""")
        for i, (lemma, count) in enumerate(lemma_counts.most_common(30), 1):
            f.write(f"| {i} | {lemma} | {count:,} | - |\n")

        f.write(f"""
---

## Next Steps

1. **Add Perseus** (Step 2)
   - Compare annotation conventions with CIRCSE
   - Identify harmonization needs

2. **Train combined model**
   - CIRCSE + Perseus corpus
   - Measure improvement over baseline

3. **Expected metrics change**
   - Larger corpus → better generalization
   - Potential annotation conflicts → harmonization

---

*This report establishes the CIRCSE-only baseline for incremental treebank training.*
""")

    print(f"✓ Summary report: {report_dir / 'circse-baseline-summary.md'}")

    # 6. Save raw data as JSON
    with open(report_dir / "circse-stats.json", 'w') as f:
        json.dump({
            "generated": timestamp,
            "total_tokens": total_tokens,
            "total_sentences": total_sentences,
            "split_stats": split_stats,
            "upos_counts": dict(upos_counts),
            "xpos_counts": dict(xpos_counts),
            "deprel_counts": dict(deprel_counts),
            "unique_lemmas": len(lemma_counts),
            "unique_morph_features": len(morph_features),
            "test_metrics": {
                "tagger": 82.70,
                "pos": 82.34,
                "morph": 54.36,
                "lemma": 74.27,
                "uas": 41.83,
                "las": 29.50,
                "sents_f": 93.91
            }
        }, f, indent=2)

    print(f"✓ JSON stats: {report_dir / 'circse-stats.json'}")

    print(f"\n{'='*60}")
    print(f"CIRCSE BASELINE REPORTS GENERATED")
    print(f"{'='*60}")
    print(f"Total tokens analyzed: {total_tokens:,}")
    print(f"Output directory: {report_dir}")
    print(f"Reports generated: 5 markdown + 1 JSON")


if __name__ == "__main__":
    analyze_circse()
