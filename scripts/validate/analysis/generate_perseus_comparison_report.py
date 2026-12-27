#!/usr/bin/env python3
"""Generate Perseus vs CIRCSE comparison report for harmonization planning."""

import conllu
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime
import json

def analyze_treebank(files, name):
    """Analyze a treebank and return statistics."""
    upos_counts = Counter()
    xpos_counts = Counter()
    deprel_counts = Counter()
    morph_features = Counter()
    lemma_upos = defaultdict(Counter)  # lemma -> UPOS counts

    total_tokens = 0
    total_sentences = 0

    for file_path in files:
        if not file_path.exists():
            print(f"  File not found: {file_path}")
            continue

        with open(file_path, 'r', encoding='utf-8') as f:
            sentences = conllu.parse(f.read())

        total_sentences += len(sentences)

        for sentence in sentences:
            for token in sentence:
                if isinstance(token['id'], int):
                    total_tokens += 1
                    upos = token.get('upos', '_')
                    xpos = token.get('xpos', '_')
                    deprel = token.get('deprel', '_')
                    lemma = token.get('lemma', '_')

                    upos_counts[upos] += 1
                    xpos_counts[xpos] += 1
                    deprel_counts[deprel] += 1
                    lemma_upos[lemma][upos] += 1

                    feats = token.get('feats')
                    if feats:
                        for feat, value in feats.items():
                            morph_features[f"{feat}={value}"] += 1

    return {
        'name': name,
        'total_tokens': total_tokens,
        'total_sentences': total_sentences,
        'upos_counts': upos_counts,
        'xpos_counts': xpos_counts,
        'deprel_counts': deprel_counts,
        'morph_features': morph_features,
        'lemma_upos': lemma_upos,
    }

def find_conflicts(circse, perseus):
    """Find lemmas with different UPOS distributions between treebanks."""
    conflicts = []

    # Get all lemmas present in both
    circse_lemmas = set(circse['lemma_upos'].keys())
    perseus_lemmas = set(perseus['lemma_upos'].keys())
    shared_lemmas = circse_lemmas & perseus_lemmas

    for lemma in shared_lemmas:
        c_dist = circse['lemma_upos'][lemma]
        p_dist = perseus['lemma_upos'][lemma]

        # Get dominant UPOS for each
        c_dominant = c_dist.most_common(1)[0][0] if c_dist else None
        p_dominant = p_dist.most_common(1)[0][0] if p_dist else None

        if c_dominant != p_dominant:
            c_total = sum(c_dist.values())
            p_total = sum(p_dist.values())

            # Only report if there's meaningful frequency
            if c_total >= 3 or p_total >= 3:
                conflicts.append({
                    'lemma': lemma,
                    'circse_dominant': c_dominant,
                    'circse_dist': dict(c_dist),
                    'circse_total': c_total,
                    'perseus_dominant': p_dominant,
                    'perseus_dist': dict(p_dist),
                    'perseus_total': p_total,
                })

    # Sort by total frequency (both treebanks combined)
    conflicts.sort(key=lambda x: -(x['circse_total'] + x['perseus_total']))

    return conflicts

def main():
    processed_dir = Path("assets/processed")

    # Analyze both treebanks
    print("Analyzing CIRCSE...")
    circse = analyze_treebank([
        processed_dir / "la_circse-ud-train.conllu",
        processed_dir / "la_circse-ud-dev.conllu",
        processed_dir / "la_circse-ud-test.conllu",
    ], "CIRCSE")
    print(f"  {circse['total_tokens']:,} tokens, {circse['total_sentences']:,} sentences")

    print("Analyzing Perseus...")
    perseus = analyze_treebank([
        processed_dir / "la_perseus-ud-train.conllu",
        processed_dir / "la_perseus-ud-test.conllu",
    ], "Perseus")
    print(f"  {perseus['total_tokens']:,} tokens, {perseus['total_sentences']:,} sentences")

    # Find conflicts
    print("Finding UPOS conflicts...")
    conflicts = find_conflicts(circse, perseus)
    print(f"  Found {len(conflicts)} lemmas with different dominant UPOS")

    # Generate report
    report_dir = Path("reports/perseus-comparison")
    report_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with open(report_dir / "perseus-vs-circse.md", 'w') as f:
        f.write(f"""# Perseus vs CIRCSE Comparison Report

**Generated**: {timestamp}
**Purpose**: Identify harmonization needs for Step 2 (Add Perseus)

---

## Corpus Statistics

| Treebank | Sentences | Tokens |
|----------|----------:|-------:|
| CIRCSE | {circse['total_sentences']:,} | {circse['total_tokens']:,} |
| Perseus | {perseus['total_sentences']:,} | {perseus['total_tokens']:,} |
| **Combined** | **{circse['total_sentences'] + perseus['total_sentences']:,}** | **{circse['total_tokens'] + perseus['total_tokens']:,}** |

---

## UPOS Distribution Comparison

| UPOS | CIRCSE | CIRCSE % | Perseus | Perseus % | Difference |
|------|-------:|---------:|--------:|----------:|-----------:|
""")
        all_upos = set(circse['upos_counts'].keys()) | set(perseus['upos_counts'].keys())
        for upos in sorted(all_upos):
            c_count = circse['upos_counts'].get(upos, 0)
            p_count = perseus['upos_counts'].get(upos, 0)
            c_pct = c_count / circse['total_tokens'] * 100 if circse['total_tokens'] > 0 else 0
            p_pct = p_count / perseus['total_tokens'] * 100 if perseus['total_tokens'] > 0 else 0
            diff = p_pct - c_pct
            diff_str = f"+{diff:.1f}%" if diff > 0 else f"{diff:.1f}%"
            f.write(f"| {upos} | {c_count:,} | {c_pct:.1f}% | {p_count:,} | {p_pct:.1f}% | {diff_str} |\n")

        f.write("""
---

## Dependency Relation Comparison

### Relations unique to each treebank

""")
        circse_deprels = set(circse['deprel_counts'].keys())
        perseus_deprels = set(perseus['deprel_counts'].keys())

        circse_only = circse_deprels - perseus_deprels
        perseus_only = perseus_deprels - circse_deprels

        if circse_only:
            f.write("**CIRCSE only:**\n")
            for deprel in sorted(circse_only):
                count = circse['deprel_counts'][deprel]
                f.write(f"- `{deprel}`: {count:,}\n")
            f.write("\n")

        if perseus_only:
            f.write("**Perseus only:**\n")
            for deprel in sorted(perseus_only):
                count = perseus['deprel_counts'][deprel]
                f.write(f"- `{deprel}`: {count:,}\n")
            f.write("\n")

        f.write("""
---

## UPOS Conflicts (Different dominant tag for same lemma)

These lemmas have different primary UPOS tags between CIRCSE and Perseus.
**Action required**: Harmonize to CIRCSE standard per reference guidelines.

| Lemma | CIRCSE Tag | Count | Perseus Tag | Count | Recommendation |
|-------|------------|------:|-------------|------:|----------------|
""")
        for conflict in conflicts[:50]:  # Top 50 conflicts
            lemma = conflict['lemma']
            c_dom = conflict['circse_dominant']
            c_total = conflict['circse_total']
            p_dom = conflict['perseus_dominant']
            p_total = conflict['perseus_total']

            # Recommendation based on CIRCSE as reference
            rec = f"→ {c_dom}" if c_total > 0 else "Review"

            f.write(f"| {lemma} | {c_dom} | {c_total} | {p_dom} | {p_total} | {rec} |\n")

        f.write(f"""

**Total conflicts found**: {len(conflicts)}

---

## Key Harmonization Issues

### 1. nec/neque

**Issue**: `nec` tagged as CCONJ but with `advmod:emph` deprel in Perseus

| Pattern | CIRCSE | Perseus |
|---------|-------:|--------:|
| CCONJ + cc | 111 | 28 |
| CCONJ + advmod:emph | 0 | 14 |
| CCONJ + advmod:neg | 2 | 0 |

**Analysis**: In Perseus, `nec` sometimes functions as negative emphatic ("and not...")
rather than coordinating conjunction. CIRCSE consistently treats as CCONJ + cc.

**Recommendation**: Harmonize to CIRCSE standard:
- If UPOS=CCONJ, deprel should be `cc`
- OR change UPOS to PART/ADV for emphatic uses

### 2. Discourse Particles

Check if Perseus uses CCONJ for particles that CIRCSE marks as PART:
- autem, igitur, enim, quidem, nam

### 3. Indefinite Pronouns

Verify Perseus nihil/nemo are correctly PRON (systematic harmonization applied).

---

## Morphological Feature Comparison

### Features unique to each treebank

""")
        circse_feats = set(circse['morph_features'].keys())
        perseus_feats = set(perseus['morph_features'].keys())

        circse_only_feats = circse_feats - perseus_feats
        perseus_only_feats = perseus_feats - circse_feats

        if circse_only_feats:
            f.write("**CIRCSE only features** (may need to add to Perseus):\n")
            feat_groups = defaultdict(list)
            for feat in circse_only_feats:
                base = feat.split('=')[0]
                feat_groups[base].append(feat)
            for base in sorted(feat_groups.keys()):
                feats = feat_groups[base]
                f.write(f"- {base}: {', '.join(sorted(feats))}\n")
            f.write("\n")

        if perseus_only_feats:
            f.write("**Perseus only features** (review for consistency):\n")
            feat_groups = defaultdict(list)
            for feat in perseus_only_feats:
                base = feat.split('=')[0]
                feat_groups[base].append(feat)
            for base in sorted(feat_groups.keys()):
                feats = feat_groups[base]
                f.write(f"- {base}: {', '.join(sorted(feats))}\n")
            f.write("\n")

        f.write("""
---

## Next Steps

1. **Implement harmonization rules** for identified conflicts
2. **Create combined corpus**: CIRCSE + Perseus
3. **Retrain model** on combined data
4. **Compare metrics** to CIRCSE baseline

---

*Generated for LatinCy v3.9.0 incremental treebank training*
""")

    print(f"✅ Report saved to: {report_dir / 'perseus-vs-circse.md'}")

    # Save JSON for programmatic access
    with open(report_dir / "conflicts.json", 'w') as f:
        json.dump({
            'timestamp': timestamp,
            'circse_stats': {
                'tokens': circse['total_tokens'],
                'sentences': circse['total_sentences'],
                'upos_counts': dict(circse['upos_counts']),
            },
            'perseus_stats': {
                'tokens': perseus['total_tokens'],
                'sentences': perseus['total_sentences'],
                'upos_counts': dict(perseus['upos_counts']),
            },
            'conflicts': conflicts[:100],  # Top 100 for JSON
        }, f, indent=2)

    print(f"✅ Conflicts JSON saved to: {report_dir / 'conflicts.json'}")

if __name__ == "__main__":
    main()
