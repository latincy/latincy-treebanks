#!/usr/bin/env python3
"""Error analysis for Latin NLP models.

Compares model predictions against gold standard CoNLL-U files to identify
systematic errors that could be addressed through corpus harmonization.

Usage:
    python scripts/error_analysis.py --model PATH --test-dir PATH --output PATH
"""

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

import conllu
import spacy
import typer
from rich.console import Console
from rich.table import Table

console = Console()


def load_conllu_sentences(filepath: Path) -> list:
    """Load sentences from CoNLL-U file."""
    with open(filepath, "r", encoding="utf-8") as f:
        return list(conllu.parse(f.read()))


def get_gold_tokens(sentence) -> list[dict]:
    """Extract gold tokens from CoNLL-U sentence, skipping multiword tokens."""
    tokens = []
    for token in sentence:
        # Skip multiword tokens (id is a tuple like (1, 2))
        if isinstance(token["id"], tuple):
            continue
        tokens.append({
            "id": token["id"],
            "form": token["form"],
            "lemma": token["lemma"],
            "upos": token["upos"],
            "xpos": token.get("xpos"),
            "feats": token.get("feats") or {},
            "head": token["head"],
            "deprel": token["deprel"],
        })
    return tokens


def analyze_errors(
    nlp,
    gold_sentences: list,
    treebank_name: str
) -> dict:
    """Compare model predictions to gold standard."""

    errors = {
        "upos": [],      # (gold, pred, form, lemma)
        "deprel": [],    # (gold, pred, form, lemma, gold_upos)
        "lemma": [],     # (gold, pred, form, gold_upos)
        "morph": [],     # (gold_feats, pred_feats, form, lemma)
    }

    totals = {
        "tokens": 0,
        "upos_correct": 0,
        "deprel_correct": 0,
        "lemma_correct": 0,
    }

    for sentence in gold_sentences:
        gold_tokens = get_gold_tokens(sentence)
        if not gold_tokens:
            continue

        # Reconstruct text and process with model
        text = " ".join(t["form"] for t in gold_tokens)
        doc = nlp(text)

        # Align tokens (simple approach: assumes same tokenization)
        if len(doc) != len(gold_tokens):
            # Tokenization mismatch - skip this sentence
            continue

        for gold, pred in zip(gold_tokens, doc):
            totals["tokens"] += 1

            # UPOS
            if gold["upos"] == pred.pos_:
                totals["upos_correct"] += 1
            else:
                errors["upos"].append({
                    "gold": gold["upos"],
                    "pred": pred.pos_,
                    "form": gold["form"],
                    "lemma": gold["lemma"],
                    "treebank": treebank_name,
                })

            # Deprel (normalize case — spaCy uses ROOT, CoNLL-U uses root)
            gold_deprel = gold["deprel"].lower()
            pred_deprel = pred.dep_.lower()
            if gold_deprel == pred_deprel:
                totals["deprel_correct"] += 1
            else:
                errors["deprel"].append({
                    "gold": gold_deprel,
                    "pred": pred_deprel,
                    "form": gold["form"],
                    "lemma": gold["lemma"],
                    "gold_upos": gold["upos"],
                    "treebank": treebank_name,
                })

            # Lemma
            if gold["lemma"] == pred.lemma_:
                totals["lemma_correct"] += 1
            else:
                errors["lemma"].append({
                    "gold": gold["lemma"],
                    "pred": pred.lemma_,
                    "form": gold["form"],
                    "gold_upos": gold["upos"],
                    "treebank": treebank_name,
                })

            # Morphological features
            gold_feats = gold["feats"]
            pred_feats = pred.morph.to_dict()
            if gold_feats != pred_feats:
                errors["morph"].append({
                    "gold": gold_feats,
                    "pred": pred_feats,
                    "form": gold["form"],
                    "lemma": gold["lemma"],
                    "gold_upos": gold["upos"],
                    "treebank": treebank_name,
                })

    return {"errors": errors, "totals": totals}


def aggregate_upos_errors(all_errors: list[dict]) -> dict:
    """Aggregate UPOS errors into confusion matrix and patterns."""
    confusion = Counter()
    by_lemma = defaultdict(list)

    for err in all_errors:
        key = (err["gold"], err["pred"])
        confusion[key] += 1
        by_lemma[err["lemma"]].append(err)

    return {
        "confusion": dict(confusion.most_common(50)),
        "top_lemmas": {
            lemma: len(errs)
            for lemma, errs in sorted(by_lemma.items(), key=lambda x: -len(x[1]))[:30]
        },
    }


def aggregate_deprel_errors(all_errors: list[dict]) -> dict:
    """Aggregate deprel errors into patterns."""
    confusion = Counter()
    by_upos = defaultdict(Counter)

    for err in all_errors:
        key = (err["gold"], err["pred"])
        confusion[key] += 1
        by_upos[err["gold_upos"]][key] += 1

    return {
        "confusion": dict(confusion.most_common(50)),
        "by_upos": {
            upos: dict(counts.most_common(10))
            for upos, counts in sorted(by_upos.items(), key=lambda x: -sum(x[1].values()))[:10]
        },
    }


def aggregate_lemma_errors(all_errors: list[dict]) -> dict:
    """Aggregate lemma errors by pattern."""
    by_form = defaultdict(list)
    by_upos = defaultdict(int)

    for err in all_errors:
        by_form[err["form"]].append((err["gold"], err["pred"]))
        by_upos[err["gold_upos"]] += 1

    return {
        "top_forms": {
            form: len(errs)
            for form, errs in sorted(by_form.items(), key=lambda x: -len(x[1]))[:30]
        },
        "by_upos": dict(sorted(by_upos.items(), key=lambda x: -x[1])[:15]),
    }


def print_summary(results: dict, output_path: Optional[Path] = None):
    """Print analysis summary to console and optionally save to file."""

    totals = results["totals"]

    console.print("\n[bold]═══ ERROR ANALYSIS SUMMARY ═══[/bold]\n")

    # Overall accuracy
    table = Table(title="Overall Accuracy")
    table.add_column("Metric")
    table.add_column("Correct")
    table.add_column("Total")
    table.add_column("Accuracy")

    for metric in ["upos", "deprel", "lemma"]:
        correct = totals[f"{metric}_correct"]
        total = totals["tokens"]
        acc = correct / total * 100 if total > 0 else 0
        table.add_row(metric.upper(), str(correct), str(total), f"{acc:.2f}%")

    console.print(table)

    # UPOS confusion
    console.print("\n[bold]Top UPOS Confusions (gold → pred):[/bold]")
    upos_agg = results["upos_aggregated"]
    for (gold, pred), count in list(upos_agg["confusion"].items())[:15]:
        console.print(f"  {gold:6} → {pred:6}: {count:5}")

    console.print("\n[bold]Top Lemmas with UPOS Errors:[/bold]")
    for lemma, count in list(upos_agg["top_lemmas"].items())[:15]:
        console.print(f"  {lemma:20}: {count:5}")

    # Deprel confusion
    console.print("\n[bold]Top Deprel Confusions (gold → pred):[/bold]")
    deprel_agg = results["deprel_aggregated"]
    for (gold, pred), count in list(deprel_agg["confusion"].items())[:15]:
        console.print(f"  {gold:12} → {pred:12}: {count:5}")

    # Lemma errors by UPOS
    console.print("\n[bold]Lemma Errors by UPOS:[/bold]")
    lemma_agg = results["lemma_aggregated"]
    for upos, count in list(lemma_agg["by_upos"].items())[:10]:
        console.print(f"  {upos:6}: {count:5}")

    # Save full results
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            # Convert tuple keys to strings for JSON
            json_results = {
                "totals": totals,
                "upos_aggregated": {
                    "confusion": {f"{g}→{p}": c for (g, p), c in upos_agg["confusion"].items()},
                    "top_lemmas": upos_agg["top_lemmas"],
                },
                "deprel_aggregated": {
                    "confusion": {f"{g}→{p}": c for (g, p), c in deprel_agg["confusion"].items()},
                    "by_upos": {
                        upos: {f"{g}→{p}": c for (g, p), c in counts.items()}
                        for upos, counts in deprel_agg["by_upos"].items()
                    },
                },
                "lemma_aggregated": lemma_agg,
            }
            json.dump(json_results, f, indent=2, ensure_ascii=False)
        console.print(f"\n[green]Full results saved to {output_path}[/green]")


def main(
    model: Path = typer.Option(..., help="Path to spaCy model"),
    test_dir: Path = typer.Option(
        Path("assets/processed"),
        help="Directory containing test CoNLL-U files"
    ),
    output: Path = typer.Option(
        Path("reports/error_analysis.json"),
        help="Output path for detailed results"
    ),
    treebank: Optional[str] = typer.Option(
        None,
        help="Specific treebank to analyze (e.g., 'proiel'). Default: all"
    ),
):
    """Run error analysis comparing model predictions to gold standard."""

    console.print(f"[bold]Loading model from {model}...[/bold]")
    nlp = spacy.load(model)

    # Find test files
    if treebank:
        pattern = f"la_{treebank}-ud-test.conllu"
    else:
        pattern = "la_*-ud-test.conllu"

    test_files = sorted(test_dir.glob(pattern))
    if not test_files:
        console.print(f"[red]No test files found matching {pattern} in {test_dir}[/red]")
        raise typer.Exit(1)

    console.print(f"[bold]Found {len(test_files)} test files[/bold]")

    # Collect all errors
    all_errors = {"upos": [], "deprel": [], "lemma": [], "morph": []}
    all_totals = {"tokens": 0, "upos_correct": 0, "deprel_correct": 0, "lemma_correct": 0}

    for test_file in test_files:
        treebank_name = test_file.stem.replace("-ud-test", "").replace("la_", "")
        console.print(f"  Analyzing {treebank_name}...")

        sentences = load_conllu_sentences(test_file)
        result = analyze_errors(nlp, sentences, treebank_name)

        # Merge results
        for key in all_errors:
            all_errors[key].extend(result["errors"][key])
        for key in all_totals:
            all_totals[key] += result["totals"][key]

    # Aggregate
    results = {
        "totals": all_totals,
        "upos_aggregated": aggregate_upos_errors(all_errors["upos"]),
        "deprel_aggregated": aggregate_deprel_errors(all_errors["deprel"]),
        "lemma_aggregated": aggregate_lemma_errors(all_errors["lemma"]),
    }

    print_summary(results, output)


if __name__ == "__main__":
    typer.run(main)
