#!/usr/bin/env python3
"""Synthesize LASLA gold morphology + Harrington syntax (Gate 3 / Task 10).

For sentences present in both LASLA (gold morph+lemma, NO syntax) and Harrington
(silver morph, dependency arcs), produce ONE tree that keeps Harrington's
tokenisation + arcs but upgrades each token's lemma/UPOS/FEATS to LASLA gold
wherever the two tokenisations align. Alignment is a greedy two-pointer with
enclitic-merge handling (Harrington "uirum -que" == LASLA "uirumque"); when
coverage is too low (the ~34% hard cases) we return None and the caller falls
back to Harrington-as-is.

Usage:
    python scripts/synthesize_lasla_harrington.py --processed-dir assets/processed
"""

import re
import sys
from pathlib import Path

import conllu
import typer

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ on path

from validate.audit_corpus_overlap import (  # noqa: E402
    MIN_FP_LEN,
    fingerprint,
    load_sentences,
)
from harmonize.systematic import harmonize_aux_restriction  # noqa: E402

app = typer.Typer(add_completion=False)

# morph fields copied from LASLA gold; syntax (head/deprel) stays Harrington.
_MORPH_FIELDS = ("lemma", "upos", "xpos", "feats")


def normalize_form(form):
    return re.sub(r"[^a-z]", "", (form or "").lower().replace("v", "u").replace("j", "i"))


def _real(sent):
    return [t for t in sent if isinstance(t["id"], int)]


def align_tokens(harr_forms, lasla_forms):
    """Greedy two-pointer alignment of Harrington -> LASLA token indices.

    Returns a list of (harr_idx, lasla_idx | None). Handles enclitic splits in
    either direction; on an unresolvable mismatch the Harrington token is left
    unmatched (lasla_idx None) and both pointers resync by one.
    """
    a = [normalize_form(f) for f in harr_forms]
    b = [normalize_form(f) for f in lasla_forms]
    i = j = 0
    pairs = []
    while i < len(a) and j < len(b):
        if a[i] == "":
            # Punctuation / non-alpha normalises to ""; never merge with next word.
            pairs.append((i, None)); i += 1; continue
        if b[j] == "":
            j += 1; continue  # skip LASLA punctuation without consuming a Harrington slot
        if a[i] == b[j]:
            pairs.append((i, j)); i += 1; j += 1
        elif i + 1 < len(a) and a[i] + a[i + 1] == b[j]:
            # Harrington split (host + enclitic) == one LASLA token
            pairs.append((i, j)); pairs.append((i + 1, None)); i += 2; j += 1
        elif j + 1 < len(b) and a[i] == b[j] + b[j + 1]:
            # Harrington merged == two LASLA tokens; take the first's morph
            pairs.append((i, j)); i += 1; j += 2
        else:
            pairs.append((i, None)); i += 1; j += 1  # mismatch: skip both
    while i < len(a):
        pairs.append((i, None)); i += 1
    return pairs


def synthesize_sentence(harr_sent, lasla_sent, min_coverage=0.85):
    """Return a synthesized TokenList, or None if alignment coverage is too low."""
    harr = _real(harr_sent)
    lasla = _real(lasla_sent)
    pairs = align_tokens([t["form"] for t in harr], [t["form"] for t in lasla])

    # Coverage over lexical tokens only — punctuation (normalises to "") is
    # always unmatched after the empty-string guard, so counting it would
    # unfairly penalise sentences that align well on all real content.
    lexical = [(hi, lj) for hi, lj in pairs if normalize_form(harr[hi]["form"]) != ""]
    matched = sum(1 for _, lj in lexical if lj is not None)
    if not lexical or matched / len(lexical) < min_coverage:
        return None

    lookup = {hi: lj for hi, lj in pairs}
    rows = []
    for hi, ht in enumerate(harr):
        tok = dict(ht)
        lj = lookup.get(hi)
        if lj is not None:
            for field in _MORPH_FIELDS:
                tok[field] = lasla[lj][field]
            # Re-apply the AUX restriction to the LASLA morph (non-sum AUX ->
            # VERB); sum stays AUX whatever its deprel (release 0.4 policy).
            harmonize_aux_restriction(tok, "harrington")
        else:
            misc = dict(tok.get("misc") or {})
            misc["MorphSource"] = "harrington"
            tok["misc"] = misc
        rows.append(tok)
    out = conllu.TokenList(rows)
    md = dict(harr_sent.metadata)
    md["morph_source"] = "lasla"
    md["syntax_source"] = "harrington"
    out.metadata = md
    return out


def synthesize_processed(processed_dir, harrington="la_harrington-ud-train.conllu",
                         out=None, min_coverage=0.85):
    """Synthesize LASLA gold morph into Harrington; write ``out`` (default: in place)."""
    pd = Path(processed_dir)
    out = Path(out) if out else pd / harrington
    harr_sents = load_sentences(pd / harrington)
    lasla_idx = {}
    for s in load_sentences(pd / "la_lasla-ud-train.conllu"):
        fp = fingerprint(s)
        if len(fp) >= MIN_FP_LEN:
            lasla_idx.setdefault(fp, s)

    stats = {"synthesized": 0, "replaced": 0, "passthrough": 0}
    rows = []
    for h in harr_sents:
        fp = fingerprint(h)
        twin = lasla_idx.get(fp) if len(fp) >= MIN_FP_LEN else None
        if twin is None:
            rows.append(h); stats["passthrough"] += 1
            continue
        synth = synthesize_sentence(h, twin, min_coverage)
        if synth is not None:
            rows.append(synth); stats["synthesized"] += 1
        else:
            rows.append(h); stats["replaced"] += 1  # hard alignment -> Harrington-as-is

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(s.serialize() for s in rows))
    stats["sentences"] = len(rows)
    stats["lasla_twins_indexed"] = len(lasla_idx)
    return stats


@app.command()
def main(
    processed_dir: Path = typer.Option(Path("assets/processed")),
    harrington: str = typer.Option("la_harrington-ud-train.conllu"),
    out: Path = typer.Option(None, help="Default: rewrite the processed Harrington file in place"),
    min_coverage: float = typer.Option(0.85),
):
    stats = synthesize_processed(processed_dir, harrington, out, min_coverage)
    typer.echo(
        f"sentences={stats['sentences']}  synthesized(gold morph)={stats['synthesized']}  "
        f"replaced(hard->harrington)={stats['replaced']}  no-lasla-twin={stats['passthrough']}"
    )


if __name__ == "__main__":
    app()
