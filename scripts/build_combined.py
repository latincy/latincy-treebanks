#!/usr/bin/env python3
"""Assemble canonical combined CoNLL-U splits from the processed treebanks.

Registry-driven reimplementation of the Stanza ``prepare_data.sh`` concatenation.
latincy-treebanks is the single source of truth for train/dev/test routing:

- ``train`` split = ALL registered treebanks (eval + train_only).
- ``dev``/``test`` splits = only treebanks where ``train_only is False`` (UD-pure
  eval), and only when that treebank's per-split file actually exists.

Routing is keyed on the registry's ``train_only`` flag, NEVER on ``cfg.splits``:
LASLA ships dev/test files but is ``train_only=True``, so its dev/test must be
excluded from the combined eval. Each appended treebank block is prefixed with a
``# source_treebank = <name>`` marker line (the audit task keys on this).

See ``.claude/plans/2026-06-15-canonical-corpus-ssot-design.md``.
"""

import json
import re
from pathlib import Path

import typer

from treebanks import get_treebank_config, list_treebanks

SPLITS = ("train", "dev", "test")
#: Sentence fingerprints shorter than this never count as overlap (mirrors
#: validate/audit_corpus_overlap.MIN_FP_LEN): "Quid?", "Ita." collide by chance.
MIN_FP_LEN = 16


def _sentence_chunks(text: str) -> list[str]:
    """Split CoNLL-U text into sentence chunks (comments + rows, no blank lines)."""
    return [c for c in text.split("\n\n") if c.strip()]


def _fingerprint(chunk: str) -> str:
    """Letters-only, lowercased, v->u, j->i over the integer-id FORMs of one sentence."""
    forms = [ln.split("\t")[1] for ln in chunk.split("\n")
             if ln and not ln.startswith("#") and ln.split("\t", 1)[0].isdigit()]
    return re.sub(r"[^a-z]", "", "".join(forms).lower().replace("v", "u").replace("j", "i"))


def _drop_eval_overlap(text: str, eval_fps: set[str]) -> tuple[str, int]:
    """Drop train sentences whose fingerprint occurs in any dev/test split."""
    kept, dropped = [], 0
    for chunk in _sentence_chunks(text):
        fp = _fingerprint(chunk)
        if len(fp) >= MIN_FP_LEN and fp in eval_fps:
            dropped += 1
            continue
        kept.append(chunk)
    return ("\n\n".join(kept) + "\n\n") if kept else "", dropped


def _mask_syntax(text: str) -> str:
    """Set HEAD and DEPREL to '_' on every integer-id row (column-level admission)."""
    out = []
    for ln in text.split("\n"):
        cols = ln.split("\t")
        if len(cols) == 10 and cols[0].isdigit():
            cols[6] = cols[7] = "_"
            ln = "\t".join(cols)
        out.append(ln)
    return "\n".join(out)


def _augment_sent_start_lowercase(text: str) -> str:
    """For each sentence whose first token is non-PROPN and title-cased, append
    a copy with that token's FORM lowercased.

    Rationale: Latin capitalises sentence-initial words by editorial convention,
    regardless of grammatical category. Smaller tok2vec models (SM/MD at width=96)
    learn to treat title-cased sentence-initial tokens as PROPN because that is
    the modal category for capitalised tokens in training. The augmented copy
    teaches the model that an uppercase FORM at position 1 is compatible with NOUN,
    VERB, ADJ, etc., without discarding the genuine capitalisation signal that
    helps identify PROPNs (e.g. ``Caesar``, ``Roma``).

    Only the first token's FORM is lowercased (``form[0].lower() + form[1:]``).
    The LEMMA, UPOS, XPOS, FEATS, and all other fields are unchanged. The ``#
    sent_id`` comment is suffixed with ``-aug`` and a ``# augmented =
    sent_start_lowercase`` marker is prepended so the copy is identifiable.

    This function is applied to the TRAIN split only; dev/test are left unchanged
    so evaluation reflects natural capitalisation.

    Sentence boundaries follow the same convention as ``_drop_null_dep_sentences``:
    non-empty runs separated by blank lines.
    """
    result_blocks: list[str] = []
    buf: list[str] = []

    def _process_buf() -> None:
        if not buf:
            return
        block = "\n".join(buf)
        result_blocks.append(block)

        # Find the first proper token line (ID=1, not a range or empty node).
        token1_idx: int | None = None
        for i, line in enumerate(buf):
            if line.startswith("1\t") and not _is_range_or_empty(line):
                token1_idx = i
                break

        if token1_idx is None:
            return

        cols = buf[token1_idx].split("\t")
        if len(cols) != 10:
            return

        form, upos = cols[1], cols[3]

        # Only augment title-cased non-PROPN tokens.
        if upos == "PROPN" or not form or not form[0].isupper():
            return

        aug = list(buf)

        # Lowercase first character of FORM.
        aug_cols = cols[:]
        aug_cols[1] = form[0].lower() + form[1:]
        aug[token1_idx] = "\t".join(aug_cols)

        # Update # sent_id comment.
        for i, line in enumerate(aug):
            if line.startswith("# sent_id = "):
                aug[i] = line + "-aug"
                break

        # Update # text comment when it opens with the same capitalised form.
        for i, line in enumerate(aug):
            if line.startswith("# text = "):
                suffix = line[len("# text = "):]
                if suffix.startswith(form):
                    aug[i] = "# text = " + form[0].lower() + form[1:] + suffix[len(form):]
                break

        aug.insert(0, "# augmented = sent_start_lowercase")
        result_blocks.append("\n".join(aug))

    for line in text.split("\n"):
        if line.strip() == "":
            _process_buf()
            buf = []
        else:
            buf.append(line)
    _process_buf()

    if not result_blocks:
        return ""
    return "\n\n".join(result_blocks) + "\n\n"


def _drop_null_dep_sentences(text: str) -> str:
    """Drop every sentence in which any token line has a null HEAD (col 7 = ``_``).

    Stanza's dependency parser trainer crashes on sentences with null
    dependency annotations (``HEAD=_``); LASLA provides POS/morph/lemma only and
    so carries nulled deps by design. This is a faithful Python port of the awk
    filter in latincy-stanza ``prepare_data.sh`` (~lines 186-251).

    Sentence-splitting and token-line detection match that awk exactly:

    - Sentences are the runs of lines between blank-line separators.
    - A *token line* matches ``^[0-9]+\\t`` and is NOT a multiword range
      (``^[0-9]+-``) or an empty node (``^[0-9]+\\.``). Only those lines' column
      7 is inspected; MWT range lines and empty-node lines carry a legitimate
      ``_`` in column 7 and must never trigger a drop.
    - Comment lines (``#...``) and the blank-line separators are preserved with
      their kept sentence.

    Surviving sentences are re-emitted with exactly one blank line between them,
    preserving Task 2's separator discipline (no merging, no runaway blanks).
    """
    kept_blocks: list[str] = []
    buf: list[str] = []
    has_null = False

    def _flush() -> None:
        nonlocal buf, has_null
        if buf and not has_null:
            kept_blocks.append("\n".join(buf))
        buf = []
        has_null = False

    for line in text.split("\n"):
        if line.strip() == "":
            _flush()
            continue
        buf.append(line)
        # Token line: starts with digit+TAB, not a multiword range or empty node.
        if (
            line[:1].isdigit()
            and "\t" in line
            and not _is_range_or_empty(line)
        ):
            cols = line.split("\t")
            if len(cols) >= 7 and cols[6] == "_":
                has_null = True
    _flush()

    if not kept_blocks:
        return ""
    # Exactly one blank line between sentences; trailing blank-line terminator.
    return "\n\n".join(kept_blocks) + "\n\n"


def _strip_global_column_headers(text: str) -> str:
    """Strip ``# global.columns`` lines from CoNLL-U text.

    LASLA files open with a ``# global.columns = ID FORM ...`` pragma.  When
    ``build_combined`` prepends a ``# source_treebank = lasla`` marker *before*
    the raw file content, that pragma becomes an orphaned comment block — a run
    of comment lines followed by a blank line with no token lines — which
    CoNLL-U parsers (e.g. ``udtools`` used by Stanza) treat as a 0-token
    sentence, raising ``UDError: There is a sentence with 0 tokens``.

    Stripping every ``# global.columns`` line before assembly eliminates the
    orphaned block at the source, making the downstream awk workaround in
    ``latincy-stanza/cluster/prepare-udbase.sbatch`` unnecessary.
    """
    lines = text.split("\n")
    return "\n".join(line for line in lines if not line.startswith("# global.columns"))


def _is_range_or_empty(line: str) -> bool:
    """True if ``line`` is a multiword range (``1-2\\t``) or empty node (``1.1\\t``).

    Mirrors the awk guards ``^[0-9]+-`` and ``^[0-9]+\\.`` — the index field is
    the substring before the first TAB.
    """
    idx = line.split("\t", 1)[0]
    return "-" in idx or "." in idx


def build_combined(
    processed_dir: Path,
    out_dir: Path,
    registry: list[str] | None = None,
    mask_syntax: set[str] | frozenset[str] = frozenset(),
    extra_eval_fps: set[str] | frozenset[str] = frozenset(),
) -> dict[str, Path]:
    """Emit combined CoNLL-U splits into ``out_dir``.

    Writes both the full ``la_latincy-ud-{train,dev,test}.conllu`` and the
    depparse-filtered ``la_latincydep-ud-{train,dev,test}.conllu`` (the latter
    drops every sentence with a null HEAD; see ``_drop_null_dep_sentences``).

    Args:
        processed_dir: Directory of per-treebank ``la_<name>-ud-<split>.conllu``.
        out_dir: Directory to write the combined files.
        registry: Optional explicit list of treebank names (defaults to all
            registered treebanks, sorted).

    Returns:
        Mapping of key -> written output Path. Keys are the splits
        (``train``/``dev``/``test``) for the full files and ``<split>_dep`` for
        the depparse-filtered files.

    Train sentences identical (fingerprint) to any dev/test sentence are dropped,
    per source, and counted in ``BUILD_REPORT.json`` beside the outputs. Sources in
    ``mask_syntax`` contribute HEAD/DEPREL '_' (morphology only), so they also drop
    out of the dep-filtered file.
    """
    processed_dir = Path(processed_dir)
    out_dir = Path(out_dir)
    if not processed_dir.is_dir():
        raise FileNotFoundError(f"processed_dir not found: {processed_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    names = list(registry) if registry is not None else list_treebanks()

    eval_fps: set[str] = set()
    for name in names:
        if get_treebank_config(name).train_only:
            continue
        for split in ("dev", "test"):
            path = processed_dir / f"la_{name}-ud-{split}.conllu"
            if path.exists():
                for chunk in _sentence_chunks(_strip_global_column_headers(path.read_text(encoding="utf-8"))):
                    fp = _fingerprint(chunk)
                    if len(fp) >= MIN_FP_LEN:
                        eval_fps.add(fp)
    eval_fps |= set(extra_eval_fps)
    report = {"eval_overlap_dropped_from_train": {}, "syntax_masked": sorted(mask_syntax),
              "extra_eval_fingerprints": len(extra_eval_fps)}

    written: dict[str, Path] = {}
    for split in SPLITS:
        blocks: list[str] = []
        dep_blocks: list[str] = []
        for name in names:
            cfg = get_treebank_config(name)
            # Routing policy: train-only treebanks contribute to TRAIN only.
            # dev/test stay UD-pure. Keyed on train_only, NOT cfg.splits.
            if split != "train" and cfg.train_only:
                continue
            src = processed_dir / f"la_{name}-ud-{split}.conllu"
            if not src.exists():
                # Perseus has test but no dev — simply absent, not an error.
                continue
            # CoNLL-U separates sentences with a BLANK line. Normalize every
            # source block to a guaranteed blank-line terminator so the next
            # block's # source_treebank comment cannot attach to (and merge
            # with) this block's final sentence.
            raw = src.read_text(encoding="utf-8").rstrip("\n") + "\n\n"
            raw = _strip_global_column_headers(raw)
            if split == "train":
                raw, dropped = _drop_eval_overlap(raw, eval_fps)
                report["eval_overlap_dropped_from_train"][name] = dropped
                if not raw:
                    continue
            if name in mask_syntax:
                raw = _mask_syntax(raw)
            blocks.append(f"# source_treebank = {name}\n{raw}")

            # Depparse-filtered variant: assemble SOURCE-AWARE, mirroring the
            # full split above. Run the null-HEAD filter on JUST this source's
            # sentences, then prepend this source's own marker ONLY IF survivors
            # remain. A source whose sentences are ALL null-dep (e.g. LASLA)
            # contributes nothing — no marker, no content. A partially-null
            # source keeps its own marker attached to its surviving sentences,
            # never inheriting (or being inherited by) a neighbouring source.
            dep_block = _drop_null_dep_sentences(raw)
            if dep_block:
                dep_blocks.append(f"# source_treebank = {name}\n{dep_block}")

        combined_text = "".join(blocks)
        # Augment the TRAIN split only: add lowercase copies of sentences whose
        # first token is non-PROPN and title-cased (sentence-initial capitalisation
        # is editorial, not grammatical, in Latin; smaller models otherwise learn
        # to treat it as a PROPN signal).
        if split == "train":
            combined_text = _augment_sent_start_lowercase(combined_text)
        output = out_dir / f"la_latincy-ud-{split}.conllu"
        output.write_text(combined_text, encoding="utf-8")
        written[split] = output

        # Drop sentences with any null HEAD so the Stanza parser trainer (which
        # crashes on HEAD=_) never sees LASLA-style dep-less sentences. Built
        # per-source above so source_treebank provenance survives the filter.
        dep_combined = "".join(dep_blocks)
        if split == "train":
            dep_combined = _augment_sent_start_lowercase(dep_combined)
        dep_output = out_dir / f"la_latincydep-ud-{split}.conllu"
        dep_output.write_text(dep_combined, encoding="utf-8")
        written[f"{split}_dep"] = dep_output

    report_path = out_dir / "BUILD_REPORT.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    written["report"] = report_path
    return written


def main(
    processed: Path = typer.Option(
        ..., "--processed", help="Directory of per-treebank processed CoNLL-U files."
    ),
    out: Path = typer.Option(
        ..., "--out", help="Output directory for combined la_latincy-ud-*.conllu."
    ),
    mask_syntax: list[str] = typer.Option(
        [], "--mask-syntax", help="Source whose HEAD/DEPREL are masked to '_' (repeatable)."
    ),
) -> None:
    """Build the canonical combined la_latincy splits from the registry."""
    written = build_combined(processed_dir=processed, out_dir=out, mask_syntax=set(mask_syntax))
    for split, path in written.items():
        typer.echo(f"{split}: {path}")


if __name__ == "__main__":
    typer.run(main)
