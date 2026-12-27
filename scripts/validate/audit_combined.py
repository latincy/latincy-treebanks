#!/usr/bin/env python3
"""Policy gate for the canonical combined CoNLL-U splits.

``audit_combined`` is the emission gate for ``build_combined.py``: it reads ONLY
the assembled ``combined/`` directory and returns a list of human-readable
violation strings (empty list == clean). It enforces the Option-B routing
contract recorded by the registry's ``train_only`` flag:

1. **UD-pure eval.** Every ``# source_treebank = <name>`` marker in a dev/test
   split must belong to a treebank where ``train_only is False``. A train_only
   source (LASLA, Harrington) leaking into an eval split is a policy violation.
   Both the full ``la_latincy-ud-{dev,test}.conllu`` and the depparse-filtered
   ``la_latincydep-ud-{dev,test}.conllu`` variants are audited identically.
   Crucially, the marker-only checks above are not enough on their own: a file
   that drops its markers but keeps token lines would inspect *zero* markers and
   pass silently. So each eval file with any real token line MUST also contain
   at least one ``# source_treebank`` marker, and every token line must fall
   under a marker (no orphan tokens before the first marker).

2. **Train-assembly sanity.** A marker-grouped self-consistency check on the
   train split detects truncated/garbled assembly without re-reading
   ``processed/``: it sums the real token lines under each
   ``# source_treebank`` marker and asserts that equals the file's total token
   count. Because the markers partition the file, any token line that falls
   outside a marker block (orphaned by a corrupt concat) makes the grouped sum
   disagree with the total. The same marker-coverage check as the eval files is
   applied: a train file with token lines but ZERO markers, or with orphan
   tokens before the first marker, is flagged. This keeps the audit
   self-contained on ``combined/``.

A *token line* is counted exactly as Task 2/3 and ``snapshot-treebanks.sh`` do:
a line matching ``^\\d+\\t`` (real tokens only), excluding multiword ranges
(``^\\d+-``) and empty nodes (``^\\d+\\.``).

CLI (the snapshot gate): ``python -m validate.audit_combined <combined_dir>``
prints each violation and exits 1 if any are found, 0 if clean.

See ``.claude/plans/2026-06-15-canonical-corpus-ssot-design.md``.
"""

import re
from pathlib import Path

import typer

from treebanks import get_treebank_config

#: Real token line: index field is a bare integer (not ``1-2`` range, not
#: ``1.1`` empty node), followed by a TAB. Matches the awk in
#: ``build_combined._is_range_or_empty`` and ``snapshot-treebanks.sh``.
_TOKEN_LINE = re.compile(r"^\d+\t")
#: Tolerant of surrounding/inner whitespace and case (defense in depth). The
#: captured name is ``.strip()``ed and lowercased before registry lookup.
_MARKER = re.compile(r"#\s*source_treebank\s*=\s*(.+?)\s*$", re.IGNORECASE)

#: Eval splits that must stay UD-pure, per output family.
_EVAL_FILES = (
    ("la_latincy-ud-dev.conllu", "dev"),
    ("la_latincy-ud-test.conllu", "test"),
    ("la_latincydep-ud-dev.conllu", "dev"),
    ("la_latincydep-ud-test.conllu", "test"),
)

#: Train files whose marker-grouped token counts must reconcile with their total.
_TRAIN_FILES = ("la_latincy-ud-train.conllu", "la_latincydep-ud-train.conllu")


def _is_train_only(name: str) -> bool:
    """True if treebank ``name`` is registered ``train_only``.

    Unknown treebank names are themselves a violation (a marker for something
    not in the registry); we surface that as ``train_only``-equivalent below via
    a dedicated check, so here we only answer the registry question.
    """
    return bool(get_treebank_config(name).train_only)


def _is_known(name: str) -> bool:
    try:
        get_treebank_config(name)
    except KeyError:
        return False
    return True


def audit_combined(
    combined_dir: Path,
    registry: list[str] | None = None,  # noqa: ARG001 - kept for API symmetry
) -> list[str]:
    """Audit an assembled ``combined/`` dir against the routing policy.

    Args:
        combined_dir: Directory holding the assembled la_latincy(-dep) splits.
        registry: Accepted for signature symmetry with ``build_combined``;
            routing truth is read from the treebank registry regardless.

    Returns:
        A list of human-readable violation strings. Empty list means the
        combined dir satisfies the policy (UD-pure eval + reconciled train).
    """
    combined_dir = Path(combined_dir)
    violations: list[str] = []

    # 1. UD-pure eval: no train_only (and no unknown) sources in dev/test, and
    #    every token line must be covered by a source_treebank marker.
    for filename, split in _EVAL_FILES:
        path = combined_dir / filename
        if not path.exists():
            violations.append(f"missing combined eval file: {filename}")
            continue
        for name in _markers(path):
            if not _is_known(name):
                violations.append(
                    f"unknown source '{name}' present in {split} split ({filename})"
                )
            elif _is_train_only(name):
                violations.append(
                    f"train_only source '{name}' present in {split} split "
                    f"({filename})"
                )
        violations.extend(_marker_coverage_violations(path, filename, "eval"))

    # 2. Train-assembly sanity: marker-grouped token counts == file total, plus
    #    the same marker-coverage check (orphan tokens / missing marker).
    for filename in _TRAIN_FILES:
        path = combined_dir / filename
        if not path.exists():
            violations.append(f"missing combined train file: {filename}")
            continue
        grouped, total = _grouped_and_total_token_counts(path)
        if grouped != total:
            violations.append(
                f"train token-count mismatch in {filename}: "
                f"{grouped} tokens under source_treebank markers != "
                f"{total} total token lines "
                f"(orphaned/garbled assembly)"
            )
        violations.extend(_marker_coverage_violations(path, filename, "train"))

    return violations


def _marker_coverage_violations(
    path: Path, filename: str, kind: str
) -> list[str]:
    """Assert every token line in ``path`` is covered by a source_treebank marker.

    Two distinct failure modes are reported for a file that has any real token
    line (``^\\d+\\t``, excluding MWT ranges and empty nodes):

    * **No marker at all.** The file has tokens but ZERO ``# source_treebank``
      markers — an assembly bug that dropped the marker while keeping tokens
      would otherwise pass silently (the markers-only check sees nothing).
    * **Orphan tokens.** One or more token lines appear *before* the first
      marker, so they belong to no source block.

    Returns a (possibly empty) list of violation strings.
    """
    grouped, total = _grouped_and_total_token_counts(path)
    has_marker = bool(_markers(path))
    out: list[str] = []
    if total > 0 and not has_marker:
        out.append(
            f"{kind} file {filename} has {total} token line(s) but no "
            f"source_treebank marker (dropped marker / garbled assembly)"
        )
    elif grouped != total:
        out.append(
            f"{kind} file {filename} has {total - grouped} orphan token "
            f"line(s) before the first source_treebank marker "
            f"(not covered by any marker)"
        )
    return out


def _markers(path: Path) -> list[str]:
    """All ``# source_treebank`` values appearing in ``path``, in order.

    Names are stripped and lowercased so they match the (lowercase) registry
    regardless of marker whitespace/casing.
    """
    names: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        m = _MARKER.match(line)
        if m:
            names.append(m.group(1).strip().lower())
    return names


def _grouped_and_total_token_counts(path: Path) -> tuple[int, int]:
    """Return (tokens attributed to a marker, total token lines) for ``path``.

    A token line is attributed to the most recent preceding ``# source_treebank``
    marker. Token lines that appear before any marker are *not* attributed, so a
    grouped count below the total reveals orphaned/garbled assembly.
    """
    grouped = 0
    total = 0
    seen_marker = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if _MARKER.match(line):
            seen_marker = True
            continue
        if _TOKEN_LINE.match(line):
            total += 1
            if seen_marker:
                grouped += 1
    return grouped, total


def main(
    combined_dir: Path = typer.Argument(
        ..., help="Directory of assembled combined la_latincy(-dep) splits."
    ),
) -> None:
    """Gate the combined splits; exit 1 if any policy violation is found."""
    violations = audit_combined(combined_dir)
    if violations:
        typer.echo(f"audit_combined: {len(violations)} violation(s) in {combined_dir}")
        for v in violations:
            typer.echo(f"  - {v}")
        raise typer.Exit(code=1)
    typer.echo(f"audit_combined: clean ({combined_dir})")


if __name__ == "__main__":
    typer.run(main)
