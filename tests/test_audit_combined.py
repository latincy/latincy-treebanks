"""Tests for audit_combined.py — the canonical combined/ policy gate."""

import subprocess
import sys
from pathlib import Path

from build_combined import build_combined
from validate.audit_combined import audit_combined


def _sentence(source: str, sent_id: str) -> str:
    """A minimal valid single-sentence CoNLL-U block (10 columns, real heads)."""
    return (
        f"# source_treebank = {source}\n"
        f"# sent_id = {sent_id}\n"
        f"# text = arma virumque\n"
        f"1\tarma\tarma\tNOUN\tn\t_\t2\tobj\t_\t_\n"
        f"2\tvirumque\tvir\tNOUN\tn\t_\t0\troot\t_\t_\n"
        f"\n"
    )


def _sentence_null_dep(source: str, sent_id: str) -> str:
    """A single-sentence CoNLL-U block whose token lines have HEAD=_ (LASLA-style)."""
    return (
        f"# source_treebank = {source}\n"
        f"# sent_id = {sent_id}\n"
        f"# text = arma virumque\n"
        f"1\tarma\tarma\tNOUN\tn\t_\t_\t_\t_\t_\n"
        f"2\tvirumque\tvir\tNOUN\tn\t_\t_\t_\t_\t_\n"
        f"\n"
    )


def make_fixture(tmp_path: Path) -> Path:
    """Build a fake processed/ dir for three registry treebanks (DRY w/ build).

    - circse: eval (train_only=False), train+dev+test
    - perseus: eval (train_only=False), train+test only (no dev)
    - lasla: train_only=True, train+dev+test (null-dep, LASLA-style)
    """
    proc = tmp_path / "processed"
    proc.mkdir()
    layout = {
        "circse": ["train", "dev", "test"],
        "perseus": ["train", "test"],
    }
    for name, splits in layout.items():
        for split in splits:
            f = proc / f"la_{name}-ud-{split}.conllu"
            f.write_text(_sentence(name, f"{name}-{split}-1"), encoding="utf-8")
    # lasla carries null deps (POS/morph only) across all its split files.
    for split in ("train", "dev", "test"):
        f = proc / f"la_lasla-ud-{split}.conllu"
        f.write_text(_sentence_null_dep("lasla", f"lasla-{split}-1"), encoding="utf-8")
    return proc


def test_audit_passes_on_clean(tmp_path):
    """A correctly-assembled combined/ dir (via build_combined) is violation-free."""
    proc = make_fixture(tmp_path)
    out = tmp_path / "combined"
    build_combined(processed_dir=proc, out_dir=out)

    assert audit_combined(out) == []


def test_audit_flags_train_only_in_dev(tmp_path):
    """A train_only source (lasla) leaked into a dev file is flagged with both
    the treebank name AND the split."""
    proc = make_fixture(tmp_path)
    out = tmp_path / "combined"
    build_combined(processed_dir=proc, out_dir=out)

    # Pollute the clean dev file with a train_only (lasla) block.
    dev = out / "la_latincy-ud-dev.conllu"
    dev.write_text(
        dev.read_text(encoding="utf-8") + _sentence("lasla", "lasla-leak-1"),
        encoding="utf-8",
    )

    violations = audit_combined(out)
    assert any("lasla" in v and "dev" in v for v in violations)


def test_audit_flags_train_only_in_dep_test(tmp_path):
    """The la_latincydep-* eval variants are audited the same way."""
    proc = make_fixture(tmp_path)
    out = tmp_path / "combined"
    build_combined(processed_dir=proc, out_dir=out)

    dep_test = out / "la_latincydep-ud-test.conllu"
    dep_test.write_text(
        dep_test.read_text(encoding="utf-8") + _sentence("lasla", "lasla-leak-2"),
        encoding="utf-8",
    )

    violations = audit_combined(out)
    assert any("lasla" in v and "test" in v for v in violations)


def test_audit_flags_truncated_train(tmp_path):
    """Garbled train assembly (orphan token lines before any marker) is flagged
    by the marker-grouped token-count sanity check."""
    proc = make_fixture(tmp_path)
    out = tmp_path / "combined"
    build_combined(processed_dir=proc, out_dir=out)

    train = out / "la_latincy-ud-train.conllu"
    # Prepend an orphan token line that belongs to no source_treebank marker.
    train.write_text(
        "1\torphan\torphan\tNOUN\tn\t_\t0\troot\t_\t_\n\n"
        + train.read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    violations = audit_combined(out)
    assert any("train" in v.lower() and "token" in v.lower() for v in violations)


def test_audit_flags_markerless_eval_content(tmp_path):
    """A dev file with real token lines but NO source_treebank marker must be
    flagged (close the false-pass): violations is NON-empty and names the file
    + the missing marker."""
    proc = make_fixture(tmp_path)
    out = tmp_path / "combined"
    build_combined(processed_dir=proc, out_dir=out)

    # Overwrite the dev file with real LASLA-style token lines but NO marker.
    dev = out / "la_latincy-ud-dev.conllu"
    dev.write_text(
        "# sent_id = markerless-1\n"
        "# text = arma virumque\n"
        "1\tarma\tarma\tNOUN\tn\t_\t_\t_\t_\t_\n"
        "2\tvirumque\tvir\tNOUN\tn\t_\t_\t_\t_\t_\n"
        "\n",
        encoding="utf-8",
    )

    violations = audit_combined(out)
    # The bug was: empty list (clean) despite marker-less token content.
    assert violations != []
    assert any(
        "la_latincy-ud-dev.conllu" in v and "source_treebank" in v
        for v in violations
    )


def test_audit_flags_orphan_tokens_before_first_marker(tmp_path):
    """Eval file with token lines appearing BEFORE the first marker is flagged
    (orphan tokens not covered by any source_treebank marker)."""
    proc = make_fixture(tmp_path)
    out = tmp_path / "combined"
    build_combined(processed_dir=proc, out_dir=out)

    dev = out / "la_latincy-ud-dev.conllu"
    # Prepend orphan token lines ahead of the existing (marker-led) content.
    dev.write_text(
        "# sent_id = orphan-1\n"
        "# text = arma virumque\n"
        "1\tarma\tarma\tNOUN\tn\t_\t_\t_\t_\t_\n"
        "2\tvirumque\tvir\tNOUN\tn\t_\t_\t_\t_\t_\n"
        "\n"
        + dev.read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    violations = audit_combined(out)
    assert violations != []
    assert any(
        "la_latincy-ud-dev.conllu" in v and "orphan" in v.lower()
        for v in violations
    )


def test_audit_marker_regex_tolerant_whitespace_case(tmp_path):
    """Marker regex tolerates extra whitespace and case; the captured name is
    still resolved against the (lowercase) registry."""
    proc = make_fixture(tmp_path)
    out = tmp_path / "combined"
    build_combined(processed_dir=proc, out_dir=out)

    # Leak lasla into dev via a loosely-formatted, upper-cased marker.
    dev = out / "la_latincy-ud-dev.conllu"
    dev.write_text(
        dev.read_text(encoding="utf-8")
        + "#source_treebank   =   LASLA  \n"
        + "# sent_id = lasla-loose-1\n"
        + "# text = arma virumque\n"
        + "1\tarma\tarma\tNOUN\tn\t_\t_\t_\t_\t_\n"
        + "2\tvirumque\tvir\tNOUN\tn\t_\t_\t_\t_\t_\n"
        + "\n",
        encoding="utf-8",
    )

    violations = audit_combined(out)
    assert any("lasla" in v and "dev" in v for v in violations)


def test_audit_cli_exit_code(tmp_path):
    """CLI gate: clean dir -> exit 0; polluted dir -> exit 1."""
    proc = make_fixture(tmp_path)
    out = tmp_path / "combined"
    build_combined(processed_dir=proc, out_dir=out)

    scripts_dir = str(Path(__file__).resolve().parent.parent / "scripts")

    clean = subprocess.run(
        [sys.executable, "-m", "validate.audit_combined", str(out)],
        cwd=scripts_dir,
        capture_output=True,
        text=True,
    )
    assert clean.returncode == 0, clean.stdout + clean.stderr

    dev = out / "la_latincy-ud-dev.conllu"
    dev.write_text(
        dev.read_text(encoding="utf-8") + _sentence("lasla", "lasla-leak-cli"),
        encoding="utf-8",
    )
    polluted = subprocess.run(
        [sys.executable, "-m", "validate.audit_combined", str(out)],
        cwd=scripts_dir,
        capture_output=True,
        text=True,
    )
    assert polluted.returncode == 1, polluted.stdout + polluted.stderr
    assert "lasla" in (polluted.stdout + polluted.stderr)
