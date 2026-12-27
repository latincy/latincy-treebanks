"""Integration test for snapshot-treebanks.sh canonical combined/ bundling.

Drives the real bash script (Task 5) via subprocess against a tiny fixture
``processed/`` dir, then asserts the contract:

(a) ``combined/la_latincy-ud-{train,dev,test}.conllu`` + ``la_latincydep-*`` exist.
(b) The produced tarball contains ``combined/`` entries (``tar -tzf``).
(c) The manifest JSON parses and has a top-level ``"combined"`` block with the
    6 files, each with a ``sha256``.
(d) Each treebank manifest entry has a ``"train_only"`` boolean.
(e) A polluted scenario (train_only source forced into a dev file) makes the
    script EXIT NON-ZERO — the audit gate aborts the snapshot.

The script's internal ``python`` is resolved to the repo venv by prepending the
venv ``bin`` dir to ``PATH`` in the subprocess env. The fixture builder is reused
from ``test_build_combined.make_fixture`` (DRY).
"""

import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from test_build_combined import _sentence, _sentence_null_dep, make_fixture

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "snapshot-treebanks.sh"
# The venv may live in the main checkout (this is a git worktree), so derive the
# interpreter bin from the running pytest interpreter rather than guessing a path.
# Use sys.executable WITHOUT resolving symlinks: resolving would point at the
# base uv/CPython (no venv site-packages, so `import typer` would fail); the venv
# bin's `python` self-locates the venv via its adjacent pyvenv.cfg.
VENV_BIN = Path(sys.executable).parent


def _run_snapshot(project_dir: Path, version: str = "9.9.9"):
    """Invoke snapshot-treebanks.sh against ``project_dir`` as the project root.

    The script derives PROCESSED_DIR/SNAPSHOTS_DIR from its own location, so we
    copy the live ``scripts/`` tree into ``project_dir/scripts`` and run that
    copy. The venv ``bin`` is prepended to PATH so the script's bare ``python``
    resolves to the project interpreter.
    """
    scripts_copy = project_dir / "scripts"
    shutil.copytree(REPO / "scripts", scripts_copy, dirs_exist_ok=True)

    env = {
        "PATH": f"{VENV_BIN}:/usr/bin:/bin:/usr/sbin:/sbin",
        "HOME": str(project_dir),
        # Tiny fixtures are not a corpus: content gates are unit-tested in
        # test_conformance.py / test_release_diff.py; here they are skipped (recorded).
        "SNAPSHOT_SKIP_CONTENT_GATES": "1",
    }
    return subprocess.run(
        ["bash", str(scripts_copy / "snapshot-treebanks.sh"),
         "--version", version, "--force"],
        capture_output=True,
        text=True,
        env=env,
    )


def _setup_project(tmp_path: Path) -> Path:
    """A project dir with an assets/processed fixture; returns the project dir."""
    project = tmp_path / "proj"
    project.mkdir()
    assets = project / "assets"
    assets.mkdir()
    proc = make_fixture(assets)  # writes assets/processed/...
    assert proc == assets / "processed"
    return project


def test_snapshot_bundles_combined(tmp_path):
    project = _setup_project(tmp_path)
    result = _run_snapshot(project)
    assert result.returncode == 0, (
        f"snapshot failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )

    combined = project / "assets" / "combined"
    # (a) all six combined files exist
    for fam in ("la_latincy", "la_latincydep"):
        for split in ("train", "dev", "test"):
            f = combined / f"{fam}-ud-{split}.conllu"
            assert f.exists(), f"missing {f}"

    # (b) tarball contains combined/ entries
    tarball = project / "assets" / "snapshots" / "treebanks-9.9.9.tar.gz"
    assert tarball.exists()
    with tarfile.open(tarball, "r:gz") as tf:
        members = tf.getnames()
    combined_members = [m for m in members if "combined/" in m]
    assert combined_members, f"no combined/ entries in tarball: {members}"
    assert any("la_latincy-ud-train.conllu" in m for m in combined_members)

    # (c) manifest has a top-level "combined" block w/ 6 files + sha256
    manifest = json.loads(
        (project / "assets" / "snapshots" / "treebanks-9.9.9.manifest.json")
        .read_text()
    )
    assert "combined" in manifest
    combined_block = manifest["combined"]
    filenames = {e["filename"] for e in combined_block}
    for fam in ("la_latincy", "la_latincydep"):
        for split in ("train", "dev", "test"):
            assert f"{fam}-ud-{split}.conllu" in filenames
    for entry in combined_block:
        assert "sha256" in entry and len(entry["sha256"]) == 64
        assert "tokens" in entry
        assert "sentences" in entry

    # dev/test entries record contributing treebanks
    dev_entry = next(
        e for e in combined_block if e["filename"] == "la_latincy-ud-dev.conllu"
    )
    assert "treebanks" in dev_entry
    assert "lasla" not in dev_entry["treebanks"]  # UD-pure
    assert "circse" in dev_entry["treebanks"]

    # (d) each treebank entry has a train_only boolean
    for tb in manifest["treebanks"]:
        assert isinstance(tb["train_only"], bool), tb
    by_name = {tb["name"]: tb for tb in manifest["treebanks"]}
    assert by_name["lasla"]["train_only"] is True
    assert by_name["circse"]["train_only"] is False


def test_snapshot_audit_gate_aborts_on_pollution(tmp_path):
    """A train_only source leaking into a dev file must abort the snapshot.

    build_combined would never produce this; we simulate corrupted processed
    data by injecting a lasla-tagged sentence into the circse dev file. Since
    build_combined tags every block with its OWN treebank name, the only way to
    smuggle a 'lasla' marker into the dev split is to put it in an eval source's
    file content. We give circse-dev a body that itself carries a
    `# source_treebank = lasla` marker, which the audit reads as a train_only
    source in the dev split and rejects.
    """
    project = tmp_path / "proj"
    project.mkdir()
    proc = (project / "assets" / "processed")
    proc.mkdir(parents=True)
    # Minimal eval treebank so train/test are well-formed.
    (proc / "la_circse-ud-train.conllu").write_text(
        _sentence("circse", "circse-train-1"), encoding="utf-8"
    )
    (proc / "la_circse-ud-test.conllu").write_text(
        _sentence("circse", "circse-test-1"), encoding="utf-8"
    )
    # Polluted dev: circse file content carries a smuggled lasla marker.
    polluted = (
        "# source_treebank = lasla\n"
        "# sent_id = smuggled-1\n"
        "# text = arma virumque\n"
        "1\tarma\tarma\tNOUN\tn\t_\t2\tobj\t_\t_\n"
        "2\tvirumque\tvir\tNOUN\tn\t_\t0\troot\t_\t_\n"
        "\n"
    )
    (proc / "la_circse-ud-dev.conllu").write_text(polluted, encoding="utf-8")

    result = _run_snapshot(project)
    assert result.returncode != 0, (
        "audit gate did NOT abort on a train_only source in dev:\n"
        f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )
    combined_out = (result.stdout + result.stderr).lower()
    assert "audit" in combined_out, (
        f"abort message did not mention the audit:\n{result.stdout}\n{result.stderr}"
    )
    # No artifacts must be written when the audit gate aborts.
    snapshots_dir = project / "assets" / "snapshots"
    assert not (snapshots_dir / "treebanks-9.9.9.tar.gz").exists(), (
        "tarball was written despite the audit gate aborting"
    )
    assert not (snapshots_dir / "treebanks-9.9.9.manifest.json").exists(), (
        "manifest was written despite the audit gate aborting"
    )


def test_snapshot_zero_count_dev_split(tmp_path):
    """A dep-filtered eval split that legitimately empties must not break the run.

    circse is an eval treebank (train_only=False), so its dev contributes to the
    combined eval. We give circse's ONLY dev sentence a null HEAD (HEAD=_), so
    ``la_latincydep-ud-dev.conllu`` filters down to ZERO token lines. The combined
    manifest entry for that file must record a clean integer ``"tokens": 0`` — not
    the ``0\\n0`` that a ``$(grep -c ... || echo 0)`` substitution would emit, which
    would either produce invalid JSON or abort the whole snapshot under ``set -e``.
    """
    project = _setup_project(tmp_path)
    proc = project / "assets" / "processed"
    # Replace circse dev with a single null-HEAD sentence -> empties the dep dev.
    (proc / "la_circse-ud-dev.conllu").write_text(
        _sentence_null_dep("circse", "circse-dev-null-1"), encoding="utf-8"
    )

    result = _run_snapshot(project)
    assert result.returncode == 0, (
        "snapshot failed on a legitimately-empty dep dev split:\n"
        f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )

    manifest_path = (
        project / "assets" / "snapshots" / "treebanks-9.9.9.manifest.json"
    )
    assert manifest_path.exists()
    # Must parse as valid JSON (the 0\n0 bug would break this).
    manifest = json.loads(manifest_path.read_text())

    dep_dev = next(
        e for e in manifest["combined"]
        if e["filename"] == "la_latincydep-ud-dev.conllu"
    )
    assert dep_dev["tokens"] == 0, dep_dev
    assert isinstance(dep_dev["tokens"], int), dep_dev


def test_snapshot_refuses_without_profile_unless_skipped(tmp_path):
    """Without data/conformance/latincy.yaml and without the skip flag, the mint aborts."""
    project = _setup_project(tmp_path)
    scripts_copy = project / "scripts"
    shutil.copytree(REPO / "scripts", scripts_copy, dirs_exist_ok=True)
    env = {"PATH": f"{VENV_BIN}:/usr/bin:/bin:/usr/sbin:/sbin", "HOME": str(project)}
    result = subprocess.run(["bash", str(scripts_copy / "snapshot-treebanks.sh"), "--version", "9.9.9", "--force"],
                            capture_output=True, text=True, env=env)
    assert result.returncode != 0
    assert "conformance profile missing" in result.stderr
    assert not (project / "assets" / "snapshots" / "treebanks-9.9.9.tar.gz").exists()


def test_snapshot_manifest_records_gates(tmp_path):
    project = _setup_project(tmp_path)
    result = _run_snapshot(project)
    assert result.returncode == 0, result.stderr
    manifest = json.loads((project / "assets" / "snapshots" / "treebanks-9.9.9.manifest.json").read_text())
    assert manifest["gates"]["conformance"] == "skipped"
    assert manifest["gates"]["audit_combined"] == "pass"
