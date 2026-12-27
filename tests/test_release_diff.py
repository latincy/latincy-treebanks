"""Drift gate (scripts/validate/release_diff.py)."""

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts" / "validate"))
import release_diff as rd  # noqa: E402


def text(src, upos, n=50):
    rows = "".join(f"# sent_id = {i}\n1\tille\tille\t{upos}\t_\t_\t0\troot\t_\t_\n\n" for i in range(n))
    return [f"# source_treebank = {src}\n"] + rows.splitlines(keepends=True)


def prof(lines):
    return {"train": rd._profile(lines), "dev": {}, "test": {}}


def test_silent_upos_flip_is_reported():
    changes = rd.diff(prof(text("harrington", "DET")), prof(text("harrington", "PRON")), {"ille": {"DET"}})
    assert changes and changes[0]["source"] == "harrington"
    assert any("ille DET->PRON" in i for i in changes[0]["items"])


def test_unchanged_source_not_reported():
    assert rd.diff(prof(text("ittb", "DET")), prof(text("ittb", "DET")), {"ille": {"DET"}}) == []


def test_changelog_section_extraction(tmp_path):
    cl = tmp_path / "CHANGELOG.md"
    cl.write_text("# Changelog\n\n## v0.4.0\n\n- harrington: inverted PPs\n\n## v3.10.13\n\n- lasla\n")
    sec = rd.changelog_section("0.4.0", cl)
    assert "harrington" in sec and "lasla" not in sec
