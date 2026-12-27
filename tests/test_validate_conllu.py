#!/usr/bin/env python3
"""Tests for CoNLL-U structural validation.

Tests cover:
- Sequential token ID checks (pass, gap, duplicate, wrong start)
- MWT range line detection
- Double blank line detection
- Empty sentence detection
- Single root / multiple roots / no root
- Valid/invalid HEAD references
- LASLA dep-check skip logic
"""

import sys
import tempfile
from pathlib import Path

# Add scripts directory to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts" / "validate"))

from validate_conllu import validate_file, _validate_sentence, _extract_treebank


def make_conllu(lines: list[str]) -> Path:
    """Write lines to a temp CoNLL-U file and return path."""
    tmp = tempfile.NamedTemporaryFile(
        mode="w", suffix=".conllu", delete=False, encoding="utf-8"
    )
    tmp.write("\n".join(lines))
    if lines and lines[-1] != "":
        tmp.write("\n")
    tmp.close()
    return Path(tmp.name)


def make_token_line(id_, form="word", lemma="lemma", upos="NOUN", xpos="noun",
                    feats="_", head="0", deprel="root", deps="_", misc="_"):
    """Build a tab-separated CoNLL-U token line."""
    return f"{id_}\t{form}\t{lemma}\t{upos}\t{xpos}\t{feats}\t{head}\t{deprel}\t{deps}\t{misc}"


def make_sentence(n_tokens, root_idx=0, sent_id="test-1"):
    """Build a valid CoNLL-U sentence with n tokens. Token at root_idx gets head=0/root."""
    lines = [f"# sent_id = {sent_id}"]
    for i in range(1, n_tokens + 1):
        if i - 1 == root_idx:
            lines.append(make_token_line(i, head="0", deprel="root"))
        else:
            lines.append(make_token_line(i, head=str(root_idx + 1), deprel="dep"))
    return lines


# --- Sequential ID tests ---

def test_sequential_ids_pass():
    """Sentence with sequential IDs 1,2,3 passes."""
    lines = make_sentence(3) + [""]
    path = make_conllu(lines)
    result = validate_file(path)
    id_errors = [e for e in result["errors"] if e[1] == "non_sequential_id"]
    assert id_errors == [], f"Unexpected ID errors: {id_errors}"
    path.unlink()


def test_gap_in_ids():
    """Sentence with ID gap (1, 2, 4) fails."""
    lines = [
        "# sent_id = gap",
        make_token_line(1, head="0", deprel="root"),
        make_token_line(2, head="1", deprel="dep"),
        make_token_line(4, head="1", deprel="dep"),
        "",
    ]
    path = make_conllu(lines)
    result = validate_file(path)
    id_errors = [e for e in result["errors"] if e[1] == "non_sequential_id"]
    assert len(id_errors) == 1, f"Expected 1 ID error, got {len(id_errors)}"
    path.unlink()


def test_duplicate_ids():
    """Sentence with duplicate IDs (1, 2, 2) fails."""
    lines = [
        "# sent_id = dup",
        make_token_line(1, head="0", deprel="root"),
        make_token_line(2, head="1", deprel="dep"),
        make_token_line(2, head="1", deprel="dep"),
        "",
    ]
    path = make_conllu(lines)
    result = validate_file(path)
    id_errors = [e for e in result["errors"] if e[1] == "non_sequential_id"]
    assert len(id_errors) == 1, f"Expected 1 ID error, got {len(id_errors)}"
    path.unlink()


def test_wrong_start_id():
    """Sentence starting at ID 2 (not 1) fails."""
    lines = [
        "# sent_id = start2",
        make_token_line(2, head="0", deprel="root"),
        make_token_line(3, head="2", deprel="dep"),
        "",
    ]
    path = make_conllu(lines)
    result = validate_file(path)
    id_errors = [e for e in result["errors"] if e[1] == "non_sequential_id"]
    assert len(id_errors) >= 1, f"Expected ID error for wrong start"
    path.unlink()


# --- MWT range line tests ---

def test_mwt_range_detected():
    """MWT range line (15-16) is flagged as error."""
    lines = [
        "# sent_id = mwt",
        make_token_line(1, head="0", deprel="root"),
        "15-16\tnonne\t_\t_\t_\t_\t_\t_\t_\t_",
        make_token_line(2, head="1", deprel="dep"),
        make_token_line(3, head="1", deprel="dep"),
        "",
    ]
    path = make_conllu(lines)
    result = validate_file(path)
    mwt_errors = [e for e in result["errors"] if e[1] == "mwt_range"]
    assert len(mwt_errors) == 1, f"Expected 1 MWT error, got {len(mwt_errors)}"
    path.unlink()


def test_no_mwt_clean_file():
    """File with no MWT range lines has no MWT errors."""
    lines = make_sentence(3) + [""]
    path = make_conllu(lines)
    result = validate_file(path)
    mwt_errors = [e for e in result["errors"] if e[1] == "mwt_range"]
    assert mwt_errors == []
    path.unlink()


# --- Double blank line tests ---

def test_double_blank_line_detected():
    """Double blank line between sentences is flagged."""
    lines = make_sentence(2, sent_id="s1") + ["", ""] + make_sentence(2, sent_id="s2") + [""]
    path = make_conllu(lines)
    result = validate_file(path)
    blank_errors = [e for e in result["errors"] if e[1] == "double_blank"]
    assert len(blank_errors) >= 1, f"Expected double blank error"
    path.unlink()


def test_single_blank_line_ok():
    """Single blank line between sentences is fine."""
    lines = make_sentence(2, sent_id="s1") + [""] + make_sentence(2, sent_id="s2") + [""]
    path = make_conllu(lines)
    result = validate_file(path)
    blank_errors = [e for e in result["errors"] if e[1] == "double_blank"]
    assert blank_errors == []
    path.unlink()


# --- Root checks ---

def test_single_root_passes():
    """Sentence with exactly one root passes."""
    path = make_conllu(make_sentence(3) + [""])
    result = validate_file(path)
    root_errors = [e for e in result["errors"] if e[1] in ("no_root", "multiple_roots")]
    assert root_errors == []
    path.unlink()


def test_no_root_fails():
    """Sentence with no root token fails."""
    lines = [
        "# sent_id = noroot",
        make_token_line(1, head="2", deprel="dep"),
        make_token_line(2, head="1", deprel="dep"),
        "",
    ]
    path = make_conllu(lines)
    result = validate_file(path)
    root_errors = [e for e in result["errors"] if e[1] == "no_root"]
    assert len(root_errors) == 1
    path.unlink()


def test_multiple_roots_fails():
    """Sentence with two root tokens fails."""
    lines = [
        "# sent_id = multi",
        make_token_line(1, head="0", deprel="root"),
        make_token_line(2, head="0", deprel="root"),
        "",
    ]
    path = make_conllu(lines)
    result = validate_file(path)
    root_errors = [e for e in result["errors"] if e[1] == "multiple_roots"]
    assert len(root_errors) == 1
    path.unlink()


# --- HEAD reference tests ---

def test_valid_head_reference():
    """HEAD pointing to a valid token ID passes."""
    lines = [
        "# sent_id = valid_head",
        make_token_line(1, head="0", deprel="root"),
        make_token_line(2, head="1", deprel="dep"),
        make_token_line(3, head="1", deprel="dep"),
        "",
    ]
    path = make_conllu(lines)
    result = validate_file(path)
    head_errors = [e for e in result["errors"] if e[1] == "invalid_head"]
    assert head_errors == []
    path.unlink()


def test_invalid_head_reference():
    """HEAD pointing to non-existent token ID fails."""
    lines = [
        "# sent_id = bad_head",
        make_token_line(1, head="0", deprel="root"),
        make_token_line(2, head="99", deprel="dep"),
        "",
    ]
    path = make_conllu(lines)
    result = validate_file(path)
    head_errors = [e for e in result["errors"] if e[1] == "invalid_head"]
    assert len(head_errors) == 1
    path.unlink()


# --- LASLA skip logic ---

def test_lasla_skips_dep_checks():
    """LASLA files skip dependency validation (synthetic deps)."""
    lines = [
        "# sent_id = lasla",
        # No root, invalid head — should not trigger errors for LASLA
        make_token_line(1, head="2", deprel="dep"),
        make_token_line(2, head="99", deprel="dep"),
        "",
    ]
    # Write as la_lasla-ud-train.conllu
    tmp = tempfile.NamedTemporaryFile(
        mode="w", suffix=".conllu", delete=False, encoding="utf-8",
        prefix="la_lasla-ud-train"
    )
    tmp.write("\n".join(lines) + "\n")
    tmp.close()
    path = Path(tmp.name)

    result = validate_file(path)
    dep_errors = [e for e in result["errors"]
                  if e[1] in ("no_root", "multiple_roots", "invalid_head")]
    assert dep_errors == [], f"LASLA should skip dep checks: {dep_errors}"
    path.unlink()


def test_ud_treebank_checks_deps():
    """Non-LASLA treebank does check dependencies."""
    lines = [
        "# sent_id = proiel",
        make_token_line(1, head="2", deprel="dep"),
        make_token_line(2, head="99", deprel="dep"),
        "",
    ]
    tmp = tempfile.NamedTemporaryFile(
        mode="w", suffix=".conllu", delete=False, encoding="utf-8",
        prefix="la_proiel-ud-test"
    )
    tmp.write("\n".join(lines) + "\n")
    tmp.close()
    path = Path(tmp.name)

    result = validate_file(path)
    dep_errors = [e for e in result["errors"]
                  if e[1] in ("no_root", "invalid_head")]
    assert len(dep_errors) >= 1, f"UD treebank should check deps"
    path.unlink()


# --- Extract treebank name ---

def test_extract_treebank_proiel():
    assert _extract_treebank("la_proiel-ud-train.conllu") == "proiel"


def test_extract_treebank_lasla():
    assert _extract_treebank("la_lasla-ud-test.conllu") == "lasla"


def test_extract_treebank_ittb():
    assert _extract_treebank("la_ittb-ud-dev.conllu") == "ittb"


# --- Multiple sentences ---

def test_multiple_valid_sentences():
    """Multiple valid sentences in one file all pass."""
    lines = (
        make_sentence(3, sent_id="s1") + [""]
        + make_sentence(2, sent_id="s2") + [""]
    )
    path = make_conllu(lines)
    result = validate_file(path)
    assert result["sentences"] == 2
    assert result["errors"] == []
    path.unlink()


def test_mixed_valid_invalid_sentences():
    """File with mix of valid and invalid sentences reports errors."""
    good = make_sentence(3, sent_id="good")
    bad = [
        "# sent_id = bad",
        make_token_line(1, head="0", deprel="root"),
        make_token_line(3, head="1", deprel="dep"),  # ID gap
    ]
    lines = good + [""] + bad + [""]
    path = make_conllu(lines)
    result = validate_file(path)
    assert result["sentences"] == 2
    assert len(result["errors"]) >= 1
    path.unlink()


# --- Runner ---

def run_all_tests():
    """Run all test functions and report results."""
    test_functions = [
        v for k, v in sorted(globals().items())
        if k.startswith("test_") and callable(v)
    ]

    passed = 0
    failed = 0

    for test in test_functions:
        try:
            test()
            passed += 1
            print(f"  PASS  {test.__name__}")
        except Exception as e:
            failed += 1
            print(f"  FAIL  {test.__name__}: {e}")

    print(f"\n{passed} passed, {failed} failed, {passed + failed} total")
    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
