"""Tests for the spaCy-only segmentation scaffold (v3.10.11 #8, moved in release 0.4).

LASLA has null deps; spaCy convert self-roots '_' heads -> every token becomes a
sentence root. A flat-tree scaffold (first token root, rest attach to it) makes
convert emit one boundary per sentence. Since release 0.4 it is applied only on the
way into spacy convert; shared CoNLL-U keeps '_'.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from restructure.segmentation_scaffold import scaffold_null_heads  # noqa: E402


def _rows(forms, head="_"):
    return "\n".join(f"{i}\t{f}\t{f}\tX\t_\t_\t{head if head == '_' else (0 if i == 1 else 1)}"
                     f"\t{'_' if head == '_' else ('root' if i == 1 else 'obj')}\t_\t_"
                     for i, f in enumerate(forms, 1))


def test_null_head_sentence_gets_flat_tree():
    text = "# sent_id = a\n" + _rows(["uenio", "nunc", "ad", "modum"]) + "\n\n"
    out, n = scaffold_null_heads(text)
    assert n == 1
    rows = [ln.split("\t") for ln in out.splitlines() if ln and ln[0].isdigit()]
    assert (rows[0][6], rows[0][7]) == ("0", "root")
    assert all((r[6], r[7]) == ("1", "dep") for r in rows[1:])


def test_real_tree_and_comments_untouched():
    text = "# sent_id = b\n" + _rows(["stat", "casus"], head="real") + "\n\n"
    out, n = scaffold_null_heads(text)
    assert n == 0 and out == text


def test_mixed_file_only_null_sentences_scaffolded():
    text = (_rows(["a", "b"]) + "\n\n" + _rows(["c", "d"], head="real") + "\n\n")
    out, n = scaffold_null_heads(text)
    assert n == 1
    assert out.split("\n\n")[1] == text.split("\n\n")[1]


def test_lasla_module_no_longer_scaffolds_shared_conllu():
    src = (Path(__file__).resolve().parent.parent / "scripts" / "treebanks" / "lasla.py").read_text()
    assert "_assign_segmentation_scaffold" not in src
