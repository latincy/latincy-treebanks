"""Registry tests for the Harrington treebank config (Gate 2 / Task 6)."""

from pathlib import Path

from treebanks import get_treebank_config, list_treebanks


def test_harrington_is_registered():
    assert "harrington" in list_treebanks()


def test_harrington_config_shape():
    cfg = get_treebank_config("harrington")
    assert cfg.name == "harrington"
    # Train-only silver, like LASLA — no dev/test from this source.
    assert cfg.splits == ["train"]
    # Perseus-family: no validate/clean pass, harmonization does the work.
    assert cfg.validate_and_clean is False
    assert cfg.input_filename_pattern == "la_harrington-ud-{split}.conllu"
    assert cfg.output_filename_pattern == "la_harrington-ud-{split}.conllu"
    assert cfg.default_input_dir == Path("assets/raw/harrington")


def test_existing_treebanks_still_registered():
    names = set(list_treebanks())
    assert {"perseus", "proiel", "ittb", "llct", "circse", "udante", "lasla"} <= names


def test_train_only_roles():
    assert get_treebank_config("lasla").train_only is True
    assert get_treebank_config("harrington").train_only is True
    for tb in ("circse", "ittb", "llct", "perseus", "proiel", "udante"):
        assert get_treebank_config(tb).train_only is False, tb
