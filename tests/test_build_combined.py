"""Tests for build_combined.py — registry-driven la_latincy split assembly."""

from pathlib import Path

import json

import conllu

from build_combined import (
    _augment_sent_start_lowercase,
    _drop_null_dep_sentences,
    _strip_global_column_headers,
    build_combined,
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


def _sentence_body(sent_id: str, trailing: str) -> str:
    """A single-sentence CoNLL-U block WITHOUT a source_treebank marker.

    ``trailing`` controls the file's terminator so we can simulate sources
    that end with a blank line, a single newline, or no newline at all.
    """
    return (
        f"# sent_id = {sent_id}\n"
        f"# text = arma virumque\n"
        f"1\tarma\tarma\tNOUN\tn\t_\t2\tobj\t_\t_\n"
        f"2\tvirumque\tvir\tNOUN\tn\t_\t0\troot\t_\t_"
        f"{trailing}"
    )


def make_fixture(tmp_path: Path) -> Path:
    """Build a fake processed/ dir for three registry treebanks.

    - circse: eval (train_only=False), has train+dev+test
    - perseus: eval (train_only=False), train+test only (no dev)
    - lasla: train_only=True, has train+dev+test
    """
    proc = tmp_path / "processed"
    proc.mkdir()

    layout = {
        "circse": ["train", "dev", "test"],
        "perseus": ["train", "test"],
        "lasla": ["train", "dev", "test"],
    }
    for name, splits in layout.items():
        for split in splits:
            f = proc / f"la_{name}-ud-{split}.conllu"
            f.write_text(_sentence(name, f"{name}-{split}-1"))
    return proc


def test_full_combined_routing(tmp_path):
    proc = make_fixture(tmp_path)
    out = tmp_path / "combined"
    build_combined(processed_dir=proc, out_dir=out)

    train = (out / "la_latincy-ud-train.conllu").read_text()
    dev = (out / "la_latincy-ud-dev.conllu").read_text()
    test = (out / "la_latincy-ud-test.conllu").read_text()

    # train = ALL sources (including train_only lasla)
    assert "source_treebank = lasla" in train
    assert "source_treebank = circse" in train
    assert "source_treebank = perseus" in train

    # dev/test = eval sources only (NO lasla)
    assert "lasla" not in dev
    assert "lasla" not in test

    # perseus has test but no dev
    assert "source_treebank = perseus" in test
    assert "source_treebank = perseus" not in dev

    # circse contributes to both dev and test
    assert "source_treebank = circse" in dev
    assert "source_treebank = circse" in test


def test_no_cross_treebank_sentence_merging(tmp_path):
    """Sources with non-blank-line terminators must not merge boundary sentences.

    CoNLL-U separates sentences with a BLANK line. If a source file ends with a
    single ``\\n`` (or none), a naive concat lets the next block's
    ``# source_treebank`` comment attach to the previous sentence, MERGING the
    two boundary sentences. Each eval source here contributes exactly one
    sentence to TRAIN, so the train split must parse to exactly N sentences,
    each attributed to a single source_treebank marker.
    """
    proc = tmp_path / "processed"
    proc.mkdir()

    # Three train sources, each one sentence, with adversarial terminators:
    #   circse  -> single trailing newline (the classic merge trigger)
    #   perseus -> NO trailing newline at all
    #   lasla   -> proper blank-line terminator (control)
    terminators = {
        "circse": "\n",
        "perseus": "",
        "lasla": "\n\n",
    }
    for name, trailing in terminators.items():
        f = proc / f"la_{name}-ud-train.conllu"
        f.write_text(_sentence_body(f"{name}-train-1", trailing), encoding="utf-8")

    out = tmp_path / "combined"
    build_combined(processed_dir=proc, out_dir=out)

    train_text = (out / "la_latincy-ud-train.conllu").read_text(encoding="utf-8")
    sentences = conllu.parse(train_text)

    # Exactly one sentence per source -> exactly 3 sentences, NO merging.
    assert len(sentences) == 3, (
        f"expected 3 sentences, got {len(sentences)} — boundary sentences merged"
    )

    # No parsed sentence may carry comments from more than one source marker.
    for sent in sentences:
        markers = [
            c for c in sent.metadata.keys() if c == "source_treebank"
        ]
        # conllu collapses duplicate metadata keys, so also scan raw comments.
        raw_markers = [
            line
            for line in str(sent).splitlines()
            if line.startswith("# source_treebank")
        ]
        assert len(raw_markers) <= 1, (
            f"sentence spans multiple source markers: {raw_markers}"
        )
        assert len(markers) == 1, (
            f"sentence missing/duplicated source_treebank metadata: {sent.metadata}"
        )

    # No runaway blank lines: at most one blank line between blocks.
    assert "\n\n\n" not in train_text


def test_dep_filtered(tmp_path):
    """la_latincydep-* drops sentences with any null HEAD; eval sources survive."""
    proc = tmp_path / "processed"
    proc.mkdir()

    # circse (eval) has real heads; lasla (train_only) has HEAD=_ null deps.
    (proc / "la_circse-ud-train.conllu").write_text(
        _sentence("circse", "circse-train-1"), encoding="utf-8"
    )
    (proc / "la_circse-ud-dev.conllu").write_text(
        _sentence("circse", "circse-dev-1"), encoding="utf-8"
    )
    (proc / "la_circse-ud-test.conllu").write_text(
        _sentence("circse", "circse-test-1"), encoding="utf-8"
    )
    (proc / "la_lasla-ud-train.conllu").write_text(
        _sentence_null_dep("lasla", "lasla-train-1"), encoding="utf-8"
    )

    out = tmp_path / "combined"
    build_combined(processed_dir=proc, out_dir=out)

    deptrain = (out / "la_latincydep-ud-train.conllu").read_text(encoding="utf-8")
    # null-dep lasla sentence dropped entirely (marker + tokens gone)
    assert "source_treebank = lasla" not in deptrain
    # circse has real heads -> kept
    assert "source_treebank = circse" in deptrain

    # dep dev/test files exist and are UD-pure (no train_only sources at all)
    assert (out / "la_latincydep-ud-dev.conllu").exists()
    assert (out / "la_latincydep-ud-test.conllu").exists()
    assert "lasla" not in (out / "la_latincydep-ud-dev.conllu").read_text()
    assert "lasla" not in (out / "la_latincydep-ud-test.conllu").read_text()


def test_drop_null_dep_sentences_unit():
    """Only sentences with a real-head on every token line survive the filter.

    MWT range lines (1-2) and empty-node lines (1.1) legitimately carry col-7
    ``_`` and must NOT trigger a drop on their own.
    """
    null_sent = (
        "# source_treebank = lasla\n"
        "# sent_id = drop-me\n"
        "1\tarma\tarma\tNOUN\tn\t_\t_\t_\t_\t_\n"
        "2\tvirum\tvir\tNOUN\tn\t_\t_\t_\t_\t_\n"
    )
    # Real-head sentence that ALSO contains an MWT range line and an empty node,
    # both with legitimate col-7 ``_`` that must be ignored.
    real_sent = (
        "# source_treebank = circse\n"
        "# sent_id = keep-me\n"
        "1-2\tarmaque\t_\t_\t_\t_\t_\t_\t_\t_\n"
        "1\tarma\tarma\tNOUN\tn\t_\t2\tobj\t_\t_\n"
        "2\tque\tque\tCCONJ\tc\t_\t1\tcc\t_\t_\n"
        "2.1\tempty\tempty\tNOUN\tn\t_\t_\t_\t_\t_\n"
    )
    text = f"{null_sent}\n{real_sent}\n"

    result = _drop_null_dep_sentences(text)

    # The null-dep sentence is gone; the real-head one survives.
    assert "drop-me" not in result
    assert "keep-me" in result
    assert "source_treebank = lasla" not in result
    assert "source_treebank = circse" in result

    sentences = conllu.parse(result)
    assert len(sentences) == 1
    assert sentences[0].metadata["sent_id"] == "keep-me"


def _bare_null_dep(sent_id: str) -> str:
    """A single null-dep sentence (HEAD=_) with NO source_treebank marker."""
    return (
        f"# sent_id = {sent_id}\n"
        f"# text = arma virumque\n"
        f"1\tarma\tarma\tNOUN\tn\t_\t_\t_\t_\t_\n"
        f"2\tvirumque\tvir\tNOUN\tn\t_\t_\t_\t_\t_\n"
    )


def _bare_real_dep(sent_id: str) -> str:
    """A single real-head sentence with NO source_treebank marker."""
    return (
        f"# sent_id = {sent_id}\n"
        f"# text = arma virumque\n"
        f"1\tarma\tarma\tNOUN\tn\t_\t2\tobj\t_\t_\n"
        f"2\tvirumque\tvir\tNOUN\tn\t_\t0\troot\t_\t_\n"
    )


def test_dep_partial_null_source_keeps_own_marker(tmp_path):
    """Regression: a partially-null source must keep its OWN source_treebank marker.

    Bug: build_combined derived the dep split by filtering the ALREADY-concatenated
    full text. Each ``# source_treebank = {name}`` marker shares a blank-line
    block with only its source's FIRST sentence. If that first sentence is
    null-dep (dropped), the marker is dropped with it, and the source's surviving
    later sentences get silently misattributed to the PREVIOUS source's marker.

    Fixture: two eval sources (train_only=False) so both reach the TRAIN dep split
    via the registry, in registry order circse < proiel:
      - circse: an ordinary real-head sentence (the "previous" source).
      - proiel: FIRST sentence null-dep (dropped), SECOND sentence real-head
        (survives). proiel is a real eval treebank name placed after circse in
        registry order, so it exercises the cross-source-boundary misattribution.

    After the fix, proiel's surviving sentence must be governed by its OWN
    ``# source_treebank = proiel`` marker, never circse's.
    """
    proc = tmp_path / "processed"
    proc.mkdir()

    (proc / "la_circse-ud-train.conllu").write_text(
        _bare_real_dep("circse-1") + "\n", encoding="utf-8"
    )
    # proiel: first sentence null-dep, second sentence real-head.
    (proc / "la_proiel-ud-train.conllu").write_text(
        _bare_null_dep("proiel-null-1") + "\n" + _bare_real_dep("proiel-real-2") + "\n",
        encoding="utf-8",
    )

    out = tmp_path / "combined"
    build_combined(
        processed_dir=proc,
        out_dir=out,
        registry=["circse", "proiel"],
    )

    deptrain = (out / "la_latincydep-ud-train.conllu").read_text(encoding="utf-8")

    # The dropped null-dep first sentence is absent.
    assert "proiel-null-1" not in deptrain

    sentences = conllu.parse(deptrain)
    sent_ids = [s.metadata["sent_id"] for s in sentences]
    assert "circse-1" in sent_ids
    assert "proiel-real-2" in sent_ids

    # Each surviving sentence carries exactly its OWN source marker — no sentence
    # spans/inherits another source's marker across the source boundary. Scan the
    # serialized CoNLL-U (conllu collapses repeated keys, so check raw lines too).
    attribution = {}
    for sent in sentences:
        raw_markers = [
            line.split("=", 1)[1].strip()
            for line in sent.serialize().splitlines()
            if line.startswith("# source_treebank")
        ]
        assert len(raw_markers) == 1, (
            f"sentence {sent.metadata['sent_id']} has markers {raw_markers}"
        )
        # Marker reported by the parser metadata must agree with the raw line.
        assert sent.metadata["source_treebank"] == raw_markers[0]
        attribution[sent.metadata["sent_id"]] = raw_markers[0]

    # proiel's surviving sentence must be attributed to proiel, NOT circse.
    assert attribution["proiel-real-2"] == "proiel", (
        f"proiel's surviving sentence misattributed to {attribution['proiel-real-2']}"
    )
    assert attribution["circse-1"] == "circse"

    # Both source markers are present in the dep output.
    assert "# source_treebank = circse" in deptrain
    assert "# source_treebank = proiel" in deptrain


# ---------------------------------------------------------------------------
# _augment_sent_start_lowercase
# ---------------------------------------------------------------------------

def _sent_noun_start(sent_id: str = "s1") -> str:
    """A sentence starting with a title-cased NOUN (Arma virumque cano)."""
    return (
        f"# sent_id = {sent_id}\n"
        f"# text = Arma virumque cano\n"
        f"1\tArma\tarma\tNOUN\tn\t_\t3\tobj\t_\t_\n"
        f"2\tvirumque\tvir\tNOUN\tn\t_\t3\tobj\t_\t_\n"
        f"3\tcano\tcanere\tVERB\tv\t_\t0\troot\t_\t_\n"
    )


def _sent_propn_start(sent_id: str = "s2") -> str:
    """A sentence starting with a title-cased PROPN (Caesar bellum gerit)."""
    return (
        f"# sent_id = {sent_id}\n"
        f"# text = Caesar bellum gerit\n"
        f"1\tCaesar\tCaesar\tPROPN\tn\t_\t3\tnsubj\t_\t_\n"
        f"2\tbellum\tbellum\tNOUN\tn\t_\t3\tobj\t_\t_\n"
        f"3\tgerit\tgerere\tVERB\tv\t_\t0\troot\t_\t_\n"
    )


def _sent_lower_start(sent_id: str = "s3") -> str:
    """A sentence starting with an already-lowercase token (no augmentation needed)."""
    return (
        f"# sent_id = {sent_id}\n"
        f"# text = et arma cano\n"
        f"1\tet\tet\tCCONJ\tc\t_\t3\tcc\t_\t_\n"
        f"2\tarma\tarma\tNOUN\tn\t_\t3\tobj\t_\t_\n"
        f"3\tcano\tcanere\tVERB\tv\t_\t0\troot\t_\t_\n"
    )


def test_augment_noun_start_produces_copy():
    """Title-cased NOUN at position 1 → original + lowercase copy."""
    text = _sent_noun_start() + "\n"
    result = _augment_sent_start_lowercase(text)
    sentences = conllu.parse(result)

    assert len(sentences) == 2
    orig, aug = sentences

    # Original is unchanged.
    assert orig.metadata["sent_id"] == "s1"
    assert orig[0]["form"] == "Arma"

    # Copy has lowercased FORM, suffixed sent_id, augmented marker.
    assert aug.metadata["sent_id"] == "s1-aug"
    assert aug[0]["form"] == "arma"
    assert aug[0]["upos"] == "NOUN"
    assert aug[0]["lemma"] == "arma"          # lemma unchanged
    assert "augmented" in aug.metadata
    assert aug.metadata["augmented"] == "sent_start_lowercase"


def test_augment_propn_start_not_copied():
    """Title-cased PROPN at position 1 → only the original, no copy."""
    text = _sent_propn_start() + "\n"
    result = _augment_sent_start_lowercase(text)
    sentences = conllu.parse(result)

    assert len(sentences) == 1
    assert sentences[0][0]["form"] == "Caesar"
    assert sentences[0][0]["upos"] == "PROPN"


def test_augment_lowercase_start_not_copied():
    """Already-lowercase first token → no copy generated."""
    text = _sent_lower_start() + "\n"
    result = _augment_sent_start_lowercase(text)
    sentences = conllu.parse(result)

    assert len(sentences) == 1
    assert sentences[0][0]["form"] == "et"


def test_augment_text_comment_updated():
    """The ``# text`` comment of the augmented copy reflects the lowercased form."""
    text = _sent_noun_start() + "\n"
    result = _augment_sent_start_lowercase(text)
    lines = result.splitlines()
    aug_text_lines = [
        l for l in lines
        if l.startswith("# text = ") and l[len("# text = "):][0].islower()
    ]
    assert len(aug_text_lines) == 1
    assert aug_text_lines[0] == "# text = arma virumque cano"


def test_augment_train_only_in_build_combined(tmp_path):
    """build_combined augments the train split but leaves dev/test unchanged."""
    proc = tmp_path / "processed"
    proc.mkdir()

    # circse: eval treebank with train+dev+test, each one sentence starting NOUN
    # (dev/test text differs from train, or train would be dropped as eval overlap).
    for split in ("train", "dev", "test"):
        text = _sent_noun_start(f"circse-{split}-1")
        if split != "train":
            text = text.replace("virumque", f"uirosque{split}")
        (proc / f"la_circse-ud-{split}.conllu").write_text(text, encoding="utf-8")

    out = tmp_path / "combined"
    build_combined(processed_dir=proc, out_dir=out, registry=["circse"])

    train_sents = conllu.parse((out / "la_latincy-ud-train.conllu").read_text())
    dev_sents   = conllu.parse((out / "la_latincy-ud-dev.conllu").read_text())
    test_sents  = conllu.parse((out / "la_latincy-ud-test.conllu").read_text())

    # Train: original + augmented copy.
    assert len(train_sents) == 2
    assert any(s.metadata.get("augmented") == "sent_start_lowercase" for s in train_sents)

    # Dev/test: untouched — no augmented copies.
    assert len(dev_sents) == 1
    assert not any("augmented" in s.metadata for s in dev_sents)
    assert len(test_sents) == 1
    assert not any("augmented" in s.metadata for s in test_sents)


def test_augment_propn_preserved_alongside_noun(tmp_path):
    """PROPN-start sentences are NOT copied; NOUN-start sentences in the same
    train file are. This is the core PROPN-regression guard."""
    proc = tmp_path / "processed"
    proc.mkdir()

    content = _sent_noun_start("noun-1") + "\n" + _sent_propn_start("propn-1")
    (proc / "la_circse-ud-train.conllu").write_text(content, encoding="utf-8")

    out = tmp_path / "combined"
    build_combined(processed_dir=proc, out_dir=out, registry=["circse"])

    sents = conllu.parse((out / "la_latincy-ud-train.conllu").read_text())
    sent_ids = [s.metadata["sent_id"] for s in sents]

    # noun-1 original + noun-1-aug; propn-1 original only.
    assert "noun-1" in sent_ids
    assert "noun-1-aug" in sent_ids
    assert "propn-1" in sent_ids
    assert "propn-1-aug" not in sent_ids
    assert len(sents) == 3


# ---------------------------------------------------------------------------
# _strip_global_column_headers / orphaned-comment-block regression
# ---------------------------------------------------------------------------

def _lasla_style_content() -> str:
    """Synthetic LASLA-like CoNLL-U that opens with a # global.columns pragma.

    Real LASLA files start with this line; when build_combined prepends
    ``# source_treebank = lasla\\n`` before the raw content the pragma becomes
    an orphaned comment-only block (comment + blank line, no tokens), which
    CoNLL-U parsers treat as a 0-token sentence.
    """
    return (
        "# global.columns = ID FORM LEMMA UPOS XPOS FEATS HEAD DEPREL DEPS MISC\n"
        "# sent_id = lasla-1\n"
        "# text = arma virumque\n"
        "1\tarma\tarma\tNOUN\tn\t_\t_\t_\t_\t_\n"
        "2\tvirumque\tvir\tNOUN\tn\t_\t_\t_\t_\t_\n"
        "\n"
        "# sent_id = lasla-2\n"
        "# text = cano\n"
        "1\tcano\tcanere\tVERB\tv\t_\t_\t_\t_\t_\n"
        "\n"
    )


def test_strip_global_column_headers_unit():
    """_strip_global_column_headers removes every # global.columns line."""
    text = _lasla_style_content()
    result = _strip_global_column_headers(text)

    assert "# global.columns" not in result
    # Sentence content is preserved.
    assert "lasla-1" in result
    assert "lasla-2" in result


def test_no_orphaned_global_columns_blocks(tmp_path):
    """build_combined must produce no orphaned 0-token comment blocks.

    Regression for the bug where LASLA files starting with
    ``# global.columns = ...`` created an orphaned comment block (block 31313)
    at line 642965 of the combined train file, causing
    ``UDError: There is a sentence with 0 tokens`` in udtools/Stanza.

    The fix: _strip_global_column_headers() is applied to raw file content
    BEFORE source_treebank is prepended and BEFORE blocks.append().
    """
    proc = tmp_path / "processed"
    proc.mkdir()

    # lasla: train_only source with global.columns pragma; circse: normal eval.
    (proc / "la_lasla-ud-train.conllu").write_text(
        _lasla_style_content(), encoding="utf-8"
    )
    (proc / "la_circse-ud-train.conllu").write_text(
        _sentence("circse", "circse-train-1"), encoding="utf-8"
    )
    (proc / "la_circse-ud-dev.conllu").write_text(
        _sentence("circse", "circse-dev-1"), encoding="utf-8"
    )
    (proc / "la_circse-ud-test.conllu").write_text(
        _sentence("circse", "circse-test-1"), encoding="utf-8"
    )

    out = tmp_path / "combined"
    build_combined(processed_dir=proc, out_dir=out, registry=["circse", "lasla"])

    train_text = (out / "la_latincy-ud-train.conllu").read_text(encoding="utf-8")

    # No # global.columns lines in the combined output.
    assert "# global.columns" not in train_text, (
        "# global.columns pragma leaked into combined output"
    )

    # No 0-token sentences: scan for a comment-only block (comment line(s)
    # immediately followed by a blank line with no intervening token lines).
    lines = train_text.split("\n")
    in_block = False
    block_has_tokens = False
    for line in lines:
        if line.strip() == "":
            if in_block and not block_has_tokens:
                raise AssertionError(
                    "Found an orphaned 0-token comment block in combined output"
                )
            in_block = False
            block_has_tokens = False
        elif line.startswith("#"):
            in_block = True
        else:
            block_has_tokens = True


def test_train_sentences_identical_to_eval_are_dropped(tmp_path):
    """A train sentence whose fingerprint occurs in any dev/test split is dropped
    from train (all sources) and counted in BUILD_REPORT.json."""
    proc = tmp_path / "processed"
    proc.mkdir()
    shared = _sent_noun_start("x-1")
    own = _sent_noun_start("x-2").replace("virumque", "uirosque")
    (proc / "la_circse-ud-train.conllu").write_text(shared + "\n" + own, encoding="utf-8")
    (proc / "la_circse-ud-dev.conllu").write_text(shared.replace("x-1", "d-1"), encoding="utf-8")
    (proc / "la_circse-ud-test.conllu").write_text(own.replace("virumque", "Troiae").replace("uirosque", "Troiae"),
                                                   encoding="utf-8")
    out = tmp_path / "combined"
    written = build_combined(processed_dir=proc, out_dir=out, registry=["circse"])
    train = conllu.parse((out / "la_latincy-ud-train.conllu").read_text())
    ids = {s.metadata["sent_id"] for s in train}
    assert "x-1" not in ids and "x-2" in ids
    report = json.loads(written["report"].read_text())
    assert report["eval_overlap_dropped_from_train"]["circse"] == 1


def test_mask_syntax_drops_source_from_dep_file(tmp_path):
    """A masked source contributes morphology only: HEAD/DEPREL '_' in the full
    file and nothing in the dep-filtered file."""
    proc = tmp_path / "processed"
    proc.mkdir()
    (proc / "la_circse-ud-train.conllu").write_text(_sent_noun_start("m-1"), encoding="utf-8")
    out = tmp_path / "combined"
    build_combined(processed_dir=proc, out_dir=out, registry=["circse"], mask_syntax={"circse"})
    rows = [ln.split("\t") for ln in (out / "la_latincy-ud-train.conllu").read_text().splitlines()
            if ln and ln[0].isdigit()]
    assert rows and all(r[6] == "_" and r[7] == "_" for r in rows)
    dep = (out / "la_latincydep-ud-train.conllu").read_text()
    assert not [ln for ln in dep.splitlines() if ln and ln[0].isdigit()]
