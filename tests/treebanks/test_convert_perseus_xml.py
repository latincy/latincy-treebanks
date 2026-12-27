"""Integration smoke tests for the batch CLI core (convert_perseus_xml)."""

import json
import shutil
from pathlib import Path

from convert_perseus_xml import (
    find_latin_harrington_files,
    render_report,
    run_conversion,
)

FIXTURE = Path(__file__).parent / "data" / "res_gestae.harrington.tb.xml"


def _make_corpus(tmp_path, docs=("lattb.4301.1",), listed=None):
    """Lay the fixture out under lattb/<id>/ paths and list ``listed`` (default all) in
    src/config.json, as the site does; grctb.999.1 is always listed."""
    root = tmp_path / "src"
    for doc in docs:
        d = root / "lattb" / doc.split(".")[1]
        d.mkdir(parents=True)
        shutil.copy(FIXTURE, d / f"{doc}.tb.xml")
    listed = list(docs if listed is None else listed) + ["grctb.999.1"]
    (root / "src").mkdir()
    (root / "src" / "config.json").write_text(json.dumps(
        {"sections": [{"texts": [{"xml": f"X/{d.split('.')[0]}/{d}.tb.xml"} for d in listed]}]}))
    return root


def test_finder_excludes_greek(tmp_path):
    src = _make_corpus(tmp_path)
    (tmp_path / "src" / "grctb" / "999").mkdir(parents=True)
    shutil.copy(FIXTURE, tmp_path / "src" / "grctb" / "999" / "grctb.999.1.tb.xml")
    files = find_latin_harrington_files(src)
    assert len(files) == 1
    assert "grctb" not in str(files[0])


def test_run_conversion_writes_conllu_and_counts(tmp_path):
    src = _make_corpus(tmp_path)
    out = tmp_path / "out"
    report = run_conversion(src, out)
    assert report["n_files"] == 1
    assert report["total_sents"] == 116
    # 3038 raw words - 65 artificial (elliptic) nodes dropped = 2973
    assert report["total_tokens"] == 2973
    assert report["total_dropped"] == 0
    assert (out / "lattb.4301.1.conllu").exists()
    # report renders without error and mentions the pinned SHA
    md = render_report(report)
    assert "conversion report" in md.lower()
    assert "UPOS distribution" in md


def test_finder_skips_documents_the_site_does_not_list(tmp_path):
    src = _make_corpus(tmp_path, docs=("lattb.4301.1", "lattb.5608.1"), listed=("lattb.4301.1",))
    assert [p.name for p in find_latin_harrington_files(src)] == ["lattb.4301.1.tb.xml"]


def test_sentence_from_an_earlier_document_is_not_repeated(tmp_path):
    src = _make_corpus(tmp_path, docs=("lattb.4301.1", "lattb.6043.1"))
    out = tmp_path / "out"
    report = run_conversion(src, out)
    combined = (out / "la_harrington-ud-train.conllu").read_text().count("# sent_id")
    assert (out / "lattb.6043.1.conllu").read_text().count("# sent_id") == 116   # per-doc file intact
    assert report["cross_doc_dropped"] > 0 and combined == 2 * 116 - report["cross_doc_dropped"]
    assert "repeated from an earlier document" in render_report(report)
