"""Tests for validate/audit_consistency.py — content gate for combined splits."""

from validate.audit_consistency import audit

# "uenit in urbem": UD keeps the preposition under its noun.
UD_PP = [
    "1\tuenit\tuenio\tVERB\tv\t_\t0\troot\t_\t_",
    "2\tin\tin\tADP\tp\t_\t3\tcase\t_\t_",
    "3\turbem\turbs\tNOUN\tn\t_\t1\tobl\t_\t_",
]
# Same sentence, AGDT-style: preposition on the verb, noun under the preposition.
AGDT_PP = [
    "1\tuenit\tuenio\tVERB\tv\t_\t0\troot\t_\t_",
    "2\tin\tin\tADP\tp\t_\t1\tcase\t_\t_",
    "3\turbem\turbs\tNOUN\tn\t_\t2\tobl\t_\t_",
]
# LASLA-style segmentation scaffold: first token root, all others `dep` to it.
STAR = [
    "1\tnego\tnego\tVERB\tv\t_\t0\troot\t_\t_",
    "2\tin\tin\tADP\tp\t_\t1\tdep\t_\t_",
    "3\tSicilia\tSicilia\tPROPN\tn\t_\t1\tdep\t_\t_",
    "4\ttota\ttotus\tDET\td\t_\t1\tdep\t_\t_",
]


def _ille(upos):
    return [
        "1\tille\tille\t" + upos + "\td\t_\t2\tdet\t_\t_",
        "2\tuir\tuir\tNOUN\tn\t_\t0\troot\t_\t_",
    ]


def _write(tmp_path, blocks):
    """blocks: list of (source, rows, repeat)."""
    out, n = [], 0
    for source, rows, repeat in blocks:
        out.append(f"# source_treebank = {source}")
        for _ in range(repeat):
            n += 1
            out += [f"# sent_id = s{n}"] + rows + [""]
    p = tmp_path / "train.conllu"
    p.write_text("\n".join(out) + "\n", encoding="utf-8")
    return p


def test_ud_pp_clean(tmp_path):
    r = audit(_write(tmp_path, [("perseus", UD_PP, 30)]))
    assert r["violations"] == []
    assert r["per_source"]["perseus"]["case_to_predicate"] == 0.0


def test_uninverted_pp_fails(tmp_path):
    r = audit(_write(tmp_path, [("perseus", UD_PP, 30), ("harrington", AGDT_PP, 30)]))
    msgs = " ".join(r["violations"])
    assert "harrington" in msgs and "not inverted" in msgs and "govern their phrase" in msgs
    assert not any(v.startswith("perseus") for v in r["violations"])


def test_placeholder_stars_fail(tmp_path):
    r = audit(_write(tmp_path, [("perseus", UD_PP, 30), ("lasla", STAR, 30)]))
    assert any(v.startswith("lasla") and "flat `dep` stars" in v for v in r["violations"])
    assert r["per_source"]["lasla"]["placeholder_sents"] == 30


def test_null_heads_not_placeholders(tmp_path):
    null = ["\t".join(c.split("\t")[:6] + ["_", "_", "_", "_"]) for c in STAR]
    r = audit(_write(tmp_path, [("perseus", UD_PP, 30), ("lasla", null, 30)]))
    assert r["per_source"]["lasla"]["placeholder_sents"] == 0
    assert r["per_source"]["lasla"]["null_heads"] == 120


def test_train_only_upos_divergence_fails(tmp_path):
    r = audit(_write(tmp_path, [("perseus", _ille("DET"), 25), ("harrington", _ille("PRON"), 25)]))
    assert any(v.startswith("harrington") and "ille: PRON" in v for v in r["violations"])


def test_reference_sources_not_checked_for_upos(tmp_path):
    r = audit(_write(tmp_path, [("perseus", _ille("DET"), 25), ("proiel", _ille("DET"), 25)]))
    assert r["violations"] == []
