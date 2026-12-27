"""TDD for the retained (v4-review) verbatim emitter's terminal punctuation.

Retained sentences carry no Tesserae punctuation; _verbatim_rows re-adds a
single synthetic '.' as the senter/boundary signal. But when the last gold
form already ends in terminal punctuation (Roman numerals like "LXXII." or
abbreviations like "leg." / "s."), appending another '.' doubles it.

Run: VIRTUAL_ENV=.venv uv run python exploration/lasla-mod/test_retained_punct.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from build_lasla_mod_all import _verbatim_rows  # noqa: E402


def tok(form, upos="NOUN"):
    return {"form": form, "lemma": form, "upos": upos, "xpos": "_",
            "feats": "_", "misc": "_"}


def last_two_forms(rows):
    return [r.split("\t")[1] for r in rows[-2:]]


CASES = [
    # (grp forms, expect_trailing_period, label)
    (["beati", "mites"], True, "plain content-final -> add terminal '.'"),
    (["censa", "LXXII."], False, "numeral 'LXXII.' already ends in '.' -> no double"),
    (["ad", "leg."], False, "abbreviation 'leg.' already ends in '.' -> no double"),
    (["genera", "s."], False, "abbreviation 's.' already ends in '.' -> no double"),
]


def main():
    fails = 0
    for forms, want_terminal, label in CASES:
        rows, words = _verbatim_rows([tok(f) for f in forms])
        last = rows[-1].split("\t")
        has_terminal = last[1] == "." and last[3] == "PUNCT"
        doubled = has_terminal and rows[-2].split("\t")[1].endswith(".")
        ok = (has_terminal == want_terminal) and not doubled
        if not ok:
            fails += 1
        print(f"  [{'PASS' if ok else 'FAIL'}] {label:50s} "
              f"-> last_forms={last_two_forms(rows)} doubled={doubled}")
    print(f"\n{'ALL PASS' if not fails else str(fails)+' FAILED'}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
