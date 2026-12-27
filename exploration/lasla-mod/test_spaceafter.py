"""TDD for faithful SpaceAfter=No emission (match-gated enclitic glue + punct).

Whitespace must mirror the Tesserae source: concatenation enclitics glue
(nonne, mecum, animumque), prodelision declines (homo est stays spaced), and
projected punctuation always attaches with no preceding/leading space.

Run: VIRTUAL_ENV=.venv uv run python exploration/lasla-mod/test_spaceafter.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from build_caesar_bg import align_section, tess_tokenize  # noqa: E402
from build_lasla_mod import _emit_rows, build_restored  # noqa: E402


def emit(forms, tess_line):
    lt = [{"form": f, "lemma": f, "upos": "X", "xpos": "_", "feats": "_",
           "misc": "_", "sent_id": "s", "align": "none"} for f in forms]
    align_section(lt, tess_tokenize(tess_line))
    return _emit_rows(lt)


def restored(forms, tess_line):
    """Text fed to the senter for re-segmentation (lead+form+trail per token)."""
    lt = [{"form": f, "lemma": f, "upos": "X", "xpos": "_", "feats": "_",
           "misc": "_", "sent_id": "s", "align": "none"} for f in forms]
    align_section(lt, tess_tokenize(tess_line))
    return build_restored(lt)[0]


def sa_no(row):
    return "SpaceAfter=No" in row.split("\t")[9]


def forms_of(rows):
    return [r.split("\t")[1] for r in rows]


# (lasla forms, tesserae line, expected # text, label)
CASES = [
    (["me", "cum"], "mecum,", "mecum,", "concat enclitic -cum"),
    (["non", "ne"], "nonne?", "nonne?", "concat enclitic -ne"),
    (["animum", "que"], "animumque", "animumque", "concat enclitic -que"),
    (["uobis", "cum"], "uobiscum", "uobiscum", "concat enclitic -cum (vobis)"),
    (["homo", "est"], "homost?", "homo est?", "PRODELISION declines (stays spaced)"),
    (["bona", "est"], "bonast", "bona est", "PRODELISION declines (bonast)"),
    (["puella"], "puella,", "puella,", "trailing punct attaches"),
    (["laudare"], '"laudare', '"laudare', "leading punct attaches"),
    (["terra", "bona"], "terra bona", "terra bona", "two plain words stay spaced"),
    # Abbreviation forms carry their own dot (LASLA "M." with Abbr=Yes). The
    # projected Tesserae trail repeats that dot; it must NOT be emitted twice,
    # else "M.." makes the senter split mid-sentence (CaesBC1-A-03-7 regression).
    (["M."], "M.", "M.", "abbreviation dot not doubled (single token)"),
    (["ut", "M.", "Rufus"], "ut M. Rufus", "ut M. Rufus",
     "abbreviation dot not doubled (mid-sentence)"),
]


def main():
    fails = 0
    for forms, line, want_text, label in CASES:
        rows, text = emit(forms, line)
        ok_text = text == want_text
        if not ok_text:
            fails += 1
        # spacing sanity: text rebuilt from rows must equal # text
        rebuilt = "".join(forms_of([r])[0] + ("" if sa_no(r) else " ") for r in rows).rstrip()
        ok_rebuild = rebuilt == text
        if not ok_rebuild:
            fails += 1
        flag = "PASS" if (ok_text and ok_rebuild) else "FAIL"
        print(f"  [{flag}] {label:38s} -> text={text!r}"
              + ("" if ok_text else f"  (WANT {want_text!r})")
              + ("" if ok_rebuild else f"  (REBUILD {rebuilt!r})"))

    # explicit glue checks
    rows, _ = emit(["me", "cum"], "mecum,")
    me, cum, comma = rows
    glue_ok = sa_no(me) and sa_no(cum) and not sa_no(comma)
    if not glue_ok:
        fails += 1
    print(f"  [{'PASS' if glue_ok else 'FAIL'}] mecum glue: me={sa_no(me)} cum={sa_no(cum)} comma={sa_no(comma)}")

    rows, _ = emit(["homo", "est"], "homost?")
    homo, est, q = rows
    prod_ok = (not sa_no(homo)) and sa_no(est) and not sa_no(q)  # homo NOT glued; est attaches ?
    if not prod_ok:
        fails += 1
    print(f"  [{'PASS' if prod_ok else 'FAIL'}] prodelision: homo={sa_no(homo)} (must be False) est={sa_no(est)} ?={sa_no(q)}")

    # The restored text feeds the senter. A doubled abbreviation dot ("M..")
    # makes the senter split mid-sentence — this is the actual CaesBC1-A-03-7
    # over-segmentation, distinct from the emitted-token doubling above.
    rtext = restored(["ut", "M.", "Rufus"], "ut M. Rufus")
    restored_ok = ".." not in rtext and rtext == "ut M. Rufus"
    if not restored_ok:
        fails += 1
    print(f"  [{'PASS' if restored_ok else 'FAIL'}] restored text (senter input): {rtext!r}"
          + ("" if restored_ok else "  (WANT 'ut M. Rufus', no '..')"))

    print(f"\n{'ALL PASS' if not fails else str(fails)+' FAILED'}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
