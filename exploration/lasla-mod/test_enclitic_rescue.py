"""TDD for the match-gated enclitic rescue pass in align_section.

Each case builds a synthetic LASLA token stream (split tokenization) and a
Tesserae stream (fused/elided tokenization) and asserts the rescue recovers the
fusion (none -> aligned) WITHOUT ever forcing a match that isn't real.

Run: VIRTUAL_ENV=.venv uv run python exploration/lasla-mod/test_enclitic_rescue.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from build_caesar_bg import align_section, tess_tokenize  # noqa: E402


def lasla(*forms):
    return [{"form": f} for f in forms]


def tess(line):
    return tess_tokenize(line)


def run(forms, tess_line):
    lt = lasla(*forms)
    align_section(lt, tess(tess_line))
    return lt


def aligns(forms, tess_line):
    """True iff EVERY lasla token aligned (none-free)."""
    lt = run(forms, tess_line)
    return all(t["align"] != "none" for t in lt), lt


CASES_RECOVER = [
    # (lasla split forms, tesserae fused line, label)
    (["me", "cum"], "mecum", "-cum: mecum"),
    (["se", "cum"], "secum", "-cum: secum"),
    (["uobis", "cum"], "uobiscum", "-cum: uobiscum"),
    (["quo", "cum"], "quocum", "-cum: quocum"),
    (["utibile", "est"], "utibilest", "est: utibilest (concat)"),
    (["bona", "est"], "bonast", "est: bonast (vowel elision)"),
    (["bonum", "est"], "bonumst", "est: bonumst (-m elision)"),
    (["opus", "est"], "opust", "est: opust (-s elision)"),
    (["homo", "est"], "homost", "est: homost"),
    (["amata", "es"], "amatas", "es: amatas"),
    (["potes", "ne"], "potesne", "-ne: potesne (interrogative)"),
    (["uiden", "ne"], "uidenne", "-ne: uidenne"),
    # fusion embedded in surrounding context (sync test)
    (["dixit", "me", "cum", "ait"], "dixit mecum ait", "-cum mid-context"),
    (["nunc", "homo", "est", "hic"], "nunc homost hic", "est mid-context"),
]

CASES_NEGATIVE = [
    # must NOT fuse: standalone cum/est are not enclitic here
    (["cum", "amicis"], "cum amicis", "standalone prep cum (already exact)"),
    (["terra", "bona"], "terra bona", "no clitic present"),
]

# match-gated rejection: host+ne forced through rescue but no Tesserae match
# for "rogatne" -> must NOT false-fuse; both stay none.
CASES_NE_REJECT = (["rogat", "ne"], "ignotum", "ne match-gate: no false fusion")

# genuine indel: middle token deleted in tesserae -> must stay none
CASES_DELETION = (["alpha", "beta", "gamma"], "alpha gamma", "genuine deletion -> beta none")


def main():
    fails = 0
    print("== RECOVER (rescue must align all) ==")
    for forms, line, label in CASES_RECOVER:
        ok, lt = aligns(forms, line)
        kinds = [t["align"] for t in lt]
        status = "PASS" if ok else "FAIL"
        if not ok:
            fails += 1
        print(f"  [{status}] {label:32s} {forms} -> {kinds}")

    print("\n== NEGATIVE / safety ==")
    # standalone + no-clitic: must align exact via normal path, no crash
    for forms, line, label in CASES_NEGATIVE:
        ok, lt = aligns(forms, line)
        status = "PASS" if ok else "FAIL"
        if not ok:
            fails += 1
        print(f"  [{status}] {label:36s} {forms} -> {[t['align'] for t in lt]}")
    # ne match-gate: host+ne with no Tesserae match must NOT fuse (both none)
    forms, line, label = CASES_NE_REJECT
    lt = run(forms, line)
    ok = all(t["align"] == "none" for t in lt)
    if not ok:
        fails += 1
    print(f"  [{'PASS' if ok else 'FAIL'}] {label:36s} -> {[t['align'] for t in lt]}")
    # genuine deletion: beta MUST remain none (no false fusion)
    forms, line, label = CASES_DELETION
    lt = run(forms, line)
    beta_none = lt[1]["align"] == "none"
    ends_aligned = lt[0]["align"] != "none" and lt[2]["align"] != "none"
    ok = beta_none and ends_aligned
    if not ok:
        fails += 1
    print(f"  [{'PASS' if ok else 'FAIL'}] {label:36s} -> "
          f"{[t['align'] for t in lt]} (beta none={beta_none})")

    print(f"\n{'ALL PASS' if not fails else str(fails)+' FAILED'}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
