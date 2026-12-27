#!/usr/bin/env python3
"""Regression audit: Case and Gender harmonization invariants across all v3.10 treebanks.

Reads all processed CoNLL-U files in assets/processed/ and verifies that the
invariants established during v3.9 harmonization still hold. Run from repo root:

    python scripts/audit_case_gender.py
    python scripts/audit_case_gender.py --verbose   # show up to 20 violations per check
"""

import sys
from pathlib import Path
from dataclasses import dataclass, field
from typing import Iterator

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harmonize.standardize import _GENDERLESS_PRONOUN_LEMMAS, _INDECLINABLE_FEATURES
from harmonize.propn_gender import CURATED_PROPN_GENDER

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "assets" / "processed"
CURATED_PROPN_LEMMAS = set(CURATED_PROPN_GENDER.keys())


@dataclass
class TokenRow:
    treebank: str
    split: str
    sent_id: str
    form: str
    lemma: str
    upos: str
    feats: dict | None


def _parse_feats(raw: str) -> dict | None:
    if raw == "_":
        return None
    result = {}
    for pair in raw.split("|"):
        if "=" in pair:
            k, v = pair.split("=", 1)
            result[k] = v
    return result or None


def iter_tokens(path: Path, treebank: str, split: str) -> Iterator[TokenRow]:
    sent_id = ""
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("# sent_id"):
                sent_id = line.split("=", 1)[1].strip()
            elif line.startswith("#") or not line:
                continue
            else:
                parts = line.split("\t")
                if len(parts) < 6:
                    continue
                tok_id = parts[0]
                if "-" in tok_id or "." in tok_id:
                    continue
                yield TokenRow(
                    treebank=treebank,
                    split=split,
                    sent_id=sent_id,
                    form=parts[1],
                    lemma=parts[2],
                    upos=parts[3],
                    feats=_parse_feats(parts[5]),
                )


@dataclass
class CheckResult:
    name: str
    description: str
    violations: list = field(default_factory=list)
    tokens_checked: int = 0

    @property
    def passed(self) -> bool:
        return len(self.violations) == 0


def _v(tok: TokenRow, detail: str) -> dict:
    return {
        "treebank": tok.treebank,
        "split": tok.split,
        "sent_id": tok.sent_id,
        "form": tok.form,
        "lemma": tok.lemma,
        "upos": tok.upos,
        "feats": tok.feats,
        "detail": detail,
    }


def check_token(tok: TokenRow, checks: list[CheckResult]) -> None:
    (
        c_multigen,
        c_multicase,
        c_genderless,
        c_indecl,
        c_propn,
        c_deus,
    ) = checks

    feats = tok.feats or {}
    gender = feats.get("Gender", "")
    case = feats.get("Case", "")

    # 1. No multi-valued Gender
    c_multigen.tokens_checked += 1
    if "," in gender:
        c_multigen.violations.append(_v(tok, f"Gender={gender!r}"))

    # 2. No multi-valued Case
    c_multicase.tokens_checked += 1
    if "," in case:
        c_multicase.violations.append(_v(tok, f"Case={case!r}"))

    # 3. Genderless pronouns (ego/tu/sui/nos/uos) — Gender stripped during harmonization
    if tok.lemma in _GENDERLESS_PRONOUN_LEMMAS:
        c_genderless.tokens_checked += 1
        if gender:
            c_genderless.violations.append(_v(tok, f"Gender={gender!r} present on {tok.lemma!r}"))

    # 4. Indeclinable lemmas — must have Gender=Neut (fill_indeclinable_features always sets this).
    # Skip ADV: limit_features() strips all features from ADV tokens by design, so satis/nihil
    # as ADV will have no feats — not a pipeline error.
    lemma_lower = tok.lemma.lower()
    if lemma_lower in _INDECLINABLE_FEATURES and tok.upos != "ADV":
        c_indecl.tokens_checked += 1
        expected = _INDECLINABLE_FEATURES[lemma_lower]["Gender"]
        if gender != expected:
            c_indecl.violations.append(
                _v(tok, f"expected Gender={expected!r}, got {(gender or '(missing)')!r}")
            )

    # 5. Curated PROPN lemmas — Gender should be present (propn_gender.py fills these)
    if tok.upos == "PROPN" and tok.lemma in CURATED_PROPN_LEMMAS:
        c_propn.tokens_checked += 1
        if not gender:
            c_propn.violations.append(
                _v(tok, f"missing Gender on PROPN {tok.lemma!r} (expected {CURATED_PROPN_GENDER[tok.lemma]!r})")
            )

    # 6. deus NOUN tokens — Case must be filled (fill_deus_case covers all form variants)
    if tok.upos == "NOUN" and tok.lemma.lower() == "deus":
        c_deus.tokens_checked += 1
        if not case:
            c_deus.violations.append(_v(tok, f"missing Case on deus form={tok.form!r}"))


def _derive_treebank_split(path: Path) -> tuple[str, str]:
    # la_proiel-ud-train.conllu -> ("proiel", "train")
    stem = path.stem  # la_proiel-ud-train
    parts = stem.split("-")
    treebank = parts[0].removeprefix("la_")
    split = parts[-1] if parts[-1] in ("train", "dev", "test") else "unknown"
    return treebank, split


def main() -> None:
    verbose = "--verbose" in sys.argv or "-v" in sys.argv

    files = sorted(PROCESSED_DIR.glob("la_*.conllu"))
    if not files:
        print(f"No processed files found in {PROCESSED_DIR}", file=sys.stderr)
        sys.exit(1)

    checks: list[CheckResult] = [
        CheckResult("no_multivalued_gender",  "No multi-valued Gender (no commas in any token)"),
        CheckResult("no_multivalued_case",    "No multi-valued Case (no commas in any token)"),
        CheckResult("genderless_pronouns",    "ego/tu/sui/nos/uos have no Gender"),
        CheckResult("indeclinable_gender",    "nihil/nil/fas/nefas/necesse/satis have Gender=Neut"),
        CheckResult("curated_propn_gender",   "Curated PROPN lemmas have Gender populated"),
        CheckResult("deus_case",              "deus NOUN tokens have Case populated"),
    ]

    total_tokens = 0
    print(f"Auditing {len(files)} file(s) in assets/processed/\n")

    for path in files:
        treebank, split = _derive_treebank_split(path)
        for tok in iter_tokens(path, treebank, split):
            check_token(tok, checks)
            total_tokens += 1

    print(f"Tokens scanned: {total_tokens:,}\n")

    any_fail = False
    for r in checks:
        status = "PASS" if r.passed else "FAIL"
        checked_note = f"  [{r.tokens_checked:,} applicable tokens]" if r.tokens_checked < total_tokens else ""
        print(f"  [{status}] {r.name}{checked_note}")
        print(f"         {r.description}")
        if not r.passed:
            any_fail = True
            print(f"         {len(r.violations):,} violation(s)")
            if verbose:
                for viol in r.violations[:20]:
                    print(
                        f"         {viol['treebank']}/{viol['split']} | {viol['sent_id']} | "
                        f"{viol['form']!r} (lemma={viol['lemma']!r}, upos={viol['upos']}) — {viol['detail']}"
                    )
                if len(r.violations) > 20:
                    print(f"         ... and {len(r.violations) - 20} more (re-run with --verbose to see all)")
        print()

    print("=" * 60)
    if any_fail:
        print("RESULT: REGRESSION(S) DETECTED")
        sys.exit(1)
    else:
        print("RESULT: ALL CHECKS PASS")


if __name__ == "__main__":
    main()
