"""CoNLL-U-P parsing, MWT repair, validation, and export for LASLA data.

LASLA provides 15-column CoNLL-U-P files (standard 10 + 5 LASLA-specific).
This module handles parsing to the standard 10-column representation,
repairing broken multi-word tokens, validating token ID sequences,
and exporting to standard CoNLL-U format.

Extracted from process_lasla.py for reuse via the unified treebank processor.
"""

import unicodedata
from pathlib import Path
from typing import Optional
from collections import defaultdict

# Standard CoNLL-U columns (first 10)
CONLLU_COLUMNS = [
    "id", "form", "lemma", "upos", "xpos",
    "feats", "head", "deprel", "deps", "misc"
]

# LASLA files to exclude: these texts are already in UD_Latin-CIRCSE
# (with full dependency annotations). Including them would leak CIRCSE
# test data into LASLA training and create conflicting annotations.
CIRCSE_OVERLAP_FILES = {
    "Seneca_Agamemnon_SenAgamn.conllup",
    "Seneca_HerculesFurens_SenHerFu.conllup",
    "Seneca_Oedipus_SenOedip.conllup",
    "Tacitus_TacGermania_TacGerma.conllup",
}

# Lookup table for first components of broken LASLA multi-word tokens.
# Bug: LASLA CoNLL-U-P -> CoNLL-U conversion drops the first component token
# and duplicates the second. This affects 1,021 MWTs across 187/242 files.
# Detection: after MWT range line X-Y, both subsequent tokens have ID == Y.
# Keys: MWT surface form -> (first_form, first_lemma, first_upos)
BROKEN_MWT_REPAIRS = {
    # Conjunction/particle + si
    "etsi": ("et", "et", "CCONJ"),
    "etiamsi": ("etiam", "etiam", "ADV"),
    # Particle + ne
    "nonne": ("non", "non", "PART"),
    "anne": ("an", "an", "CCONJ"),
    # Particle + quid
    "numquid": ("num", "num", "PART"),
    # Pronoun + nam (inflected forms of quis/qui)
    "quidnam": ("quid", "quis", "PRON"),
    "quisnam": ("quis", "quis", "PRON"),
    "quaenam": ("quae", "qui", "PRON"),
    "quinam": ("qui", "qui", "PRON"),
    "quonam": ("quo", "qui", "PRON"),
    "quanam": ("qua", "qui", "PRON"),
    "quibusnam": ("quibus", "qui", "PRON"),
    "quemnam": ("quem", "qui", "PRON"),
    "cuinam": ("cui", "qui", "PRON"),
    "quodnam": ("quod", "qui", "PRON"),
    # Pronoun + ni
    "quidni": ("quid", "quis", "PRON"),
    # Conditional compounds
    "siquidem": ("si", "si", "SCONJ"),
    "quandoquidem": ("quando", "quando", "ADV"),
    # Noun compounds (ius + iurandum family, all case forms)
    "iusiurandum": ("ius", "ius", "NOUN"),
    "iureiurando": ("iure", "ius", "NOUN"),
    "iurisiurandi": ("iuris", "ius", "NOUN"),
    # praesentia + rerum (surface doesn't simply concatenate)
    "praesentiarum": ("praesentia", "praesentia", "NOUN"),
    # -que enclitics that happen to be broken in some files
    "susque": ("sus", "sus", "ADV"),
    "deque": ("de", "de", "ADP"),
    # ac + amisso (crasis)
    "acamisso": ("ac", "atque", "CCONJ"),
}


def parse_feats(feats_str: str) -> Optional[dict]:
    """Parse feature string into dict."""
    if not feats_str or feats_str == "_":
        return None
    result = {}
    for pair in feats_str.split("|"):
        if "=" in pair:
            key, value = pair.split("=", 1)
            result[key] = value
    return result if result else None


def serialize_feats(feats: Optional[dict]) -> str:
    """Serialize feature dict to string."""
    if not feats:
        return "_"
    return "|".join(f"{k}={v}" for k, v in sorted(feats.items()))


def parse_conllup_line(line: str) -> Optional[dict]:
    """Parse a single conllup line (15 columns -> 10 standard)."""
    parts = line.split("\t")
    if len(parts) < 10:
        return None

    # Only keep first 10 columns (standard CoNLL-U)
    token = dict(zip(CONLLU_COLUMNS, parts[:10]))

    # Parse ID (handle MWT ranges like "15-16")
    token["_is_mwt"] = "-" in str(token["id"])

    # Parse features (raw -- limiting happens after silver annotations)
    token["feats"] = parse_feats(token["feats"])

    # Normalize empty values
    for key in ["head", "deprel", "deps"]:
        if token.get(key) == "_":
            token[key] = None

    return token


def parse_conllup_file(filepath: Path) -> list[dict]:
    """Parse a conllup file into sentences.

    Returns list of sentence dicts with 'tokens' and 'metadata'.
    """
    sentences = []
    current_sentence = {"tokens": [], "metadata": {}}

    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")

            if not line:
                # End of sentence
                if current_sentence["tokens"]:
                    sentences.append(current_sentence)
                current_sentence = {"tokens": [], "metadata": {}}
            elif line.startswith("#"):
                # Metadata comment
                if "=" in line:
                    key, _, value = line[1:].strip().partition("=")
                    current_sentence["metadata"][key.strip()] = value.strip()
            else:
                # Token line
                token = parse_conllup_line(line)
                if token:
                    current_sentence["tokens"].append(token)

    # Don't forget last sentence
    if current_sentence["tokens"]:
        sentences.append(current_sentence)

    return sentences


def repair_broken_mwts(sentences: list[dict]) -> dict:
    """Detect and repair broken multi-word tokens in LASLA data.

    Bug pattern in LASLA CoNLL-U-P -> CoNLL-U conversion:
      MWT range line (X-Y) is present, but the first component token (X) is
      missing and the second component (Y) is duplicated with the same ID.

    Repair strategy:
      1. Detect: after MWT range X-Y, next two tokens both have ID == Y
      2. Fix first duplicate: set ID to X, derive form from surface,
         look up lemma/UPOS from BROKEN_MWT_REPAIRS table
      3. Leave second duplicate (the genuine token) unchanged

    Returns dict with repair statistics.
    """
    stats = {"total": 0, "forms": defaultdict(int)}

    for sentence in sentences:
        tokens = sentence["tokens"]
        i = 0
        while i < len(tokens):
            token = tokens[i]

            if not (token["_is_mwt"] and "-" in str(token["id"])):
                i += 1
                continue

            parts = str(token["id"]).split("-")
            start_id, end_id = parts[0], parts[1]
            surface = token["form"]

            # Only handle 2-component MWTs
            if int(end_id) - int(start_id) != 1:
                i += 1
                continue

            # Check for the broken pattern: next two tokens both have id == end_id
            if (i + 2 < len(tokens)
                    and not tokens[i + 1]["_is_mwt"]
                    and not tokens[i + 2]["_is_mwt"]
                    and str(tokens[i + 1]["id"]) == end_id
                    and str(tokens[i + 2]["id"]) == end_id
                    and tokens[i + 1]["form"] == tokens[i + 2]["form"]):

                second_form = tokens[i + 2]["form"]

                # Look up first component annotations
                if surface in BROKEN_MWT_REPAIRS:
                    first_form, first_lemma, first_upos = BROKEN_MWT_REPAIRS[surface]
                elif surface.endswith(second_form):
                    # Fallback: derive form from surface, mark UPOS unknown
                    first_form = surface[: -len(second_form)]
                    first_lemma = first_form
                    first_upos = "X"
                else:
                    # Can't derive first form -- skip
                    i += 1
                    continue

                # Repair the first duplicate token
                tokens[i + 1]["id"] = start_id
                tokens[i + 1]["form"] = first_form
                tokens[i + 1]["lemma"] = first_lemma
                tokens[i + 1]["upos"] = first_upos
                tokens[i + 1]["xpos"] = "_"
                tokens[i + 1]["feats"] = None

                stats["total"] += 1
                stats["forms"][surface] += 1

            i += 1

    return stats


def validate_token_ids(sentences: list[dict], verbose: bool = False) -> dict:
    """Validate token ID sequences and filter out corrupted sentences.

    After MWT repair, some LASLA sentences still have broken token IDs:
    - Skipped IDs with duplicate next token (e.g., "res publica" compound
      corruption in TLiv08: 12 sentences)
    - Catastrophic ID jumps (e.g., OvMETAM06-M-06-3: ID 7 -> 50)

    These are upstream data corruption that can't be reliably repaired.
    Filtering 13 sentences from ~60K is negligible data loss (<0.03%).

    Modifies sentences list in place (removes invalid entries).
    Returns dict with filtering statistics.
    """
    stats = {"filtered": 0, "sent_ids": []}
    valid = []

    for sentence in sentences:
        tokens = [t for t in sentence["tokens"] if not t["_is_mwt"]]
        ids = []
        for t in tokens:
            try:
                ids.append(int(t["id"]))
            except (ValueError, TypeError):
                continue

        # Check for strictly sequential IDs (1, 2, 3, ...)
        is_valid = True
        for j in range(1, len(ids)):
            if ids[j] != ids[j - 1] + 1:
                is_valid = False
                break

        # Also check first ID is 1
        if ids and ids[0] != 1:
            is_valid = False

        if is_valid:
            valid.append(sentence)
        else:
            sent_id = sentence.get("metadata", {}).get("sent_id", "unknown")
            stats["filtered"] += 1
            stats["sent_ids"].append(sent_id)
            if verbose:
                print(f"  Filtered malformed sentence: {sent_id}")

    # Replace in place
    sentences.clear()
    sentences.extend(valid)

    return stats


def expand_mwts(sentences: list[dict]) -> int:
    """Remove MWT range lines, keeping component tokens.

    MWT range lines (e.g., "15-16 nonne ...") have all-underscore annotations.
    The component tokens (15, 16) carry the actual POS/morph/lemma data.
    Dropping range lines and keeping components preserves all information.

    Returns count of MWT range lines removed.
    """
    count = 0
    for sentence in sentences:
        original_len = len(sentence["tokens"])
        sentence["tokens"] = [t for t in sentence["tokens"] if not t["_is_mwt"]]
        count += original_len - len(sentence["tokens"])
    return count


def add_end_punctuation(sentence: dict) -> bool:
    """Add terminal '.' to LASLA sentences missing end punctuation.

    LASLA source data has no punctuation tokens. Without terminal punctuation,
    the senter model has no signal to predict sentence boundaries (0.0 F1).
    Sets HEAD/DEPREL to None since LASLA has no real dependency annotations.

    Returns True if punctuation was added.
    """
    tokens = [t for t in sentence["tokens"] if not t.get("_is_mwt")]
    if not tokens:
        return False

    last_token = tokens[-1]
    if last_token.get("upos") == "PUNCT":
        return False
    # A form already ending in terminal punctuation supplies the boundary,
    # including LASLA abbreviation forms like "coss." / "Febr." / "p." —
    # appending another "." would double the period (24 train + 1 test before).
    if (last_token.get("form") or "").endswith((".", "!", "?")):
        return False

    punct_token = {
        "id": str(len(tokens) + 1),
        "form": ".",
        "lemma": ".",
        "upos": "PUNCT",
        "xpos": "punc",
        "feats": None,
        "head": None,
        "deprel": None,
        "deps": None,
        "misc": None,
        "_is_mwt": False,
    }
    sentence["tokens"].append(punct_token)
    return True


def sentence_to_conllu(sentence: dict) -> str:
    """Serialize a sentence dict to CoNLL-U format string."""
    lines = []

    # Metadata comments
    for key, value in sentence.get("metadata", {}).items():
        lines.append(f"# {key} = {value}")

    # Reconstruct text from forms if not in metadata
    tokens = [t for t in sentence["tokens"] if not t.get("_is_mwt")]
    if "text" not in sentence.get("metadata", {}):
        text = " ".join(t["form"] for t in tokens)
        lines.append(f"# text = {text}")

    # Token lines
    for i, token in enumerate(tokens):
        token_id = str(i + 1)
        form = token.get("form", "_")
        lemma = token.get("lemma", "_")
        upos = token.get("upos", "_") or "_"
        xpos = token.get("xpos", "_") or "_"
        feats = serialize_feats(token.get("feats"))
        head = token.get("head", "_") or "_"
        deprel = token.get("deprel", "_") or "_"
        deps = token.get("deps", "_") or "_"
        misc = token.get("misc", "_") or "_"

        lines.append(f"{token_id}\t{form}\t{lemma}\t{upos}\t{xpos}\t{feats}\t{head}\t{deprel}\t{deps}\t{misc}")

    return "\n".join(lines)


def export_conllu(sentences: list[dict], output_path: Path) -> None:
    """Write sentences to a CoNLL-U file (Unicode NFC throughout: UD validator L1)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for sentence in sentences:
            f.write(unicodedata.normalize("NFC", sentence_to_conllu(sentence)))
            f.write("\n\n")


def split_files(files: list[Path], train_ratio=0.8, dev_ratio=0.1, seed=42) -> dict:
    """Split files into train/dev/test sets."""
    import random
    random.seed(seed)
    shuffled = files.copy()
    random.shuffle(shuffled)

    n = len(shuffled)
    train_end = int(n * train_ratio)
    dev_end = train_end + int(n * dev_ratio)

    return {
        "train": shuffled[:train_end],
        "dev": shuffled[train_end:dev_end],
        "test": shuffled[dev_end:]
    }
