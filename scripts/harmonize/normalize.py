"""Text normalization and token validation for Latin treebank processing."""

import unicodedata
import re
import conllu

from .constants import UPOS_TO_XPOS


def clean_text(text: str) -> str:
    """Clean and normalize text content.

    Args:
        text: Raw text content

    Returns:
        Cleaned text
    """
    if not text:
        return text

    # Remove extra whitespace
    text = re.sub(r"\s+", " ", text).strip()

    # Normalize quotation marks
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2018", "'").replace("\u2019", "'")

    return text


def latin_norm(text: str) -> str:
    """Normalize Latin text: Unicode NFC (UD validator requirement), then v->u and j->i.

    Args:
        text: Latin text to normalize

    Returns:
        Normalized Latin text
    """
    text = unicodedata.normalize("NFC", text)
    return text.replace("v", "u").replace("j", "i").replace("V", "U").replace("J", "I")


def validate_token(token: conllu.Token) -> bool:
    """Validate that a token has required fields and valid data.

    Args:
        token: CoNLL-U token to validate

    Returns:
        True if token is valid, False otherwise
    """
    # Check for required fields
    if not token.get("form") or not token.get("lemma"):
        return False

    # Check for placeholder or invalid values
    form = token["form"]
    lemma = token["lemma"]

    # Skip tokens with placeholder values
    if form in ["_", ""] or lemma in ["_", ""]:
        return False

    # Skip tokens with only punctuation (but keep sentence-ending punctuation)
    if re.match(r"^[^\w\s]+$", form) and form not in [".", "!", "?"]:
        return False

    return True


def normalize_xpos(upos: str) -> str:
    """Normalize XPOS tag from UPOS using the LatinCy standard mapping.

    Args:
        upos: UPOS tag

    Returns:
        Normalized XPOS tag from LatinCy standard tagset
    """
    return UPOS_TO_XPOS.get(upos, "unknown")


def log_xpos_mismatch(treebank: str, upos: str, xpos: str, token: conllu.Token) -> None:
    """Log a UPOS/XPOS mismatch for debugging.

    Args:
        treebank: Treebank name for the log message
        upos: Current UPOS tag
        xpos: Current XPOS tag
        token: The token with the mismatch
    """
    expected = UPOS_TO_XPOS.get(upos)
    if expected is not None and xpos != expected:
        print(
            f"[MISMATCH] {treebank}: UPOS={upos} XPOS={xpos} "
            f"FORM={token.get('form', '')} LEMMA={token.get('lemma', '')}"
        )
