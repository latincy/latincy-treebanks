"""Harrington treebank configuration.

Harrington Latin dependency treebanks (perseids-publications/harrington-trees,
CC BY-SA 4.0), converted from Perseus XML to UD CoNLL-U by
`scripts/treebanks/perseus_xml.py` / `scripts/convert_perseus_xml.py`.

Train-only **silver** (student-annotated), like LASLA — no dev/test from this
source. Same Perseus 9-char tagset as UD-Perseus, so it follows the Perseus
processing path (validate_and_clean=False; harmonization does the work) and
reuses the Perseus nec/neque MWT merge. AGLDT is intentionally absent (already
in-corpus as UD_Latin-Perseus). The combined input file
`la_harrington-ud-train.conllu` is produced by the batch converter.
"""

from pathlib import Path

from ._base import TreebankConfig
from .perseus import PERSEUS_REFERENCE_TAGSET
from restructure.merge_mwt import merge_cum_clitic, merge_hyphen_compounds
from restructure.fix_orphans import fix_punct_orphans, drop_multi_orphan_sentence
from restructure.sent_decompose import decompose_sentence
from harmonize.harrington_upos import harmonize_harrington_upos


def _process_harrington_sentence(sentence):
    """Harrington sentence processor. First apply converter-artifact repairs:
    PRON+-cum and the fixed compounds nec (ne+-c) / nisi (ni+-si), then retag
    PUNCT tokens the converter dumped onto `orphan`. Then DROP sentences still
    carrying >=2 orphans (holistically garbled silver trees) — single-orphan
    sentences are kept, leaving Harrington's orphan rate in line with the gold
    treebanks. Productive enclitics stay split for the v3.11 MWT pass; the
    dropped garbled sentences are flagged for v3.11 re-annotation + re-admission.
    Returns None to drop (the pipeline skips None sentences)."""
    sentence = merge_cum_clitic(sentence)
    sentence = merge_hyphen_compounds(sentence)
    sentence = fix_punct_orphans(sentence)
    return drop_multi_orphan_sentence(sentence, max_orphans=2)


config = TreebankConfig(
    name="harrington",
    display_name="Harrington",
    default_input_dir=Path("assets/raw/harrington"),
    splits=["train"],
    input_filename_pattern="la_harrington-ud-{split}.conllu",
    output_filename_pattern="la_harrington-ud-{split}.conllu",
    upos_rules=[harmonize_harrington_upos],
    validate_and_clean=False,
    train_only=True,
    sentence_processor=_process_harrington_sentence,
    sentence_splitter=decompose_sentence,
    reference_tagset=PERSEUS_REFERENCE_TAGSET,
    processing_notes=[
        "- Converted from Harrington Perseus XML via perseus_xml.py",
        "- Train-only silver (student-annotated); no dev/test",
        "- Perseus 9-char tagset; LatinCy standard XPOS via harmonization",
        "- Closed-class UPOS via data/upos/harrington_upos_map.tsv (AGDT vs processed Perseus, pooled-UD-confirmed)",
        "- Remaining closed-class divergences via data/upos/closed_class_map.tsv (pooled UD)",
        "- PRON + -cum pairs merged into tecum/mecum/secum etc.",
        "- Fixed compounds nec (ne+-c) / nisi (ni+-si) merged whole; productive enclitics (-que/-ve/-ne) left split for v3.11",
        "- PUNCT tokens the converter dumped onto `orphan` retagged as `punct`",
        "- Sentences with >=2 residual orphans dropped (garbled silver trees); single-orphan kept (v3.11: re-annotate + re-admit dropped)",
        "- Sentence decomposition: split at ;/:/./?/! with clean conj boundaries (matches UDante/ITTB)",
    ],
)
