"""Per-token overrides for treebank-specific annotation errors."""

from .circse import MORPH_OVERRIDES, LEMMA_OVERRIDES
from .lasla import LASLA_OVERRIDES
from .apply import apply_token_overrides
