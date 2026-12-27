"""Treebank configuration registry.

Usage:
    from treebank_rules import get_treebank_config, list_treebanks

    config = get_treebank_config("proiel")
    all_names = list_treebanks()
"""

from ._base import TreebankConfig
from . import circse, harrington, ittb, lasla, llct, perseus, proiel, udante

_REGISTRY: dict[str, TreebankConfig] = {
    "circse": circse.config,
    "harrington": harrington.config,
    "ittb": ittb.config,
    "lasla": lasla.config,
    "llct": llct.config,
    "perseus": perseus.config,
    "proiel": proiel.config,
    "udante": udante.config,
}


def get_treebank_config(name: str) -> TreebankConfig:
    """Get the configuration for a treebank by name.

    Args:
        name: Lowercase treebank name (e.g., 'proiel', 'circse')

    Returns:
        TreebankConfig for the specified treebank

    Raises:
        KeyError: If the treebank name is not registered
    """
    name = name.lower()
    if name not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY.keys()))
        raise KeyError(f"Unknown treebank '{name}'. Available: {available}")
    return _REGISTRY[name]


def list_treebanks() -> list[str]:
    """Return sorted list of registered treebank names."""
    return sorted(_REGISTRY.keys())


__all__ = ["TreebankConfig", "get_treebank_config", "list_treebanks"]
