"""Default values of every tunable parameter, read from ``defaults.json`` (each key has a ``value`` and a ``doc``)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# File read at import time.
DEFAULTS_FILE: Path = Path(__file__).with_name("defaults.json")


def load_defaults(path: str | Path = DEFAULTS_FILE) -> dict[str, Any]:
    """Read a defaults file and keep only the values.

    >>> defaults = load_defaults()
    >>> defaults["universe"], defaults["partition"]
    ([0.0, 1.0, 501], False)

    :param path: JSON file mapping each key to ``{"value": ..., "description": ...}``
    :returns: key -> value
    """
    # Keep only the value of each entry: the JSON maps every key to a value and a description
    return {k: v["value"] for k, v in json.loads(Path(path).read_text(encoding="utf-8")).items()}


# Default values used by every module; edit ``defaults.json`` to change them.
DEFAULTS: dict[str, Any] = load_defaults()
