from __future__ import annotations

import re
from unidecode import unidecode

_WS_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[^a-z0-9 ]+")


def normalize_name(name: str) -> str:
    """Normalize player names for joining across datasets.

    - strip accents (unidecode)
    - lowercase
    - remove punctuation
    - collapse whitespace

    This is intentionally simple and logged as best-effort.
    """
    if name is None:
        return ""
    s = unidecode(str(name)).lower().strip()
    s = s.replace("\u2019", "'")
    s = _PUNCT_RE.sub(" ", s)
    s = _WS_RE.sub(" ", s).strip()

    # Drop common positional suffixes found in some honors tables (e.g., "Nikola Jokic C")
    parts = s.split(" ")
    if len(parts) >= 2 and parts[-1] in {"c", "f", "g", "sf", "pf", "sg", "pg"}:
        s = " ".join(parts[:-1])

    return s
