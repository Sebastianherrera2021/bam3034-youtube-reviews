"""Helpers shared by the collection scripts."""

from __future__ import annotations

import os
import re
from pathlib import Path

from . import config


def load_api_key(env_file: Path = config.ROOT / ".env") -> str:
    """Read YOUTUBE_API_KEY from the environment or from the .env file."""
    key = os.environ.get("YOUTUBE_API_KEY", "").strip()
    if key:
        return key
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("YOUTUBE_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def _alias_regex(alias: str) -> re.Pattern:
    return re.compile(r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])", re.IGNORECASE)


_STRONG = [(b, _alias_regex(a)) for b, al in config.BRANDS.items() for a in al if a not in config.WEAK_ALIASES]
_WEAK = [(b, _alias_regex(a)) for b, al in config.BRANDS.items() for a in al if a in config.WEAK_ALIASES]


def detect_brands(text: str) -> list[str]:
    """Brands named in a text, in order of first appearance.

    Strong aliases (a brand or a product line) win. Weak aliases such as
    "note" or "hot" are used only when no strong alias is found.
    """
    text = text or ""
    hits = _find(text, _STRONG)
    return hits if hits else _find(text, _WEAK)


def _find(text: str, patterns: list) -> list[str]:
    found = {}
    for brand, rx in patterns:
        m = rx.search(text)
        if m and (brand not in found or m.start() < found[brand]):
            found[brand] = m.start()
    return sorted(found, key=found.get)


def is_review_title(title: str) -> bool:
    """A phone review: a review keyword and no accessory, device or service word."""
    t = (title or "").lower()
    if any(_alias_regex(k.strip()).search(t) for k in config.NON_PHONE_KEYWORDS):
        return False
    return any(_alias_regex(k).search(t) for k in config.REVIEW_KEYWORDS)


_ISO = re.compile(r"P(?:(\d+)D)?T?(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?")


def duration_seconds(iso: str) -> int:
    """'PT1M52S' -> 112. YouTube Shorts are 3 minutes or less."""
    m = _ISO.fullmatch(iso or "")
    if not m:
        return 0
    d, h, mi, s = (int(x or 0) for x in m.groups())
    return d * 86400 + h * 3600 + mi * 60 + s
