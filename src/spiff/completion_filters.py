"""Validated parsing for completion-filter command values."""

from __future__ import annotations

from datetime import datetime
from typing import Optional


TRUE_VALUES = frozenset({"1", "true", "yes", "y", "on"})
FALSE_VALUES = frozenset({"0", "false", "no", "n", "off"})
ACCEPTED_TIMESTAMP_FORMATS = (
    "%Y-%m-%d",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%dT%H:%M:%S",
)


def parse_skip_completed_value(raw: Optional[str]) -> tuple[bool, Optional[str]]:
    """Return ``(enabled, normalized_since)`` for a CLI completion filter."""
    if raw is None:
        return False, None
    text = str(raw).strip()
    if not text or text.lower() in TRUE_VALUES:
        return True, None
    if text.lower() in FALSE_VALUES:
        return False, None
    for timestamp_format in ACCEPTED_TIMESTAMP_FORMATS:
        try:
            parsed = datetime.strptime(text, timestamp_format)
        except ValueError:
            continue
        if timestamp_format == "%Y-%m-%d":
            return True, parsed.strftime("%Y-%m-%d 00:00:00")
        return True, parsed.strftime("%Y-%m-%d %H:%M:%S")
    raise ValueError(
        "--skip-completed must be one of: true/false, YYYY-MM-DD, or YYYY-MM-DD[ T]HH:MM:SS"
    )
