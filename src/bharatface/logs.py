"""Logging with redaction.

Every log line passes through :class:`RedactingFilter`, which replaces the
configured dataset and private paths, the home directory and anything shaped
like a dataset image filename with placeholders. This is a safety net, not a
licence to log sensitive values: code should log counts, never IDs or names.
"""

from __future__ import annotations

import logging
import re
import sys
from collections.abc import Iterable
from pathlib import Path

IMAGE_NAME = re.compile(r"(?:punch_photo|profile)_\d+_\d+\.(?:jpe?g|png)", re.IGNORECASE)
# An identity folder is a 3-12 digit employee id; the folder above it is a batch name.
ID_COMPONENT = re.compile(r"(?<=[/\\])\d{3,12}(?![\w-])")
# The batch name is hidden when an id folder sits below it (the id is what makes it identifying).
DATASET_BATCH = re.compile(r"(<DATASET>[/\\])[^/\\\s'\"]+(?=[/\\]<ID>)")


class RedactingFilter(logging.Filter):
    """Rewrite the rendered message so sensitive substrings never reach a handler."""

    def __init__(self, replacements: Iterable[tuple[str, str]] = ()):
        super().__init__()
        # Longest first, so a nested path is replaced before its parent.
        pairs = [(str(src), dst) for src, dst in replacements if str(src) not in ("", ".", "/")]
        self._pairs = sorted(pairs, key=lambda p: len(p[0]), reverse=True)

    def redact(self, text: str) -> str:
        for src, dst in self._pairs:
            text = text.replace(src, dst)
        text = ID_COMPONENT.sub("<ID>", text)
        text = DATASET_BATCH.sub(r"\1<BATCH>", text)
        return IMAGE_NAME.sub("<IMAGE_FILE>", text)

    def filter(self, record: logging.LogRecord) -> bool:
        message = self.redact(record.getMessage())
        record.msg, record.args = message, ()
        if record.exc_info and not record.exc_text:
            record.exc_text = logging.Formatter().formatException(record.exc_info)
        if record.exc_text:
            record.exc_text = self.redact(record.exc_text)
        return True


def redaction_pairs(dataset_root: Path | None, private_root: Path | None) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    if dataset_root:
        pairs.append((str(dataset_root), "<DATASET>"))
    if private_root:
        pairs.append((str(private_root), "<PRIVATE>"))
    pairs.append((str(Path.home()), "~"))
    return pairs


def configure_logging(
    level: str = "INFO",
    dataset_root: Path | None = None,
    private_root: Path | None = None,
    stream=None,
) -> logging.Logger:
    """Configure the ``bharatface`` logger tree with a redacting handler."""
    logger = logging.getLogger("bharatface")
    logger.setLevel(level.upper())
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
    handler = logging.StreamHandler(stream or sys.stderr)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s"))
    handler.addFilter(RedactingFilter(redaction_pairs(dataset_root, private_root)))
    logger.addHandler(handler)
    return logger
