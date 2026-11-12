"""One base class for the library's own operational errors.

The CLI catches it (with ``OSError`` and ``ValueError``) and prints a single
redacted line, so an expected failure - a missing model, a key that will not
load, a changed chunk layout - never reaches the terminal as a traceback whose
message has not passed through the path redactor.
"""

from __future__ import annotations


class BharatFaceError(RuntimeError):
    """An expected, explainable failure of a library operation."""
