"""Data layer: adapters, catalogue, pseudonymisation, splits, labels.

Import order matters only in one place: everything that touches employee ids
goes through :mod:`bharatface.data.pseudonymise` before it reaches any table.
"""

from .folders import FolderStatus, SourceFolder, discover, normalise_batch
from .pseudonymise import Pseudonymiser
from .records import ImageRecord, Layout, RawImage, Role, parse_filename

__all__ = [
    "FolderStatus",
    "ImageRecord",
    "Layout",
    "Pseudonymiser",
    "RawImage",
    "Role",
    "SourceFolder",
    "discover",
    "normalise_batch",
    "parse_filename",
]
