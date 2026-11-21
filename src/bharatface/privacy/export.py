"""The export gate: the only way anything leaves the private folder.

Governance: *``export`` copies only allow-listed file types and refuses any
table with a group smaller than 10 identities.*

Two independent checks, both of which must pass:

**Type.** Only aggregate formats (``.json``, ``.csv``, ``.md``, ``.txt``,
``.yaml``) are copied. Images, arrays, Parquet files, archives and anything
binary are refused by extension *and* by content sniffing, so renaming
``embeddings.npy`` to ``results.csv`` does not get it through.

**Small groups.** A count of fewer than 10 identities can re-identify people:
"3 identities in batch X failed" is a much smaller haystack than it looks.
Every integer in a column whose name counts identities is checked, and a value
between 1 and 9 refuses the file. Zero is allowed — it names nobody.

**Identifiers.** A JSON key or CSV column named exactly like a per-person or
per-photo id column (``pid``, ``image_id`` ...) refuses the file, whatever it
holds. Given the catalogue's ids, any hex run of 8 to 16 characters that is a
known pid or image id, or a prefix of one, refuses the file too. The ids are
held in memory only and a refusal never names the matched value.

The gate never repairs a file. It refuses, names the rule, and leaves the
decision to a human.
"""

from __future__ import annotations

import csv
import io
import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ALLOWED_SUFFIXES = frozenset({".json", ".csv", ".md", ".txt", ".yaml", ".yml"})
MIN_GROUP = 10
MAX_BYTES = 5_000_000

# Column or key names that count people. Any key containing one of these words
# as a whole underscore-separated word, anywhere in the key, is checked:
# "identities_without_registration", "failing_identities" and "training_people"
# count people just as much as "n_identities" does. Checked case-insensitively
# with ``counts_people`` (a search, not a match from the start of the key).
IDENTITY_COUNT_KEYS = re.compile(
    r"(^|_)(n_)?(identit(y|ies)|persons?|people|subjects?|employees?|pids?|ids)(_|$)",
    re.I,
)

ID_LIKE = re.compile(r"(?<!\d)\d{4,12}(?!\d)")

# Column and key names that hold one person's or one photo's id.
IDENTIFIER_KEYS = frozenset({"pid", "pid_a", "pid_b", "image_id", "image_a", "image_b"})

# A known id is matched from this many leading characters up to its full length.
# Not a blanket pattern rule: a hex run refuses a file only if it is (a prefix
# of) an id in the catalogue, so digests such as a manifest hash pass.
KNOWN_PREFIX = 8
HEX_RUN = re.compile(r"(?<![0-9a-fA-F])[0-9a-fA-F]{8,16}(?![0-9a-fA-F])")
IMAGE_NAME = re.compile(r"(?:punch_photo|profile)_\d{10,}_\d{3,}", re.I)


@dataclass(frozen=True)
class Refusal:
    file: str
    rule: str


@dataclass(frozen=True)
class ExportResult:
    allowed: list[str]
    refused: list[Refusal]

    @property
    def ok(self) -> bool:
        return not self.refused

    def as_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "refused": [{"file": r.file, "rule": r.rule} for r in self.refused],
            "passed": self.ok,
        }


class KnownIds:
    """The catalogue's pids and image ids, for matching only. Never printed."""

    def __init__(self, ids: Iterable[str]) -> None:
        self._by_prefix: dict[str, set[str]] = {}
        for value in ids:
            if value and len(value) >= KNOWN_PREFIX:
                value = value.lower()
                self._by_prefix.setdefault(value[:KNOWN_PREFIX], set()).add(value)

    def __len__(self) -> int:
        return sum(len(v) for v in self._by_prefix.values())

    def __repr__(self) -> str:
        return f"KnownIds({len(self)} ids)"

    def found_in(self, text: str) -> bool:
        for match in HEX_RUN.finditer(text):
            token = match.group().lower()
            candidates = self._by_prefix.get(token[:KNOWN_PREFIX])
            if candidates and any(value.startswith(token) for value in candidates):
                return True
        return False


# A plain decimal number written as text, as CSV cells and some JSON values are:
# "7", "007", "+5", "5.0", "4.8", ".5", "1e1". Anything else ("<10", "n/a",
# "nan", "1,000") is not read as a number.
NUMERIC_TEXT = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")


def counts_people(key: str) -> bool:
    """True if ``key`` contains a people-count word anywhere, as a whole word."""
    return bool(IDENTITY_COUNT_KEYS.search(key))


def _as_number(value: Any) -> int | float | None:
    """The numeric value of a count field, or None if it is not a number.

    Booleans are not counts. Floats are kept as they are - a projected 4.8 or
    5.0 people is checked without rounding. Text counts only if it is a plain
    decimal number, so a suppressed "<10" stays allowed.
    """
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int | float):
        return value
    if isinstance(value, str):
        text = value.strip()
        if NUMERIC_TEXT.fullmatch(text):
            return float(text)
    return None


def _small_group_values(numbers: Iterable[Any]) -> bool:
    """True if any value is a positive count below the minimum group size."""
    for value in numbers:
        number = _as_number(value)
        if number is not None and 0 < number < MIN_GROUP:
            return True
    return False


def _check_json(text: str) -> str | None:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return "not valid JSON"

    def walk(node: Any, key: str | None) -> str | None:
        if isinstance(node, dict):
            for k, v in node.items():
                k = str(k)
                if k.strip().lower() in IDENTIFIER_KEYS:
                    return f"identifier key '{k.strip().lower()}'"
                found = walk(v, k)
                if found:
                    return found
        elif isinstance(node, list):
            if key and counts_people(key) and _small_group_values(node):
                return f"group smaller than {MIN_GROUP} identities in '{key}'"
            for item in node:
                found = walk(item, key)
                if found:
                    return found
        elif key and counts_people(key) and _small_group_values([node]):
            return f"group smaller than {MIN_GROUP} identities in '{key}'"
        return None

    return walk(data, None)


def _check_csv(text: str) -> str | None:
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        return None
    for name in reader.fieldnames:
        if name and name.strip().lower() in IDENTIFIER_KEYS:
            return f"identifier column '{name.strip().lower()}'"
    guarded = [name for name in reader.fieldnames if name and counts_people(name)]
    for row in reader:
        for name in guarded:
            if _small_group_values([row.get(name)]):
                return f"group smaller than {MIN_GROUP} identities in column '{name}'"
    return None


def check_file(path: Path, data: bytes, known: KnownIds | None = None) -> list[str]:
    """Return the rules this file breaks. Empty list means it may be exported."""
    rules: list[str] = []
    suffix = path.suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        rules.append(f"file type '{suffix or path.name}' is not an aggregate format")
    if len(data) > MAX_BYTES:
        rules.append(f"larger than {MAX_BYTES} bytes")
    if b"\x00" in data[:8192]:
        rules.append("binary content")
        return rules

    text = data.decode("utf-8", errors="replace")
    if IMAGE_NAME.search(text) or IMAGE_NAME.search(path.name):
        rules.append("dataset image filename in content or name")
    if ID_LIKE.search(path.name):
        rules.append("identifier-like number in the file name")
    if known is not None and (known.found_in(text) or known.found_in(path.name)):
        rules.append("known identifier in content or name")

    if suffix == ".json":
        found = _check_json(text)
        if found:
            rules.append(found)
    elif suffix == ".csv":
        found = _check_csv(text)
        if found:
            rules.append(found)
    return rules


def gate(files: Sequence[Path], root: Path, known: KnownIds | None = None) -> ExportResult:
    allowed: list[str] = []
    refused: list[Refusal] = []
    for file in files:
        rel = file.relative_to(root).as_posix() if file.is_relative_to(root) else file.name
        try:
            data = file.read_bytes()
        except OSError:
            refused.append(Refusal(rel, "unreadable"))
            continue
        rules = check_file(file, data, known)
        if rules:
            refused.extend(Refusal(rel, rule) for rule in rules)
        else:
            allowed.append(rel)
    return ExportResult(allowed=sorted(allowed), refused=refused)


def export(source: Path, destination: Path, known: KnownIds | None = None) -> ExportResult:
    """Copy allow-listed files from ``source`` to ``destination``.

    Nothing is copied unless **every** file passes: a partial export is how a
    forbidden file ends up outside by accident.
    """
    files = sorted(p for p in source.rglob("*") if p.is_file())
    result = gate(files, source, known)
    if not result.ok:
        return result
    destination.mkdir(parents=True, exist_ok=True)
    for rel in result.allowed:
        target = destination / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((source / rel).read_bytes())
    return result
