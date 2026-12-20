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

**Names.** Every component of the relative path (folders as well as the file
name) is checked like a file name. A path with an identifier in it is refused
and shown as ``<redacted path N>``, never in full. So is a file refused for
its type or binary content.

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
from typing import Any, Protocol

import yaml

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
# Folder names carry run timestamps ("study-rq3-val-2026-12-19T10-11-12"); the
# timestamp is removed from a folder name before the id-like check.
RUN_TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}")

# Column and key names that hold one person's or one photo's id.
IDENTIFIER_KEYS = frozenset({"pid", "pid_a", "pid_b", "image_id", "image_a", "image_b"})

# A known id is matched from this many leading characters up to its full length.
# Not a blanket pattern rule: a hex run refuses a file only if it is (a prefix
# of) an id in the catalogue, so digests such as a manifest hash pass.
KNOWN_PREFIX = 8
HEX_RUN = re.compile(r"(?<![0-9a-fA-F])[0-9a-fA-F]{8,16}(?![0-9a-fA-F])")
IMAGE_NAME = re.compile(r"(?:punch_photo|profile)_\d{10,}_\d{3,}", re.I)

# Free text (.md, .txt): a people word next to a bare integer 1..9, either way
# round ("n_identities: 4", "| identities | 4 |", "3 people"). Not "10", "<10", "3.5".
_PEOPLE_WORD = (
    r"(?<![A-Za-z])(?:identit(?:y|ies)|persons?|people|subjects?|employees?|pids?|ids)(?![A-Za-z])"
)
_SMALL_INT = r"(?<![\d.])0*[1-9](?:\.0+)?(?!\d|\.\d)"
PEOPLE_THEN_SMALL = re.compile(
    _PEOPLE_WORD + r"(?:_(?:count|total|num|n))?[\s:=|*`_()\[\]\-]{0,8}" + _SMALL_INT, re.I
)
SMALL_THEN_PEOPLE = re.compile(
    _SMALL_INT + r"[\s*`_]{0,2}(?:of(?:\s+the)?\s+)?" + _PEOPLE_WORD, re.I
)
TABLE_SEPARATOR = re.compile(r"\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*")


class IdDenylistLike(Protocol):
    """The guard's keyed real-id denylist (``guard.IdDenylist``), for matching only."""

    def contains_known_id(self, text: str) -> bool: ...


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


def _printable(text: str) -> str:
    """``text`` without a BOM, zero-width or other non-printing characters."""
    return "".join(ch for ch in text if ch.isprintable())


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
        text = _printable(value).strip()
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


def _small_group(key: str) -> str:
    return f"group smaller than {MIN_GROUP} identities in '{key}'"


def _walk(node: Any, key: str | None, counting: str | None) -> str | None:
    """Refuse an identifier key, or a small count anywhere below a people key."""
    if isinstance(node, dict):
        for k, v in node.items():
            k = _printable(str(k))
            if k.strip().lower() in IDENTIFIER_KEYS:
                return f"identifier key '{k.strip().lower()}'"
            found = _walk(v, k, k if counts_people(k) else counting)
            if found:
                return found
    elif isinstance(node, list):
        for item in node:
            found = _walk(item, key, counting)
            if found:
                return found
    elif counting and _small_group_values([node]):
        return _small_group(counting)
    return None


def _check_json(text: str) -> str | None:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return "not valid JSON"
    return _walk(data, None, None)


def _check_yaml(text: str) -> str | None:
    try:
        # Aliases can recurse or blow up exponentially; the gate refuses them.
        if any(isinstance(e, yaml.AliasEvent) for e in yaml.parse(text)):
            return "YAML aliases are not allowed"
        documents = list(yaml.safe_load_all(text))
    except yaml.YAMLError:
        return "not valid YAML"
    except RecursionError:
        return "too deeply nested"
    return _walk(documents, None, None)


def _check_table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> str | None:
    names = [_printable(name).strip().lower() for name in header]
    for name in names:
        if name in IDENTIFIER_KEYS:
            return f"identifier column '{name}'"
    guarded = [(i, name) for i, name in enumerate(names) if counts_people(name)]
    for row in rows:
        for i, name in guarded:
            if i < len(row) and _small_group_values([row[i]]):
                return f"group smaller than {MIN_GROUP} identities in column '{name}'"
    return None


def _check_csv(text: str) -> str | None:
    rows = list(csv.reader(io.StringIO(text)))
    if not rows:
        return None
    return _check_table(rows[0], rows[1:])


def _cells(line: str) -> list[str]:
    cells = line.strip().strip("|").split("|")
    return [cell.strip() for cell in cells]


def _check_text(text: str) -> str | None:
    """Markdown or plain text: pipe tables, then people words next to small numbers."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if i and "|" in lines[i - 1] and TABLE_SEPARATOR.fullmatch(line) and "|" in line:
            end = i + 1
            while end < len(lines) and "|" in lines[end]:
                end += 1
            found = _check_table(_cells(lines[i - 1]), [_cells(r) for r in lines[i + 1 : end]])
            if found:
                return found
    for line in lines:
        if PEOPLE_THEN_SMALL.search(line) or SMALL_THEN_PEOPLE.search(line):
            return f"group smaller than {MIN_GROUP} identities in a line of text"
    return None


def _name_rules(parts: Sequence[str], known: KnownIds | None, denylist: Any) -> list[str]:
    """Rules broken by the path itself: every component, folders included."""
    joined = "/".join(parts)
    rules: list[str] = []
    if IMAGE_NAME.search(joined):
        rules.append("dataset image filename in content or name")
    if ID_LIKE.search(parts[-1]) or ID_LIKE.search(RUN_TIMESTAMP.sub("", "/".join(parts[:-1]))):
        rules.append("identifier-like number in the file name or a folder name")
    if (known is not None and known.found_in(joined)) or (
        denylist is not None and denylist.contains_known_id(joined)
    ):
        rules.append("known identifier in content or name")
    return rules


def check_file(
    path: Path,
    data: bytes,
    known: KnownIds | None = None,
    denylist: IdDenylistLike | None = None,
    rel: Path | None = None,
) -> list[str]:
    """Return the rules this file breaks. Empty list means it may be exported.

    ``rel`` is the path below the export root; every component of it is checked.
    Without it only the file name is. ``denylist`` is the guard's keyed real-id
    denylist, applied to the content and the path. No rule names a value.
    """
    rules: list[str] = []
    suffix = path.suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        shown = suffix if re.fullmatch(r"\.[a-z][a-z0-9]{0,5}", suffix) else "(unrecognised)"
        rules.append(f"file type '{shown}' is not an aggregate format")
    if len(data) > MAX_BYTES:
        rules.append(f"larger than {MAX_BYTES} bytes")
    if b"\x00" in data[:8192]:
        rules.append("binary content")
        return rules

    text = data.decode("utf-8-sig", errors="replace")
    if IMAGE_NAME.search(text):
        rules.append("dataset image filename in content or name")
    if known is not None and known.found_in(text):
        rules.append("known identifier in content or name")
    if denylist is not None and denylist.contains_known_id(text):
        rules.append("known identifier in content or name")
    for rule in _name_rules((rel or Path(path.name)).parts, known, denylist):
        rules.append(rule)
    rules = list(dict.fromkeys(rules))

    found = None
    if suffix == ".json":
        found = _check_json(text)
    elif suffix in (".yaml", ".yml"):
        found = _check_yaml(text)
    elif suffix == ".csv":
        found = _check_csv(text)
    elif suffix in (".md", ".txt"):
        found = _check_text(text)
    if found:
        rules.append(found)
    return rules


def gate(
    files: Sequence[Path],
    root: Path,
    known: KnownIds | None = None,
    denylist: IdDenylistLike | None = None,
) -> ExportResult:
    allowed: list[str] = []
    refused: list[Refusal] = []
    for n, file in enumerate(files, 1):
        rel_path = file.relative_to(root) if file.is_relative_to(root) else Path(file.name)
        rel = rel_path.as_posix()
        # A refused path is never shown in full: not for an identifier in it
        # (folders included), nor for a disallowed type or binary content.
        redacted = f"<redacted path {n}>"
        hidden = file.suffix.lower() not in ALLOWED_SUFFIXES or bool(
            _name_rules(rel_path.parts, known, denylist)
        )
        if file.is_symlink():
            refused.append(Refusal(redacted if hidden else rel, "symbolic link"))
            continue
        try:
            data = file.read_bytes()
        except OSError:
            refused.append(Refusal(redacted if hidden else rel, "unreadable"))
            continue
        rules = check_file(file, data, known, denylist, rel_path)
        shown = redacted if hidden or "binary content" in rules else rel
        if rules:
            refused.extend(Refusal(shown, rule) for rule in rules)
        else:
            allowed.append(rel)
    return ExportResult(allowed=sorted(allowed), refused=refused)


def export(
    source: Path,
    destination: Path,
    known: KnownIds | None = None,
    denylist: IdDenylistLike | None = None,
) -> ExportResult:
    """Copy allow-listed files from ``source`` to ``destination``.

    Nothing is copied unless **every** file passes: a partial export is how a
    forbidden file ends up outside by accident.
    """
    # Symbolic links are listed so the gate refuses them: a link would be read
    # through to its target, which may lie outside the folder being exported.
    files = sorted(p for p in source.rglob("*") if p.is_symlink() or p.is_file())
    result = gate(files, source, known, denylist)
    if not result.ok:
        return result
    destination.mkdir(parents=True, exist_ok=True)
    for rel in result.allowed:
        target = destination / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((source / rel).read_bytes())
    return result
