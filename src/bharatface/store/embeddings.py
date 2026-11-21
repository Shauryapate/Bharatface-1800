"""The embedding store: one folder per pipeline, one array per folder.

Layout, inside the private folder::

    embeddings/<model>__<crops>/
        vectors.npy      float16 [N, dim], unit-length rows (A6), memory-mappable
        index.parquet    row order of vectors.npy: image_id, pid, role
        meta.json        model, its SHA-256, crops, dim, rows, timings, item hash
        parts/           only while a run is unfinished (see vision/embedding.py)

**Why float16.** 21,791 x 512 values are 22 MB instead of 45 MB, and the
rounding error on a cosine similarity is about 1e-3 at most, far below any
threshold that matters (a test measures it). Similarities are always computed
in float32.

**Why one array, not a file per person.** Scoring is a matrix product; one
contiguous array makes it a single memory-mapped read. Erasure therefore
*rewrites* the array without the person's rows (:func:`forget_pid`), the same
way ``forget`` rewrites every Parquet table.

All writes go to a temporary file first and are renamed into place, so a crash
never leaves a half-written store, and every file is owner-only (600).
"""

from __future__ import annotations

import io
import json
import os
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from ..errors import BharatFaceError

EMBEDDINGS_DIR = "embeddings"
VECTORS_FILE = "vectors.npy"
INDEX_FILE = "index.parquet"
META_FILE = "meta.json"
PARTS_DIR = "parts"

INDEX_SCHEMA = pa.schema([("image_id", pa.string()), ("pid", pa.string()), ("role", pa.string())])


class StoreError(BharatFaceError):
    pass


def key(model: str, crops: str) -> str:
    return f"{model}__{crops}"


def store_dir(private_root: Path, model: str, crops: str) -> Path:
    return private_root / EMBEDDINGS_DIR / key(model, crops)


def _atomic_save_array(path: Path, array: np.ndarray) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as handle:
        np.save(handle, array, allow_pickle=False)
    tmp.replace(path)
    path.chmod(0o600)


def _atomic_write_table(path: Path, table: pa.Table) -> None:
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(path)
    path.chmod(0o600)


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True))
    tmp.replace(path)
    path.chmod(0o600)


def write(
    directory: Path,
    index: pa.Table,
    vectors: np.ndarray,
    meta: dict[str, Any],
) -> None:
    """Write a complete store. ``vectors`` rows must match ``index`` rows."""
    if index.num_rows != len(vectors):
        raise StoreError("index and vectors differ in length")
    directory.mkdir(parents=True, exist_ok=True)
    os.chmod(directory, 0o700)
    vectors = np.asarray(vectors, dtype=np.float16)
    # Order matters for a reader that arrives mid-write: meta last, so a store
    # with a meta.json is always complete.
    _atomic_save_array(directory / VECTORS_FILE, vectors)
    _atomic_write_table(directory / INDEX_FILE, index.select(INDEX_SCHEMA.names))
    _atomic_write_json(directory / META_FILE, {**meta, "rows": index.num_rows})


@dataclass
class Store:
    """A finished store, opened read-only. ``vectors`` is memory-mapped."""

    directory: Path
    index: pa.Table
    vectors: np.ndarray
    meta: dict[str, Any]

    @property
    def rows(self) -> int:
        return self.index.num_rows

    def positions(self) -> dict[str, int]:
        return {image_id: i for i, image_id in enumerate(self.index.column("image_id").to_pylist())}

    def lookup(self, image_ids: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        """Vectors (float32) for the ids that have one, and a found-mask over ``image_ids``."""
        pos = self.positions()
        found = np.array([i in pos for i in image_ids], dtype=bool)
        rows = [pos[i] for i in image_ids if i in pos]
        dim = self.vectors.shape[1]
        vectors = np.asarray(self.vectors[rows], dtype=np.float32).reshape(-1, dim)
        return vectors, found


def is_complete(directory: Path) -> bool:
    return (directory / META_FILE).is_file() and (directory / VECTORS_FILE).is_file()


def open_store(directory: Path) -> Store:
    if not is_complete(directory):
        raise StoreError("embedding store not found or unfinished; run 'embed run' first")
    meta = json.loads((directory / META_FILE).read_text())
    index = pq.read_table(directory / INDEX_FILE)
    vectors = np.load(directory / VECTORS_FILE, mmap_mode="r", allow_pickle=False)
    if vectors.shape[0] != index.num_rows or meta.get("rows") != index.num_rows:
        raise StoreError("embedding store is inconsistent (rows differ); rebuild it")
    return Store(directory, index, vectors, meta)


def list_stores(private_root: Path) -> list[Path]:
    root = private_root / EMBEDDINGS_DIR
    if not root.is_dir():
        return []
    return sorted(p for p in root.iterdir() if p.is_dir() and "__" in p.name)


# --------------------------------------------------------------------- erasure


def drop_pid(index: pa.Table, pid: str) -> tuple[pa.Table, np.ndarray, int]:
    """The index without ``pid``'s rows, the keep mask for the vectors, rows removed."""
    keep_mask = pc.fill_null(pc.invert(pc.equal(index.column("pid"), pid)), True)
    keep = np.asarray(keep_mask.to_numpy(zero_copy_only=False), dtype=bool)
    return index.filter(keep_mask), keep, int(len(keep) - int(keep.sum()))


def erased_meta(meta: dict[str, Any], rows: int) -> dict[str, Any]:
    """meta.json after one erasure that left ``rows`` rows."""
    return {**meta, "rows": rows, "erasures": int(meta.get("erasures", 0)) + 1}


def array_bytes(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)
    return buffer.getvalue()


def table_bytes(table: pa.Table) -> bytes:
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink, compression="zstd")
    return sink.getvalue().to_pybytes()


def json_bytes(data: dict[str, Any]) -> bytes:
    return json.dumps(data, indent=2, sort_keys=True).encode()


def _filter_pair(table_path: Path, array_path: Path, pid: str, confirm: bool) -> int:
    """Remove one pid's rows from a (parquet index, npy array) pair."""
    table, keep, removed = drop_pid(pq.read_table(table_path), pid)
    if removed and confirm:
        vectors = np.load(array_path, allow_pickle=False)
        _atomic_save_array(array_path, vectors[keep])
        _atomic_write_table(table_path, table)
    return removed


def forget_pid(directory: Path, pid: str, *, confirm: bool) -> tuple[int, int]:
    """Rewrite a finished store without ``pid``; drop any unfinished run.

    Returns (rows removed from the finished store, part files removed). An
    unfinished run's parts are deleted outright rather than filtered: its frozen
    item list includes the erased person, so it could never resume consistently.
    The next ``embed run`` starts that pipeline afresh.

    ``privacy.forget`` does not call this: it runs the same steps in two phases
    (check everything, then stage and swap; A118) using :func:`drop_pid`,
    :func:`erased_meta` and the ``*_bytes`` helpers. This stays for direct callers.
    """
    removed = 0
    if is_complete(directory) and (directory / INDEX_FILE).is_file():
        removed = _filter_pair(directory / INDEX_FILE, directory / VECTORS_FILE, pid, confirm)
        if confirm and removed:
            meta = json.loads((directory / META_FILE).read_text())
            rows = pq.read_metadata(directory / INDEX_FILE).num_rows
            _atomic_write_json(directory / META_FILE, erased_meta(meta, rows))
    parts = directory / PARTS_DIR
    part_files = sum(1 for p in parts.rglob("*") if p.is_file()) if parts.is_dir() else 0
    if part_files and confirm:
        remove_parts(directory)
    return removed, part_files


def remove_parts(directory: Path) -> None:
    parts = directory / PARTS_DIR
    if parts.is_dir():
        shutil.rmtree(parts)
