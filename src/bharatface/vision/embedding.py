"""The embedding job: one pass of one model over the aligned crops.

"Align once, embed many" (A1): this job never touches the raw dataset. It reads
the 112x112 crops that phase 3 wrote, so a model runs on exactly the pixels
every other model sees, and a new model costs one embedding pass, not a new
detection pass.

A *pipeline* is a (model, crops) pair, e.g. ``arcface_r50`` on ``scrfd`` crops
or ``sface`` on ``yunet`` crops (the permissive detector + recogniser pair,
A4). Each pipeline has its own store (``store/embeddings.py``).

The run mechanics are those of the alignment job, for the same reasons: the
item list is sorted and cut into fixed chunks; spawned worker processes (never
forked: see phase 3, defect 1) load the model once and embed whole chunks; the
main process writes each finished chunk to ``parts/part-NNNNN.{npy,parquet}``
atomically; a rerun skips finished chunks; ``parts/meta.json`` freezes the
layout. When every chunk exists, the parts are concatenated into the final
store and removed.

Only images with a crop from the chosen detector are embedded. The rest are
*failures to acquire* for that pipeline and are accounted for in the
benchmark, not hidden.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from ..errors import BharatFaceError
from ..store import embeddings as store
from . import alignment
from .embed import RECOGNIZERS, load

CROP_SOURCES = ("scrfd", "yunet")
SCOPES = ("research", "all")
DEFAULT_CHUNK_SIZE = 256

PART_SCHEMA = pa.schema(
    [
        ("image_id", pa.string()),
        ("pid", pa.string()),
        ("role", pa.string()),
        ("ms_read", pa.float32()),
        ("ms_embed", pa.float32()),
    ]
)


class EmbeddingError(BharatFaceError):
    pass


@dataclass(frozen=True)
class Item:
    image_id: str
    pid: str
    role: str


def select_items(
    detections: pa.Table, research: pa.Table | None, crops: str, scope: str
) -> list[Item]:
    """Images with a crop from ``crops``, in ``scope``, sorted by image id."""
    if crops not in CROP_SOURCES:
        raise EmbeddingError(f"unknown crop source '{crops}'")
    if scope not in SCOPES:
        raise EmbeddingError(f"unknown scope '{scope}'")
    # Selected by the chosen detector's own crop flag. ``status`` describes
    # SCRFD only: a YuNet pipeline must keep the images where YuNet found a face
    # and SCRFD did not, or the detector comparison loses exactly the cases it
    # exists to measure (defect found on the first real run).
    table = detections.filter(pc.fill_null(detections[f"crop_{crops}"], False))
    if scope == "research":
        if research is None:
            raise EmbeddingError("the research set is needed for scope 'research'")
        wanted = pa.array(sorted(set(research.column("image_id").to_pylist())))
        table = table.filter(pc.is_in(table["image_id"], value_set=wanted))
    items = [
        Item(r["image_id"], r["pid"], r["role"])
        for r in table.select(["image_id", "pid", "role"]).to_pylist()
    ]
    items.sort(key=lambda item: item.image_id)
    return items


# --------------------------------------------------------------------- workers

_WORKER: dict[str, Any] = {}


@dataclass(frozen=True)
class JobConfig:
    model: str
    crops: str
    private_root: Path
    model_path: Path


def _init_worker(config: JobConfig, factory: Callable[[JobConfig], Any] | None) -> None:
    os.umask(0o077)
    cv2.setNumThreads(1)
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
    model = factory(config) if factory is not None else load(config.model, config.model_path)
    _WORKER.update(config=config, model=model)


def _run_chunk(task: tuple[int, list[Item]]) -> tuple[int, list[dict], np.ndarray, int, float]:
    """Embed one chunk. Returns (id, rows, float16 vectors, unreadable count, peak MB)."""
    chunk_id, items = task
    config: JobConfig = _WORKER["config"]
    model = _WORKER["model"]
    crops, kept, read_ms = [], [], []
    unreadable = 0
    for item in items:
        t0 = time.perf_counter()
        path = alignment.crop_path(config.private_root, item.pid, item.image_id, config.crops)
        crop = cv2.imread(os.fspath(path), cv2.IMREAD_COLOR)
        if crop is None or crop.shape != (112, 112, 3):
            unreadable += 1  # align check verified every crop; counted, never fatal
            continue
        crops.append(crop)
        kept.append(item)
        read_ms.append((time.perf_counter() - t0) * 1000)
    vectors = np.zeros((0, RECOGNIZERS[config.model].dim), np.float16)
    rows: list[dict] = []
    if crops:
        t0 = time.perf_counter()
        vectors = model.embed(np.stack(crops)).astype(np.float16)
        per_image = (time.perf_counter() - t0) * 1000 / len(crops)
        rows = [
            {
                "image_id": it.image_id,
                "pid": it.pid,
                "role": it.role,
                "ms_read": ms,
                "ms_embed": per_image,
            }
            for it, ms in zip(kept, read_ms, strict=True)
        ]
    return chunk_id, rows, vectors, unreadable, alignment._peak_rss_mb()


# --------------------------------------------------------------------- parts


def parts_dir(private_root: Path, model: str, crops: str) -> Path:
    return store.store_dir(private_root, model, crops) / store.PARTS_DIR


def _write_part(directory: Path, chunk_id: int, rows: Sequence[dict], vectors: np.ndarray) -> None:
    base = directory / f"part-{chunk_id:05d}"
    npy, table = base.with_suffix(".npy"), base.with_suffix(".parquet")
    store._atomic_save_array(npy, vectors)
    # The table is written last: a part counts as done only when its table exists.
    store._atomic_write_table(table, pa.Table.from_pylist(list(rows), schema=PART_SCHEMA))


def _check_meta(directory: Path, meta: dict[str, Any]) -> None:
    file = directory / "meta.json"
    if not file.is_file():
        directory.mkdir(parents=True, exist_ok=True)
        store._atomic_write_json(file, meta)
        return
    previous = json.loads(file.read_text())
    for k in ("model", "model_sha256", "crops", "scope", "chunk_size", "items", "manifest_hash"):
        if previous.get(k) != meta.get(k):
            raise EmbeddingError(
                f"this pipeline's unfinished run was started with a different '{k}'; "
                "refusing to mix layouts (delete its parts folder to restart)"
            )


# --------------------------------------------------------------------- the run


@dataclass
class RunReport:
    pipeline: str
    items: int
    chunks_total: int
    chunks_done_before: int
    chunks_done_now: int = 0
    images_done_now: int = 0
    unreadable_now: int = 0
    seconds: float = 0.0
    workers: int = 1
    peak_worker_mb: float = 0.0
    interrupted: bool = False
    finalized: bool = False
    rows_in_store: int = 0
    already_complete: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "pipeline": self.pipeline,
            "images_to_embed": self.items,
            "chunks_total": self.chunks_total,
            "chunks_done_before_this_run": self.chunks_done_before,
            "chunks_done_this_run": self.chunks_done_now,
            "images_done_this_run": self.images_done_now,
            "unreadable_crops_this_run": self.unreadable_now,
            "seconds": round(self.seconds, 1),
            "images_per_second": round(self.images_done_now / self.seconds, 2)
            if self.seconds
            else None,
            "workers": self.workers,
            "peak_worker_memory_mb": round(self.peak_worker_mb, 1),
            "interrupted": self.interrupted,
            "store_complete": self.finalized or self.already_complete,
            "rows_in_store": self.rows_in_store,
        }


def _quantiles(values: np.ndarray) -> dict[str, float]:
    if len(values) == 0:
        return {}
    q = np.percentile(values, [5, 50, 95])
    return {name: round(float(v), 2) for name, v in zip(("p05", "median", "p95"), q, strict=True)}


def finalize(private_root: Path, model: str, crops: str, meta: dict[str, Any]) -> int:
    """Concatenate all parts into the final store and remove the parts."""
    directory = parts_dir(private_root, model, crops)
    tables, arrays = [], []
    for table_path in sorted(directory.glob("part-*.parquet")):
        tables.append(pq.read_table(table_path))
        arrays.append(np.load(table_path.with_suffix(".npy"), allow_pickle=False))
    table = pa.concat_tables(tables) if tables else PART_SCHEMA.empty_table()
    dim = RECOGNIZERS[model].dim
    vectors = np.concatenate(arrays) if arrays else np.zeros((0, dim), np.float16)
    timing = {
        "ms_read": _quantiles(table.column("ms_read").to_numpy()),
        "ms_embed": _quantiles(table.column("ms_embed").to_numpy()),
    }
    final_meta = {**meta, "dim": dim, "timing_ms_per_image": timing, "dtype": "float16"}
    final_meta.pop("chunk_size", None)
    store.write(store.store_dir(private_root, model, crops), table, vectors, final_meta)
    store.remove_parts(store.store_dir(private_root, model, crops))
    return table.num_rows


def run(
    items: Sequence[Item],
    config: JobConfig,
    *,
    workers: int,
    scope: str,
    model_sha256: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    max_chunks: int | None = None,
    progress: Callable[[RunReport], None] | None = None,
    model_factory: Callable[[JobConfig], Any] | None = None,
) -> RunReport:
    os.umask(0o077)
    pipeline = store.key(config.model, config.crops)
    final_dir = store.store_dir(config.private_root, config.model, config.crops)
    meta = {
        "model": config.model,
        "model_sha256": model_sha256,
        "licence_class": RECOGNIZERS[config.model].licence_class,
        "crops": config.crops,
        "scope": scope,
        "chunk_size": chunk_size,
        "items": len(items),
        "manifest_hash": alignment.manifest_hash(items),
    }
    chunks = alignment.chunk(items, chunk_size)

    if store.is_complete(final_dir) and not (final_dir / store.PARTS_DIR).exists():
        existing = json.loads((final_dir / store.META_FILE).read_text())
        keys = ("model_sha256", "crops", "scope", "manifest_hash")
        same = all(existing.get(k) == meta[k] for k in keys)
        if not same:
            raise EmbeddingError(
                "a finished store exists for this pipeline with different inputs; "
                "delete it to rebuild"
            )
        return RunReport(
            pipeline, len(items), len(chunks), len(chunks), workers=workers,
            already_complete=True, rows_in_store=int(existing.get("rows", 0)),
        )  # fmt: skip

    directory = parts_dir(config.private_root, config.model, config.crops)
    _check_meta(directory, meta)
    done = alignment.completed_chunks(directory)
    todo = [task for task in chunks if task[0] not in done]
    if max_chunks is not None:
        todo = todo[:max_chunks]
    report = RunReport(
        pipeline, len(items), len(chunks), len(done & {c for c, _ in chunks}), workers=workers
    )

    if todo:
        started = time.perf_counter()
        context = mp.get_context("spawn")
        pool = context.Pool(workers, initializer=_init_worker, initargs=(config, model_factory))
        try:
            for chunk_id, rows, vectors, unreadable, peak in pool.imap_unordered(_run_chunk, todo):
                _write_part(directory, chunk_id, rows, vectors)
                report.chunks_done_now += 1
                report.images_done_now += len(rows)
                report.unreadable_now += unreadable
                report.peak_worker_mb = max(report.peak_worker_mb, peak)
                report.seconds = time.perf_counter() - started
                if progress:
                    progress(report)
            pool.close()
        except KeyboardInterrupt:
            report.interrupted = True
            pool.terminate()
        finally:
            pool.join()
        report.seconds = time.perf_counter() - started

    if not report.interrupted and alignment.completed_chunks(directory) >= {c for c, _ in chunks}:
        report.rows_in_store = finalize(config.private_root, config.model, config.crops, meta)
        report.finalized = True
    return report


def status(private_root: Path) -> list[dict[str, Any]]:
    """Per pipeline: finished rows, or unfinished progress. Counts only."""
    out = []
    root = private_root / store.EMBEDDINGS_DIR
    for directory in sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []:
        entry: dict[str, Any] = {"pipeline": directory.name}
        if store.is_complete(directory):
            meta = json.loads((directory / store.META_FILE).read_text())
            entry.update(
                complete=True,
                rows=meta.get("rows"),
                dim=meta.get("dim"),
                scope=meta.get("scope"),
                licence_class=meta.get("licence_class"),
                timing_ms_per_image=meta.get("timing_ms_per_image"),
            )
        parts = directory / store.PARTS_DIR
        if parts.is_dir():
            meta_file = parts / "meta.json"
            meta = json.loads(meta_file.read_text()) if meta_file.is_file() else {}
            total = -(-int(meta.get("items", 0)) // int(meta.get("chunk_size", 1) or 1))
            entry.update(
                complete=False,
                chunks_done=len(alignment.completed_chunks(parts)),
                chunks_total=total,
            )
        out.append(entry)
    return out
