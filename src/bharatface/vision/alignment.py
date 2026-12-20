"""The alignment job: detect and align every eligible image exactly once.

Owner decision Q-A splits the work into two stages:

``3a``  the research set (``research_set.parquet``): every registration plus up
        to 24 punches per identity — what experiments run on.
``3b``  every other usable catalogue image — enrolment history (phase 12) and
        sensitivity checks; resumable across sessions.

**Design for a laptop that may be closed mid-run.** The stage's image list is
sorted and cut into fixed chunks. A worker process handles one chunk at a time:
it writes the chunk's crops, then the main process writes the chunk's result
table, ``part-NNNNN.parquet``, atomically. A part file therefore exists only if
its whole chunk finished. Restarting the job skips every chunk that has a part
file and redoes any chunk that was interrupted — its crops are simply
overwritten, so redoing is harmless. ``meta.json`` freezes the chunking; a rerun
with a different chunk size or a changed image list is refused rather than
mixing two incompatible layouts.

**Resources.** At most ``max_workers`` processes (owner budget: 3), each running
its models with one thread, inside the lab container's 4 GB limit. Each worker
reports its peak memory, so the budget is measured rather than assumed.

**Privacy.** Workers print nothing per image. The only output is counts.
A failure is recorded as its exception *type*: an exception message can contain
a path.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..errors import BharatFaceError
from .align import align, box_iou, geometry, landmark_nme, residual
from .detect import Detector, Face, detect_with_retry, select_primary

ALIGNMENT_DIR = "alignment"
CROPS_DIR = "crops"
DETECTIONS_FILE = "detections.parquet"
STAGES = ("3a", "3b")
DEFAULT_CHUNK_SIZE = 200
PNG_COMPRESSION = 3  # lossless; level 3 is ~2x faster than 9 for ~10 % more bytes

ROW_SCHEMA = pa.schema(
    [
        ("image_id", pa.string()),
        ("pid", pa.string()),
        ("role", pa.string()),
        ("stage", pa.string()),
        ("status", pa.string()),  # ok | no_face | unreadable | error
        ("error_type", pa.string()),
        ("width", pa.int32()),
        ("height", pa.int32()),
        # primary detector (SCRFD): defines the crop
        ("scrfd_found", pa.bool_()),
        ("scrfd_padded", pa.bool_()),
        ("scrfd_n_faces", pa.int16()),
        ("scrfd_score", pa.float32()),
        ("scrfd_box", pa.list_(pa.float32(), 4)),
        ("scrfd_landmarks", pa.list_(pa.float32(), 10)),
        ("iod_px", pa.float32()),
        ("roll_deg", pa.float32()),
        ("yaw_proxy", pa.float32()),
        ("face_frac", pa.float32()),
        ("align_residual", pa.float32()),
        ("second_area_ratio", pa.float32()),
        ("second_score", pa.float32()),
        # comparison detector (YuNet)
        ("yunet_run", pa.bool_()),
        ("yunet_found", pa.bool_()),
        ("yunet_padded", pa.bool_()),
        ("yunet_n_faces", pa.int16()),
        ("yunet_score", pa.float32()),
        ("yunet_landmarks", pa.list_(pa.float32(), 10)),
        ("detectors_iou", pa.float32()),
        ("detectors_nme", pa.float32()),
        # what was written
        ("crop_scrfd", pa.bool_()),
        ("crop_yunet", pa.bool_()),
        # cost
        ("ms_read", pa.float32()),
        ("ms_scrfd", pa.float32()),
        ("ms_yunet", pa.float32()),
        ("ms_total", pa.float32()),
    ]
)


class AlignmentError(BharatFaceError):
    pass


# --------------------------------------------------------------------- paths


def crop_path(private_root: Path, pid: str, image_id: str, detector: str) -> Path:
    """``crops/<pid>/<image_id>_<detector>.png`` — per identity, so ``forget`` works."""
    return private_root / CROPS_DIR / pid / f"{image_id}_{detector}.png"


def stage_dir(private_root: Path, stage: str) -> Path:
    if stage not in STAGES:
        raise AlignmentError(f"unknown stage '{stage}'")
    return private_root / ALIGNMENT_DIR / stage


# --------------------------------------------------------------------- what to process


@dataclass(frozen=True)
class Item:
    image_id: str
    pid: str
    role: str
    rel_path: str


def stage_items(catalog: pa.Table, research: pa.Table, stage: str) -> list[Item]:
    """The images of one stage, sorted by image id (the order that fixes chunks)."""
    research_ids = set(research.column("image_id").to_pylist())
    items = []
    for row in catalog.to_pylist():
        if not row["usable"]:
            continue
        in_research = row["image_id"] in research_ids
        if (stage == "3a") != in_research:
            continue
        items.append(Item(row["image_id"], row["pid"], row["role"], row["rel_path"]))
    items.sort(key=lambda item: item.image_id)
    return items


def manifest_hash(items: Sequence[Item]) -> str:
    digest = hashlib.sha256()
    for item in items:
        digest.update(item.image_id.encode())
        digest.update(b"\n")
    return digest.hexdigest()[:16]


def chunk(items: Sequence[Item], size: int) -> list[tuple[int, list[Item]]]:
    if size < 1:
        raise ValueError("chunk size must be positive")
    return [(i // size, list(items[i : i + size])) for i in range(0, len(items), size)]


def part_path(directory: Path, chunk_id: int) -> Path:
    return directory / f"part-{chunk_id:05d}.parquet"


def completed_chunks(directory: Path) -> set[int]:
    done = set()
    for path in directory.glob("part-*.parquet"):
        try:
            done.add(int(path.stem.split("-")[1]))
        except (IndexError, ValueError):
            continue
    return done


def check_meta(directory: Path, meta: dict[str, Any]) -> None:
    """Freeze the chunk layout on first run; refuse a different one later."""
    file = directory / "meta.json"
    if not file.is_file():
        directory.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps(meta, indent=2, sort_keys=True))
        return
    previous = json.loads(file.read_text())
    for key in ("chunk_size", "items", "manifest_hash", "scrfd_sha256", "yunet"):
        if previous.get(key) != meta.get(key):
            raise AlignmentError(
                f"stage was started with a different '{key}'; refusing to mix layouts "
                "(delete the stage folder to restart it from scratch)"
            )


# --------------------------------------------------------------------- one image


def _as_list(points: np.ndarray) -> list[float]:
    return [float(v) for v in np.asarray(points, dtype=np.float32).reshape(-1)]


def _peak_rss_mb() -> float:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024
    except OSError:
        pass
    return 0.0


def _write_png(path: Path, crop: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.png")
    if not cv2.imwrite(os.fspath(tmp), crop, [cv2.IMWRITE_PNG_COMPRESSION, PNG_COMPRESSION]):
        raise OSError("crop could not be written")
    tmp.replace(path)


def empty_row(item: Item, stage: str) -> dict[str, Any]:
    row: dict[str, Any] = {name: None for name in ROW_SCHEMA.names}
    row.update(
        image_id=item.image_id,
        pid=item.pid,
        role=item.role,
        stage=stage,
        scrfd_found=False,
        scrfd_padded=False,
        yunet_run=False,
        yunet_found=False,
        yunet_padded=False,
        crop_scrfd=False,
        crop_yunet=False,
    )
    return row


def process_image(
    item: Item,
    image: np.ndarray | None,
    stage: str,
    primary: Detector,
    secondary: Detector | None,
    private_root: Path,
    write_secondary_crop: bool,
    ms_read: float = 0.0,
) -> dict[str, Any]:
    """Detect, choose the probe face, align and write crops for one image."""
    started = time.perf_counter()
    row = empty_row(item, stage)
    row["ms_read"] = ms_read
    if image is None or image.size == 0:
        row["status"] = "unreadable"
        return row
    height, width = image.shape[:2]
    row["width"], row["height"] = width, height

    t0 = time.perf_counter()
    faces, padded = detect_with_retry(primary, image)
    row["ms_scrfd"] = (time.perf_counter() - t0) * 1000
    row["scrfd_padded"] = padded and bool(faces)
    row["scrfd_n_faces"] = len(faces)
    best: Face | None = None
    if faces:
        best = faces[select_primary(faces)]
        row["scrfd_found"] = True
        row["scrfd_score"] = best.score
        row["scrfd_box"] = list(best.box)
        row["scrfd_landmarks"] = _as_list(best.landmarks)
        row.update(geometry(best.landmarks))
        row["face_frac"] = best.area / float(width * height)
        row["align_residual"] = residual(best.landmarks)
        others = sorted((f for f in faces if f is not best), key=lambda f: f.area, reverse=True)
        if others and best.area > 0:
            row["second_area_ratio"] = others[0].area / best.area
            row["second_score"] = others[0].score
        _write_png(
            crop_path(private_root, item.pid, item.image_id, "scrfd"), align(image, best.landmarks)
        )
        row["crop_scrfd"] = True
        row["status"] = "ok"
    else:
        row["status"] = "no_face"

    if secondary is not None:
        row["yunet_run"] = True
        t1 = time.perf_counter()
        other_faces, other_padded = detect_with_retry(secondary, image)
        row["ms_yunet"] = (time.perf_counter() - t1) * 1000
        row["yunet_n_faces"] = len(other_faces)
        if other_faces:
            other = other_faces[select_primary(other_faces)]
            row["yunet_found"] = True
            row["yunet_padded"] = other_padded
            row["yunet_score"] = other.score
            row["yunet_landmarks"] = _as_list(other.landmarks)
            if best is not None:
                row["detectors_iou"] = box_iou(best.box, other.box)
                row["detectors_nme"] = landmark_nme(best.landmarks, other.landmarks)
            if write_secondary_crop:
                _write_png(
                    crop_path(private_root, item.pid, item.image_id, "yunet"),
                    align(image, other.landmarks),
                )
                row["crop_yunet"] = True

    row["ms_total"] = ms_read + (time.perf_counter() - started) * 1000
    return row


# --------------------------------------------------------------------- worker processes

_WORKER: dict[str, Any] = {}


@dataclass(frozen=True)
class JobConfig:
    stage: str
    dataset_root: Path
    private_root: Path
    scrfd_path: Path
    yunet_path: Path | None
    write_yunet_crops: bool


def _init_worker(config: JobConfig, factory: Callable[[JobConfig], tuple] | None) -> None:
    os.umask(0o077)  # crops are biometric data: owner-only (600 files, 700 folders)
    cv2.setNumThreads(1)
    # OpenCV 5 prints a backend notice for every YuNet instance; errors still show.
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
    if factory is not None:  # tests inject fake detectors
        primary, secondary = factory(config)
    else:
        from .detect import Scrfd, YuNet

        primary = Scrfd(config.scrfd_path)
        secondary = YuNet(config.yunet_path) if config.yunet_path else None
    _WORKER.update(config=config, primary=primary, secondary=secondary)


def _run_chunk(task: tuple[int, list[Item]]) -> tuple[int, list[dict[str, Any]], float]:
    chunk_id, items = task
    config: JobConfig = _WORKER["config"]
    rows = []
    for item in items:
        t0 = time.perf_counter()
        try:
            image = cv2.imread(os.fspath(config.dataset_root / item.rel_path), cv2.IMREAD_COLOR)
            ms_read = (time.perf_counter() - t0) * 1000
            row = process_image(
                item,
                image,
                config.stage,
                _WORKER["primary"],
                _WORKER["secondary"],
                config.private_root,
                config.write_yunet_crops,
                ms_read,
            )
        except Exception as exc:  # noqa: BLE001 - one bad image must not stop the run
            row = empty_row(item, config.stage)
            row["status"] = "error"
            row["error_type"] = type(exc).__name__
        rows.append(row)
    return chunk_id, rows, _peak_rss_mb()


def write_part(directory: Path, chunk_id: int, rows: Sequence[dict[str, Any]]) -> None:
    table = pa.Table.from_pylist(list(rows), schema=ROW_SCHEMA)
    target = part_path(directory, chunk_id)
    tmp = target.with_suffix(".tmp")
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(target)
    target.chmod(0o600)


# --------------------------------------------------------------------- the run


@dataclass
class RunReport:
    stage: str
    images_in_stage: int
    chunks_total: int
    chunks_done_before: int
    chunks_done_now: int = 0
    images_done_now: int = 0
    seconds: float = 0.0
    status_counts: dict[str, int] = field(default_factory=dict)
    peak_worker_mb: float = 0.0
    workers: int = 0
    interrupted: bool = False

    @property
    def complete(self) -> bool:
        return self.chunks_done_before + self.chunks_done_now >= self.chunks_total

    def as_dict(self) -> dict[str, Any]:
        rate = self.images_done_now / self.seconds if self.seconds else 0.0
        return {
            "stage": self.stage,
            "images_in_stage": self.images_in_stage,
            "chunks_total": self.chunks_total,
            "chunks_done_before_this_run": self.chunks_done_before,
            "chunks_done_this_run": self.chunks_done_now,
            "images_done_this_run": self.images_done_now,
            "stage_complete": self.complete,
            "seconds": round(self.seconds, 1),
            "images_per_second": round(rate, 2),
            "status_this_run": dict(sorted(self.status_counts.items())),
            "workers": self.workers,
            "peak_worker_memory_mb": round(self.peak_worker_mb, 1),
            "interrupted": self.interrupted,
        }


def run(
    items: Sequence[Item],
    config: JobConfig,
    *,
    workers: int,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    max_chunks: int | None = None,
    meta_extra: dict[str, Any] | None = None,
    progress: Callable[[RunReport], None] | None = None,
    detector_factory: Callable[[JobConfig], tuple] | None = None,
) -> RunReport:
    """Process every not-yet-finished chunk of a stage."""
    os.umask(0o077)
    directory = stage_dir(config.private_root, config.stage)
    meta = {
        "stage": config.stage,
        "chunk_size": chunk_size,
        "items": len(items),
        "manifest_hash": manifest_hash(items),
        **(meta_extra or {}),
    }
    check_meta(directory, meta)

    chunks = chunk(items, chunk_size)
    done = completed_chunks(directory)
    todo = [task for task in chunks if task[0] not in done]
    if max_chunks is not None:
        todo = todo[:max_chunks]
    report = RunReport(
        stage=config.stage,
        images_in_stage=len(items),
        chunks_total=len(chunks),
        chunks_done_before=len(done & {cid for cid, _ in chunks}),
        workers=workers,
    )
    if not todo:
        return report

    started = time.perf_counter()
    # "spawn", not "fork": the main process has already read Parquet files, and
    # pyarrow keeps thread pools alive. Forking a multi-threaded process can
    # deadlock the child, which in an unattended multi-hour run means a silent
    # hang. Spawned workers start clean and load their models once.
    context = mp.get_context("spawn")
    pool = context.Pool(workers, initializer=_init_worker, initargs=(config, detector_factory))
    try:
        for chunk_id, rows, peak in pool.imap_unordered(_run_chunk, todo):
            write_part(directory, chunk_id, rows)
            report.chunks_done_now += 1
            report.images_done_now += len(rows)
            report.peak_worker_mb = max(report.peak_worker_mb, peak)
            for row in rows:
                report.status_counts[row["status"]] = report.status_counts.get(row["status"], 0) + 1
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
    return report


# --------------------------------------------------------------------- reading results


def read_parts(private_root: Path, stages: Iterable[str] = STAGES) -> pa.Table:
    tables = []
    for stage in stages:
        directory = stage_dir(private_root, stage)
        for path in sorted(directory.glob("part-*.parquet")):
            tables.append(pq.read_table(path))
    if not tables:
        return ROW_SCHEMA.empty_table()
    return pa.concat_tables(tables)


def merge(private_root: Path) -> int:
    """Write ``detections.parquet`` from every finished part of every stage."""
    table = read_parts(private_root)
    target = private_root / DETECTIONS_FILE
    tmp = target.with_suffix(".tmp")
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(target)
    target.chmod(0o600)
    return table.num_rows
