"""R0: the training-only embedding stores for RQ6 (A110).

The shared phase-4 stores hold every split in one array addressed through one
all-split index, so a training row cannot be found without reading that index.
This step builds a store per pipeline that holds **training rows only**:

* the images are the union of the three training lists' P1 rows (image id, pid
  and role), in ascending image-id order, one row per image; a conflicting pid
  or role refuses the build;
* each image's SCRFD crop is read once by explicit path, hashed, then decoded
  from the same bytes, so the recorded crop hash covers exactly the bytes
  embedded; an image without a crop is counted, never embedded;
* the weights are checked against the hash pinned in the training configuration.

Nothing else is read: no shared store or index, detection record, catalogue,
research set, split table, list ``meta.json``, plan file, or any validation or
test file. The store's ``meta.json`` records aggregates only - hashes, versions,
settings and counts by role and reason, never an image or a per-image row.
"""

from __future__ import annotations

import hashlib
import os
import platform
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..errors import BharatFaceError
from ..protocols import build as protocols
from ..store import embeddings as store
from ..vision import alignment
from ..vision import embed as vembed
from ..vision import embedding as vembedding

STORE_VERSION = "rq6-train-store/v1"
UNIT = b"\x1f"  # separates the fields of one manifest line
ROLE_OF_SIDE = {"probe": "punch", "reference": "registration"}
DEFAULT_CHUNK = vembedding.DEFAULT_CHUNK_SIZE
# Every module on R0's read-and-embed path, hashed into the store so a changed
# path - including which crop file is read and how lists are hashed - is visible.
CODE_MODULES = (
    "bharatface.fusion.embed",
    "bharatface.vision.embed",
    "bharatface.vision.embedding",
    "bharatface.vision.alignment",
    "bharatface.store.embeddings",
    "bharatface.protocols.build",
)
CPUINFO = Path("/proc/cpuinfo")


class EmbedError(BharatFaceError):
    pass


@dataclass(frozen=True)
class Item:
    image_id: str
    pid: str
    role: str


def list_path(private_root: Path, directory: str, table: str) -> Path:
    return private_root / protocols.PROTOCOLS_DIR / directory / f"{table}.parquet"


def read_pinned(
    private_root: Path, directory: str, table: str, pinned: str, *, require_pins: bool = True
) -> pa.Table:
    """One training protocol table, refused unless its content hash is the pinned one."""
    path = list_path(private_root, directory, table)
    if not path.is_file():
        raise EmbedError(f"no {table} table for the training list '{directory}'")
    out = pq.read_table(path)
    digest = protocols.content_hash(out)
    if require_pins and digest != pinned:
        raise EmbedError(
            f"the {table} table of '{directory}' does not match its pinned content hash "
            "(rebuilt, erased or edited since the training lists were frozen)"
        )
    return out


def training_union(
    private_root: Path,
    cfg: dict[str, Any],
    *,
    require_pins: bool = True,
    tables: dict[str, pa.Table] | None = None,
) -> tuple[list[Item], dict[str, Any]]:
    """The union of the three training lists' P1 rows, ascending by image id.

    ``tables`` may supply P1 tables the caller has already read and checked
    against their pins, so a list is never read twice.
    """
    rows: dict[str, tuple[str, str]] = {}
    seen: dict[str, int] = {}
    for name, entry in cfg["lists"].items():
        table = (tables or {}).get(name)
        if table is None:
            table = read_pinned(
                private_root,
                entry["directory"],
                "P1",
                entry["p1_sha256"],
                require_pins=require_pins,
            )
        for r in table.select(["image_id", "pid", "side"]).to_pylist():
            role = ROLE_OF_SIDE.get(r["side"])
            if role is None:
                raise EmbedError(f"unknown P1 side '{r['side']}' in list '{name}'")
            value = (r["pid"], role)
            previous = rows.get(r["image_id"])
            if previous is not None and previous != value:
                raise EmbedError(
                    "the training lists disagree about an image's person or role; "
                    "rebuild the lists before embedding"
                )
            rows[r["image_id"]] = value
            seen[r["image_id"]] = seen.get(r["image_id"], 0) + 1
    items = [Item(i, *rows[i]) for i in sorted(rows)]
    requested: dict[str, int] = {}
    for item in items:
        requested[item.role] = requested.get(item.role, 0) + 1
    facts = {
        "lists": sorted(cfg["lists"]),
        "requested": requested,
        "duplicates_merged": sum(n - 1 for n in seen.values()),
        "conflicts": 0,
    }
    return items, facts


def manifest_sha256(items: Sequence[Item]) -> str:
    """SHA-256 over ``image_id 0x1F role 0x0A`` per item, in the given order."""
    digest = hashlib.sha256()
    for item in items:
        digest.update(item.image_id.encode())
        digest.update(UNIT)
        digest.update(item.role.encode())
        digest.update(b"\n")
    return digest.hexdigest()


def crops_sha256(pairs: Sequence[tuple[str, str]]) -> str:
    """SHA-256 over ``image_id 0x1F hex(sha256(crop bytes)) 0x0A``, in the given order."""
    digest = hashlib.sha256()
    for image_id, crop_digest in pairs:
        digest.update(image_id.encode())
        digest.update(UNIT)
        digest.update(crop_digest.encode())
        digest.update(b"\n")
    return digest.hexdigest()


def read_crop(path: Path) -> tuple[bytes, Any] | None:
    """The crop's exact bytes and the image decoded from those same bytes."""
    import cv2

    try:
        data = path.read_bytes()
    except OSError:
        return None
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    return data, image


def cpu_record(cpuinfo: Path = CPUINFO) -> dict[str, Any]:
    """CPU model and a hash of its feature flags (kernels can differ by flag set)."""
    out: dict[str, Any] = {
        "logical_cpus": os.cpu_count(),
        "processor": platform.processor() or None,
        "model": None,
        "flags_sha256": None,
    }
    try:
        text = cpuinfo.read_text()
    except OSError:
        return out
    for line in text.splitlines():
        key, _, value = line.partition(":")
        key = key.strip()
        if key == "model name" and out["model"] is None:
            out["model"] = value.strip()
        elif key == "flags" and out["flags_sha256"] is None:
            flags = " ".join(sorted(value.split()))
            out["flags_sha256"] = hashlib.sha256(flags.encode()).hexdigest()
    return out


def implementation_record() -> dict[str, Any]:
    import cv2
    import onnxruntime as ort

    files = {}
    for name in CODE_MODULES:
        path = Path(sys.modules[name].__file__)
        files[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "files": files,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pyarrow": pa.__version__,
        "onnxruntime": ort.__version__,
        "opencv": cv2.__version__,
        "opencv_build_sha256": hashlib.sha256(cv2.getBuildInformation().encode()).hexdigest(),
        "providers": sorted(ort.get_available_providers()),
        "machine": platform.machine(),
        "cpu": cpu_record(),
    }


def thread_settings(model: Any) -> dict[str, Any]:
    """The thread counts the loaded model actually runs with (read, not assumed)."""
    session = getattr(model, "session", None)
    if session is not None and hasattr(session, "get_session_options"):
        options = session.get_session_options()
        return {
            "onnxruntime_intra_op": int(options.intra_op_num_threads),
            "onnxruntime_inter_op": int(options.inter_op_num_threads),
        }
    import cv2

    return {"opencv_threads": int(cv2.getNumThreads())}


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def weights_path(models_root: Path, spec: dict[str, Any]) -> Path:
    """The pinned weights file, refused unless its SHA-256 is the configured one."""
    path = models_root / spec["weights_file"]
    if not path.is_file():
        raise EmbedError(f"the model weights '{spec['weights_file']}' are not installed")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != spec["weights_sha256"]:
        raise EmbedError(
            f"the model weights '{spec['weights_file']}' do not match their pinned SHA-256"
        )
    return path


def build(
    private_root: Path,
    cfg: dict[str, Any],
    pipeline: str,
    *,
    models_root: Path,
    items: Sequence[Item] | None = None,
    union_facts: dict[str, Any] | None = None,
    require_pins: bool = True,
    chunk: int = DEFAULT_CHUNK,
    reader: Callable[[Path], tuple[bytes, Any] | None] = read_crop,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Build one pipeline's training-only store. Returns its metadata."""
    spec = cfg["stores"][pipeline]
    crops_source = cfg["stores"]["crops"]
    if items is None:
        items, union_facts = training_union(private_root, cfg, require_pins=require_pins)
    directory = private_root / store.EMBEDDINGS_DIR / spec["directory"]
    if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        raise EmbedError(
            f"a training store already exists at '{spec['directory']}' (complete or partial); "
            "remove it deliberately to rebuild it (every RQ6 model fitted on it must be refitted)"
        )
    model_path = weights_path(models_root, spec)
    model = vembed.load(spec["model"], model_path)
    dim = vembed.RECOGNIZERS[spec["model"]].dim

    rows: list[dict[str, str]] = []
    crop_digests: list[tuple[str, str]] = []
    vectors = np.zeros((0, dim), np.float16)
    blocks: list[np.ndarray] = []
    skipped: dict[str, dict[str, int]] = {}
    embedded: dict[str, int] = {}
    ms: list[float] = []

    def skip(reason: str, item: Item) -> None:
        by_role = skipped.setdefault(reason, {})
        by_role[item.role] = by_role.get(item.role, 0) + 1

    pending: list[tuple[Item, Any]] = []

    def flush() -> None:
        if not pending:
            return
        started = time.perf_counter()
        batch = model.embed(np.stack([image for _, image in pending]))
        ms.append((time.perf_counter() - started) * 1000 / len(pending))
        blocks.append(np.asarray(batch, np.float32).astype(np.float16))
        for item, _ in pending:
            rows.append({"image_id": item.image_id, "pid": item.pid, "role": item.role})
            embedded[item.role] = embedded.get(item.role, 0) + 1
        pending.clear()

    for item in items:
        path = alignment.crop_path(private_root, item.pid, item.image_id, crops_source)
        read = reader(path)
        if read is None:
            skip("no_crop", item)
            continue
        data, image = read
        if image is None:
            skip("unreadable", item)
            continue
        image = np.asarray(image)
        if image.shape != (vembed.CROP, vembed.CROP, 3) or image.dtype != np.uint8:
            skip("invalid_shape", item)
            continue
        crop_digests.append((item.image_id, hashlib.sha256(data).hexdigest()))
        pending.append((item, image))
        if len(pending) >= chunk:
            flush()
            if progress:
                progress(f"{pipeline}: {len(rows)} of {len(items)} embedded")
    flush()
    if not rows:
        raise EmbedError(f"no crop could be embedded for '{pipeline}'")
    vectors = np.concatenate(blocks) if blocks else vectors
    if vectors.shape[1] != dim:
        raise EmbedError(f"the model returned {vectors.shape[1]} dimensions, expected {dim}")
    index = pa.Table.from_pylist(rows, schema=store.INDEX_SCHEMA)

    meta: dict[str, Any] = {
        "version": STORE_VERSION,
        "training_config_sha256": cfg["sha256"],
        "split": cfg["train_split"],
        "pipeline": pipeline,
        "model": spec["model"],
        "model_file": spec["weights_file"],
        "model_sha256": spec["weights_sha256"],
        "licence_class": vembed.RECOGNIZERS[spec["model"]].licence_class,
        "crops": crops_source,
        "dim": dim,
        "source_lists": {name: entry["p1_sha256"] for name, entry in sorted(cfg["lists"].items())},
        "implementation": implementation_record(),
        "runtime": {
            "threads": thread_settings(model),
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
            "chunk_size": chunk,
            "batch_size": getattr(model, "batch_size", 1),
        },
        "ordering": "image_id ascending; one row per image",
        "manifest_sha256": manifest_sha256(items),
        "embedded_manifest_sha256": manifest_sha256(
            [Item(r["image_id"], r["pid"], r["role"]) for r in rows]
        ),
        "crops_sha256": crops_sha256(crop_digests),
        "crops_hashed": len(crop_digests),
        "counts": {
            **(union_facts or {}),
            "embedded": embedded,
            "skipped": skipped,
        },
        "timing": {"ms_per_image_median": round(float(np.median(ms)), 3) if ms else None},
        "created": datetime.now(tz=UTC).isoformat(timespec="seconds"),
    }
    # The store's own write order (vectors, index, then meta.json as the
    # completion marker), with the metadata written once, last, already holding
    # the file hashes: an interrupted build leaves no "complete" store.
    directory.mkdir(parents=True, exist_ok=True)
    os.chmod(directory, 0o700)
    store._atomic_save_array(directory / store.VECTORS_FILE, np.asarray(vectors, np.float16))
    store._atomic_write_table(directory / store.INDEX_FILE, index.select(store.INDEX_SCHEMA.names))
    meta["rows"] = index.num_rows
    meta["index_sha256"] = file_sha256(directory / store.INDEX_FILE)
    meta["vectors_sha256"] = file_sha256(directory / store.VECTORS_FILE)
    store._atomic_write_json(directory / store.META_FILE, meta)
    written = store.open_store(directory)  # the store module's own consistency check
    if progress:
        progress(f"{pipeline}: done, {index.num_rows} rows")
    return written.meta


def run(
    private_root: Path,
    cfg: dict[str, Any],
    *,
    models_root: Path,
    pipelines: Sequence[str] | None = None,
    chunk: int = DEFAULT_CHUNK,
    reader: Callable[[Path], tuple[bytes, Any] | None] = read_crop,
    require_pins: bool = True,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Build every pipeline's training-only store from one shared image union."""
    pipelines = list(pipelines or cfg["pipelines"])
    items, facts = training_union(private_root, cfg, require_pins=require_pins)
    out: dict[str, Any] = {}
    for pipeline in pipelines:
        meta = build(
            private_root,
            cfg,
            pipeline,
            models_root=models_root,
            items=items,
            union_facts=facts,
            chunk=chunk,
            reader=reader,
            progress=progress,
        )
        out[pipeline] = {
            "directory": cfg["stores"][pipeline]["directory"],
            "rows": meta["rows"],
            # W-1: both file hashes, as the completed store recorded them (hashed from
            # the final files after their atomic writes), so R1 can bind the index too
            "index_sha256": meta["index_sha256"],
            "vectors_sha256": meta["vectors_sha256"],
            "counts": meta["counts"],
        }
    return {
        "training_config_sha256": cfg["sha256"],
        "split": cfg["train_split"],
        "requested": facts["requested"],
        "manifest_sha256": manifest_sha256(items),
        "stores": out,
    }
