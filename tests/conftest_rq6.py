"""Helpers that drive R0 (``fusion embed``) on a synthetic world - generated data only.

The real step loads ONNX weights and runs a recogniser. Tests cannot (no weights
are installed and none may be downloaded), so these helpers patch exactly two
seams - the weights check and the model loader - and leave every other line of
R0 running: the training union, the pinned-hash reads, the crop reader, the
hashes, the counts and the store write.

The stub model returns the vectors of the world's own shared store, in the order
R0 embeds them, tiled to the recogniser's dimension. Tiling then renormalising
leaves every cosine unchanged, so a study fitted on these stores behaves exactly
as it did on the shared store.
"""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from conftest_quality import PIPELINES, texture

from bharatface.fusion import embed as fe
from bharatface.store import embeddings as store
from bharatface.vision import alignment
from bharatface.vision import embed as vembed


def write_registration_crops(private: Path, world: dict, seed: int = 99) -> int:
    """The synthetic world writes punch crops only; R0 needs the registrations too."""
    rng = np.random.default_rng(seed)
    written = 0
    for r in world["catalog"].to_pylist():
        if r["role"] != "registration":
            continue
        path = alignment.crop_path(private, r["pid"], r["image_id"], "scrfd")
        if path.is_file():
            continue
        import cv2

        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), texture(rng))
        written += 1
    return written


def _stub_model(name: str, vectors: dict[str, np.ndarray], order: list[str]):
    dim = vembed.RECOGNIZERS[name].dim
    state = {"next": 0}

    class Stub:
        batch_size = 16

        def embed(self, crops: np.ndarray) -> np.ndarray:
            k = state["next"]
            ids = order[k : k + len(crops)]
            state["next"] = k + len(crops)
            out = np.zeros((len(crops), dim), np.float32)
            for row, image_id in enumerate(ids):
                v = np.asarray(vectors[image_id], np.float64)
                tiled = np.tile(v, int(np.ceil(dim / len(v))))[:dim]
                out[row] = tiled / np.linalg.norm(tiled)
            return out

    return Stub()


def prepare_r0(
    private: Path,
    world: dict,
    tcfg: dict,
    monkeypatch,
    *,
    require_pins: bool = False,
    write_registrations: bool = True,
) -> None:
    """Patch the weights check and model loader; read everything the stub needs now.

    All reads of the world's shared store happen here, before a test starts
    watching or locking files, so the R0 run itself touches only its inputs.
    """
    if write_registrations:
        write_registration_crops(private, world)
    items, _ = fe.training_union(private, tcfg, require_pins=require_pins)
    order = [
        i.image_id
        for i in items
        if alignment.crop_path(private, i.pid, i.image_id, "scrfd").is_file()
    ]
    shared = {}
    for model, crops in PIPELINES:
        st = store.open_store(store.store_dir(private, model, crops))
        pos = st.positions()
        shared[f"{model}@{crops}"] = {i: np.asarray(st.vectors[k]) for i, k in pos.items()}
    monkeypatch.setattr(fe, "weights_path", lambda root, spec: Path(__file__))
    monkeypatch.setattr(
        fe.vembed,
        "load",
        lambda name, path: _stub_model(name, shared[f"{name}@{tcfg['stores']['crops']}"], order),
    )


def build_train_stores(
    private: Path,
    world: dict,
    tcfg: dict,
    monkeypatch,
    *,
    pipelines=None,
    chunk: int = 64,
    require_pins: bool = False,
    write_registrations: bool = True,
) -> dict:
    """Run R0 on the synthetic world, with the weights check and loader patched."""
    prepare_r0(
        private,
        world,
        tcfg,
        monkeypatch,
        require_pins=require_pins,
        write_registrations=write_registrations,
    )
    return fe.run(
        private,
        tcfg,
        models_root=private,
        pipelines=pipelines,
        chunk=chunk,
        require_pins=require_pins,
    )


def training_config_for(private: Path, base: dict | None = None, *, sha: str = "synthetic") -> dict:
    """A training configuration whose pins are the synthetic world's real hashes.

    Lets a test run R0 and R1 with every pin **on**, which is how the real steps
    run. The RQ3 training evidence is emptied: those counts belong to the real
    corpus, and tests that exercise the count check pass their own.
    """
    import copy
    import json

    import pyarrow.parquet as pq

    from bharatface.protocols import build as protocols
    from bharatface.quality import features as qf
    from bharatface.studies import plan_rq6

    cfg = copy.deepcopy(base or plan_rq6.load_training())
    for entry in cfg["lists"].values():
        for name in ("P1", "P2"):
            table = pq.read_table(fe.list_path(private, entry["directory"], name))
            entry[f"{name.lower()}_sha256"] = protocols.content_hash(table)
    cfg["features"]["sha256"] = json.loads(qf.meta_path(private, "train").read_text())["sha256"]
    cfg["rq3_training_evidence"] = {}
    cfg["sha256"] = sha
    return cfg


# --------------------------------------------------------------------- file-access watching

_WATCHERS: list = []
_HOOK_INSTALLED = False
# Audit events whose first argument is a path: every Python-level open (builtin,
# io, os.open - which Path.read_text/bytes, json, yaml, np.load and np.save all
# use), directory listings, and the write-side file operations.
_PATH_EVENTS = {
    "open",
    "os.listdir",
    "os.scandir",
    "glob.glob",
    "os.mkdir",
    "os.chmod",
    "os.remove",
    "os.rename",
    "os.rmdir",
    "shutil.rmtree",
    "shutil.copyfile",
}


def _audit(event, args):
    if not _WATCHERS or event not in _PATH_EVENTS or not args:
        return
    path = args[0]
    if isinstance(path, str | bytes | os.PathLike):
        _WATCHERS[-1].record(event, path)


class FileWatch:
    """Records every path the code under test opens, lists or writes.

    Two channels, because neither alone sees everything:

    * a ``sys.addaudithook`` hook sees every open made through Python's I/O
      (``open``, ``io.open``, ``os.open``) - JSON, YAML, text, ``np.load``,
      ``np.save``, ``Path.read_bytes`` - plus directory listings and writes;
    * Parquet and OpenCV read and write files in C++, invisible to that hook,
      so their entry points are wrapped: ``pyarrow.parquet.read_table``,
      ``read_metadata``, ``read_schema``, ``ParquetFile``, ``write_table`` and
      ``cv2.imread``, ``cv2.imwrite``.

    A hook is recorded even when the open then fails, so an attempt on a
    mode-000 file is caught whether or not the code swallows the error.
    """

    def __init__(self, monkeypatch):
        self.monkeypatch = monkeypatch
        self.events: list[tuple[str, str]] = []

    def record(self, kind, path) -> None:
        self.events.append((kind, os.path.abspath(os.fsdecode(path))))

    def _wrap(self, module, name: str, position: int = 0) -> None:
        original = getattr(module, name)
        watch = self

        def wrapped(*args, **kwargs):
            if len(args) > position and isinstance(args[position], str | os.PathLike):
                watch.record(f"{module.__name__}.{name}", args[position])
            return original(*args, **kwargs)

        self.monkeypatch.setattr(module, name, wrapped)

    def __enter__(self):
        global _HOOK_INSTALLED
        import cv2
        import pyarrow.parquet as pq

        if not _HOOK_INSTALLED:
            sys.addaudithook(_audit)
            _HOOK_INSTALLED = True
        for name in ("read_table", "read_metadata", "read_schema", "ParquetFile"):
            self._wrap(pq, name)
        self._wrap(pq, "write_table", position=1)
        self._wrap(cv2, "imread")
        self._wrap(cv2, "imwrite")
        _WATCHERS.append(self)
        return self

    def __exit__(self, *exc):
        _WATCHERS.remove(self)
        return False

    def paths(self) -> set[str]:
        return {p for _, p in self.events}

    def under(self, root: Path) -> set[str]:
        base = str(Path(root).resolve())
        return {p for p in self.paths() if p == base or p.startswith(base + os.sep)}

    def channels(self) -> set[str]:
        return {k for k, _ in self.events}


def allowed(path: str, files: set[Path], dirs: set[Path]) -> bool:
    """A path is allowed if it is one of ``files``, inside one of ``dirs``, or an
    ancestor of either (the code must be able to walk down to its inputs)."""
    p = Path(path)
    if p in files or any(p == d or d in p.parents for d in dirs):
        return True
    return any(p in f.parents for f in files) or any(p in d.parents for d in dirs)


@contextmanager
def lock_down(root: Path, files: set[Path], dirs: set[Path]):
    """``chmod 000`` everything under ``root`` that is not an allowed input or output.

    Allowed files and directories, and the directories leading to them, keep
    their modes; every other file and directory becomes unreadable, so a read
    of it fails loudly instead of succeeding quietly. Modes are restored after.
    Running as root would make mode 000 meaningless, so it is refused there.
    """
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        raise RuntimeError("mode-000 isolation cannot be tested as root")
    root = Path(root).resolve()
    locked: list[tuple[Path, int]] = []
    for dirpath, dirnames, filenames in os.walk(root, topdown=True):
        here = Path(dirpath)
        for name in filenames:
            p = here / name
            if p.is_symlink():
                raise RuntimeError(f"unexpected symlink in the test world: {p}")
            if not allowed(str(p), files, dirs):
                locked.append((p, p.stat().st_mode))
        keep = []
        for name in dirnames:
            p = here / name
            if allowed(str(p), files, dirs):
                keep.append(name)
            else:
                locked.append((p, p.stat().st_mode))  # locked whole; not descended
        dirnames[:] = keep
    for p, _ in locked:
        os.chmod(p, 0)
    try:
        yield [p for p, _ in locked]
    finally:
        for p, mode in locked:
            os.chmod(p, mode & 0o7777)
