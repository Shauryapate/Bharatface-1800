"""Host-side expectations for R0, derived without R0's own code.

Used by ``r0_mounts.py`` (before R0) and ``r0_gate.py`` (after R0). Nothing here
imports ``bharatface.fusion.embed``: the union, the manifests, the crop-byte hash
and the crop paths are re-implemented, so a fault in R0 shows up as a difference.

Shared with R0 on purpose, and so not independent: ``content_hash`` (the function
the frozen P1 pins were made with), ``yaml`` and ``pyarrow``. Duplicated as
literals, so a drift fails the check (the safe direction): the side-to-role map,
the crop-file layout, the recogniser dimensions, the store version and the list
of hashed code modules.

Messages never name a person, an image or a path.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
from pathlib import Path

import pyarrow.parquet as pq
import yaml

from bharatface.protocols.build import content_hash

CONFIG_VERSION = "rq6-train/v1"
STORE_VERSION = "rq6-train-store/v1"
ORDERING = "image_id ascending; one row per image"
ROLES = {"probe": "punch", "reference": "registration"}
DIMS = {"sface": 128, "arcface_r50": 512}
REGISTRY = {"sface": "sface_2021dec", "arcface_r50": "arcface_r50"}
MODULES = frozenset(
    {
        "bharatface.fusion.embed",
        "bharatface.vision.embed",
        "bharatface.vision.embedding",
        "bharatface.vision.alignment",
        "bharatface.store.embeddings",
        "bharatface.protocols.build",
    }
)
STORE_FILES = ("index.parquet", "meta.json", "vectors.npy")
UNIT = b"\x1f"
READ, SEARCH = 4, 1
ACL_XATTRS = {"system.posix_acl_access", "system.posix_acl_default"}


class Refused(SystemExit):
    """A check failed; the message is safe to print."""


def refuse(message: str):
    raise Refused(f"STOP: {message}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


MANIFEST_LINE = re.compile(r"([0-9a-f]{64})  ([^\\\n]+)")
SHA256_HEX = re.compile(r"[0-9a-f]{64}")


def approved_code(manifest: Path, anchor: str) -> dict[str, str]:
    """A119: {repository-relative path: SHA-256} from the code manifest, refused
    unless the manifest's own SHA-256 equals the owner's anchor and every line is
    exactly ``sha256sum`` text format."""
    manifest = Path(manifest)
    if manifest.is_symlink() or not manifest.is_file():
        refuse("the code manifest is missing or a symlink")
    data = manifest.read_bytes()
    if not SHA256_HEX.fullmatch(anchor or "") or hashlib.sha256(data).hexdigest() != anchor:
        refuse("the code manifest does not match its approved hash")
    out: dict[str, str] = {}
    for line in data.decode("ascii", errors="replace").splitlines():
        m = MANIFEST_LINE.fullmatch(line)
        if not m or m.group(2) in out:
            refuse("the code manifest is malformed")
        out[m.group(2)] = m.group(1)
    return out


def module_path(module: str) -> str:
    """The manifest path of a code module: ``src/<package path>.py``."""
    return "src/" + "/".join(module.split(".")) + ".py"


def load_config(path: Path, expected_sha: str) -> dict:
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha:
        refuse("the training configuration differs from the expected hash")
    cfg = yaml.safe_load(data)
    if cfg.get("version") != CONFIG_VERSION or cfg.get("train_split") != "train":
        refuse("the training configuration has another version or split")
    return cfg


def union(root: Path, cfg: dict) -> tuple[list[tuple[str, str, str]], int]:
    """(image_id, pid, role) ascending by image id, and the duplicates merged."""
    rows: dict[str, tuple[str, str]] = {}
    seen = 0
    for name, entry in cfg["lists"].items():
        path = Path(root) / "protocols" / entry["directory"] / "P1.parquet"
        if path.is_symlink() or not path.is_file():
            refuse(f"the P1 table of '{name}' is missing or a symlink")
        table = pq.read_table(path)
        if content_hash(table) != entry["p1_sha256"]:
            refuse(f"the P1 table of '{name}' differs from its pin")
        for r in table.select(["image_id", "pid", "side"]).to_pylist():
            if r["side"] not in ROLES:
                refuse(f"an unknown P1 side in '{name}'")
            value = (r["pid"], ROLES[r["side"]])
            if rows.setdefault(r["image_id"], value) != value:
                refuse("the training lists disagree about an image's person or role")
            seen += 1
    return [(i, *rows[i]) for i in sorted(rows)], seen - len(rows)


# ----------------------------------------------------------------------- crops


def container_can(st: os.stat_result, need: int, host_uid: int, host_gid: int) -> bool:
    """Whether the lab container may ``need`` (READ or SEARCH) this file.

    The lab container runs as root in rootless Docker with every capability
    dropped: container uid 0 is ``host_uid``, gid 0 is ``host_gid``, it has no
    supplementary groups and no permission override. Only the mode bits decide,
    from the owner, group or other class the file falls in for that identity.
    A host check with ``os.access`` could pass through a supplementary group the
    container does not have; this one cannot.
    """
    if st.st_uid == host_uid:
        bits = (st.st_mode >> 6) & 7
    elif st.st_gid == host_gid:
        bits = (st.st_mode >> 3) & 7
    else:
        bits = st.st_mode & 7
    return bits & need == need


def has_acl(path: Path) -> bool:
    try:
        return bool(ACL_XATTRS & set(os.listxattr(path, follow_symlinks=False)))
    except OSError:
        return False  # no extended attributes on this filesystem


def crop_file(root: Path, pid: str, image_id: str, crops: str) -> Path:
    return Path(root) / "crops" / pid / f"{image_id}_{crops}.png"


def crop_present(
    root: Path, pid: str, image_id: str, crops: str, host_uid: int, host_gid: int
) -> bool:
    """True if R0 will read this crop; False if R0 will record ``no_crop``.

    Anything in between - a symlink, an empty file, a non-file, a file or folder
    the container cannot read, an ACL - is refused, so a mount or permission
    problem can never pass as a missing crop.
    """
    folder = Path(root) / "crops" / pid
    try:
        fst = os.lstat(folder)
    except FileNotFoundError:
        return False
    except OSError:
        refuse("a training crop folder cannot be examined on the host")
    if stat.S_ISLNK(fst.st_mode):
        refuse("a training crop folder is a symlink")
    if not stat.S_ISDIR(fst.st_mode):
        refuse("a training crop folder is not a folder")
    path = folder / f"{image_id}_{crops}.png"
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return False
    except OSError:
        refuse("a training crop cannot be examined on the host")
    if stat.S_ISLNK(st.st_mode):
        refuse("a training crop file is a symlink")
    if not stat.S_ISREG(st.st_mode):
        refuse("a training crop path is not a regular file")
    if st.st_size == 0:
        refuse("a training crop file is empty (R0 would fail on it)")
    if not container_can(fst, SEARCH, host_uid, host_gid):
        refuse("a training crop folder would not be searchable inside the container")
    if not container_can(st, READ, host_uid, host_gid):
        refuse("a training crop file would not be readable inside the container")
    if has_acl(folder) or has_acl(path):
        refuse("a training crop has an ACL; container access cannot be predicted")
    return True


def split_by_crop(root, items, crops, host_uid=None, host_gid=None):
    uid = os.getuid() if host_uid is None else host_uid
    gid = os.getgid() if host_gid is None else host_gid
    present, missing = [], []
    for item in items:
        image_id, pid, _ = item
        (present if crop_present(root, pid, image_id, crops, uid, gid) else missing).append(item)
    return present, missing


# ----------------------------------------------------------------------- digests


def by_role(items) -> dict[str, int]:
    out: dict[str, int] = {}
    for _, _, role in items:
        out[role] = out.get(role, 0) + 1
    return out


def manifest(items) -> str:
    """SHA-256 over ``image_id 0x1F role 0x0A`` per item, in order."""
    digest = hashlib.sha256()
    for image_id, _, role in items:
        digest.update(image_id.encode() + UNIT + role.encode() + b"\n")
    return digest.hexdigest()


def crops_digest(root, items, crops) -> str:
    """SHA-256 over ``image_id 0x1F hex(sha256(crop bytes)) 0x0A``, in order."""
    digest = hashlib.sha256()
    for image_id, pid, _ in items:
        crop = hashlib.sha256(crop_file(root, pid, image_id, crops).read_bytes()).hexdigest()
        digest.update(image_id.encode() + UNIT + crop.encode() + b"\n")
    return digest.hexdigest()
