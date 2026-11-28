"""Start-up checks and verified imports for the host binding check (A135).

``r1_bind.py`` runs under the root-owned system interpreter as

    /usr/bin/python3.12 -I -S -B -X pycache_prefix=/proc/bf-no-pycache \
        --check-hash-based-pycs always r1_bind.py ...

imports only the standard library, then calls ``check_startup`` and ``install``
before it imports any project module.

What this protects against:

- bytecode: no cache is ever read (the prefix lies in procfs, where no one can
  create it), a hash-based ``.pyc`` would always be checked, a bare ``.pyc`` or
  a zip archive is never imported, and nothing is written;
- site start-up code: no ``.pth`` file, editable-install finder, ``sitecustomize``
  or site-packages folder (``-S``); no third-party module at all;
- a project source file that differs from the approved code manifest when it is
  imported: each file is read once, its SHA-256 compared with the manifest entry,
  and exactly those bytes compiled; a file the manifest does not list, or a
  namespace package, is not imported.

What it does NOT protect against (A119 Limits): a process running as the same
user, which can change this file, the entry script or the shell step before they
run; root; or a debugger attached to the process. This module and the entry
script run before any check and cannot verify themselves. ``install`` compares
their files with the manifest afterwards, which catches drift, not an attacker.
"""

from __future__ import annotations

import _imp
import hashlib
import os
import re
import stat
import sys
from functools import partial
from importlib import machinery

NO_PYCACHE = "/proc/bf-no-pycache"
INTERPRETER = "/usr/bin/python3.12"
MAX_FILE = 4 << 20  # a source file or the manifest
_ENTRY = re.compile(r"([0-9a-f]{64})  ([^\\\n]+)")


class Refused(SystemExit):
    """A check failed; the message is safe to print (no value, no private path)."""


def refuse(message: str):
    raise Refused(f"STOP: {message}")


def stdlib_dirs() -> tuple[str, str]:
    std = os.path.realpath(sys._stdlib_dir)
    return std, os.path.join(std, "lib-dynload")


def _not_writable(path: str) -> bool:
    st = os.stat(path)
    return st.st_uid == 0 and not st.st_mode & 0o022 and not os.access(path, os.W_OK)


def _under(path: str, roots) -> bool:
    return any(path == r or path.startswith(r + os.sep) for r in roots)


def check_startup() -> None:
    """Refuses unless the interpreter was started exactly as the step starts it."""
    if sys.version_info[:2] != (3, 12):
        refuse("the binding check needs Python 3.12")
    exe = os.path.realpath(sys.executable)
    if exe != os.path.realpath(INTERPRETER) or not _not_writable(exe):
        refuse("the binding check must run under the root-owned system interpreter")
    flags = sys.flags
    if not (flags.isolated and flags.no_site and flags.dont_write_bytecode and flags.safe_path):
        refuse("the binding check must run with -I -S -B")
    if sys.pycache_prefix != NO_PYCACHE or os.path.lexists(NO_PYCACHE):
        refuse("the binding check must run with its empty bytecode prefix")
    if _imp.check_hash_based_pycs != "always":
        refuse("the binding check must run with --check-hash-based-pycs always")
    if flags.verbose or flags.optimize or flags.inspect or flags.interactive or flags.dev_mode:
        refuse("the binding check must run without -v, -O, -i or -X dev")
    want = [
        "-I",
        "-S",
        "-B",
        "-X",
        f"pycache_prefix={NO_PYCACHE}",
        "--check-hash-based-pycs",
        "always",
    ]
    if (
        sys.orig_argv[1:8] != want
        or sys._xoptions != {"pycache_prefix": NO_PYCACHE}
        or sys.warnoptions
    ):
        refuse("the binding check must be started with exactly the step's interpreter options")
    if "site" in sys.modules:
        refuse("site start-up code was loaded")
    std = stdlib_dirs()
    if not all(_not_writable(d) for d in std):
        refuse("the standard library folders are not root-owned and read-only")
    allowed = {os.path.realpath(__file__), os.path.realpath(sys.modules["__main__"].__file__)}
    for module in list(sys.modules.values()):
        f = getattr(module, "__file__", None)
        if f and not _under(os.path.realpath(f), std) and os.path.realpath(f) not in allowed:
            refuse("a module from outside the standard library was loaded before the checks")
    kinds = {machinery.BuiltinImporter, machinery.FrozenImporter, machinery.PathFinder}
    if any(finder not in kinds for finder in sys.meta_path):
        refuse("an unexpected import finder is installed")


def read_regular(path) -> bytes:
    """One read of a single regular file (no symlink, one link)."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or st.st_size > MAX_FILE:
            raise OSError("not a single regular file")
        chunks, left = [], st.st_size + 1
        while left > 0:
            chunk = os.read(fd, left)
            if not chunk:
                break
            chunks.append(chunk)
            left -= len(chunk)
        data = b"".join(chunks)
        if len(data) != st.st_size:
            raise OSError("the file changed while it was read")
        return data
    finally:
        os.close(fd)


class VerifiedSourceLoader(machinery.SourceFileLoader):
    """Compiles a project source file only from bytes whose SHA-256 is the manifest's.
    Never reads or writes bytecode."""

    def __init__(self, fullname, path, digests):
        super().__init__(fullname, path)
        self._digests = digests

    def get_code(self, fullname):
        path = self.get_filename(fullname)
        want = self._digests.get(os.path.realpath(path))
        try:
            data = read_regular(path)
        except OSError:
            data = None
        if want is None or data is None or hashlib.sha256(data).hexdigest() != want:
            raise ImportError("a project module is not the approved code", name=fullname)
        return compile(data, path, "exec", dont_inherit=True)


class VerifiedFinder(machinery.FileFinder):
    """Source files only (no extension, no bytecode, no namespace package)."""

    def find_spec(self, fullname, target=None):
        spec = super().find_spec(fullname, target)
        if spec is not None and spec.loader is None:  # a namespace portion
            return None
        return spec


def _hook(std, verified, digests):
    source_only = (partial(VerifiedSourceLoader, digests=digests), [".py"])
    std_loaders = (
        (machinery.ExtensionFileLoader, machinery.EXTENSION_SUFFIXES),
        (machinery.SourceFileLoader, machinery.SOURCE_SUFFIXES),
    )

    def hook(path):
        real = os.path.realpath(path) if path else path
        if real and os.path.isdir(real):
            if _under(real, std):
                return machinery.FileFinder(real, *std_loaders)
            if _under(real, verified):
                return VerifiedFinder(real, source_only)
        raise ImportError("not an import folder of the binding check")

    return hook


def manifest_digests(repo, manifest, anchor) -> dict[str, str]:
    """The approved manifest, read once and checked against its anchor:
    {absolute path: SHA-256}."""
    try:
        data = read_regular(manifest)
    except OSError:
        refuse("the code manifest is missing, a symlink or not a regular file (A119)")
    if hashlib.sha256(data).hexdigest() != anchor:
        refuse("the code manifest does not match the approved hash (A119)")
    repo = os.path.realpath(repo)
    digests = {}
    try:
        lines = data.decode("ascii").splitlines()
    except UnicodeDecodeError:
        refuse("the code manifest is malformed (A119)")
    for line in lines:
        m = _ENTRY.fullmatch(line)
        if not m:
            refuse("the code manifest is malformed (A119)")
        digests[os.path.realpath(os.path.join(repo, m.group(2)))] = m.group(1)
    return digests


def install(repo, manifest, anchor, roots) -> None:
    """After ``check_startup``: only the standard library and the verified project
    roots can be imported from, and project source only as approved bytes."""
    digests = manifest_digests(repo, manifest, anchor)
    for f in (__file__, sys.modules["__main__"].__file__):  # drift check, see the docstring
        real = os.path.realpath(f)
        try:
            ok = hashlib.sha256(read_regular(real)).hexdigest() == digests.get(real)
        except OSError:
            ok = False
        if not ok:
            refuse("the binding check's own code differs from the approved manifest (A119)")
    std = stdlib_dirs()
    verified = tuple(os.path.realpath(r) for r in roots)
    sys.path[:] = [*std, *verified]
    sys.path_hooks[:] = [_hook(std, verified, digests)]
    sys.path_importer_cache.clear()
    kinds = (machinery.BuiltinImporter, machinery.FrozenImporter, machinery.PathFinder)
    sys.meta_path[:] = [f for f in sys.meta_path if f in kinds]
