import hashlib
import hmac
import io
import subprocess
from pathlib import Path

import pytest

from bharatface.privacy import guard

FAKE_ID = "7" + "31" + "905"  # synthetic, assembled at runtime


def _image_name() -> str:
    return "punch" + "_photo_" + "1746092299783" + "_" + "4242"


@pytest.fixture
def private_root(tmp_path):
    root = tmp_path / "priv"
    (root / "secrets").mkdir(parents=True)
    key = b"test-key-not-secret"
    (root / "secrets" / "id_hmac.key").write_bytes(key)
    digest = hmac.new(key, FAKE_ID.encode(), hashlib.sha256).hexdigest()
    (root / "secrets" / "id_denylist.txt").write_text(digest + "\n")
    return root


def rules(path, data, allow=None, deny=None, max_bytes=guard.MAX_BYTES_DEFAULT):
    return guard.check_file(path, data, allow or {}, deny, max_bytes)


def test_clean_python_file_passes():
    assert rules("src/x.py", b"print('hello')\n") == []


@pytest.mark.parametrize(
    "name",
    [
        "a.jpg",
        "b.JPEG",
        "c.png",
        "d.npy",
        "e.parquet",
        "f.onnx",
        "g.xlsx",
        "h.zip",
        "i.duckdb",
        "j.pkl",
    ],
)
def test_blocked_file_types(name):
    assert any("blocked file type" in r for r in rules(f"docs/{name}", b"x"))


@pytest.mark.parametrize(
    "path",
    [
        "models/w.txt",
        "data/a.txt",
        "private/a.md",
        "runs/r.json",
        "x/bharatface-private/y.txt",
        "x/crops/y.txt",
        "x/embeddings/y.txt",
        "x/secrets/k.txt",
    ],
)
def test_private_folders_blocked(path):
    assert rules(path, b"ok") != []


def test_env_files():
    assert rules(".env", b"A=1") == ["environment file"]
    assert rules("frontend/.env.local", b"A=1") == ["environment file"]
    assert rules(".env.example", b"A=") == []
    assert rules("frontend/.env.demo", b"VITE_APP_MODE=demo") == []


def test_binary_and_size_limits():
    assert "binary file" in rules("tool/blob", b"\x00\x01\x02")
    assert any("larger than" in r for r in rules("notes.txt", b"a" * 11, max_bytes=10))


def test_dataset_image_name_in_text_or_path():
    assert rules("notes.md", f"see {_image_name()}.jpeg".encode())
    assert rules(f"notes/{_image_name()}.txt", b"x")
    assert rules("notes.md", b"pattern punch_photo_<epoch_ms>_<id>.jpeg") == []


def test_known_id_detected_without_storing_it(private_root):
    deny = guard.IdDenylist.load(private_root)
    assert deny is not None
    assert rules("a.md", f"employee {FAKE_ID} here".encode(), deny=deny) == [
        "known employee ID (value not shown)"
    ]
    assert rules("a.md", b"count 52881 and 12345", deny=deny) == []
    assert rules("a.md", f"value 1{FAKE_ID}".encode(), deny=deny) == []  # inside a longer number
    assert rules("a.md", f"ratio 0.{FAKE_ID}".encode(), deny=deny) == []  # decimal part
    assert rules(f"notes/{FAKE_ID}.md", b"clean", deny=deny)  # ID used as a filename


def test_allowlist_by_hash():
    data = b"\x89PNG fake"
    digest = hashlib.sha256(data).hexdigest()
    allow = {"tests/fixtures/public/face.png": digest}
    assert rules("tests/fixtures/public/face.png", data, allow) == []
    changed = rules("tests/fixtures/public/face.png", data + b"!", allow)
    assert "allowlisted file changed (SHA-256 mismatch)" in changed


def test_report_never_prints_the_match(private_root, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    out = io.StringIO()
    files = [("doc.md", f"id {FAKE_ID}".encode()), (f"x/{FAKE_ID}.md", b"clean")]
    code = guard.run(files, repo, private_root, out=out)
    text = out.getvalue()
    assert code == 1
    assert FAKE_ID not in text
    assert "<redacted path 1>" in text
    assert "ID denylist active" in text


def test_staged_mode_checks_index_content(tmp_path):
    repo = tmp_path / "r"
    repo.mkdir()
    git = ["git", "-C", str(repo), "-c", "user.email=t@t", "-c", "user.name=t"]
    subprocess.run([*git, "init", "-q"], check=True)
    (repo / "ok.py").write_text("x = 1\n")
    (repo / "face.jpg").write_bytes(b"fake")
    subprocess.run([*git, "add", "ok.py", "face.jpg"], check=True)
    out = io.StringIO()
    code = guard.run(guard.iter_staged(repo), repo, None, out=out)
    assert code == 1 and "face.jpg" in out.getvalue() and "ok.py" not in out.getvalue()


def test_cli_exit_codes(tmp_path, monkeypatch):
    (tmp_path / "a.py").write_text("x = 1\n")
    monkeypatch.chdir(tmp_path)
    assert guard.main(["--tree"]) == 0
    (tmp_path / "w.onnx").write_bytes(b"x")
    assert guard.main(["--tree"]) == 1
    assert guard.main(["--paths", str(Path("/nonexistent/zzz"))]) == 2


def test_known_id_written_as_a_spreadsheet_number_is_detected(tmp_path):
    """Regression: '<id>.0' (how Excel stores ids) slipped past the id check."""
    key = b"k" * 64
    digest = guard.hmac.new(key, b"234567", guard.hashlib.sha256).hexdigest()
    denylist = guard.IdDenylist(key=key, digests=frozenset({digest}))
    assert denylist.contains_known_id("cell value 234567.0 in a sheet")
    assert denylist.contains_known_id("cell value 234567.00")
    assert not denylist.contains_known_id("a measurement of 234567.5")
    assert not denylist.contains_known_id("version 1.234567")
