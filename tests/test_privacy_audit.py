"""Audit fixes in the privacy layer: log redaction, access log, guard modes, QA sheet DTD."""

import io
import logging
import subprocess
import zipfile

import pytest

from bharatface.data import qa_labels
from bharatface.logs import RedactingFilter
from bharatface.privacy import access_log, guard

SEP = "/"
HOME = SEP + "home" + SEP  # assembled so this file does not itself trip the guard


def _check(text, rel="notes.md"):
    return guard.check_file(rel, text.encode(), {}, None)


def test_log_redacts_id_folder_and_batch_name():
    flt = RedactingFilter([("/data/set", "<DATASET>")])
    out = flt.redact("PermissionError: [Errno 13] Permission denied: '/data/set/batchX/123456'")
    assert "123456" not in out and "batchX" not in out
    assert "<DATASET>" in out


def test_log_redacts_id_folder_with_file():
    out = RedactingFilter().redact("open /x/y/1234567/file.bin failed")
    assert "1234567" not in out


def test_access_log_scrubs_keys_and_hex_values():
    pid = "ab" * 8
    details = {"pid_a": pid, "image_id": "x", "by": {pid: 3}, "label": pid, "n": 5, "kind": "qa"}
    out = access_log._scrub(details)
    assert out == {"by": {}, "label": "<redacted>", "n": 5, "kind": "qa"}


def test_access_log_keeps_short_labels_and_event_ids():
    assert access_log._scrub({"run": "phase-two", "ev": "KMNPQRTWXYZ"}) == {
        "run": "phase-two",
        "ev": "KMNPQRTWXYZ",
    }


def test_guard_flags_embedded_image():
    assert "embedded image" in " ".join(_check("<img src='data" + ":image/png;base64,AAAA'>"))
    assert "embedded image" in " ".join(_check("A" * 1200))
    assert _check("plain text, no images") == []


def test_guard_flags_home_and_private_root_paths():
    assert "absolute home-folder path" in _check("see " + HOME + "carol" + "/proj/x")
    assert _check("see " + HOME + "user/proj/x") == []
    assert "private-root path" in _check("at " + SEP + "bharatface-private" + "/secrets")


def test_missing_denylist_warns_and_can_fail(tmp_path):
    out = io.StringIO()
    assert guard.run([("a.py", b"x=1\n")], tmp_path, None, out=out) == 0
    assert "WARNING: ID denylist not configured" in out.getvalue()
    assert guard.run([("a.py", b"x=1\n")], tmp_path, None, out=io.StringIO(), require_denylist=True)


def test_message_file_mode(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BF_PRIVATE_ROOT", str(tmp_path / "none"))
    msg = tmp_path / "MSG"
    msg.write_text("fix " + "punch" + "_photo_" + "1746092299783_4242 thing\n")
    assert guard.main(["--repo", str(tmp_path), "--message-file", str(msg)]) == 1
    assert "1746092299783" not in capsys.readouterr().out
    msg.write_text("fix a thing\n")
    assert guard.main(["--repo", str(tmp_path), "--message-file", str(msg)]) == 0


def test_ref_mode_checks_history(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BF_PRIVATE_ROOT", str(tmp_path / "none"))
    git = ["git", "-C", str(tmp_path), "-c", "user.email=t@t", "-c", "user.name=t"]
    subprocess.run([*git, "init", "-q"], check=True)
    (tmp_path / "leak.md").write_text("at " + HOME + "carol" + "/x\n")
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "one"], check=True)
    (tmp_path / "leak.md").write_text("clean\n")
    subprocess.run([*git, "commit", "-qam", "two"], check=True)
    assert guard.main(["--tracked", "--repo", str(tmp_path)]) == 0
    capsys.readouterr()
    assert guard.main(["--ref", "HEAD", "--repo", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "leak.md" in out and "carol" not in out


def test_dtd_padded_past_4k_is_refused(tmp_path):
    path = tmp_path / "s.xlsx"
    xml = b"<?xml version='1.0'?><!--" + b"x" * 6000 + b"--><!DOCTYPE a [<!ENTITY e 'v'>]><a/>"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("xl/sharedStrings.xml", xml)
    with zipfile.ZipFile(path) as z, pytest.raises(qa_labels.SheetError):
        qa_labels._safe_read(z, "xl/sharedStrings.xml")


def test_logging_filter_end_to_end():
    rec = logging.LogRecord("x", 20, "", 0, "bad /d/b/98765/", (), None)
    RedactingFilter([("/d", "<DATASET>")]).filter(rec)
    assert "98765" not in rec.msg


def test_log_redacts_id_before_punctuation():
    flt = RedactingFilter([("/d", "<DATASET>")])
    for tail in (":", ")", ",", ".", ";"):
        assert "123456" not in flt.redact("x /d/b/123456" + tail + " y")


def test_access_log_drops_non_string_id_keys():
    assert access_log._scrub({"by_id": {123456: 3}}) == {"by_id": {}}


def test_dtd_in_utf16_is_refused(tmp_path):
    path = tmp_path / "s.xlsx"
    xml = "<?xml version='1.0'?><!DOCTYPE a [<!ENTITY e 'boom'>]><a>&e;</a>".encode("utf-16")
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("xl/sharedStrings.xml", xml)
    with zipfile.ZipFile(path) as z, pytest.raises(qa_labels.SheetError):
        qa_labels._safe_read(z, "xl/sharedStrings.xml")


def test_guard_flags_wrapped_and_urlsafe_base64():
    import base64
    import os

    blob = base64.encodebytes(os.urandom(4000)).decode()  # wrapped at 76 columns
    assert "embedded image" in " ".join(_check(blob))
    assert "embedded image" in " ".join(_check(base64.urlsafe_b64encode(os.urandom(4000)).decode()))
    assert "embedded image" in " ".join(_check('{"image/' + 'png": "x"}'))
    assert _check("-" * 3000 + "\n" + "_" * 3000) == []


def test_guard_home_path_without_trailing_slash_and_escaped():
    assert "absolute home-folder path" in _check("cd " + HOME + "carol")
    assert "absolute home-folder path" in _check("p\\/home\\/carol\\/x")


def test_private_root_placeholders_pass():
    assert _check("see ~/bharatface-private and $HOME/bharatface-private") == []


def test_message_file_ignores_comments_and_diff(tmp_path, monkeypatch):
    monkeypatch.setenv("BF_PRIVATE_ROOT", str(tmp_path / "none"))
    msg = tmp_path / "MSG"
    msg.write_text(
        "fix\n# note " + HOME + "carol/x\n" + guard.SCISSORS + "\n+ " + HOME + "carol/y\n"
    )
    assert guard.main(["--repo", str(tmp_path), "--message-file", str(msg)]) == 0


def test_tracked_files_are_clean():
    root = guard.Path(__file__).resolve().parent.parent
    names = subprocess.run(
        ["git", "-C", str(root), "ls-files"], capture_output=True, text=True, check=True
    ).stdout.splitlines()
    bad = []
    for rel in names:
        f = root / rel
        if f.is_file() and guard.check_file(rel, f.read_bytes(), guard.load_allowlist(root), None):
            bad.append(rel)
    # docs/04_DECISIONS.md holds a home path awaiting the owner's decision.
    assert [b for b in bad if b != "docs/04_DECISIONS.md"] == []
