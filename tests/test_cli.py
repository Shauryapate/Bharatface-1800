import json

from bharatface import __version__
from bharatface.cli import main


def test_info_redacts_paths(capsys, monkeypatch, tmp_path):
    monkeypatch.setenv("BF_DATASET_ROOT", str(tmp_path / "raw-dataset"))
    assert main(["info"]) == 0
    out = capsys.readouterr().out
    data = json.loads(out)
    assert data["version"] == __version__
    assert data["dataset_root"] == "<configured>"
    assert "raw-dataset" not in out and str(tmp_path) not in out


def test_doctor_reports_missing_private_root(capsys):
    assert main(["doctor", "--require-private"]) == 1
    assert "private root exists - missing" in capsys.readouterr().out


def test_doctor_passes_with_safe_private_root(capsys, monkeypatch, tmp_path):
    priv = tmp_path / "private-root"
    priv.mkdir(mode=0o700)
    data = tmp_path / "raw"
    data.mkdir()
    monkeypatch.setenv("BF_DATASET_ROOT", str(data))
    assert main(["doctor", "--require-private", "--require-dataset"]) == 0
    out = capsys.readouterr().out
    assert str(tmp_path) not in out


def test_doctor_flags_world_readable_private_root(capsys, tmp_path):
    priv = tmp_path / "private-root"
    priv.mkdir()
    priv.chmod(0o755)
    assert main(["doctor"]) == 1
    assert "not readable by others" in capsys.readouterr().out


def test_bad_config_exit_code(capsys, monkeypatch):
    monkeypatch.setenv("BF_MAX_WORKERS", "0")
    assert main(["info"]) == 2


def test_bench_runs_small(capsys):
    assert main(["bench-cpu", "--repeats", "1", "--frames", "3"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["frames_per_second_median"] > 0
