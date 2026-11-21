"""The phase-9 CLI: fusion plan / fit and study rq6 - synthetic data only."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from conftest_quality import build_quality_lists, make_quality_world

from bharatface.cli import main
from bharatface.privacy import access_log
from bharatface.quality import features as qf
from bharatface.studies import plan_rq6


def test_fusion_plan_needs_no_private_data(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BF_PRIVATE_ROOT", str(tmp_path / "missing"))
    assert main(["fusion", "plan"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["sha256"] == plan_rq6.PLAN_SHA256
    assert out["pipelines"]["primary"] == "sface@scrfd"
    assert out["appendix"]["status"] == "pending" and out["appendix"]["approved_sha256"] is None


@pytest.mark.parametrize(
    "argv",
    [
        ["fusion", "embed", "--split", "test"],
        ["fusion", "fit", "--split", "test"],
        ["study", "rq6", "--split", "test"],
    ],
)
def test_the_test_split_is_refused_first(tmp_path, monkeypatch, capsys, argv):
    monkeypatch.setenv("BF_PRIVATE_ROOT", str(tmp_path / "missing"))
    assert main(argv) == 1
    err = capsys.readouterr().err
    assert "ProtocolError" in err and "reserved" in err


def test_study_refuses_while_the_appendix_is_pending(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BF_PRIVATE_ROOT", str(tmp_path / "missing"))
    assert main(["study", "rq6"]) == 1
    assert "not been approved" in capsys.readouterr().err


def test_fit_and_embed_refuse_the_validation_split(tmp_path, monkeypatch, capsys):
    private = tmp_path / "private"
    world = make_quality_world(private, train=10, val=8, punches=4)
    build_quality_lists(private, world)
    monkeypatch.setenv("BF_PRIVATE_ROOT", str(private))
    assert main(["fusion", "fit", "--split", "val"]) == 1
    assert "fitted on the 'train' split only" in capsys.readouterr().err
    assert main(["fusion", "embed", "--split", "val"]) == 1
    assert "built on 'train' only" in capsys.readouterr().err


def test_fit_enforces_the_planned_input_hashes_and_logs(tmp_path, monkeypatch, capsys):
    private = tmp_path / "private"
    world = make_quality_world(private, train=10, val=8, punches=4)
    build_quality_lists(private, world)
    for split in ("train", "val"):
        table = qf.compute(
            private,
            world["catalog"],
            world["research"],
            world["splits"],
            qf.read_detections(private),
            split,
        )
        qf.write(private, split, table)
    monkeypatch.setenv("BF_PRIVATE_ROOT", str(private))
    assert main(["fusion", "fit", "--quiet"]) == 1
    captured = capsys.readouterr()
    assert "does not match its pinned hash" in captured.err
    for pid in world["catalog"].column("pid").to_pylist():
        assert pid not in captured.out + captured.err
    entries = access_log.read(private)
    assert [e["action"] for e in entries] == ["fusion-fit-start", "fusion-fit-failed"]  # F11
    assert entries[-1]["details"] == {"lists": 3, "error": "StudyError"}  # counts only


def test_an_interrupted_fit_logs_a_failed_line_and_keeps_the_interruption(
    tmp_path, monkeypatch, capsys
):
    """F11: KeyboardInterrupt (or any exception) during the fit records one count-only
    'fusion-fit-failed' line, then the original exception propagates unchanged."""
    from bharatface.studies import fusion as rq6

    private = tmp_path / "private"
    private.mkdir()
    monkeypatch.setenv("BF_PRIVATE_ROOT", str(private))
    stop = KeyboardInterrupt()

    def interrupted(*a, **k):
        raise stop

    monkeypatch.setattr(rq6, "fit", interrupted)
    with pytest.raises(KeyboardInterrupt) as caught:
        main(["fusion", "fit", "--quiet"])
    assert caught.value is stop
    entries = access_log.read(private)
    assert [e["action"] for e in entries] == ["fusion-fit-start", "fusion-fit-failed"]
    assert entries[-1]["details"] == {"lists": 3, "error": "KeyboardInterrupt"}


def test_cli_embed_and_fit_and_study_paths(tmp_path, monkeypatch, capsys):
    """R0 and R1 through the CLI, with every pin on, on a synthetic world - including
    the RQ3 training-count check (LOW-2): the six evidence entries are computed from
    the world's own R0 stores with RQ3's count code, so 'fusion fit' really compares
    them; a changed or missing entry refuses through the CLI."""
    import pyarrow.parquet as pq
    from conftest_rq6 import build_train_stores, training_config_for

    from bharatface.fusion import embed as fe
    from bharatface.store import embeddings as store
    from bharatface.studies import fusion as rq6

    private = tmp_path / "private"
    # 60 people x 8 punches: enough impostors for RQ3's threshold at FMR 0.001, so
    # every training count is estimable and the check has something to compare
    world = make_quality_world(private, train=60, val=8, punches=8)
    build_quality_lists(private, world)
    for split in ("train", "val"):
        table = qf.compute(
            private,
            world["catalog"],
            world["research"],
            world["splits"],
            qf.read_detections(private),
            split,
        )
        qf.write(private, split, table)
    monkeypatch.setenv("BF_PRIVATE_ROOT", str(private))
    pinned = training_config_for(private)
    monkeypatch.setattr(plan_rq6, "load_training", lambda: pinned)

    assert main(["fusion", "fit", "--lists", "bogus"]) == 1
    assert "unknown list" in capsys.readouterr().err
    assert main(["fusion", "fit", "--quiet"]) == 1  # no training store yet
    assert "run 'fusion embed' first" in capsys.readouterr().err

    build_train_stores(private, world, pinned, monkeypatch, require_pins=True)

    # The RQ3 training evidence, from the world's own R0 stores - never typed in.
    feats, _ = qf.load(private, "train")
    evidence = {}
    for pipeline in pinned["pipelines"]:
        st = store.open_store(
            private / store.EMBEDDINGS_DIR / pinned["stores"][pipeline]["directory"]
        )
        for variant, entry in pinned["lists"].items():
            p1 = pq.read_table(fe.list_path(private, entry["directory"], "P1"))
            counts = rq6.rq3_training_counts(p1, st, feats, pinned["operating_point_fmr"])
            assert counts is not None, (pipeline, variant)  # estimable: the check runs
            evidence[f"{pipeline}/{variant}"] = {
                k: counts[k]
                for k in (
                    "training_probes",
                    "training_people",
                    "training_failures",
                    "training_failing_people",
                )
            }
    assert len(evidence) == 6

    # a missing or a changed entry refuses through the CLI (the check is real)
    pinned["rq3_training_evidence"] = {k: v for k, v in evidence.items() if k != "sface@scrfd/raw"}
    assert main(["fusion", "fit", "--quiet", "--bootstrap", "20"]) == 1
    assert "has no RQ3 training evidence for sface@scrfd/raw" in capsys.readouterr().err
    changed = {**evidence["sface@scrfd/raw"]}
    changed["training_probes"] += 1
    pinned["rq3_training_evidence"] = {**evidence, "sface@scrfd/raw": changed}
    assert main(["fusion", "fit", "--quiet", "--bootstrap", "20"]) == 1
    assert "does not reproduce RQ3's frozen counts" in capsys.readouterr().err

    pinned["rq3_training_evidence"] = evidence  # all six, the world's own counts
    assert main(["fusion", "fit", "--quiet", "--bootstrap", "20"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert len(out["models"]) == 6
    assert out["training_config_sha256"] == pinned["sha256"]
    assert out["appendix_proposal"].endswith("appendix-proposal.json")
    assert "deferred" in out["precision_projection"]
    assert "validation_people" not in json.dumps(out)

    metrics = {
        "verdict": {"verdict": "inconclusive"},
        "secondary_verdict": {},
        "phase10_inputs": {},
    }
    monkeypatch.setattr(plan_rq6, "require_appendix", lambda: {})
    monkeypatch.setattr(rq6, "run", lambda *a, **k: ("study-rq6-val-x", metrics))
    assert main(["study", "rq6", "--quiet"]) == 0
    assert json.loads(capsys.readouterr().out)["run"] == "study-rq6-val-x"
    actions = [e["action"] for e in access_log.read(private)]
    assert {"fusion-fit-start", "fusion-fit-end", "study-rq6-start", "study-rq6-end"} <= set(
        actions
    )


@pytest.mark.parametrize("chosen", [None, ["sface@scrfd"], ["arcface_r50@scrfd"]])
def test_cli_embed_logs_and_reports(tmp_path, monkeypatch, capsys, chosen):
    """'fusion embed' through the CLI, with the weights check and loader patched.

    With --pipelines only the named store is built; the other is never created.
    """
    from conftest_rq6 import _stub_model, training_config_for, write_registration_crops

    from bharatface.fusion import embed as fe
    from bharatface.store import embeddings as store

    private = tmp_path / "private"
    world = make_quality_world(private, train=10, val=6, punches=4)
    build_quality_lists(private, world)
    qf.write(
        private,
        "train",
        qf.compute(
            private,
            world["catalog"],
            world["research"],
            world["splits"],
            qf.read_detections(private),
            "train",
        ),
    )
    monkeypatch.setenv("BF_PRIVATE_ROOT", str(private))
    monkeypatch.setenv("BF_MODELS_ROOT", str(private))
    pinned = training_config_for(private)
    monkeypatch.setattr(plan_rq6, "load_training", lambda: pinned)
    write_registration_crops(private, world)
    items, _ = fe.training_union(private, pinned)
    order = [i.image_id for i in items]
    vectors = {}
    for model, crops in (("sface", "scrfd"), ("arcface_r50", "scrfd")):
        st = store.open_store(store.store_dir(private, model, crops))
        vectors[model] = {i: st.vectors[k] for i, k in st.positions().items()}
    monkeypatch.setattr(fe, "weights_path", lambda root, spec: Path(__file__))
    monkeypatch.setattr(
        fe.vembed, "load", lambda name, path: _stub_model(name, vectors[name], order)
    )
    extra = ["--pipelines", ",".join(chosen)] if chosen else []
    assert main(["fusion", "embed", "--quiet", *extra]) == 0
    out = json.loads(capsys.readouterr().out)
    assert set(out["stores"]) == set(chosen or pinned["pipelines"])
    for p in set(pinned["pipelines"]) - set(out["stores"]):
        assert not (private / "embeddings" / pinned["stores"][p]["directory"]).exists()
    assert out["training_config_sha256"] == pinned["sha256"]
    for pid in world["catalog"].column("pid").to_pylist():
        assert pid not in json.dumps(out)
    entries = [e for e in access_log.read(private) if e["action"].startswith("fusion-embed")]
    assert [e["action"] for e in entries] == ["fusion-embed-start", "fusion-embed-end"]
    assert entries[0]["details"]["pipelines"] == len(chosen or pinned["pipelines"])


@pytest.mark.parametrize(
    "value, message",
    [
        ("bogus@x", "unknown pipeline"),
        ("sface@scrfd,sface@scrfd", "named twice"),
        (",", "unknown pipeline"),
    ],
)
def test_embed_refuses_a_bad_pipeline_before_opening_anything(
    tmp_path, monkeypatch, capsys, value, message
):
    missing = tmp_path / "missing"
    monkeypatch.setenv("BF_PRIVATE_ROOT", str(missing))
    assert main(["fusion", "embed", "--pipelines", value]) == 1
    err = capsys.readouterr().err
    assert message in err and "private root" not in err
    assert not missing.exists()
