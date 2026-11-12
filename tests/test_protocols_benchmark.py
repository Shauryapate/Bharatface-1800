"""Protocols P1-P3 and the benchmark, end to end on a synthetic world."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pyarrow.parquet as pq
import pytest
from conftest_eval import BASE_MS, make_world, write_embeddings

from bharatface import benchmark
from bharatface.privacy import export, forget
from bharatface.protocols import build as protocols


@pytest.fixture
def world(tmp_path):
    private = tmp_path / "private"
    facts = make_world(private)
    return private, facts


def _build(private, facts, split="val"):
    return protocols.build(private, facts["catalog"], facts["research"], facts["splits"], split)


# --------------------------------------------------------------------- protocols


def test_p1_probes_and_references(world):
    private, facts = world
    meta = _build(private, facts)
    p1 = pq.read_table(private / "protocols/val/P1.parquet").to_pylist()
    sides = Counter(r["side"] for r in p1)
    assert sides["probe"] == 30 * facts["punches"]  # the non-research photo is left out
    assert sides["reference"] == 30 + 2  # two identities have a second registration
    assert {r["pid"] for r in p1} == set(facts["pids"]["val"])  # no other split leaks in
    assert meta["counts"]["P1"]["identities_with_reference"] == 30
    assert not meta["unchanged"]


def test_p2_days_are_india_calendar_days():
    # 18:29:59 UTC is 23:59:59 IST; one second later is the next IST day
    before = (
        1_760_000_000_000 - (1_760_000_000_000 % 86_400_000) + 18 * 3_600_000 + 29 * 60_000 + 59_000
    )
    assert protocols.ist_day(before + 1000) == protocols.ist_day(before) + 1
    assert protocols.ist_day(None) is None


def test_p2_lists_every_punch_with_its_day(world):
    private, facts = world
    _build(private, facts)
    p2 = pq.read_table(private / "protocols/val/P2.parquet").to_pylist()
    assert len(p2) == 30 * facts["punches"]
    assert len({r["day"] for r in p2}) == facts["punches"] // 2


def test_p3_gallery_holds_only_the_mated_half(world):
    private, facts = world
    meta = _build(private, facts)
    p3 = pq.read_table(private / "protocols/val/P3.parquet").to_pylist()
    gallery = [r for r in p3 if r["side"] == "gallery"]
    assert all(protocols.is_mated(r["pid"]) for r in gallery)
    mated = meta["counts"]["P3"]["mated_identities"]
    assert 5 <= mated <= 25 and mated + meta["counts"]["P3"]["non_mated_identities"] == 30
    assert protocols.is_mated("abc") == protocols.is_mated("abc")  # fixed, not random


def test_the_test_split_is_refused(world):
    private, facts = world
    with pytest.raises(protocols.ProtocolError, match="phase 11"):
        _build(private, facts, "test")
    with pytest.raises(protocols.ProtocolError, match="phase 11"):
        benchmark.run(private, "test", replicates=0)


def test_rebuilding_is_idempotent_and_changes_are_refused(world):
    private, facts = world
    first = _build(private, facts)
    again = _build(private, facts)
    assert again["unchanged"] and again["hashes"] == first["hashes"]
    smaller = facts["research"].slice(1)
    with pytest.raises(protocols.ProtocolError, match="inputs have changed"):
        protocols.build(private, facts["catalog"], smaller, facts["splits"], "val")


def test_content_hash_ignores_row_order(world):
    private, facts = world
    _build(private, facts)
    table = pq.read_table(private / "protocols/val/P1.parquet")
    reversed_rows = table.take(list(range(table.num_rows - 1, -1, -1)))
    assert protocols.content_hash(table) == protocols.content_hash(reversed_rows)


def test_a_tampered_list_is_refused(world):
    private, facts = world
    _build(private, facts)
    path = private / "protocols/val/P2.parquet"
    pq.write_table(pq.read_table(path).slice(1), path)
    with pytest.raises(protocols.ProtocolError, match="frozen hash"):
        protocols.load(private, "val")


# --------------------------------------------------------------------- benchmark


def _run(private, facts, pipelines=("arcface_r50@scrfd",), replicates=50, **embed):
    _build(private, facts)
    for name in pipelines:
        model, crops = benchmark.parse_pipeline(name)
        dim = 512 if model == "arcface_r50" else 128
        write_embeddings(private, facts, model=model, crops=crops, dim=dim, **embed)
    return benchmark.run(private, "val", pipelines, replicates=replicates)


def _metric(metrics, pipeline, proto, level, name):
    return metrics["pipelines"][pipeline][proto][level]["metrics"][name]


def test_perfectly_separated_world_scores_perfectly(world):
    private, facts = world
    _, metrics = _run(private, facts)
    p = "arcface_r50@scrfd"
    for proto in ("P1", "P2"):
        assert _metric(metrics, p, proto, "end_to_end", "eer")["value"] == pytest.approx(0)
        assert _metric(metrics, p, proto, "comparison", "fnmr@fmr=0.01")["value"] == 0
    assert _metric(metrics, p, "P3", "closed_set", "rank1")["value"] == 1.0
    # FNIR at FPIR 0.1 needs >= 100 non-mated searches to be estimable (10 expected errors)
    non_mated = metrics["pipelines"][p]["P3"]["facts"]["non_mated_searches"]
    fnir = _metric(metrics, p, "P3", "open_set", "fnir@fpir=0.1")["value"]
    assert fnir == (0.0 if non_mated * 0.1 >= 10 else None)
    facts1 = metrics["pipelines"][p]["P1"]["facts"]
    assert facts1["genuine_comparisons"] == 30 * 8
    assert facts1["impostor_comparisons"] == 30 * 8 * 29


def test_p1_and_p2_counts_by_hand(world):
    private, facts = world
    _, metrics = _run(private, facts, replicates=0)
    f2 = metrics["pipelines"]["arcface_r50@scrfd"]["P2"]["facts"]
    # per identity: 8 punches over 4 days, two a day -> 28 pairs, 4 same-day
    assert f2["genuine_comparisons"] == 30 * 24
    assert f2["same_day_pairs_excluded"] == 30 * 4
    assert f2["impostor_comparisons"] == (240 * 239) // 2 - 30 * 28


def test_failures_to_enrol_and_acquire_count_as_end_to_end_misses(world):
    private, facts = world
    victim = facts["pids"]["val"][5]
    drop = {f"img-{victim}-r0", f"img-{facts['pids']['val'][6]}-p0"}
    _, metrics = _run(private, facts, drop=drop, replicates=0)
    p = metrics["pipelines"]["arcface_r50@scrfd"]
    assert p["P1"]["facts"]["identities_not_enrolled"] == "<10"  # 1, suppressed
    assert p["P1"]["facts"]["probes_acquired"] == 30 * 8 - 1
    # comparison level stays perfect; end to end misses the victim's 8 probes + 1 FTA
    assert p["P1"]["comparison"]["metrics"]["fnmr@fmr=0.01"]["value"] == 0
    e2e = p["P1"]["end_to_end"]["metrics"]["fnmr@fmr=0.01"]["value"]
    assert e2e == pytest.approx(9 / 240)


def test_noise_lowers_accuracy_and_intervals_contain_the_estimate(world):
    private, facts = world
    _, metrics = _run(private, facts, noise=1.2, replicates=200)
    m = _metric(metrics, "arcface_r50@scrfd", "P1", "end_to_end", "eer")
    assert m["value"] > 0.01
    assert m["ci95"]["low"] <= m["value"] <= m["ci95"]["high"]
    assert m["ci95"]["replicates"] == 200


def test_paired_comparison_of_two_pipelines(world):
    private, facts = world
    _, metrics = _run(private, facts, pipelines=("arcface_r50@scrfd", "sface@scrfd"), noise=1.0)
    comparison = metrics["comparisons"][0]
    assert (comparison["a"], comparison["b"]) == ("arcface_r50@scrfd", "sface@scrfd")
    diff = comparison["differences"]["P1/end_to_end/eer"]
    assert set(diff) == {"a_minus_b", "ci95", "excludes_zero"}


def test_same_seed_same_numbers(world):
    private, facts = world
    _, first = _run(private, facts, noise=1.0, replicates=30)
    stores = {
        "arcface_r50@scrfd": benchmark.store.open_store(
            benchmark.store.store_dir(private, "arcface_r50", "scrfd")
        )
    }
    tables = protocols.load(private, "val")[0]
    second = benchmark.evaluate(tables, stores, replicates=30, seed=first["bootstrap"]["seed"])
    other = benchmark.evaluate(tables, stores, replicates=30, seed=1)
    a = _metric(first, "arcface_r50@scrfd", "P1", "end_to_end", "eer")
    assert a == _metric(second, "arcface_r50@scrfd", "P1", "end_to_end", "eer")
    assert a["value"] == _metric(other, "arcface_r50@scrfd", "P1", "end_to_end", "eer")["value"]
    assert a["ci95"] != _metric(other, "arcface_r50@scrfd", "P1", "end_to_end", "eer")["ci95"]


def test_run_writes_files_that_pass_the_export_gate(world):
    private, facts = world
    run_name, _ = _run(private, facts)
    directory = private / benchmark.RUNS_DIR / run_name
    assert {p.name for p in directory.iterdir()} == {"metrics.json", "report.md"}
    assert all(p.stat().st_mode & 0o077 == 0 for p in directory.iterdir())
    result = export.gate(sorted(directory.iterdir()), directory)
    assert result.ok, result.refused
    text = "".join(p.read_text() for p in directory.iterdir())
    for pid in facts["pids"]["val"]:
        assert pid not in text
    assert "img-" not in text


def test_report_renders_every_section(world):
    private, facts = world
    run_name, _ = _run(private, facts, pipelines=("arcface_r50@scrfd", "sface@scrfd"))
    report = (private / benchmark.RUNS_DIR / run_name / "report.md").read_text()
    for heading in ("Verification (end to end", "Identification (P3)", "Paired comparisons"):
        assert heading in report


def test_unknown_pipeline_is_refused():
    with pytest.raises(benchmark.BenchmarkError):
        benchmark.parse_pipeline("vgg@scrfd")
    with pytest.raises(benchmark.BenchmarkError):
        benchmark.parse_pipeline("sface@mtcnn")


def test_small_identity_counts_are_suppressed():
    assert benchmark.people(0) == 0 and benchmark.people(9) == "<10" and benchmark.people(10) == 10


# --------------------------------------------------------------------- erasure


def test_forget_reaches_embeddings_and_protocols(world):
    private, facts = world
    _run(private, facts, replicates=0)
    victim = facts["pids"]["val"][3]
    result = forget.forget(private, victim, confirm=True)
    assert result.rows_removed["embeddings/*/vectors.npy"] == 9
    assert result.rows_removed["protocols/*/P*.parquet"] > 0
    st = benchmark.store.open_store(benchmark.store.store_dir(private, "arcface_r50", "scrfd"))
    assert victim not in st.index.column("pid").to_pylist()
    assert st.vectors.shape[0] == st.rows and st.meta["erasures"] == 1
    # the frozen lists changed, so the benchmark refuses them until rebuilt
    with pytest.raises(protocols.ProtocolError):
        benchmark.run(private, "val", replicates=0)


def test_time_constants_are_consistent():
    assert BASE_MS % 1000 == 0 and protocols.DAY_MS == 86_400_000
    assert np.isclose(protocols.IST_OFFSET_MS / 3_600_000, 5.5)


def test_open_set_is_estimable_with_enough_non_mated_searches(tmp_path):
    private = tmp_path / "private"
    facts = make_world(private, val=70)
    _, metrics = _run(private, facts)
    p3 = metrics["pipelines"]["arcface_r50@scrfd"]["P3"]
    assert p3["facts"]["non_mated_searches"] * 0.1 >= 10
    assert p3["open_set"]["metrics"]["fnir@fpir=0.1"]["value"] == 0.0
    assert p3["open_set"]["metrics"]["fnir@fpir=0.01"]["value"] is None  # still too few
