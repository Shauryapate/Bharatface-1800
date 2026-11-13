"""Noise audit, QA recall, review queue, decisions, exclusions and clean lists."""

from __future__ import annotations

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from bharatface import benchmark
from bharatface.data import catalog, research_set, splits
from bharatface.noise import audit, clean, qa, review, sandbox
from bharatface.privacy import forget
from bharatface.protocols import build as protocols

# --------------------------------------------------------------------- clustering


def test_average_linkage_by_hand():
    # photos 0-2 are one person, 3-4 another; 2 is a weak but real member
    sim = np.array(
        [
            [1.0, 0.8, 0.4, 0.0, 0.1],
            [0.8, 1.0, 0.35, 0.1, 0.0],
            [0.4, 0.35, 1.0, 0.05, 0.0],
            [0.0, 0.1, 0.05, 1.0, 0.7],
            [0.1, 0.0, 0.0, 0.7, 1.0],
        ]
    )
    labels = audit.average_linkage(sim, 0.30)
    assert labels.tolist() == [0, 0, 0, 1, 1]
    # a stricter cut leaves photo 2 alone: average to {0,1} is 0.375 < 0.5
    assert audit.average_linkage(sim, 0.5).tolist() == [0, 0, 2, 1, 1]
    assert audit.average_linkage(np.zeros((0, 0)), 0.3).tolist() == []


def _unit_rows(*rows):
    m = np.array(rows, dtype=np.float32)
    return m / np.linalg.norm(m, axis=1, keepdims=True)


A, B, C = [1, 0, 0], [0, 1, 0], [0, 0, 1]


def test_flags_for_an_outlier_photo():
    r = audit.audit_identity(_unit_rows(A, A, A, A, B), ["registration"] + ["punch"] * 4)
    assert r.flags["outlier_photos"] and not r.flags["mixed_folder"]
    assert not r.flags["registration_mismatch"]
    assert r.labels.tolist() == [0, 0, 0, 0, 1] and r.flags["outside_main"] == 1


def test_flags_for_a_wrong_registration():
    r = audit.audit_identity(_unit_rows(B, A, A, A), ["registration"] + ["punch"] * 3)
    assert r.flags["registration_mismatch"] and r.labels[0] != 0


def test_flags_for_two_people_in_one_folder():
    r = audit.audit_identity(_unit_rows(A, A, A, B, B), ["registration"] + ["punch"] * 4)
    assert r.flags["mixed_folder"] and r.flags["second_cluster_size"] == 2


def test_a_tie_goes_to_the_cluster_with_the_registration():
    r = audit.audit_identity(_unit_rows(B, A, A, B), ["punch", "punch", "punch", "registration"])
    assert r.labels[3] == 0 and not r.flags["registration_mismatch"]


def test_a_single_photo_is_not_judged():
    r = audit.audit_identity(_unit_rows(C), ["punch"])
    assert not r.flags["judged"] and not any(r.flags[f] for f in audit.PRIMARY_ORDER[:-1])


# --------------------------------------------------------------------- the audit on the sandbox


@pytest.fixture
def box(tmp_path):
    root = tmp_path / "sandbox"
    facts = sandbox.create(root)
    meta = audit.run(root, catalog.read_catalog(root), research_set.read(root), splits.read(root))
    return root, facts, meta


def _identities(root):
    return {r["pid"]: r for r in audit.read(root)[1].to_pylist()}


def test_audit_finds_every_planted_problem_and_nothing_else(box):
    root, facts, _ = box
    rows = _identities(root)
    planted = facts["planted"]
    for pid in planted["outlier_photos"]:
        assert rows[pid]["primary_flag"] == "outlier_photos"
    assert rows[planted["registration_mismatch"][0]]["registration_mismatch"]
    assert rows[planted["mixed_folder"][0]]["mixed_folder"]
    a, b = planted["same_person"][0]
    assert rows[a]["cross_identity"] and rows[b]["cross_identity"]
    all_planted = {*planted["outlier_photos"], *planted["registration_mismatch"],
                   *planted["mixed_folder"], a, b}  # fmt: skip
    assert {p for p, r in rows.items() if r["flagged"]} == all_planted


def test_audit_outputs_are_owner_only_and_described(box):
    root, _, meta = box
    assert meta["thresholds"]["same_person"] == audit.SAME_PERSON
    assert meta["splits"] == ["train", "val"]
    for path in (root / audit.NOISE_DIR).iterdir():
        assert path.stat().st_mode & 0o077 == 0
    assert meta["summary"]["identities_flagged"] == "<10"  # small counts suppressed


def test_the_test_split_is_never_audited(tmp_path):
    root = tmp_path / "sb"
    sandbox.create(root)
    table = splits.read(root)
    rows = table.to_pylist()
    for r in rows[:6]:
        r["split"] = "test"
    pq.write_table(pa.Table.from_pylist(rows), root / "splits.parquet")
    audit.run(root, catalog.read_catalog(root), research_set.read(root), splits.read(root))
    audited = set(_identities(root))
    assert not audited & {r["pid"] for r in rows[:6]}


def test_qa_recall_and_small_groups(box):
    root, facts, _ = box
    planted = facts["planted"]
    flagged = [*planted["outlier_photos"], *planted["registration_mismatch"]]
    rows = _identities(root)
    clean_pids = [p for p in facts["pids"] if not rows[p]["flagged"]][:12]
    qa_rows = [{"pid": p, "category": "wrong_person"} for p in flagged]
    qa_rows += [{"pid": p, "category": "blur"} for p in clean_pids]
    qa_rows += [{"pid": p, "category": "wrong_person"} for p in clean_pids[:6]]
    result = qa.recall(audit.read(root)[1], pa.Table.from_pylist(qa_rows))
    problem = result["identity_problem_labels"]
    assert problem["identities"] == 10 and problem["flagged"] == "<10"
    assert problem["recall"] == pytest.approx(0.4)  # 4 of 10
    assert result["by_category"]["blur"]["recall"] == 0.0
    assert result["quality_only_labels"]["recall"] is None  # 6 identities: not reported


# --------------------------------------------------------------------- the review queue


def test_queue_is_deterministic_blinded_and_balanced(box):
    root, _, _ = box
    first = review.build(root, size=12, controls=3, pair_items=2)
    items_a = pq.read_table(root / "review" / review.ITEMS_FILE).to_pylist()
    review.build(root, size=12, controls=3, pair_items=2, replace=True)
    items_b = pq.read_table(root / "review" / review.ITEMS_FILE).to_pylist()
    assert items_a == items_b and first["items"] == len(items_a)
    groups = first["items_by_group"]
    assert groups["control"] == 3 and groups["same_person"] == 1
    assert {"registration_mismatch", "mixed_folder", "outlier_photos"} <= set(groups)
    assert [it["item"] for it in items_a] == list(range(1, len(items_a) + 1))
    # controls are not grouped at the end: the order is a hash
    strata = [it["stratum"] for it in items_a]
    assert strata != sorted(strata, key=lambda s: s == "control")


def test_identity_items_start_with_the_registration(box):
    root, _, _ = box
    review.build(root)
    q = review.Queue(root)
    for number, item in q.items.items():
        if item["kind"] == "identity":
            assert q.photos[number][0]["role"] == "registration"


def test_queue_cannot_be_rebuilt_silently_or_after_decisions(box):
    root, _, _ = box
    review.build(root)
    with pytest.raises(review.ReviewError, match="replace"):
        review.build(root)
    review.record(root, review.Queue(root), 1, "cannot_tell")
    with pytest.raises(review.ReviewError, match="decisions"):
        review.build(root, replace=True)


def test_decisions_are_validated_appended_and_latest_wins(box):
    root, _, _ = box
    review.build(root)
    q = review.Queue(root)
    identity = next(n for n, it in q.items.items() if it["kind"] == "identity")
    pair = next(n for n, it in q.items.items() if it["kind"] == "pair")
    with pytest.raises(review.ReviewError):
        review.record(root, q, identity, "same_person")  # a pair verdict
    with pytest.raises(review.ReviewError):
        review.record(root, q, identity, "contains_other_person", [999])
    with pytest.raises(review.ReviewError):
        review.record(root, q, pair, "same_person", [0])
    with pytest.raises(review.ReviewError):
        review.record(root, q, 9999, "cannot_tell")
    review.record(root, q, identity, "contains_other_person", [2, 1, 2])
    review.record(root, q, identity, "all_same_person")
    lines = review.decisions_file(root).read_text().splitlines()
    assert len(lines) == 2 and json.loads(lines[0])["marked"] == [1, 2]
    assert review.latest(root)[identity]["verdict"] == "all_same_person"
    assert review.decisions_file(root).stat().st_mode & 0o077 == 0
    assert review.progress(root, q) == {"items": len(q), "decided": 1}


def _decide_like_the_truth(root, facts):
    """Answer every item as an honest reviewer of the sandbox would."""
    q = review.Queue(root)
    planted = facts["planted"]
    problems = {*planted["outlier_photos"], *planted["registration_mismatch"],
                *planted["mixed_folder"]}  # fmt: skip
    images = {r["image_id"]: r for r in audit.read(root)[0].to_pylist()}
    for number, item in q.items.items():
        if item["kind"] == "pair":
            review.record(root, q, number, "same_person")
        elif item["pid_a"] in planted["registration_mismatch"]:
            review.record(root, q, number, "registration_differs")
        elif item["pid_a"] in problems:
            marks = [
                k for k, p in enumerate(q.photos[number]) if not images[p["image_id"]]["in_main"]
            ]
            review.record(root, q, number, "contains_other_person", marks)
        else:
            review.record(root, q, number, "all_same_person")


def test_precision_when_the_audit_is_right(box):
    root, facts, _ = box
    review.build(root, size=20, controls=4, pair_items=2)
    assert review.precision(root)["complete"] is False
    _decide_like_the_truth(root, facts)
    result = review.precision(root)
    assert result["complete"]
    assert result["flagged_identities"]["confirmed"] == result["flagged_identities"]["answered"]
    assert result["flagged_identities"]["precision"] is None  # fewer than 10 answered
    assert result["controls"]["with_a_problem"] == 0
    assert result["pairs"]["confirmed_same_person"] == 1
    photos = result["photos"]
    # every photo the owner marked was one the audit doubted; the wrong
    # registration is answered with a verdict, not a mark, so one doubt is unmarked
    assert photos["marked_by_owner"] == photos["of_which_doubted_by_audit"]
    assert photos["of_which_marked_by_owner"] == photos["doubted_by_audit_in_answered_items"] - 1


# --------------------------------------------------------------------- exclusions


def test_automatic_exclusions_by_reason(box):
    root, facts, _ = box
    images, identities, pairs, _ = audit.read(root)
    out = clean.automatic(images, identities, pairs)
    reasons = {}
    for e in out.values():
        reasons.setdefault(e["reason"], set()).add(e["pid"])
    planted = facts["planted"]
    assert reasons["registration_mismatch"] == set(planted["registration_mismatch"])
    a, b = planted["same_person"][0]
    assert len(reasons["same_person_as_other_identity"] & {a, b}) == 1  # only one of the two
    assert set(planted["outlier_photos"]) <= reasons["outside_main_cluster"]


def test_owner_decisions_override_the_audit(box):
    root, facts, _ = box
    review.build(root, size=20, controls=4, pair_items=2)
    q = review.Queue(root)
    images, identities, pairs, _ = audit.read(root)
    auto = clean.automatic(images, identities, pairs)
    by_pid = {it["pid_a"]: n for n, it in q.items.items() if it["kind"] == "identity"}
    outlier = facts["planted"]["outlier_photos"][0]
    mismatch = facts["planted"]["registration_mismatch"][0]
    review.record(root, q, by_pid[outlier], "all_same_person")
    review.record(root, q, by_pid[mismatch], "contains_other_person", [3])
    pair = next(n for n, it in q.items.items() if it["kind"] == "pair")
    review.record(root, q, pair, "different_people")
    out, counts = clean.apply_decisions(auto, root, images)
    assert counts["items_applied"] == 3
    assert not any(e["pid"] == outlier for e in out.values())
    marked = [e for e in out.values() if e["pid"] == mismatch]
    assert len(marked) == 1 and marked[0]["reason"] == "marked_other_person"
    assert not any(e["reason"] == "same_person_as_other_identity" for e in out.values())


def test_freeze_is_provisional_until_every_item_is_decided(box):
    root, facts, _ = box
    review.build(root, size=20, controls=4, pair_items=2)
    first = clean.freeze(root)
    assert first["status"] == "provisional" and first["photos_excluded"] > 0
    _decide_like_the_truth(root, facts)
    final = clean.freeze(root)
    assert final["status"] == "final"
    excluded, meta = clean.read_exclusions(root)
    assert len(excluded) == final["photos_excluded"] and meta["status"] == "final"
    # tampering with the list is detected
    path = root / audit.NOISE_DIR / clean.EXCLUSIONS_FILE
    pq.write_table(pq.read_table(path).slice(1), path)
    with pytest.raises(audit.AuditError, match="hash"):
        clean.read_exclusions(root)


# --------------------------------------------------------------------- clean lists


def test_clean_protocols_drop_the_excluded_photos(box):
    root, _, _ = box
    clean.freeze(root)
    excluded, meta = clean.read_exclusions(root)
    tables = [catalog.read_catalog(root), research_set.read(root), splits.read(root)]
    raw = protocols.build(root, *tables, "val")
    cleaned = protocols.build(
        root, *tables, "val", variant="clean", exclusions=excluded, exclusions_meta=meta
    )
    removed = cleaned["exclusions"]["photos_removed_from_split"]
    assert removed > 0
    assert raw["counts"]["P1"]["rows"] - cleaned["counts"]["P1"]["rows"] == removed
    assert cleaned["variant"] == "clean" and cleaned["exclusions"]["status"] == "provisional"
    assert (root / "protocols" / "val-clean" / "P1.parquet").is_file()
    with pytest.raises(protocols.ProtocolError, match="exclusion"):
        protocols.build(root, *tables, "val", variant="clean")


def test_benchmark_runs_on_clean_lists(box):
    root, _, _ = box
    clean.freeze(root)
    excluded, meta = clean.read_exclusions(root)
    tables = [catalog.read_catalog(root), research_set.read(root), splits.read(root)]
    for split in ("val",):
        protocols.build(root, *tables, split)
        protocols.build(
            root, *tables, split, variant="clean", exclusions=excluded, exclusions_meta=meta
        )
    name_raw, raw = benchmark.run(root, "val", ["arcface_r50@scrfd"], replicates=20)
    name_clean, cleaned = benchmark.run(
        root, "val", ["arcface_r50@scrfd"], replicates=20, variant="clean"
    )
    assert "clean" in name_clean and cleaned["lists"] == "clean" and raw["lists"] == "raw"
    assert cleaned["exclusions"]["status"] == "provisional"


# --------------------------------------------------------------------- erasure


def test_forget_reaches_audit_and_review_tables(box):
    root, facts, _ = box
    review.build(root, size=20, controls=4, pair_items=2)
    clean.freeze(root)
    victim = facts["planted"]["same_person"][0][0]
    result = forget.forget(root, victim, confirm=True)
    for name in ("noise/images.parquet", "noise/identities.parquet", "noise/pairs.parquet",
                 "review/items.parquet"):  # fmt: skip
        assert result.rows_removed.get(name, 0) > 0, name
    for name in ("images", "identities", "exclusions"):
        assert victim not in pq.read_table(root / f"noise/{name}.parquet").column("pid").to_pylist()
    pairs = pq.read_table(root / "noise/pairs.parquet").to_pylist()
    assert all(victim not in (p["pid_a"], p["pid_b"]) for p in pairs)
    assert not (root / "crops" / victim).exists()


def test_two_photo_rule():
    agree = audit.audit_identity(_unit_rows(A, [1, 0.1, 0]), ["registration", "punch"])
    differ = audit.audit_identity(_unit_rows(A, B), ["registration", "punch"])
    one = audit.audit_identity(_unit_rows(A), ["registration"])
    assert agree.flags["judged"] and not agree.flags["two_photos_disagree"]
    assert differ.flags["judged"] and differ.flags["two_photos_disagree"]
    assert not differ.flags["outlier_photos"]  # clusters need three photos
    assert not one.flags["judged"]


def test_two_photo_disagreement_excludes_both_photos(tmp_path):
    root = tmp_path / "sb"
    facts = sandbox.create(root)
    # cut one identity down to a registration and a punch of someone else
    victim, other = facts["pids"][20], facts["pids"][21]
    st_rows = research_set.read(root).to_pylist()
    keep = [r for r in st_rows if r["pid"] != victim or r["image_id"] in
            (f"{victim}-r0", f"{victim}-p0")]  # fmt: skip
    pq.write_table(pa.Table.from_pylist(keep), root / "research_set.parquet")
    from bharatface.store import embeddings as store

    st = store.open_store(store.store_dir(root, "arcface_r50", "scrfd"))
    vecs = np.array(st.vectors, dtype=np.float32)
    pos = st.positions()
    vecs[pos[f"{victim}-p0"]] = vecs[pos[f"{other}-p0"]]
    store.write(st.directory, st.index, vecs, st.meta)
    audit.run(root, catalog.read_catalog(root), research_set.read(root), splits.read(root))
    row = _identities(root)[victim]
    assert (
        row["judged"]
        and row["two_photos_disagree"]
        and row["primary_flag"] == "two_photos_disagree"
    )
    out = clean.automatic(*audit.read(root)[:3])
    assert {i for i, e in out.items() if e["pid"] == victim} == {f"{victim}-r0", f"{victim}-p0"}


def test_wilson_interval_by_hand():
    # 12 of 16: 0.505 to 0.898 (standard Wilson score interval, z = 1.96)
    ci = qa.wilson(12, 16)
    assert ci == {"low": pytest.approx(0.5050, abs=2e-4), "high": pytest.approx(0.8982, abs=2e-4)}
    assert qa.wilson(3, 9) is None
    zero = qa.wilson(0, 20)
    assert zero["low"] == 0.0 and 0.15 < zero["high"] < 0.17
