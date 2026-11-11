"""Pseudonymisation, splits and research-set selection."""

from __future__ import annotations

import pytest

from bharatface.data import pseudonymise, research_set, splits
from bharatface.data.pseudonymise import Pseudonymiser


@pytest.fixture
def private(tmp_path):
    root = tmp_path / "private"
    root.mkdir()
    return root


# --------------------------------------------------------------------- keys


def test_key_is_created_once_and_reused(private):
    first = pseudonymise.ensure_key(private, pseudonymise.PSEUDONYM_KEY)
    second = pseudonymise.ensure_key(private, pseudonymise.PSEUDONYM_KEY)
    assert first == second
    assert len(first) == pseudonymise.KEY_HEX_CHARS


def test_key_file_is_owner_only(private):
    pseudonymise.ensure_key(private, pseudonymise.PSEUDONYM_KEY)
    path = private / pseudonymise.SECRETS_DIR / pseudonymise.PSEUDONYM_KEY
    assert path.stat().st_mode & 0o077 == 0
    assert (private / pseudonymise.SECRETS_DIR).stat().st_mode & 0o077 == 0


def test_missing_key_can_be_required(private):
    with pytest.raises(pseudonymise.KeyError_):
        pseudonymise.ensure_key(private, "absent.key", create=False)


def test_short_key_is_refused(private):
    path = private / pseudonymise.SECRETS_DIR / pseudonymise.PSEUDONYM_KEY
    path.parent.mkdir(parents=True)
    path.write_bytes(b"too short")
    with pytest.raises(pseudonymise.KeyError_):
        pseudonymise.ensure_key(private, pseudonymise.PSEUDONYM_KEY)


# --------------------------------------------------------------------- pids


def test_pid_is_stable_and_hides_the_id(private):
    pseud = Pseudonymiser.from_private_root(private)
    pid = pseud.pid("123456")
    assert pid == pseud.pid("123456")
    assert len(pid) == pseudonymise.PID_CHARS
    assert "123456" not in pid


def test_different_keys_give_different_pids(tmp_path):
    one = Pseudonymiser.from_private_root(tmp_path / "a")
    two = Pseudonymiser.from_private_root(tmp_path / "b")
    assert one.pid("123456") != two.pid("123456")


def test_pids_do_not_collide_for_many_ids(private):
    pseud = Pseudonymiser.from_private_root(private)
    pids = {pseud.pid(str(100_000 + n)) for n in range(5_000)}
    assert len(pids) == 5_000


def test_guard_denylist_stores_digests_not_ids(private):
    written = pseudonymise.write_guard_denylist(private, {"12345", "67890"})
    text = (private / pseudonymise.SECRETS_DIR / pseudonymise.GUARD_DENYLIST).read_text()
    assert written == 2
    assert "12345" not in text and "67890" not in text
    assert all(len(line) == 64 for line in text.split())


# --------------------------------------------------------------------- splits


def _identities(n: int, batches: int = 3) -> list[tuple[str, str]]:
    return [(f"pid{i:05d}", f"batch{i % batches}") for i in range(n)]


def test_split_ratios_are_met(private):
    pseud = Pseudonymiser.from_private_root(private)
    people = _identities(1_800)
    assignment = splits.assign(people, pseud)
    summary = splits.summarise(assignment, people)
    assert summary.counts["train"] == 900
    assert summary.counts["val"] == 360
    assert summary.counts["test"] == 540


def test_split_is_stratified_by_batch(private):
    pseud = Pseudonymiser.from_private_root(private)
    people = _identities(900, batches=3)
    summary = splits.summarise(splits.assign(people, pseud), people)
    for batch, counts in summary.by_batch.items():
        assert counts["train"] == 150, batch
        assert counts["val"] == 60, batch
        assert counts["test"] == 90, batch


def test_split_is_identity_disjoint(private):
    pseud = Pseudonymiser.from_private_root(private)
    people = _identities(300)
    assignment = splits.assign(people, pseud)
    groups = {"train": set(), "val": set(), "test": set()}
    for pid, split in assignment.items():
        groups[split].add(pid)
    assert not groups["train"] & groups["val"]
    assert not groups["train"] & groups["test"]
    assert not groups["val"] & groups["test"]


def test_split_is_reproducible_and_key_dependent(tmp_path):
    people = _identities(200)
    one = Pseudonymiser.from_private_root(tmp_path / "a")
    two = Pseudonymiser.from_private_root(tmp_path / "b")
    assert splits.assign(people, one) == splits.assign(people, one)
    assert splits.assign(people, one) != splits.assign(people, two)


def test_adding_identities_does_not_move_existing_ones(private):
    """A later batch must not reshuffle people already assigned."""
    pseud = Pseudonymiser.from_private_root(private)
    before = splits.assign(_identities(300, batches=3), pseud)
    after = splits.assign(
        [*_identities(300, batches=3), *[(f"late{i}", "batch9") for i in range(60)]], pseud
    )
    assert {k: after[k] for k in before} == before


def test_ratios_must_sum_to_one(private):
    pseud = Pseudonymiser.from_private_root(private)
    with pytest.raises(ValueError, match="sum to 1.0"):
        splits.assign(_identities(10), pseud, ratios=(("train", 0.5), ("test", 0.4)))


# --------------------------------------------------------------------- research set


@pytest.mark.parametrize(
    ("n", "k", "expected"),
    [
        (5, 3, [0, 2, 4]),
        (3, 24, [0, 1, 2]),
        (24, 24, list(range(24))),
        (1, 24, [0]),
        (0, 24, []),
        (100, 1, [0]),
    ],
)
def test_even_spacing(n, k, expected):
    assert research_set.evenly_spaced(n, k) == expected


def test_even_spacing_keeps_first_and_last(private):
    picks = research_set.evenly_spaced(502, 24)
    assert picks[0] == 0
    assert picks[-1] == 501
    assert len(picks) == 24


def _rows(pid: str, punches: int, registrations: int = 1) -> list[dict]:
    rows = []
    for i in range(punches):
        rows.append(
            {
                "image_id": f"{pid}-p{i}",
                "pid": pid,
                "role": "punch",
                "captured_ms": 1_740_000_000_000 + i * 86_400_000,
            }
        )
    for i in range(registrations):
        rows.append(
            {
                "image_id": f"{pid}-r{i}",
                "pid": pid,
                "role": "registration",
                "captured_ms": 1_740_000_000_000,
            }
        )
    return rows


def test_research_set_keeps_all_registrations_and_caps_punches():
    rows = _rows("a", 100) + _rows("b", 5)
    selected, summary = research_set.select(rows, max_punches=24)
    assert summary.registrations == 2  # every registration kept
    assert summary.punches == 24 + 5  # a capped, b untouched
    assert summary.capped_identities == 1


def test_research_set_spreads_punches_over_time():
    selected, _ = research_set.select(_rows("a", 100), max_punches=24)
    picked = [r["image_id"] for r in selected if r["role"] == "punch"]
    assert picked[0] == "a-p0"
    assert picked[-1] == "a-p99"


def test_research_set_is_deterministic():
    rows = _rows("a", 77) + _rows("b", 13)
    first, _ = research_set.select(rows)
    second, _ = research_set.select(list(reversed(rows)))
    assert first == second


def test_key_returned_at_creation_equals_key_read_later(tmp_path):
    """Regression: raw random keys lost edge bytes to strip() about 5% of the time."""
    for n in range(200):
        root = tmp_path / f"r{n}"
        created = pseudonymise.ensure_key(root, pseudonymise.PSEUDONYM_KEY)
        assert created == pseudonymise.ensure_key(root, pseudonymise.PSEUDONYM_KEY)


def test_raw_byte_key_is_refused(private):
    path = private / pseudonymise.SECRETS_DIR / pseudonymise.PSEUDONYM_KEY
    path.parent.mkdir(parents=True)
    path.write_bytes(bytes(range(32)) * 2)
    with pytest.raises(pseudonymise.KeyError_):
        pseudonymise.ensure_key(private, pseudonymise.PSEUDONYM_KEY)


def test_privacy_guard_recognises_a_denylisted_id(private):
    """End to end: the digests written here are the ones the commit guard checks."""
    from bharatface.privacy import guard

    for n in range(20):  # several keys, so an unlucky one cannot hide a mismatch
        root = private / f"k{n}"
        pseudonymise.write_guard_denylist(root, {"123456"})
        denylist = guard.IdDenylist.load(root)
        assert denylist is not None
        assert denylist.contains_known_id("employee 123456 was here")
        assert not denylist.contains_known_id("employee 654321 was here")


def test_distribution_sorts_its_input():
    """Regression: an unsorted input gave p75 below the median in 'catalog status'."""
    stats = research_set.distribution([9, 1, 5, 3, 7])
    assert stats["min"] == 1 and stats["max"] == 9
    assert stats["min"] <= stats["p25"] <= stats["median"] <= stats["p75"] <= stats["max"]
    assert research_set.distribution([]) == {}
