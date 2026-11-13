"""Recall of the audit on the QA reviewers' labels (RQ5's first metric).

The QA sheets (phase 2) hold one category per reviewer comment. Three
categories describe an *identity* problem the audit is meant to find:

* ``wrong_person``      - a photo of someone else in the folder;
* ``multiple_faces``    - more than one person on the photo (the probe face may
                          be the wrong one);
* ``duplicate_folder``  - the same person under two folders.

``blur``, ``dark``, ``occlusion``, ``no_face`` and ``other`` are quality
complaints, not identity problems; their "recall" is reported only as a
contrast (a high value there would mean the audit flags poor photos, not wrong
people).

Recall = share of labelled identities (in the audited splits) that the audit
flagged. Rates over fewer than 10 identities are not reported (governance
rule 4); such groups show only "<10".
"""

from __future__ import annotations

from typing import Any

import pyarrow as pa

from .audit import people

IDENTITY_PROBLEMS = ("wrong_person", "multiple_faces", "duplicate_folder")
MIN_GROUP = 10


def _rate(hit: int, total: int) -> float | None:
    return round(hit / total, 4) if total >= MIN_GROUP else None


def wilson(hit: int, total: int, z: float = 1.959964) -> dict[str, float] | None:
    """95 % Wilson score interval for a proportion; None below 10 identities.

    Each labelled identity is one independent trial here (one flag per person),
    so a binomial interval is appropriate; it stays sensible near 0 and 1,
    unlike the normal approximation.
    """
    if total < MIN_GROUP:
        return None
    p = hit / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * ((p * (1 - p) / total + z * z / (4 * total * total)) ** 0.5) / (1 + z * z / total)
    return {"low": round(centre - half, 4), "high": round(centre + half, 4)}


def recall(identities: pa.Table, qa: pa.Table) -> dict[str, Any]:
    audited = {r["pid"]: r for r in identities.to_pylist()}
    by_pid: dict[str, set[str]] = {}
    for r in qa.to_pylist():
        if r["pid"] and r["pid"] in audited:
            by_pid.setdefault(r["pid"], set()).add(r["category"])

    def group(pids: set[str]) -> dict[str, Any]:
        judged = {p for p in pids if audited[p]["judged"]}
        flagged = {p for p in judged if audited[p]["flagged"]}
        return {
            "identities": people(len(judged)),
            "flagged": people(len(flagged)),
            "recall": _rate(len(flagged), len(judged)),
            "recall_ci95": wilson(len(flagged), len(judged)),
        }

    problem = {p for p, cats in by_pid.items() if cats & set(IDENTITY_PROBLEMS)}
    quality_only = {p for p, cats in by_pid.items() if not cats & set(IDENTITY_PROBLEMS)}
    unlabelled = {p for p, r in audited.items() if p not in by_pid}
    categories = sorted({c for cats in by_pid.values() for c in cats})
    return {
        "labelled_identities_in_audited_splits": people(len(by_pid)),
        "identity_problem_labels": group(problem),
        "quality_only_labels": group(quality_only),
        "unlabelled_identities": group(unlabelled),
        "by_category": {
            c: group({p for p, cats in by_pid.items() if c in cats}) for c in categories
        },
        "note": "test-split identities are excluded until phase 11",
    }
