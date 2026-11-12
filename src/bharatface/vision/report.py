"""Aggregate statistics and integrity checks over alignment results.

Everything here reads the result tables and, for the integrity check, the
first 26 bytes of each crop file (the PNG signature and header, which hold the
width, height and colour type). No crop is decoded and no image is shown, so
these commands are safe to run from the AI assistant.
"""

from __future__ import annotations

import struct
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa

from .align import CROP_SIZE
from .alignment import CROPS_DIR, Item, crop_path

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
PNG_RGB = 2


def _quantiles(values: Sequence[float]) -> dict[str, float]:
    clean = sorted(v for v in values if v is not None)
    if not clean:
        return {}
    n = len(clean)

    def q(p: float) -> float:
        return round(float(clean[min(n - 1, int(p * n))]), 3)

    return {
        "n": n,
        "min": round(float(clean[0]), 3),
        "p05": q(0.05),
        "p25": q(0.25),
        "median": q(0.5),
        "p75": q(0.75),
        "p95": q(0.95),
        "max": round(float(clean[-1]), 3),
    }


def _rate(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def summarise(table: pa.Table) -> dict[str, Any]:
    """Counts, rates and distributions, by role. Contains no identifier."""
    rows = table.to_pylist()
    out: dict[str, Any] = {"images": len(rows)}
    status: dict[str, int] = {}
    errors: dict[str, int] = {}
    for row in rows:
        status[row["status"]] = status.get(row["status"], 0) + 1
        if row["error_type"]:
            errors[row["error_type"]] = errors.get(row["error_type"], 0) + 1
    out["status"] = dict(sorted(status.items()))
    out["error_types"] = dict(sorted(errors.items()))

    by_role: dict[str, Any] = {}
    for role in ("punch", "registration"):
        subset = [r for r in rows if r["role"] == role]
        readable = [r for r in subset if r["status"] in ("ok", "no_face")]
        found = [r for r in readable if r["scrfd_found"]]
        rescued = [r for r in found if r["scrfd_padded"]]
        multi = [r for r in found if (r["scrfd_n_faces"] or 0) > 1]
        yunet_run = [r for r in readable if r["yunet_run"]]
        yunet_found = [r for r in yunet_run if r["yunet_found"]]
        yunet_rescued = [r for r in yunet_found if r["yunet_padded"]]
        both = [r for r in yunet_run if r["scrfd_found"] and r["yunet_found"]]
        by_role[role] = {
            "images": len(subset),
            "face_found_rate": _rate(len(found), len(readable)),
            "no_face": len(readable) - len(found),
            "found_only_after_padding": len(rescued),
            "found_only_after_padding_rate": _rate(len(rescued), len(found)),
            "more_than_one_face_rate": _rate(len(multi), len(found)),
            "detector_score": _quantiles([r["scrfd_score"] for r in found]),
            "inter_ocular_px": _quantiles([r["iod_px"] for r in found]),
            "abs_roll_deg": _quantiles(
                [abs(r["roll_deg"]) for r in found if r["roll_deg"] is not None]
            ),
            "abs_yaw_proxy": _quantiles(
                [abs(r["yaw_proxy"]) for r in found if r["yaw_proxy"] is not None]
            ),
            "face_area_fraction": _quantiles([r["face_frac"] for r in found]),
            "alignment_residual_px": _quantiles([r["align_residual"] for r in found]),
            "second_face_area_ratio": _quantiles(
                [r["second_area_ratio"] for r in multi if r["second_area_ratio"] is not None]
            ),
            "yunet": {
                "images_run": len(yunet_run),
                "face_found_rate": _rate(len(yunet_found), len(yunet_run)),
                "found_only_after_padding": len(yunet_rescued),
                "both_detectors_found": len(both),
                "only_scrfd_found": sum(
                    1 for r in yunet_run if r["scrfd_found"] and not r["yunet_found"]
                ),
                "only_yunet_found": sum(
                    1 for r in yunet_run if r["yunet_found"] and not r["scrfd_found"]
                ),
                "primary_box_iou": _quantiles([r["detectors_iou"] for r in both]),
                "landmark_nme": _quantiles([r["detectors_nme"] for r in both]),
                "same_face_rate": _rate(
                    sum(1 for r in both if (r["detectors_iou"] or 0) >= 0.5), len(both)
                ),
            },
        }
    out["by_role"] = by_role
    out["ms_per_image"] = {
        "read": _quantiles([r["ms_read"] for r in rows]),
        "scrfd": _quantiles([r["ms_scrfd"] for r in rows]),
        "yunet": _quantiles([r["ms_yunet"] for r in rows if r["yunet_run"]]),
        "total": _quantiles([r["ms_total"] for r in rows]),
    }
    return out


# --------------------------------------------------------------------- integrity


def png_header(path: Path) -> tuple[int, int, int] | None:
    """(width, height, colour type) from a PNG's header, without decoding it."""
    try:
        with path.open("rb") as handle:
            head = handle.read(26)
    except OSError:
        return None
    if len(head) < 26 or head[:8] != PNG_SIGNATURE or head[12:16] != b"IHDR":
        return None
    width, height = struct.unpack(">II", head[16:24])
    return width, height, head[25]


def check(
    private_root: Path,
    table: pa.Table,
    expected: dict[str, Sequence[Item]],
    known_pids: set[str],
) -> dict[str, Any]:
    """Integrity of results and crops. ``expected`` maps stage → its item list."""
    rows = table.to_pylist()
    results: list[dict[str, Any]] = []

    def add(name: str, count: int, detail: str, *, problem_if_nonzero: bool = True) -> None:
        verdict = "ok" if count == 0 else ("problem" if problem_if_nonzero else "note")
        results.append({"check": name, "verdict": verdict, "count": count, "detail": detail})

    ids = [r["image_id"] for r in rows]
    add("image_ids_unique", len(ids) - len(set(ids)), "result rows sharing an image id")

    for stage, items in expected.items():
        wanted = {i.image_id for i in items}
        have = {r["image_id"] for r in rows if r["stage"] == stage}
        add(
            f"stage_{stage}_missing",
            len(wanted - have),
            f"images of stage {stage} without a result (0 when the stage is complete)",
            problem_if_nonzero=False,
        )
        add(f"stage_{stage}_unexpected", len(have - wanted), f"results not in stage {stage}")

    missing_crop = bad_crop = 0
    for row in rows:
        for detector in ("scrfd", "yunet"):
            if not row[f"crop_{detector}"]:
                continue
            header = png_header(crop_path(private_root, row["pid"], row["image_id"], detector))
            if header is None:
                missing_crop += 1
            elif header != (CROP_SIZE, CROP_SIZE, PNG_RGB):
                bad_crop += 1
    add("crops_present", missing_crop, "rows that claim a crop whose file is missing or not a PNG")
    add("crops_112x112_rgb", bad_crop, "crops that are not 112x112 RGB")

    ok_without_crop = sum(1 for r in rows if r["status"] == "ok" and not r["crop_scrfd"])
    add("ok_rows_have_crops", ok_without_crop, "rows marked ok without a primary crop")

    claimed = {
        crop_path(private_root, r["pid"], r["image_id"], d).name
        for r in rows
        for d in ("scrfd", "yunet")
        if r[f"crop_{d}"]
    }
    orphan = stray_tmp = unknown_pid = 0
    crops_root = private_root / CROPS_DIR
    if crops_root.is_dir():
        for folder in crops_root.iterdir():
            if not folder.is_dir():
                continue
            if folder.name not in known_pids:
                unknown_pid += 1
            for file in folder.iterdir():
                if file.name.endswith(".tmp.png"):
                    stray_tmp += 1
                elif file.name not in claimed:
                    orphan += 1
    add(
        "orphan_crops",
        orphan,
        "crop files with no result row (normal only while a chunk is being redone)",
        problem_if_nonzero=False,
    )
    add(
        "unfinished_crop_writes",
        stray_tmp,
        "temporary crop files left by an interruption",
        problem_if_nonzero=False,
    )
    add(
        "crop_folders_for_unknown_identities",
        unknown_pid,
        "crop folders whose pid is not catalogued",
    )

    errors = sum(1 for r in rows if r["status"] == "error")
    add("processing_errors", errors, "images that raised an exception", problem_if_nonzero=False)

    problems = sum(1 for r in results if r["verdict"] == "problem")
    notes = sum(1 for r in results if r["verdict"] == "note")
    overall = "problem" if problems else ("note" if notes else "ok")
    return {"overall": overall, "problems": problems, "notes": notes, "checks": results}
