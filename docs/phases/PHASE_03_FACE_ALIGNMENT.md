# Phase 3 — Face alignment

**Status:** complete — awaiting owner approval for phase 4 (§10) · **Dates:** 2026-11-11 → 2026-11-12
**Plan:** `08_DEVELOPMENT_PLAN.md` §5, phase 3
**Contains no employee identifier, filename, photo or per-person value.** All
results are aggregate counts and distributions. No crop or employee photo was
ever opened by Claude Code; crops are checked by reading their PNG *header*
only (§4.7).

---

## 1. Objective and requirements

Detect and align **every eligible image exactly once** (decision A1, "align
once, embed many"), so that each recognition model in phase 4 reads small
112×112 crops instead of repeating the expensive detection step.

| # | Deliverable (plan §5, phase 3) | Status | Where |
|---|---|---|---|
| 1 | Detectors: SCRFD and YuNet behind one interface | done | `vision/detect.py`, §4.2 |
| 2 | Padded retry for tight registration crops (finding D1) | done | `detect_with_retry`, §4.3 |
| 3 | 112×112 five-point alignment | done | `vision/align.py`, §4.4 |
| 4 | Crop store | done | `crops/<pid>/…png`, §4.6 |
| 5 | Checkpoint / resume | done, and exercised on real data | `vision/alignment.py`, §4.5 |
| 6 | 3 workers within 4 GB | done, **measured** | §6.4 |
| 7 | Stage 3a: research set | **done** — 21,791 / 21,791 | §6.2 |
| 8 | Stage 3b: remaining images, resumable | **done** — 31,074 / 31,074 | §6.2 |
| + | Model registry with pinned hashes, `fetch` service | done | `vision/registry.py`, §4.1 |
| + | Integrity check of results and crops | done | `vision/report.py`, §4.7 |

---

## 2. Work performed, in order

1. Re-read the plan, decisions and licence register. Found the primary
   detector (`det_10g.onnx`, SCRFD-10G from InsightFace's `buffalo_l`) already
   on this machine, so it needed **no download**.
2. Added ONNX Runtime (decision A5's inference engine) and confirmed OpenCV 5
   provides YuNet's `FaceDetectorYN`.
3. Built the model registry. Before downloading anything, **pinned the
   SHA-256 values published by each source**: OpenCV's Git LFS pointer for YuNet
   and scikit-image's data registry for the test photo. Each download was
   therefore checked against a value the download itself did not produce.
4. Implemented SCRFD decoding, YuNet wrapping, padded retry, alignment and pose
   geometry; wrote 33 unit tests against hand-computed answers.
5. Built the resumable multi-process job, integrity checks and CLI; 19 job
   tests with real worker processes and fake detectors, 10 registry tests.
6. Ran real-model smoke tests on a public-domain photograph (now 10).
7. Ran a 600-image pilot (3 chunks) to measure speed and memory, then resumed
   from it into the full stage 3a, then stage 3b, on the real corpus in the
   no-network `lab` container.
8. Read the run logs and the results: found a telemetry start-up warning
   (§7, defect 4), fixed it, and verified the 3b log is clean.
9. Ran `align status`, `align check` and an aggregate-only outlier and
   permission audit (§6.3–6.6). Found that 26 people have no detectable face
   in their only registration photo; recorded as D-013 for the owner.
10. Raised test coverage of the new code (worker processes were not being
    measured; the CLI had no tests) and, while doing so, found and fixed a
    CLI error-handling gap (§7, defect 5). Added 11 CLI tests.

---

## 3. Architecture and data flow

```
  ~/bharatface-models (read-only)          catalog.parquet + research_set.parquet
  det_10g.onnx  yunet.onnx                        │ stage_items(): 3a = research set
        │  registry.require():                    │                3b = all other usable
        │  SHA-256 must match the pin             ▼
        ▼                               sorted by image_id → fixed chunks of 200
  ┌──────────────── spawn × 3 workers (1 thread each) ─────────────────┐
  │ for each image in the chunk:                                       │
  │   cv2.imread(dataset / rel_path)       dataset mounted READ-ONLY   │
  │   SCRFD.detect → nothing? → pad 50 % black border → detect again   │
  │   largest face = probe; record second face                         │
  │   Umeyama similarity → warp to 112×112 ArcFace template            │
  │   write crops/<pid>/<image_id>_scrfd.png   (600, folder 700)       │
  │   YuNet (stage 3a): detect, compare with SCRFD, write _yunet.png   │
  │   row: status, boxes, landmarks, pose, timings — no path, no id    │
  └────────────────────────────────────────────────────────────────────┘
        │ chunk finished → main process writes part-NNNNN.parquet atomically
        ▼
  alignment/3a/part-*.parquet  alignment/3b/part-*.parquet   meta.json (frozen)
        │ merge()
        ▼
  detections.parquet  ──►  align status (aggregates) · align check (integrity)
```

**Restart behaviour.** A part file exists only for a finished chunk. A rerun
skips those chunks and redoes any interrupted one, overwriting its crops.
`meta.json` freezes chunk size, image list and SCRFD hash; a mismatch is
refused, not mixed.

**What the job can and cannot touch.**

| Resource | Access |
|---|---|
| Raw dataset | read-only bind mount |
| Model weights | read-only bind mount; hash-verified before use |
| Private folder | read-write: `crops/`, `alignment/`, `detections.parquet`, `access.log` |
| Network | **none** (`network_mode: none`) |

---

## 4. Code walkthrough

New code: `src/bharatface/vision/` (`registry.py`, `models.yaml`,
`detect.py`, `align.py`, `alignment.py`, `report.py`) and
`src/bharatface/cli_vision.py`.

### 4.1 `registry.py` + `models.yaml` — no unvetted model is ever loaded

`models.yaml` (shipped inside the package) names each file with its SHA-256,
licence and source:

| Entry | Source | Hash pinned from |
|---|---|---|
| `scrfd_10g` (`det_10g.onnx`, 16.9 MB) | imported from the local `buffalo_l` pack | measured on the local copy (InsightFace publishes no per-file hash) |
| `yunet_2023mar` (232,589 bytes) | downloaded from OpenCV Zoo | **OpenCV's Git LFS pointer** (`oid sha256:8f2383e4…`) |
| `astronaut_png` (791,555 bytes) | downloaded from scikit-image v0.24.0 | **scikit-image's `_registry.py`** (`88431cd9…`) |

`require(models_root, name)` is the only way code obtains a model path. It
raises if the file is missing, unpinned or different from the pin. `install()`
copies a local file or downloads (https only, 400 MB cap, 120 s timeout) and
**deletes the file again if it fails its hash**. A truncated download, a
corrupted disk block or a substituted model therefore fails loudly instead of
producing subtly wrong detections.

`make models` runs `bharatface models fetch` in the **`fetch` service**: the
only container with both network access and a writable models folder, and one
that mounts neither the dataset nor the private folder. Nothing private can
leave through it.

### 4.2 `detect.py` — two detectors, one interface

Both return `Face(box, landmarks[5×2], score)` in the original image's pixel
coordinates, landmarks ordered image-left eye, image-right eye, nose,
image-left mouth corner, image-right mouth corner.

**SCRFD** (primary; its landmarks make the crops). The decoding is implemented
in NumPy rather than by installing `insightface` (A49), step by step as in the
reference code:

1. **Letterbox.** Scale the image to fit 640×640 keeping aspect ratio, put it
   in the top-left corner of a black square (`letterbox_size`). A 480×640
   punch photo fills the height at scale 1.0; a 160×160 registration is scaled
   ×4.
2. **Normalise.** `(pixel − 127.5) / 128`, BGR→RGB, one ONNX Runtime run on
   one thread.
3. **Decode.** The network returns nine tensors: a score, four box distances
   and ten landmark offsets for every anchor at strides 8, 16 and 32 (two
   anchors per grid cell: 12,800 + 3,200 + 800 for 640 px). `anchor_centers`
   computes each anchor's pixel centre; `distance_to_box` turns
   (left, top, right, bottom) distances into a box; `distance_to_points` turns
   offsets into landmarks. Only anchors scoring ≥ 0.5 are kept.
4. **Non-maximum suppression** at IoU 0.4, with the reference code's "+1"
   pixel-area convention so results match it exactly (a test proves the
   convention matters at the boundary).
5. **Map back** by dividing by the letterbox scale.

ONNX Runtime runs with one intra-op and one inter-op thread (finding: default
threading was 14× slower with several workers) and with **telemetry switched
off** (A57) in two ways: `ORT_DISABLE_TELEMETRY=1` is set *before* the
`onnxruntime` import (and in the image), and `disable_telemetry_events()` is
called. The first is the one that matters; see §7, defect 4.

**YuNet** (comparison, permissive MIT licence) wraps OpenCV's
`FaceDetectorYN`, which returns `x, y, w, h`, ten landmark coordinates and a
score per face.

### 4.3 Padded retry and the probe face

`detect_with_retry` runs the detector once. **Only if it finds nothing**, it
surrounds the image with a black border of half the longest side
(`pad_image`), detects again, and shifts the result back by the border width.
This is finding D1: in a tight registration photo the face touches every edge,
and the detector, trained on faces with context around them, misses it.

`select_primary` picks the **largest** box as the probe face, ties broken by
score: the plan's definition. One punch photo in six contains a second face
(E5), usually someone behind the employee; the full run measured 14.8 %. The
second face's area ratio and score are recorded for the phase-6 noise audit.

### 4.4 `align.py` — similarity transform onto the ArcFace template

Recognition models expect a 112×112 face with eyes, nose and mouth corners at
fixed template positions. `umeyama()` finds the **similarity transform**
(rotation + uniform scale + translation, no shear, no mirroring) that moves the
five detected points closest to the template in the least-squares sense. It
uses Umeyama's closed form via an SVD of the 2×2 cross-covariance, the same
estimator as scikit-image's `SimilarityTransform` that InsightFace's
`norm_crop` uses, so crops match what the models were trained on. `align()`
warps with that matrix; pixels from outside the source are **black**, as in
the reference.

Cheap by-products, computed from the five points with no extra image access:

| Covariate | Definition | Used for |
|---|---|---|
| `iod_px` | eye-to-eye distance in the original image | face size (RQ3, RQ7) |
| `roll_deg` | angle of the eye line | head tilt |
| `yaw_proxy` | nose offset from the eye midpoint, along the eye line, ÷ eye distance | head turn (0 frontal, about ±0.5 strong) |
| `face_frac` | box area ÷ image area | framing |
| `align_residual` | mean distance (crop pixels) between warped landmarks and template | a bad detection fits no face shape |
| `detectors_iou`, `detectors_nme` | box overlap and landmark distance ÷ eye distance between SCRFD and YuNet | detector agreement (RQ2) |

### 4.5 `alignment.py` — the resumable job

* `stage_items` selects a stage's images (3a: in the research set; 3b: every
  other *usable* image) and **sorts by image id**, which fixes the chunks.
* `run` freezes `meta.json` on first use (chunk size, image count, manifest
  hash, SCRFD hash) and refuses a later run whose layout differs.
* A pool of `max_workers` processes, **started with `spawn`** (§7, defect 1),
  each loads its models once (`_init_worker`), sets its umask to `077` and
  processes whole chunks (`_run_chunk`).
* One bad image never stops the run: an exception becomes
  `status = "error"` with the **exception type only** (a message could contain
  a path).
* The main process writes each finished chunk's `part-NNNNN.parquet`
  atomically (temp file + rename, mode 600). Progress goes to stderr as counts,
  rate, worker peak memory and ETA.
* `merge` concatenates all parts into `detections.parquet`.

Each result row has 36 columns: identity (pid, role, stage), status, image size,
SCRFD box/landmarks/score/face count, pose covariates, second-face data, YuNet
results and agreement, which crops were written, and timings (read, SCRFD,
YuNet, total). It holds **no path and no employee id**.

### 4.6 Crop store

`crops/<pid>/<image_id>_scrfd.png` (and `_yunet.png` in stage 3a), **lossless
PNG** (A53): JPEG would re-encode the pixels and shift every embedding
slightly. Files are mode 600 in 700 folders. Grouping by pid means `forget`
erases a person's crops by removing one folder. `forget` was also extended to
rewrite every alignment part file and `detections.parquet`.

### 4.7 `report.py` — statistics and integrity, without looking

`summarise` gives counts, rates and quantiles by role: face-found rate, rescue
by padding, multi-face rate, detector score, eye distance, roll, yaw, face
area, alignment residual, YuNet agreement and timings.

`check` verifies results and crops. It reads **only the first 26 bytes** of
each crop (PNG signature + IHDR header: width, height, colour type), so no
image is decoded or shown:

| Check | Problem if non-zero? |
|---|---|
| image ids unique across parts | yes |
| results outside their stage | yes |
| stage images without a result | note (normal while a stage is running) |
| rows claiming a crop whose file is missing or not a PNG | yes |
| crops that are not 112×112 RGB | yes |
| ok rows without a primary crop | yes |
| crop folders for an uncatalogued pid | yes |
| orphan crops, unfinished temp files | note |
| processing errors | note |

### 4.8 CLI

| Command | What it does |
|---|---|
| `models list` / `models verify` | manifest with hash verification |
| `models fetch [--import-root]` | import local copies, download the rest (used by `make models`) |
| `align run --stage 3a\|3b [--workers] [--max-chunks] [--yunet crops\|detect\|off]` | process every unfinished chunk |
| `align status [--stage]` | progress per stage + aggregate results |
| `align check` | integrity; exits 1 on any problem |

Every command appends to `access.log` and prints aggregates only.

**Errors.** Expected failures — a missing or tampered model, a changed chunk
layout, an unloadable key — derive from one base class, `BharatFaceError`
(`src/bharatface/errors.py`). `cli.main` catches it together with `OSError` and
`ValueError` and prints **one redacted line** with exit code 1, never a
traceback (§7, defect 5).

---

## 5. Files

| Kind | Files |
|---|---|
| **New, library** | `src/bharatface/vision/{__init__,registry,detect,align,alignment,report}.py`, `src/bharatface/vision/models.yaml`, `src/bharatface/cli_vision.py`, `src/bharatface/errors.py` |
| **New, tests** | `tests/test_vision_maths.py` (33), `test_vision_registry.py` (10), `test_alignment_job.py` (19), `test_cli_vision.py` (11), `test_vision_models.py` (10, real weights), `test_repo_hygiene.py` (2) |
| **New, docs** | this file |
| **Modified, code** | `cli.py` (vision commands; `BharatFaceError` caught and redacted) · `config.py`, `defaults.yaml` (`models_root`, `BF_MODELS_ROOT`) · `privacy/forget.py` (alignment parts, detections, crops) · `privacy/access_log.py`, `data/pseudonymise.py` (errors derive from `BharatFaceError`) · `backend/.../private/system.py` (phase 3) · `frontend/src/data/phases.js`, `phases.test.js` (phase 3 done) · `tests/conftest.py` (clears `BF_MODELS_ROOT`) |
| **Modified, build** | `compose.yaml` (`lab` gets the models folder read-only; new `fetch` and `test-vision` services) · `Makefile` (`models`, `models-root`, `test-vision`) · `docker/python.Dockerfile` (`ORT_DISABLE_TELEMETRY=1`) · `pyproject.toml` (`onnxruntime`, package data, coverage of worker processes) · `requirements.lock` (`onnxruntime 1.31.1`, `flatbuffers`, `protobuf`) · `.env.example` · **`.gitignore`** (§7, defect 6) |
| **Modified, docs** | `03_ARCHITECTURE.md`, `04_DECISIONS.md` (licences, A49–A58), `DATA_DECISION_LOG.md` (D-013, D-014), `07_STATUS.md`, `08_DEVELOPMENT_PLAN.md`, `README.md` |
| **Outside the repository** | `~/bharatface-models/` (3 verified files, mode 700) · in `~/bharatface-private/`: `alignment/3a`, `alignment/3b` (265 part files + `meta.json`), `detections.parquet`, `crops/` |
| **Raw dataset** | **not modified.** Mounted read-only in every run |

---

## 6. Results and verification

All numbers below come from `align status`, `align check` and one
aggregate-only audit script run inside the no-network `lab` container. The
assistant saw counts only.

### 6.1 Test suites

| Suite | Result |
|---|---|
| ruff lint + format | clean, 77 files (63 linted Python sources; see defect 6) |
| Python tests in Docker (`make test`) | **281 passed, 10 skipped** (the real-weight tests, which need the models mount), coverage **93 %** |
| Python tests natively (`-W error::DeprecationWarning`) | **291 passed** (weights available natively) |
| Real-weight tests (`make test-vision`, weights read-only, no network) | **10 passed** |
| Frontend (`vitest`, inside `make test`) | **26 passed** |
| Repository hygiene (native, needs Git) | 2 passed; shown to fail on the old `.gitignore` (17 files hidden) |
| Privacy guard over the whole folder, real-ID denylist active | **passed, 125 files, 0 findings** |

Python tests went from 206 (end of phase 2) to **291**: 85 new. Coverage of the
new modules: `alignment.py` 95 %, `report.py` 97 %, `cli_vision.py` 98 %,
`align.py` 89 %, `registry.py` 83 % (download code, deliberately not run in
tests), `detect.py` 73 % in the model-free container (its model paths run in
`make test-vision`).

### 6.2 The runs

| Run | Images | Chunks | Wall time | Rate | Peak memory per worker | Result |
|---|---|---|---|---|---|---|
| Pilot (stage 3a, `--max-chunks 3`) | 600 | 3 of 109 | ≈ 2.3 min | 4.4 img/s | 279 MB | stopped as asked |
| Stage 3a, **resumed** from the pilot | 21,191 | 106 | **63 min** | 5.6 img/s | 385 MB | complete, 0 errors |
| Stage 3b | 31,074 | 156 | **74 min** | 7.0 img/s | 261 MB | complete, 0 errors |
| **Total** | **52,865** | 265 | **≈ 2 h 20 min** | | | every usable image once |

Three workers, one thread each. The resume was real: the 3a run reported
"3 chunks done before this run" and processed exactly the other 106. Stage 3b
is faster because YuNet is off there (A54) and it holds no upscaled
registration photos.

### 6.3 What was found

| | Punch photos | Registration photos |
|---|---|---|
| Images | 51,071 | 1,794 |
| Face found (SCRFD) | **51,070 (≈ 100 %)** | **1,768 (98.6 %)** |
| No face | 1 | **26** (D-013) |
| Found **only after the padded retry** | 6 | **1,689 (95.5 %)** |
| More than one face | 14.8 % | 0.3 % |
| Detector score, median (p5–p95) | 0.84 (0.75–0.90) | 0.69 (0.62–0.78) |
| Eye distance, median px (p5–p95) | 72 (37–109) | 81 (74–86) |
| Roll, median abs. degrees (p95) | 2.8 (11.0) | 2.1 (8.0) |
| Yaw proxy, median abs. (p95) | 0.03 (0.14) | 0.02 (0.08) |
| Face area ÷ image area, median | 0.10 | 0.94 |
| Alignment residual, median px (p95) | 1.8 (3.7) | 6.1 (7.4) |

**Reading the table.**

* **Finding D1 holds at full scale.** Without the padded retry, only 79 of
  1,794 registration photos (4.4 %) would have produced a face. With it,
  98.6 % do. This one rule decides whether registration-based enrolment
  works at all.
* The 26 registration failures matter more than their percentage suggests:
  each of those people has **only one** registration photo, so 26 identities
  have no aligned registration. Recorded as **D-013** with options for the
  owner; YuNet finds a face in 13 of them.
* Registration photos are tightly cropped (the face fills 94 % of the image)
  and are upscaled from about 160 px, which explains their lower detector
  score and higher alignment residual. The residual is still far below the
  scrambled-landmark level measured in tests (≈ 12 px).
* Punch photos have a much wider spread of face size and pose. That spread is
  what the quality study (phase 8) needs.

### 6.4 Speed and memory, against the plan

| Quantity | Plan estimate | Measured |
|---|---|---|
| Stage 3a | ~10 h | **63 min** (+ 2.3 min pilot) |
| Stage 3b | ~15 h | **74 min** |
| Peak memory, 3 workers | within 4 GB | ≤ 3 × 385 MB ≈ **1.2 GB** |
| SCRFD per image, median (p95) | — | 342 ms (908 ms) |
| YuNet per image, median | — | 19 ms |
| Image read, median | — | 4.5 ms |

The plan's estimates were scaled from a 5-worker phase-0 run whose threading
was not yet tuned (one thread per process). They are superseded.

### 6.5 Detector agreement (stage 3a, both detectors)

| | Punch (19,997) | Registration (1,794) |
|---|---|---|
| Both found a face | 19,996 | 1,768 |
| Only YuNet found one | 1 | 13 |
| Only SCRFD found one | 0 | 0 |
| Same face (box IoU ≥ 0.5) | **99.4 %** | **99.9 %** |
| Box IoU, median | 0.92 | 0.86 |
| Landmark distance ÷ eye distance, median (p95) | 0.077 (0.135) | 0.086 (0.141) |

On 116 images the two detectors chose different faces. These are in the
multi-face photos and are part of the phase-6 audit input (D-014).

### 6.6 Integrity and the crop store

`align check`: **overall ok, 0 problems, 0 notes** across all 12 checks
(unique ids, nothing missing or extra in either stage, every claimed crop
present and a 112×112 RGB PNG, every `ok` row has its crop, no orphans, no
leftover temp files, no folder for an unknown identity, no processing errors).

Aggregate audit of the private folder:

| Item | Value |
|---|---|
| Crop files | **74,616** = 52,838 SCRFD + 21,778 YuNet: exactly the number the table claims |
| Crop folders | 1,797 identities (+ the root) |
| Files or folders readable by group or others | **0** |
| `detections.parquet` | 52,865 rows, mode 600, 8.3 MB |
| Disk | crops 1.6 GB, part files 11 MB; 135 GB free |

### 6.7 Unusual alignments (counts only; D-014)

| Flag | Punch | Registration |
|---|---|---|
| Eye distance < 20 px | 240 | 1 |
| Roll > 30° (of which > 90°) | 77 (9) | 0 |
| Yaw proxy > 0.5 | 177 | 0 |
| Alignment residual > 8 px | 129 | 23 |
| **Any of the above** | **398 (0.78 %)** | **24 (1.4 %)** |
| Second face > 50 % of the largest (> 80 %) | 612 (131) | 0 |

Nothing was removed. A roll above 90° means an upside-down photo or a wrong
detection; a tiny eye distance means a background face or a false positive.
These rows go to the human review in phase 6, where an authorised person looks
at them in the secure interface. Picking thresholds now, before anyone has
looked, would be guesswork.

### 6.8 Security and privacy verification

| Control | Evidence |
|---|---|
| No network during detection | every run in `lab` (`network_mode: none`) |
| Dataset untouched | read-only mount; the job only opens files for reading |
| Weights verified | `registry.require` checks SHA-256 before every run; YuNet and the test photo were checked against hashes published by their sources |
| Telemetry off | `ORT_DISABLE_TELEMETRY=1` in code and image; 3b log has **0** telemetry lines (3a had 3, see defect 4); test checks no telemetry message and nothing written to `$HOME` |
| Crops owner-only | worker umask 077; audit: 0 group/other-readable entries |
| No identifier in output | `test_no_align_command_prints_an_identifier` scans stdout and stderr of every vision command for employee ids, pids, file names and the three root paths |
| Errors redacted | `BharatFaceError` now caught by the redacting handler (defect 5), with regression tests |
| Erasure covers phase 3 | `forget` removes the person's alignment rows, `detections.parquet` rows and crop folder (tested) |
| Access log | `align-run-start/end`, `align-status`, `align-check` entries written (tested) |
| Commit guard | 125 files, 0 findings, real-ID denylist active |

---

## 7. Defects found and fixed

| # | Defect | How found | Fix | Guarded by |
|---|---|---|---|---|
| 1 | Worker pool used `fork`, which Python 3.12 warns can **deadlock** when the parent already runs threads (PyArrow does) | `DeprecationWarning` in the job tests | pool started with `spawn`; workers load their models in `_init_worker` | tests run with `-W error::DeprecationWarning` |
| 2 | A real-face test used a guessed residual limit (3 px); a real face measured 4.6 px | real-weight test failed | bound made relative: < ¼ of the template eye distance and < half the scrambled-landmark residual | `test_alignment_of_a_real_face` |
| 3 | OpenCV printed a backend log line per worker | pilot log | OpenCV log level set to ERROR in workers | pilot / 3b logs clean |
| 4 | ONNX Runtime still printed "Failed to persist telemetry device ID" once per worker in the 3a run. `disable_telemetry_events()` runs **after** the runtime environment starts, and start-up already initialises telemetry. Nothing could leave (no network), but the policy is "nothing is sent anywhere" | reading the 3a log | found the `ORT_DISABLE_TELEMETRY` switch in the runtime library; verified in a read-only, offline container that it removes the message; set it before the import and in the image | new test: a fresh process with `$HOME` in a temp folder prints no telemetry message and writes nothing; 3b log 0 lines |
| 5 | `ModelError`, `AlignmentError` (and phase 2's `KeyError_`, `AccessLogError`) derive from `RuntimeError`, which the CLI's redacting handler did not catch: a missing model or a changed chunk size ended in a **raw traceback** whose message bypassed path redaction | writing the CLI tests | new `BharatFaceError` base class, caught and redacted by `cli.main` | `test_missing_weights_are_a_clean_error`, `test_a_changed_chunk_layout_is_a_clean_error` |
| 6 | **`.gitignore` hid source code.** The bare rules `data/` and `private/` match at any depth, so `src/bharatface/data/` (the **whole phase-2 data layer**), `frontend/src/data/` and `backend/.../routers/private/` were ignored — **17 files never committed**. A clone of the repository would not run. Side effect: ruff honours `.gitignore` inside a Git repository, so since `git init` it had also **stopped linting** those folders (one import-order issue surfaced and was fixed) | `git status` (read-only) while listing this phase's files | three explicit exceptions for those source folders; the broad rules stay, so stray data folders anywhere are still ignored. The privacy guard already scanned these files (it walks the folder, not Git) | `test_repo_hygiene.py`: no source file ignored; stray `data/`, `private/`, `crops/`, `runs/` still ignored |
| 7 | Test coverage did not measure code running in worker processes, so `alignment.py` showed 62 % | coverage report | coverage `concurrency = multiprocessing`, `parallel`, `sigterm` | `alignment.py` now 95 % |

Defect 6 is a phase-1 defect (my `.gitignore`); it is fixed here because it
affects what you commit. §11 includes a check that the files are now staged.

---

## 8. Limitations

1. **SCRFD's licence is non-commercial research only** (InsightFace model
   terms). Fine for this internal study; a production system needs a
   permissively licensed detector or a commercial licence. YuNet (MIT) was run
   on stage 3a for exactly this comparison, and agrees on 99.4–99.9 % of faces.
2. **Detector settings are the reference defaults** (640 px input, score 0.5,
   NMS 0.4), not tuned on this data. Tuning on the research set would leak into
   the evaluation; any change is a phase-4+ decision on the validation split.
3. **YuNet results exist only for stage 3a** (A54). Detector agreement on the
   other 31,074 images is not measured.
4. **The probe is "largest face".** In 612 punch photos a second face is more
   than half that size; the rule can pick the wrong person there. Measured,
   flagged, not corrected (D-014, phase 6).
5. **Pose values are landmark proxies**, not a pose estimator; the yaw proxy
   is unitless. Pixel-based quality (blur, exposure) is not measured yet (A58,
   phase 8).
6. **Alignment correctness is checked statistically, not visually.** The
   assistant never looks at a crop; the residual, the detector agreement and
   the header checks are the evidence. Visual review is phase 6.
7. **Duplicates are still byte-level only** (phase 2). Re-saved or re-encoded
   copies of a photo are not detected; embeddings in phase 4 make that possible.

---

## 9. Owner decisions pending

| # | Decision | Recommendation | Blocks |
|---|---|---|---|
| 1 | **D-013:** the 26 people with no detectable registration face | decide after phase 4 shows how well option (a) — YuNet crops for 13 of them — works; until then count them as enrolment failures | nothing in phase 4 |
| 2 | Confirm D-014 (keep and flag unusual alignments) | confirm | nothing |
| 3 | Phase 2's three open items (`employee_images_batch_5`, the 18 unique PNGs, the automatic decisions) | unchanged; see `PHASE_02_DATA_LAYER.md` §9 | nothing |
| 4 | `frontend/.env.demo` and `.env.private` are excluded in your local `.git/info/exclude`. They hold no secrets (mode and an empty API URL), but `compose.yaml` mounts them, so a fresh clone cannot start the web services without them | commit them, or document that they must be created | a clean clone |

---

## 10. How to run

```bash
make build
make models                                   # once: import/download weights, verify SHA-256
make test-vision                              # real-weight smoke tests, no network, no data
make lab CMD="align run --stage 3a"           # ~65 min; Ctrl-C safe, rerun resumes
make lab CMD="align run --stage 3b"           # ~75 min
make lab CMD="align status"                   # progress + aggregate results
make lab CMD="align check"                    # integrity; exits 1 on any problem
make lab CMD="models verify"
```

Options: `--max-chunks N` (stop early, resumable), `--workers N` (1–3),
`--yunet crops|detect|off`.

---

## 11. Git commands for the owner

**Claude Code ran no Git command that changes anything** — no `add`, `commit`
or `push`; only `git status` and `git check-ignore` (read-only) to find
defect 6. Your repository has one commit (`Phase 1: foundation`), which, because
of defect 6, does **not** contain the phase-2 data layer. The commit below adds
it together with phase 3.

```bash
cd ~/Desktop/BharatFace-1800

# 1. the hook must be active (real-ID denylist behind it)
git config core.hooksPath .githooks

# 2. stage everything and confirm the previously hidden source folders are in
git add -A
git status --short
git status --short -- src/bharatface/data frontend/src/data backend/bharatface_api/routers/private
#    -> must list 17 files marked "A": 12 + 3 + 2
git ls-files --cached --others --exclude-standard | grep -E '\.(parquet|png|jpe?g|onnx|npy)$'
#    -> must print nothing
.venv/bin/python -m bharatface.privacy.guard --staged   # must say "passed ... ID denylist active"

# 3. commit
git commit -m "Phase 3: face alignment; add data-layer sources hidden by .gitignore

Detect and align every usable image once (52,865): SCRFD-10G via ONNX
Runtime with a padded retry for tight registration crops, YuNet for
comparison on the research set, Umeyama alignment to 112x112 ArcFace
crops, resumable chunked job with spawned workers, integrity checks and
CLI. Model registry pins weights to independently published SHA-256s.

Real run: 3a 21,791 + 3b 31,074 images in about 2 h 20 min, 0 errors,
peak 385 MB per worker. Faces found in 99.9 % of punches and 98.6 % of
registrations (95.5 % of these only after padding). align check: 0
problems. 26 identities lack a detectable registration face (D-013).

Fixes: .gitignore 'data/' and 'private/' rules hid 17 source files
(including the whole phase-2 data layer) from Git; library errors now
reach the CLI's redacting handler; ONNX Runtime telemetry disabled
before start-up. 291 Python tests (85 new) and 26 frontend tests pass.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"

git show --stat HEAD

# 4. push only when you decide to (the GitHub repository must be private)
# git push origin main
```

Before any push, the governance checklist in `06_GOVERNANCE.md` applies.

---

## 12. Status and next phase

Phase 3 is complete. Every usable image was detected and aligned once, the
results and all 74,616 crops pass the integrity check, the run resumed
correctly from a stop, and it took about 2 h 20 min instead of the estimated
25 h.

**Phase 4 — embeddings, metrics and pretrained benchmark** (not started; waits
for your approval). Per plan §5: extend the model registry with the
recognition models (`buffalo_l`'s ArcFace, SFace; EdgeFace only if its weight
terms allow), compute embeddings from the stored crops (no detection again)
into an embedding store, implement protocols P1–P3, the metrics library and the
identity bootstrap, and write the benchmark report on the **validation**
split. `buffalo_l` is already on this machine; any other weights get a licence
check and a pinned hash, and you approve the download first. Phase 4's numbers
also inform D-013.
