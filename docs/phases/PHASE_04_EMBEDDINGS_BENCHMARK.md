# Phase 4 — Embeddings, metrics and pretrained benchmark

**Status:** complete — awaiting owner approval for the next phase (§12) · **Date:** 2026-11-12
**Plan:** `08_DEVELOPMENT_PLAN.md` §5, phase 4 · research plan `02_RESEARCH_PLAN.md`
**Contains no employee identifier, filename, photo, embedding or per-person
value.** Every result is an aggregate over at least 10 people; smaller counts
are written as "<10". No crop or photo was opened by Claude Code.

---

## 1. Objective and requirements

**Trustworthy numbers for off-the-shelf face recognition models** on this
corpus: how often does a pretrained model miss the right person, or accept the
wrong one, and how sure are we of that number?

"Trustworthy" is made concrete by the research plan:

* the numbers come from **frozen protocols** (the exact comparisons are fixed
  and hashed before any score is computed);
* every rate has a **95 % interval from an identity bootstrap**, because
  comparisons of one person are correlated;
* failures before matching (no face found, nothing to enrol) are **counted,
  not hidden**;
* metric code is **tested against hand-computed answers**;
* everything is measured on the **validation** split; the test split stays
  closed until phase 11.

| # | Deliverable (plan §5, phase 4) | Status | Where |
|---|---|---|---|
| 1 | Model registry: `buffalo_l`, SFace; EdgeFace if its terms allow | done; EdgeFace **deferred** (owner decision) | `models.yaml`, `vision/embed.py`, §4.1–4.2 |
| 2 | Embedding store | done | `store/embeddings.py`, `vision/embedding.py`, §4.3–4.4 |
| 3 | Protocols P1–P3 | done, frozen for `val` | `protocols/build.py`, §4.5 |
| 4 | Metrics library | done, tested against hand-computed answers | `metrics/`, §4.6–4.7 |
| 5 | Identity bootstrap | done, paired | `metrics/bootstrap.py`, §4.8 |
| 6 | Benchmark report on **val** | **done** — 3 pipelines, 357 identities | `benchmark.py`, §4.9, §6 |

Owner decisions taken at the start of this phase (2026-11-12):

| Question | Answer |
|---|---|
| May SFace (Apache 2.0, ~37 MB) be downloaded? | **Yes** |
| EdgeFace (PyTorch weights, terms unchecked)? | **Deferred** |

---

## 2. Work performed, in order

1. Re-read the plan, research plan and decisions; listed what phase 4 must
   produce and what it must not touch (the test split).
2. Asked the owner about the one download (SFace) and EdgeFace.
3. Pinned SFace's SHA-256 from **OpenCV's own Git LFS pointer** before
   downloading it, re-read its Apache 2.0 licence, and measured the local
   ArcFace file's hash (InsightFace publishes none).
4. Inspected the ArcFace graph to settle its input normalisation (§4.2) and
   measured its speed: **~446 ms per image on one thread**, with no gain from
   batching on this CPU.
5. Installed both models with `make models`: ArcFace imported from the local
   pack, SFace downloaded by the `fetch` service; all five manifest files
   verified.
6. Wrote the recognition wrappers, the embedding store and the resumable
   embedding job.
7. Wrote the protocol builder, the metrics library, the bootstrap and the
   benchmark, then the CLI and `forget` extensions.
8. Tested: metrics against hand-computed cases and brute force, protocols and
   benchmark on a synthetic world with known answers, the job with real worker
   processes, real-model smoke tests on the public-domain photo.
9. Froze the `val` protocols on the real catalogue, embedded the research set
   with three pipelines, and ran the benchmark (§6).

---

## 3. Architecture and data flow

```
 crops/<pid>/<image_id>_scrfd.png ──┐        catalog + research_set + splits
 crops/<pid>/<image_id>_yunet.png ──┤                 │
 (phase 3, 112×112, lossless)       │                 │ protocols build --split val
                                    │                 ▼  (test refused)
       embed run --model M --crops C│        protocols/val/P1.parquet  probes + references
       spawn × 3 workers, 1 thread  │                     P2.parquet  punches + IST day
       model loaded once per worker │                     P3.parquet  probes + gallery, mated flag
                                    ▼                     meta.json   SHA-256 per list
 embeddings/M__C/parts/part-*.{npy,parquet}   (resumable)          │
                    │ all chunks done → finalize                   │
                    ▼                                              │
 embeddings/M__C/vectors.npy (float16, unit rows) + index.parquet  │
                    │                                              │
                    └───────────────┬──────────────────────────────┘
                                    ▼  benchmark run --split val
              per pipeline: look up vectors → FTA / FTE → cosine scores
              P1: probe × identity templates   P2: punch × punch (different days)
              P3: probe × gallery identities (open set)
                                    │
                                    ▼  identity bootstrap, 1,000 replicates, same for all
              runs/benchmark-val-<time>/metrics.json + report.md   (aggregates only)
```

Three pipelines are benchmarked (A62):

| Pipeline | Detector | Model | Licence of the pair | Question it answers |
|---|---|---|---|---|
| `arcface_r50@scrfd` | SCRFD-10G | ArcFace R50 (`buffalo_l`) | research only | the baseline (A3) |
| `sface@scrfd` | SCRFD-10G | SFace | detector research only | cost of a permissive *model* on identical crops |
| `sface@yunet` | YuNet | SFace | **fully permissive** | the pair a commercial product could ship (A4) |

---

## 4. Code walkthrough

New code: `src/bharatface/vision/embed.py`, `vision/embedding.py`,
`store/embeddings.py`, `protocols/build.py`, `metrics/{verification,
identification,bootstrap}.py`, `benchmark.py`, `cli_eval.py`.

### 4.1 Model manifest — two recognition models, both pinned

| Entry | File | Size | Hash pinned from | Licence |
|---|---|---|---|---|
| `arcface_r50` | `w600k_r50.onnx` | 174,383,860 B | measured on the local `buffalo_l` copy | non-commercial research |
| `sface_2021dec` | `face_recognition_sface_2021dec.onnx` | 38,696,353 B | **OpenCV's Git LFS pointer** (`oid sha256:0ba9fbfa…`) | Apache 2.0 |

The registry code of phase 3 is reused unchanged: `registry.require()` refuses
a missing, unpinned or altered file, and the `fetch` service (the only
container with network and a writable models folder, mounting no private data)
installs them.

### 4.2 `vision/embed.py` — one interface for every recogniser

```text
FaceModel.embed(crops: uint8 [N,112,112,3] BGR) -> float32 [N, dim], rows of length 1
```

Because every row has length 1, the similarity of two faces is just their dot
product (cosine similarity, from −1 to 1).

**ArcFace R50** (`ArcFaceOnnx`). ONNX Runtime, one thread, telemetry off before
import (phase 3, A57). The network expects RGB scaled to [−1, 1]:
`(pixel − 127.5) / 127.5`. This was not assumed: InsightFace's own loader
decides the scaling by looking at the graph's first nodes — if the graph does
not start with subtraction and multiplication nodes, it applies exactly this
scaling. The graph's first node here is `Conv_0`, so this is the scaling
InsightFace itself would use. `arcface_blob()` does the conversion
(BGR→RGB, scale, NHWC→NCHW) and is unit-tested. Batches of 16 go through one
session run; a test shows batched and single-image results agree to 1e-4.

**SFace** (`SFace`). Run through OpenCV's reference `FaceRecognizerSF`, so the
preprocessing is OpenCV's, not a re-implementation. Its `feature()` is called
on the already aligned crop (its `alignCrop` would align a second time).

**Both models use the same five-point ArcFace template** that phase 3 aligned
to, so the same crops serve both.

### 4.3 `vision/embedding.py` — the embedding job

"Align once, embed many" (A1): the job reads only crops, never the raw dataset.

* `select_items(detections, research, crops, scope)`: images with
  `status == ok` and a crop from the chosen detector, in the research set
  (default) or everywhere, **sorted by image id**. The rest are failures to
  acquire for that pipeline and are accounted for by the benchmark.
* `run(...)`: the alignment job's mechanics, reused for the same reasons —
  fixed chunks (256 images), `spawn`ed workers (never `fork`, phase 3 defect
  1), each worker loads its model once, one thread each, owner-only files
  (umask 077). The main process writes `parts/part-NNNNN.npy` then
  `part-NNNNN.parquet`; **the table is written last**, so a part counts as done
  only if both files exist. `parts/meta.json` freezes model hash, crops,
  scope, chunk size and the item list's hash; a rerun with different inputs is
  refused.
* When every chunk exists, `finalize()` concatenates the parts into the store,
  records timing quantiles, and removes the parts.
* A finished store is never silently overwritten: rerunning with the same
  inputs is a no-op; with different inputs it is refused.
* An unreadable crop is counted (`unreadable_crops_this_run`), never fatal.

### 4.4 `store/embeddings.py` — the store

```text
embeddings/<model>__<crops>/
    vectors.npy      float16 [N, dim]   memory-mapped when read
    index.parquet    image_id, pid, role (row order of vectors.npy)
    meta.json        model, model_sha256, licence class, crops, scope, dim, rows, timings
```

* **float16** halves the size; a test measures the effect on cosine
  similarity: **< 0.001** on 500 random 512-d vectors. Scores are always
  computed in float32.
* **Atomic writes** (temp file + rename) in the order vectors → index →
  meta, so a store with a `meta.json` is always complete. Mode 600 / 700.
* `open_store()` refuses a store whose array, index and meta disagree in row
  count.
* `forget_pid()` rewrites vectors and index without the person and counts the
  erasure in `meta.json`. An **unfinished** run of a pipeline is deleted
  outright instead of filtered: its frozen item list contains the erased
  person, so it could never resume consistently (§7, defect 4).

### 4.5 `protocols/build.py` — what is compared with what, frozen

A protocol is a list of **images** with roles — not of scores, and not tied to
any model (A63). Built from the catalogue, the research set and the split.

| Protocol | Rows | Genuine comparison | Impostor comparison |
|---|---|---|---|
| **P1** cross-quality | probes = the split's research-set punches; references = its registrations | a probe vs **its own identity's template** | a probe vs every other identity's template |
| **P2** same-quality | the same punches, each with its **IST calendar day** | two punches of one identity on **different days** | two punches of different identities |
| **P3** open-set identification | probes = punches of identities that have a registration; gallery = registrations of the **mated half** | a mated probe should find its identity at rank 1 | a non-mated probe should find no one above the threshold |

Rules and why:

* **Template = maximum over the identity's registration photos** (A64). Most
  people have exactly one; with two, the better match counts, as an attendance
  system would do.
* **Different calendar days in India Standard Time** (A65): two photos from the
  same morning are near-duplicates and would make same-quality matching look
  easier than it is. Same-day pairs are dropped from P2 entirely (neither
  genuine nor impostor). `ist_day()` adds 5 h 30 min before dividing by a day;
  a test checks the boundary at 18:30 UTC.
* **Open-set halves** (A66): an identity is mated when the last byte of
  `SHA-256("p3-open-set/v1:" + pid)` is even. Fixed, needs no key (pids are
  already pseudonymous), and reproducible.
* **At most 24 probes per identity** is inherited from the research set.

**Freezing.** `content_hash()` hashes the rows in a canonical order (so row
order does not matter, tested). `meta.json` records one hash per list. Building
again from the same inputs returns "unchanged"; different inputs are
**refused** until the old lists are deliberately removed. `load()` re-hashes
every list and refuses one that changed — for example after an erasure, which
must therefore be followed by a deliberate rebuild.

**The test split is refused** by `check_split()`, which both the builder and
the benchmark call (A69).

### 4.6 `metrics/verification.py` — error rates

Conventions (ISO/IEC 19795-1 terms; `metrics/__init__.py`):

* a comparison **matches** when its score is ≥ the threshold;
* **FMR** = share of impostor comparisons that match; **FNMR** = share of
  genuine comparisons that do not;
* **FNMR at FMR = x** uses the **most permissive threshold whose FMR is still
  ≤ x**, and never splits a tie (A67);
* a rate at FMR = x is **estimable** only if x × (impostor comparisons) ≥ 10,
  i.e. at least 10 false matches are expected there; otherwise it is reported
  as "not estimable" (research plan rule);
* **EER**: the rate where FMR and FNMR are equal, interpolated linearly
  between the two curve points that bracket the crossing.

A worked example, also a test (`test_fnmr_at_fmr_takes_the_most_permissive_threshold`):

```text
genuine  0.9 0.8 0.7 0.2        impostor 0.1 0.3 0.5 0.75

threshold  FMR    FNMR
  0.80     0/4    2/4     (0.7 and 0.2 miss)
  0.75     1/4    2/4
  0.70     1/4    1/4     <- most permissive with FMR <= 0.25: FNMR = 0.25; EER = 0.25
  0.50     2/4    1/4
```

**Weights.** `VerificationData` stores, for every comparison, the identities
it belongs to: one for a genuine comparison, two for an impostor comparison
(probe and reference), one for an open-set search. Every rate is computed with
weights: in a bootstrap replicate an identity drawn *k* times gives its
comparisons weight *k*, and an impostor comparison between identities drawn
*k* and *l* times gets weight *k·l*. With all weights 1 this is the ordinary
estimate. A test proves that drawing an identity twice equals listing its
comparisons twice.

**Two evaluation paths, one answer.** `curve()` builds the full error curve
(every distinct score, plus "accept nothing"); it serves thresholds and the
DET curve. `summary()` — the path every replicate takes — keeps genuine
scores sorted ascending and impostor scores sorted descending, takes **one
cumulative sum** of the weights, and answers each question with binary
searches:

* FNMR at FMR = x: find the first impostor whose inclusion would exceed the
  allowed impostor weight; the threshold must sit just above its score, so
  FNMR = weighted share of genuine scores ≤ that score;
* EER: bisection over impostor positions for the first point where
  FNMR ≤ FMR, then the same linear interpolation as the full curve.

`test_fast_path_equals_the_full_curve` checks equality on random data with
many ties, with and without random bootstrap weights. The fast path made the
benchmark's bootstrap practical (§7, defect 2).

### 4.7 `metrics/identification.py` — rank-k and open set

Input: a score matrix *probes × gallery identities* (an identity's score is the
best over its gallery photos) and, per probe, the column of its mate, or
`NON_MATED` (not in the gallery), or `NOT_ENROLLED` (should be in the gallery,
but its gallery photos have no embedding in this pipeline).

* **Rank** is pessimistic: identities with a score *equal* to the mate's are
  ranked ahead of it. Rank-1 and rank-5 are closed-set rates over mated
  searches whose mate is enrolled.
* **Open set** (NIST FRVT convention, rank 1): FPIR(t) = share of non-mated
  searches whose best score is ≥ t; FNIR(t) = share of mated searches that do
  not return the mate at rank 1 with a score ≥ t. FNIR at FPIR = x is then
  **exactly** FNMR at FMR = x on a curve whose "genuine" scores are the mate's
  score when it ranks first (else a score below any threshold) and whose
  "impostor" scores are the non-mated top scores. The verification code and
  its bootstrap are reused, with **one-sided** weights (a search belongs to
  one person). Mated searches with no enrolled mate count as misses.

### 4.8 `metrics/bootstrap.py` — intervals that respect people

Why not resample comparisons? One hard-to-recognise employee produces many
failed comparisons at once. Treating them as independent evidence makes the
interval far too narrow. `test_identity_bootstrap_is_wider_than_pair_bootstrap`
shows it on synthetic data where 4 of 40 people fail every comparison: the
identity bootstrap's spread is more than twice the pair bootstrap's.

* `draws(n, replicates, seed)`: a replicates × identities matrix of how often
  each identity was drawn (multinomial via `bincount`), from a fixed seed
  (20261112).
* `replicate(statistic, weights)`: runs a metric on every replicate; a
  replicate where it is undefined (no genuine weight drawn) gives NaN and is
  dropped and counted.
* `interval()`: percentile 2.5 %–97.5 %.
* `paired_difference(a, b)`: because **the same draws are used for every
  pipeline**, the per-replicate difference is measured on the same people; its
  interval says whether A is really better than B. Two overlapping separate
  intervals cannot say that.

### 4.9 `benchmark.py` — putting it together

For each pipeline:

1. **Look up vectors** for every protocol image. Missing = failure to acquire
   (FTA). An identity with registration photos but no embedded one = failure to
   enrol (FTE).
2. **P1**: scores = probes × references (one matrix product), reduced to one
   column per identity by `np.maximum.reduceat` (the template maximum).
   Genuine = own column; impostor = every other column, with both identities
   recorded.
3. **P2**: one n×n similarity matrix (about 64 MB for 4,000 punches), read
   through the upper-triangle index pairs; genuine = same identity, different
   days; impostor = different identities.
4. **P3**: probes × gallery identities, mate columns, `from_scores`.
5. Each rate twice where it matters:
   * **comparison level** — only comparisons that could be made (the
     recogniser's own accuracy);
   * **end to end** — every attempt the protocol defines, with FTA and FTE as
     misses (what the attendance system experiences, and the fair way to
     compare detectors).
6. Intervals from the shared replicates; paired differences for three
   comparisons (licence cost, detector choice, full pipelines) on five
   metrics.

Output in `runs/benchmark-<split>-<time>/`: `metrics.json` (everything,
including a 60-point DET curve per protocol for later charts) and `report.md`
(readable tables). Both are **aggregates only** and pass the export gate: a
test runs the gate on them. Identity counts below 10 are written `"<10"` (A70).

### 4.10 Erasure

`forget` now also rewrites every embedding store (`embeddings/*/vectors.npy`
and index), drops unfinished embedding runs, and filters the protocol lists.
The filtered lists no longer match their frozen hashes, so the benchmark
refuses them until they are rebuilt: an erasure cannot silently change a
frozen evaluation.

### 4.11 CLI (`cli_eval.py`)

| Command | What it does |
|---|---|
| `embed run --model arcface_r50\|sface [--crops scrfd\|yunet] [--scope research\|all] [--workers] [--max-chunks]` | one resumable embedding pass |
| `embed status` | finished stores (rows, timing) and unfinished runs (chunks) |
| `protocols build [--split val\|train]` | freeze P1–P3; `test` refused |
| `protocols status` | frozen lists, counts, hashes |
| `benchmark run [--split val] [--pipelines …] [--bootstrap 1000] [--seed]` | score, bootstrap, write `metrics.json` + `report.md`; prints headline numbers |

Every command appends to `access.log` (protocols and benchmark entries record
the split) and prints aggregates only; a test scans the output of every
command for pids, image ids and the private path.

---

## 5. Files

| Kind | Files |
|---|---|
| **New, library** | `src/bharatface/vision/embed.py`, `vision/embedding.py`, `store/{__init__,embeddings}.py`, `protocols/{__init__,build}.py`, `metrics/{__init__,verification,identification,bootstrap}.py`, `benchmark.py`, `cli_eval.py` |
| **New, tests** | `tests/conftest_eval.py` (synthetic world), `test_metrics.py` (21), `test_protocols_benchmark.py` (21), `test_embedding_job.py` (12), `test_cli_eval.py` (9); `test_vision_models.py` +4 real-model tests (now 14) |
| **New, docs** | this file |
| **Modified** | `vision/models.yaml` (two recognisers) · `cli.py` (embed / protocols / benchmark commands) · `privacy/forget.py` (embeddings, protocol lists) · `backend/.../private/system.py` (phase 4) · `frontend/src/data/phases.js`, `phases.test.js` · `docs/03_ARCHITECTURE.md`, `04_DECISIONS.md` (A59–A72, licence register), `DATA_DECISION_LOG.md` (D-013 evidence), `07_STATUS.md`, `08_DEVELOPMENT_PLAN.md`, `README.md` |
| **Outside the repository** | `~/bharatface-models/`: `w600k_r50.onnx`, `face_recognition_sface_2021dec.onnx` (verified) · `~/bharatface-private/`: `embeddings/{arcface_r50,sface}__{scrfd,yunet}/`, `protocols/val/`, `runs/benchmark-val-2026-11-12T05-33/` |
| **Raw dataset** | **not read at all in this phase** (embeddings come from the phase-3 crops) |

No dependency was added: ONNX Runtime, OpenCV, NumPy and PyArrow were already
locked.

---

## 6. Results and verification

All numbers are from the `lab` container (no network) and are aggregates over
the **validation split: 357 identities**. They use the **raw** lists — folders
as delivered, before the phase-6 noise audit — so they include wrong-person
photos and are **not** accuracy claims about the models (finding E1).

### 6.1 Test suites

| Suite | Result |
|---|---|
| ruff lint + format | clean, 95 files |
| Python natively (`-W error::DeprecationWarning`, weights available) | **358 passed** |
| Python in Docker (`make test`) | **344 passed, 14 skipped** (real-weight tests), coverage **94 %** |
| Real-weight tests (`make test-vision`, no network) | **14 passed** (SCRFD, YuNet, ArcFace, SFace on the public-domain photo) |
| Frontend (`vitest`) | **26 passed** (phase label now "4 of 17") |
| Privacy guard, real-ID denylist active | **passed, 143 files, 0 findings** |

Python tests: 291 at the end of phase 3, **358** now (67 new). Coverage of the
new modules: `store/embeddings.py` 100 %, `benchmark.py` 99 %, `vision/embed.py`
99 %, `metrics/*` 97–98 %, `protocols/build.py` 98 %, `vision/embedding.py`
97 %, `cli_eval.py` 92 %.

What the metric tests prove (plan §10, "metric correctness"):

| Test | Shows |
|---|---|
| hand-computed FMR / FNMR / threshold / EER cases | the conventions in §4.6 |
| ties case | a tie is never split to meet an FMR target |
| brute force over every threshold on 5,400 random scores | FNMR at FMR is the true minimum |
| fast path = full curve (4 seeds, with and without bootstrap weights) | the bootstrap path is exact |
| weights = duplicated comparisons | the identity bootstrap's weighting is right |
| identity vs pair bootstrap on correlated data | why A10 matters (spread more than 2×) |
| rank / FNIR by hand | pessimistic ranks, open-set rates, unenrolled mates as misses |

### 6.2 Models on the public test photo

| Variant of the same face | ArcFace R50 | SFace |
|---|---|---|
| mirrored | 0.96 | 0.98 |
| downscaled to 128 px and back | 0.69 | 0.74 |
| darkened by half | 0.98 | 0.97 |
| random noise "face" | 0.03 | −0.17 |
| the crop shifted 30 px | **0.14** | 0.64 |

The last row shows how much ArcFace depends on alignment: a shifted crop is a
different "face" to it. Tests keep margins below these measured values.

### 6.3 Embedding runs (research set, 3 workers)

| Pipeline | Images | Wall time | Rate | ms per image (median, p95) | Peak memory per worker | Store size |
|---|---|---|---|---|---|---|
| `arcface_r50@scrfd` | 21,764 | **55 min** | 6.6 img/s | 409 (708) | 683 MB | 21.5 MB |
| `sface@scrfd` | 21,764 | 3 min | 124 img/s | 19 (47) | 215 MB | 5.6 MB |
| `sface@yunet` | **21,778** | 3 min | 118 img/s | 23 (34) | 215 MB | 5.6 MB |

0 unreadable crops in all three. The YuNet pipeline has 14 more images: the
faces only YuNet found (phase 3, D-013). The first YuNet run had **missed
them** (§7, defect 1); the numbers above are from the corrected run.

ArcFace costs **22× more CPU per image** than SFace on this machine.

### 6.4 Frozen protocols (val)

| | P1 | P2 | P3 |
|---|---|---|---|
| Identities | 357 | 357 | 357 (192 mated, 165 non-mated) |
| Images | 4,083 probes + 357 references | 4,083 punches | 4,083 probes + 192 gallery |
| Genuine comparisons (ArcFace pipeline) | 4,075 | 37,837 (249 identities have punches on ≥ 2 days) | 2,277 mated searches |
| Impostor comparisons | 1,433,141 | 8,294,430 | 1,806 non-mated searches |
| Excluded | — | 1,136 same-day pairs | — |
| Rates estimable down to | FMR 1e-4 (143 expected) | FMR 1e-4 (829 expected) | FPIR 0.01 (18 expected); 0.001 not |

Hashes (`protocols/val/meta.json`): P1 `41cc5719…`, P2 `e76ed5c0…`, P3
`9d7b637c…`.

### 6.5 Verification — end to end (failures to acquire or enrol count as misses)

FNMR in %, 95 % identity-bootstrap interval in brackets (1,000 replicates).

| Pipeline | P1 @ FMR 1e-2 | P1 @ 1e-3 | P1 @ 1e-4 | P1 EER | P2 @ 1e-3 | P2 EER |
|---|---|---|---|---|---|---|
| `arcface_r50@scrfd` | **2.47** (1.53–3.66) | **3.13** (1.97–4.53) | **3.33** (2.11–4.72) | **2.03** (1.41–2.76) | **3.99** (2.50–5.88) | 2.92 (1.91–4.22) |
| `sface@scrfd` | 3.43 (2.13–4.79) | 7.76 (5.27–10.66) | 22.21 (15.88–31.11) | 2.40 (1.71–3.23) | 4.36 (2.80–6.27) | 2.94 (2.00–4.02) |
| `sface@yunet` | 5.02 (3.41–7.00) | 12.25 (9.40–15.70) | 26.57 (20.61–32.92) | 3.16 (2.31–4.33) | 5.16 (3.54–7.10) | 3.43 (2.48–4.47) |

Comparison level (only comparisons that could be made): ArcFace P1 @ 1e-3
**2.94 %** (1.83–4.33), EER 1.91 %; SFace/SCRFD 7.58 %; SFace/YuNet 12.20 %.
P2 is identical at both levels (no punch failed acquisition in val).

Operating thresholds at FMR 0.001 (cosine): ArcFace 0.302 (P1) / 0.320 (P2);
SFace 0.396 / 0.477. Mean genuine / impostor similarity on P1: ArcFace
0.648 / 0.041, SFace 0.526 / 0.090.

### 6.6 Identification (P3)

| Pipeline | Rank-1 | Rank-5 | FNIR @ FPIR 0.1 | FNIR @ FPIR 0.01 |
|---|---|---|---|---|
| `arcface_r50@scrfd` | **97.2 %** (95.0–98.9) | 97.8 % (95.9–99.3) | **3.3 %** (1.5–5.7) | **3.5 %** (1.6–5.8) |
| `sface@scrfd` | 95.4 % (92.8–97.7) | 97.4 % (95.4–98.9) | 8.9 % (5.5–13.5) | 25.4 % (16.9–32.7) |
| `sface@yunet` | 92.1 % (88.3–95.3) | 95.7 % (92.9–97.8) | 15.2 % (10.7–21.0) | 30.2 % (20.4–39.7) |

### 6.7 Acquisition

| Pipeline | Punch FTA | Failure to enrol | Enrolled identities |
|---|---|---|---|
| SCRFD crops (both models) | 0.00 % | **1.40 %** (<10 people) | 352 of 357 |
| YuNet crops | 0.00 % | **0.56 %** (<10 people) | 355 of 357 |

### 6.8 Paired comparisons (same replicates; "yes" = interval excludes 0)

| Question | Metric | Difference | 95 % interval | Real? |
|---|---|---|---|---|
| **Licence cost** — ArcFace − SFace, same SCRFD crops | P1 FNMR @ 1e-3 | **−4.63 pp** | −7.10 … −2.62 | yes |
| | P1 EER | −0.37 pp | −0.84 … +0.06 | **no** |
| | P2 FNMR @ 1e-3 | −0.38 pp | −0.66 … −0.13 | yes |
| | P3 rank-1 | +1.81 pp | +0.78 … +3.09 | yes |
| | P3 FNIR @ FPIR 0.01 | **−21.91 pp** | −28.99 … −13.38 | yes |
| **Detector** — YuNet − SCRFD crops, same SFace model | P1 FNMR @ 1e-3 | **+4.48 pp** | +2.60 … +6.82 | yes |
| | P1 EER | +0.76 pp | +0.03 … +1.86 | yes |
| | P2 FNMR @ 1e-3 | +0.80 pp | +0.40 … +1.22 | yes |
| | P3 rank-1 | −3.29 pp | −6.17 … −1.09 | yes |
| | P3 FNIR @ FPIR 0.01 | +4.83 pp | −2.51 … +12.88 | no |
| **Full pipelines** — `buffalo_l` − YuNet+SFace | P1 FNMR @ 1e-3 | **−9.11 pp** | −12.22 … −6.43 | yes |
| | P3 FNIR @ FPIR 0.01 | −26.75 pp | −36.63 … −16.84 | yes |

### 6.9 What the numbers say (and do not say)

1. **The harness reproduces an independent measurement.** Phase 0's
   preliminary run (different code — InsightFace's own pipeline — a different
   sample of 994 identities, no split) found P1 miss rate 3.0 % at FMR 0.001,
   EER 2.4 %, P2 4.2 %, rank-1 96.6 %. This harness, on the 357 validation
   identities: **3.13 %, 2.03 %, 3.99 %, 97.2 %**, each inside the other's
   uncertainty. Preprocessing, alignment, protocols and metrics are therefore
   very unlikely to hide a large error.
2. **Misses sit far from the threshold** (E1 again): ArcFace's P1 miss rate
   barely moves from FMR 1e-2 to 1e-4 (2.47 % → 3.33 %). A model that is merely
   uncertain would lose much more as the threshold tightens. This points to
   wrong-person photos in the folders, which the noise audit (phase 6) measures
   next. **No accuracy claim is made before that.**
3. **RQ2, licence cost — the hypothesis holds on val.** The permissive model is
   measurably worse, and the gap is much larger on the cross-quality track
   (P1: 4.6 points at FMR 0.001) than on same-quality (P2: 0.4 points). The EER
   alone would have hidden this: it differs by only 0.4 points (interval
   includes 0). SFace's impostor scores run higher (mean 0.09 vs 0.04), so at
   the strict thresholds an attendance system needs it has to reject many more
   genuine attempts. The formal RQ2 answer, on cleaned lists, is phase 7.
4. **Detector choice matters, in an unexpected direction.** YuNet crops enrol
   3 more people (D-013) but make SFace worse overall (+4.5 points at FMR 0.001,
   real). A plausible reason is that YuNet's landmarks are less precise (phase
   3: median landmark disagreement 0.077 of the eye distance), so its crops are
   aligned less well — §6.2 shows how much alignment matters. This explanation
   is not tested here.
5. **RQ1 (cross- vs same-quality) — not tested here**, but on val ArcFace's
   cross-quality miss rate (3.13 %) is not higher than same-quality (3.99 %),
   as phase 0 already suggested (E2). The hypothesis "at least 2× worse" looks
   likely to be refuted; the test belongs to phase 7 on cleaned lists.
6. **Cost per image.** ArcFace needs 409 ms per image on one thread, SFace
   19 ms. For RQ2's "accuracy per CPU millisecond", SFace is 22× cheaper and,
   at the EER, nearly as good; at strict operating points it is not.

### 6.10 Integrity, privacy and resources

| Check | Result |
|---|---|
| Export gate on the real `metrics.json` and `report.md` | **passed** (2 allowed, 0 refused) |
| Phase-4 files readable by group or others | **0** of 25 |
| Unfinished parts left after the runs | none |
| Raw dataset access in this phase | none; crops only |
| Test split | never built, never scored; refused in code (tested) |
| Network during embedding and benchmark | none (`lab`, `network_mode: none`) |
| Downloads | one: SFace, through `fetch`, verified against OpenCV's published hash |
| Benchmark run time | 7.8 min for 3 pipelines × 3 protocols × 1,000 replicates |
| Access log | `protocols-build` (split=val), `embed-run-start/end`, `benchmark-run-start/end` (split=val) |
| Output of every command | aggregates only (tested for pids, image ids and paths) |

---

## 7. Defects found and fixed

| # | Defect | How found | Fix | Guarded by |
|---|---|---|---|---|
| 1 | **The YuNet pipeline silently dropped the faces only YuNet found.** `select_items` required `status == ok`, but `status` is SCRFD's verdict, so the 14 images where only YuNet found a face (13 of them D-013 registrations) were excluded: exactly the cases the detector comparison exists to measure | real-run counts: `sface@yunet` embedded 21,764 images, not the 21,778 YuNet crops phase 3 reported | items are selected by the chosen detector's own crop flag; the stale store was **refused** by the job's input check, deleted, and rebuilt (21,778) | fixture now has an image only YuNet found; `test_items_follow_status_crop_and_scope` |
| 2 | **Bootstrap too slow for the real data**: 0.67 s per replicate on 8.3 million P2 impostor pairs, about an hour for the full benchmark | timing on synthetic data of the real size before running | separate sorted arrays + one cumulative sum + binary searches; profiling then showed `searchsorted` with a Python float **upcast the 8-million-value float32 array to float64 on every call**; search keys are now float32. 0.67 s → **0.14 s** | `test_fast_path_equals_the_full_curve` (exact equality, ties and weights) |
| 3 | **P2 would have needed about 34 GB of memory**: the first version gathered vector pairs for all 8.3 million pairs (8.3 M pairs × 2 vectors × 512 float32 values) | code review before the first real run | one n × n similarity matrix (64 MB) indexed by pairs | P2 counts tested by hand; the real run's memory stayed within the 4 GB container |
| 4 | Erasure of an unfinished embedding run would have filtered its part files, but the run's frozen item list still contained the person, so it could never resume | design review of `forget` | unfinished runs are deleted outright on erasure; finished stores are rewritten | `test_forget_rewrites_the_store_and_drops_unfinished_runs` |
| 5 | Loop closures in the bootstrap captured loop variables late (ruff B023). Harmless as written (each closure ran inside its own iteration), but fragile | ruff | bound as default arguments | lint |
| 6 | OpenCV printed a backend notice whenever SFace loaded outside a worker | real-model measurement | log level set in the SFace wrapper | clean test output |

Three of my own **test expectations** were wrong and were corrected, not the
code: an EER example whose curve had no interpolation step, an open-set test
that ignored the estimability rule (too few non-mated searches — the code was
right to say "not estimable"), and a fixture whose pixel counter overflowed
uint8.

---

## 8. Limitations

1. **Raw lists.** Every number includes wrong-person photos in the folders.
   The flat error curve suggests they explain much of the miss rate. Clean
   lists come from phase 6; until then these are **benchmark numbers for the
   pipeline on this data as delivered**, not model accuracy.
2. **Validation split only, 357 identities.** Intervals are about ±1–1.5
   points on the headline rates. The test split (540 identities) is untouched
   until phase 11.
3. **Research-only components.** SCRFD and ArcFace (`buffalo_l`) are
   non-commercial research only. The fully permissive pipeline is measured
   (YuNet + SFace) and is clearly worse at strict operating points.
4. **ArcFace on YuNet crops was not run**, so D-013 option (a) (YuNet crops
   only where SCRFD failed, with ArcFace) is not yet measured.
5. **No calibration.** Scores are raw cosines; thresholds are per protocol.
   Calibration and score fusion are phase 9.
6. **Not estimable:** FNIR at FPIR 0.001 (1,806 non-mated searches give < 10
   expected false alarms).
7. **Bootstrap approximation.** Two-sided impostor weights treat a person drawn
   twice as two people; comparisons between the two copies are not created.
   This is the usual identity-bootstrap simplification.
8. **Timings** are per image inside a 3-worker run in Docker; single-request
   latency in a service (phase 11–12) will differ.
9. **Stage 3b images are not embedded.** Not needed until phase 12, which uses
   the exported model.
10. **EdgeFace deferred** (owner decision).
11. The run folder's name uses UTC time (05:33 UTC = 11:03 IST).

---

## 9. Owner decisions pending

| # | Decision | Recommendation | Blocks |
|---|---|---|---|
| 1 | D-013 (26 people without a detectable registration face) | keep as enrolment failures; measure ArcFace on YuNet crops for them in phase 6/7 | nothing |
| 2 | Earlier open items: D-014, `employee_images_batch_5`, the 18 unique PNGs, the local `.env.*` exclusion | unchanged (see phase 2 §9, phase 3 §9) | nothing |

No new blocking decision.

---

## 10. How to run

```bash
make build
make models                                          # once: ArcFace imported, SFace downloaded, all verified
make test-vision                                     # 14 real-weight tests, no network, no data
make lab CMD="protocols build --split val"           # seconds; freezes P1-P3 (test refused)
make lab CMD="embed run --model arcface_r50"         # ~55 min, resumable (Ctrl-C safe)
make lab CMD="embed run --model sface"               # ~3 min
make lab CMD="embed run --model sface --crops yunet" # ~3 min
make lab CMD="embed status"
make lab CMD="benchmark run --split val"             # ~8 min; writes runs/benchmark-val-<time>/
```

The readable report is `~/bharatface-private/runs/benchmark-val-<time>/report.md`.

---

## 11. Git commands for the owner

**Claude Code ran no Git command that changes anything** (only `git status` and
`git log`, read-only). Your last commit is `Phase 3`.

```bash
cd ~/Desktop/BharatFace-1800

# 1. hook active (real-ID denylist behind it)
git config core.hooksPath .githooks

# 2. stage and check
git add -A
git status --short
git ls-files --cached --others --exclude-standard | grep -E '\.(parquet|png|jpe?g|onnx|npy)$'
#    -> must print nothing (no data, weights or embeddings)
.venv/bin/python -m bharatface.privacy.guard --staged   # must say "passed ... ID denylist active"

# 3. commit
git commit -m "Phase 4: embeddings, protocols, metrics and pretrained benchmark

Recognition models ArcFace R50 (buffalo_l, imported) and SFace (OpenCV
Zoo, downloaded with approval, hash from OpenCV's LFS pointer); EdgeFace
deferred. Resumable embedding job over the phase-3 crops into float16
stores. Frozen, hashed P1-P3 protocols (test split refused in code).
Metrics library tested against hand-computed answers, identity bootstrap
with paired comparisons and an exact fast path. Benchmark on val (357
identities): ArcFace/SCRFD P1 end-to-end FNMR 3.13 % at FMR 0.001, rank-1
97.2 %, matching phase 0's independent measurement; the permissive
SFace costs 4.6 points at FMR 0.001 on P1. Fixed: the YuNet pipeline
dropped faces only YuNet found; bootstrap 4.8x faster. 358 Python tests
(67 new) and 26 frontend tests pass.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"

git show --stat HEAD

# 4. push only when you decide to (the GitHub repository must be private)
# git push origin main
```

Before any push, the governance checklist in `06_GOVERNANCE.md` applies.
Aggregate private-corpus numbers in these documents stay inside the private
repository (owner decision Q1: no publication without separate authorisation).

---

## 12. Status and next phase

Phase 4 is complete: two recognition models installed and verified, three
pipelines embedded over the research set, frozen validation protocols, a
tested metrics library with identity-bootstrap intervals, and a benchmark
whose baseline reproduces phase 0's independent numbers.

**Phase 6 — noise audit & secure review interface** is next on the critical
path (RQ5; phase 5, the public-data check, is optional and needs a separate
licence review and download approval). Per plan §5: clustering and duplicate
search on the embeddings, comparison with the 117 QA labels, the **first slice
of the local app** (login, review queue, review API, localhost only), your
review of about 50 identities, measured precision, and frozen raw and clean
lists. It starts only with your approval, and the review step needs your time.
