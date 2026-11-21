# Phase 8 — Quality study (RQ3): frozen plan, code, synthetic evidence, R1–R6 and results

**Status (2026-11-16): RQ3 complete on the validation split — verdict
inconclusive.** The plan, code and synthetic tests are complete (§1–§12).
With the owner's separate approval for each step, the training lists (R1),
feature tables (R2, R3) and six frozen models (R4) were built, the precision
appendix filled and the plan re-frozen (R5, §13), and the validation study run
once (R6, §14). **Primary verdict (ArcFace R50 + SCRFD): inconclusive.
Secondary verdict (SFace + SCRFD): inconclusive.** On the cleaned lists the
learned score was not shown to beat blur or detector confidence, nor shown to
be worse; on ArcFace clean-sface the curve was not estimable. Raw-list results
favour the learned score but are descriptive only. Validation-only research
results, not deployment evidence; the test split stays sealed until phase 11.

| | |
|---|---|
| Question | RQ3 — can an image-quality score predict which genuine comparisons will fail? |
| Hypothesis (frozen) | A learned quality score beats blur and detector confidence at removing genuine comparison failures |
| New in this phase | separate frozen plan `plan_rq3.yaml` · `quality/` package (features, scores, model, error-versus-discard curve) · `studies/quality.py` · `bharatface quality plan / features / fit` · `bharatface study rq3` · forget coverage of the feature tables |
| Tests | 500 Python tests pass natively (59 new: 50 study/unit, 9 CLI); Docker 486 passed + 14 skipped, coverage 95 % |
| Result (R6) | primary ArcFace **inconclusive** (clean: intervals include 0; clean-sface: not estimable) · secondary SFace **inconclusive** · raw descriptive (§14) |
| Private data processed | implementation (§1–§12): **none**, verified by snapshot (§6.4). Afterwards, owner-approved steps R1–R6 only, in the no-network lab container: training and validation protocol lists, SCRFD crops of the training and validation splits (features), training and validation embeddings (scores), aggregates only (§13–§14). Test split never read |
| Decisions | A94–A106 in `docs/04_DECISIONS.md` |

Contents: 1 objective and requirements · 2 work performed · 3 methodology ·
4 code walkthrough · 5 files · 6 synthetic verification · 7 defects found and
fixed · 8 limitations · 9 real-data authorisations required · 10 how to run
(after approval) · 11 Git commands · 12 status after implementation · 13 real-data
steps R1–R5 · 14 RQ3 validation results (R6).

---

## 1. Objective and requirements

**Objective (research plan, RQ3; development plan row 8).** Quality features,
a small CPU model and error-versus-discard curves, answering RQ3 as
**hypothesis → number → 95 % interval → verdict**, on the validation split,
with the method frozen before any validation outcome is seen.

| Owner instruction (2026-11-15) | How it is met |
|---|---|
| Never display or open employee photos or crops | no real crop was read; tests use generated textures in temporary folders |
| Never access the test split | every entry point calls `check_split` first; tests prove `test` is refused **before** the private folder or any image is opened |
| No real-data processing (train lists, features, fits, failure counts, validation run) | code only; none of these commands was run on the private folder (§6.4) |
| Do not change Phase 7 plan, results, protocols, thresholds, exclusions | `plan.yaml` hash unchanged (`10f32228…a6f`), checked by a new test; no Phase 7 module changed |
| No new dependencies | NumPy, OpenCV, PyArrow, PyYAML only (already required) |
| Separate RQ3 plan with its own loader and hash | `studies/plan_rq3.yaml` + `studies/plan_rq3.py` (A94) |
| Plan frozen before validation; precision appendix pending | appendix `status: pending`; `study rq3` refuses until it is complete (A105) |
| Leakage-free cross-validation | fold thresholds from other folds' impostors only; training-fold standardisation (A97); tested |
| No Git operations | none run; commands for the owner in §11 |

## 2. Work performed, in order

1. Inspected the Phase 7 machinery (`studies/common.py`, `plan.py`, `benchmark.prepare_p1`,
   `metrics/bootstrap.py`, `metrics/verification.py`, `protocols/build.py`,
   `vision/alignment.py`, `privacy/forget.py`, `privacy/export.py`, the CLI and test fixtures)
   and the decision log (last entry A93 → new entries start at A94).
2. Took an integrity snapshot: SHA-256 of `plan.yaml` and Phase 7 modules; names, sizes and
   modification times of the private outputs (no contents read). Baseline: 441 tests pass.
3. Wrote the RQ3 plan and its loader (Stage 8.0).
4. Implemented `quality/features.py` (8.1), `quality/scores.py` and `quality/model.py` (8.2),
   `quality/edc.py` and `studies/quality.py` (8.3), the CLI and forget coverage.
5. Built a synthetic world with a planted failure driver; smoke-tested the whole chain;
   found and fixed one flaw in the synthetic world (§7).
6. Wrote 59 tests (8.4); full suite, lint, privacy guard, Docker run.
7. Recorded decisions A94–A105; wrote this document (8.5); final verification (8.6).

## 3. Methodology

### 3.1 Population and labels (A95)

P1 compares each punch probe with every person's **template** — the maximum
similarity over that person's registration photos. An acquired probe of an
enrolled person therefore has exactly **one** genuine comparison, so one
probe = one label:

* `y = 1` (failure) when the genuine score is **strictly below** the threshold;
* `y = 0` when it is at or above it.

Not in the quality population, counted separately: **failure to acquire**
(probe has no embedding), **failure to enrol** (the person's registration
photos have no embedding) and **no registration** (no registration photo in
the list). They are a detector question (RQ2, end to end), not a comparison
failure.

### 3.2 Thresholds, from impostors only (A96)

With `N` impostor comparisons and `k = floor(0.001·N)`, accept iff
`score > s₍ₖ₊₁₎`, the (k+1)-th largest impostor score. This is the most
permissive rule with FMR ≤ 0.001, ties never split. A test proves that every
genuine score gets the **same** accept/reject decision as under the
phase-4/7 curve convention, yet no genuine score is read.

| Labels for | Threshold from |
|---|---|
| final training models | the complete training list's impostors |
| validation (deciding) | the validation list's own impostors (phase-7 practice) |
| validation (sensitivity, descriptive) | the training threshold stored in the model |
| cross-validation fold k | impostors whose probe **and** template person are both outside fold k |

Thresholds are fixed at their point value in every bootstrap replicate:
**threshold uncertainty is not in the intervals.**

### 3.3 Cross-validation without leakage (A97)

* A person's fold is `sha256("rq3-folds/v1:" + pid) mod 5`, so every probe of a person is in one fold.
* For fold k: threshold `t_k` from the other four folds' impostors, which labels both fold k's
  training rows and its held-out rows. Standardisation is fitted on the four training folds,
  the model is fitted there, and held-out nAUC is measured on fold k.
* λ from the frozen grid {1e-4, 1e-3, 1e-2, 0.1, 1, 10} minimising mean held-out nAUC (at least 3
  folds with a defined value; ties go to the larger λ).
* Final model: all training people, the selected λ, training-only standardisation, the full-list
  training threshold. Frozen with a canonical-JSON SHA-256.

### 3.4 Features (A99)

All pixel features come from the **SCRFD-aligned 112×112 crop**, converted to
8-bit luminance; geometry comes from the phase-3 detection records
(`detections.parquet`, SCRFD face).

| Family | Feature | Definition |
|---|---|---|
| pixel | `lum_p05`, `lum_p50`, `lum_p95` | 5th, 50th and 95th percentile of luminance / 255 |
| pixel | `clip_dark`, `clip_bright` | share of pixels ≤ 10 and ≥ 245 |
| pixel | `contrast` | standard deviation of luminance / 255 |
| pixel | `lr_asymmetry` | \|mean(left half) − mean(right half)\| / 255; odd centre column dropped |
| pixel | `noise_sigma` | Immerkær: √(π/2)/6 · mean\|I ∗ N\|, N = [[1,−2,1],[−2,4,−2],[1,−2,1]], over interior pixels whose Sobel magnitude is at or below its median; / 255 |
| geometry | `log_iod`, `log_face_frac` | ln eye distance (px); ln (box area / image area) |
| geometry | `abs_yaw`, `abs_roll` | \|yaw proxy\|; \|roll\| in degrees |
| geometry | `align_residual` | mean landmark-to-template distance after alignment |
| geometry | `second_area_ratio` | area(largest other SCRFD face) / area(chosen face); **0 by definition** when SCRFD found one face |
| geometry | `det_disagree_nme` | min(1, (1/5) Σₖ ‖lₖ^SCRFD − lₖ^YuNet‖ / SCRFD eye distance); undefined → probe excluded when YuNet found no face |
| geometry | `hour_sin`, `hour_cos` | sin/cos(2π h / 24), h = capture hour in IST |
| blur (comparator) | `blur_log_lap_var` | ln(1 + variance of the 4-neighbour Laplacian) |
| blur (comparator) | `blur_log_grad_energy` | ln(1 + mean squared Sobel magnitude) |
| blur (comparator) | `blur_hf_share` | spectral energy at radius > 0.25 cycles/px / total (DC removed) |
| confidence (comparator) | `det_scrfd_score`, `det_yunet_score`, `det_second_score` | detector scores; YuNet 0 when it found no face, second 0 when none |

**Never used:** face embeddings, similarity scores, comparison outcomes,
identity, photo role. **Missing values** are excluded and counted by reason
(`no_detection_record`, `no_crop`, `unreadable_crop`, `invalid_crop`,
`geometry_missing`, `no_yunet_face`, `no_capture_time`), never imputed.

A "YuNet missed the face" indicator was deliberately **not** added: it is a
thresholded YuNet confidence, which would bring detector confidence into
M-primary indirectly.

### 3.5 Models and baselines (A100, A101)

| Score | Inputs | Role |
|---|---|---|
| **M-primary** | pixel + geometry | deciding learned score |
| M-full | pixel + geometry + blur + confidence | descriptive ablation |
| M-pair | blur + confidence | descriptive ablation |
| **blur** baseline | `blur_log_lap_var`, higher = better | fixed rule, never fitted |
| **detector confidence** baseline | `det_scrfd_score`, higher = better | fixed rule, never fitted |

Logistic regression in NumPy: weighted mean log-loss with **balanced class
weights** (each class half the weight) + λ/2·‖β‖², intercept unpenalised;
Newton's method from zero with step halving; converged when the largest
gradient entry is below 1e-8 within 100 iterations, otherwise the fit is
**refused** and nothing is frozen. Quality `q = −(b + x·β)`. Separate models per
pipeline (ArcFace R50 + SCRFD primary, SFace + SCRFD secondary) and per list,
trained on the **matching training list** (A98).

### 3.6 The error-versus-discard metric (A102)

For probes with quality `q`, label `y` and weight `w`:

    FNMR(a) = remaining failure weight / remaining weight, after discarding the share a
              of the total weight with the lowest quality

* **Ties:** equal scores form a block; whole blocks are discarded from the lowest
  up; the block straddling the cut loses the same fraction of every member's
  weight — the average over all orders, so input order never matters.
* **Grid:** 0 to 0.20 in steps of 0.001 (201 points), trapezoid rule.
* **nAUC** = (area / 0.20) / F, F = FNMR(0). Lower is better; undefined if F = 0.
* **Random reference:** 1 — exact for a constant score, the expectation of a random order.
* **Oracle:** FNMR(a) = max(0, F − a)/(1 − a); exact area over [0, 0.2] is
  min(F, 0.2) + (1 − F)·ln(1 − min(F, 0.2)). No ranking can do better at any `a`.
* **Gain** = (1 − nAUC)/(1 − nAUC_oracle), reported when defined.

### 3.7 Bootstrap, estimability and verdict (A103, A104)

* 1,000 identity replicates, seed 20261112; a probe's weight is the number of times its person was
  drawn (tested equal to duplicating people). The same replicates, probes, labels and threshold
  for every score: the deltas are **paired**.
* Replicates with no failure weight are counted and reported; more than 2.5 % of them makes the
  list not estimable.
* **Common population:** every score is ranked on the same probes — eligible probes with every
  feature of every model. If more than 1 % of eligible probes are excluded for missing
  features, the list is flagged and **inconclusive**.
* **Estimable** only with ≥ 20 failing probes from ≥ 10 people.
* Δ_blur = nAUC(M-primary) − nAUC(blur); Δ_detector = nAUC(M-primary) − nAUC(detector confidence).
  **Supported** if both 95 % intervals lie entirely below 0; **not supported** if either lies
  entirely above 0; otherwise **inconclusive**.
* **Primary verdict:** ArcFace R50 + SCRFD, and only if `clean` and `clean-sface` agree (phase-7
  rule). `raw` is descriptive. **Secondary verdict:** SFace + SCRFD, reported apart; it never
  changes the primary verdict.

### 3.8 Validation use and the precision appendix (A105)

`quality fit` reads the **training split only** (it refuses `val` and `test`)
and computes, from out-of-fold training results, the projection the plan's
appendix needs: training failures and failing people, projected validation
failures (× validation people / training people) and the projected
half-width of each delta (training half-width × √(training / validation
people)). After the owner approves the training-only steps, those numbers are
written into `plan_rq3.yaml`, the appendix set to `complete`, and the hash
re-frozen as a recorded decision. Only then does `study rq3` run.
**Validation outcomes are never used to fill it.**

## 4. Code walkthrough

| Module | Role |
|---|---|
| `studies/plan_rq3.yaml`, `plan_rq3.py` | frozen plan; `load()` refuses a changed file; `appendix_complete()` |
| `quality/features.py` | pure feature functions; `compute()` tabulates one split's research-set punches (split checked first, test refused, only that split's crops opened); `write()` freezes `quality/features-<split>.parquet` with a content hash; `load()` re-hashes |
| `quality/scores.py` | `p1_scores()`: template matrix, one genuine score per eligible probe, FTA/FTE/no-registration counts; `impostor_threshold()`, `fold_thresholds()` |
| `quality/model.py` | `Standardiser`, `fit_logistic()` (Newton, convergence check), `QualityModel` (score, serialise), `fold_of()`, `cross_validate()`, `canonical_hash()` |
| `quality/edc.py` | `Ranking` (tie blocks), `curve()`, `nauc()`, oracle curve and closed form, `gain()`, `estimable()`, `replicate_naucs()` |
| `studies/quality.py` | `population()` (common population, exclusion reasons), `fit()` / `fit_pipeline()` (train only, frozen model files), `load_model()` (hash, plan, split, list and feature-table checks), `compare()` (paired nAUC and deltas), `evaluate_pipeline()`, `run()`, `render()` |
| `cli_quality.py`, `cli.py` | `quality plan`, `quality features --split`, `quality fit`, `study rq3` |
| `privacy/forget.py` | `quality/features-*.parquet` rows of an erased person are removed; the table then fails its hash, so features must be rebuilt and models refitted before `study rq3` runs again |

Outputs (private folder only): `quality/features-<split>.parquet` + `.json`
(meta: counts by reason, hash — no ids); `quality/models/<model>__<crops>__<list>.json`
(coefficients, scaling, λ, cross-validation table, thresholds, counts with people
under 10 written "<10", precision projection, input hashes — no ids);
`runs/study-rq3-val-<time>/metrics.json` and `report.md` (aggregates only).

## 5. Files

**Created**

* `src/bharatface/studies/plan_rq3.yaml`, `src/bharatface/studies/plan_rq3.py`
* `src/bharatface/quality/__init__.py`, `features.py`, `scores.py`, `model.py`, `edc.py`
* `src/bharatface/studies/quality.py`, `src/bharatface/cli_quality.py`
* `tests/conftest_quality.py`, `tests/test_quality.py`, `tests/test_cli_quality.py`
* `docs/phases/PHASE_08_QUALITY_STUDY.md` (this file)

**Modified (minimal)**

* `src/bharatface/cli.py` — registers `quality …` and `study rq3`; study help text names RQ3
* `src/bharatface/privacy/forget.py` — one entry: `("quality/features-*.parquet", "pid")`
* `pyproject.toml` — package data includes `plan_rq3.yaml`
* `docs/04_DECISIONS.md` — A94–A105 appended
* `docs/08_DEVELOPMENT_PLAN.md` — phase 8 progress row

**Not modified:** `studies/plan.yaml` and `plan.py`, every Phase 7 study module,
protocols, exclusions, Phase 7 documents and results, `docs/07_STATUS.md`,
`DATA_DECISION_LOG.md`.

## 6. Synthetic verification

### 6.1 The synthetic world

`tests/conftest_quality.py` generates 112×112 textures (no photograph, no real
person), train/val/test people with registration and punch photos, phase-3-shaped
detection records (random and independent of failure), two embedding stores and
train + val lists (raw, clean, clean-sface). A punch is *hard* (very noisy
embedding, so its comparison almost surely fails) by a planted driver:

* **exposure** — under-exposed crops (mean −70 levels, texture unchanged): only brightness sees it;
* **blur** — Gaussian blur σ = 3: the blur baseline sees it directly;
* **base** — random, unpredictable failures.

### 6.2 Tests (59 new) and what they show

| Area | Tests |
|---|---|
| Plan | RQ3 plan frozen and reproducible; changed plan refused; Phase 7 plan hash unchanged and RQ3 absent from it; plan feature lists equal the code; M-primary disjoint from blur/confidence, no `score`/`blur` names; appendix pending |
| Features | brightness, clipping, contrast and asymmetry equal hand calculations; noise estimate recovers σ = 5/10/20 within 20 % and is 0 on a clean edge; Laplacian variance and gradient energy fall strictly with blur; determinism; BGR = gray; 6 invalid inputs rejected; missing-value statuses; zero-by-definition second face; NME cap; test refused with **zero** files opened; only the requested split's crops opened; missing/garbled crops recorded, never filled; meta contains no ids; a different table cannot overwrite a frozen one |
| Metric | hand-calculated curve; proportional ties and order-independence; constant score nAUC = 1 exactly; 400 random orders average 1 ± 0.01; oracle equals its closed form (F = 0.01 … 0.35) and no ranking beats it; closed-form hand values; weights = duplicated people; F = 0 not estimable; 20-failure / 10-people rule; bootstrap deterministic and zero-failure replicates counted |
| Model | planted coefficients recovered (1.5, −0.5, 0); deterministic; serialise round trip; non-convergence, one class, NaN, λ = 0 refused; constant feature; folds person-level and data-independent; cross-validation standardises on training folds only (a shifted held-out fold does not move the scaling); too few defined folds refused; ties → larger λ |
| Thresholds | impostor-only threshold gives the phase-7 decision for every genuine score; ties never split; not estimable below 10 expected false matches; **fold thresholds unchanged when every held-out person's genuine and impostor scores are changed** |
| Study | planted exposure factor → **supported** (both deltas below 0, both pipelines); blur-driven failures → **not** supported (Δ_blur interval reaches above 0); too few failures → not estimable, inconclusive; cleaner disagreement → inconclusive "depends on the cleaning model"; 3 % missing crops → excluded share flagged, inconclusive, same probes for every score; FTA/FTE counted not labelled, one label per probe; models frozen, hashed, fitted on train, never rewritten by the study; tampered, other-plan, other-split, other-list models refused; fit refuses val and test, run refuses test and train; appendix and phase-6 gates; reports and models pass the export gate and contain no pid, image id or path; `forget` reaches the feature tables and the study then refuses |
| CLI | `quality plan` needs no private data; test split refused for features/fit/rq3 **before** the private folder is opened; every command waits for phase 6; fit refuses val; end to end features → fit → rq3 refusing while the appendix is pending, then running; output aggregate-only; access-log entries with split recorded |

Smoke-run numbers on the synthetic world (validation side, `clean`, 200
replicates, ArcFace-like store), for orientation only — **synthetic, not
evidence about employees**:

| World | nAUC M-primary | nAUC blur | nAUC detector | Δ_blur (95 % CI) | verdict |
|---|---|---|---|---|---|
| exposure-driven | 0.715 | 0.994 | 1.030 | −0.279 (−0.339 to −0.232) | supported |
| blur-driven | 0.716 | 0.712 | 1.030 | +0.004 (−0.034 to +0.043) | inconclusive |

### 6.3 Test results

| Run | Result |
|---|---|
| Baseline before phase 8 (native) | 441 passed |
| `pytest tests/test_quality.py` (native) | 50 passed |
| `pytest tests/test_cli_quality.py` (native) | 9 passed |
| Full suite (native, `.venv`) | **500 passed** in 126 s |
| `ruff check .` | all checks passed |
| `ruff format --check .` | phase-8 files formatted; one pre-existing finding in a code block of `PHASE_07_CORE_STUDIES.md` (not touched in this phase) |
| Privacy guard (`--tree`) | passed: 186 files, 0 findings |
| Docker `test` service (network none), unmodified `make test-py` | stopped at `ruff format --check`: the same pre-existing finding in `PHASE_07_CORE_STUDIES.md`, before pytest ran |
| Docker `test` service, same steps with the format check limited to `src tests backend` | lint passed; formatting passed; **486 passed, 14 skipped** (model-weight tests, as in phase 7); coverage 95 % (new modules 94–100 %); privacy guard passed, 187 files, 0 findings |

### 6.4 Integrity and privacy checks

| Check | Result |
|---|---|
| `plan.yaml` SHA-256 | `10f322281481de3f90d2e2de227908ce907d20a42f36dc1ef6536ef82127ea6f`, unchanged |
| Phase 7 modules (`studies/*.py` existing files) | SHA-256 identical before and after |
| Private outputs (`runs/`, `protocols/`, `noise/`, `noise-sface/`, `embeddings/`) | 82 entries: names, sizes and modification times identical before and after; no `quality/` folder exists |
| RQ3 plan SHA-256 | `adfe014d5c1b9508dbb8857461c8a8df6f36eddd67399185e6d889eaf114bd61` at implementation; re-frozen at R5 as `26efb963b85177db98bf20dac34b35149d09ea3b909e09d5e12a6c02e1c53901` (§13) |
| Private data processed | none; no real-data command was run |
| Private `access.log` | last modified at the phase-7 RQ4 run (before this phase): no command wrote to the real private folder |
| Test split | never read; refusal tested at every entry point |
| Employee images displayed | none |
| New dependencies | none |
| Network | none used; Docker tests ran with `network_mode: none` |
| Git | no Git command run |

## 7. Defects found and fixed during development

1. **The first synthetic world did not isolate the planted factor.** Darkening by scaling
   intensity (× 0.25) also cut texture contrast, so the Laplacian-variance baseline "saw"
   darkness and the smoke run gave an ArcFace verdict of inconclusive. Fixed in the test world:
   under-exposure is now a pure mean shift with texture unchanged. No production code changed.
   Lesson recorded as a limitation: on real crops, Laplacian variance also falls with low
   exposure, so blur and brightness are not independent.
2. **`blur_hf_share` is not monotone under heavy blur.** It falls while image detail dominates;
   after strong blur, 8-bit quantisation noise (flat spectrum) dominates and the ratio rises.
   Kept as frozen (it only enters the descriptive M-full and M-pair); test narrowed to the range
   where it holds; recorded as a plan limitation. The deciding blur baseline (Laplacian variance)
   is strictly monotone.
3. **Plan YAML parse errors** (values beginning with `|`, one inner colon) — quoted before the
   hash was frozen.
4. **Run-directory name collision in a test** (two runs in one second; the existing
   `write_run` never overwrites) — the test runs the second study on a copy.

## 8. Limitations

* Comparison level only; acquisition and enrolment failures are outside the curve.
* Threshold uncertainty is not in the bootstrap intervals.
* Cleaning removes some genuine but hard photos, so clean lists lose failures a quality score
  should catch; raw failures include wrong-person photos, which no quality score can explain.
* M-primary features (brightness, contrast, noise, face size) still correlate with blur and
  detector confidence — in the synthetic blur world, M-primary reached nearly the blur
  baseline's nAUC through contrast and noise. "Beats" means a better ranking, not a cause.
* About 40–50 ArcFace failures are expected per clean validation list (phase-7 estimates);
  intervals will be wide and inconclusive is a likely outcome even if an effect exists. The
  precision appendix will quantify this from training data before validation is touched.
* The two clean lists share most probes: agreement shows robustness to the cleaner, not a
  replication.
* YuNet crops are not studied; probes without a YuNet face are excluded (if > 1 %, inconclusive).
* `blur_hf_share` rises again under heavy blur (quantisation floor).
* Scores are pipeline-specific; transfer is exploratory.
* Validation is reused by later phases; only the sealed test split is independent.
* Pretrained models, one company, one CPU laptop: not deployment evidence.

## 9. Real-data authorisations required (granted one at a time, 2026-11-15; see §13–§14)

Each step needs the owner's **separate** approval; each runs in the no-network
`lab` container; none touches the test split. Output of each is aggregates.

| # | Step | Command | Reads | Writes |
|---|---|---|---|---|
| R1 | Build the training lists | `protocols build --split train --list raw`, then `--list clean`, `--list clean-sface` (the latter two via the existing commands with the final exclusion lists) | train catalogue rows, exclusion lists | `protocols/train*/` |
| R2 | Training features | `quality features --split train` | train SCRFD crops, detection records, capture times | `quality/features-train.*` |
| R3 | Validation features | `quality features --split val` (no outcome is computed) | val SCRFD crops, detection records, capture times | `quality/features-val.*` |
| R4 | Fit, train-only failure counts and precision projection | `quality fit` | R1 + R2 + train embeddings | `quality/models/*.json` (6 files) |
| R5 | Complete the precision appendix | owner-approved edit of `plan_rq3.yaml` from R4's `precision` blocks; new hash; recorded decision | R4 output only | plan file, `plan_rq3.py`, decision log |
| R6 | Validation study | `study rq3 --split val` | val lists, R3, models, val embeddings | `runs/study-rq3-val-<time>/` |

For R1, note: `protocols build --list clean` for **train** writes the
`protocols/train-clean/` folder only; existing validation lists are not
touched. The clean-sface training list is built with `protocols build --split
train --list clean-sface` from the existing (final) SFace exclusion list; no
re-audit is needed because both audits covered train and validation.

## 10. How to run — only after the approvals in §9

```sh
# inside the lab container (network none), in this order, each separately approved
bharatface quality plan                         # no private data
bharatface protocols build --split train --list raw
bharatface protocols build --split train --list clean
bharatface protocols build --split train --list clean-sface
bharatface quality features --split train
bharatface quality features --split val
bharatface quality fit                          # train only; prints counts and the precision projection
# -> owner reviews the projection; plan_rq3.yaml appendix completed and re-frozen (decision)
bharatface study rq3 --split val                # refuses while the appendix is pending
```

## 11. Git commands for the owner (not run)

```sh
git status
git add src/bharatface/studies/plan_rq3.yaml src/bharatface/studies/plan_rq3.py \
        src/bharatface/quality/ src/bharatface/studies/quality.py src/bharatface/cli_quality.py \
        src/bharatface/cli.py src/bharatface/privacy/forget.py pyproject.toml \
        tests/conftest_quality.py tests/test_quality.py tests/test_cli_quality.py \
        docs/04_DECISIONS.md docs/08_DEVELOPMENT_PLAN.md docs/phases/PHASE_08_QUALITY_STUDY.md
git commit -m "Phase 8 (RQ3): frozen quality-study plan, features, model, discard curve, study (synthetic only)"
git push
```

## 12. Status and next

**Synthetic Phase 8 implementation complete (2026-11-15).** Plan frozen
(appendix pending), code and 59 synthetic tests complete, no real data
processed, no RQ3 finding. Next: the owner's decisions on R1–R6 (§9); after
R6, a part 2 of this document with the validation results.

## 13. Real-data steps R1–R5 (owner-approved one at a time, 2026-11-15)

All ran in the `lab` container (network none, 4 GB, 3 CPUs). From R2 on, the
current `src/` was mounted read-only and put first on the Python path, because
the lab image predates phase 8 (owner's option A); the image was not rebuilt.
Before and after every step, hashes of the protected files were compared:
nothing existing changed.

| Step | Output | Key aggregates |
|---|---|---|
| R1 training lists | `protocols/train`, `train-clean`, `train-clean-sface` | P1 probes 9,701 / 9,366 / 8,843; P1 hashes `40367995…`, `50004068…`, `140a4404…`; final exclusions `e9994355…`, `8a7c7b0f…` reused |
| R2 training features | `quality/features-train.*`, hash `0011106f…` | 9,701 probes, all with features, 0 null values |
| R3 validation features | `quality/features-val.*`, hash `c562c2c4…` | 4,083 probes, all with features, 0 null values; no score or outcome computed |
| R4 models | `quality/models/*.json` (6) | all converged (≤ 6 iterations); ArcFace failures 262 raw / 42 clean / 46 clean-sface; SFace 780 / 540 / 313 |
| R5 appendix | `plan_rq3.yaml` re-frozen `26efb963…` (A106) | projections below |

**Precision appendix (training-only; validation people = 357):**

| Model | Training failures (people) | Projected validation failures (people) | Projected estimable | Projected half-width, blur / detector |
|---|---|---|---|---|
| ArcFace · raw | 262 (138) | 105.6 (55.6) | yes | 0.147 / 0.119 |
| SFace · raw | 780 (256) | 311.1 (103.2) | yes | 0.074 / 0.067 |
| **ArcFace · clean** | 42 (12) | **17.6 (5.0)** | **no** | 0.332 / 0.320 |
| SFace · clean | 540 (153) | 225.5 (64.3) | yes | 0.096 / 0.084 |
| **ArcFace · clean-sface** | 46 (16) | **20.6 (7.2)** | **no** | 0.285 / 0.272 |
| SFace · clean-sface | 313 (121) | 139.5 (54.3) | yes | 0.075 / 0.085 |

**Low statistical power for the primary verdict.** ArcFace R50 + SCRFD fails
rarely on the cleaned lists, so both deciding lists are projected below the
frozen minimum of 20 failures from 10 people. The primary verdict is
therefore expected to be *inconclusive (not estimable)*: the data cannot
answer RQ3 for ArcFace on cleaned lists, which is **not** evidence that the
learned score fails. The 20/10 rule was not relaxed. The secondary SFace
analysis is projected estimable on every list. Projections use all 357
validation people against the training comparison population, so they are
slightly generous.

**Model binding (A106).** The models were fitted under the pre-appendix hash
`adfe014d…`. The appendix lists that hash and each model's own hash, and
`study rq3` accepts exactly those six models (verified on the real files);
any other model fitted under an old plan is refused. Tests: 502 pass natively
(2 new: appendix completeness and the binding rule; 3 updated to simulate a
pending appendix and to avoid a same-second run-name collision).

**R6** ran after the owner's approval; results in §14.

## 14. RQ3 validation results (R6, run 2026-11-15 19:20 UTC)

### 14.1 Run and integrity

| | |
|---|---|
| Command (once, lab container, network none, `src/` mounted read-only) | `bharatface study rq3 --split val` |
| Run | `study-rq3-val-2026-11-15T19-20-59` (private folder, `runs/`) |
| `metrics.json` SHA-256 | `33422951e3cb11d6a9368a0942058301761cf3873c5a7fa1f53a3b15c86f8977` |
| `report.md` SHA-256 | `69bbceb2afbd208e01b22ab1b2818b974f92f28a1e3aba945c04cf25c0b05608` |
| Plan recorded in the run | `26efb963b85177db98bf20dac34b35149d09ea3b909e09d5e12a6c02e1c53901` |
| Models | the six R4 models, accepted through the A106 allow-list (hashes as in §13) |
| Bootstrap | 1,000 identity replicates, seed 20261112; labels at each validation list's own impostor threshold, FMR 0.001 |
| Checks | preflight passed (plan, model, feature and list hashes; no earlier RQ3 run; test refused); outputs pass the export gate, contain no pid, image name or path; 80 protected files byte-identical before and after |

### 14.2 Population and failures

No probe was excluded for missing features (excluded share 0 % on every
list), none failed to acquire, none lacked a registration; 8 probes per list
are outside the curve as failures to enrol. No bootstrap replicate drew zero
failures. Counts of people under 10 are written "<10" (export rule).

| List · pipeline | Probes / eligible / included | People | Failures (failing people) | Failure rate | Threshold (achieved FMR) | Estimable |
|---|---|---|---|---|---|---|
| raw · ArcFace | 4,083 / 4,075 / 4,075 | 352 | 120 (55) | 2.94 % | 0.30227 (0.001000) | yes |
| raw · SFace | 4,083 / 4,075 / 4,075 | 352 | 309 (109) | 7.58 % | 0.39621 (0.001000) | yes |
| clean · ArcFace | 3,984 / 3,976 / 3,976 | 338 | 42 (12) | 1.06 % | 0.30166 (0.001000) | yes |
| clean · SFace | 3,984 / 3,976 / 3,976 | 338 | 224 (73) | 5.63 % | 0.39463 (0.001000) | yes |
| clean-sface · ArcFace | 3,779 / 3,771 / 3,771 | 315 | 38 (<10) | 1.01 % | 0.30005 (0.000999) | **no** |
| clean-sface · SFace | 3,779 / 3,771 / 3,771 | 315 | 125 (53) | 3.31 % | 0.39193 (0.000999) | yes |

### 14.3 nAUC with 95 % identity-bootstrap intervals

nAUC = mean miss rate over 0–20 % discarded ÷ miss rate with nothing
discarded; 1 = random, lower = better; the oracle (failures discarded first) is
the best attainable. M-full and M-pair are descriptive ablations. For ArcFace
clean-sface the bootstrap is not run because the list is not estimable, so
only point values exist.

| List · pipeline | M-primary | blur | detector confidence | M-full (descr.) | M-pair (descr.) | oracle |
|---|---|---|---|---|---|---|
| raw · ArcFace | 0.583 (0.444 to 0.694) | 0.982 (0.918 to 1.037) | 0.909 (0.820 to 0.976) | 0.578 (0.437 to 0.690) | 0.655 (0.544 to 0.756) | 0.0744 |
| raw · SFace | 0.857 (0.791 to 0.911) | 0.961 (0.911 to 1.001) | 0.936 (0.893 to 0.972) | 0.841 (0.771 to 0.903) | 0.873 (0.812 to 0.923) | 0.1946 |
| clean · ArcFace | 0.976 (0.898 to 1.064) | 0.969 (0.782 to 1.063) | 0.953 (0.811 to 1.070) | 0.886 (0.668 to 0.993) | 0.871 (0.653 to 0.988) | 0.0266 |
| clean · SFace | 0.970 (0.916 to 1.016) | 0.948 (0.885 to 0.999) | 0.954 (0.908 to 0.995) | 0.983 (0.932 to 1.023) | 0.976 (0.923 to 1.017) | 0.1436 |
| clean-sface · ArcFace | 0.999 (point only) | 0.991 (point only) | 0.948 (point only) | 0.946 (point only) | 0.899 (point only) | 0.0253 |
| clean-sface · SFace | 0.998 (0.925 to 1.053) | 0.928 (0.830 to 1.005) | 0.950 (0.883 to 1.002) | 0.998 (0.938 to 1.045) | 0.926 (0.855 to 0.983) | 0.0838 |

### 14.4 Paired deltas and list results

Δ = nAUC(M-primary) − nAUC(baseline), paired on the same replicates, probes
and labels. Supported needs both intervals below 0; not supported needs either
above 0.

| List · pipeline | Δ vs blur | Δ vs detector confidence | List result | Reason |
|---|---|---|---|---|
| raw · ArcFace | −0.399 (−0.542 to −0.289) | −0.326 (−0.452 to −0.223) | supported (descriptive) | both intervals below 0 |
| raw · SFace | −0.104 (−0.185 to −0.035) | −0.079 (−0.147 to −0.022) | supported (descriptive) | both intervals below 0 |
| clean · ArcFace | 0.007 (−0.127 to 0.244) | 0.023 (−0.121 to 0.195) | inconclusive | both intervals include 0 |
| clean · SFace | 0.022 (−0.045 to 0.098) | 0.017 (−0.049 to 0.082) | inconclusive | both intervals include 0 |
| clean-sface · ArcFace | 0.008 (point only) | 0.051 (point only) | inconclusive | not estimable: fewer than 10 failing people |
| clean-sface · SFace | 0.070 (−0.037 to 0.169) | 0.049 (−0.029 to 0.112) | inconclusive | both intervals include 0 |

### 14.5 Verdicts

* **Primary — ArcFace R50 + SCRFD: inconclusive.** On `clean` the curve is
  estimable (42 failures from 12 people, just above the frozen minimum of 20
  from 10), but both delta intervals include 0. On `clean-sface` the curve is
  **not estimable**: 38 failures, but from fewer than 10 people, so the frozen
  rule (20 failures from at least 10 people) is not met. The rule was not
  changed. The combined reason printed by the run, "the same on every deciding
  list", is literally true but hides that the two lists are inconclusive for
  different reasons.
* **Secondary — SFace + SCRFD: inconclusive.** Estimable on both clean lists,
  with both delta intervals including 0 on each. It is reported separately and
  does not replace the primary verdict.
* **Raw — descriptive only.** Both pipelines show the learned score ahead of
  both baselines (all four intervals below 0). Raw failures include
  wrong-person and other label-noise photos that the cleaned lists remove, so
  raw never decides (A87, A104).

**What "inconclusive" means here.** The data do not show that the learned
score beats blur and detector confidence on cleaned lists, and they do not show
that it is worse: every deciding interval includes 0. The point estimates on
the clean lists lean slightly against the learned score (Δ between +0.007 and
+0.070), and the descriptive M-full and M-pair do better than M-primary on
ArcFace clean, all with wide intervals. None of this is a finding.

### 14.6 Raw versus cleaned lists

The learned score's advantage on raw (Δ vs blur −0.399 ArcFace, −0.104 SFace)
does not appear on either cleaned list, for either pipeline. One possible
reading — **not tested here** — is that on raw the score partly picks up the
wrong-person or noisy photos that cleaning removes. The two cleaned lists agree
with each other (inconclusive on both, for both pipelines), so the result does
not depend on which model built the clean list.

### 14.7 Sensitivity and exploratory transfer (descriptive)

Labels at the **training** threshold instead of each validation list's own
give the same picture on every list. For ArcFace clean, one replicate drew no
failure at that threshold (999 of 1,000 used; counted). Transfer = the other
pipeline's M-primary ranked on this pipeline's failures.

| List · pipeline | Training threshold | Failures at it | Δ vs blur | Δ vs detector confidence | Transfer: other pipeline's M-primary, nAUC |
|---|---|---|---|---|---|
| raw · ArcFace | 0.29767 | 119 | −0.402 (−0.552 to −0.291) | −0.328 (−0.459 to −0.225) | 0.654 (0.510 to 0.760) |
| raw · SFace | 0.39198 | 288 | −0.105 (−0.189 to −0.034) | −0.080 (−0.150 to −0.019) | 0.828 (0.755 to 0.892) |
| clean · ArcFace | 0.29664 | 41 | 0.007 (−0.129 to 0.256) | 0.024 (−0.126 to 0.199) | 0.972 (0.827 to 1.042) |
| clean · SFace | 0.39095 | 205 | 0.023 (−0.045 to 0.098) | 0.028 (−0.035 to 0.094) | 0.964 (0.911 to 1.003) |
| clean-sface · ArcFace | 0.29331 | 35 | not estimable | not estimable | not computed (list not estimable) |
| clean-sface · SFace | 0.38961 | 117 | 0.049 (−0.067 to 0.154) | 0.052 (−0.027 to 0.117) | 0.980 (0.918 to 1.029) |

### 14.8 Projected (training) versus actual (validation) failures

| List · pipeline | Projected failures (people), §13 | Actual failures (people) | Training failure rate (R4) | Validation failure rate |
|---|---|---|---|---|
| raw · ArcFace | 105.6 (55.6) | 120 (55) | 2.72 % | 2.94 % |
| raw · SFace | 311.1 (103.2) | 309 (109) | 8.11 % | 7.58 % |
| clean · ArcFace | 17.6 (5.0) | **42 (12)** | 0.45 % | 1.06 % |
| clean · SFace | 225.5 (64.3) | 224 (73) | 5.80 % | 5.63 % |
| clean-sface · ArcFace | 20.6 (7.2) | **38 (<10)** | 0.52 % | 1.01 % |
| clean-sface · SFace | 139.5 (54.3) | 125 (53) | 3.56 % | 3.31 % |

The projection scales the training count by the number of people (357 / training
people), assuming the same failure rate per person. Where failures are spread
over many people (all SFace lists, ArcFace raw) it was close. On the ArcFace
cleaned lists the failures are concentrated in a handful of people — 12 and 16
in training — so how many failures validation receives depends on which few
failing people happen to be in it; validation's ArcFace failure rate was about
twice the training rate. The projection therefore underestimated the count
(42 vs 17.6; 38 vs 20.6), yet the outcome it warned about held: few failing
people, wide intervals (ArcFace clean Δ vs blur −0.127 to 0.244) and one list
not estimable. The projection was informational; estimability was decided only
by the frozen rule on the actual validation counts.

### 14.9 Limitations of this result

* Low power for the primary pipeline: failures on the cleaned lists come from
  very few people, so only a large effect could have been detected.
* Threshold uncertainty is not in the intervals (labels fixed at the point threshold).
* Comparison level only; the 8 failure-to-enrol probes per list are outside the curve.
* Cleaning removes some genuine but hard photos, censoring failures a quality
  score might catch; raw includes failures no quality score can explain.
* M-primary still correlates with blur and detector confidence; "beats" would
  mean a better ranking, not a cause.
* Validation only, reused by later phases; pretrained models, one company, CPU
  laptop. Not deployment evidence; the sealed test split (phase 11) is the only
  independent check.

**Next:** owner review of these results. Phase 9 is not started.
