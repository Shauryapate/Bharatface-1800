# Phase 9 — Learned components on frozen embeddings (RQ6): frozen plan

**Status (2026-11-19): Phase 9.0 frozen; amended once before R1 (A110).** The
analysis plan `src/bharatface/studies/plan_rq6.yaml` was frozen on 2026-11-18
(A108) and re-frozen on 2026-11-19 at SHA-256
`b42dc7c68aa8b773cb9addb9dd481a4db1591e02b0a8ff9fbf06c0029e5919a3`; the only
change was `inputs.embeddings` (§14). The hash is pinned in
`studies/plan_rq6.py`. The training steps read a separate training-only
configuration `plan_rq6_train.yaml`
(`452944d854f320e2c647d2d7acb67403289072acb59a1fd5e77f12e658b6fd97`). The
appendix `src/bharatface/studies/plan_rq6_appendix.yaml` stays pending, with its
own hash.

Phase 9.1 code is built and tested on synthetic data only (§13). No model has been
fitted on real data, and no RQ6 number exists on real data. The test split stays sealed until phase 11.

**Note (2026-12-15; the text above and §12 are kept as written).** Since that
status was written, the R0a and R0b training stores have been built under the
approved R0 runner (A131, A132), the secure binding check was added (A135, §14.12),
the code manifest was re-approved (A136), and the unresolved R0b interval was
accepted as residual uncertainty (A137). `studies/plan_rq6.py` now checks the
plan hash (§12's first item is out of date). The pair check, P2, `fusion/`, R1, R2
and R3 have not run; each needs separate owner approval. The current status is in
[`07_STATUS.md`](../07_STATUS.md), Dashboard.

| | |
|---|---|
| Question | RQ6 — can small models trained on frozen embeddings narrow the cross-quality gap? |
| Hypothesis (research plan) | Quality-aware score fusion lowers cross-quality FNMR on unseen identities; calibration makes scores usable as probabilities |
| Sub-hypotheses | **H6a** fusion lowers P1 FNMR at FMR 0.001 · **H6b** calibrated fusion scores lose at most δ bits to perfect calibration |
| Pipelines | **primary SFace + SCRFD** (the RQ6 verdict) · **secondary ArcFace R50 + SCRFD** (own verdict, reported apart; phase-10 reference) |
| Files | `plan_rq6.yaml` (frozen, amended A110) · `plan_rq6_train.yaml` (training-only configuration) · `plan_rq6_appendix.yaml` (pending; synthetic benchmark record filled) |
| Private data processed | phase 9.0: one approved aggregate-only read, the phase-7 RQ1 `metrics.json` (§3); nothing else |
| Decisions | A108, A109, A110 |

Contents: 1 objective · 2 decisions · 3 inputs · 4 systems · 5 training
and leakage control · 6 calibration · 7 statistics and verdicts · 8 phase-10
inputs · 9 privacy, forget and reproducibility · 10 synthetic tests required ·
11 limitations · 12 what is not done.

---

## 1. Objective

Development plan row 9 asks to close the cross-quality gap without touching
the backbone, using calibration and quality-aware score fusion trained on the
training split. The projection head is **deferred**: it would need PyTorch
(A8), which is not a dependency.

The research-plan hypothesis had no success rule. This plan supplies one,
fixed before any RQ6 number exists: H6a and H6b, each with an interval rule.

## 2. Decisions (A108, 2026-11-18)

| Item | Decision |
|---|---|
| Primary pipeline | **SFace + SCRFD**; ArcFace R50 + SCRFD secondary (same rules, own models and verdict) |
| Phase-10 reference | ArcFace R50 + SCRFD; no new target |
| Tuning | person-grouped cross-validation inside the training split only; validation read once, for the verdict |
| Test split | sealed until phase 11 |
| Projection head | deferred |
| RQ3 inconclusive | does not block RQ6 |
| Optimiser (U1) | max \|gradient\| < 1e-8, cap 100 iterations; each refusal classed as data degeneracy or numerical failure |
| Cllr_min test tolerance (U2) | 1e-9 bits against brute-force PAV |
| C1 separation (U3) | two-sided overlap rule; no fallback start |
| Representations (U4) | float32 for every miss rate; float64 for calibration |
| Size-matched analysis (U5) | **dropped** (it decided nothing) |
| Benchmark record (U6) | kept in the appendix |
| Genuine-failure minimum (U7) | ≥ 20 baseline failures from ≥ 10 people (§7.2) |
| Negative gap (U8) | gap quantities only when the baseline gap lies above 0; condition 2 tested without a ratio (§8) |
| Reproduction reference (U9) | pinned (§3) |
| Appendix (U10) | separate file, own hash |

**Why SFace is primary.** The choice rests on **training-only power**. The
frozen RQ3 appendix (`plan_rq3.yaml`) was computed from the training split;
validation contributed only its size, 357 people. It projects these P1
comparison-level validation failures:

| Pipeline | clean | clean-sface |
|---|---|---|
| SFace + SCRFD | 225.5 from 64.3 people | 139.5 from 54.3 people |
| ArcFace R50 + SCRFD | 17.6 from 5.0 people | 20.6 from 7.2 people |

Only SFace is projected to meet the genuine-failure minimum on both decide
lists. A primary analysis already projected not to be estimable would answer
nothing. RQ6 also asks about narrowing a gap, and SFace is the permissively
licensed pipeline (Apache 2.0).

**Disclosure.** The phase-7 RQ1 validation results were known when this
choice was made. ArcFace's clean-list gap intervals include 0; SFace's lie
above 0. Those results are not the basis of the choice. The RQ6 statistics
themselves (fusion change D, calibration loss) had not been computed on any
data. The choice reverses the ArcFace-primary decision made earlier the same
day, after an independent review.

**Caveat.** The projections count comparison-level P1 failures over RQ3's
population. RQ6's population M is smaller, and its primary level is end to end.

## 3. Inputs (exact hashes)

| Input | SHA-256 |
|---|---|
| Training features `quality/features-train` (R2) | `0011106fbcdaccaf4240292bd071f5bfab6276b76b67f65991464df674af44c8` |
| Validation features `quality/features-val` (R3) | `c562c2c47fdf18747458cec2507044cdeb61f38f73d47cb639de2fee33c18e81` |
| Training list `train`, P1 (R1) | `40367995abd5d9b69157c40cd738e93fae6ac7e605d34629df8d6812bc57a49c` |
| Training list `train-clean`, P1 (R1) | `50004068968f208773eb6452000d906417afc36de2ee74f4a58a79b668a7da60` |
| Training list `train-clean-sface`, P1 (R1) | `140a440402a9a22815935a2e2aa1390f928c8291d2755bd953b939805ddb2f76` |
| Final exclusions, clean | `e9994355a18b67123f988bde11f71b4494f3b872ee86f8245803d8db5c291316` |
| Final exclusions, clean-sface | `8a7c7b0f8ae219c96e39932a35255c4a13e7770c9ec688cec0b24e8f75f10a7f` |
| Phase-7 RQ1 reference `metrics.json` (run `study-rq1-val-2026-11-15T04-49-12`, plan `10f32228…`) — **study only** | `5e37d803119c37b438c1b77bd12e6c85366f468f8923895092289c3abc9227fe` |
| Training list `train`, P2 (R1) — **training steps** | `4048c3b83a049a73c13a68bdd5ab7f8c794a8c0f7d646dce21c726a8872121f5` |
| Training list `train-clean`, P2 (R1) | `c0e6220339a331dbe3e406e9f5805db7ddd5f45d77bd98c273652f7ef79c4fc1` |
| Training list `train-clean-sface`, P2 (R1) | `f5f0d82b171c01fec27f6fdc3db6bc382f8389f17f508a209d00c62a9dc4a14b` |
| Validation lists | phase-7 frozen raw, clean, clean-sface P1 and P2; hashes read from their meta and recorded by every run |
| Embeddings | `sface__scrfd`, `arcface_r50__scrfd`; hashes recorded at fit |

**How the reference run was read.** It is the only RQ1 run in the private
folder. Its plan hash and its ArcFace clean-list intervals match
[PHASE_07 §RQ1](PHASE_07_CORE_STUDIES.md).

**Out-of-band read (not in `access.log`).** On 2026-11-18, with the owner's
approval for this one step, Claude Code read the phase-7 RQ1 run directly on
the host, read-only, outside the no-network lab container and not through a
`bharatface` command; `access.log` therefore has no entry. Read: the names of
the `runs/study-rq1-*` directories (one found), the SHA-256 of its
`metrics.json`, and these aggregate fields — run name, split, lists, plan
hash, overall verdict, and the ArcFace clean-list 95 % intervals used to match
it to PHASE_07. No identifier, image, embedding or other file was opened. The
read is not to be repeated; phase 9.1's `study rq6` will re-check this file's
hash through the gated, logged path.

**Features.** The 17 M-primary features of `quality-features/v1` (pixel and
geometry), punch photos only. **Not used:** RQ3 model predictions, the blur
family, detector confidence, registration timestamps (D-016), identity, or
anything from the embeddings beyond the cosine.

## 4. Systems

| System | Score |
|---|---|
| **B0** baseline | s, the cosine (template = maximum over registration photos, A64) |
| **C1** calibration | L = a + b·s, unpenalised logistic regression, balanced classes |
| **F1** fusion | z = b0 + c·x + exp(η)·s, η = g0 + g·x; the slope on s is always positive |
| **F1_cal** | L = logit(Q(z)), Q a PAV map from training out-of-fold scores, bounded by ε = 1e-4 |

- **C1 refusals (two-sided).** On rows with positive weight, C1 is refused in
  these cases:
  - degenerate data: only one class, or a constant score;
  - separation, unless min genuine < max impostor **and** max genuine > min
    impostor (ties at the boundary count as separation);
  - after fitting, b ≤ 0 or |ln b| > 50.

  A refused C1 refuses F1 on the same fitting set, with no fallback start.
- **F1 fit.**
  - Method: damped exact Newton with Armijo backtracking, started from C1.
  - Penalty λ from {1e-4 … 10}.
  - Converged when max |gradient| < 1e-8 within 100 iterations.
  - A failed fit is refused and never retried; each refusal is classed as
    data degeneracy or numerical failure.
- **P2** applies the P1-trained F1 and Q as a transfer evaluation.
- **Impostor thinning (training only).** The top 1 % of impostors by score is
  kept. The rest are kept at 1 in 100 by a fixed hash of identifiers and given
  weight 100, a Horvitz–Thompson estimate conditional on the hash. Evaluation
  never uses the thinned sample.

## 5. Training, cross-validation and leakage control

- **Folds:** `int(sha256("rq6-folds/v1:" + pid)[:16], 16) mod 5`. Every probe
  of a person is in one fold, and inner levels reuse the folds.
- **Fitting set S:** genuine comparisons of S's probes, plus impostor
  comparisons whose probe and template people are **both** in S.
  Standardisation, the thinning threshold, C1 and λ come from S only.
- **Held-out set H:** scored only on comparisons internal to H. Cross-set
  pairs are never scored.
- **λ selection:** by mean held-out end-to-end P1 FNMR.
  - A fold is usable with ≥ 1 genuine and ≥ 10,000 internal impostor
    comparisons.
  - At least 3 of 5 folds must be usable (3 of 4 inner, 2 of 3 inner-inner).
  - Ties go to the larger λ.
- **Validation** is read once, by the final run, after the plan and appendix
  are frozen. Nothing from validation feeds back. Fit commands refuse val and
  test.

## 6. Calibration methodology

- **Two paths.** Miss rates use the unchanged phase-4 `VerificationData`
  (float32), and the number of F1 scores merged by that cast is reported.
  Calibration uses float64, never cast, with groups formed by exact equality.
- **Q:** weighted PAV.
  - Weights: genuine 0.5/N_gen and impostor 0.5/N_imp (comparison-weighted).
  - Posteriors are bounded to [ε, 1−ε], so |LLR| ≤ 9.21.
  - Fitted on pooled out-of-fold training scores; needs ≥ 3 of 5 folds.
- **Cllr** = 0.5 [mean over genuine of log2(1 + e^−L) + mean over impostors of
  log2(1 + e^L)], with shared bootstrap weights.
- **Cllr_min:** exact weighted PAV on equal-score groups. A fast run-merging
  method equals brute force for any non-negative weights.
- **Cllr_cal** = Cllr − Cllr_min, reported separately for P1 and P2.
- **δ:** nested cross-validation inside training. loss_k = Cllr(fold k; Q_k) −
  Cllr_min(fold k), and δ is the mean of the defined loss_k (≥ 3 of 5). It is
  fixed in the appendix before validation. δ may be lenient; this is
  disclosed.
- **Reported, decide nothing:** sensitivity runs at ε = 1e-5 and 1e-3,
  reliability diagrams, and C1 results.

## 7. Statistics and verdicts

### 7.1 Common rules

- **Bootstrap:** identity bootstrap, 1,000 replicates, seed 20261112. One set
  of draws per pipeline × list is shared by every system and protocol, so all
  comparisons are paired.
- **Threshold:** recomputed per replicate from impostors; ties are rejected.
- **Impostor-side estimability:** 0.001 × impostor comparisons ≥ 10.
- **Populations:**
  - **A** reproduces phase-7 RQ1 exactly. A reproduction gate requires the
    reference run to be matched to 6 decimals, or the study stops.
  - **M** (confirmatory) is A minus punches without features.
  - More than 1 % of punches missing features makes a list inconclusive.

### 7.2 Genuine-failure minimum (U7)

A quantity is estimable on a decide list only if the **baseline B0** has
**at least 20 genuine failures from at least 10 people**. They are counted on
M, end to end, at the point (unbootstrapped) B0 threshold for FMR 0.001 from
the impostor comparisons of M for that protocol and list — the same threshold
as the point FNMR. A genuine score equal to the threshold counts as a failure.

- **Which counts apply:** H6a needs the P1 count. The gap quantities need the
  P1 count and the P2 count, each separately. H6b is exempt, because Cllr uses
  every genuine comparison, not only failures.
- **Why:** an identity bootstrap with only a handful of failing people mostly
  draws replicates where those people are absent, and the interval then
  reflects who was drawn rather than the population.
- **Why on the baseline:** counting on B0 keeps the gate independent of the
  system under test.
- **Origin:** the rule is A104's, reused unchanged.

### 7.3 H6a — fusion

D = FNMR_P1(F1) − FNMR_P1(B0), on M, end to end.

| Verdict | Rule |
|---|---|
| Supported | the 95 % interval is entirely below 0 on both clean and clean-sface |
| Not supported | the interval is entirely above 0 on either list |
| Inconclusive | otherwise, not estimable, or F1_final refused |

### 7.4 H6b — calibration

Decided on P1 Cllr_cal of F1_cal, on M.

| Verdict | Rule |
|---|---|
| Supported | the 95 % upper bound ≤ δ on both decide lists |
| Not supported | the 95 % lower bound > δ on either list |
| Inconclusive | otherwise, or δ or Q not estimable |

*Note of 2026-12-19 (not a change to §7.4).* The frozen plan
(`src/bharatface/studies/plan_rq6.yaml`, `h6b_calibration`) defines the
inconclusive case more widely than the table above: `inconclusive: otherwise,
or delta or Q not estimable, or F1_final refused`. A refused F1_final therefore
also gives "inconclusive" for H6b. The frozen plan governs.

### 7.5 Overall

- **Per pipeline:** supported only if H6a and H6b are both supported; not
  supported if either is not supported; otherwise inconclusive.
- **Lists:** a verdict stands only if both clean lists give it; raw is
  descriptive.
- **Which verdict counts:** the RQ6 verdict is SFace's. ArcFace's is reported
  apart and is expected to be not estimable.
- **Multiple testing:** there is one primary pipeline, and every component
  must be supported on both lists, so no correction is needed.
- **Precision projection:** before validation, the appendix records it from
  training only (B0 failures and failing people for P1 and P2, and the
  projected half-width of D). An inconclusive result can then be read as
  limited power.

## 8. Phase-10 inputs (no RQ6 verdict, no fine-tuning decision)

The [development plan §7](../08_DEVELOPMENT_PLAN.md) wording is unchanged.

- **Model:** ArcFace R50 + SCRFD with its own F1. The same quantities are
  reported for SFace, with no decision role.
- **Gaps:** G_B0 = FNMR_P1(B0) − FNMR_P2(B0) and G_F1 = FNMR_P1(F1) −
  FNMR_P2(F1), on M, end to end. The changes in each protocol, dP1 and dP2,
  are always reported.
- **When the gap quantities apply:** only when the 95 % interval of G_B0
  lies **entirely above 0** and the P1 and P2 failure minimums hold.
  - If the interval lies below 0, the report says "not applicable:
    cross-quality matching is not harder".
  - If it includes 0, the report says "not applicable".
- **Condition 1:** the interval of G_F1 lies entirely above 0 on both clean
  lists. **No target is set.**
- **Condition 2, tested without a ratio:** L = G_F1 − 0.5·G_B0, per
  replicate. L > 0 means fusion recovered less than half of the gap.
  Condition 2 holds if L's lower 95 % bound is above 0 on both clean lists.
  This avoids dividing by a gap that can be small in some replicates.
- **R** = (G_B0 − G_F1) / G_B0 is reported beside L, **descriptive only**.
  Replicates with G_B0 ≤ 0 are counted and give no R, and its interval may be
  heavy-tailed.
- **Expectation:** ArcFace's clean-list gap intervals include 0, so condition
  1 is expected not met and condition 2 not applicable.

## 9. Privacy, forget and reproducibility

- **Outputs:**
  - Aggregates only; groups under 10 people are written "<10".
  - Every output passes the export gate, including the A107 identifier rules.
  - No pid, image id, path or employee id appears in any output, log or model
    file. Models hold coefficients, standardisation constants, PAV breakpoints
    and counts.
- **Identifiers:** the thinning and fold hashes read identifiers in memory
  only.
- **Data access:**
  - RQ6 reads embeddings, feature tables and protocol lists, and never opens
    photos or crops.
  - Every real-data step runs in the no-network lab container, one approved
    step at a time, logged.
- **Forget:**
  - `forget` rewrites the feature tables and protocol lists, so their hashes
    change. RQ6 then refuses until features are rerun and everything is
    refitted.
  - Any RQ6 table holding a pid or image id must join
    `forget.PID_TABLE_GLOBS` in phase 9.1, with a test.
- **Reproducibility:**
  - Fixed seeds, and folds assigned by a hash of the pseudonymous ID.
  - Plan, appendix and input hashes are pinned and recorded by every model and
    run.
  - Because the appendix is a separate file, filling it never changes the
    plan hash.

## 10. Synthetic tests required (phase 9.1, before any real-data step)

All tests use generated data only.

| Area | Must show |
|---|---|
| C1 | the eight boundary cases (forward and reverse separation, boundary ties, minimal overlap, zero-weight rows, negative slope, constant score, one class); refusal passed on to F1 |
| Optimiser | gradient and Hessian match central differences; convergence on the benchmark cases; each refusal reachable and correctly classed |
| Thinning | inclusion probability and weight; deterministic selection; ties at the threshold |
| Folds, leakage | assignment by person; internal comparisons only; statistics from S only; fit refuses val/test; study refuses train/test |
| PAV, Cllr | hand-computed values; compressed PAV = brute force within 1e-9 bits; undefined replicates counted |
| Representations | float32 merges counted; calibration path never cast |
| Failure minimum | 19 failures, or 20 from 9 people, gives not estimable; 20 from 10 gives estimable; counted on B0; P1 and P2 separately for the gap |
| Planted worlds | quality-dependent failures → H6a supported; no signal → not supported or inconclusive; miscalibration → H6b not supported; separated data → refusal |
| Gap | interval above 0 → L and R computed; including or below 0 → not applicable; L > 0 exactly when less than half is recovered |
| Gates | a changed phase-7 number or reference hash stops the study; changed input, plan or appendix hash refuses; `forget` makes the study refuse; outputs pass the export gate |

## 11. Limitations

- **Scope:** probe-side quality only. F1 and Q are fitted on P1 and
  transferred to P2.
- **Pipeline choice:** the primary pipeline was chosen after the phase-7
  validation results were known, on training-only power. The RQ6 statistics
  themselves were unseen.
- **ArcFace:** almost no clean-list gap and few failing people, so its verdict
  is expected not estimable and its phase-10 conditions not met or not
  applicable.
- **Calibration:**
  - Validation intervals condition on the frozen models, Q and δ.
  - δ may be lenient.
  - The calibrator-to-model mismatch differs in scale.
  - Out-of-fold calibration uses fold-internal impostors only.
- **Fitting:** F1 is non-convex and not shown to be globally optimal; its
  constants come from synthetic benchmarks. Separation refuses a fit rather
  than forcing one.
- **Numerics:** the float32 verification path can merge distinct F1 scores.
  Thinning unbiasedness is conditional on the hash. ε is a predeclared bound.
- **Inputs:** RQ3 did not show that the M-primary features beat blur or
  detector confidence.
- **Cleaning:** each clean list can flatter its own model, so a verdict needs
  both lists.
- **Validation reuse:** only the phase-11 test is independent.
- **Licensing:** SFace is permissive; the ArcFace weights are research-only.
  These are research results, not deployment evidence.

## 12. What is not done

- **Frozen, not yet enforced:** the plan was frozen on 2026-11-18 (A108), but no code checks its hash until phase 9.1 adds `studies/plan_rq6.py`.
- **Appendix pending:** only the synthetic benchmark record is filled.
- **Phase 9.1 built on synthetic data only (§13);** no real-data step (R1–R3) has been run.
- **No training-only or validation step has been run or authorised;** each
  needs separate approval.
- **Projection head:** deferred.
- **Phase 10:** not started.

## 13. Phase 9.1 implementation (2026-11-18, synthetic data only)

### 13.1 Files

| Stage | Files |
|---|---|
| S0 plan loader | `studies/plan_rq6.py` (plan hash pinned; `APPENDIX_SHA256 = None` until R2); `pyproject.toml` ships both YAML files |
| S1 metrics | `metrics/calibration.py`: Cllr, PAV, exact Cllr_min (run-compressed), bounded PAV map Q, reliability bins |
| S2 models | `fusion/thinning.py` (folds, impostor thinning), `fusion/model.py` (C1, F1, damped exact Newton, refusals) |
| S3 data | `fusion/data.py`: P1/P2 as phase 4 builds them, with features; populations A, M, F; internal sets; U7 counts; blocked P2 counts for training |
| S4–S5 study | `studies/fusion.py`: `fit` (training only) and `run` (validation, once) |
| S6 CLI | `cli_fusion.py`; `cli.py` wiring: `fusion plan`, `fusion fit`, `study rq6` |
| S7 forget | no change: RQ6 writes no per-person table; tests show an erasure makes `fit` and `study rq6` refuse |
| Tests | `tests/test_rq6_calibration.py`, `test_rq6_model.py`, `test_rq6_data.py`, `test_rq6_study.py`, `test_cli_rq6.py` (69 tests) |

### 13.2 Appendix handling

- `plan_rq6.load()` checks the plan hash only, so the plan loads while the
  appendix is pending.
- `fusion fit` writes frozen models (`fusion/models/*.json`, each with its own
  hash) and a proposal (`fusion/appendix-proposal.json`) in the private folder.
  It never writes `plan_rq6_appendix.yaml`; a test checks the appendix hash is
  unchanged after a fit.
- `study rq6` refuses unless `APPENDIX_SHA256` is set by hand after owner
  approval, the file matches it, every section is complete, the appendix names
  the plan hash, and each model's hash and δ equal the appendix's.
- The run also refuses if the training features or lists changed since the
  fit (e.g. after `forget`).

### 13.3 Implementation choices where the plan is silent (owner to confirm before R1)

1. **Standardisation:** feature mean and SD over the fitting set's rows, that
   is each probe weighted by its number of rows (genuine plus all internal
   impostor comparisons, before thinning).
2. **Refused fits inside λ selection:** a λ refused on any usable held-out fold
   drops out; if none is left, the dependent fit is refused.
3. **Usable held-out fold:** at least one end-to-end genuine attempt and at
   least 10,000 internal impostor comparisons.
4. **Precision projection:** counted on population M of each training list;
   the out-of-fold D pools the five fold models' scores on fold-internal
   comparisons.
5. **Reproduction gate:** compares the value and 95 % lower and upper bounds
   of cross-quality FNMR, same-quality FNMR, ratio and difference, for both
   levels, every pipeline and list, rounded to six decimals, using the
   reference run's own replicates and seed (A109).
6. **Descriptive C1 calibration:** C1's own output is its LLR; its Cllr_cal is
   reported against Cllr_min of the cosine.
7. **Line search:** a trial point beyond the |η| bound counts as "no
   sufficient decrease"; the bound is checked on every accepted iterate.
8. **Proposal scope:** a fit of fewer lists writes a proposal with only those
   lists, and the study then refuses the missing models. *Amended by A120:* a
   fit never replaces an existing, different proposal - it refuses for the
   owner - so a later fit of fewer lists cannot shrink a reviewed proposal.

### 13.4 Verification

| Check | Result |
|---|---|
| Native tests | 659 passed (69 new) |
| Coverage of the new modules | 95 % |
| Docker `make test` (existing images, no network, no private folder) | 645 passed, 14 skipped; frontend lint, 35 tests and both builds pass |
| Ruff lint and format | pass |
| Privacy guard `--tree` | 0 findings |
| Protected files | `plan.yaml`, `plan_rq3.yaml`, `plan_rq6.yaml`, appendix unchanged |

The synthetic fit and study run in about 10 seconds. Real-data runtime is
unmeasured; the reproduction gate re-runs phase-7 RQ1 bootstraps, whose
earlier real run took about 11 hours (cause not recorded).

### 13.5 Next steps (each needs owner approval)

- **R0:** two separate invocations of the approved R0 runner (§14.10, A119,
  A124), each separately approved: `ops/r0/r0-step.sh real sface` (R0a, SFace)
  and `ops/r0/r0-step.sh real arcface` (R0b, ArcFace), with the environment as
  in the §14.10 command table. R0a and R0b have run under it (A131, A132).
  *Superseded:* `make lab CMD="fusion embed"`; never use it for R0.
- **R1:** `ops/r0/r1-step.sh real` (§14.11, A120), on the training split, with
  only R1's inputs mounted. *Superseded:* `make lab CMD="fusion fit"`, whose
  mounts expose the whole private folder (read-write) and the raw dataset; never
  use it for R1.
- **R2:** the owner reviews `fusion/appendix-proposal.json`; the appendix is
  completed by hand, its hash recorded as a decision and pinned in
  `APPENDIX_SHA256`.
- **R3:** no R3 execution command is currently authorised. R3 waits for a
  compliant R3 runner, a plan amendment, their tests and a synthetic rehearsal,
  each approved by the owner, and then a separate approval of the single R3 run.
  *Not authorised:* `make lab CMD="study rq6"` (no A119 code and image check;
  its phase-7 reproduction gate reads the shared stores, §14.7).

## 14. Amendment of 2026-11-19 (A110): training-only inputs for R0 and R1

**Why.** The owner's rule is that the training steps must not read validation or
test data **or metadata**, and must not read the full plan files (which carry
some validation-derived values). The shared phase-4 embedding stores hold every
split in one array addressed through one all-split index, so a training row
cannot be located without reading that index. No training-only row map exists,
and no frozen registration count exists either.

**What changed in the plan.** Only `inputs.embeddings`, which became a mapping
with `fit`, `fit_checks`, `isolation`, `training_config` and `study`. Every
analysis rule, threshold, verdict rule and the projection rule are unchanged.
The plan hash moved from `8eff9330…` to `b42dc7c6…`.

### 14.1 The training-only configuration

`src/bharatface/studies/plan_rq6_train.yaml`
(`452944d854f320e2c647d2d7acb67403289072acb59a1fd5e77f12e658b6fd97`) holds only
the training fields R0 and R1 need. `plan_rq6.load_training()` reads it and
refuses any other hash; the plan pins the same hash, so the two cannot drift.

| Configuration field | Frozen source |
|---|---|
| `train_split`, `operating_point_fmr`, `bootstrap` | `plan_rq6.yaml` top level |
| `pipelines`, `lists` (names) | `rq6.pipelines`, `rq6.lists.report` |
| `lists.*.p1_sha256` | `rq6.inputs.train_lists` |
| `lists.*.p2_sha256` | the phase-8 R1 `protocols build --split train` output of 2026-11-15 (§3) |
| `features.sha256` | `rq6.inputs.features.tables.features-train` |
| `features.version`, `features.names` | `plan_rq3.yaml` `rq3.features.version` and `rq3.models.M-primary` |
| `stores.*.weights_*` | `vision/models.yaml` |
| `fit.*` | the plan's optimiser and calibration sections, and the code constants |
| `rq3_training_evidence` | `plan_rq3.yaml` `precision_appendix.values.*`, training fields only |

Not copied: exclusion-list hashes (they fingerprint a list spanning every
split). The final-exclusion requirement is carried by the pinned P1 hashes,
which were recorded from the final exclusion lists.

### 14.2 R0 — `fusion embed --split train`

Builds `sface__scrfd__train` and `arcface_r50__scrfd__train` from the union of
the three training lists' P1 rows (image id, pid, role), ascending by image id,
one row per image. A conflicting pid or role refuses the build; an image without
a crop is counted, not embedded. Each crop is read once, hashed, then decoded
from those same bytes. The weights are refused unless their SHA-256 is the
pinned one.

Each store records (aggregates only): the weights hash; code-file hashes and
Python, NumPy, ONNX Runtime and OpenCV versions; thread, batch and chunk
settings; ordered hashes of the requested and embedded (image id, role) lists,
encoded `ASCII(id) + 0x1F + ASCII(role) + 0x0A`; an ordered hash of the exact
crop bytes; and requested, embedded and skipped counts by reason and role.

### 14.3 R1 — what `fusion fit` checks itself

It never trusts R0's report. A store is refused unless its index and vectors
match their recorded hashes, its `model_sha256` is the pin, its rows are exactly
the training union less the allowed missing images (only registrations or
feature-incomplete punches may lack one), unique and ascending, every
feature-complete training punch has a vector, both stores hold the same images,
every vector is finite, and the four RQ3 frozen training counts are reproduced
per pipeline and list with RQ3's own unchanged code. Each training P1 and P2
table must equal its pinned content hash, and every P2 photo must be a P1 probe
of the same person.

### 14.4 What R0 and R1 read

| | R0 | R1 |
|---|---|---|
| Reads | the training configuration; the three `P1.parquet`; the training crops; the pinned weights; and, for its reproducibility record only, its own six code modules and `/proc/cpuinfo` (no private data) | the training configuration; the three `P1.parquet` and `P2.parquet` (each once); `features-train.parquet` and `.json`; the two training stores |
| Writes | the two training stores | `fusion/models/*.json`, `fusion/appendix-proposal.json` |

Never read by either: the full plan files, list `meta.json` or `P3`, the shared
stores or their index, detection records, the catalogue, the research set,
`splits.parquet`, `noise*` and exclusion files, RQ3 model files, `runs/`,
`access.log`, and anything about the validation or test split. Tests run R0 and
R1 with everything else under the private root set to mode 000 and every read
channel watched (§14.8).

### 14.5 The deferred projection step

The frozen projection rule multiplies training counts by the validation people
count, which R1 must not read. R1 therefore outputs only the **training side**
of the projection, and the appendix's `precision_projection` section is proposed
as `training_side_only`. `study rq6` keeps refusing while it is not complete, so
a separately approved step must resolve the validation-size dependency before
the appendix can be frozen. The projection rule itself is unchanged.

### 14.6 Verification

| Check | Result |
|---|---|
| New tests | `test_rq6_train_config.py` (14) · `test_rq6_embed.py` (16) · R1 checks and isolation in `test_rq6_study.py` · R0/R1 CLI paths in `test_cli_rq6.py` |
| Plan and configuration hashes | recomputed from the files and equal to the approved values |
| Frozen plans | `plan.yaml`, `plan_rq3.yaml` and the appendix unchanged |
| Real-data steps | none run at the time of this verification (2026-11-19). Since then R0a and R0b have run (A131, A132); R1, R2 and R3 have not run, and each awaits separate owner approval |

### 14.7 Disclosed limitations

- A lost second registration that leaves the four RQ3 counts unchanged is not
  detected.
- Re-embedding may not be bit-identical to phase 4 for ArcFace (batches of 16);
  if it is not, R1 refuses rather than fitting on different vectors.
- `crops_sha256` is recorded but cannot be re-checked at R1, which mounts no
  crops (true only through `ops/r0/r1-step.sh`, §14.11).
- The phase-7 reproduction gate still reads the shared stores, so R3's
  compliance is unresolved and needs a further amendment.

### 14.8 Pre-execution audit fixes (2026-11-19)

An independent read-only audit of the R0/R1 code found two high and four medium
issues. All are fixed; no plan, configuration, rule or threshold changed (plan
`b42dc7c6…`, configuration `452944d8…`).

| Finding | Fix |
|---|---|
| H1: R1 accepted registrations R0 skipped as unreadable or wrongly shaped | R1 refuses any skip reason other than `no_crop`, and requires the missing images, by role, to equal exactly the images R0 reported without a crop |
| H2: the isolation test saw only text-mode opens; R0 had none | Both steps are tested under a **mode-000 lockdown** of everything under the private root except their inputs and outputs, with a **`sys.addaudithook` hook** (every Python-level open, listing and write: JSON, YAML, text, `np.load`, `np.save`) plus wrappers on the C++ readers (`pyarrow.parquet` and OpenCV). Positive controls prove each channel saw the expected inputs; negative controls prove a forbidden read is caught, even one the code swallows |
| M1: the two stores were compared by image ids only | They must match in configuration, lists, both manifests, crop-byte hash and count, all counts, code and library record, and index rows |
| M2: manifests were recorded but not checked | R1 recomputes both manifests and the requested and embedded counts itself |
| M3: the reproducibility record was incomplete | Six code modules hashed (including `vision/alignment.py`, which chooses the crop file); OpenCV build-information hash; CPU model, logical CPUs and a CPU-flags hash |
| M4: metadata was written twice | Written once, last, already holding the index and vector hashes; R0 also refuses an existing partial output directory, so an interrupted build is never overwritten |
| L1 | Thread settings are read from the loaded model, not assumed |
| L3 | RQ3's counts are reproduced at the frozen 0.001, never at a fitting override |
| L4 | An explicit `expected_counts` mapping now fully replaces the frozen one (test use only) |
| L5 | A store's dimension must equal its recogniser's |
| L7 | Each training list is read once |

L2 (`conflicts` is always 0) is kept: the field is in the approved metadata
specification, and a conflict refuses the build before it could be non-zero.

**Remaining limits of the isolation tests.** They prove what R0 and R1 read
under the synthetic world. Reads by compiled code other than the wrapped
`pyarrow.parquet` and OpenCV entry points would be caught by the mode-000
lockdown, not the watcher. The tests cannot run as root (mode 000 would not
apply) and refuse to. They cover the R0 and R1 functions; the CLI's single
`access.log` append is covered by the restricted mounts, not by these tests.


### 14.9 Interim erasure restriction (A111)

While embedding output exists that erasure could not fully erase, `forget
--confirm` refuses and changes nothing (`privacy/forget.py`, `r0_blockers`).
Blocking states:

- any folder under `embeddings/` that holds store files (`index.parquet`,
  `vectors.npy`, `meta.json` or a `*.tmp`) and is a symlink, contains a
  symlink, is partial, cannot be listed, fails `open_store` (unreadable or
  inconsistent rows), or has no `__` in its name (so `forget` would not visit
  it);
- `embeddings/` or `r0-pending/` being a symlink or not a folder;
- anything in `r0-pending/quarantine/`;
- an R0 attempt folder in `r0-pending/` whose append is not verified (A113):
  running, failed and not yet appended, an interrupted append, or any marker
  that `r0_records.verify_appended` cannot re-prove in `access.log`. Any
  unexpected entry there also blocks. A file named `APPENDED` is never enough.

Folder names are reported only when they hold `__` (a pipeline key); any other
name could be a pid. A dry run reports the same list as `blocked_by` and
remains allowed. Blocked stores are never deleted or altered to lift the
block: the owner resolves the R0 state (an approved retry, an append, or a
recorded decision about a quarantined store). Complete, consistent stores do
not block: erasure rewrites them, their recorded hashes then no longer match,
and R1 refuses them until they are rebuilt with approval. An erasure also
rewrites the training P1 tables, so the frozen P1 pins of the training
configuration no longer match; any later R0 or R1 needs a recorded amendment.

### 14.10 R0 runbook (training-only stores)

The tools are in `ops/r0/`, outside the package: the image, the packaged code
and R0's six recorded module hashes are unaffected. This runbook supersedes the
`make lab CMD="fusion embed"` command of §13.5, whose mounts expose the whole
private folder.

| Tool | Runs | Does |
|---|---|---|
| `r0_mounts.py` | host, `python -I` | reads the three pinned training P1 tables; checks every training crop as the container will see it; prints one read-only `--mount` per training person (kept in memory); logs counts by role, the attempt nonce (A114) and the step (A115) as the first line of the empty attempt log |
| `r0_abort.py` | host, `python -I` | records the aborted line (step, stage `mounts` or `run`, exit status, attempt nonce) when mount derivation or the container fails; checks first that the result is an appendable attempt log, writing nothing otherwise (A114) |
| `r0-step.sh real sface` and `r0-step.sh real arcface` (separate invocations; `rehearsal` replaces `real` for a rehearsal) | host + Docker | one pipeline per step through the real CLI (`fusion embed --pipelines …`); mounts only the three P1 tables, the training crop folders, one weights file (read-only), one empty output folder and the attempt log |
| `r0_gate.py` | host, `python -I` | re-derives union, manifests, crop-byte hash, counts and weights hash without R0's code and compares them with the store; the store's recorded code hashes must equal the approved code manifest (A119) and, as a second check, the live source |
| `r0-manifest.sh` | host, owner only | writes `ops/r0/approved-code.sha256` for the current tree (never overwrites) and prints its SHA-256, the trust anchor (A119) |
| `r1-step.sh real` and `r1-step.sh real bind` (`rehearsal` replaces `real` for a rehearsal) | host + Docker | R1 with only its inputs mounted; with `bind`, P2: the binding check alone, with no container operation (§14.11, §14.12, A120, A135) |
| `r1_bind.py` | host, `/usr/bin/python3.12 -I -S -B` with an empty bytecode prefix and an empty environment (§14.12) | standard library only; reads the manifest anchor and the four store hashes from its standard input; binds to the approved, appended, gated R0 attempts and the owner's store anchors and checks the pair condition; prints R1's read-only mounts (R1) or nothing (P2) (§14.11, A135) |
| `r0_runtime.py` | loaded by `r1_bind.py` | start-up checks and verified imports: project source only as the manifest's exact bytes; no bytecode, zip, namespace or third-party import (§14.12, A135) |
| `r0_pair.py` | host, `python -I` | after R0b: both stores agree on every field R1 compares |
| `r0_append.py` | host, `python -I` | appends one finished attempt log to `access.log`, safely alongside other writers, with crash recovery (A112); `--verify` checks read-only that an attempt is appended (A113) |
| `cli_rehearsal.py`, `make_world.py`, `r0-rehearsal-setup.sh` | rehearsal only | synthetic world and the real CLI with only the training configuration's bytes and pin swapped |

*Note of 2026-12-19 (hardened forms).* The table writes `python -I` for the
host tools. A135 added bytecode flags and a clean environment, which the
`ops/r0` scripts use themselves (`PYH` in `ops/r0/common.sh`: `-I -B -X
pycache_prefix=/proc/bf-no-pycache --check-hash-based-pycs always`). For
`r0_pair.py` and for `r0_append.py` (append and `--verify`), run as
`cd / && /usr/bin/env -i LC_ALL=C <repo>/.venv/bin/python -I -B -X
pycache_prefix=/proc/bf-no-pycache --check-hash-based-pycs always
<repo>/ops/r0/<script>.py ...`. The flags match `PYH`; the `cd / && env -i
LC_ALL=C` wrapper is the stricter recommended form, and `r0-step.sh` itself
runs append and `--verify` without `env -i` (its printed next-step hints omit
it too). The pair check additionally needs the A138 decision (a draft, not yet
in `04_DECISIONS.md`), or the A2 rule that covers it (`OWNER_DECISION_PACKAGES.md`
A1/A2), first.

*Disclosure of 2026-12-19.* `r0_mounts.py` emits one read-only `--mount` per
training person. The pseudonymous pids therefore appear in the docker client's
command line and in the rootless daemon's container record for the duration of
the run. `--rm` removes the record on a normal exit; after a crash the record
can remain outside the private folder, and `forget` does not reach it. "Kept in
memory" in the table means not written to a file; it does not mean the pids
are invisible to the container tooling.

*Note of 2026-12-19 (proposed on branch `manifest-changeset-1`, pending the
owner's merge and a new manifest approval; until then the approved tools behave
as described above).* `r0_gate.py` takes eight arguments and reads the manifest
anchor only from standard input, one line through a pipe from the shell's
builtin `printf` (as `r1_bind.py`, A135); it refuses a terminal and malformed
input. The recovery commands `r0-step.sh` prints never contain the anchor: they
read it at a silent prompt (`read -rs`) from the owner's own record. `r0_gate.py`,
`r0_pair.py`, `r0_mounts.py`, `r0_append.py` and `r0_abort.py` print their
refusals as before and one fixed `STOP: ... (internal error)` line for anything
unexpected, never a traceback (`r0_gate.py` and `r0_pair.py` also when a module
fails to import). In real mode `r0-step.sh` un-exports `R0_APPROVED_MANIFEST`
before its preflight, so no child process inherits the anchor in its
environment; `r1-step.sh` is unchanged. Refusals print the number of entries in a store
folder, never their names. `r0-step.sh` refuses the same shell instrumentation as
`r1-step.sh` (tracing and related modes, `BASH_ENV`, `ENV`, `BASH_XTRACEFD`,
`POSIXLY_CORRECT`, `SHELLOPTS`, exported `LD_*`, inherited functions, traps,
`extdebug`). A rehearsal refuses a `private/` or `pending/` that is a symlink, and
`r0-rehearsal-setup.sh` refuses a folder inside the private folder or the
repository before it creates anything. The per-person crop mounts are unchanged
(a separate owner decision).

**Preparation (once, owner, before R0a).** `r0-step.sh` creates only the
per-attempt folder; it requires these folders and never creates them:

```
umask 077
H="$HOME/bharatface-private"
mkdir -m 700 "$H/r0-pending"
mkdir -m 700 "$H/embeddings/sface__scrfd__train" "$H/embeddings/arcface_r50__scrfd__train"
```

`mkdir` without `-p` is deliberate: a missing `embeddings/` or a folder that
already exists stops with an error instead of being reused. An empty store
folder does not block erasure (A111 skips folders without store files).

**Quiet window (`quiet_check`).** No other BharatFace command may run while a
step runs: not the private review app, not `forget`, not the CLI, not
`r0_append.py`. Before each step, stop the app with `make down` and let any
other command finish. Otherwise the step stops with "another BharatFace command
is running" before it creates an attempt. Never kill a process you cannot
identify. The check is deliberately strict - it is also the guard against a
concurrent erasure - and is not weakened. (Only the append tool, below, needs no
quiet window.)

**Code and image provenance (A119).** A real step runs only the owner-approved
code in the owner-approved image.

- **What is covered.** `ops/r0/approved-code.sha256` (`sha256sum` text format)
  lists every regular file under `src/bharatface/` and `ops/r0/` - the runner,
  the shell helpers, every host tool, the whole `bharatface` package with its
  YAML - except bytecode caches and the manifest itself. **What the container
  sees** (amended 2026-11-21, final review F-1): its only code mount is
  `src/bharatface/` at `/src/bharatface` (read-only, `PYTHONPATH=/src`); the
  image has no `/src`, so that folder holds the package alone. Nothing else in
  the host's `src/` is visible: a stray `src/json.py`, which the manifest would
  not list, can no longer shadow a standard-library module in the container.
  The image's own Python and libraries are pinned by the image ID, not by the
  manifest. The container reads bytecode only from its own empty `/tmp`
  (`PYTHONPYCACHEPREFIX`), so a cache file in `src/` never runs.
- **The trust anchor is outside the repository.** It is the manifest's own
  SHA-256, which the owner records in A119 **and keeps in private notes**, and
  types at run time as `R0_APPROVED_MANIFEST`. The private-notes copy is the one
  that counts: A119 is a repository file and can be edited like any other. No
  file the manifest covers holds it. Anyone can change a file and rewrite the manifest to match; only the
  owner's record says which manifest was approved.
- **The independent check, by the owner, before each real step**, with
  root-owned coreutils only (the step repeats it, but a modified step script
  could skip its own check):

  ```
  cd <repository>
  [ "$(/usr/bin/sha256sum < ops/r0/approved-code.sha256 | cut -d' ' -f1)" = "<anchor from your notes>" ] && echo anchor ok
  /usr/bin/sha256sum --strict --check --quiet ops/r0/approved-code.sha256 && echo files ok
  ```

  It covers `r0-step.sh`, `common.sh`, `r0_expect.py` and `r0_gate.py`, so a
  change to the runner or the verifiers fails here before they run.
- **What `r0-step.sh real` checks, in this order, before it reads any private
  path or starts anything:** the manifest's hash equals `R0_APPROVED_MANIFEST`;
  every line is `sha256sum` format; no symlink or other non-regular file under
  the covered folders; the files present are exactly the files listed (an added
  module, or a package that would shadow one, refuses); every listed file is
  unchanged; `DOCKER_HOST` is not set (even empty); `R0_IMAGE_ID` equals
  `APPROVED_IMAGE_ID` in `common.sh` (covered by the manifest, so anchored by it;
  empty refuses); and `docker --context rootless image inspect --format
  '{{.Id}}'` of that image, bounded by `timeout -k 5 20`, prints exactly one
  well-formed ID equal to it. A failure, a timeout, no output, two lines or
  another ID stops the step. Every Docker call names `--context rootless`
  itself, and the run uses `--pull never` and that same content ID.
- **After the run**, the gate requires the six code hashes the store recorded to
  equal the manifest's entries for them (so a change between the check and the
  container's import is caught for those six), and still compares them with the
  live source.
- **Manual checks (owner; not enforced at run time).**
  `git log -1 --format=%H -- src/bharatface ops/r0` equals the commit recorded
  in A119 (the commit that added the manifest; later commits that touch only
  `docs/`, such as the one recording A119, do not change it), and
  `git status --porcelain -- src/bharatface ops/r0` prints nothing. No script
  runs Git; the commit is recorded for reference.
- **Limits.** The anchor protects against unreviewed or accidental change and
  against anything that can write the repository but does not know the owner's
  record. It cannot protect against an attacker running as the owner's user who
  also controls what the owner types: such an attacker can change the scripts,
  the virtual environment or the rootless image store. A change made after the
  check and before use (check-to-use) is caught only for the six recorded
  modules, by the gate. The image ID pins the image configuration, not the
  layer files on disk; the host `.venv` that runs the host tools is not pinned.
  The host tools run under `python -I`, which may load bytecode from
  `__pycache__` folders; the manifest does not cover them, so a cache file
  crafted to match a source file's size and time would run in its place on the
  host (an attacker with the owner's user only; an ordinary stale cache is
  ignored because Python checks it against the source).
- **A rehearsal is never an approval.** `r0-rehearsal-setup.sh` writes the
  rehearsal's own manifest and hash into the rehearsal folder from the current
  tree; a rehearsal checks against those only, never reads the approved manifest,
  `R0_APPROVED_MANIFEST` or `APPROVED_IMAGE_ID`, and prints that it is not
  owner-approved. It still inspects its image, without comparing it with A119.
- **Approving (owner, once, when the code is final):** (1) commit all other
  pending work; (2) record the image ID
  (`docker image inspect --format '{{.Id}}' bharatface-python:dev`) in
  `APPROVED_IMAGE_ID` in `ops/r0/common.sh`; (3) run `ops/r0/r0-manifest.sh`;
  (4) commit `common.sh` and the manifest together, nothing else; (5) record the
  printed hash, the image ID and that commit in A119 and in private notes, and
  commit A119 (it touches only `docs/`). R0a and R0b use the same approval.
  **Re-approving** after any change to a covered file: the owner removes the old
  manifest in the same commit that adds the new one (`r0-manifest.sh` never
  overwrites), and records a new A119 entry; the old anchor then refuses.

**Commands (each needs the owner's approval).**

| Step | Command |
|---|---|
| R0a | `R0_IMAGE_ID=<A119 image ID> R0_APPROVED_MANIFEST=<anchor from your notes> bash ops/r0/r0-step.sh real sface` |
| R0b | the same with `arcface` |
| append, then verify | `.venv/bin/python -I ops/r0/r0_append.py <attempt folder> "$HOME/bharatface-private/access.log"`, then the same with `--verify` |
| after R0b | `.venv/bin/python -I ops/r0/r0_pair.py "$HOME/bharatface-private"` |
| rehearsal | `R0_REHEARSAL_DIR=<new folder> bash ops/r0/r0-rehearsal-setup.sh`, then `R0_IMAGE_ID=<local image ID> R0_REHEARSAL_DIR=<that folder> bash ops/r0/r0-step.sh rehearsal sface` |

**Container permission model.** The lab container is root in rootless Docker
with every capability dropped: container uid 0 is the host user, gid 0 the
host user's primary group, with no supplementary groups and no permission
override. `r0_expect.container_can` decides access from the owner, group or
other mode bits for that identity; host `os.access` is not used, because it
would pass through a supplementary group the container lacks. Symlinked,
empty, non-regular, unreadable or ACL-carrying crops, and unsearchable crop
folders, are refused before Docker runs, so a mount or permission fault can
never pass as a missing crop.

**Appending an attempt log (A112).** The append tool (`r0_append.py`) needs no
quiet window: the app, other commands and the Docker daemon may keep running
while it appends. (A step itself does need one; see "Quiet window" above.) A design that required
exclusive access was rejected: it could never pass on a desktop session
(`(sd-pam)` and similar processes cannot be inspected), and its read-only lock
window let a command read private data without logging it.

- **Concurrent writers are safe.** Every `access.log` writer opens it with
  `O_APPEND` and writes one whole line per `write()`. On a local filesystem
  Linux performs each such write under the file's lock, so it lands
  contiguously at the end. `r0_append.py` writes the attempt's lines plus one
  trailer line in a single `write()`, reads its exact position back from the
  file offset (`lseek`), and verifies the bytes with `pread`. A short write is
  never continued. Non-local filesystems are refused.
- **The block is unique.** The trailer `fusion-embed-appended` carries the
  step, the line and byte counts, and a 64-bit random nonce in letters only, so
  the access log's digit redaction never alters it. It also records each
  append in `access.log` itself.
- **Records are published atomically and never overwritten.** `APPENDING` (the
  intent: the log's device and inode, its size before the append, a SHA-256 of
  the 4 KiB before that size, the payload hash, the trailer and the block size)
  and `APPENDED` (the marker: offset, bytes, payload hash) are each written as
  a complete, fsynced draft `<name>.tmp`, read back, then renamed into place
  with `renameat2(RENAME_NOREPLACE)`, which fails if the name exists, and the
  folder is fsynced. Set-aside records are renamed the same way, never deleted.
- **Order.** The payload is written only after `APPENDING` is published and
  read back intact. The marker draft is created only after the payload is
  fsynced and verified in place.
- **Validation fails closed.** Both records are checked against an exact
  schema: key set, integer types (a boolean is not an integer), ranges, 64-hex
  hashes, the nonce alphabet, the marker's payload hash against this attempt,
  and its size against the intent. A malformed record is refused for the
  owner, never repaired or deleted.
- **One process per attempt.** An exclusive `flock` on the attempt folder is
  held for the whole append or resume. The kernel releases it if the process
  dies, so `--resume` refuses while an appender is alive.

| Records present (set-aside `*.void-*` ignored) | Normal append | `--resume` |
|---|---|---|
| none | appends | "nothing to resume" |
| `APPENDING.tmp` (crash writing, fsyncing or publishing the intent) | refuse: run `--resume` | the payload cannot have been written: set the draft aside; append again |
| `APPENDING` | refuse: run `--resume` | search the bytes appended since the recorded size: the block exactly once, with its trailer and first line once → publish `APPENDED`; none of them → set `APPENDING` aside, append again; anything else → refuse |
| `APPENDING` + `APPENDED.tmp` (crash writing, fsyncing or publishing the marker) | refuse: run `--resume` | the draft is never trusted: block found once → set the draft aside, publish `APPENDED`; block absent → refuse |
| `APPENDING` + valid `APPENDED` | refuse: already appended | refuse: already appended |
| a malformed `APPENDED` or `APPENDING`, `APPENDED.tmp` without `APPENDING`, or both `APPENDING` and its draft | refuse | refuse: owner decision |

`--resume` also refuses: another file at the path; a shorter log; changed bytes
before the recorded size; a changed attempt log; a partial or damaged line
among the bytes appended since (a torn write); and more than 64 MiB to search.

**An existing marker is never trusted alone (A113).** One rule,
`bharatface.privacy.r0_records.verify_appended(attempt, log)`, decides whether
an attempt is appended. It is used by the append tool (both modes, and the
read-only `r0_append.py --verify`), by the A111 erasure blocker in
`privacy/forget.py`, and by `r0-step.sh` before a new step (through
`--verify`). An attempt counts as appended only if all of these hold:

- no record draft remains;
- `APPENDING` and `APPENDED` are regular, single-link files of at most 64 KiB,
  read without following symlinks or blocking on a FIFO, and valid under the
  exact schemas;
- the attempt log is a regular file of at most 1 MiB, finished, with only
  allowed lines, and unchanged since the append (its hash and the block size
  match the intent);
- the marker's payload hash, block size, nonce and line count agree with the
  intent and the trailer;
- the opened `access.log` is a single regular file whose device and inode,
  checked with `fstat` on the open descriptor, are the ones the intent
  recorded;
- the exact block (the attempt's lines and its trailer) sits at the marker's
  offset, at or after the recorded size.

Anything else fails closed: the attempt is unresolved, erasure stays blocked,
the next step does not start, and the append tool refuses for the owner.
Nothing is repaired or deleted. The check reads only the attempt's own small
files and the block's bytes of `access.log`, compared in memory.

**Attempt identity (A114).** A113 bound the records to the attempt log's
content, not to the attempt, and nothing forced two attempt logs to differ:
two attempts of one step from one process in one second wrote identical logs,
so copied records, or a whole folder copied under another name, verified.

- **Every attempt log is unique by construction.** `r0-step.sh` makes a 128-bit
  attempt nonce (32 letters from the 16-letter alphabet, `secrets`) before the
  attempt folder exists. `r0_mounts.py` writes it into the mounts line, which
  must be the first line of the still-empty attempt log; if mount derivation
  fails, `r0_abort.py` writes it into the single aborted line instead. Letters
  only, so the access log's digit redaction keeps it intact.
- **Exactly two shapes are appended** (M mounts, S start, E end, A aborted):
  `M S E`, `M S E A`, `M S A` (stage `run`), `M A` (stage `mounts` or `run`),
  or, when mount derivation failed before the mounts line, a lone `A` (stage
  `mounts`). The mounts and aborted lines carry the same valid nonce, and the
  aborted line names the attempt's step; the start and end lines (written in
  the container) carry none. A missing, duplicated, malformed, mismatched or
  misplaced nonce or event, a duplicate JSON key, or any other order is
  refused.
- **Records are bound to their folder.** `APPENDING` records the attempt
  folder's name; the verifier requires it to equal the folder's name, the
  trailer's step to equal the folder's step, and the trailer's line and byte
  counts to match the attempt log. `--resume` re-checks the same binding. The
  folder name stays out of `access.log` (its digit runs would be redacted).
- **A mount failure resolves.** Before A114 a mount-derivation failure left an
  empty attempt log that could never be appended, blocking A111 and the next
  step for good. Now `r0-step.sh` records an aborted line (stage `mounts`) and
  stops before Docker; the owner appends it with `r0_append.py` like any
  failed attempt.

**Recovery and step binding (A115).**

- **The mounts line names its step.** The mounts and aborted lines must name the
  same step, and it must be the attempt folder's: an R0a log in an R0b folder,
  or the reverse, is refused, as is a mounts line without a step.
- **No silent start.** If the empty attempt log cannot be created, `r0-step.sh`
  stops with a message naming the owner recovery below; it never overwrites or
  recreates a log (`noclobber`).
- **An interrupted step records itself.** Once the attempt log exists, an EXIT
  trap (with INT, TERM and HUP) ends the step; A116 below sets what it records.
  The explicit failure paths record their own line and disarm the trap first. A
  hard kill (SIGKILL) or a power cut cannot run the trap; the owner recovers
  that log as below.

**Signal safety and recovery integrity (A116).** Aborted-line stages:

| Stage | Written by | `exit_status` | Accepted in |
|---|---|---|---|
| `mounts` | `r0-step.sh`, mount derivation failed | 1 | `A`, `M A` |
| `run` | `r0-step.sh`, Docker exited non-zero | Docker's status | `M A`, `M S A`, `M S E A` |
| `interrupted` | the EXIT trap | the step script's own status (130 INT, 143 TERM, 129 HUP, or the failing command's) | `A`, `M A`, `M S A` |
| `recovered` | the owner (recovery table below) | `null`: the real status is unknown and is never invented | `A`, `M A`, `M S A` |

- **No false abort.** Before writing, the trap asks `r0_abort.py --state`
  (read-only: `ended`, `aborted` or `open`). A log the container already ended
  gets no aborted line: the step stops and prints the gate command for the
  owner. A log that already holds its aborted line gets no second one ("No new
  aborted line was recorded; check verification or the recovery table.").
- **No late container line.** Before any run-stage aborted line, from the
  explicit path or the trap, `docker ps --all --filter name=^/?bf-<mode>-<step>$`
  must show no container of the step, or only stopped ones (`exited`, `dead`,
  `removing`). The check is bounded (A117: `timeout -k 5 20`, KILL if TERM is
  ignored). Any other state, Docker failing, timing out or answering anything
  else writes nothing:
  the step stops, the log stays byte for byte as it is, and the attempt stays
  unresolved (A111) until the owner waits for the container and recovers it.
- **Docker exits 0 without an end line.** The step stops without an aborted
  line and without running the gate; the owner recovers it with stage
  `recovered`.
- **The mount derivation is never overtaken.** `derive_mounts` runs
  `r0_mounts.py` with `exec` in the process substitution, so `MOUNTS_PID` is
  that process itself, and keeps its pipe (`MOUNTS_FD`). The trap closes the
  pipe, kills the derivation (A117; one `write()` is never split) and reaps it
  within about 5 s before recording, so its mounts line can never follow the
  aborted line; if it cannot be stopped (uninterruptible I/O) nothing is
  written. `r0_mounts.py` also re-checks that the attempt log is still empty
  just before writing. Signals are ignored while the trap cleans up, and every
  wait in it is bounded.
- **A container that outlives the Docker client (A117).** When Docker exits
  non-zero but the container may still run, the step writes no aborted line,
  keeps Docker's exit status in `$ATT/docker_exit` and prints the recovery
  below. `r0_abort.py` prints a reminder whenever `recovered` is recorded; it
  never calls Docker itself.
- **POSIX mode.** The empty log is created with `true >` (a regular builtin),
  so a failure reaches the explicit stop even under `POSIXLY_CORRECT`.
- `r0-step.sh` needs bash 5.1 or later (waiting on a process substitution).

Owner recovery (PHASE_09 §14.10; never edit or delete an attempt log). First
confirm that the step's container `bf-<real|rehearsal>-<step>` is no longer
running and look at the step's output folder (recovery table below).

The exact check the step itself uses (A117), to run by hand (the step names
`--context rootless` on every Docker call; use the same, with `DOCKER_HOST` unset):

```
timeout -k 5 20 docker --context rootless ps --all \
  --filter 'name=^/?bf-<mode>-<step>$' --format '{{.State}}'
```

The container has stopped only if the command succeeds within the bound and
prints nothing, or only `exited`, `dead` or `removing` lines. A timeout, a
command failure, or any other output (`running`, `created`, `paused`,
`restarting`, anything unexpected) means the container state is **unknown**:
do not recover (no `--state` action, no gate, no aborted line) until a later
check gives a clear answer.

| State | Recovery |
|---|---|
| attempt folder without a log | `( set -o noclobber; umask 077; true > "$ATT/access.log" )`; a fresh nonce: `.venv/bin/python -I -c 'from bharatface.privacy import r0_records as r; print(r.new_attempt_nonce())'`; then `.venv/bin/python -I ops/r0/r0_abort.py "$ATT" <R0a\|R0b> recovered null "$NONCE"`; then append |
| unfinished log (no end or aborted line), including Docker exiting 0 without an end line | its nonce from the first line: `.venv/bin/python -I -c 'import json, sys; print(json.loads(open(sys.argv[1], "rb").readline())["details"]["attempt_nonce"])' "$ATT/access.log"`; then `r0_abort.py "$ATT" <step> recovered null "$NONCE"`; then append. An empty log takes a fresh nonce. The exit status is never guessed |
| the trap reported that the container finished | run the printed gate command; then append as usual |
| Docker exited non-zero while its container may still run (`$ATT/docker_exit` exists) | wait until `bf-<mode>-<step>` has stopped. Then `r0_abort.py --state "$ATT" <step>`: if `ended`, run the gate (its result decides the store, recovery table below; a refusal means the store is not accepted, but it does not prevent recording Docker's original failure and completing the audit append), then record Docker's original status, `r0_abort.py "$ATT" <step> run "$(cat "$ATT/docker_exit")" "$NONCE"` (nonce from the first line), then append and verify; if `open`, `recovered null` as for an unfinished log; if `aborted` (unexpected: this step wrote none), stop for owner review and do not record another aborted line. Never type or guess the status |
| the trap stopped while the container may still run | wait until it has stopped. Then `--state`: if `ended`, run the gate and append (the container succeeded; only the script was interrupted; a gate refusal means the store is not accepted, but the audit append still completes); if `open`, `recovered null`; if `aborted` (unexpected), stop for owner review and do not record another aborted line |
| `r0_abort.py` refuses (for example the container wrote a line after the aborted line) | owner decision; the attempt stays unresolved and erasure stays blocked (A111) |

`r0_abort.py` checks the result before writing, so a wrong step, stage or nonce
writes nothing.

There are no pre-A114 records to migrate: an older intent (without `attempt`)
or attempt log (without a nonce) is refused, fail closed. The binding protects
against copying and mix-ups, not against a deliberate forger who can edit
every file in the private folder.

Reads of `access.log`:

- its size;
- the 4 KiB before the recorded size (hashed);
- the block just written (compared);
- with `--resume` only: the bytes appended since the recorded size, at most
  64 MiB, parsed and compared in memory, never printed. They may include other
  commands' aggregate lines.

**R0 failure recovery.** Never delete, overwrite, retry or rebuild
automatically.

| State of the step's output folder (`ls -A`) | Action |
|---|---|
| mount derivation failed (no Docker run; the attempt log is a lone aborted line, A114) | append the attempt log; fix the cause; the owner approves a retry of that step |
| empty: failed before writing | append the attempt log; the owner approves a retry of that step |
| partial: files without `meta.json`, or `*.tmp` | append the attempt log; owner decision: move it to `r0-pending/quarantine/<store>-<UTC>`, create a fresh empty folder, retry. Erasure stays blocked while it is there (A111) |
| R0a complete, R0b failed | the SFace store is not mounted in R0b and cannot be touched; retry R0b only, with the same image ID and the same approved manifest (A119) |
| the gate refuses ("the gate refused R0a/R0b: the store is NOT accepted") | the step still prints the append command. (1) Append the attempt log and verify it (`--verify`) - the audit record is completed whatever the gate said, and erasure stays blocked until it is. (2) Stop. Never delete, overwrite or reuse the refused store, and never start the next step. (3) Owner decision: keep it for investigation, or move it to `r0-pending/quarantine/<store>-<UTC>` (erasure then stays blocked while it is there, A111), create a fresh empty folder as in Preparation, and approve a retry |
| pair comparison fails (after R0b) | both attempts are already appended; stop; R1 would refuse; owner decision |
| a STOP before any attempt was created (preflight: manifest, image, `DOCKER_HOST`, configuration hash, folders, "another BharatFace command is running") | nothing was started, written or logged. Fix the cause (for the quiet window: `make down`, or wait for the other command; never kill an unidentified process) and run the step again. A manifest or image refusal on code you did not change means the approval no longer matches: owner decision, never edit the manifest to fit |

**Reads.**

- Host: the three P1 tables, the training crop folders' and files' metadata,
  and, in `r0_gate.py`, every embedded training crop's bytes (hashed, never
  decoded or shown) and the new store.
- Container: the three P1 tables, the union's training crops, one weights file
  and `/proc/cpuinfo`.
- Never: the catalogue, the split table, the raw dataset, list `meta.json`, P2
  or P3, the shared stores, anything about validation or test, or the content
  of `access.log` beyond what the append tool states.

**The rehearsal.** It is identical to a real step except for the
configuration and the approval checks (A119: its own synthetic code manifest,
any local image ID; it approves nothing). `cli_rehearsal.py` replaces only `plan_rq6._bytes` for the
training configuration and `TRAIN_CONFIG_SHA256`. The real loader, CLI,
`--pipelines`, P1 pins, weights check, model, store writer and access log
then run unchanged on a synthetic world, with the real weights mounted
read-only. Native tests run the same path with the model stubbed, also under
`python -I`; only the Docker rehearsal exercises the mounts and the real
model.

### 14.11 R1 runbook (training-only fit, A120)

R1 runs only through `ops/r0/r1-step.sh`, which mounts R1's inputs and nothing
else. It supersedes `make lab CMD="fusion fit"` (§13.5), whose mounts expose the
whole private folder read-write and the raw dataset. Each run needs the owner's
approval. Nothing here deletes, overwrites or retries anything.

**Mounts.** Read-only: the code (`src`, the A119-approved tree), the three
training lists' `P1.parquet` and `P2.parquet`, `quality/features-train.parquet`
and `.json`, and the two training stores. Writable: the prepared `fusion/` folder
(models and the proposal) and `access.log` (one file, for the CLI's own
`fusion-fit-*` lines). Never mounted: the raw dataset, crops, model weights, any
other split, `splits.parquet`, the catalogue, `r0-pending/`, or anything else in
the private folder. Container hardening is R0's, with `--pull never` and
`--context rootless`. The command is fixed: `fusion fit --split train --quiet` -
every list, the plan's bootstrap; no `--lists`, `--bootstrap` or `--seed`.

**Preparation (once, owner).** `umask 077; mkdir -m 700 "$HOME/bharatface-private/fusion"`
(no `-p`). The quiet window of §14.10 applies: `make down` first.

**Anchoring the stores (owner, after R0; F3; A130, A132).** Right after each R0
step's gate passed and its attempt was appended and verified, and before any
other step, the owner runs these commands in the owner's own terminal and writes
the attempt folder name and **both** of the store's file hashes, vectors and
index (W-1, amended 2026-11-21), in an off-machine private note the owner
controls (A130 step 3):

```
/usr/bin/sha256sum "$HOME/bharatface-private/embeddings/sface__scrfd__train/vectors.npy" \
                   "$HOME/bharatface-private/embeddings/sface__scrfd__train/index.parquet"
/usr/bin/sha256sum "$HOME/bharatface-private/embeddings/arcface_r50__scrfd__train/vectors.npy" \
                   "$HOME/bharatface-private/embeddings/arcface_r50__scrfd__train/index.parquet"
```

That off-machine note is the store anchor. The four store hashes are never
written in A120, in any other decision-log row or in any repository file; under
A130 no Claude session sees or handles them, and A132's operating control
applies to them. For the current stores the anchors are the owner's phone notes
described in A131 and A132. The four store hashes are separate from the A119
code-manifest anchor, whose recording is governed by A119 and A124 and is not
changed here; how A132's operating control applies to the manifest anchor is an
open owner question.
A store whose R0 `result.json` predates W-1 (no `index_sha256`) can never bind:
R1 refuses it rather than accept the vectors alone, and a new approved R0 is
needed.

**Command (A135).** No hash is ever an argument or an environment variable of
the step: `R1_APPROVED_STORES` is no longer read, and the step refuses while it is
set. The step asks for the four store hashes at hidden prompts on the terminal;
the owner types them from the owner's private record, never from a conversation
or a file on this machine (A132). The A119 inputs are unchanged:

```
R0_IMAGE_ID=<A119 image ID> R0_APPROVED_MANIFEST=<A119 anchor> \
R1_ATTEMPTS=<R0a attempt folder>,<R0b attempt folder> \
bash ops/r0/r1-step.sh real bind      # P2: the binding check alone
```

and the same without `bind` for R1. **Neither may run yet:** both wait for the
owner's approval of A135, a new approved code manifest recorded by the owner
(the A124 manifest no longer matches the changed code, so a real step refuses
until then), and the separate approval of each run. How A132's operating control
applies to the manifest anchor, which still arrives as `R0_APPROVED_MANIFEST`
(A119's own interface), remains an open owner question.

**What it checks, in order, before it starts anything:** the A119 code manifest,
`DOCKER_HOST`, the approved image (exactly as R0); the training configuration
hash; `fusion/` and `access.log` are a real folder and a regular file; the quiet
window, plus a running rehearsal command (`cli_rehearsal.py`, which the quiet
window's pattern does not match); then
`r1_bind.py` (F3): for each store, its attempt folder is a real `R0a-`/`R0b-`
folder; it verifies as appended (A113) and its log is a success (mounts, start,
end; no aborted line); its `gate.json` passed for that pipeline; the store holds
exactly its three regular files; and, for `vectors.npy` and for `index.parquet`
each, the file's own hash equals the owner's anchor, the store's `meta.json` and
the attempt's `result.json` (W-1). A missing or malformed hash in either record
refuses; so does a result written before R0 recorded `index_sha256`. A store rebuilt
outside R0, or rewritten by an erasure, refuses. Only then does it print R1's
mounts. Paths holding a comma or a line break refuse (they would change the
mount specification). Last, it asks Docker (bounded, 20 s each) for any
container named `bf-real-R1` or `bf-rehearsal-R1` **in any state**: one that
exists refuses, so a name conflict never reaches `docker create` and a running fit
is never joined; a Docker that cannot answer refuses too (fail closed).
In P2 mode (`bind`) the order is the same up to the binding check, except that
`fusion/` must be absent (P2 comes before it is created); after a passing check
the step ends: it lists, creates or starts no container (§14.12).

**Container lifecycle (W-2, amended 2026-11-21).** Just before the run the step
notes `access.log`'s size; the run's outcome is read only from the lines
appended after it (`r1_bind.py --state ACCESS_LOG OFFSET` prints one word:
`none`, `started`, `ended`, `failed` or `unknown`). The step exits with Docker's
own status (or 130/143/129 for Ctrl-C, TERM, HUP), never a re-typed one, and
passes Docker's error text through.

- **Ended, Docker 0:** the result is printed; next is R2.
- **`none`:** the fit never started (Docker 125, such as a name conflict that
  appeared after the check or a missing image; 126/127; or a start-up error before
  the fit). No fit line was written, so the fit wrote no model and no proposal.
  The one file this run made in `fusion/` is `r1-result-<UTC>.json`, which the
  step creates before the launch to hold the client's output. It is usually
  empty (Docker's errors go to the terminal) and may hold partial client
  output; the STOP message names it and says which. It is kept as it is (never
  deleted or overwritten) and nothing reads it (W-C, amended 2026-11-21). The
  run is never called a fit failure.
- **`failed`:** the fit itself failed and recorded `fusion-fit-failed`; follow
  the recovery table.
- **`started`, `unknown`, or Docker 0 without an end line:** ambiguous; owner
  recovery "ambiguous R1" below.
- **Docker exits non-zero but the container may still run:** nothing is
  classified (a late line would change the outcome); wait, then classify.

**Create, then start (W-B, A122, amended 2026-11-22).** The step no longer uses
`docker run`. It makes a random 128-bit run label (`bf.r1.run=<32 hex>`, known
only to this invocation), then `docker create --label <it> --name bf-<mode>-R1`
(same hardening, mounts and command as before), checks that Docker lists exactly
one container with this run's name **and** label, that `docker inspect` proves
it this run's (name, label and image all equal) and that it is `created` and
never started (`StartedAt` `0001-01-01T00:00:00Z`), and only then runs
`docker start --attach <full ID>`. Only this step ever starts the container, by
its full ID, so a container of this run that this step did not start has run
nothing.

**Ownership (how it is verified).** Docker is asked, bounded, for the containers
that have this run's exact name **and** this run's label (`ps --all --no-trunc`
with both filters), which gives each one's full ID and state. A listing alone
never leads to an action; the late-create watch only lists. Before any action
on a container, the step inspects it by that listed full ID and requires its
name, its `bf.r1.run` label and its image all to equal this run's; a removal
also requires it to be `created` with `StartedAt` `0001-01-01T00:00:00Z`. The
action (`rm`, `kill` or `stop`) then names that same full ID, in the same round.
A container that the listing shows as exited, dead or removing is left alone
(`--rm` removes it). A failed, timed-out or mismatching inspection, a `created`
container with a start time, or a state the step does not know stops the
clean-up, which then records nothing; a container that vanishes between the
listing and the inspection is therefore reported as unresolved, never as
settled. One that starts or vanishes between the inspection and `docker rm` is
not removed (`rm` without `-f` refuses a running container) and no removal is
claimed; the next round sees what Docker then lists. The step does not check the
ID's format itself; the rehearsal confirmed that Docker lists the full 64-hex
ID. A container without this run's label - another run's, an unrelated one, one
that merely shares the name - is never listed by these queries and so never
touched; the pre-run check, by name alone, refuses to start while any container
of either R1 name exists in any state.

**Clean-up (`settle`).** Used after an interruption, a failed create and a failed
start. At most 21 rounds, 2 s apart; each round lists this run's containers and
proves each one before acting:

- **created, never started:** removed by its full ID with `docker rm` - never
  `-f`, so Docker refuses if it has started meanwhile (the next round then sees
  it running). A removal is reported only once Docker no longer lists it;
- **running:** SIGINT (`docker kill --signal INT <ID>`, so the fit records
  `fusion-fit-failed`); after 15 rounds, one bounded `docker stop --time 30`;
- **exited, dead, removing:** settled (`--rm` removes it).

It returns success only when, by Docker's own answer, none of this run's
containers remains or each has exited; otherwise the step records nothing and
names the owner recovery.

**Late-create watch.** When the create was interrupted or failed, the daemon may
still finish a request it had already accepted. The step then watches for this
run's container for 15 checks, 1 s apart, before `settle`. If none appeared, it
says so and names the label to look for later (the residual below).

- **Interrupted** (Ctrl-C, TERM, HUP; Docker runs in the background, so the
  signal is handled at once): in this order -
  1. The step ends the Docker client first (KILL), if it is still this script's
     own child, so it can send no further create or start request.
  2. If the create was in flight: the late-create watch.
  3. `settle` (above).
  4. It classifies only once `settle` succeeded; otherwise it records nothing and
     names the owner recovery.

  The client is found through bash's `$!`, which the launch itself sets, so a
  signal at any moment of the launch either comes before it (no client yet) or
  after it (then `$!` names the client). The child check stops a reused PID from
  ever being signalled.
- **The create failed** (Docker non-zero; a daemon refusal such as 125, or a
  client failure after the daemon accepted the request): the late-create watch,
  then `settle`, then the classification. Even a plain name conflict therefore
  takes about 15 s.
- **The start failed** (Docker non-zero): a container that may still run is never
  classified; otherwise `settle`, then the classification.
- **Signals during the clean-up.** From the moment the clean-up begins, Ctrl-C,
  TERM and HUP are ignored (set before the EXIT trap is cleared, so no signal
  can arrive unhandled) until it has finished; only SIGKILL stops it. The
  default handling is restored once the post-start clean-up has finished -
  after a successful run, or after a failed start that `settle` resolved -
  before the final report; after a failed create the step exits with the
  signals still ignored. Nothing is ever deleted, overwritten or reset other
  than this run's own never-started container.
- **How long the clean-up can take (W-D, amended 2026-11-22).** Every step has a
  fixed bound in `r1-step.sh`; each Docker call in the clean-up runs under
  `timeout -k 5 20` (25 s at most), except `docker stop` (`timeout -k 5 40`,
  45 s):

  | Step | Bound |
  |---|---|
  | end the client (KILL, cannot be caught) | immediate |
  | late-create watch, only after an interrupted or failed create: 15 × (one listing + 1 s) | 15 × 26 s = 390 s |
  | `settle`: 21 rounds × (one listing + one `inspect` + at most one action + 2 s) | see below |
  | — worst case, a never-started container whose `docker rm` times out every round | 21 × 77 s = 1,617 s |
  | — worst case, a running container (SIGINT once, `docker stop` once) | 21 × 52 s + 25 s + 45 s = 1,162 s |
  | after a failed start, the "still running" listing before `settle` | 25 s |
  | **worst total** (interrupted or failed create, then the `rm` case) | **2,007 s, about 33 min 30 s** |

  The bound assumes three things. First, `timeout` kills each Docker client
  after its grace period and the client then exits; a process stuck in
  uninterruptible I/O would not. Second, the pauses are not stretched (a
  suspended or overloaded host would stretch them). Third, the last step,
  reading the run's few `access.log` lines (at most 1 MiB, not under a
  timeout), finishes in seconds. The worst case is reached only when Docker
  exceeds every timeout. With a responsive Docker and a fit that honours SIGINT,
  the synthetic rehearsal measured about 2.3 s for a clean-up that removed a
  never-started container and about 2.2 s for one that stopped a running fit; a
  watch that finds nothing takes about 15 s. After a failed start (no watch),
  the worst case is 25 s + 1,617 s = 1,642 s. Before the launch, the container
  checks take at most 2 × 25 s.

**Erasure and R1 (W-3).** R1 holds no lock that `forget` sees, and R1's quiet
window is checked only when it starts. So:

1. **Never run a privacy erasure (`forget`) while R1 is running.**
2. Before starting an erasure, confirm that no R1 container, real or
   rehearsal, exists:
   `docker --context rootless ps --all --filter name=^/?bf-real-R1$` and the
   same for `bf-rehearsal-R1`; both must print nothing.
3. After an interrupted or ambiguous R1 run, resolve its state first: the
   container has stopped, and `r1_bind.py --state` prints `ended`, `failed` or
   `none`, or the owner has recorded the ambiguous case. Only then erase.
4. An erasure that runs between anchoring and R1 changes a store, so R1 then
   refuses; that is the intended outcome, not a fault.

A118's own protections are unchanged.

**Bootstrap provenance (F9, F10).** Each frozen model records the bootstrap
replicates and seed it was fitted with, inside its own hash, and the proposal
repeats them. `study rq6` with an approved appendix refuses any model not fitted
with the plan's values (1,000 replicates, seed 20261112). Every study's
`metrics.json` header now records the values actually used; with the plan's
values it is byte-identical to before, so earlier frozen runs keep their hashes.
**Owner check:** the phase-7 RQ1 reference run that the reproduction gate trusts
(A109) must have used no override; the header cannot prove it, so confirm it
from the run records.

**The proposal is never replaced (F12).** `fusion/appendix-proposal.json` is
written once (0600, appearing atomically and only if no file has that name). An
identical rerun leaves it untouched; a different one - including a later fit of
fewer lists - refuses.

**Audit lines.** The CLI appends `fusion-fit-start`, then `fusion-fit-end`, or
`fusion-fit-failed` (lists and the exception type only) on any error or
interruption. A killed container (SIGKILL, power loss) leaves a start line alone.
A refused erasure writes no line by owner decision (A118, A120).

**R1 recovery.** Never delete a model, the proposal or a store by hand.

| State | Action |
|---|---|
| a STOP before Docker (approval, binding, folders, quiet window, an existing R1 container) | nothing was started or written; fix the cause; a binding refusal on stores you did not change is an owner decision (never re-anchor to fit); an existing R1 container is resolved as its own run first (never removed to make room) |
| "the fit never started" (`none`) | the fit wrote no model and no proposal; the only new file is the empty or partial `fusion/r1-result-<UTC>.json` the STOP names. Keep it (never delete or overwrite it; a rerun writes a new timestamped one). Fix the Docker or start-up cause named in Docker's own error, then rerun |
| ambiguous R1: "may still be running", `started`, `unknown`, or Docker 0 without an end line | no erasure, no rerun. Wait until both `ps` commands above print nothing (never kill an unidentified container); then run the `--state` command the STOP printed. `failed`/`none`: as their rows. `ended`: the fit finished; run the same command again, which keeps identical models and the identical proposal and prints the result. `started`/`unknown`: the container was killed or something else wrote to the log. Record it, then rerun the same command as in "failed or interrupted" |
| any **interrupted** R1 (Ctrl-C, TERM, HUP), or a failed create or start, whatever the STOP said - including "the fit never started" - and any `bf-real-R1` or `bf-rehearsal-R1` container found later | the step has already removed its own never-started container or stopped its own running one where it could prove it this run's (W-B, A122, below). Still treat the run as an **ambiguous R1 attempt** until checked: no other R1 run and no privacy erasure until the owner has inspected. Inspect with both `ps --all` commands above, more than once, a few minutes apart, and with the label the step printed (`docker --context rootless ps --all --filter label=bf.r1.run=<label>`). A container carrying that label that appears later should be `created` and never started (only the step starts it). The owner removes it only after all of these checks: (1) list it by the exact run label, untruncated: `docker --context rootless ps --all --no-trunc --filter label=bf.r1.run=<label> --format '{{.ID}} {{.Names}} {{.State}}'` - exactly one line, state `created`; (2) capture that line's full ID (64 hex characters with `--no-trunc`; the step itself does not validate the ID's format, so the owner reads it); (3) inspect that exact ID: `docker --context rootless inspect --format '{{.Name}} {{index .Config.Labels "bf.r1.run"}} {{.Image}} {{.State.Status}} {{.State.StartedAt}}' <full ID>` must print `/bf-<mode>-R1`, the exact run label, the expected image ID (A119's for a real run), `created` and `0001-01-01T00:00:00Z`; (4) remove it only by that same full ID: `docker --context rootless rm <full ID>` (never `-f`); (5) confirm that the listing from check (1) now prints nothing. If any check fails - no line or more than one, another name, label or image, a start time, the container is running or in any state but `created`, `docker rm` refuses, or ownership is in any way ambiguous - stop, remove nothing and seek review. Any other container - without that label, with another label or running - is resolved as its own run: wait until it shows `exited` or is gone. Record what was found and decided. Never prune, never use `-f`, never remove by name alone, and never touch an unrelated container, image or volume |
| failed or interrupted, some models written, no proposal | rerun the same command: refits are deterministic, so identical frozen models are kept untouched and the missing ones written; the proposal is written at the end |
| "a different frozen model exists" or "a different appendix proposal exists" | the inputs differ from the earlier fit: stop. Owner decision: move `fusion/models/` and the proposal aside to `fusion-rejected/<UTC>/` (never delete), record why, approve a new run |
| "a proposal draft from an interrupted fit exists" | owner: move `fusion/appendix-proposal.json.tmp` aside, then rerun |
| the stores were erased or rebuilt after anchoring | R1 refuses; a new approved R0 and new anchors (A120) are needed |

**W-B: the Docker daemon race (documented 2026-11-21; closed as far as it can be
by A122, 2026-11-22).** A Docker client sends the daemon requests that the daemon
may still complete after the client is killed. The first synthetic R1
rehearsal (2026-11-22, before A122) showed it: a Ctrl-C during `docker run`
left a `created` container that appeared after the step had reported "the fit
never started". With create, then start (above):

- **A late create** is caught by the late-create watch and removed by its full
  ID once proven this run's and never started. One that lands **after** the
  15-check watch is not: it stays `created`, carries this run's label, has run
  nothing and can only be started by this step, which never will. The step says
  so and prints the label; the next run refuses while it exists (the pre-run
  check), and the owner removes it only through the checked procedure in the
  recovery table (list by the exact label with `--no-trunc`, inspect that full
  ID for name, label and image, `docker rm` by that ID, never `-f`; stop and
  seek review if anything fails or is ambiguous).
- **A late start** concerns a container that already exists, so `settle` sees
  it: `docker rm` without `-f` is refused for a running container, and the next
  round stops it with SIGINT. A removal is never claimed for it.
- **Automatic removal is limited** to this run's own never-started container,
  proven by name, label, image and full ID, removed with `docker rm` (never
  `-f`). Nothing else - no other container, image, volume or resource - is ever
  removed or pruned, by the step or as part of the recovery.

**Synthetic Docker rehearsal of the create-then-start lifecycle, 2026-11-22
(A122 evidence; synthetic world, rootless context, the local image
`sha256:c17e1c7d…1f12`, approves nothing).**
Seven R1 runs on a fresh world whose synthetic manifest pinned this
`r1-step.sh`:

| Run | What happened | Result |
|---|---|---|
| normal (three runs) | output streamed to the result file; models and proposal identical across reruns; Docker events recorded for the second and third run only (the rehearsal driver lost them for the first): create, attach, start, die (exit 0), destroy (`--rm`) | each exit 0, `ended` |
| Ctrl-C to the step's process group just after the create | this run's never-started container proven and removed with `timeout -k 5 20 docker rm <full ID>` (no `-f`); Docker events: create, destroy only; removal reported truthfully | exit 130, `none` |
| Ctrl-C during the preflight | no container, no result file, no log line (bash's default handling, before the traps are set) | ended by SIGINT (a shell shows 130; the driver reported −2) |
| Ctrl-C while the start was in flight | the daemon still started the container (the late-start race); no `rm`; stopped with `docker kill --signal INT <full ID>`; destroyed by `--rm` | exit 130, `none` |
| Ctrl-C mid-fit, then three more Ctrl-Cs to the same group during the clean-up | the clean-up finished; `docker rm` without `-f` sent to the running container by the rehearsal driver was refused by Docker ("container is running") | exit 130, `failed` |

Confirmed on real Docker: the label filter with `--no-trunc` (full 64-hex IDs;
a wrong label matches nothing), the `inspect` format the step parses, `StartedAt`
`0001-01-01T00:00:00Z` for a never-started container, `start --attach` streaming
and exit-code pass-through, `rm` without `-f` refusing a running container,
the transient `dead` and `removing` states, and the `timeout -k 5 20` wrapper on
the clean-up's `ps`, `inspect`, `rm` and `kill` calls (`docker stop` never ran,
see item 3 below). No container of any other name had any event; the inventory was
the same (empty) before and after.

**Not verified with real Docker (limitations; covered by the stub tests in
`tests/test_r1_step.py` and fail-closed by design):**

1. a create that fails **without** a signal (a name conflict that appears after
   the pre-run check, or a client failure after the daemon accepted the
   request): reproducing it would need an extra container or killing the Docker
   client by hand, outside the approved driver;
2. a late create that lands **after** the 15-check watch: the real daemon always
   finished the create within about 0.1 s;
3. a Docker call that exceeds its timeout, and the bounded `docker stop` (it
   needs a hung daemon or a container that ignores SIGINT);
4. the protection of an unrelated container actually present on the daemon:
   none existed, and creating one was outside the rehearsal's scope.

R1's *output* does not block an erasure: model files hold no identifiers, and
`study rq6` already refuses models whose training inputs changed. A *running*
or unresolved R1 run does: see "Erasure and R1 (W-3)" above.

**Limits.** Those of A119 apply. The container can read `access.log`'s aggregate
lines (it holds no identifiers by design); the alternative, an R1 attempt log,
would change the A112-A117 verifier. R1's memory and run time on real data are
unmeasured; on the synthetic world (900 training people) a fit took about 2 to
3.5 minutes, with a peak of about 191 MiB of the 4 GiB limit (the first R1
rehearsal; memory was not sampled in the A122 rehearsal). The rehearsal
(`r1-step.sh rehearsal`, after both R0 rehearsal steps were appended and gated,
anchored to the rehearsal stores' hashes) uses its own synthetic manifest and
approves nothing.

### 14.12 Secure binding and P2 (A135, 2026-11-28)

**Why.** The earlier interface took the four store hashes in an environment
variable and passed them to `r1_bind.py` as command-line arguments, and the host
binding check ran in the `.venv` with site start-up code, third-party libraries
and cached bytecode that the manifest does not cover (§14.11; A119 Limits).

**What changed.**

- **Input.** `r1-step.sh` asks for the four hashes at hidden prompts on the
  controlling terminal (`/dev/tty`), with echo off for the whole sequence. The
  values live only in shell variables that are never exported (an export
  attribute inherited from the caller is dropped first). Any malformed value, end
  of input, Ctrl-C, Ctrl-\, Ctrl-Z, TERM or a closed terminal clears them,
  restores the terminal settings and ends the step: no retry, no partial use, no
  check. Core dumps are off. The manifest anchor and the four hashes reach the
  binding check only through a pipe written by the shell's own `printf`, and the
  check starts with an empty environment (`env -i`).
- **Refusals before anything.** Shell tracing, verbose, allexport, errtrace or
  functrace mode; `BASH_ENV`, `ENV`, `BASH_XTRACEFD` or `POSIXLY_CORRECT`;
  inherited functions or traps; `extdebug`; any `LD_*` variable;
  `R1_APPROVED_STORES`. **Owner note:** this machine's environment may set
  `LD_LIBRARY_PATH`; unset it in the terminal used for P2 and R1.
- **Runtime.** `r1_bind.py` uses the standard library alone and runs under the
  root-owned `/usr/bin/python3.12` with exactly `-I -S -B -X
  pycache_prefix=/proc/bf-no-pycache --check-hash-based-pycs always` (no other
  option). `r0_runtime.check_startup` refuses any other start; `install` then
  allows imports only from the root-owned standard library and from `src/`, where
  each file is read once, its SHA-256 compared with the approved manifest, and
  exactly those bytes compiled. No bytecode is read (procfs holds no cache), no
  bare `.pyc`, zip archive, namespace package or third-party module is imported.
  The training configuration is not parsed: its hash must be the approved one,
  and the few values binding needs are pinned in `r1_bind.py` and checked against
  the configuration by a test.
- **Output.** One line on standard error: `{"bound": ["R0a", "R0b"], "check":
  "passed"}`, or one fixed `STOP:` line that names no value and no path in the
  private folder; an unexpected error gives a fixed line, never a traceback. In
  R1 mode the mount list goes to the step on standard output; in P2 mode nothing
  does.
- **Pair condition.** The binding check also requires both stores to agree on
  every field R1's fit compares and to carry the same index hash. This
  recomputes the pair check's condition from the two `meta.json` files; it does
  not replace the separately approved pair check (A130 order).
- **P2 mode** (`r1-step.sh real bind`). The same preflight as R1 (A119 code
  manifest, `DOCKER_HOST`, the one read-only image inspection of F5,
  configuration hash, `access.log`, quiet window), except that `fusion/` must be
  absent; then the prompts and the binding check, and the step ends. It never
  lists, inspects, creates or starts a container and prints no mount list.
- **Bytecode in the code trees.** The manifest check (`tree_problems`) now also
  refuses a `.pyc` outside a `__pycache__` folder, a `__pycache__` that is not a
  folder, and any `__pycache__` entry but `<module>.cpython-312[.opt-N].pyc` for
  an existing `<module>.py`. All other host tools run with `-B` and the same empty
  bytecode prefix, so no cached bytecode is read by any step.

**What this does not protect against.** A process running as the owner's user,
which can change the step, `r0_runtime.py` or `r1_bind.py` before they run, or
act between the shell's manifest check and the import; root; a debugger attached
to the process; keystroke capture before the terminal. `r0_runtime.py` and the
entry script run before any check and cannot verify themselves (their hashes are
compared with the manifest afterwards, which catches drift, not an attacker). The
other host tools still use the `.venv` and its third-party libraries (A119
Limits). The A119 manifest anchor still arrives as an environment variable.

**Evidence.** `tests/test_r1_secure.py` and `tests/test_r1_step.py` (synthetic
data, Docker stubbed): interpreter start-up refusals; verified imports with
packages and relative imports; changed, unlisted, sourceless, namespace and
third-party modules refused; a planted cache never read; the input and output
contracts; every prompt failure (exit codes, terminal restored, no container
operation); every instrumentation refusal; an exposure sweep of process
arguments and environments (sampled), Docker's arguments and environment, the
terminal and the run's files; a broken binding check (early exit and broken pipe,
malformed output, missing or wrong `END`) and a refusing real one never reaching
a container; P2 on a real rehearsal world with no Docker call at all. An
independent review (2026-11-28) found seven issues - inherited exports, `LD_*`
variables, echo between prompts, an overstated docstring, unpinned interpreter
options, three weak tests and POSIX mode - all fixed with tests before A135.
