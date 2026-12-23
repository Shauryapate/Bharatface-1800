# A139: open and provisional readings of the descriptive RQ6 outputs

**Status:** Prepared by Claude Code, 2026-12-23, for the owner's decision under A139. Records no decision.

Decision row A139 (package G3) brings the RQ6 code into line with the
descriptive outputs that the frozen plan `src/bharatface/studies/plan_rq6.yaml`
lists. Where the frozen text allows more than one reading, A139 requires the
candidate readings to be listed for the owner. **Under A139, each chosen
reading is recorded in a separate decision row before the branch
`manifest-changeset-1` is merged.** None of the outputs below decides a
verdict, an estimability flag, `gap.applicable`, `gap.estimable` or a
phase-10 input. They are all descriptive.

This note lists eight readings. Three outputs are not implemented, (i) to
(iii). Five are implemented on the branch under a provisional reading, (iv) to
(viii); the code stays as it is until the owner decides. Plan line numbers
refer to `plan_rq6.yaml` as frozen (identical on `main` and on the branch).
Code line numbers refer to `src/bharatface/studies/fusion.py` on the branch
as of this note, uncommitted. No real-data value is used anywhere here.

Where the new outputs sit in `metrics.json` (under `results.<list>.<pipeline>`):
`descriptive.*` (label `descriptive.role`), `H6b.P2_cllr_cal_transfer_estimate`
(label in its `role`), `H6b.C1_P2_cllr_cal` (label `H6b.C1_P2_cllr_cal_role`),
and `gap.dP1` or `gap.dP2` reported alone (label `gap.role`). The rendered
report has a section "Descriptive outputs (A139)" that names them.

## Summary

| # | Reading | Branch today |
|---|---|---|
| (i) | H6a's descriptive D on population F | not implemented |
| (ii) | C1 calibration diagnostics and epsilon sensitivity | not implemented |
| (iii) | Slope quantiles: units, and point or bootstrap | not implemented |
| (iv) | C1 Cllr_cal on P2: point, or point plus interval | provisional: point |
| (v) | Whether the `c1_invariance` cells apply the FNMR estimability floor | provisional: only the existing P1 end-to-end B0 does |
| (vi) | Meaning of "distinct scores lost to ties" | provisional: the existing float32-merge count |
| (vii) | Whether `transfer_flag` is reported when only dP2 exists | provisional: not reported |
| (viii) | P2 epsilon sensitivity; whether C1 Cllr_cal sits under the Q-fitted branch | provisional: main epsilon only; under the Q-fitted branch |

## (i) H6a's descriptive D on population F

**Frozen text.**

- Line 270, `populations.F_full`: "all P1 people of the list minus
  feature-incomplete punches (descriptive)".
- Line 315, `draws`: "one bootstrap.draws(len(M people), 1000, 20261112) per
  pipeline x list, shared by B0, F1, F1_cal, P1, P2, FNMR, Cllr, G, L, R".
- Line 318, `h6a_fusion.population`: "M, P1, end to end; F and comparison
  level descriptive".
- Line 319, `h6a_fusion.statistic`: "D = FNMR_P1(F1) - FNMR_P1(B0), per
  replicate (paired, shared draws)".

**Candidate readings.**

- (a) Separate draws for F, `bootstrap.draws(len(F people), 1000, 20261112)`,
  shared by B0 and F1 on F. D on F is paired, but its draws are not M's.
- (b) M's frozen draws. They are sized to M, so F's people outside M have no
  defined weight. This needs a further rule (weight 1, or leave them out), and
  leaving them out is no longer population F.
- (c) Point only on F, no interval.
- For each: F end to end only (the level H6a decides on), or at both levels.

**Branch today.** Not implemented. The descriptive block
(`fusion.py:1391-1451`) builds nothing on F. The only D outside H6a is
`descriptive.H6a_D_comparison_level`, on M (`fusion.py:1403-1407`).

**What each reading would change.** Every reading adds a new descriptive key
and a population-F build (P1 people of the list minus feature-incomplete
punches), and changes no existing value. (a) adds a second set of draws per
pipeline x list, which line 315 does not mention. (b) needs a weighting rule
that the plan does not state. (c) adds the least code, and gives no interval.

*Recommendation (Claude, may be rejected):* (a), end to end only, labelled as
using F's own draws with the plan's seed, so that it is paired within F and
never compared with M's replicates.

## (ii) C1 calibration diagnostics and epsilon sensitivity

**Frozen text.**

- Line 163, `systems.C1.model`: "L = a + b s; unpenalised logistic
  regression on S's P1 rows, balanced classes" (no PAV map).
- Line 174, `systems.F1_cal`: "L = logit(Q(z)), Q = the final training PAV
  map; |L| <= ln((1 - epsilon) / epsilon)".
- Line 228, `calibration.epsilon`: "1.0e-4 # predeclared numerical posterior
  bound; |LLR| <= 9.21"; lines 229-234, `calibration.pav` (posteriors bounded
  to [epsilon, 1 - epsilon]).
- Line 253, `calibration.diagnostics`: "per-fold and validation F1 score
  quantiles (5/25/50/75/95 %); share of scores outside each map's fitted
  range; float32 merges on the verification path".
- Line 254, `calibration.sensitivity`: "everything above at epsilon 1e-5 and
  1e-3, delta(epsilon) paired with Cllr_cal(epsilon); report only".
- Line 255, `calibration.also_reported`: "the same for C1 (descriptive)".
- Line 353, `h6b_calibration.descriptive`: "[P2 Cllr_cal (transfer), C1 on P1
  and P2, F1 raw-logistic Cllr, reliability diagrams (10 equal-count bins),
  epsilon sensitivity]".

**Candidate readings.**

- (a) Validation-only diagnostics for C1: C1 LLR quantiles (5/25/50/75/95 %)
  and the float32 merges already reported. No "outside fitted range" (C1 has
  no map), no per-fold values (no fold C1 models are frozen), and no epsilon
  sensitivity, because epsilon bounds only PAV posteriors.
- (b) Bound C1's LLR to |L| <= ln((1 - eps) / eps) and report C1 Cllr_cal at
  1e-4, 1e-5 and 1e-3.
- (c) "The same" means the whole calibration pipeline for C1: a PAV map on C1
  out-of-fold scores, delta_C1(eps) and the per-fold diagnostics.

**Branch today.** Not implemented. The C1 outputs are `H6b.C1_cllr_cal`
(`fusion.py:1377`), `H6b.C1_P2_cllr_cal` (`fusion.py:1380`) and
`descriptive.c1_invariance` with `distinct_scores_lost_to_float32`
(`fusion.py:1408-1450`).

**What each reading would change.** (a) adds one list of quantiles per
protocol, study side only. (b) adds three C1 Cllr_cal points and a bound
that line 163 does not give C1. (c) is training side: it changes the fit, the
frozen models and the appendix content, so it is outside this branch's
study-only scope and would need its own preflight.

*Recommendation (Claude, may be rejected):* (a), stating in the report that
epsilon sensitivity does not apply to C1 because C1 has no bounded PAV map.

## (iii) Slope quantiles: units, and point or bootstrap

**Frozen text.**

- Line 173, `systems.F1`: "z = b0 + c.x + exp(eta) s, eta = g0 + g.x ...;
  slope > 0 always; never clipped".
- Lines 176-178, `systems.P2_application`: "z(i,j) = b0 + c.(x_i + x_j)/2 +
  0.5 [exp(eta_i) + exp(eta_j)] s_ij".
- Lines 179-181, `systems.miss_score`: "-inf for B0, C1 and F1, genuine side
  only, verification path only".
- Line 253, `calibration.diagnostics` (the existing z quantiles,
  5/25/50/75/95 %).
- Lines 356-360, `p2_transfer`: "... dP2, P2 calibration and slope quantiles
  on P1 probes vs P2 pairs are reported".

**Candidate readings.**

- P1 unit: (a) each acquired M probe once, the only probes F1 is applied to;
  (b) every M probe, acquired or not (every M probe has complete features);
  (c) per scored comparison, so weighted by the probe's number of comparisons.
- P2 unit: (a) every scored P2 pair, finite genuine plus impostor, each once;
  (b) genuine pairs only; (c) every P2 pair, including genuine pairs with an
  unacquired photo.
- Quantiles as points only (as the existing z quantiles), or with the shared
  bootstrap.
- Quantiles at 5/25/50/75/95 %, as A139 item 6 and line 253 state.

**Branch today.** Not implemented. Only `validation_quantiles` of z exist
(`fusion.py:1269`), unchanged.

**What each reading would change.** Each adds two new descriptive lists per
pipeline x list and no existing value. The unit choice changes the numbers
whenever probes have unequal comparison counts, or P2 has misses. A bootstrap
adds 1,000 quantile sets per list.

*Recommendation (Claude, may be rejected):* P1 (a) and P2 (a), points only,
at 5/25/50/75/95 %, matching how the z quantiles are reported.

## (iv) C1 Cllr_cal on P2: point, or point plus interval

**Frozen text.**

- Line 345, `h6b_calibration.cllr`: "0.5 [sum_gen w log2(1 + e^-L) / sum_gen
  w + sum_imp w log2(1 + e^L) / sum_imp w], shared draws, float64".
- Line 347, `h6b_calibration.cllr_cal`: "Cllr - Cllr_min, P1 and P2
  separately, never pooled".
- Line 353, `h6b_calibration.descriptive`: "... C1 on P1 and P2 ...".

**Candidate readings.**

- (a) Point only, as the existing `H6b.C1_cllr_cal` on P1.
- (b) Point plus a 95 % interval from the shared draws, through `_cllr_reps`,
  as A139 item 4 does for P2 Cllr_cal of F1_cal.

**Branch today.** Provisional reading (a): `H6b.C1_P2_cllr_cal` is a point
(`fusion.py:1378-1380`), labelled by `H6b.C1_P2_cllr_cal_role`
(`fusion.py:1381`). `H6b.C1_cllr_cal` on P1 is a point too (`fusion.py:1377`),
unchanged from `main`.

**What each reading would change.** (a) changes nothing. (b) adds a new
interval key beside the point; for symmetry, a new interval key for C1 on P1
would also be needed. No existing value changes either way.

*Recommendation (Claude, may be rejected):* (a), because A139 item 5 asks
for C1 on P2 "as" C1 on P1, which is a point, and item 4 names an interval
only for P2 Cllr_cal of F1_cal.

## (v) Whether the `c1_invariance` cells apply the FNMR estimability floor

**Frozen text.**

- Line 286, `fnmr.function`: "phase-4 VerificationData.summary((0.001,),
  weights), unchanged".
- Line 292, `fnmr.estimable`: "0.001 x impostor comparisons >= 10; replicates
  without genuine or impostor weight undefined and counted".
- Lines 310-313, `c1_invariance_check`: "point only - C1 through the same
  VerificationData as B0 (float32 cast, threshold, ties), P1 and P2, both
  levels, M; FNMR(C1), FNMR(B0), difference and distinct scores lost to ties
  reported; never forced equal".

**Candidate readings.**

- (a) No floor in any cell: the check is a point-only identity check of the
  verification path, not an estimate.
- (b) The floor in every cell: C1, B0 and the difference are null whenever
  `VerificationData.estimable(0.001)` fails for that cell.
- (c) Keep the present mix.

**Branch today.** Provisional reading (c). The P1 end-to-end cell takes B0
from `common.rate` (`fusion.py:1245`, used at `fusion.py:1415`), which returns
no value below the floor, so its B0 and its difference are null there. Its C1
comes from `VerificationData.summary` with no floor (`fusion.py:1414`). The
three new cells, `P1_comparison`, `P2_end_to_end` and `P2_comparison`, take
C1 and B0 straight from `VerificationData.summary` with no floor
(`fusion.py:1426-1450`). On a list below the floor, P1 end to end would show
B0 and difference as null while the other three cells show numbers.

**What each reading would change.** (a) would need the existing P1
end-to-end B0 (equal to `H6a.fnmr_B0`) left as it is, or a new unfloored key
beside it, since an existing value is not changed. (b) changes only the new
cells, plus the existing `P1_end_to_end.C1`, and only on a list below the
floor. (c) changes nothing.

*Recommendation (Claude, may be rejected):* (b), because line 292 is the
plan's one estimability rule for any FNMR, and the decision row should state
that it may null the existing `P1_end_to_end.C1` on a list below the floor.

## (vi) The meaning of "distinct scores lost to ties"

**Frozen text.**

- Lines 310-313, `c1_invariance_check` (quoted under (v)): "... distinct
  scores lost to ties reported ...".
- Line 253, `calibration.diagnostics`: "... float32 merges on the
  verification path".

**Candidate readings.**

- (a) Distinct float64 C1 scores minus distinct float32 C1 scores, over finite
  genuine plus impostor scores of the protocol; the same number at both
  levels.
- (b) Relative to B0: distinct float32 B0 scores minus distinct float32 C1
  scores, i.e. what C1 loses compared with B0 through the same cast.
- (c) As (a) or (b) on genuine scores only.
- (d) Only ties that change a decision: tied scores that fall on the
  threshold.

**Branch today.** Provisional reading (a). `_lost` (`fusion.py:131-134`) is
applied per protocol (`fusion.py:1411` and `fusion.py:1425`). The same count
fills `distinct_scores_lost_to_ties` in both levels of a protocol
(`fusion.py:1426-1450`). It equals the existing
`distinct_scores_lost_to_float32` on P1 (`fusion.py:1419`), which is
unchanged from `main`. The genuine -inf of the end-to-end level is one value
in both casts, so it does not change the count.

**What each reading would change.** (a) changes nothing. (b) gives the same
number as (a) whenever the cosine is exactly representable in float32 and
C1's float64 map keeps distinct cosines distinct. It can differ when the
cosines are not float32 values, or when an extreme slope merges cosines in
float64. (c) and (d) give smaller counts, and (d) is level and
threshold specific. Each of (b) to (d) changes only the new
`distinct_scores_lost_to_ties` values.

*Recommendation (Claude, may be rejected):* (a), as the reading the existing
`distinct_scores_lost_to_float32` already uses, recorded as such in the
decision row.

## (vii) Whether `transfer_flag` is reported when only dP2 exists

**Frozen text.**

- Line 327, `gap.components`: "dP1 = FNMR_P1(F1) - FNMR_P1(B0); dP2 =
  FNMR_P2(F1) - FNMR_P2(B0); always reported".
- Lines 328-332, `gap.applicable`: "... only G_B0, G_F1, dP1 and dP2 are
  reported".
- Line 341, `gap.transfer_flag`: "if the dP2 interval lies above 0, the gap
  change is stated to include worse same-quality matching".

**Candidate readings.**

- (a) The flag only alongside G_B0 and G_F1, because it qualifies "the gap
  change", which does not exist without them.
- (b) The flag whenever dP2 has an interval, since line 341 depends on the
  dP2 interval alone.

**Branch today.** Provisional reading (a). The flag is set only in the
full-gap branch (`fusion.py:1321-1322`). The partial-gap branch adds dP1 or
dP2 alone with the label `gap.role` and no flag (`fusion.py:1323-1332`).

**What each reading would change.** (a) changes nothing. (b) adds
`transfer_flag` to a partial gap that holds dP2. `phase10_inputs` and the
report's gap column do not read the flag, so neither changes.

*Recommendation (Claude, may be rejected):* (a), because without G_B0 there
is no gap change for the flag to qualify.

## (viii) P2 epsilon sensitivity, and whether C1 Cllr_cal sits under the Q-fitted branch

**Frozen text.**

- Line 239, `calibration.applied`: "Q on F1_final validation scores (P1; P2
  as transfer); no validation label used".
- Line 254, `calibration.sensitivity`: "everything above at epsilon 1e-5 and
  1e-3, delta(epsilon) paired with Cllr_cal(epsilon); report only".
- Line 347, `h6b_calibration.cllr_cal`: "Cllr - Cllr_min, P1 and P2
  separately, never pooled".
- Line 352, `h6b_calibration.inconclusive`: "otherwise, or delta or Q not
  estimable, or F1_final refused".
- Line 353, `h6b_calibration.descriptive`: "[P2 Cllr_cal (transfer), C1 on P1
  and P2, ..., epsilon sensitivity]".

**Candidate readings.**

- Sensitivity: (a) P2 Cllr_cal at the main epsilon 1e-4 only; (b) P2
  Cllr_cal, point and interval, also at 1e-5 and 1e-3, as P1 is.
- Placement: (c) C1 Cllr_cal on P1 and P2 only when Q is fitted, as now; (d)
  whenever F1_final is fitted, since C1 does not use Q and line 353 does not
  condition C1 on Q.

**Branch today.** Provisional readings (a) and (c). P1 Cllr_cal is reported at
every `cfg.epsilons` value (`fusion.py:1344-1350`). The P2 point and the new
interval are at the main epsilon only (`fusion.py:1360-1374`). `C1_cllr_cal`
and `C1_P2_cllr_cal` are computed inside the branch
`if fitted and calib.get("status") == "fitted"` (`fusion.py:1337`,
`fusion.py:1375-1381`), so both are absent when Q is not estimable.

**What each reading would change.** (a) and (c) change nothing. (b) adds two
new P2 entries per list; the existing P2 point and interval are unchanged.
(d) makes `C1_cllr_cal` and `C1_P2_cllr_cal` appear on a list where Q is not
estimable but F1_final is fitted. It changes no value where they already
appear. The H6b verdict stays inconclusive on that list.

*Recommendation (Claude, may be rejected):* (b), since line 239 puts P2 among
the scores Q is applied to and line 254 covers "everything above"; and (d),
since C1's Cllr_cal does not depend on Q.

## Pre-existing defect fixed by this change (not a reading)

This section records a bug fix, not a reading; it asks the owner for no
choice.

**The defect.** On `main` (and at the branch's last commit), `evaluate_list`
in `src/bharatface/studies/fusion.py` assigned the impostor identity groups
`iw` only inside the branch `if fitted and calib.get("status") == "fitted"`,
that is, only when the calibration map Q was fitted. The descriptive block
that follows uses `iw` under plain `if fitted:` to build the comparison-level
`VerificationData`. So on any pipeline and list where F1_final is fitted but Q
is not estimable, `evaluate_list` raised `UnboundLocalError` (cannot access
local variable `iw`), and `run()` aborted without writing a run.

**The fix.** That descriptive block already existed on `main` and already
used `iw`; it is not new. The A139 change assigns `iw` at the start of the
block (the new C1 comparison-level cells also use it), and as a side effect
that case now completes. The value assigned is the same expression as in the
Q-fitted branch.

**Regression test.**
`tests/test_rq6_study.py::test_q_not_estimable_with_a_fitted_final_model_completes_the_run`
runs the study on the synthetic lab with one fitted model's calibration
recorded as "Q not estimable" (as the fit records it). It checks that the run
completes, that H6b on that pipeline and list is inconclusive with the code's
reason for Q or delta not estimable, that H6a, the gap and the
comparison-level descriptive outputs are those of the Q-fitted run, and that
the verdicts follow the existing rules. Against the code at the branch's last
commit the same scenario raises `UnboundLocalError`.

**Why it matters.** Decision A129 point (3) expects "Q not estimable" as a
possible outcome alongside a fitted final model (the synthetic A124 R1
rehearsal produced it), and fixes how it is read: H6b inconclusive for that
pipeline and list. With the defect, that outcome would not have been read at
all: the R3 study would have crashed, and R3 may run only once.

**What it changes.** No verdict rule. The affected list's H6b is
inconclusive exactly as `h6b_calibration.inconclusive` (plan line 352) states:
"otherwise, or delta or Q not estimable, or F1_final refused". Lists where Q
is fitted give the same outputs as before.
