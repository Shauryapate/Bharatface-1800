# Phase 9 (RQ6) result report — TEMPLATE

**Template, 2026-12-15. Contains no result. To be filled only from R3's outputs
after R3 has run under its own approval.**

Fill rules: every `______` is filled from R3's own output (or the cited plan
section), never from memory, training numbers (other than the training-only projection copied from the frozen appendix), or any other run. Copy values
as printed. Do not add a hash that the decision row does not already record
(point to the row instead). Do not change a frozen rule, minimum or verdict
wording after seeing a number. Aggregates only; counts under 10 people are
written "<10". Plan = [`PHASE_09_RQ6.md`](PHASE_09_RQ6.md).

## 1. Status and provenance

| Item | Value (source) |
|---|---|
| Report status | ______ (draft / owner-reviewed) |
| R3 attempt ID | ______ (R3 attempt record) |
| Run date and time, with time zone | ______ |
| Command and runner | ______ (the approved R3 runner and its decision row) |
| Plan hash | "as recorded in decision row" ______ (row ______); checked equal to the run's recorded plan hash: ______ |
| Appendix hash | "as recorded in decision row" ______ (row ______); checked equal to the run's recorded value: ______ |
| Training configuration | ______ (as pinned; row A110) |
| Code manifest decision row | ______ (the row current at the R3 run; A136 is the last one known when this template was written) |
| Image check | ______ (lab image ID check result and its decision row) |
| R0a / R0b / R1 / R2 history | attempt IDs and decision rows ______ (R0a: A131; R0b: A132-A134, A137) |
| Owner approvals for R3 | ______ (row, date) |
| Preflight outcome | ______ (plan, appendix, model, feature, list hashes; reproduction gate; test split refused) |
| Protected files before and after | ______ |

## 2. Question and hypotheses (frozen wording)

Copied from PHASE_09 §1 and the header table; do not paraphrase.

- **Question:** RQ6 — can small models trained on frozen embeddings narrow the
  cross-quality gap? (PHASE_09, header table)
- **Hypothesis (research plan):** Quality-aware score fusion lowers
  cross-quality FNMR on unseen identities; calibration makes scores usable as
  probabilities. (PHASE_09, header table)
- **H6a:** fusion lowers P1 FNMR at FMR 0.001. **H6b:** calibrated fusion
  scores lose at most δ bits to perfect calibration. (PHASE_09, header table;
  rules in §7.3, §7.4)
- **Objective (PHASE_09 §1):** close the cross-quality gap without touching
  the backbone, using calibration and quality-aware score fusion trained on
  the training split. The projection head is deferred.
- Systems per §4: B0 baseline, C1 calibration, F1 fusion, F1_cal.
  Primary pipeline SFace + SCRFD; secondary and phase-10 reference ArcFace R50
  + SCRFD (A108).

## 3. Inputs

Take from R3's `metrics.json` header and the appendix. Test split stays sealed.

| Input | Value |
|---|---|
| Split used for fitting | train (fitting only; nothing refitted at R3) |
| Split used for evaluation | val, read once |
| Test split | sealed: ______ (confirm R3 refused it) |
| Embedding stores per pipeline | ______ (SFace store; ArcFace store; hashes only as already in decision rows) |
| Training lists | ______ (train, train-clean, train-clean-sface; P1 and P2) |
| Validation lists | ______ (raw, clean, clean-sface; P1 and P2; hashes as the run recorded them) |
| Feature tables | ______ (train, val) |
| Frozen models | ______ (model names, fit status per pipeline and list, appendix δ) |
| Reference run reproduced (population A, 6 decimals) | ______ (§7.1 gate: passed / stopped) |
| Population (M) per list and pipeline | probes ______; people ______; punches without features ______ % (more than 1 % makes a list inconclusive) |
| B0 genuine failures (failing people) on M at the B0 FMR 0.001 point threshold | P1 ______ (______); P2 ______ (______) (§7.2; minimum 20 failures from 10 people) |
| Estimable per list (H6a, gap quantities; H6b exempt) | ______ |
| Bootstrap | 1,000 identity replicates, seed 20261112, one shared set of draws per pipeline x list (§7.1); actual: ______ |
| Appendix precision projection (training only; from the frozen appendix) | ______ (B0 failures and failing people, P1 and P2; projected half-width of D; §7.5). The validation-size step needed its own approved resolution (PHASE_09 §14.5): that resolution's decision row ______ |

## 4. Results

One block per pipeline x list. Order: SFace + SCRFD (primary), then ArcFace R50
+ SCRFD (secondary). Lists: **clean** and **clean-sface decide**; **raw is
descriptive only** (label it so). Source: R3 `metrics.json`; plan §7.3, §7.4.
Do not drop a row because it is refused or not estimable: state the reason.

### 4.1 Per pipeline and list: fit status

| Pipeline · list | C1 final status (reason, kind) | F1 final status (reason, kind) | Q status | δ | Fold-level refusals (reported apart, A129) |
|---|---|---|---|---|---|
| SFace · clean | ______ | ______ | ______ | ______ | ______ |
| SFace · clean-sface | ______ | ______ | ______ | ______ | ______ |
| SFace · raw (descr.) | ______ | ______ | ______ | ______ | ______ |
| ArcFace · clean | ______ | ______ | ______ | ______ | ______ |
| ArcFace · clean-sface | ______ | ______ | ______ | ______ | ______ |
| ArcFace · raw (descr.) | ______ | ______ | ______ | ______ | ______ |

### 4.2 H6a — fusion (D = FNMR_P1(F1) − FNMR_P1(B0), on M, end to end)

| Pipeline · list | FNMR_P1 B0 | FNMR_P1 F1 | D (95 % interval) | Estimable (reason) | Reading (§7.3) |
|---|---|---|---|---|---|
| SFace · clean | ______ | ______ | ______ (______ to ______) | ______ | ______ |
| SFace · clean-sface | ______ | ______ | ______ | ______ | ______ |
| SFace · raw (descr.) | ______ | ______ | ______ | ______ | descriptive |
| ArcFace · clean | ______ | ______ | ______ | ______ | ______ |
| ArcFace · clean-sface | ______ | ______ | ______ | ______ | ______ |
| ArcFace · raw (descr.) | ______ | ______ | ______ | ______ | descriptive |

Estimable (reason) states why a list is or is not estimable: the P1 failure minimum, impostor-side estimability (0.001 x impostor comparisons >= 10), more than 1 % of punches missing features, or a non-finite score.

Also report FNMR at P2 for B0 and F1 (transfer evaluation; dP1 and dP2 per §8)
and the number of F1 scores merged by the float32 cast (§6): ______.

### 4.3 H6b — calibration (P1 Cllr_cal of F1_cal, on M)

| Pipeline · list | Cllr | Cllr_min | Cllr_cal (95 % interval) | δ | Reading (§7.4) |
|---|---|---|---|---|---|
| SFace · clean | ______ | ______ | ______ (______ to ______) | ______ | ______ |
| SFace · clean-sface | ______ | ______ | ______ | ______ | ______ |
| SFace · raw (descr.) | ______ | ______ | ______ | ______ | descriptive |
| ArcFace · clean | ______ | ______ | ______ | ______ | ______ |
| ArcFace · clean-sface | ______ | ______ | ______ | ______ | ______ |
| ArcFace · raw (descr.) | ______ | ______ | ______ | ______ | descriptive |

Cllr_cal is reported separately for P1 and P2 (§6): P2 values ______. Replicates
with undefined Cllr: ______.

### 4.4 Descriptive only (decide nothing, §6)

C1 results ______; sensitivity at epsilon 1e-5 and 1e-3 ______; reliability
diagrams ______ (aggregates only).

## 5. Verdicts

Read mechanically off section 4 using the frozen rules. No judgement, no
rounding, no re-run. If R3 prints a verdict, check it against this reading and
record any mismatch in section 9.

| Component | Supported | Not supported | Inconclusive |
|---|---|---|---|
| H6a (§7.3) | interval entirely below 0 on **both** clean and clean-sface | interval entirely above 0 on **either** list | otherwise, not estimable, or F1_final refused |
| H6b (§7.4) | 95 % upper bound <= δ on **both** decide lists | 95 % lower bound > δ on **either** list | otherwise, or δ or Q not estimable, or F1_final refused |
| Per pipeline (§7.5) | H6a and H6b both supported | either is not supported | otherwise |

Rules: a verdict stands only if **both clean lists** give it; otherwise
inconclusive (depends on the cleaning model); raw is descriptive. The RQ6 verdict is **SFace's**. ArcFace's is reported apart and
does not replace it. No multiple-testing correction (one primary pipeline;
every component must be supported on both lists).

| | H6a | H6b | Pipeline verdict | Reason (from the table above) |
|---|---|---|---|---|
| **RQ6 verdict: SFace + SCRFD** | ______ | ______ | ______ | ______ |
| Secondary: ArcFace R50 + SCRFD | ______ | ______ | ______ | ______ |

**Reminder: "inconclusive" must never be reported, summarised or described as
"not supported".** It means the data neither show the effect nor show its
absence. A not-estimable or inconclusive result is neither evidence of no
effect nor evidence of improvement (A129 (5)). Where the two lists are
inconclusive for different reasons, say so for each list.

**Precision-projection reading of an inconclusive result (§7.5).** Per §7.5 and
`precision_projection.role`, an inconclusive or not-estimable result is read as
limited power, not as no effect. The projection is shown for context only and
changes no rule. Projected B0 failures and failing people ______; observed
______; projected half-width of D ______; observed ______ (plain facts, no
comparison criterion).

## 6. Phase-10 inputs (no RQ6 verdict, no fine-tuning decision; §8)

Model: ArcFace R50 + SCRFD with its own F1. The same quantities for SFace are
reported with no decision role. Source: R3 gap outputs, on M, end to end.

| Quantity | SFace · clean | SFace · clean-sface | ArcFace · clean | ArcFace · clean-sface |
|---|---|---|---|---|
| G_B0 = FNMR_P1(B0) − FNMR_P2(B0) (95 % interval) | ______ | ______ | ______ | ______ |
| P1 and P2 failure minimums hold | ______ | ______ | ______ | ______ |
| Applicability of gap quantities | ______ | ______ | ______ | ______ |
| G_F1 = FNMR_P1(F1) − FNMR_P2(F1) (95 % interval) | ______ | ______ | ______ | ______ |
| dP1, dP2 (always reported) | ______ | ______ | ______ | ______ |
| Condition 1 | ______ | ______ | ______ | ______ |
| L = G_F1 − 0.5·G_B0 (95 % interval, lower bound) | ______ | ______ | ______ | ______ |
| Condition 2 | ______ | ______ | ______ | ______ |
| R = (G_B0 − G_F1) / G_B0, **descriptive only**; replicates with G_B0 <= 0 | ______ | ______ | ______ | ______ |
| Replicates with an undefined rate (L; R) | ______ | ______ | ______ | ______ |

Applicability rules (§8), applied exactly:

- Gap quantities apply only if the G_B0 interval lies **entirely above 0** and
  the P1 and P2 failure minimums hold.
- Interval entirely below 0: write "not applicable: cross-quality matching is
  not harder". Interval includes 0: write "not applicable".
- **Condition 1:** the G_F1 interval lies entirely above 0 on both clean lists.
  No target is set.
- **Condition 2:** L's lower 95 % bound is above 0 on both clean lists (L > 0
  means fusion recovered less than half of the gap). No ratio is tested.
- **Condition 2** applies "only where gap.applicable holds, else 'not
  applicable'". R is reported beside it, descriptive.
- **not_established:** a list fails or the lists disagree; a quantity not
  estimable or not applicable; F1_final refused.
- **transfer_flag:** if the dP2 interval lies above 0, the gap change is stated
  to include worse same-quality matching: ______ (applies / does not apply).
- R is never used for a decision; its interval may be heavy-tailed.
- Phase-10 conclusion: ______ (state only which conditions hold; the plan makes
  no fine-tuning decision here).

## 7. Mandatory limitations and disclosures

All of the following must appear in the filled report, in substance word for
word. Do not shorten or soften; do not describe any value as unexposed, deleted,
rotated, independently verified or sourced from the terminal alone.

**A137 (required by its Reporting clause).**
1. **Unresolved R0b interval.** On 2026-11-27, between R0b's append
   verification (most likely about 13:24:44 IST, inferred from an access time)
   and the owner's phone note (13:28 IST), about 3 to 4 minutes, it is not known
   whether a pair check, a P2 or a refused R0 or R1 preflight ran. This report
   does not state or assume that none did. The evidence could not resolve it
   (A133 metadata; A134 shell history has no usable timestamps). The owner
   **accepted the interval as unresolved residual uncertainty** under A137 and
   did not rebuild R0b.
2. **A132 exposure and the conversation copy.** Both R0b store hashes were
   pasted into a ChatGPT conversation before the phone note was made. The values
   were not deleted from that conversation and cannot be rotated. The
   conversation copy was one source used in making the anchor; the note was not
   taken from the terminal alone. No conversation copy is an anchor. The anchor
   rests on the owner's off-machine record, not on secrecy; the exposure is not
   evidence of a changed store. The owner accepted it and did not rebuild.
3. **ArcFace dependence.** The ArcFace results, **the secondary RQ6 verdict and
   the phase-10 inputs, rest on that store.**

**Other provenance disclosures.**
4. **A131 (R0a).** The R0a hashes were pasted into this project's Claude Code
   session and, per the owner, into ChatGPT conversations (exposure). The phone
   note was made 15 hours 48 minutes 44 seconds after the attempt started (an
   upper bound), so no owner-controlled off-machine anchor existed in between;
   the owner accepted that timing risk. Procedural deviations, not evidence of
   an altered store.
5. **A136.** The code manifest's hash was inadvertently disclosed in a ChatGPT
   conversation, not kept only in the owner's off-machine note; the owner
   accepted it as an exposure and accepted the manifest as the A119 trust
   anchor. This report states no manifest hash.
6. **A129 reading rules:** fold-level refusals, final status and
   calibration status are reported apart; no fallback or refit. No threshold,
   minimum, epsilon, grid or rule was changed after any output was seen:
   ______ (confirm from the R3 record; otherwise list in section 9).
7. **A121 W-4 (same-user limits).** Tools found through `PATH`, the host
   `.venv` outside the approved-code manifest, possible host bytecode loading,
   and no defence against a malicious process running as the owner were
   accepted as limits (A121).
8. **A121/A122 W-B.** A late daemon-side container create after the step's
   final check stays a documented limitation (A121, A122).
9. **A121 W-6 resolution:** ______ (row). It had to be resolved before R3, or
   the owner's reliance on the fail-closed reproduction gate recorded,
   including whether a gate refusal uses up the single R3 run (A121).
10. ______ Anything else decision rows A138 onward add (fill, or write "none").

**PHASE_09 §11.** Scope is probe-side quality only (F1 and Q fitted on P1,
transferred to P2). The primary pipeline was chosen after the phase-7
validation results were known (on training-only power); the RQ6 statistics
themselves were unseen. ArcFace has almost no
clean-list gap and few failing people, so its verdict was expected not
estimable and its phase-10 conditions not met or not applicable. Validation intervals condition on the frozen models, Q and δ; δ may
be lenient; calibrator-to-model mismatch differs in scale; out-of-fold
calibration uses fold-internal impostors only. F1 is non-convex and not shown
globally optimal; its constants come from synthetic benchmarks; separation
refuses a fit. The float32 path can merge distinct
F1 scores; thinning unbiasedness is conditional on the hash; epsilon is a
predeclared bound. RQ3 did not show the M-primary features beat blur or
detector confidence. Each clean list can flatter its own model, so a verdict
needs both lists. Validation is reused; only the phase-11 test is independent.
SFace is permissive; ArcFace weights are research-only: research results, not
deployment evidence (pretrained models, one company, CPU laptop).

**PHASE_09 §14.7.** A lost second registration that leaves the four RQ3 counts
unchanged is not detected. Re-embedding may not be bit-identical for ArcFace
(R1 refuses rather than fit on different vectors). `crops_sha256` cannot be
re-checked at R1. The phase-7 reproduction gate reads the shared stores, so R3's
compliance needed a further amendment: ______ (the row and how R3 handled it).

**Out-of-band read (PHASE_09 §3).** The phase-7 reference `metrics.json` was
read once on the host outside the logged path; it is not in `access.log`.

**Run-specific limitations:** ______ (list refusals, non-estimable lists,
excluded probes, anything else R3 reported).

## 8. Privacy and reproducibility

**May appear:** aggregates only; counts of people under 10 written "<10"; model
coefficients, standardisation constants, PAV breakpoints and counts; decision
row numbers; attempt IDs already recorded in decision rows.
**Must not appear:** any pid, image id, path or employee id; any per-person or
per-image value; photos, crops or embeddings; any hash of an anchor, store file,
or manifest that a decision row withholds; any value taken from a phone note,
terminal output of an anchor, or `access.log`. Output passes the export gate
(A107 identifier rules): ______ (pass / fail).
**Publication:** the repository is private; aggregates may be committed there
(A83). **Publishing anywhere else needs separate authorisation (governance
B1b, not granted).** Not granted: ______ (record any authorisation and its row).
**Forget:** after any `forget`, RQ6 refuses until features are rerun and
everything is refitted; this report then no longer reproduces.

**How to reproduce** (only by the owner, under the same approvals): the
approved R3 runner and image (row ______); pinned plan, appendix, training
configuration and manifest (section 1); fixed seeds (bootstrap 20261112; folds
from the pseudonymous-ID hash); no network lab container; `src/` read-only;
the same stores and lists. Verified outputs: `metrics.json` and `report.md` file hashes: see the R3
record, row ______ (not copied here). Result
of any re-run: ______.

## 9. Deviations from the frozen plan

None are expected. Any deviation, including a mismatch between R3's printed
verdict and the mechanical reading in section 5, goes here. An empty table means
none occurred.

| Deviation | Decision row | Effect |
|---|---|---|
| | | |
