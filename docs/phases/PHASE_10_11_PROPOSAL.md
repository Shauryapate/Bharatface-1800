# Phases 10 and 11 — readiness review and open owner choices (proposal)

**Status: proposal for the owner's review, 2026-11-30. Nothing here is approved,
frozen or in force, and it records no decision.** It changes no plan, protocol,
threshold, metric, constant, code, manifest, store or audit log. Where a choice
is needed it is listed as an open question; Claude Code has not chosen it.
Sources: [development plan §5 and §7](../08_DEVELOPMENT_PLAN.md),
[Phase 9 §8](PHASE_09_RQ6.md), the model registry
`src/bharatface/vision/models.yaml`, and the code as of commit `3432136`.

## 1. Phase 10 — fine-tuning decision

### 1.1 What is already fixed

- **The rule:** development plan §7, "fixed before any result is seen".
  Fine-tune only if all four conditions hold on val after noise cleaning.
  Otherwise phase 10 records "not justified" with evidence.
- **The model and quantities for conditions 1 and 2:** Phase 9 §8 fixes them.
  - The model is ArcFace R50 + SCRFD with its own F1.
  - The gaps are G_B0 and G_F1 on M, end to end.
  - The gaps apply only when G_B0's 95 % interval lies entirely above 0 and the
    failure minimums hold.
  - Condition 1 holds if G_F1's interval lies entirely above 0 on both clean lists.
  - Condition 2 holds if L = G_F1 − 0.5·G_B0 has a lower 95 % bound above 0 on
    both clean lists.
  - R is reported as descriptive only.
- **Where the numbers come from:** R3's report only. No new real-data read is
  needed for conditions 1 and 2.

### 1.2 Gaps found (need the owner before phase 10, ideally before R3)

| # | Gap | Why it matters |
|---|---|---|
| P10-1 | **Condition 3 has no threshold.** "Enough train identities with ≥ 5 usable photos" does not define "enough", and no document or decision row sets a number. | Plan §7 says the rule is fixed before any result is seen. A number chosen after R3 would not meet that. |
| P10-2 | **Condition 3 has no recorded count.** Phase 2 records punches per identity for the whole research set (median 7), but not the number of *train* identities with ≥ 5 usable photos. The plan says "counted in phase 2", but no such count was found. | Getting the count needs an aggregate-only read of the private catalogue and split, which is a separately approved step. Whether "usable" means after alignment, after noise cleaning, or both is also undefined. |
| P10-3 | **The optional condition-1 target is not set.** Plan §7 allows "a target you set before phase 10", and Phase 9 §8 says "no target is set". | It can only be set before phase 10 starts. Leaving it unset is a valid choice, but it should be recorded as one. |
| P10-4 | **Condition 4's route is undefined in detail.** There is no definition of what a "CPU fine-tuning feasibility test" proves, and B2 (Kaggle) is not authorised. | It is needed only if conditions 1–3 hold. Phase 9 §8 expects condition 1 not to be met, because it expects ArcFace's clean-list gap intervals to include 0. That is an expectation, not a result. |
| P10-5 | **Clean lists depend on phase 6.** §7 says "after noise cleaning", and conditions 1–2 use both clean lists. `07_STATUS` still lists the phase-6 review and its frozen clean lists as pending, though that document may be out of date. The phase-6/7 status conflict is open. | If the clean lists are not frozen, R3 and phase 10 have no valid inputs. |

### 1.3 Work Claude Code can do once R3 has run (no new decision needed)

- A short decision document that takes only the phase-10 section of R3's report,
  applies §7 mechanically, and states "justified" or "not justified" with evidence.
- If the result is "not justified", phase 10 ends there. That would take about
  1–2 hours *(estimate)*.

## 2. Phase 11 — export and the single test-split evaluation

### 2.1 What exists

- **Models:** every model is already ONNX: SCRFD `det_10g.onnx`, YuNet,
  ArcFace `w600k_r50.onnx` and SFace. Each is pinned by SHA-256 in
  `vision/models.yaml` and run with `onnxruntime` 1.31.1. "Export" therefore
  means fixing the final CPU pipeline, not converting a model, unless phase 10
  fine-tunes.
- **The phase-9 parts are formulas, not networks:** C1 is a + b·s; F1 is
  b0 + c·x + exp(η)·s; F1_cal is a PAV map. They can be written out exactly
  and need no ONNX graph.
- **Test-split refusals:** `protocols.check_split` refuses `test`, and the
  commands that read private data call it first (stated in `cli_fusion.py`,
  `cli_quality.py`, `cli_eval.py` and `benchmark.py`; called in
  `quality/features.py`). This review did not trace every call site.
- **Access log:** it counts test-split reads (`privacy/access_log.summary`).
  Phase 2 recorded 0. The current log was not read for this review.
- **What does not exist:**
  - any command that opens the test split once and logs it;
  - an INT8 path: `onnxruntime.quantization` needs the `onnx` package, which is
    not installed and is a new dependency (owner approval);
  - a latency or memory harness;
  - a model card.

### 2.2 Open owner choices (none made here)

| # | Choice | Depends on |
|---|---|---|
| P11-1 | **Which pipeline is the "one CPU model":** SFace + SCRFD (the primary RQ6 pipeline), ArcFace R50 + SCRFD (the phase-10 reference), with or without F1 / F1_cal. | the R3 verdicts and phase 10 |
| P11-2 | **Licence:** ArcFace R50 and SCRFD are "non-commercial research only" (models.yaml). Choosing them limits any later use, including the phase-15 public demo. | P11-1 |
| P11-3 | **INT8:** whether to try it at all; the accuracy tolerance that counts as "accuracy holds"; approval to add `onnx` to the project environment; where a derived weight file may be stored. A21 allows INT8 "only if accuracy holds on val". The owner's standing instruction to Claude sessions not to substitute or modify model weights is not in a project document. Under it, Claude does not create a derived file without explicit approval. | P11-1 |
| P11-4 | **Parity tolerance:** the plan's test list says "ONNX vs original embeddings within tolerance", but no number is set. | P11-1, P11-3 |
| P11-5 | **The single test-split evaluation, pre-registered before opening:** which protocols (P1–P3), metrics, operating points (FMR 0.001?), lists (raw or clean), interval method and seeds; what is reported; and what happens if the run fails part-way. "Opened once" means a failed run cannot be retried, the same as R3. | P11-1, phase 6 |
| P11-6 | **The opening mechanism:** a runner in the style of the R0/R1 steps (code manifest, image check, write-once attempt folder, access-log entry, no retry), with its tests, a synthetic rehearsal and manifest approval, then one approved run. | P11-5 |
| P11-7 | **The latency and memory measurement:** which machine, thread count, warm-up, input size, and whether detection and alignment are included. | P11-1 |

### 2.3 Work Claude Code could do before phase 10 ends (each needs owner approval first)

| Work | Data | Blocked by |
|---|---|---|
| A frozen Phase 11 plan built from §2.2, once the owner has answered it | none | P11-1 to P11-7 |
| A latency and memory harness on synthetic input, with a parity check between `onnxruntime` sessions | synthetic only | P11-7; it runs model files, so the owner approves which ones |
| A test-split opening runner and its synthetic rehearsal | synthetic only | P11-5, P11-6 |
| A model-card template (no numbers) | none | P11-1, P11-2 |

## 3. Documentation inconsistency noticed (not changed)

[Phase 9 §12](PHASE_09_RQ6.md) is a status list, not the frozen plan (the
frozen item is `plan_rq6.yaml`). Parts of it are out of date:
- "no code checks its hash until phase 9.1 adds `studies/plan_rq6.py`" (phase
  9.1 has added it);
- "No training-only or validation step has been run or authorised" (R0a and
  R0b have run, per the A131 and A132 rows).

This review left it unchanged. Correcting it may need no frozen-plan
exception, but the owner decides.
