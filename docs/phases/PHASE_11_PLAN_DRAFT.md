# Phase 11 — Model export and final held-out evaluation: plan draft

## 1. Status

**Draft proposal for the owner's review, 2026-12-15; revised after independent
review, 2026-12-15. Not frozen, not approved, records no decision.** It changes no plan, protocol, threshold, metric,
constant, code, manifest, model file, store or audit log. Every choice is an
open question with options. A line marked *Recommendation (Claude, may be
rejected)* is advice only. The open choices reuse the IDs P11-1 to P11-7 of
[PHASE_10_11_PROPOSAL §2.2](PHASE_10_11_PROPOSAL.md); new ones start at P11-8.

| Dependency | State found in the repository | Needed for |
|---|---|---|
| R3 (single validation run of the RQ6 study) | R3 has not run and no R3 runner is authorised. Before it, each still needs its own owner approval: the pair check (A130), P2, creating `fusion/`, R1 and R2 ([PHASE_09_RQ6 §13.5](PHASE_09_RQ6.md), A137); then the R3 runner, plan amendment, tests and rehearsal, then the run itself | P11-1, phase 10 input |
| Phase 10 decision (fine-tune or "not justified") | Not made; it takes R3's report only ([PHASE_09_RQ6 §8](PHASE_09_RQ6.md), [PHASE_10_11_PROPOSAL §1](PHASE_10_11_PROPOSAL.md)) | scope of Phase 11 (§2) |
| Frozen clean lists, phase-6 status | Unclear: `07_STATUS.md` lists the phase-6 review as pending; `PHASE_07` records real runs (§7 of this draft, P11-10) | P11-5, P11-10 |
| Owner answers to P11-1 to P11-11 | None given | freezing this plan |

## 2. Objective and scope

**Objective** ([development plan §5](../08_DEVELOPMENT_PLAN.md), row 11): "one
CPU model, measured once".

**"One CPU model"** is not defined in any document. It could mean any of these;
the owner chooses under P11-1:

- (a) one fixed detector + recogniser pair as ONNX files, run by
  `onnxruntime` on CPU, with the score formulas applied after it;
- (b) (a) plus the phase-9 components (C1, F1, F1_cal), which are closed-form
  formulas, not networks;
- (c) a single packaged artefact (one file or one versioned folder with one
  manifest) holding (a) or (b).

**Scope depends on Phase 10.**

| Phase 10 outcome | Phase 11 scope |
|---|---|
| "not justified" (expected by [PHASE_09_RQ6 §8](PHASE_09_RQ6.md); an expectation, not a result) | Fix the pipeline; no new weights. Export means freezing a pipeline description. |
| Fine-tuning runs | A new weight file must also be exported, hashed, registered in `models.yaml` (a new owner-approved row) and licence-checked. |

**Out of scope (phase 12 onward):** enrolment, gallery store and the
`enroll`/`verify`/`identify`/`delete` API (phase 12); volunteer tests (13);
dashboard (14); public demo (15). Also out: any retraining, new threshold
tuning on test, and any change to model weights at enrolment (A22).

## 3. Inputs and preconditions

| Input | Source | Note |
|---|---|---|
| Model files and their pinned hashes | `src/bharatface/vision/models.yaml`; A56 (weights in `~/bharatface-models`, read-only) | The pinned hash in `models.yaml` is the only reference; this draft quotes none. |
| Runtime: `onnxruntime` | Licence register (`04_DECISIONS.md`, "ONNX Runtime 1.31.1", MIT); `pyproject.toml` (`onnxruntime>=1.17`); `requirements.lock` (`onnxruntime==1.31.1`). models.yaml does not state the version. | The `onnx` package is not installed. |
| Phase-9 fitted parameters (C1, F1, F1_cal) | R1 output; R2 appendix ([PHASE_09_RQ6 §13.5](PHASE_09_RQ6.md)) | Not available until R1 has run. |
| Phase-10 decision document | phase 10 | Sets the scope in §2. |
| Frozen clean lists (raw and clean) | phase 6 | See P11-10. |
| Test split (identities, protocols P1-P3) | `protocols/build.py` (`check_split` refuses `test`); [development plan §6](../08_DEVELOPMENT_PLAN.md) (split 50/20/30, test opened once in phase 11, logged) | No test protocol list exists yet. |
| Access log | `privacy/access_log.py` (`summary` counts `test_split_reads`) | Must read 0 before the run. Phase 2 recorded 0; the live log was not read for this draft. |
| Approved code manifest and image | A119, A124, A136; `ops/r0/` | Any change under `src/bharatface` or `ops/r0` voids it (see §8). |
| Licences | `docs/04_DECISIONS.md` licence register; models.yaml | See §4. |

Governance limits that apply to every output: aggregates only, no group under
10 identities, no IDs or filenames printed ([06_GOVERNANCE](../06_GOVERNANCE.md)
hard rules 1a, 4), and no decision about any individual (rule 5). Publishing
aggregates is limited separately by B1b, not granted (`06_GOVERNANCE.md`, consent table).

## 4. Export

All models are already ONNX. "Export" therefore means fixing the final
pipeline and, if chosen, producing a derived INT8 file.

### 4.1 Final pipeline (P11-1)

| Option | What it is | For | Against |
|---|---|---|---|
| A. SFace + SCRFD | Primary RQ6 pipeline (A108); has phase-9 fits (C1, F1, F1_cal) | Recogniser is Apache-2.0; detector is non-commercial | SCRFD's licence still limits use (see 4.2) |
| B. SFace + YuNet | Fully permissive pair (A62 lists `sface@yunet`) | MIT + Apache-2.0; usable in a later public demo | Not the RQ6 primary; detector comparison belongs to RQ2 results. RQ6 fits only SCRFD pipelines (A108), so it has no phase-9 fit. |
| C. ArcFace R50 + SCRFD | Phase-10 reference and RQ6 secondary, with its own F1 ([PHASE_09_RQ6 §8](PHASE_09_RQ6.md)); its F1 is the phase-10 reference, not a candidate, unless the owner decides otherwise | Phase-4 val figures exist for it (`08_DEVELOPMENT_PLAN` progress note); no cross-model ranking is claimed here | Both models non-commercial research only; recorded as slower per image than SFace (409 ms vs 19 ms, phase 4, a different measurement from §6) |
| A or C with or without F1 / F1_cal | Phase-9 components as formulas on the score | Only if R3 shows a benefit | Adds parameters that must be frozen and tested for parity |
| B with F1 / F1_cal | Not available: any pipeline without a phase-9 fit would need a new training-only fit, which needs separate approval | n/a | Extra plan, fit and approvals |

*Recommendation (Claude, may be rejected):* decide only after R3 and the
Phase 10 document, from their verdicts, and state the rule in advance. The
choice must not be made from test results. The test split exists to measure
the chosen pipeline once, not to choose.

### 4.2 Licence consequences (P11-2)

| Component | Licence (models.yaml) | Consequence |
|---|---|---|
| ArcFace R50 `w600k_r50.onnx`, SCRFD `det_10g.onnx` | non-commercial research only | Any pipeline containing them is research-only. A later public demo (phase 15) and any commercial use would need a licence or a different pipeline. |
| SFace | Apache-2.0 | no restriction found |
| YuNet | MIT | no restriction found |
| A derived INT8 file | follows its parent | An INT8 copy of a research-only model stays research-only. |

The owner decides whether a research-only pipeline is acceptable as "the
model", and whether the model card must say so on its first page.

### 4.3 FP32 as shipped versus INT8 (P11-3)

| Item | Options | Open point |
|---|---|---|
| Try INT8 at all? | (i) no, ship FP32; (ii) yes, evaluate on val | (i) needs no new dependency or file. A21 allows INT8 only "if accuracy holds on val". |
| Tool | `onnxruntime.quantization` | It needs the `onnx` package: a new dependency, owner approval first, project-local only. |
| Derived weight file | created only with explicit owner approval | The owner's standing rule (Claude does not substitute or modify weights without approval) is not in any project document (see PHASE_10_11_PROPOSAL, P11-3); it is stated here as told. The storage location is open (e.g. a sibling folder of `~/bharatface-models`, read-only like A56) and a new `models.yaml` row would be needed. |
| Method | dynamic or static quantisation; static needs a calibration set | Never test. Calibration and acceptance must not use the same val data. *Recommendation (Claude, may be rejected)*: calibrate on train, accept on val. The source must be named. |

**Acceptance rule (to be fixed in advance, on val only, never on test).**
Blanks for the owner:

- Metric compared: `__________` (for example FNMR at FMR 0.001 on P1, end to end).
- Val lists: `__________`. Interval method: `__________`.
- INT8 "holds" if: `__________` (for example, the interval of the FP32-minus-INT8
  difference lies within ±`____`, or the INT8 point estimate is no worse
  than `____`).
- Latency or size gain that justifies INT8: `__________`.
- If it fails: ship FP32 (an outcome, not a retry with new settings).
  Number of quantisation attempts allowed: `____`.

*Recommendation (Claude, may be rejected):* write the rule before any INT8
file exists, and allow one quantisation configuration, so val is not tuned.

## 5. Parity tests (P11-4)

Source: [development plan §10](../08_DEVELOPMENT_PLAN.md), "Export parity:
ONNX vs original embeddings within tolerance". No tolerance is set anywhere.

| Compare | Original | Exported or quantised | Notes |
|---|---|---|---|
| Embeddings | FP32 `onnxruntime` session | rebuilt session, INT8 session, or packaged artefact | Same preprocessed input, same provider (CPU) and thread setting |
| Final scores | original pipeline scores | packaged pipeline scores (incl. C1/F1/F1_cal if chosen) | Formula parity: closed-form code against an independent reference implementation |
| Detections and crops | FP32 detector | packaged detector | Box and landmark difference, and alignment crop difference |

| Metric | Options |
|---|---|
| Max absolute difference per element | strict; sensitive to a single element |
| Cosine similarity per vector (1 - cos) | scale-free; matches the matching metric |
| Max absolute difference of scores | directly linked to decisions |
| Decision flips at the operating point | tells whether accuracy can change at all |

**Tolerance (owner to set):** embeddings `____`; scores `____`; decision flips
allowed `____`. For FP32 against FP32 a tolerance near rounding error would be
expected; for INT8 a looser one, set from the acceptance rule in §4.3.

**Order:** synthetic inputs first (random tensors, a public-domain image such as
`astronaut_png` in models.yaml, and a synthetic world as in
`ops/r0/make_world.py`). Real crops are not needed for parity and are not
proposed. Test crops must never be used for parity.

## 6. Latency and memory (P11-7)

Options only. The owner fixes the values; they are then written into the plan
before measuring.

| Item | Options |
|---|---|
| Machine | the owner's laptop (the plan's CPU target); a named reference machine; both, reported apart |
| Machine state | idle, mains power, no other BharatFace command running (as the R0 "quiet window") |
| Threads | 1; the physical core count; both. Set `intra_op`, `inter_op` explicitly. |
| Warm-up | `__` runs discarded |
| Repetitions | `__` per stage; report median, p95 and spread |
| Input | one 112x112 aligned crop (recogniser only); one full frame of stated size (end to end); synthetic or public-domain image only, never employee photos |
| Stages timed | detect; align; embed; score (incl. formulas); end to end; process start and model load reported separately |
| Peak memory | peak resident set size of a fresh process (for example from `resource.getrusage` or `/proc/<pid>/status` VmHWM); process-level, since model-load and run peaks differ |
| Reported | per stage and total, FP32 and INT8 side by side if both exist; run date, machine, `onnxruntime` version, thread setting |

Latency and memory use synthetic input, so they need no real data and no
access-log entry. They must not be run on the test split.

## 7. Pre-registration of the single test-split evaluation (P11-5)

Everything below is frozen and hashed once, before the test split is opened.
Blanks are for the owner. Failure rule at the end.

**Amendment rule.** *Recommendation (Claude, may be rejected)*: one freeze, with the
complete checklist. A later change needs the owner's explicit approval, the plan
file re-hashed and the new hash recorded in a decision row, and is never allowed
after the opening.

**Open questions inside P11-5**

| Item | Options | Trade-off |
|---|---|---|
| Protocols | P1 only; P1 + P2; P1-P3 | More protocols mean more reading and more results, but only one opening. The opening cannot be repeated to add one later. |
| Lists | raw only; clean only; both (cf. R3's two clean lists) | See P11-10. |
| Operating points | FMR 0.001 only; also 0.01 and 0.0001; EER as descriptive only | FMR 0.0001 may be unestimable on the test size; the minimum-failure rule of [PHASE_09_RQ6 §7.2](PHASE_09_RQ6.md) may be reused. |
| Threshold source | **Treated as a rule, not an option:** the operating-point threshold comes from val (or train) and is fixed before the opening. This follows from test being opened once and measured once ([development plan §5 row 11 and §6](../08_DEVELOPMENT_PLAN.md); the `protocols/build.py` docstring: "test is opened once, in phase 11, and that access is logged"). No source states it in these words, so the owner confirms it when freezing the plan. A value recomputed on test may appear only as a labelled descriptive extra, never as an operating point. | See P11-9 (which split, val or train, and the FMR). |
| Metrics | FNMR at FMR; FMR check at the fixed threshold; Cllr (if F1_cal is chosen); open-set FNIR for P3; CMC rank-1 | `__________` |
| Intervals | identity bootstrap, 1000 replicates, 95 %, as in `plan_rq6.yaml` (`bootstrap`) or other | The seed is `____`; the draw count is `____`. |
| Reported subsets | cross-quality gap G on the test split | Descriptive only; no decision rule is created by this plan. A per-model comparison on test is not offered: it would invite choosing a model after seeing test results and contradicts "one CPU model, measured once". If the owner wants one, every compared pipeline must be named in advance, labelled descriptive, and never used to change P11-1. |

**Checklist to freeze before opening (all blank until the owner fills it)**

- [ ] Final pipeline (P11-1): `__________`; model file names and their pinned
      hashes in `models.yaml`: confirmed `[ ]`
- [ ] FP32 or INT8 (P11-3): `______`; if INT8, acceptance result on val recorded `[ ]`
- [ ] Phase-9 parameter files used: `______`; hashes recorded in the decision row `[ ]`
- [ ] Parity tolerance (P11-4) and parity test passed `[ ]`
- [ ] Latency/memory plan (P11-7) fixed `[ ]`
- [ ] Test protocol lists (P11-8): which compliant option `______`; builder approved `[ ]`; list hashes recorded as the P11-8 answer requires `[ ]`
- [ ] Lists raw / clean (P11-10): `______`
- [ ] Protocols: `______`; operating points: `______`; threshold rule (P11-9): `______`
- [ ] Metrics: `______`; interval method, replicates, seed: `______`
- [ ] Minimum counts (failures, identities per group; governance rule 4): `______`
- [ ] Exact report contents (below) and its file name: `______`
- [ ] Code manifest approved (A119 route, §8) and image ID: `______`
- [ ] How detection or alignment failures count end to end (a failed probe is a miss, excluded, or reported apart): `______`
- [ ] How test genuine and impostor pairs are built (sampling rule, seed): `______`
- [ ] How the P3 gallery and probes are built (if P3 chosen): `______`
- [ ] How quarantined folders are handled (plan §6: nothing until the owner decides): `______`
- [ ] Access-log line format and which entries count as a test read: `______`
- [ ] Access log shows no test read, by a defined strict check: `______` on `______`. Note: `access_log.summary` skips malformed lines silently (`access_log.py:91-95`) and counts every `split=test` line (`:104`), so `test_split_reads` = 0 alone is not enough. The strict check must also fail on any malformed line and on any line mentioning the test split in another form.
- [ ] Decision row (A-number) recording all of the above: `______`

**Report contents (fixed in advance).** One report file, with: run identity
and date; the frozen plan hash; pipeline, model names and the pinned-hash
references; thresholds and their source; per protocol and list: number of
identities, genuine and impostor pair counts, FNMR at each operating point
with interval, FMR at the fixed threshold with interval, and the minimum-count
status; P3 results if chosen; failures and refusals listed, never silently
dropped; and the plan's descriptive statements as pre-registered. Nothing is
added after seeing the numbers. A secondary analysis, if wanted afterwards,
must be labelled exploratory and cannot reopen the split.

**Failure rule (as for R3, [PHASE_09_RQ6 §13.5](PHASE_09_RQ6.md)).** The split
is opened once. If the run fails part-way:

- there is no retry, no re-run and no change of settings;
- partial outputs and the attempt log are preserved, not deleted or overwritten;
- the failure and its stage are recorded as the result, and the access-log
  entry stays;
- any further use of the test split is a new owner decision, recorded with the
  fact that the split was already opened. This plan does not pre-approve it.

## 8. The opening mechanism (P11-6)

Requirements only; no code is proposed here. The pattern is the R0/R1 runner
([PHASE_09_RQ6 §14.10-§14.12](PHASE_09_RQ6.md), A119, A120, A135).

| # | Requirement | Pattern in |
|---|---|---|
| 1 | Code manifest: every file under `src/bharatface/` and `ops/r0/` (or a successor folder) is listed; its anchor hash is kept outside the repository by the owner. Before approval the owner independently runs `/usr/bin/sha256sum --strict --check` on the manifest | A119, A124, A136, §14.12 |
| 2 | Image check: pinned image ID, `--pull never`, no network, read-only code mount | A119, §14.10 |
| 3 | Mounts limited to the test lists, the test crops, the one pipeline's weights (read-only), phase-9 parameter files and one empty output folder | §14.10 |
| 4 | Write-once attempt folder, created fresh; refuses an existing or partial folder; metadata written last | §14.8 (M4) |
| 5 | Attempt nonce and lines (mounts, start, end or aborted) appended to `access.log` by the append tool, with `split=test` in the entry | §14.10, A112-A113 |
| 6 | Refusal before any read if the log already shows a test read (`test_split_reads` above 0), or an unappended or failed earlier attempt exists | `privacy/access_log.py` |
| 7 | No retry path: a second invocation refuses; no re-read and no re-run of the test data. Append-only recovery of the access-log record (A112, `r0-step.sh` `--resume`) is kept so a crash cannot leave an unlogged opening; it never re-reads test data | §7 above, A112-A113 |
| 8 | Quiet window: no other BharatFace command running | §14.10 |
| 9 | Output limited to aggregates; no IDs, no filenames, no per-person values | governance rule 1a, 4 |
| 10 | A synthetic rehearsal on a synthetic "test split" using the same runner, with its tests, before the real step | §14.10 rehearsal tools |
| 11 | Test lists built as the P11-8 answer requires: inside the single logged run, or in a pre-step the owner declares to be the one opening. No other read of test membership or metadata | `protocols/build.py` |
| 12 | Secure runtime (A135): root-owned `/usr/bin/python3.12 -I -S -B` with the empty bytecode prefix and an empty environment; imports only through `ops/r0/r0_runtime.py`, project source only as the manifest's exact bytes | A135, §14.12 |
| 13 | Anchor values (manifest, any store hash) typed at hidden prompts, never as arguments or environment variables | A135, A119 |

A change to `protocols.check_split` (currently refuses `test`) is likely to be
needed, and it must stay a refusal for every other command. Any new or changed
file in `src/bharatface` or `ops/r0` changes the approved manifest, so every
real step then refuses until a new manifest is approved (precedent: A135,
A136). A new tool in a separate folder avoids touching the manifest folder but
then needs its own manifest; the owner chooses (P11-6).

**Owner approvals needed, in order**

1. Answers to P11-1 to P11-11 (§10).
2. This plan, frozen once with the §7 checklist complete and its hash recorded in a decision row (amendment rule in §7).
3. Adding `onnx` as a project dependency, if INT8 is tried (P11-3).
4. Creating a derived INT8 file and its storage location, if INT8 is tried (P11-3).
5. The test-protocol builder and runner code, their tests and the synthetic rehearsal (P11-6, P11-8).
6. The new code manifest and image ID (A119-style) and the owner's private-notes anchor.
7. A separate approval of the single real run, naming the date.
8. After the run: acceptance of the result as recorded (as A137 did for R0b).

Whether the owner's standing authorisation of 2026-11-28 for "Phase 9-11 work"
(quoted in A135) covers any of steps 5-7 is not stated; see P11-11.

## 9. Model card (contents only, no numbers)

- Name, version, date, the decision row that froze it; link to this plan.
- Pipeline: detector, aligner, recogniser, score formulas and phase-9
  components, each by file name and the reference "the pinned hash in
  `models.yaml`"; FP32 or INT8.
- Intended use (research, private) and out-of-scope use (no decision about an
  individual, no demographic inference; governance rules 5-6).
- Licence terms of every part and the consequence for any later use.
- Training data statement: pretrained models are third-party; phase-9
  components were trained on the train split only; the data is private and not
  described by IDs.
- Evaluation: protocols, lists, operating points, metrics, interval method,
  split used, single logged opening, with the failure rule outcome.
- Latency and memory: machine, threads, stages, method.
- Parity: what was compared and with what tolerance.
- Limitations: one corpus, one site type, quality and ageing effects, detector
  failures, the unresolved R0b interval (A137), research-only licences.
- Known risks and fairness note: no demographic attribute was inferred, so no
  subgroup result exists.
- Privacy and retention: embeddings are biometric data (governance rule 7).
- Reproducibility: code manifest, image ID, seeds, environment versions.
- Change policy: weights never change at enrolment (A22).

Publication of any numbers is limited by B1b (not granted).

## 10. Owner decisions needed

| ID | Decision | Options | Blocks |
|---|---|---|---|
| P11-1 | The "one CPU model": pipeline and whether F1/F1_cal are included | A, B, C of §4.1, with or without phase-9 formulas; single packaged artefact or not | everything after §4 |
| P11-2 | Is a research-only pipeline acceptable as the model; how the licence is displayed | accept; prefer SFace+YuNet; seek a licence | model card, phase 15 demo |
| P11-3 | INT8: try or not; acceptance rule; `onnx` dependency; derived file and its location | no INT8; INT8 on val with a rule in §4.3 | INT8 work, parity of INT8 |
| P11-4 | Parity metric and tolerance | §5 options | parity tests |
| P11-5 | Test evaluation design | §7 table | freezing, runner design |
| P11-6 | Opening mechanism: new tool in the manifest folder or a separate folder; one runner or two; new image or the A124 image | §8 | runner, rehearsal, approvals 5-7 |
| P11-7 | Latency and memory protocol | §6 table | harness |
| P11-8 (new) | Who builds the test P1-P3 lists and when. Rule: any read of test membership or test metadata counts as the opening. | (a) build the lists inside the single logged run; (b) a pre-step the owner explicitly declares to be the one opening, after which no further access is allowed. A separate builder plus a later run is not compliant (two openings). | §7 checklist, §8 item 11 |
| P11-9 (new) | Threshold source for the operating points | Rule: from val (or train), fixed before opening; not recomputed on test. Open: val or train, and the FMR value(s). *Recommendation (Claude, may be rejected)*: val impostors at FMR 0.001 | metrics definition |
| P11-10 (new) | Which lists apply on test: raw, clean, or both; whether the phase-6 exclusions apply to test identities and how they were derived | raw; clean; both | phase-6 status, §7 |
| P11-11 (new) | Scope of the 2026-11-28 standing authorisation for Phase 9-11 work (A135): which Phase 11 steps it covers, and whether the real test run needs its own approval anyway (*Recommendation (Claude, may be rejected)*: yes) | covers drafts and synthetic code only; covers more | §8 approvals |

## 11. Order of work and approvals

| Step | Work | Real data? | Needs |
|---|---|---|---|
| 1 | Pair check, P2, `fusion/` creation, R1, R2 (each approved separately), then R3 and its report | yes (val), already planned | those approvals, then the R3 runner and approvals (not Phase 11) |
| 2 | Phase 10 decision document | no (R3 report only) | R3 |
| 3 | Owner answers P11-1 to P11-11; amends this draft | no | owner |
| 4 | Prepare the §7 checklist; fields needing later steps stay blank. No freeze yet | no | owner |
| 5 | Model-card template (no numbers) | no | P11-1, P11-2 |
| 6 | Latency/memory harness on synthetic input; parity of FP32 sessions on synthetic input | no (synthetic only) | P11-4, P11-7; owner chooses which model files may be loaded |
| 7 | INT8: add `onnx`, create derived file, evaluate on val with the §4.3 rule | yes (val, if the rule uses real data) | P11-3 approvals; a runner in the R0/R1 style for any val read |
| 8 | Test-list builder, runner, tests, synthetic rehearsal | no (synthetic only) | P11-5, P11-6, P11-8 |
| 9 | New code manifest, image check, anchor in the owner's private notes | no | owner, A119 route |
| 10 | The one freeze: §7 checklist complete, plan hashed, decision row written, strict no-test-read check passed | no (reads the access log's counts) | owner |
| 11 | **The single test-split run** | **yes (test)** | separate owner approval naming the date |
| 12 | Verify the append, record the outcome and the acceptance, fill the model card | no | owner |

Steps 1 and 7 use real validation data; step 11 uses the test split; the rest
do not. Effort is not estimated here (the plan's 4 days for phase 11 predates
the runner requirements).

## 12. Risks and limitations

| Risk | Note |
|---|---|
| Phase 11 starts from R3, which has not run and has no authorised runner | Dates cannot be set. |
| The test split can be opened once; a bug in the runner can waste it | Mitigation: synthetic rehearsal, manifest check, refusal rules. The failure rule is stated in §7 and not softened. |
| A derived INT8 file, or any change in `src/bharatface` or `ops/r0`, needs new approvals | Part of the order in §8 and §11. |
| `onnx` is a new dependency | It adds supply-chain surface; keep project-local. |
| Licences may make the best pipeline research-only | P11-2. |
| The measured test result is a single draw | Interval on identities only; no repeat is possible. |
| Phase-10 fine-tuning would add a second weight file and a longer chain | Then §2 scope grows. |
| The R0b interval stays unresolved (A137) | It is carried as residual uncertainty into the model card. |
| Latency depends on the machine and thread count | A value is meaningful only with its machine and settings. |
| Test results are private (B1b not granted) | No number goes in a public file or in a résumé without separate authorisation. |
| Source documents are partly out of date | See the summary notes below. |
| **The test split is unopened as test, but not unprocessed** (added 2026-12-19, pre-completion audit) | Before the split existed, phase 0 embedded 21,001 images and made preliminary measurements across the corpus (`01_DISCOVERY.md` §6–§7). Phase 3 aligned every usable image, and phase 4 embedded the whole research set, which spans every split (`PHASE_03` §6.2, `PHASE_04`; the shared stores hold test-row vectors, `OWNER_DECISION_PACKAGES.md` R3-D3). No step has evaluated, scored or read test identities *as test*, and the access log counts test-split reads (`PHASE_02`: 0). The plan, the pre-registration and the model card must say "never evaluated or read as test", never "never processed" (owner decision G8). |

Source inconsistencies noted, not changed: [PHASE_09_RQ6](PHASE_09_RQ6.md) §12
is a stale status list (see PHASE_10_11_PROPOSAL §3); the phase-6 and
phase-7 status conflicts in `07_STATUS.md`; no document defines "one CPU
model"; A135's "standing authorisation" is quoted but its scope for Phase 11 is
not recorded.
