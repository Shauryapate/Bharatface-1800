# 07 — Status

## Dashboard (2026-12-15)

The single place for current status. Statuses come from committed repository
evidence (decision rows, phase documents, commits). Items marked *(session
record)* come from Claude Code session records and are not otherwise in the
repository. It gives no percentages, and estimates are labelled. The sections
below it are history, kept as written.

**Repository:** branch `main`; the last decision row is A137 (A138 is a draft
awaiting the owner, not in `04_DECISIONS.md`; *session record*). Every entry in
the A136 code manifest matches its file; nothing under `src/bharatface` or
`ops/r0` has changed since A135. The number of commits `main` is ahead of `origin/main` is not
recorded here (it goes stale); obtain it with `git rev-list --count origin/main..HEAD`
at the time of reading. Claude does not push (*session record*).

**Delivery workflow (owner, 2026-12-15):** all remaining work is committed
locally only; there are no intermediate pushes. One final push package is prepared
after the whole project is complete and independently reviewed, and is pushed
only on the owner's explicit authorisation. History is never rewritten.
Pending owner decisions are grouped in
[`OWNER_DECISION_PACKAGES.md`](OWNER_DECISION_PACKAGES.md) (packages A–F).

**Status values:** NOT STARTED · IN PROGRESS · BLOCKED · IMPLEMENTED · TESTED ·
INDEPENDENTLY REVIEWED · OWNER APPROVAL REQUIRED · COMPLETED.

### Phases 1–8 (as their own documents state)

| Phase | Status stated | Conflict |
|---|---|---|
| 1–4 | complete (`PHASE_01`–`PHASE_04`) | phase 2 has three owner decisions pending and phase 3 has D-013 pending (`08_DEVELOPMENT_PLAN.md` progress table); the headers of `PHASE_03` and `PHASE_04` still say they await owner approval for the next phase |
| 5 | optional, NOT STARTED | — |
| 6 | "built and run, waiting for the owner's review" (`PHASE_06` header) | phase 7's code refuses to run until the clean lists are `final`, yet `PHASE_07` records real runs; the owner to confirm (see Pending) |
| 7 | "phase 7 complete", 2026-11-15 (`PHASE_07` header) | the same document's §9 and this file's history still list approvals as pending |
| 8 | "RQ3 complete on the validation split, verdict inconclusive", 2026-11-16 (`PHASE_08` header) | — |

**Note of 2026-12-19:** the history row "Discovery script written and tested on
synthetic data" (Done table below) is not supported: no test of
`discovery/embedding_discovery.py` exists in the repository. The row is left
as written. See `01_DISCOVERY.md` (note of 2026-12-19).

The progress table in `08_DEVELOPMENT_PLAN.md` still shows phases 7 and 8 as
synthetic-only and phases 9–17 as planned; it is out of date and is not edited
here (an approved document).

### Phases 9–11

| Task | Status | Evidence or what it waits for |
|---|---|---|
| 9.0 plan, frozen and amended | COMPLETED | A108, A110; `PHASE_09_RQ6.md` |
| 9.1 code, synthetic data only | COMPLETED | `PHASE_09_RQ6.md` §13–§14 |
| Secure R1/P2 binding and runtime | COMPLETED | A135 (owner accepted in A136) |
| Code manifest after A135 | COMPLETED | A136 |
| R0a and R0b training stores | COMPLETED, with recorded deviations | A131, A132; R0b interval accepted unresolved, A137 |
| Access-log exception for the pair check | OWNER APPROVAL REQUIRED | A138 (draft, not in the repository; the owner's five review corrections not yet received; *session record*) |
| Pair check | OWNER APPROVAL REQUIRED | its own preflight and separate approval (A137); A138 (draft) first |
| P2, `fusion/` creation, R1 | OWNER APPROVAL REQUIRED | each separately, in A130's order (A137) |
| R2 (appendix, projection step) | BLOCKED | the owner's projection-step decision (`PHASE_09` §14.5) |
| R3 runner, amendment, rehearsal, single run | BLOCKED | the owner's R3 decisions R3-D1 to R3-D5 (written out in `OWNER_DECISION_PACKAGES.md` C2; unrelated to `01_DISCOVERY.md`'s D1–D5), W-6 (A121), a plan amendment (`PHASE_09` §13.5) |
| RQ6 report template (no results) | DRAFT, reviewed independently | `PHASE_09_RQ6_REPORT_TEMPLATE.md` (2026-12-15) |
| RQ6 report | NOT STARTED | R3; must disclose the A137 limitations |
| Pair-check tests (mismatch, error paths, no writes, no value leaks) | TESTED | `tests/test_r0_pair.py` (2026-12-15); no change to `ops/r0` |
| Local QA command | TESTED | `make check` / `make check-fast`, `tools/check_docs.py` (2026-12-15) |
| Phase 10 decision | BLOCKED | R3; P10-1 to P10-5 (`PHASE_10_11_PROPOSAL.md`) |
| Phase 11 plan | DRAFT, not frozen; reviewed independently | `PHASE_11_PLAN_DRAFT.md`; P11-1 to P11-11 open |
| Phase 11 export, parity, latency, test opening, model card | NOT STARTED | phase 10 and the frozen phase 11 plan |

### Owner decisions needed

Grouped by dependency in [`OWNER_DECISION_PACKAGES.md`](OWNER_DECISION_PACKAGES.md).
In short: A138 (draft) and access logging for P2 and `--verify` · pair-check, P2, `fusion/` and R1 approvals · R2 projection step · R3
R3-D1 to R3-D5 (W-6 is R3-D1) · P10-1 to P10-5 · P11-1 to P11-11 · phase-6/7 status · the
phase-2 open questions below · whether commit `bd7843b` was the owner's.

### Tests and reviews

| Check | Latest result |
|---|---|
| Full test suite | 1,656 passed, 0 failed, 96 % coverage (2026-11-28, A135). Tests were added on 2026-12-15 (pair-check tests); a full suite run on 2026-12-15 after those additions exited 0 (the pass count is not printed by the project's pytest settings, so no new count is recorded; *session record*) |
| Lint, format, privacy guard, documentation and manifest checks | `make check-fast` (added 2026-12-15) |
| Independent reviews | A135 security review (findings fixed, recorded in A135); Phase 10–11 proposal fact-check and Phase 11 plan review (*session record*) |

### Time (Claude Code sessions; *session record*)

Measured from session clocks unless marked as an estimate; earlier sessions
were not timed, so no cumulative total exists.

| Date | Active | Waiting | Work |
|---|---|---|---|
| 2026-11-28 | 58 min | 10 min | A135 implementation, review, commit |
| 2026-11-30 | about 5 min | — | A136 draft, Phase 10–11 proposal |
| 2026-12-01 | about 15 min (estimate) | — | A136, A137, pair-check reviews, A138 draft |
| 2026-12-15 | 14:16–15:00 IST, about 44 min by the clock, including time waiting on agents (not split) | — | A138 revision, Phase 11 plan, this dashboard, QA tooling, pair-check tests, RQ6 template |
| 2026-12-15 | from 15:05 IST, in progress | — | decision packages, workflow update |

---

**2026-11-18:** phase 9.0 (RQ6) frozen; phase 9.1 code built and tested on synthetic data only. Rows below dated before that are kept as written.

**2026-11-27:** phase 9 real-data work: the R0a and R0b training stores were rebuilt and anchored under A130 (A131, A132; deviations recorded there). Whether a pair check or P2 ran during the unresolved R0b interval is unknown (A132–A134); no successful pair check or P2 on the rebuilt stores is verified. R1, R2 and R3 have not run. `fusion/` was absent when A133 was recorded and must be checked again at any future preflight. Each remaining step needs its own preflight and separate owner approval.

Updated 2026-11-14 (phases 1–4 complete; phase 6 built and run, **waiting for the owner's review**; phase 7 code built and tested on **synthetic data only**, real runs waiting).

## Done

| Item | Evidence |
|---|---|
| Corpus inventory and distributions | `01_DISCOVERY.md` sections 1–2 |
| Machine limits measured (speed, memory, threading) | `01_DISCOVERY.md` section 3 |
| Detector failure on registration crops found and fixed by padding | 25 of 25 tested |
| Licence check of candidate models and datasets | `04_DECISIONS.md` |
| Research plan, architecture, decisions, roadmap, governance | this folder |
| Discovery script written and tested on synthetic data | `discovery/embedding_discovery.py` |
| Embedding extraction (21,001 images) and preliminary measurements | `01_DISCOVERY.md` sections 6–7 |
| Owner answers to Q1–Q10 and new requirements R1–R10 | `08_DEVELOPMENT_PLAN.md` §1 |
| Dataset re-verified (counts only); registration-count error found and corrected | `08_DEVELOPMENT_PLAN.md` §2 |
| Rootless Docker prerequisites inspected (read-only) | `08_DEVELOPMENT_PLAN.md` §3 |
| Owner answers Q-A … Q-G and frontend/deployment requirements F1–F10 | `08_DEVELOPMENT_PLAN.md` §1 |
| Docker usage inspected: MoneyLens uses the system Docker (3 containers running); official rootless add-on checked (dependencies, contents, setup-tool behaviour) without installing | `08_DEVELOPMENT_PLAN.md` §3 |
| Development plan revision 3 — **approved by the owner** | `08_DEVELOPMENT_PLAN.md` |
| Phase 1, non-Docker part: library, backend, frontend source, Docker/Compose files, Makefile, Git hook, CI, privacy guard | `docs/phases/PHASE_01_FOUNDATION.md` |
| Unprivileged apt dry run of route A: 5 new packages, 0 removed, 0 upgraded | `PHASE_01_FOUNDATION.md` §2 |
| Route A completed: rootless add-on installed, rootless daemon running as a user service, default Docker context left on the system engine (MoneyLens unaffected) | `PHASE_01_FOUNDATION.md` §6.1 |
| Engine pairing verified: container runs, cgroup memory limit exact (256 MiB), over-limit allocation OOM-killed (137), `--network=none` unreachable | `PHASE_01_FOUNDATION.md` §6.2 |
| All images built; **52 Python tests + 24 frontend tests pass inside Docker**, 95% coverage, privacy guard 0 findings, both frontend builds succeed | `PHASE_01_FOUNDATION.md` §6.3 |
| Docker-vs-native CPU benchmark: **1–3% overhead**, within run-to-run noise → all private work runs in Docker | `PHASE_01_FOUNDATION.md` §6.4 |
| All eight services started and answered; `lab` confirms the dataset is mounted **read-only** and the private folder is `0o700` (7/7 doctor checks) | `PHASE_01_FOUNDATION.md` §6.4.2 |
| Two defects found and fixed during verification: `web`/`web-demo` could not start (read-only bind vs. `node_modules` mountpoint); 4 files failed Prettier | `PHASE_01_FOUNDATION.md` §7 |
| **Phase 1 complete**, phase document written | `docs/phases/PHASE_01_FOUNDATION.md` |
| Phase 2 data layer: adapters (both registration layouts), folder status with owner overrides, HMAC pseudonymisation, size-staged duplicate detection, Parquet catalogue, 13 integrity checks, split, research set, QA-label loader, uncertain-folder inspection, access log, export gate, `forget` | `docs/phases/PHASE_02_DATA_LAYER.md` §4 |
| Real catalogue: 52,881 images, 52,865 usable, **1,797 people in 1,800 folders**, 16 duplicates, 0 parse failures; integrity 0 problems / 4 notes | `PHASE_02_DATA_LAYER.md` §6.2 |
| Split frozen: train 900 · val 357 · test 540; research set 21,791 images; QA labels 108/108 identities matched | `PHASE_02_DATA_LAYER.md` §6.4–6.6 |
| Uncertain folders inspected by hash: duplicate batch byte-identical both ways; unexplained folder = copies + **18 unique PNGs** | `PHASE_02_DATA_LAYER.md` §6.3 |
| Commit guard's real-ID check activated; it found a real employee id in 3 uncommitted files, now removed | `PHASE_02_DATA_LAYER.md` §7 |
| 7 defects found on real data and fixed with regression tests; 206 Python + 26 frontend tests pass, 94 % coverage | `PHASE_02_DATA_LAYER.md` §6–7 |
| `DATA_DECISION_LOG.md` created (D-001 … D-012) | `docs/DATA_DECISION_LOG.md` |
| **Phase 2 complete** | `docs/phases/PHASE_02_DATA_LAYER.md` |
| Phase 3 code: model registry with pinned hashes, SCRFD (NumPy decoding) and YuNet, padded retry, Umeyama alignment, resumable spawned-worker job, crop store, integrity check, CLI | `docs/phases/PHASE_03_FACE_ALIGNMENT.md` §4 |
| Weights installed and verified: SCRFD-10G imported locally (no download), YuNet and the public-domain test photo checked against hashes published by their sources | `PHASE_03_FACE_ALIGNMENT.md` §4.1 |
| **All 52,865 usable images aligned once**: 3a 21,791 + 3b 31,074, ≈ 2 h 20 min (plan estimate ~25 h), 0 errors, ≤ 385 MB per worker; resume exercised on real data | `PHASE_03_FACE_ALIGNMENT.md` §6.2 |
| Faces found: punches 51,070 / 51,071; registrations 1,768 / 1,794 (95.5 % only thanks to padding) | `PHASE_03_FACE_ALIGNMENT.md` §6.3 |
| `align check` 0 problems; 74,616 crops, all owner-only | `PHASE_03_FACE_ALIGNMENT.md` §6.6 |
| 7 defects fixed, incl. `.gitignore` hiding 17 source files (the phase-2 data layer) and a CLI error path that bypassed redaction; 291 Python (85 new) + 26 frontend tests pass, 93 % coverage | `PHASE_03_FACE_ALIGNMENT.md` §6.1, §7 |
| `DATA_DECISION_LOG.md` D-013 (26 people without a detectable registration face), D-014 (unusual alignments kept and flagged) | `docs/DATA_DECISION_LOG.md` |
| **Phase 3 complete** | `docs/phases/PHASE_03_FACE_ALIGNMENT.md` |
| Owner decisions 2026-11-12: SFace download approved; EdgeFace deferred | `PHASE_04_EMBEDDINGS_BENCHMARK.md` §1 |
| ArcFace R50 imported and SFace downloaded, both hash-verified; embedding store, resumable embedding job, frozen P1–P3 protocols (test refused in code), metrics library, identity bootstrap with paired comparisons, benchmark, CLI, `forget` for embeddings and protocols | `PHASE_04_EMBEDDINGS_BENCHMARK.md` §4 |
| Research set embedded by 3 pipelines (ArcFace/SCRFD 55 min; SFace 3 min each); val protocols frozen (357 identities) | `PHASE_04_EMBEDDINGS_BENCHMARK.md` §6.3–6.4 |
| **Benchmark on val**: ArcFace/SCRFD P1 end-to-end FNMR 3.13 % at FMR 0.001 (1.97–4.53), EER 2.03 %, rank-1 97.2 % — matches phase 0's independent measurement; SFace costs 4.6 points at FMR 0.001 on P1; YuNet crops hurt SFace by 4.5 points | `PHASE_04_EMBEDDINGS_BENCHMARK.md` §6.5–6.9 |
| 6 defects fixed (incl. YuNet pipeline dropping YuNet-only faces; bootstrap 4.8× faster); 358 Python (67 new) + 26 frontend tests pass, 94 % coverage | `PHASE_04_EMBEDDINGS_BENCHMARK.md` §6.1, §7 |
| **Phase 4 complete** | `docs/phases/PHASE_04_EMBEDDINGS_BENCHMARK.md` |
| Owner decisions 2026-11-12: aggregates may stay in the private repo (checklist amended, A83); review shows blinded person labels (Person / Person A / Person B) + crops only (A82; prefix removed by A107) | `PHASE_06_NOISE_AUDIT_REVIEW.md` §1 |
| Noise audit, QA recall, blinded review queue, exclusion list with owner overrides, raw/clean protocol lists, secure local review app (scrypt login, HttpOnly cookie, CSRF header, throttle; API read-only, internal network, no port), synthetic sandbox | `PHASE_06_NOISE_AUDIT_REVIEW.md` §4 |
| Audit on train + val: 231 of 1,246 judged identities flagged; 2.7 % of punches outside their main cluster; QA identity-problem recall 12/16 (50–90 %) vs 17 % base rate | `PHASE_06_NOISE_AUDIT_REVIEW.md` §6.2–6.3 |
| Provisional clean lists: ArcFace P1 end-to-end FNMR 3.13 % → 0.33 % (upper bound: same model built the list); independent SFace 7.76 % → 4.21 % | `PHASE_06_NOISE_AUDIT_REVIEW.md` §6.6 |
| FastAPI OpenTelemetry auto-configuration found and pinned off; 407 Python + 35 frontend tests pass | `PHASE_06_NOISE_AUDIT_REVIEW.md` §6.1, §7 |
| Owner decisions 2026-11-14: phase 7 = RQ1, RQ2, RQ4 (RQ7 skipped); SFace clean-list sensitivity added; synthetic data only until phase 6 is approved | `PHASE_07_CORE_STUDIES.md` §1 |
| Phase 7 code: frozen analysis plan (hash in code), phase-6 gate, RQ1, RQ2, P4 builder, RQ4 (fixed-effects slope, bins, rolling template), SFace-built clean list, CLI `study …` | `PHASE_07_CORE_STUDIES.md` §4 |
| Synthetic evidence: every study finds planted effects and rejects absent ones; 441 Python (34 new) tests pass natively, 427 + 14 skipped in Docker, 95 % coverage; privacy guard 0 findings (denylist active); **no file in the private folder changed** | `PHASE_07_CORE_STUDIES.md` §6 |
| Phase 9.0 (RQ6) plan frozen 2026-11-18 (A108): SFace + SCRFD primary, ArcFace secondary and phase-10 reference; amended and re-frozen 2026-11-19 at `b42dc7c6…` (A110, embeddings input only) | `PHASE_09_RQ6.md`, `plan_rq6.yaml` |
| Phase 9.1 (RQ6) code built and tested on **synthetic data only**: `fusion/` package, calibration metrics, `fusion embed` (R0), `fusion fit` (R1), `study rq6`; training-only inputs and store checks added 2026-11-19 (A110); no real-data step had run then; R0a and R0b have since run (A131, A132), R1–R3 have not (each needs owner approval) | `PHASE_09_RQ6.md` §13, §14 |
| R1 container lifecycle changed to create, then start (W-B, 2026-11-22; A122 drafted for the owner's approval): run label, removal of this run's own never-started container by ID (never `-f`), bounded late-create watch; synthetic Docker rehearsal passed for every case it could exercise, four cases unverified (listed); full suite 1,529 passed; no real R1 step had run at the time of this verification | `PHASE_09_RQ6.md` §14.11, `04_DECISIONS.md` A122 |
| Secure R1/P2 binding (A135, 2026-11-28, synthetic data only): standard-library binding check under the root-owned interpreter with no bytecode, site code or third-party module; verified source imports; hashes only at hidden terminal prompts and through a pipe; P2 mode with no container operation; stray bytecode refused by the manifest check; independent review's seven findings fixed; no real-data step run | `PHASE_09_RQ6.md` §14.12, `04_DECISIONS.md` A135, `tests/test_r1_secure.py` |

## In progress

| Item | Note |
|---|---|
| — | — |

## Pending

| Item | Waiting for |
|---|---|
| **Owner's review of 50 items** (phase 6) | the owner: `make lab CMD="review set-password"`, `make app`, http://127.0.0.1:5173/#/review (`PHASE_06` §10) |
| Phase 6 completion: precision, final exclusion list, frozen clean lists | the review |
| Phase 7 status: UNKNOWN from the documents | `PHASE_07` §12 and §6.4–6.6 record real validation runs (RQ1, RQ2, RQ4, 2026-11-14/15) and phase 7 complete, while §9 of the same document still lists the phase-6 review and the phase-7 real-run approval as pending, and no repository record of phase-6 completion was found; the owner to confirm which is current. W-6 open: no repository record shows that the RQ1 reference run `study-rq1-val-2026-11-15T04-49-12` used no `--bootstrap` or `--seed` override; to be resolved, or the owner's fallback decision recorded, before R3 (A121) |
| Phase 9 R1 path (A135 accepted and the manifest re-approved in A136; the R0b interval accepted unresolved in A137): the A138 access-log exception, then the pair check, P2 (`r1-step.sh real bind`, hidden prompts), `fusion/` creation, R1 | each needs its own preflight and separate owner approval; no step may rely on a claim that nothing ran in the R0b interval (A132, A137) |
| Phases 10–11 open choices: condition-3 threshold and count, optional condition-1 target, final pipeline, INT8, parity tolerance, pre-registration and runner for the single test-split opening (`PHASE_10_11_PROPOSAL.md`, a proposal; nothing in it is in force) | the owner; P10-1 to P10-3 are best settled before R3 is run |
| `sudo loginctl enable-linger $USER` (optional, plan §3 step 7) | only needed if the rootless daemon must run without a login session; not required so far |

## Blocked

| ID | Item | Needs |
|---|---|---|
| B1b | Publishing aggregate results | separate authorisation |
| B2 | Cloud GPU (Kaggle) training | explicit company authorisation for external processing |

## Open questions for the owner

1. Final status of `employee_images_batch_5` — evidence: every file
   byte-identical to `images_batch_5` (recommend: keep excluded).
2. Final status of `segregation_face_images (2)` — evidence: all JPEGs are
   copies; **18 PNGs exist nowhere else and need the owner to look at them**.
3. Confirm the automatic decisions in `DATA_DECISION_LOG.md`.
4. Optional: tighten `~/bharatface-private/discovery` (created in phase 0,
   currently group-readable inside the `700` root).
5. D-013: what to do about the 26 people with no detectable registration face
   (decide after phase 4; YuNet finds 13 of them).
6. Confirm D-014 (unusual alignments kept and flagged for the phase-6 review).
7. `frontend/.env.demo` / `.env.private` are excluded in your local Git
   settings; a fresh clone needs them (no secrets in them).

Details: `PHASE_02_DATA_LAYER.md` §9, `PHASE_03_FACE_ALIGNMENT.md` §9.

## Open technical items

- OFIQ bundled-model terms, DigiFace-1M full licence text. EdgeFace deferred by the owner (2026-11-12).
- Public-data check is optional; any dataset needs a licence review and owner approval before download.
- Recognition speed measured (phase 4): ArcFace R50 409 ms, SFace 19 ms per image on one thread.
- Phase-4 numbers use raw lists; no accuracy claim before the phase-6 noise audit.
- Alignment time measured (phase 3): 63 min + 74 min at 3 workers; the ~10 h / ~15 h estimates are superseded.
- SCRFD is licensed for non-commercial research only; production needs another detector or a licence (YuNet, MIT, agrees on 99.4–99.9 %).
- Study order changed: RQ5 (noise audit) runs before RQ1–RQ4, as the roadmap already has it in P4.
- PunchGuard-AI shares the registration-folder error and is broken by the 2026-11-11 folder renames; fixed later as a separate task (Q-G).
- Status of `employee_images_batch_5` and `segregation_face_images (2)`: inspection done (phase 2); owner decision pending.
- Near-duplicate photos (re-encoded copies) are not detected by byte hashing; phase 6.
