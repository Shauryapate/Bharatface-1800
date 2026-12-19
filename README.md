# BharatFace-1800

A private **face recognition research and evaluation lab**, built on a real
attendance corpus: 1,797 people in 1,800 identity folders, 51,084 punch photos, 1,797
registration photos and about 11 months of timestamps. Everything runs locally on a
laptop CPU with free, open-source tools.

**Current status is kept in one place: the dashboard at the top of [docs/07_STATUS.md](docs/07_STATUS.md). Read it rather than any status line elsewhere (updated 2026-12-19: this line used to stop at phase 7).** The repository holds phase documents for phases 1-4 and 6-9 and drafts for phases 10-11; the pending owner decisions are grouped in [docs/OWNER_DECISION_PACKAGES.md](docs/OWNER_DECISION_PACKAGES.md).
**Private project: internal research only, no licence granted, not for publication.**
See [docs/07_STATUS.md](docs/07_STATUS.md) and the phase reports in
[docs/phases/](docs/phases/).

## What this project is

Not another "face recognition app". The corpus has three properties public
face datasets rarely have together, and the project is built around them:

1. **Cross-quality pairs.** A 160×160 tightly cropped registration photo and
   480×640 real-world punch selfies of the same person.
2. **Time.** The same person photographed repeatedly over 8.5 months.
3. **Real label noise with human QA labels.** Folders contain some
   wrong-person photos and duplicate enrolments, and 117 QA rows (covering 108
   identities) carry reviewer comments, so cleaning can be measured, not assumed.

The project benchmarks pretrained models, cleans label noise, measures
where recognition breaks under those conditions with proper statistics,
trains small CPU models on frozen embeddings, fine-tunes only if a
pre-stated rule justifies it, exports one model for CPU inference, supports
enrolment without retraining, tests generalisation on consenting adult
volunteers, and presents everything in a FastAPI + HTML/CSS/JavaScript
dashboard. No face leaves the machine. A separate public demo, if approved,
runs on synthetic data only.

## What this project is not

- Not a public dataset or public project. Employee photos, embeddings, IDs
  and results are never published, uploaded or committed. Aggregate results
  are not published without separate authorisation.
- Not a product. The attendance-audit application is the separate
  `PunchGuard-AI` project.
- Not a claim about demographic fairness. The corpus has no such labels.

## Documents

| File | Contents |
|---|---|
| [01_DISCOVERY.md](docs/01_DISCOVERY.md) | What was measured on the data and the machine; feasibility |
| [02_RESEARCH_PLAN.md](docs/02_RESEARCH_PLAN.md) | Research questions, protocols, metrics, validity threats |
| [03_ARCHITECTURE.md](docs/03_ARCHITECTURE.md) | Modules, data stores, interfaces, privacy controls |
| [04_DECISIONS.md](docs/04_DECISIONS.md) | Decision log and licence register |
| [05_ROADMAP.md](docs/05_ROADMAP.md) | Superseded by 08; kept for history |
| [06_GOVERNANCE.md](docs/06_GOVERNANCE.md) | DPDP, permission, access, retention, publication rules |
| [07_STATUS.md](docs/07_STATUS.md) | Status dashboard (top), then done / pending / blocked history |
| [OWNER_DECISION_PACKAGES.md](docs/OWNER_DECISION_PACKAGES.md) | Pending owner decisions grouped by dependency (packages A-F) |
| [08_DEVELOPMENT_PLAN.md](docs/08_DEVELOPMENT_PLAN.md) | **Current plan (rev. 3):** phases, Docker route, frontend/backend/demo architecture, testing, documentation, approval checklist |
| [phases/PHASE_01_FOUNDATION.md](docs/phases/PHASE_01_FOUNDATION.md) | Phase 1: environment, library, backend, frontend, containers, privacy guard — full code walkthrough and measurements |
| [phases/PHASE_02_DATA_LAYER.md](docs/phases/PHASE_02_DATA_LAYER.md) | Phase 2: catalogue, pseudonymisation, split, research set, QA labels, integrity, privacy controls — code walkthrough and real-data results |
| [phases/PHASE_03_FACE_ALIGNMENT.md](docs/phases/PHASE_03_FACE_ALIGNMENT.md) | Phase 3: model registry, SCRFD/YuNet detection, padded retry, 112×112 alignment, resumable job, crop store — code walkthrough and full-corpus results |
| [phases/PHASE_04_EMBEDDINGS_BENCHMARK.md](docs/phases/PHASE_04_EMBEDDINGS_BENCHMARK.md) | Phase 4: recognition models, embedding store, frozen protocols P1–P3, metrics, identity bootstrap, validation benchmark — code walkthrough and results |
| [phases/PHASE_06_NOISE_AUDIT_REVIEW.md](docs/phases/PHASE_06_NOISE_AUDIT_REVIEW.md) | Phase 6: noise audit, QA recall, blinded review queue, clean lists, secure local review app — code walkthrough, results and how to do the review |
| [phases/PHASE_07_CORE_STUDIES.md](docs/phases/PHASE_07_CORE_STUDIES.md) | Phase 7: frozen analysis plan, RQ1 cross-quality gap, RQ2 models/licence/detector/cost, RQ4 ageing and rolling template, SFace clean-list sensitivity — code walkthrough and synthetic test evidence |
| [phases/PHASE_08_QUALITY_STUDY.md](docs/phases/PHASE_08_QUALITY_STUDY.md) | Phase 8: quality study (RQ3) |
| [phases/PHASE_09_RQ6.md](docs/phases/PHASE_09_RQ6.md) | Phase 9: RQ6 fusion and calibration, frozen plan, R0 and R1 runbooks |
| [phases/PHASE_09_RQ6_REPORT_TEMPLATE.md](docs/phases/PHASE_09_RQ6_REPORT_TEMPLATE.md) | Phase 9: RQ6 report template (no results) |
| [phases/PHASE_10_11_PROPOSAL.md](docs/phases/PHASE_10_11_PROPOSAL.md) | Phases 10-11: proposal (nothing in it is in force) |
| [phases/PHASE_11_PLAN_DRAFT.md](docs/phases/PHASE_11_PLAN_DRAFT.md) | Phase 11: plan draft for owner review, not frozen |
| [PROJECT_REVIEW_2026-11-19.md](docs/PROJECT_REVIEW_2026-11-19.md) | Project review of 2026-11-19 |
| [DATA_DECISION_LOG.md](docs/DATA_DECISION_LOG.md) | Every data inclusion/exclusion decision with its evidence |

## Quick start

```bash
make venv                       # native virtualenv (editor support, quick checks)
git config core.hooksPath .githooks   # enable the privacy pre-commit hook
make docker-check               # confirm the rootless engine is in use
make build && make test         # build images, run Python + frontend suites
make app                        # private app: UI + /api on 127.0.0.1:5173 (login, review)
make models && make test-vision # install + verify detector weights, real-weight tests
make lab CMD="align status"     # private-data commands run in the no-network lab container
make lab CMD="benchmark run"    # pretrained benchmark on the validation split
make check-fast                 # lint, format, privacy guard, documentation check (native)
make check                      # check-fast, then the whole pytest suite (native)
make help                       # every target
```

Everything runs through a **rootless** Docker context selected inside the
Makefile, so other projects on this machine keep using the system engine.
Jobs that touch private data run with no network at all.

## Success criteria for the whole project

1. Every reported number is reproducible from a config file and a fixed split.
2. Every number carries a confidence interval computed by resampling people,
   not image pairs.
3. No exported file contains an image, an embedding or a real employee ID.
4. At least one learned component is evaluated once on held-out identities,
   and the report states whether it helped.
5. Enrolling a new person needs no retraining, proven by test.
6. Everything runs on this laptop's CPU; any cloud use is separately
   authorised.

See [08_DEVELOPMENT_PLAN.md](docs/08_DEVELOPMENT_PLAN.md) for phases.
