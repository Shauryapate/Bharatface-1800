# 08 — Development plan (revision 3, approved)

Revised 2026-11-11 with the owner's answers to Q-A … Q-G and the frontend and
deployment requirements. Approved by the owner on 2026-11-11.

## Progress

| Phase | Status | Report |
|---|---|---|
| 0 Planning | done | this file |
| 1 Environment & foundation | **done** | `phases/PHASE_01_FOUNDATION.md` |
| 2 Data layer | **done** (3 owner decisions pending, none blocking) | `phases/PHASE_02_DATA_LAYER.md` |
| 3 Face alignment | **done** (D-013 pending, not blocking) | `phases/PHASE_03_FACE_ALIGNMENT.md` |
| 4 Embeddings, metrics & pretrained benchmark | **done** (EdgeFace deferred by owner) | `phases/PHASE_04_EMBEDDINGS_BENCHMARK.md` |
| 5 Public-data sanity check | optional — needs licence review and download approval | — |
| 6 Noise audit & secure review interface | **built and run; waiting for the owner's review** | `phases/PHASE_06_NOISE_AUDIT_REVIEW.md` |
| 7 Core studies | **code built and tested on synthetic data only** (RQ1, RQ2, RQ4 + SFace clean-list sensitivity; RQ7 skipped by the owner). Real runs wait for phase 6 and the owner's approval | `phases/PHASE_07_CORE_STUDIES.md` |
| 8 Quality study (RQ3) | **plan frozen (precision appendix pending); code built and tested on synthetic data only.** No real-data step has run; each needs the owner's approval | `phases/PHASE_08_QUALITY_STUDY.md` |
| 9 – 17 | planned | — |

Measured numbers that supersede estimates below: research set **21,791**
images (estimate ~21,800); **1,797** identities (1,800 folders); split
900 / 357 / 540. Alignment: **52,865** images in ≈ 2 h 20 min at 3 workers
(estimate ~25 h); 1,768 of 1,794 registrations and 51,070 of 51,071 punches
yield a face.
Recognition (phase 4, val, raw lists): ArcFace/SCRFD P1 end-to-end FNMR 3.13 %
at FMR 0.001, rank-1 97.2 %; ArcFace 409 ms and SFace 19 ms per image.

Revisions 1 and 2 (same day) are superseded. `05_ROADMAP.md` is kept for
history only.

---

## 1. Owner decisions

### Round 1 (Q1–Q10)

| # | Decision |
|---|---|
| Q1 | Permission for **internal research only**. Photos, embeddings, IDs and identifiable results stay private. No publication of aggregate results without separate authorisation. No upload to Kaggle or any cloud without explicit company authorisation for external processing. |
| Q2 | **4 GB RAM, 3 workers** to start; measure before raising. |
| Q3 | **Rootless Docker**; inspect first; no privileged command or permission change without asking. |
| Q5 | Owner reviews about 50 flagged identities in a **secure local-only interface**. Claude Code never opens employee photos or sees employee IDs. |
| Q6 | Public-data check optional; licence verified first; nothing downloaded without asking. |
| Q7 | GitHub Actions for lint and synthetic tests; no automatic push. |
| Q8 | **No public licence.** Private project. |
| Q9 | Local LLM optional, after research, training, evaluation and dashboard. |
| Q10 | Dataset at `~/Downloads/payroll punch images segregation` (verified). |

### Round 2 (Q-A … Q-G)

| # | Decision |
|---|---|
| Q-A | **Align all 52,881 eligible images.** Run experiments and training on the **~21.8k research set** first; process the remaining images in later stages. |
| Q-B | **FastAPI (Python) backend + separate HTML/CSS/JavaScript frontend.** No Streamlit. Modern, responsive, portfolio quality, easy to redesign and explain. |
| Q-C | **Docker's official package source, rootless**, only if it does not break existing projects. Inspect first; ask before any `sudo` or system change. |
| Q-D | Delete and permanently exclude **nothing**. The duplicate batch is a **suspected duplicate**; the unexplained folder is inspected separately. Both stay untouched until verified. **Every decision logged.** |
| Q-E | Volunteers: **adults only**, voluntary consent, flexible number. Small samples are reported as individual examples, not accuracy rates. |
| Q-F | Split **50% train / 20% val / 30% test by identity**. Test untouched until the planned evaluation phase. |
| Q-G | PunchGuard-AI is fixed later as a **separate task**, never mixed with BharatFace-1800. |

### Frontend and deployment requirements (F1–F10)

| # | Requirement |
|---|---|
| F1 | Backend: FastAPI + Python. |
| F2 | Frontend: HTML, CSS, JavaScript; professional, modern, responsive, polished. |
| F3 | Frontend and backend separated so the UI can be redesigned independently. |
| F4 | Free hosting (Render, Vercel) only where technically and privacy appropriate. |
| F5 | Employee images, embeddings, IDs and private research data **never** deployed. |
| F6 | Public demo frontend separated from private local research functions. |
| F7 | Online deployment uses only synthetic or approved non-sensitive demo data. |
| F8 | Deployment architecture, environment variables, build commands and steps documented. |
| F9 | No paid hosting, APIs or services. |
| F10 | **Nothing deployed or published without the owner's explicit approval.** |

### Standing requirements carried over

Kaggle only after external-processing authorisation (₹0 target) · benchmark
pretrained first, fine-tune only when justified · CPU export for Ubuntu ·
enrolment without retraining · consent-based personal/family test ·
professional local dashboard · private completion and archival · one
detailed phase document per phase · Git commands only, owner pushes.

---

## 2. Dataset status (counts only)

| Item | Value |
|---|---|
| Unique identities | 1,800 (13 batches) |
| Punch photos | 51,084 |
| Registration photos | 1,797 (`registration/` 1,000; `registered_image/` 797) |
| Identities without a registration photo | 3 |
| Unique eligible images | **52,881** |
| Suspected duplicate batch | `employee_images_batch_5`: 2,340 files, all byte-identical to `images_batch_5` |
| Unexplained folder | `segregation_face_images (2)`: 2 subfolders, 371 JPEG + 18 PNG |
| Review sheets | 14 `.xlsx` under `segregation_face_images/` |

### Handling of uncertain folders (Q-D)

Neither folder is deleted, moved, renamed or edited; the raw dataset is
always read-only. Phase 2 gives each source folder a **status** in the
catalogue:

| Status | Meaning | Used in research? |
|---|---|---|
| `active` | verified identity data | yes |
| `suspected_duplicate` | content matches an active folder | no, until the owner decides |
| `under_inspection` | contents or relevance unknown | no, until the owner decides |
| `reference` | review sheets and review pools | labels only |

Phase 2 inspects both uncertain folders using **counts, sizes, name
patterns and content hashes only**: overlap with the main corpus,
image-size distribution, whether filenames follow the punch/registration
patterns. A short report goes to the owner; the owner decides the final
status. Every decision is appended to `docs/DATA_DECISION_LOG.md` (created
in phase 2) with date, evidence counts, decision and decider. That log
contains no employee IDs or filenames.

---

## 3. Docker: inspection results and proposed route

### What the inspection found (read-only, 2026-11-11)

| Finding | Detail |
|---|---|
| Existing Docker | Ubuntu `docker.io` 29.1.3, `containerd` 2.2.1, `runc` 1.3.4, `docker-compose-v2` 2.40.3. Daemon enabled and running. |
| **Another project uses it** | `Desktop/BSR MoneyLens/moneylens` has a `Dockerfile` and two compose files; the Docker log shows activity on 2026-11-10; **3 containers are running now**. |
| Your account | already a member of the `docker` group (takes effect in new login sessions). That group is equivalent to root on this machine; this plan does not change it. |
| Docker's official packages | `docker-ce` **conflicts with** `docker.io`: installing it would replace the engine MoneyLens runs on. |
| Official rootless add-on | `docker-ce-rootless-extras` 29.9.3 depends only on `dbus-user-session` (installed) and `libc6`. It does **not** need `docker-ce`. It installs only `/usr/bin/rootlesskit`, `dockerd-rootless.sh` and `dockerd-rootless-setuptool.sh`, and runs the existing `/usr/bin/dockerd`. |
| AppArmor | Ubuntu already has a profile allowing user namespaces for exactly `/usr/bin/rootlesskit`. |
| Still missing | `newuidmap`/`newgidmap` (package `uidmap`) and a user-mode network helper (`slirp4netns` or `passt`). |
| Setup tool behaviour | It **aborts if the system Docker socket is writable** (true for `docker` group members) unless run with `--force`. When it finishes, it **switches your default `docker` context to the rootless daemon**, which would make MoneyLens's `docker compose` talk to the wrong daemon. |

### Proposed route A: rootless Docker side by side (recommended)

Take only the rootless add-on from Docker's official source. MoneyLens's
engine is not touched.

| Step | Who | Command (final wording confirmed with you at the start of phase 1) | Privileged |
|---|---|---|---|
| 1 | you | add Docker's official apt key and repository (`download.docker.com`, `noble stable`) | yes |
| 2 | you | **dry run**: `sudo apt-get install -s uidmap slirp4netns docker-ce-rootless-extras`, confirming **0 packages removed** | yes |
| 3 | you | the same install without `-s` | yes |
| 4 | me or you | `dockerd-rootless-setuptool.sh install --force` (`--force` only bypasses the "system Docker is running" guard) | no |
| 5 | me or you | `docker context use default`, so MoneyLens keeps using the system Docker | no |
| 6 | me | BharatFace uses `DOCKER_CONTEXT=rootless` inside its Makefile only | no |
| 7 | optional, you | `sudo loginctl enable-linger $USER`, only if the rootless daemon must start without a login | yes |

**Known risk.** The rootless scripts come from Docker 29.9.3 and the engine
from Ubuntu's 29.1.3. Docker does not test that pairing. Phase 1 verifies it
with a test container, a memory-limit test and a network-off test. If it
fails, I stop and offer route B.

**Route B, fallback, only with your approval:** replace `docker.io` with the
full `docker-ce` stack. MoneyLens's containers would stop during the
switch. Images and volumes in `/var/lib/docker` normally survive, but this
would be checked and backed up first.

**Rollback for route A:** `dockerd-rootless-setuptool.sh uninstall`, then
`sudo apt-get remove docker-ce-rootless-extras uidmap slirp4netns`, then
remove the apt source. The system Docker is unaffected throughout.

Resource note: MoneyLens's containers share this laptop's CPU and memory.
The 4 GB / 3-worker budget applies to BharatFace containers; heavy runs
are best scheduled when MoneyLens is idle.

---

## 4. Working rules

1. **Claude Code never sees employee data:** no photos or crops opened;
   private-data commands print counts and aggregate metrics only.
2. Containers touching private data run with **no network**.
3. Tests and CI never read private data.
4. One phase at a time: tests pass, phase document, completion report, Git
   commands, stop.
5. No state-changing Git command and no push by me.
6. No `sudo`, system change, download of a dataset, deployment or
   publication without the owner's explicit approval at that moment.
7. Nothing deleted or replaced without asking.
8. No claim without a measurement.

---

## 5. Phases

Effort in working days *(estimates)*; compute is unattended laptop time
*(estimates until measured)*.

| # | Phase | Objective | Key deliverables | Depends on | Effort |
|---|---|---|---|---|---|
| 0 | **Planning** | Approved plan | this file | — | now |
| 1 | **Environment & foundation** | Reproducible, privacy-guarded skeleton | rootless Docker (route A, your sudo steps) verified · `backend/` and `frontend/` skeletons · `research` library package · config, logging, CLI · Dockerfiles · `compose.yaml` · Makefile · `.gitignore` · pre-commit privacy guard · ruff · pytest · GitHub Actions · Docker vs native speed check · private-project notice | your approval of route A | 4 |
| 2 | **Data layer** | Folders → pseudonymous, verified, split catalogue | adapters for both registration layouts · folder status (`active` / `suspected_duplicate` / `under_inspection` / `reference`) · inspection report on uncertain folders · `DATA_DECISION_LOG.md` · HMAC pseudonymisation · train/val/test split · research-set selection · QA-label loader · access log · export gate · `forget` | 1 | 4 |
| 3 | **Face alignment** | Every eligible image detected and aligned once | detectors (SCRFD, YuNet) · padded retry · 112×112 alignment · crop store · checkpoint/resume · 3 workers within 4 GB · **stage 3a: research set**; **stage 3b: remaining images**, resumable in later sessions | 2 | 4 + ~10 h (3a) + ~15 h (3b) |
| 4 | **Embeddings, metrics & pretrained benchmark** | Trustworthy numbers for off-the-shelf models | model registry (`buffalo_l`, SFace; EdgeFace if its weight terms allow) · embedding store · protocols P1–P3 · metrics library · identity bootstrap · benchmark report on **val** | 3a | 5 |
| 5 | **Public-data sanity check** *(optional)* | Show the harness reproduces a published result | licence and suitability review → **download only with your approval** → comparison with published figure | 4 | 2 |
| 6 | **Noise audit & secure review interface** (RQ5) | Measure and remove wrong-person photos | clustering · duplicate search · comparison with 117 QA labels · **first slice of the local app**: login, review queue page, review API, localhost only · your review of ~50 identities · measured precision · frozen raw and clean lists | 4 | 6 + your review time |
| 7 | **Core studies** (RQ1, RQ2, RQ4; RQ7 skipped by the owner 2026-11-14) | Cross-quality gap, model and detector comparison, ageing | one written result per question with interval and verdict | 6 | 5 |
| 8 | **Quality study** (RQ3) | Learned quality score vs hand rules | quality features · small CPU model · error-versus-discard curves | 6 | 4 |
| 9 | **Learned components on embeddings** (RQ6) | Close gaps without touching the backbone | calibration · quality-aware fusion · optional projection head (train on train, tune on val) | 7, 8 | 5 |
| 10 | **Fine-tuning decision & conditional fine-tuning** | Fine-tune only if §7 says so | written decision · if yes: CPU feasibility test, or Kaggle **only after B2** · if no: documented and skipped | 9 | 2 (+5–8 if fine-tuning) |
| 11 | **Model export & final held-out evaluation** | One CPU model, measured once | ONNX (+ INT8 if accuracy holds) · parity tests · CPU latency and memory · **single logged test-split evaluation** · model card | 10 | 4 |
| 12 | **Enrolment & inference service** | New people added without retraining | gallery store · `enroll` / `verify` / `identify` / `delete` API + CLI · template update policy · test proving weights unchanged · stage 3b images usable as enrolment history | 11 | 4 |
| 13 | **Personal/family generalisation test** | Model checked on consenting outsiders | consent form · local import or webcam capture · separate store · test-only protocol · withdrawal and deletion · private case report | 12 | 3 + volunteer time |
| 14 | **Professional local dashboard** | Complete private UI | overview · benchmark and study pages (DET, quality, ageing, model comparison) · review queue · enrolment and verification · volunteer results · runs and system status · responsive layout, light/dark theme | 12, 13 | 7 |
| 15 | **Public demo & deployment design** | Portfolio demo with no private data | separate demo build · synthetic dataset generator · demo-only API entrypoint · Vercel (frontend) and Render (API) configs · `DEPLOYMENT.md` · privacy gate test · **deployment only after your explicit approval** | 14 | 4 |
| 16 | **Local LLM report writer** *(optional)* | Prose from metrics, no invented numbers | Ollama container · number checker | 14 | 3 |
| 17 | **Private completion & archival** | Close cleanly and privately | final private report · model and data cards · handover guide · private archive · retention actions per company policy · résumé description | 15 (16 if done) | 3 |

```
1 → 2 → 3a → 4 ─┬→ 5 (optional)
                └→ 6 ─┬→ 7 ─┐
                      └→ 8 ─┴→ 9 → 10 → 11 → 12 → 13 → 14 → 15 → 16 (optional) → 17
3b (remaining images) runs in the background after 3a; needed by phase 12.
```

Total about 70–80 working days plus compute. Cut order if time runs short:
16, 5, RQ7, extra models in phase 4. Never cut: 1–4, 6, 9, 11, 12, 14, 17.

---

## 6. Data sets

| Set | Contents | Size | Used for |
|---|---|---|---|
| All eligible | every `active` image | 52,881 | alignment, noise audit, enrolment history |
| Research set | per identity: all registrations + up to 24 punches spread evenly over time | ~21,800 *(estimate)* | experiments and training |
| Quarantined | `suspected_duplicate`, `under_inspection` | 2,340 + 389 files | nothing until the owner decides |

Split by identity, keyed hash, stratified by batch: **train 50 / val 20 /
test 30.** Test is opened once, in phase 11, and that access is logged.

---

## 7. Fine-tuning rule, fixed before any result is seen

Fine-tune only if **all** hold on val after noise cleaning:

1. Best pretrained model plus phase-9 components still has a cross-quality
   miss rate (FMR = 0.001) whose 95% interval lies above the same-quality
   interval, or above a target you set before phase 10.
2. Phase-9 components recovered less than half of that gap.
3. Enough train identities with ≥ 5 usable photos (counted in phase 2).
4. A route exists: CPU fine-tuning of a small backbone proven feasible, or
   B2 authorised for Kaggle.

Otherwise phase 10 records "not justified" with evidence. Kaggle, if ever
authorised: private dataset and notebook, nothing kept on Kaggle, deletion
after the run, quotas checked at that time.

---

## 8. Application architecture (frontend, backend, demo)

### Separation

```
frontend/                 HTML, CSS, JavaScript — knows only the HTTP API
  src/pages/              overview, benchmarks, studies, review, enrolment,
                          volunteers, runs, settings
  src/components/         cards, tables, charts, image tiles, dialogs
  src/api/client.js       the only file that talks to the backend
  src/styles/             design tokens (CSS variables), light/dark themes
  config.*.js             API base URL per mode (local / demo)

backend/                  FastAPI — knows nothing about page layout
  app_private.py          local app: all routers, private data mounts
  app_demo.py             public demo app: demo routers only
  routers/                metrics, studies, review, gallery, auth, health
  schemas/                Pydantic request and response models
  services/               calls into the research library

research/  (library)      catalogue, alignment, embeddings, protocols,
                          metrics, gallery, export — no web code
```

The frontend can be redesigned without touching Python, and the backend can
be tested without a browser. The OpenAPI schema is the contract between
them.

### Frontend technology

| Choice | Reason | Licence |
|---|---|---|
| Plain HTML, CSS and JavaScript (ES modules), no UI framework | Matches F2, explainable line by line in an interview, no framework lock-in | — |
| Vite as dev server and bundler only | Fast reloads, production build for static hosting, per-mode environment variables | MIT |
| Apache ECharts | Polished, interactive charts (DET curves, histograms, heatmaps) | Apache 2.0 |
| Lucide icons | Clean, consistent icon set | ISC |
| Inter font, self-hosted | Professional type; no external font request from a private app | OFL |
| Node.js inside a Docker container | No Node install needed on the host | — |

Design: CSS variables for colour, spacing and type; grid-based responsive
layout from phone to desktop; light and dark themes; keyboard-accessible
controls; loading and empty states for every view. Visual design is
reviewed with you on synthetic data in phase 6 before the full dashboard.

### Backend technology

FastAPI, Uvicorn, Pydantic; password login with hashed credentials and
HTTP-only session cookie for the private app; CORS restricted to the
frontend origin; OpenAPI docs at `/docs` (private app only).

### Two modes, separated in code, not just by configuration

| | Private local app | Public demo |
|---|---|---|
| Entrypoint | `backend/app_private.py` | `backend/app_demo.py` |
| Routers | all | demo routers only; private routers are **not imported** |
| Data | private folder (mounted, read-only except review and gallery) | synthetic data generated at build time |
| Face images | employee crops, shown to you only, localhost only | none, unless a separately approved non-sensitive set is chosen later |
| Visitor uploads | — | **none** (avoids collecting visitors' biometric data) |
| Network | bound to `127.0.0.1` | public |
| Hosting | this laptop | Vercel (frontend), Render (API); free tiers |

A **privacy gate test** fails the demo build if any private router,
private path, real-looking ID pattern, `.npy`, `.parquet` or image file is
present in the demo build output.

### Public demo deployment (phase 15)

| Part | Host | What is deployed |
|---|---|---|
| Frontend | Vercel (static) | `frontend/` built in demo mode |
| API | Render (free web service, Docker) | `app_demo.py` + synthetic data |

Synthetic demo data: generated identities with random 512-dimensional
vectors shaped to mimic genuine and impostor score distributions, plus
synthetic benchmark and study results, so every page and the enrolment
and verification flow work **without any face images**.

Free-tier limits (sleep after inactivity, memory, build minutes) and terms
of use are **checked at deployment time, not assumed**. The frontend shows
a loading state while a sleeping API wakes.

`DEPLOYMENT.md` documents: architecture, environment variables (for
example `VITE_API_BASE_URL`, `DEMO_MODE`, `CORS_ORIGINS`; no secrets
needed for the demo), build commands, deployment steps for each host,
rollback, and the privacy gate.

---

## 9. Docker services

| Service | Purpose | Network | Mounts | Limits |
|---|---|---|---|---|
| `test` | lint + synthetic tests (Python and JS) | none | code (read-only) | 2 CPUs, 2 GB |
| `lab` | jobs on private data | **none** | dataset (read-only), private folder, models (read-only) | 3 CPUs, **4 GB** |
| `fetch` | download model weights | yes | models only | — |
| `api` | private backend | `127.0.0.1` | private folder | 1 GB |
| `web` | frontend dev server / static build | `127.0.0.1` | frontend code | 512 MB |
| `demo` | demo backend for local testing before deploy | `127.0.0.1` | synthetic data only | 512 MB |
| `llm` *(optional)* | Ollama | internal | own volume | measured first |

All via the `rootless` Docker context. Commands from phase 1: `make build`,
`make test`, `make lab CMD=...`, `make app`, `make demo`.

---

## 10. Testing and documentation

| Layer | Examples |
|---|---|
| Unit | parsing of both registration layouts, folder status, dedup, pseudonymisation, split stability, pair rules, metrics |
| Metric correctness | FMR, FNMR, EER, DET, CMC, FNIR, bootstrap against hand-computed answers |
| Vision smoke | detector and alignment on a public-domain face photo |
| API | every router with FastAPI's test client on synthetic data; auth required on private routes |
| Frontend | lint, unit tests for the API client and formatters, build succeeds in both modes |
| Privacy | exports and demo build contain no IDs, images, arrays or parquet; commit guard; no-network containers |
| Export parity | ONNX vs original embeddings within tolerance |
| Enrolment | weights unchanged after enrolment; enrolled person identified |
| Reproducibility | same config → same split, pair-list and metric hashes |

Lint: ruff (Python), ESLint and Prettier (JS/CSS). Coverage target 80% of
the Python library and backend.

**Phase documents:** `docs/phases/PHASE_NN_<name>.md`. Sections: objective
and requirements · work performed · architecture and workflow · files
created, modified, removed · technologies and libraries (with licence) ·
code walkthrough · Docker configuration and commands · install and run ·
tests (procedure, results, gaps) · issues and fixes · status and next
phase. No employee IDs, faces or per-person numbers.

**Completion report** each phase: status · work · tests · docs · Docker
status and commands · Git commands · next objective.

---

## 11. What the finished project gives you

- A private, Docker-reproducible repository with tests and CI.
- Pretrained benchmark, noise audit, studies and learned components, each
  with intervals and an honest verdict.
- One exported CPU model with measured accuracy, speed and memory.
- Enrolment without retraining.
- A consent-based generalisation check.
- A polished private dashboard, and a public demo on synthetic data that
  shows the same interface and API without exposing anything private.

**Résumé note:** without publication authorisation, describe the problem,
methods, architecture and engineering, not private-corpus numbers. The
public demo shows the product; the optional public-data phase is the only
source of numbers you can show.

---

## 12. Approval checklist

No open questions remain. Approving this revision means agreeing to:

1. The phase list and order in §5.
2. Folder statuses and the decision log in §2.
3. Docker route A in §3. You run the `sudo` steps at the start of phase 1,
   after seeing the exact commands and the dry-run result.
4. The fine-tuning rule in §7.
5. The frontend, backend and demo separation in §8. Deployment itself still
   needs your separate approval in phase 15.
