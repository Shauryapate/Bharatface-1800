# 07 — Status

Updated 2026-11-11 (phases 1 and 2 complete; phase 3 awaits approval).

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

## In progress

| Item | Note |
|---|---|
| — | — |

## Pending

| Item | Waiting for |
|---|---|
| Phase 3 (face alignment) | the owner's go-ahead; it will also ask before downloading model weights |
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

Details: `PHASE_02_DATA_LAYER.md` §9.

## Open technical items

- EdgeFace weight terms, OFIQ bundled-model terms, DigiFace-1M full licence text.
- Public-data check is optional; any dataset needs a licence review and owner approval before download.
- Recognition-only speed per model on this CPU: unknown until phase P2. The
  phase-1 benchmark measures one worker's arithmetic, not detector or model speed.
- Alignment time at 3 workers is unmeasured; plan estimates (~10 h research set, ~15 h remainder) are scaled from a 5-worker run.
- Study order changed: RQ5 (noise audit) runs before RQ1–RQ4, as the roadmap already has it in P4.
- PunchGuard-AI shares the registration-folder error and is broken by the 2026-11-11 folder renames; fixed later as a separate task (Q-G).
- Status of `employee_images_batch_5` and `segregation_face_images (2)`: inspection done (phase 2); owner decision pending.
- Near-duplicate photos (re-encoded copies) are not detected by byte hashing; phase 6.
