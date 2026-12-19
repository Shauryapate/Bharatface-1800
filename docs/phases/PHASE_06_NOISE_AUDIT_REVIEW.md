# Phase 6 — Noise audit & secure review interface

**Status:** built and run — **waiting for the owner's review** (§10, §12) · **Date:** 2026-11-12
**Plan:** `08_DEVELOPMENT_PLAN.md` §5 phase 6, §8 (application architecture) ·
research plan RQ5 · governance rules 1a, 4, 7
**Contains no employee identifier, filename, photo or per-person value.** All
results are aggregates over at least 10 people; smaller groups are written
"<10". Claude Code never opened an employee photo or crop; the review screen
was tested end to end on **synthetic cartoon faces** only.

Phase 5 (public-data sanity check) is optional and was not started; this
phase follows phase 4 on the critical path.

---

## 1. Objective and requirements

**Measure and remove wrong-person photos before any accuracy claim** (RQ5).
Phase 4 found that the baseline's miss rate barely changes between strict and
loose thresholds (finding E1), which points to photos of the wrong person in
the folders rather than to the model. This phase finds those photos
automatically, measures how well that works, and lets the owner check it with
their own eyes in a local, password-protected screen.

| # | Deliverable (plan §5, phase 6) | Status | Where |
|---|---|---|---|
| 1 | Clustering | done | `noise/audit.py`, §4.1 |
| 2 | Duplicate search | done (near-identical photos and same-person identities) | `noise/audit.py`, §4.1 |
| 3 | Comparison with the 117 QA labels | done, with intervals | `noise/qa.py`, §4.2, §6.3 |
| 4 | First slice of the local app: login, review queue page, review API, localhost only | done, tested end to end on synthetic data | §4.4–4.7 |
| 5 | Owner's review of ~50 identities | **queue ready; waiting for the owner** | §10 |
| 6 | Measured precision | code done and tested; **needs the review** | `noise/review.py`, §4.3 |
| 7 | Frozen raw and clean lists | raw frozen (phase 4); clean lists built, **provisional until the review** | `noise/clean.py`, §4.8 |
| + | Visual design checked on synthetic data before the dashboard (plan §8) | sandbox ready for the owner | `noise/sandbox.py`, §10 |

Owner decisions taken at the start of this phase (2026-11-12):

| Question | Answer |
|---|---|
| Committed documents and aggregate numbers (the pre-push checklist forbade them, phases 1–4 contain them) | **Keep aggregates**, because the repository is private; checklist amended (A83) |
| What the review screen shows | **Pseudonym prefix + aligned crops**; no employee id, no original photo (A82). The prefix was later removed (A107, 2026-11-18): crops and Person A / B labels only |

---

## 2. Work performed, in order

1. Re-read the plan (§5, §8), RQ5 and the governance rules; found and resolved
   with the owner a conflict between the pre-push checklist and earlier phase
   reports (A83).
2. Designed the audit with thresholds taken from phase 4's validation
   operating points, **fixed before looking at any label or review**.
3. Wrote the audit, QA comparison, blinded review queue, decision log,
   precision measurement and exclusion logic; extended the protocols and the
   benchmark with **raw / clean** list variants.
4. Wrote the password store, sessions, login throttle, CSRF check, the auth
   and review API, and the review page.
5. Built a **synthetic sandbox** (cartoon faces with planted problems) to test
   everything, including the real containers, without employee data.
6. Found that FastAPI 0.162 can set up OpenTelemetry export from environment
   variables; pinned it off (A79, §7 defect 1).
7. Isolated the API container: read-only private folder, internal network, no
   published port (A78). Verified from inside the running container.
8. Ran the audit on the real train and validation identities. The first run
   showed a quarter of identities could not be judged (two photos only);
   added the two-photo rule from photo counts alone (A80, §7 defect 2).
9. Measured recall on the QA labels, built the 50-item review queue, froze the
   provisional exclusion list, built clean validation lists and ran the
   benchmark on them (§6).

---

## 3. Architecture and data flow

```
embeddings/arcface_r50__scrfd (phase 4)        catalog + research set + splits
              │                                          │
              └──────────────► noise audit ◄─────────────┘   train + val only (A74)
                               per identity: average-linkage clusters at 0.30
                               across identities: near-duplicates ≥ 0.90,
                                                  same-person centroids ≥ 0.50
                                        │
            ┌───────────────────────────┼─────────────────────────────┐
            ▼                           ▼                             ▼
 noise/images.parquet         noise/identities.parquet        noise/pairs.parquet
            │                           │ ──► noise qa: recall on QA labels
            │                           ▼
            │                 review queue (blinded, 50 items)
            │                 review/items.parquet + queue.parquet
            │                           │
            │      owner, in the browser│ 127.0.0.1:5173 ──/api proxy──► api container
            │                           ▼                  (internal network, read-only data)
            │                 review/decisions.jsonl (append-only)
            │                           │
            └──────────► noise freeze ◄─┘  flags + owner verdicts
                               │
                               ▼
                 noise/exclusions.parquet + clean.json (provisional | final)
                               │
                               ▼
         protocols build --list clean ─► protocols/val-clean ─► benchmark --list clean
```

---

## 4. Code walkthrough

New code: `src/bharatface/noise/{audit,qa,review,clean,sandbox}.py`,
`privacy/credentials.py`, `cli_noise.py`; backend `security.py`,
`routers/private/{auth,review}.py`; frontend `pages/review.js`,
`pages/review-model.js`.

### 4.1 `noise/audit.py` — what can be wrong, and how it is detected

| Problem in a folder | Signal (ArcFace cosine similarity) | Flag |
|---|---|---|
| someone else's punch photo | the photo is outside the identity's main cluster | `outlier_photos` |
| wrong registration photo | the registration is outside a main cluster of ≥ 2 punches | `registration_mismatch` |
| two people share a folder | a *second* cluster of ≥ 2 photos | `mixed_folder` |
| only two photos, and they disagree | their cosine < 0.30 | `two_photos_disagree` |
| the same photo filed under two people | two photos of different identities ≥ 0.90 | `cross_identity` (pair) |
| one person under two pseudonyms | main-cluster centroids ≥ 0.50 | `cross_identity` (pair) |

**Clustering.** `average_linkage(sim, threshold)` starts with every photo
alone and repeatedly merges the two groups whose **average** pairwise
similarity is highest, while that average is ≥ 0.30. Labels are renumbered so
0 is the largest cluster. Why average linkage: *single* linkage merges two
groups if any one pair is similar, so one ambiguous photo can bridge two
people; *complete* linkage needs every pair similar, so one bad photo splits a
person. Average linkage sits between. A hand-computed test fixes the expected
clusters for a 5×5 matrix at two thresholds.

**Why 0.30.** It is the phase-4 validation threshold at which ArcFace accepts
only 1 impostor comparison in 1,000 (0.302 on P1, 0.320 on P2). Two photos
whose average similarity is above it are very unlikely to be two people. It
was fixed **before** the QA labels or the review were looked at (A73); tuning
it on them would make the measured recall and precision meaningless.

**Main cluster.** The largest; a tie goes to the cluster holding the
registration photo (tested).

**Per identity** (`audit_identity`): photos ordered registration first, then
punches by time; the similarity matrix; clusters; each photo's mean similarity
to the main cluster (stored for later study); the flags above.
`judged` = at least two photos; clusters need three.

**Across identities.** Main-cluster centroids (mean vector, renormalised) of
all audited identities are compared in one matrix product; near-duplicates are
found in blocks of 2,048 photos against all others, keeping only pairs from
different identities, so memory stays small.

**Outputs** (owner-only Parquet): `images.parquet` (cluster and main-cluster
similarity per photo), `identities.parquet` (counts and flags; the first flag
that applies, in a fixed order, is the `primary_flag`), `pairs.parquet`, and
`meta.json` with thresholds, model hash, the outputs' SHA-256 and an aggregate
summary (groups < 10 as "<10").

### 4.2 `noise/qa.py` — recall on the reviewers' labels

The phase-2 QA sheets give one category per comment. `wrong_person`,
`multiple_faces` and `duplicate_folder` are **identity problems**, what the
audit should find. `blur`, `dark`, `occlusion`, `no_face` and `other` are
**quality complaints**, reported as a contrast. Recall = share of labelled,
judged identities the audit flagged, with a **95 % Wilson interval** (one flag
per person is a binomial trial; Wilson behaves well near 0 and 1 and with
small n). Groups under 10 identities are not reported. A third group,
**unlabelled** identities, gives the base flag rate, so "recall" can be read
against chance.

### 4.3 `noise/review.py` — the blinded queue and the decision log

**Queue** (`build`): from the audit, deterministic.

* identity items sampled **round-robin** across the four identity flags, each
  stratum in the order of `SHA-256("review-sample/v1:" + pid)`;
* 10 **controls**: judged identities the audit did not flag;
* 5 **pair items**: same-person pairs first, then near-duplicates;
* items numbered 1…50 in the order of another hash, so controls are mixed in.

Two files: `items.parquet` (item number, kind, *stratum*, pids — the stratum
is never sent to the browser) and `queue.parquet` (the photos of each item, by
side and position). Identity items show **all** of the person's audited
photos, registration first; a pair shows up to 6 photos per side, including
the near-duplicate photo if that is why the pair is there. A queue cannot be
rebuilt silently, and never after the first decision.

**Decisions** (`record`): the verdict must be one of the fixed verdicts for
the item's kind (identity: `all_same_person`, `contains_other_person`,
`registration_differs`, `cannot_tell`; pair: `same_person`,
`different_people`, `cannot_tell`); marked photo positions must exist; pairs
take no marks. Each decision is **appended** as one JSON line (mode 600); the
latest per item wins, so a decision can be corrected and the history is kept.
No free text.

**Precision** (`precision`): over answered flagged identity items, the share
the owner confirmed (`contains_other_person` or `registration_differs`); the
same per flag; the problem rate among **controls** (an estimate of the noise
the audit misses); confirmed same-person pairs; at photo level, how many of
the photos the audit doubted the owner marked, and how many of the owner's
marks the audit had doubted. Rates over fewer than 10 answers are not
reported. `cannot_tell` answers are counted separately and excluded from rates.

### 4.4 `privacy/credentials.py` — the password

Set by the owner in a terminal with `getpass` (not echoed, not in shell
history, never seen by Claude Code), or from stdin for automation. At least 12
characters and not repetitive. Stored as **scrypt** (`hashlib.scrypt`,
standard library): N = 2^15, r = 8, p = 1, 16-byte random salt, 32-byte hash,
in `secrets/dashboard_password.json` (mode 600). scrypt is deliberately slow
and memory-hard, so a stolen hash file costs an attacker about 0.1 s and
32 MiB per guess. Verification uses `hmac.compare_digest` (constant time).

### 4.5 Backend: `security.py`, `routers/private/auth.py`

Threat model: the app listens on 127.0.0.1, so the remaining risks are another
web page in the owner's browser (cross-site request forgery, reading
responses) and someone guessing the password.

| Defence | How |
|---|---|
| Session | random 256-bit token; cookie `bf_session`: **HttpOnly** (scripts cannot read it), **SameSite=Strict** (not sent on requests started by another site), path `/api`; server-side store in memory; 8 h absolute, 60 min idle |
| CSRF | every POST needs `X-BF-Request: 1`; a cross-site form cannot set it, a cross-site script needs a CORS pre-flight that only the frontend's origin passes |
| Guessing | after 5 failures, logins refused for 60 s, doubling to 15 min (`429` + `Retry-After`) |
| Caching | `Cache-Control: no-store` on every response, photos included |
| Errors | fixed messages; exception text is never echoed |
| Audit trail | `access.log`: login success/failure, each decision's verdict and number of marks |

Routes: `GET /api/v1/auth/session` (authenticated? password set?),
`POST /api/v1/auth/login` (204 + cookie; 401; 429; 503 if no password),
`POST /api/v1/auth/logout`.

### 4.6 Backend: `routers/private/review.py`

All routes depend on `require_session`.

| Route | Returns |
|---|---|
| `GET /api/v1/review/queue` | item numbers, kind, photo count, decided or not |
| `GET /api/v1/review/items/{n}` | the question, allowed verdicts, sides (a label and photo URLs **by position**; no pseudonym prefix since A107), the latest decision |
| `GET /api/v1/review/items/{n}/photos/{k}` | the 112×112 crop as PNG bytes (checked to be a PNG) |
| `POST /api/v1/review/items/{n}/decision` | records a verdict (+ marks); needs the CSRF header |

**Blinded by construction**: the API never sends the stratum, the audit's
doubts, image ids, any part of a pid, employee ids or paths. A test fetches the whole
queue and every item and checks that none of those words or values appear.

### 4.7 Frontend: `pages/review.js`, `pages/review-model.js`

* **No password yet** → instructions to set one.
* **Not logged in** → a password form (`autocomplete="current-password"`).
* **Queue** → progress bar, "Continue reviewing", a grid of items (done ones
  in green), log out.
* **Item** (`#/review/12`) → the question; one person's photos (registration
  outlined) or Person A and B side by side; clicking a punch photo marks it as
  "someone else"; verdict buttons with keys **1–4**, **← →** to move; after
  saving, it jumps to the next undecided item.

All text goes through the existing `h()` builder (text nodes, never
`innerHTML`), so nothing from the API can inject markup. The pure logic (hash
parsing, mark toggling, next item, payload rules, labels) is in
`review-model.js` and unit-tested; the API client sends the CSRF header on
POSTs and uses fixed error messages per status.

### 4.8 `noise/clean.py` — exclusions and clean lists

**Automatic exclusions**: photos outside the main cluster; the whole identity
for a registration mismatch or two disagreeing photos (which photos are the
real person is unknown); the smaller identity of a same-person pair (so the
pair cannot appear as a false "impostor"); both copies of a near-duplicate.

**Owner overrides**, per reviewed item: `all_same_person` → nothing of that
identity excluded; `contains_other_person` → exactly the marked photos (if
none marked, the automatic exclusions stand); `registration_differs` → the
whole identity; `different_people` → the pair's own exclusions withdrawn;
`same_person` / `cannot_tell` → automatic exclusions stand.

`freeze` writes `exclusions.parquet` and `clean.json` (SHA-256 of the list,
counts by reason, **provisional** or **final**). `protocols build --list
clean` builds `protocols/<split>-clean` from the raw rules minus the list;
`benchmark run --list clean` scores it. Raw lists stay frozen.

### 4.9 `noise/sandbox.py` — trying everything without real people

Writes a complete synthetic private folder: 40 invented identities drawn as
cartoon faces (ellipse, eyes, mouth, hair; colours and proportions per
identity), an ArcFace-shaped embedding store, catalogue, research set, splits,
and **planted problems** (outlier photos, a wrong registration, a mixed
folder, one person under two pseudonyms). The audit finds every planted
problem and nothing else (tested). `bharatface review sandbox --out DIR`
builds it plus audit, queue and exclusions, so the owner can see the review
screen before any employee photo is shown.

### 4.10 Docker isolation of the review app

```
browser ── 127.0.0.1:5173 ──► web (Vite)      networks: app-internal + default
                                │ /api, /docs, /openapi.json proxied
                                ▼
                              api              network: app-internal ONLY (no gateway)
                                               private folder: READ-ONLY
                                               writable: review/, access.log
                                               published ports: none
```

Verified from inside the running container (§6.6): no internet (by IP and by
name), writes refused everywhere except `review/`, telemetry switches set.

### 4.11 CLI (`cli_noise.py`)

| Command | What it does |
|---|---|
| `noise audit` | run the audit, print the aggregate summary |
| `noise qa` | recall on the QA labels with intervals |
| `review queue [--size 50] [--controls 10] [--pairs 5] [--replace]` | build the blinded queue |
| `review set-password [--password-stdin]` | set the review password (hash only) |
| `review status` | progress and measured precision |
| `noise freeze` | write the exclusion list (provisional or final) |
| `review sandbox --out DIR` | synthetic private folder for trying the UI |
| `protocols build --list clean`, `benchmark run --list clean` | clean lists and their benchmark |

---

## 5. Files

| Kind | Files |
|---|---|
| **New, library** | `src/bharatface/noise/{__init__,audit,qa,review,clean,sandbox}.py`, `privacy/credentials.py`, `cli_noise.py` |
| **New, backend** | `backend/bharatface_api/security.py`, `routers/private/auth.py`, `routers/private/review.py` |
| **New, frontend** | `frontend/src/pages/review.js`, `pages/review-model.js`, `pages/review-model.test.js` |
| **New, tests** | `tests/test_noise.py` (24), `test_api_review.py` (18), `test_cli_noise.py` (6); `test_api.py` +1 (telemetry) |
| **New, docs** | this file |
| **Modified, code** | `protocols/build.py` (raw / clean variants) · `benchmark.py`, `cli_eval.py`, `cli.py` (`--list`, noise and review commands) · `privacy/forget.py` (audit, exclusion and queue tables) · backend `app_private.py`, `factory.py` (telemetry pinned off, CSRF header allowed), `schemas.py` · frontend `api/client.js` (+tests), `main.js`, `icons.js`, `styles/components.css`, `data/phases.js` (phase 6 in progress), `vite.config.js` (proxy for `/docs`) |
| **Modified, build** | `compose.yaml` (API: read-only data, internal network, no port) · `Makefile` (`app` prepares `review/` and `access.log`) · `docker/python.Dockerfile` (`OTEL_SDK_DISABLED`) |
| **Modified, docs** | `03_ARCHITECTURE.md`, `04_DECISIONS.md` (A73–A83), `06_GOVERNANCE.md` (checklist, A83), `DATA_DECISION_LOG.md` (D-015), `07_STATUS.md`, `08_DEVELOPMENT_PLAN.md`, `README.md` |
| **Outside the repository** | in `~/bharatface-private/`: `noise/` (audit, exclusions), `review/` (queue; decisions once you review), `protocols/val-clean/`, `runs/benchmark-val-clean-2026-11-12T11-01-42/` |
| **Raw dataset** | not read in this phase |

No new dependency: scrypt is in Python's standard library.

---

## 6. Results and verification

All real-data numbers come from the offline `lab` container and are
aggregates. The audit covers the **1,257 train and validation identities**
(test sealed, A74).

### 6.1 Test suites

| Suite | Result |
|---|---|
| ruff lint + format | clean, 110 files |
| Python natively (`-W error::DeprecationWarning`) | **407 passed** |
| Python in Docker (`make test`) | **393 passed, 14 skipped** (real-weight tests), coverage **94 %** |
| Real-weight tests (`make test-vision`) | 14 passed |
| Frontend (`make test-web`: ESLint, Prettier, vitest, both builds) | **35 passed** (26 before), both builds succeed |
| Privacy guard, real-ID denylist active | **passed, 161 files, 0 findings** |

Python tests: 358 → **407** (49 new). Coverage of the new code: `security.py`,
`auth.py`, `qa.py`, `sandbox.py` 100 %, `audit.py` 98 %, `cli_noise.py` 98 %,
`clean.py` and `review.py` 97 %, `credentials.py` 96 %, review router 93 %.

What the tests establish:

| Area | Shown |
|---|---|
| Clustering | hand-computed clusters at two thresholds; tie rule; one-photo and two-photo rules |
| Audit | finds every planted sandbox problem and **nothing else**; never audits test identities; outputs owner-only |
| QA recall | group rules, suppression under 10, Wilson interval checked against an independent calculation |
| Queue | deterministic, stratified, controls mixed in, registration first, cannot be rebuilt after decisions |
| Decisions | verdict and mark validation, append-only, latest wins, mode 600 |
| Precision | an honest simulated review reproduces the expected numbers |
| Exclusions | every rule and every owner override; provisional → final; tampering detected by hash |
| Clean lists | exclusions removed exactly; benchmark runs on them |
| Login | 401 / 403 (no CSRF header) / 429 + Retry-After / 503; cookie HttpOnly, SameSite=Strict, path /api; logout; session idle and absolute expiry; throttle doubling |
| Review API | every route needs a session; **no stratum, flag, image id, full pid or path in any response**; PNG bytes with no-store; decisions validated and logged |
| Demo app | still has no auth or review routes |
| Telemetry | with every enabling variable set, no exporter and no set-up attempt |
| Erasure | `forget` removes the person from audit, exclusion and queue tables |
| CLI | every phase-6 command; output scanned for pids, image ids and paths |

### 6.2 The audit on real data

| | Value |
|---|---|
| Identities audited (train + val) | 1,257 |
| Judged (≥ 2 photos) | **1,246**; 11 with one photo cannot be judged |
| Photos judged | 15,011 |
| **Identities flagged** | **231** (18.5 %); train 171 of 893, val 60 of 353 |
| Punch photos outside their identity's main cluster | **2.68 %** (380 photos) |
| Run time | 12 s |

Flags (an identity can have several; primary flag = first in this order):

| Flag | Identities | As primary flag |
|---|---|---|
| registration mismatch | 11 | 11 |
| mixed folder (two consistent people) | 24 | 18 |
| outlier photos | 173 | 144 |
| two photos that disagree | 22 | 22 |
| cross-identity (pair) | 48 | 36 |

Cross-identity: **44 same-person identity pairs** (centroids ≥ 0.50) and
**20 near-identical photo pairs** across identities.

**Reading it.** About 2.7 % of punch photos disagree with the rest of their
own folder: the same size as phase 4's ~3 % miss rate, as finding E1
predicted. Whether these photos really show other people is what the review
measures. The 44 same-person pairs are more than expected and are worth the
owner's eye: they may be one employee under two ids, or relatives or
look-alikes; five of them are in the queue.

### 6.3 Recall on the QA labels (train + val, 75 labelled identities)

| Group | Judged identities | Flagged | Recall (95 % Wilson interval) |
|---|---|---|---|
| **Identity-problem labels** (wrong person, multiple faces, duplicate folder) | 16 | 12 | **75 %** (50–90 %) |
| of which "wrong person" | 11 | <10 | 64 % (35–85 %) |
| Quality-only labels (blur, dark, …) | 50 | 18 | 36 % (24–50 %) |
| of which "blur" | 40 | 12 | 30 % (18–45 %) |
| Unlabelled identities | 1,180 | 201 | 17 % (15–19 %) |

**Reading it.** The audit flags identities with identity complaints about
**4.4 times** as often as unlabelled ones; the plan's hypothesis ("automatic
detection recovers most QA-labelled identity problems") is **supported on
train + val, with a wide interval** (16 identities; the test-split labels are
added in phase 11). Quality complaints are flagged at about twice the base
rate: blurred or dark photos also fall outside clusters. The review measures
how many flags are quality rather than identity.

The first run judged only 960 identities: QA-labelled people have a median of
**two** photos in the research set (one usable punch in the whole catalogue),
below the cluster rule's minimum of three. Recall was "not estimable" (fewer
than 10 judged). The two-photo rule (A80) was added from these **counts
alone**, before any recall number existed, and lifted coverage to 1,246.

### 6.4 The review queue

| Group (never shown to the reviewer) | Items |
|---|---|
| registration mismatch | 9 |
| mixed folder | 9 |
| outlier photos | 9 |
| two photos that disagree | 8 |
| controls (not flagged) | 10 |
| same-person pairs | 5 |
| **Total** | **50 items, 632 photos** |

### 6.5 Exclusions (provisional) and clean lists

| Reason | Photos |
|---|---|
| outside the main cluster | 278 |
| registration mismatch (whole identity) | 118 |
| smaller identity of a same-person pair | 111 |
| two photos that disagree | 42 |
| near-duplicate copies | 31 |
| **Total** | **580 photos, 223 identities** |

Validation lists: 178 photos removed; clean P1 has 341 identities, 3,921
probes, 341 references (raw: 357, 4,083, 357). Status: **provisional**.

### 6.6 Benchmark: raw vs clean lists (val, end to end, 1,000 identity replicates)

| Pipeline | P1 FNMR @ FMR 1e-3 raw → clean | P1 EER raw → clean | P2 @ 1e-3 raw → clean | Rank-1 raw → clean |
|---|---|---|---|---|
| ArcFace / SCRFD | 3.13 % → **0.33 %** (0.10–0.62) | 2.03 % → 0.23 % | 3.99 % → 0.05 % | 97.2 % → 99.95 % |
| SFace / SCRFD | 7.76 % → **4.21 %** (2.64–6.57) | 2.40 % → 1.03 % | 4.36 % → 0.46 % | 95.4 % → 98.2 % |
| SFace / YuNet | 12.25 % → **9.46 %** (6.88–12.25) | 3.16 % → 2.01 % | 5.16 % → 1.39 % | 92.1 % → 94.7 % |

Run `benchmark-val-clean-2026-11-12T11-01-42` (clean) vs phase 4's raw run.

**This table must be read with its main caveat.** The clean list was built
with **ArcFace itself**: photos ArcFace finds inconsistent are removed, and
then ArcFace is measured on what is left. Its drop from 3.13 % to 0.33 % is
therefore an **upper bound** on what cleaning does, partly circular (the
research plan names this threat). Two things make the effect more than
circular:

* **SFace, which played no part in building the list, also improves**: its
  P1 miss rate falls by 3.6 points and its EER by more than half. Removing the
  doubted photos helps an independent model too.
* The size matches the audit: 2.7 % of punches are doubted, and ArcFace's
  raw miss rate was ~3 %.

The owner's review turns this into a measured statement: its precision says
what share of the removed photos really show someone else, and its controls
say how much noise remains. **No accuracy claim is made until then.**

### 6.7 The review app, end to end (synthetic sandbox, real containers)

| Check (through 127.0.0.1:5173) | Result |
|---|---|
| queue without a session | 401 |
| login without the CSRF header / wrong password / right password | 403 / 401 / 204 + cookie |
| queue, item, photo | 10 items; 9 photos; `image/png` 112×112 |
| decision | recorded in `decisions.jsonl`, logged in `access.log` |
| `/docs` through the proxy | 200 |
| logout, then queue | 204, then 401 |
| API port 8000 from the host | refused (no published port) |

From **inside** the running API container:

| Check | Result |
|---|---|
| internet by IP (1.1.1.1:443) / by name (pypi.org) | blocked / name not resolvable |
| write to the private folder, to `noise/` | refused (read-only) |
| write to `review/` | allowed (the only writable folder, with `access.log`) |
| `OTEL_SDK_DISABLED`, `ORT_DISABLE_TELEMETRY` | set |
| published ports | none (only the web container: 127.0.0.1:5173) |

---

## 7. Defects found and fixed

| # | Defect | How found | Fix | Guarded by |
|---|---|---|---|---|
| 1 | **FastAPI 0.162 sets up OpenTelemetry export when the environment asks** (`FASTAPI_OTEL_AUTO_CONFIGURE`, `OTEL_EXPORTER_OTLP_ENDPOINT`). Today it fails only because the exporter package is not installed; one dependency change would have made the app able to send request traces off the machine | a deprecation warning whose path was `fastapi/telemetry/`; read the module, reproduced the set-up attempt | `telemetry={"auto_configure": False}` in the app factory; `OTEL_SDK_DISABLED=true` in the image; the API container has no network route anyway | `test_no_telemetry_exporter_even_when_the_environment_asks` (runs start-up with every enabling variable set) |
| 2 | **A quarter of identities could not be audited**: the cluster rule needs three photos; 297 identities, including 44 of the 75 QA-labelled ones, have two | first real run; recall came out "not estimable" | the two-photo rule (A80), decided from counts alone | `test_two_photo_rule`, `test_two_photo_disagreement_excludes_both_photos` |
| 3 | A "different people" verdict on a pair would have withdrawn **all** exclusions of both identities, including unrelated outlier photos | design review of the override rules | only the pair's own exclusions are withdrawn | `test_owner_decisions_override_the_audit` |
| 4 | Deprecated `HTTP_422_UNPROCESSABLE_ENTITY` | the same warning | `HTTP_422_UNPROCESSABLE_CONTENT` | warnings as errors in the suite |

Three of my **test expectations** were wrong and were corrected, not the code:
an "unflagged" sample that contained planted problems, a photo count that
ignored that a wrong registration is answered with a verdict rather than a
mark, and a hand-computed Wilson interval (the code's 0.505–0.898 matched an
independent calculation; my numbers did not).

---

## 8. Limitations

1. **The review is not done**, so precision, the control problem rate and
   the final clean lists do not exist yet. Everything clean is provisional.
2. **Circularity.** The audit and the baseline are the same model, so the
   baseline's clean-list numbers are an upper bound (§6.6). SFace's
   improvement is the less biased evidence.
3. **QA recall rests on 16 identities** (interval 50–90 %). The test split's
   labels join in phase 11.
4. **Quality versus identity.** The audit also flags blurred and dark photos
   (36 % of quality-only labels). Removing them is not "removing wrong
   people"; the review separates the two.
5. **Thresholds are not tuned**, by design. A different threshold would flag
   more or fewer identities; that trade-off is measured by the review, not
   chosen by looking at the labels.
6. **Two-photo identities** lose both photos when they disagree, because
   which one is wrong is unknown; this removes some genuinely hard but correct
   pairs.
7. **Same-person pairs** (44) are flagged by centroid similarity only; some
   may be relatives or look-alikes. Five are in the review.
8. **Crops only.** The reviewer sees 112×112 aligned faces, no background or
   clothing (owner decision A82); some items may be "can't tell".
9. **Sessions live in memory**: restarting the API logs the owner out. The
   cookie has no `Secure` flag because localhost is plain HTTP.
10. **Review UI design** was checked with tests and HTTP, not visually by
    Claude Code (it does not open images, even synthetic ones in a browser);
    the owner sees it first on the sandbox (§10).

---

## 9. Owner decisions pending

| # | Decision | Recommendation | Blocks |
|---|---|---|---|
| 1 | **Do the review** (50 items, about 20–30 minutes) | yes; first look at the sandbox (§10) | precision, final clean lists, phase completion |
| 2 | D-015: accept the automatic exclusion list as provisional | yes | nothing |
| 3 | Earlier items (D-013, D-014, uncertain folders, local `.env.*` exclusion) | unchanged | nothing |

---

## 10. How to run — including your review

### 10.1 First, the design on synthetic faces (optional, recommended)

```bash
cd ~/Desktop/BharatFace-1800
make build
.venv/bin/bharatface review sandbox --out ~/bharatface-sandbox
BF_PRIVATE_ROOT=~/bharatface-sandbox .venv/bin/bharatface review set-password
BF_PRIVATE_HOST=~/bharatface-sandbox make app
# open http://127.0.0.1:5173/#/review  ·  stop with Ctrl-C, then:
BF_PRIVATE_HOST=~/bharatface-sandbox make down
rm -rf ~/bharatface-sandbox                  # it is synthetic; delete when done
```

### 10.2 The real review

```bash
make lab CMD="review set-password"           # choose a password (12+ characters); typed twice, not echoed
make app                                     # UI and API on 127.0.0.1:5173 only
# open http://127.0.0.1:5173/#/review, log in, "Continue reviewing"
#   identity item: click any photo that is NOT the person in the registration photo,
#                  then 1 all same / 2 some photos show someone else /
#                  3 registration is a different person / 4 can't tell
#   pair item:     1 same person / 2 different people / 3 can't tell
#   the reason an item is in the queue is hidden on purpose; answer what you see
make down                                    # when finished (sessions end with it)
```

### 10.3 After the review (I can run these for you; they print aggregates only)

```bash
make lab CMD="review status"                         # precision, controls, pairs
make lab CMD="noise freeze"                          # status becomes "final"
rm -r ~/bharatface-private/protocols/val-clean       # clean lists follow the final list
make lab CMD="protocols build --split val --list clean"
make lab CMD="benchmark run --split val --list clean"
```

### 10.4 The audit itself

```bash
make lab CMD="noise audit"
make lab CMD="noise qa"
make lab CMD="review queue"                  # only once; refused after decisions exist
make lab CMD="noise freeze"
make lab CMD="protocols build --split val --list clean"
make lab CMD="benchmark run --split val --list clean"
```

---

## 11. Git commands for the owner

**Claude Code ran no Git command that changes anything** (only `git status`,
read-only). Your last commit is `Phase 4`.

```bash
cd ~/Desktop/BharatFace-1800

# 1. hook active (real-ID denylist behind it)
git config core.hooksPath .githooks

# 2. stage and check
git add -A
git status --short
git ls-files --cached --others --exclude-standard | grep -E '\.(parquet|png|jpe?g|onnx|npy|jsonl)$'
#    -> must print nothing (no data, crops, weights, embeddings or decisions)
.venv/bin/python -m bharatface.privacy.guard --staged   # must say "passed ... ID denylist active"

# 3. commit
git commit -m "Phase 6 (part 1): noise audit and secure review interface

Noise audit with ArcFace embeddings: per-identity average-linkage
clusters at the phase-4 FMR 0.001 threshold, two-photo rule,
near-duplicate and same-person search across identities; thresholds
fixed before labels were seen. On train+val (1,257 identities) it flags
231; recall on QA identity-problem labels 12/16 (Wilson 50-90 %) vs 17 %
base rate. Blinded 50-item review queue with controls, append-only
decisions, precision measurement, exclusion list with owner overrides,
raw/clean protocol lists. Local review app: scrypt password, HttpOnly
SameSite=Strict session, CSRF header, login throttle, review API serving
crops only, review page; API container read-only, internal network, no
published port. FastAPI OpenTelemetry auto-configuration pinned off.
407 Python and 35 frontend tests pass. Owner review pending.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"

git show --stat HEAD

# 4. push only when you decide to (the GitHub repository must be private)
# git push origin main
```

---

## 12. Status and next phase

**Phase 6 is built, tested and run on the real data, and is waiting for your
review.** The audit, QA comparison, blinded queue, exclusion list, clean lists
and the secure review app are done and verified, including from inside the
running containers. Three deliverables need your review to finish: measured
precision, the final exclusion list, and the frozen clean lists.

After your review I will measure precision, freeze the final list, rebuild the
clean lists, rerun the clean benchmark and complete this document (§6 will
gain "Review results"). Then **phase 7 — core studies** (RQ1 cross-quality
gap, RQ2 model and detector comparison, RQ4 ageing) can start on raw and clean
lists, with your approval.

---

## Note, 2026-12-19: review-app hardening

Added after the phase text above was written; the earlier text is unchanged.

- The private API no longer serves `/docs` or `/openapi.json` (Swagger UI loaded
  unpinned scripts from a CDN on the origin that holds the session cookie).
  `frontend/vite.config.js` proxies only `/api`. The earlier mentions of `/docs`
  being proxied (section 5 diagram, the file list and the `/docs` check row) are
  superseded. The demo app already had docs off and is unchanged.
- The login throttle now reserves an attempt under the lock before the slow
  password check (`LoginThrottle.begin()`, released by `failed()` or
  `succeeded()`), so parallel wrong guesses cannot pass the 5-failure limit.
- In `POST /auth/login`, 503 "no password set" is now checked before the throttle, so it takes
  precedence over 429 (no credential check is possible without a password). When `begin()`
  refuses because attempts are already in flight, `Retry-After: 1` is a placeholder, not a
  real lock time.
- The demo API's default CORS origins are now the demo UI's origin (port 5174,
  as in `compose.yaml`) instead of the private UI's port 5173.
- Tests: `tests/test_api.py` and `tests/test_api_review.py`.
