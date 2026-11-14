# Phase 7 — Core studies (RQ1, RQ2, RQ4) · part 1: code, frozen plan, synthetic evidence

**Status (2026-11-14): code and tests complete on synthetic data only.**
No P4 list, SFace clean list or study run has been built on the private
folder: every one of those commands is locked in code until phase 6 is
complete, and nothing is run on employee data until the owner approves it.

| | |
|---|---|
| Questions | RQ1 cross- vs same-quality · RQ2 models, licence, detector, cost · RQ4 template ageing. **RQ7 skipped** (owner) |
| New in this phase | frozen analysis plan · phase-6 gate · RQ1, RQ2, RQ4 · P4 list builder · SFace-built clean list · `bharatface study …` |
| Tests | 441 Python tests pass natively (34 new); in Docker 427 pass + 14 skipped (model tests), coverage 95 % |
| Private data touched | **none**. 0 files in the private folder changed since the plan was written (checked) |
| Waiting for | the owner's phase-6 review → final exclusion list → the owner's approval of the real runs (§10) |

Contents: 1 objective and requirements · 2 work performed · 3 architecture
and data flow · 4 code walkthrough · 5 files · 6 results and verification ·
7 defects found and fixed · 8 limitations · 9 owner decisions pending ·
10 how to run (after approval) · 11 Git commands · 12 status and next.

---

## 1. Objective and requirements

**Objective (plan §5).** Answer the core research questions, giving each
answer as **hypothesis → number → 95 % interval → verdict** (supported / not
supported / inconclusive). The answers come from frozen lists on the
validation split; the test split stays sealed.

**Owner instructions for this phase (2026-11-14):**

| Instruction | How it is met |
|---|---|
| RQ1, RQ2 and RQ4 only; skip RQ7 | three study modules; RQ7 absent from the plan (a test checks it) |
| T1–T4 and T6–T9 on synthetic data only | all tests use invented embeddings; real-data commands are gated |
| Add a separate SFace-based clean-list sensitivity analysis alongside ArcFace | `studies/sensitivity.py`, list variant `clean-sface`, and the cross-list verdict rule (A87) |
| No real P4 list, no real experiments until phase 6 is completed and approved | gate in code (A86); verified that the private folder is unchanged |
| Never open or display employee photos or expose private data | no image is read in phase 7 at all; outputs are aggregates; tests assert no pid, image id or path appears |
| Do not modify phase-6 decisions, datasets or the sealed test split | phase-6 code changed only by optional parameters with unchanged defaults; a test proves `noise/` and `review/` are byte-identical after the SFace list is built; `test` is refused everywhere |
| Do not delete or overwrite files | new files only, in new places; the frozen raw P4 list refuses to be replaced |
| Run synthetic tests and privacy checks; no commit, no push | §6; Git commands in §11 for the owner |

**The research questions, exactly as frozen** (`02_RESEARCH_PLAN.md`):

| | Question | Hypothesis |
|---|---|---|
| RQ1 | How much harder is registration-vs-punch matching than punch-vs-punch for the same people? | Cross-quality miss rate is at least 2× the same-quality miss rate at a 1-in-1,000 false match rate. |
| RQ2 | Which freely available models give the best accuracy per CPU millisecond, and what does a permissive licence cost in accuracy? Does the detector choice matter on tight registration crops? | A permissively licensed pair (YuNet + SFace) is measurably worse than research-only `buffalo_l`; the gap is larger on the cross-quality track. |
| RQ4 | Does a registration photo "age" over 8.5 months? | Genuine similarity falls with elapsed time after controlling for quality; a rolling template recovers most of the loss. |

---

## 2. Work performed, in order

1. Read the phase-7 specification, which is spread across four documents
   (plan §5, research plan, old roadmap P5, PHASE_04 §6.9), and the
   phase-4/6 code it builds on.
2. **Phase-6 code made reusable without changing it.** `noise/audit.py` gained
   optional `pipeline`, `thresholds` and output-folder parameters,
   `noise/clean.py` an output-folder parameter, and `protocols/build.py` the
   list variant `clean-sface`. Every default is the phase-6 behaviour, and all
   phase-6 tests pass unchanged.
3. **T1 — frozen plan.** `studies/plan.yaml` fixes every parameter and
   decision rule. Its SHA-256 is a constant in `studies/plan.py`.
4. **T2 — shared core.** `studies/common.py` holds the gate, list loading
   with exclusion checks, estimates with intervals, verdict rules, the
   cross-list rule and run files.
5. **T3 — RQ1**, `studies/cross_quality.py`.
6. **T4 — RQ2**, `studies/models.py`.
7. **T6 — RQ4**: `studies/longitudinal.py`, which includes the P4 builder
   (code only; the real list is not built).
8. **SFace sensitivity list**, `studies/sensitivity.py`.
9. **T8 — CLI**, `cli_studies.py`: `bharatface study plan|sface-list|p4|rq1|rq2|rq4`.
10. **T9 — tests**:
    - `tests/conftest_studies.py`: a synthetic world with effects planted at
      known sizes;
    - `tests/test_studies.py`: 26 tests;
    - `tests/test_cli_studies.py`: 8 tests.
11. Calibrated the synthetic worlds (§6.2), fixed the defects found (§7), ran
    lint, the full native and Docker suites, and the privacy guard.
12. Confirmed that nothing in the private folder changed. Wrote this document
    and updated decisions A84–A93, the architecture, status, plan and
    README, and set phase 7 to "active" in the UI phase list.

---

## 3. Architecture and data flow

```
                      studies/plan.yaml  (frozen; SHA-256 constant in plan.py)
                              │  every parameter and decision rule
                              ▼
 noise/clean.json ──► GATE: status == "final"?  ── no ──► StudyError, nothing written
   (phase 6)                  │ yes
                              ├─► study sface-list
                              │     audit (SFace, translated thresholds) ─► noise-sface/{images,identities,pairs}.parquet
                              │     freeze (owner decisions, read-only)  ─► noise-sface/{exclusions.parquet, clean.json}
                              │     protocols build                       ─► protocols/val-clean-sface/P1-P3
                              │
                              ├─► study p4  ─► protocols/val[-clean|-clean-sface]/P4.parquet + P4.meta.json
                              │
                              └─► study rq1 | rq2 | rq4   on  raw · clean · clean-sface
                                        │  (each list: protocols re-hashed, exclusion list re-checked)
                                        ▼
                     runs/study-<rq>-val-<time>/metrics.json + report.md   (aggregates only)
                     verdict = the verdict on clean AND clean-sface if they agree, else "inconclusive"
```

**Why three lists?**

- **raw** is the folders as delivered. It is always reported but never
  decides, because wrong-person photos inflate miss rates (phase 6).
- **clean** is raw minus the phase-6 ArcFace exclusions, with your review
  applied.
- **clean-sface** is the same audit procedure run with SFace, with your review
  applied the same way.

ArcFace removing the photos ArcFace finds hard could flatter ArcFace; SFace
could flatter SFace. A conclusion that holds on both lists does not depend on
which model did the cleaning.

**What phase 7 reuses, unchanged**:
- `benchmark.prepare_p1` / `prepare_p2`: the same scores, templates, FTA/FTE
  accounting and end-to-end convention as phase 4;
- `metrics.verification.VerificationData`: fast weighted FNMR at FMR;
- `metrics.bootstrap`: identity replicates and paired differences;
- `protocols.load`: hash-checked frozen lists;
- the phase-3 `detections.parquet`: timings, face-found flags, quality fields.

---

## 4. Code walkthrough

### 4.1 `studies/plan.yaml` and `studies/plan.py` — the frozen plan (T1)

The plan states every choice that could otherwise be adjusted after seeing a
result:

| Section | What it fixes |
|---|---|
| top level | split `val`; bootstrap 1,000 replicates, seed 20261112 (phase 4's); operating point FMR 0.001 |
| `lists` | reported lists (raw, clean, clean-sface) and the deciding lists (clean, clean-sface); final exclusions required |
| `sface_audit` | the threshold-translation rule (§4.7) |
| `rq1` | pipelines, primary pipeline and level, the 2× threshold, the verdict rule |
| `rq2` | which pipeline is "permissive" and which is "research-only", H2a/H2b and their rule |
| `rq4` | bins, minimum 10 people per bin, quality covariates, negligible slope 0.01, K = 5, recovery threshold 0.5, the rules |

`plan.py` reads the file through `importlib.resources`, so it works from the
source tree, an installed package and the Docker image alike. It refuses a
plan whose hash differs:

```python
PLAN_SHA256 = "10f322281481de3f90d2e2de227908ce907d20a42f36dc1ef6536ef82127ea6f"

@cache
def load() -> dict[str, Any]:
    digest = sha256()
    if digest != PLAN_SHA256:
        raise PlanError("the phase-7 analysis plan differs from its frozen hash; ...")
    plan = yaml.safe_load(plan_bytes())
    plan["sha256"] = digest
    return plan
```

Changing a parameter therefore means editing two files and recording a
decision. Every run writes `plan.sha256` into its `metrics.json`, so any
result can be traced to the exact rules it used. `pyproject.toml` ships
`plan.yaml` as package data.

### 4.2 `studies/common.py` — gate, lists, verdicts, run files (T2)

**The gate.** `require_phase6_final(root)` reads `noise/clean.json` and
refuses unless `status == "final"`. That status is written by `noise freeze`
only when every review item has a decision. Each `run`/`build` function
calls it first (`require_final=True` by default), and each CLI command calls
it again. Tests turn it off explicitly on synthetic worlds, and one test
proves every entry point refuses on a provisional world and writes nothing.

**Loading a list.** `load_list(root, split, variant, require_final)`:
1. `protocols.load` re-hashes P1–P3 against their frozen hashes (phase 4);
2. for clean variants, the exclusion list the protocols were built from must
   be the **current** one (its SHA-256 is compared); otherwise "rebuild them";
3. with `require_final`, that exclusion list must have been `final` when the
   protocols were built.

**Estimates.** `rate(vd, fmr, weights)` returns the point FNMR at FMR = fmr
and one value per bootstrap replicate. It returns `None`/NaN when the rate is
not estimable (fewer than 10 expected false matches, A67).
`estimate(value, reps)` turns these into `{"value", "ci95": {low, high,
replicates}}`. `ratio(a, b)` is NaN wherever the denominator is 0, and such
replicates are dropped and counted.

**Verdicts from intervals.** `interval_verdict(entry, supported_low=…,
supported_high=…, not_low=…, not_high=…)` maps an interval to a verdict.
For example, RQ1 calls it with `supported_low=2, not_high=2`, so a ratio
interval of 2.1–4 is supported, 0.5–1.9 is not supported, and 1.5–3 is
inconclusive. A missing value or interval is always inconclusive.

**The cross-list rule (A87):**

```python
def combine(verdicts, decide):
    used = {v: verdicts[v] for v in decide if v in verdicts}
    if len(used) != len(decide):
        return {"verdict": INCONCLUSIVE, "reason": "lists not evaluated: ..."}
    values = set(used.values())
    if len(values) == 1:
        return {"verdict": values.pop(), "reason": "the same on every deciding list"}
    return {"verdict": INCONCLUSIVE, "reason": "depends on the cleaning model: ..."}
```

**Run files.** `write_run` creates
`runs/study-<rq>-<split>-<UTC time>/` (mode 700, files 600, and never an
existing folder, `exist_ok=False`), holding `metrics.json` and a readable
`report.md`. Identity counts go through `people()`, so groups under 10 appear
as `"<10"` and the files pass the export gate (tested).

### 4.3 `studies/cross_quality.py` — RQ1 (T3)

**Same people on both sides.** `common_identities(tables)` keeps the
identities that have a registration photo (needed for P1) **and** punches on
at least two different calendar days (needed for a P2 genuine pair). Both
tables are restricted to them with `common.restrict`. Without this, a
difference between P1 and P2 could come from different people rather than
from the harder comparison.

**Same security level.** P1 and P2 are prepared by phase 4's own
`prepare_p1`/`prepare_p2`. Each protocol's FNMR is read at **its own**
threshold where its own impostors give FMR = 0.001. The question is how hard
each task is when both are equally secure.

**Paired.** One `bootstrap.draws` matrix over the common identities serves
both protocols, so in each replicate the ratio FNMR(P1)/FNMR(P2) and the
difference are computed on the same resampled people. Both levels are
reported:
- **end to end** (primary; failures to acquire or enrol count as misses, as
  an attendance system experiences them);
- **comparison** (only comparisons that could be made).

**Verdict.** `verdict(ratio_entry, 2.0)`: supported if the ratio interval
lies at or above 2, not supported if it lies below 2, otherwise inconclusive.
It is also inconclusive when the same-quality miss rate is 0 (no ratio). The
primary verdict is ArcFace end to end, combined across the clean lists.

### 4.4 `studies/models.py` — RQ2 (T4)

For each list, every pipeline is scored on P1 and P2 over the union of
identities, with **one** set of replicates shared by all pipelines (as in
phase 4).

**The hypothesis in two parts**, with permissive = `sface@yunet` and
research-only = `arcface_r50@scrfd`:

| Part | Statistic | Supported if |
|---|---|---|
| H2a — permissive is measurably worse | FNMR_P1(permissive) − FNMR_P1(research-only) | interval > 0 |
| H2b — the gap is larger on cross-quality | (P1 gap) − (P2 gap), the "gap of gaps", per replicate | interval > 0 |

The overall verdict is supported if both parts are supported, not supported
if either interval lies below 0, and inconclusive otherwise. It then passes
through the cross-list rule.

**Descriptive comparisons** (no hypothesis), each with P1, P2 and
gap-of-gaps intervals. They are phase 4's three questions:
- licence cost: same crops, different model;
- detector choice: same model, YuNet vs SCRFD crops;
- the full pipelines.

**Cost.** `cost()` reads, for the list's own photos:
- the median detector milliseconds from the phase-3 `detections.parquet`
  (`ms_scrfd` or `ms_yunet`);
- the median recogniser milliseconds from the phase-4 embedding store's
  metadata.

It adds them up and reports the share of registration and punch photos for
which that detector produced a crop (**face-found rate**). No new timing run
is needed. Without the detections file, cost is reported as "n/a" rather than
guessed.

**Pareto.** `pareto()` marks a pipeline as optimal on (total ms, P1 FNMR)
when no other pipeline is at least as fast and at least as accurate, and
strictly better in one. This answers "accuracy per CPU millisecond" without
inventing a weighting between speed and accuracy.

**Circularity caveat.** It is written into every RQ2 `metrics.json` and
report, and handled by the clean-sface list.

### 4.5 `studies/longitudinal.py`, part 1 — the P4 list (T6, builder only)

`build_tables(p1, captured, edges)` takes a frozen P1 list and the
catalogue's capture times:
- each identity's registration time is its **earliest** registration photo;
- each probe gets `elapsed_days` = probe time − registration time, its India
  calendar day and its bin (`0-30 d`, `30-90 d`, `90-180 d`, `180+ d`);
- probes taken **before** the registration, probes without a time, and
  probes of identities without a registration are left out and **counted**.

`build_p4` writes `P4.parquet` and `P4.meta.json` into the same folder as the
P1 list it came from. The meta holds its content hash, the **P1 hash it was
built from**, the bins and aggregate counts. Like the raw P1–P3 lists, a raw
P4 is frozen: building again gives "unchanged", and different content is
refused. `load_p4` re-hashes the table and refuses it if the P1 list has
changed since (for example after `forget`).

On real data, the "probes before registration" count also checks an
assumption: that a registration photo's timestamp is the registration date.
A large count would show the assumption is wrong (§9).

### 4.6 `studies/longitudinal.py`, part 2 — the ageing analysis (T6)

**Scores.**
- **Registration template** score per probe: the maximum similarity over the
  identity's registration photos (A64, as P1).
- **Rolling template**: `max(registration score, similarity to each of the K
  = 5 latest punches from strictly earlier calendar days)`. This is computed
  for **every** probe against **every** enrolled identity, using that
  identity's punches up to the probe's day, so the impostor scores are
  exactly what an operator's system would have produced on that day:

```python
def _rolling_scores(probes, probe_day, pool, columns, k):
    out = np.full((len(probes), len(columns)), -np.inf, np.float32)
    for c, g in enumerate(columns.tolist()):
        vecs, days = pool[g]                          # that identity's punches, by time
        sim = probes @ vecs.T
        upto = np.searchsorted(days, probe_day, side="left")   # strictly earlier days
        window = np.full((len(probes), len(days) + 1), -np.inf, np.float32)
        for end in range(1, len(days) + 1):
            window[:, end] = sim[:, max(0, end - k) : end].max(axis=1)
        out[:, c] = window[np.arange(len(probes)), upto]
    return out
```

`window[:, end]` is the best match among punches `end−K … end−1`, and `upto`
picks, for each probe, the window that ends just before its own day. A probe
never sees itself, its own day or the future. The registration-only and
rolling templates each get **their own** threshold at FMR = 0.001 from their
own impostor scores, so they are compared at the same false-match rate.

**H4a: does similarity fall with time?** The genuine registration score is
regressed on elapsed time (units of 100 days) with **identity fixed
effects**: each person is compared only with themselves over time, so people
who joined earlier, or look different, cannot pose as "time". The adjusted
model adds probe quality from phase 3:
- |head-turn proxy| and |roll|;
- log eye distance (face resolution);
- detector score;
- face size.

`FixedEffects` makes the identity bootstrap cheap. After demeaning within
each identity, the normal equations are sums of per-identity blocks
`XtX_g`, `Xty_g`. A replicate that draws person *g* `w_g` times is then just:

```python
def coef(self, weights=None):
    a = np.einsum("g,gij->ij", w, self.xtx)    # sum_g w_g XtX_g
    b = w @ self.xty                            # sum_g w_g Xty_g
    if np.linalg.cond(a) > 1e12:
        raise ValueError("singular design in this replicate")   # replicate dropped
    return np.linalg.solve(a, b)
```

A test proves that weight 2 on a person equals duplicating that person's
rows, and that a planted slope is recovered exactly while the people's own
intercepts differ hugely. The verdict uses the adjusted slope:
- supported if its interval lies below 0;
- not supported if its interval lies above −0.01 (any fall is smaller than
  0.01 cosine per 100 days, negligible next to the ~0.5 gap between genuine
  and impostor means);
- inconclusive otherwise.

**Miss rate by time bin.** Each bin's FNMR is computed at the
registration-only threshold, which is fixed at its point value, as an
operator sets one threshold. Bins with fewer than 10 people are not
reported. **Loss** = FNMR(last reported bin) − FNMR(first bin).

**H4b: does the rolling template recover most of the loss?**
`Recovery = (FNMR_reg(last) − FNMR_roll(last)) / loss`, computed per
replicate. It is tested **only if the loss is real** (loss interval above 0);
otherwise the verdict reads "not testable (no measurable loss)". It is
supported if the recovery interval is ≥ 0.5 and not supported if it is below
0.5.

**Overall.** Supported only if H4a and H4b are both supported; not supported
if H4a is not supported; inconclusive otherwise. The primary pipeline is
ArcFace, combined across the clean lists. A list or pipeline where RQ4 is not
estimable (too few impostor comparisons) is recorded with its reason and an
inconclusive verdict; the run continues (A93).

### 4.7 `studies/sensitivity.py` — the SFace-built clean list

`sface_thresholds()` translates the phase-6 ArcFace thresholds to SFace with
the rule frozen in the plan:

| Threshold | ArcFace (phase 6) | SFace (rule) |
|---|---|---|
| same person (cluster cut, two-photo rule) | 0.30 = phase-4 P1 threshold at FMR 0.001 (0.302), rounded | SFace's own P1 comparison-level threshold at FMR 0.001 on raw val, rounded to 2 decimals |
| same-person identity pair | 0.50 | same person + 0.20 (ArcFace's margin) |
| near-duplicate photo | 0.90 | 0.90 (re-encoded copies score ≈ 1 with any model) |

`build()` then runs, with every output in its own folder:
1. `audit.run(..., pipeline=("sface","scrfd"), thresholds=…, directory_name="noise-sface")`;
2. `clean.freeze(root, "noise-sface")`, which applies your review decisions
   with the phase-6 override rules. Decisions are **read**, never written. A
   decision is about people, so it holds for either model's list. The list is
   `final` only when your review is complete;
3. `protocols.build(..., variant="clean-sface")`.

It reports aggregate agreement between the two cleaners: photos excluded by
both, by ArcFace only, by SFace only, and the Jaccard overlap.

A test runs the whole phase-6 flow (ArcFace audit, review queue, one
decision, freeze), then the SFace list, and proves that every file in
`noise/` and `review/` is byte-identical afterwards. It also checks that the
decision was applied to the SFace list and that the clean-sface P1 contains
none of SFace's exclusions.

### 4.8 Changes to phase-6 and phase-4 code (defaults unchanged)

| File | Change | Default = old behaviour |
|---|---|---|
| `noise/audit.py` | `Thresholds` dataclass; `run(..., pipeline, thresholds, directory_name)`; `audit_identity(..., same_person)`; `_near_duplicates(..., threshold)`; `read(..., directory_name)`; meta records the actual thresholds and pipeline | ArcFace, 0.30/0.90/0.50, `noise/` |
| `noise/clean.py` | `freeze(root, directory_name)`, `read_exclusions(root, directory_name)`; `EXCLUSION_DIRS = {"clean": "noise", "clean-sface": "noise-sface"}`; `clean.json` records the audit pipeline | `noise/` |
| `protocols/build.py` | `VARIANTS = ("raw", "clean", "clean-sface")`; folder `<split>-<variant>`; any non-raw variant needs exclusions | raw and clean unchanged |
| `cli_eval.py`, `cli.py` | `--list` accepts `clean-sface`; reads the exclusion list from the variant's folder; `study` command group | — |
| `privacy/forget.py` | the five `noise-sface/*` tables are erased like `noise/*`; P4 is covered by the existing `protocols/*/P*.parquet` rule (tested) | — |

### 4.9 `cli_studies.py` — commands (T8)

| Command | Reads private data | What it does |
|---|---|---|
| `study plan` | no | prints the plan version, hash, lists and hypotheses |
| `study sface-list [--split val]` | yes, gated | §4.7 |
| `study p4 [--split val] [--lists …]` | yes, gated | builds P4 for each list |
| `study rq1 / rq2 / rq4 [--split val] [--lists …] [--bootstrap N] [--seed S] [--quiet]` | yes, gated | runs the study, writes `runs/study-…/`, prints the run name and verdict only |

Each private command writes to `access.log` (`study-sface-list`, `study-p4`,
`study-rqN-start`/`-end`, with the split). Errors are printed redacted as
`StudyError: …` without a traceback, through the existing handler
(`BharatFaceError`). `--split test` is refused with the phase-11 message.

---

## 5. Files

| File | Status | Lines |
|---|---|---|
| `src/bharatface/studies/__init__.py` | new | 1 |
| `src/bharatface/studies/plan.yaml` | new — frozen plan | 122 |
| `src/bharatface/studies/plan.py` | new | 47 |
| `src/bharatface/studies/common.py` | new | 234 |
| `src/bharatface/studies/cross_quality.py` | new — RQ1 | 205 |
| `src/bharatface/studies/models.py` | new — RQ2 | 312 |
| `src/bharatface/studies/longitudinal.py` | new — P4 + RQ4 | 634 |
| `src/bharatface/studies/sensitivity.py` | new — SFace list | 131 |
| `src/bharatface/cli_studies.py` | new | 136 |
| `tests/conftest_studies.py` | new — planted synthetic world | 204 |
| `tests/test_studies.py` | new — 26 tests | 494 |
| `tests/test_cli_studies.py` | new — 8 tests | 108 |
| `src/bharatface/noise/audit.py`, `noise/clean.py`, `protocols/build.py`, `cli.py`, `cli_eval.py`, `privacy/forget.py` | changed (§4.8) | |
| `pyproject.toml` | `plan.yaml` as package data | |
| `frontend/src/data/phases.js` | phase 7 `active` (phase 6 stays `active`; `CURRENT_PHASE` stays 4) | |
| `docs/04_DECISIONS.md` (A84–A93), `03_ARCHITECTURE.md`, `07_STATUS.md`, `08_DEVELOPMENT_PLAN.md`, `README.md`, this file | docs | |

---

## 6. Results and verification

### 6.1 Test suites

| Suite | Result |
|---|---|
| Python, native (`pytest`) | **441 passed** (407 before + 34 new), 83 s |
| Python, Docker (`make test-py`: no network, source read-only, no private mounts) | **427 passed, 14 skipped** (real-model tests), coverage **95 %** |
| Coverage of the new modules (Docker) | `plan` 100 %, `common` 99 %, `cross_quality` 99 %, `models` 98 %, `longitudinal` 96 %, `sensitivity` 93 % |
| Lint / format (`ruff check .`, `ruff format --check .`) | all checks passed; 121 files formatted |
| Frontend (`make test-web`: lint, format, vitest, both builds) | **35 passed**; private and demo builds succeed |
| Privacy guard, native, whole tree | **passed: 174 files, 0 findings, ID denylist active** |
| Data files among changes (`.parquet .png .jpg .onnx .npy .jsonl`) | none |
| Private folder | `noise-sface/`, `protocols/val-clean-sface/`, any `P4.parquet`, any `runs/study-*`: **absent**; files changed since the plan was written: **0** |

**What the 34 new tests prove:**

| Area | Tests |
|---|---|
| Plan | the hash matches; a changed plan is refused; RQ7 is absent |
| Gate | the gate's three states; **every** entry point refuses on a provisional world and writes nothing; every CLI study command exits with a clean `StudyError` |
| Lists | provisional or stale exclusion lists are refused; test split refused (library and CLI) |
| Verdicts | interval rules; cross-list rule (agree / disagree / missing list); ratio drops undefined replicates |
| RQ1 | only people on both sides; a planted gap → supported; equal quality → not supported; zero same-quality misses → inconclusive; reruns give identical numbers |
| RQ2 | permissive worse mainly on cross-quality → H2a, H2b supported; permissive better → not supported; cost and face-found from detections; Pareto by hand; **cleaners that disagree → inconclusive, "depends on the cleaning model"** |
| P4 | elapsed days exact; bins; before-registration and no-registration probes counted; idempotent; refused after P1 changes |
| RQ4 maths | fixed effects recover a planted slope exactly; weight 2 = duplicated rows; rolling window by hand (K latest, strictly earlier days) |
| RQ4 | planted ageing → H4a, H4b, overall supported; no drift → not supported / not testable; a non-estimable list is recorded, not fatal |
| SFace list | `noise/` and `review/` byte-identical afterwards; owner decision applied; thresholds follow the rule; planted wrong-person photos caught; clean-sface P1 excludes them |
| Erasure | `forget` reaches `noise-sface/` and P4 |
| Outputs | `metrics.json`, `report.md` mode 600, pass the export gate, contain no pid, image id or path |
| CLI end to end | real order: audit → queue → all decided → final freeze → clean lists → sface-list → p4 → rq1/rq2/rq4; phase-6 files unchanged; access-log actions present |

### 6.2 Synthetic calibration: the studies find what was planted

These numbers come from **invented** embeddings (128-dimensional, 40
validation identities, 12 punches over 240 days, 100 replicates). They show
that the machinery detects an effect when it exists and rejects it when it
does not. **They say nothing about the real employees.**

| Study | Planted | Measured | Verdict |
|---|---|---|---|
| RQ1 | half the registrations very noisy | P1 37.95 %, P2 2.90 %, ratio **13.1 (6.6–35.6)** | supported |
| RQ1 | registrations as good as punches | P1 5.12 %, P2 8.35 %, ratio **0.61 (0.40–0.72)** | not supported |
| RQ2 | YuNet+SFace: bad registrations only | H2a **+31.8 pts (17.6–44.2)**; H2b **+30.2 pts (14.8–42.0)** | supported |
| RQ2 | cost (planted 400 / 20 ms recogniser; ~60 / ~8 ms detector) | totals 460 / 80 / 28 ms; all three on the Pareto front | — |
| RQ4 | drift 1.6 per 100 days | slope **−0.289 (−0.297 to −0.278)**; loss **+67.9 pts (59.0–75.9)**; recovery **1.06 (1.02–1.13)** | supported |
| RQ4 | no drift | slope **+0.009 (−0.0006 to +0.021)**; loss interval includes 0 | not supported / not testable |

RQ4 bins with drift: registration-only FNMR 3.8 % → 1.7 % → 2.6 % →
**71.8 %** in the 180+ day bin; rolling template 3.8 % → 0 → 0 → **0 %**.

### 6.3 Privacy and integrity, by design

- **No image is opened in phase 7.** The studies read embeddings, protocol
  lists, capture times and phase-3 numeric records only.
- Every study command checks the gate before reading anything. Outputs
  contain aggregates only, with identity counts under 10 as "<10".
- The test split is refused by `protocols.check_split` on every path.
- New outputs go to new places, and raw P4 refuses replacement. No file is
  deleted: `forget` was only extended to the new tables.

---

## 7. Defects found and fixed

| # | Defect | Found by | Fix |
|---|---|---|---|
| 1 | One list on which RQ4 was not estimable (an SFace-cleaned synthetic list with too few impostors) **aborted the whole RQ4 run**, losing the other lists' results | CLI end-to-end test | per-(list, pipeline) "not estimable" record with an inconclusive verdict; the run continues (A93); test added |
| 2 | A bootstrap replicate that draws nobody from a time bin would raise `TypeError` (the replicate helper only absorbs `ValueError`) and crash RQ4 | code review while writing the bins | loss and recovery computed only when all three bin rates exist; otherwise that replicate's value is dropped |
| 3 | The SFace list built in a world with no completed review is `provisional`, and the studies correctly refused it. The first CLI test had skipped the review | CLI test | not a code defect: the test now follows the real order (review complete → final → SFace list final); the order is documented in §10 |
| 4 | Test-design errors, fixed in the tests only: a disagreement world that removed every registration (P1 empty; the code correctly answered "not estimable"); a rolling-window probe built from the wrong unit vector; lists passed where the split goes (the code correctly refused "unknown split") | first test runs | tests corrected; each failure showed the code behaving correctly |

---

## 8. Limitations

1. **Synthetic evidence only.** The tests prove the analysis code finds
   planted effects and rejects absent ones. No phase-7 statement about the
   employees exists yet.
2. **The two clean lists are not independent ground truth.** They share one
   audit design and one owner review, and the review queue was sampled from
   ArcFace's flags. Agreement between them rules out "the cleaner's own
   model" as an explanation; it does not prove either list is complete.
3. **Thresholds are set on the validation split**, the same split that is
   evaluated: SFace's audit threshold here, as ArcFace's was in phase 6. Both
   rules were fixed before any phase-7 result. The test split (phase 11) is
   the independent check.
4. **RQ4 and calendar time.** Identity fixed effects remove person effects,
   but elapsed time can still be confounded with season or lighting if many
   people registered at the same time. This is stated and not modelled. The
   registration timestamp is assumed to be the registration date (checked by
   the P4 count, §9).
5. **Bin miss rates use a fixed threshold**, so their intervals do not
   include threshold uncertainty (the overall FNMRs do).
6. **Cost figures are medians from earlier runs**: phase 3 ran three workers
   with one thread each, phase 4 embedded on one thread. They are not a
   dedicated latency benchmark; phase 11 measures latency properly.
7. **No correction for multiple comparisons.** Each RQ has one pre-stated
   primary verdict; secondary rows are descriptive.
8. **No study pages in the UI yet** (phase 14). Results are in `report.md` and
   `metrics.json`.

---

## 9. Owner decisions pending

| # | Decision | Needed for |
|---|---|---|
| 1 | **Finish the phase-6 review** (6 of 50 items decided so far), then let me run `review status` and `noise freeze` | everything below (the gate) |
| 2 | **Approve the phase-7 real runs** on the validation split (§10) | T5 (real P4) and T10 |
| 3 | After the real `study p4`: if many probes predate their registration photo, decide whether "registration timestamp = registration date" holds (a plan change would be recorded as a decision) | RQ4 interpretation |
| 4 | D-013 (26 people without a detectable registration face), still open from phase 3; they count as failures to enrol in RQ1/RQ2 end to end | RQ1/RQ2 wording |

---

## 10. How to run — only after phase 6 is final and you approve

Everything runs in the `lab` container (no network). Every command prints
aggregates only. *(Run times are estimates; phase 4's benchmark took 7.8 min
for 3 pipelines.)*

```bash
cd ~/Desktop/BharatFace-1800
make build                                   # once, picks up the new code

# 0. phase 6 completion (after your review)
make lab CMD="review status"                 # precision of the audit
make lab CMD="noise freeze"                  # must print "status": "final"
make lab CMD="protocols build --split val --list clean"

# 1. phase 7
make lab CMD="study plan"                    # shows the frozen plan hash 10f32228…
make lab CMD="study sface-list --split val"  # SFace audit + clean-sface lists (~5 min, estimate)
make lab CMD="study p4 --split val"          # P4 for raw, clean, clean-sface (seconds)
make lab CMD="study rq1 --split val"         # ~15–25 min (estimate)
make lab CMD="study rq2 --split val"         # ~15–25 min (estimate)
make lab CMD="study rq4 --split val"         # ~10–20 min (estimate)
```

Before that, any of these commands stops with:
`StudyError: phase 6 is not complete: the exclusion list is provisional; finish the owner's review, then run 'noise freeze'`.

After the runs I will:
- write the results into this document (§6.4 onward: per RQ, hypothesis →
  number → interval → verdict, raw vs clean vs clean-sface, the cleaners'
  agreement);
- check the outputs with the export gate;
- mark phase 7 done.

---

## 11. Git commands for the owner

I made no commit and no push. Commands to review and commit locally:

```bash
cd ~/Desktop/BharatFace-1800
git config core.hooksPath .githooks
git status --short
git add src/bharatface/studies src/bharatface/cli_studies.py \
        src/bharatface/cli.py src/bharatface/cli_eval.py \
        src/bharatface/noise/audit.py src/bharatface/noise/clean.py \
        src/bharatface/protocols/build.py src/bharatface/privacy/forget.py \
        pyproject.toml frontend/src/data/phases.js \
        tests/conftest_studies.py tests/test_studies.py tests/test_cli_studies.py \
        docs/04_DECISIONS.md docs/03_ARCHITECTURE.md docs/07_STATUS.md \
        docs/08_DEVELOPMENT_PLAN.md README.md docs/phases/PHASE_07_CORE_STUDIES.md
git status --short
git diff --cached --name-only | grep -E '\.(parquet|png|jpe?g|onnx|npy|jsonl)$'
#   -> must print nothing
.venv/bin/python -m bharatface.privacy.guard --staged   # must say "passed ... ID denylist active"

git commit -m "Phase 7 (part 1): core studies code, frozen plan, SFace sensitivity list

RQ1 (cross- vs same-quality, same identities, paired ratio), RQ2 (licence
and detector gaps, gap of gaps, ms per image, face-found rate, Pareto) and
RQ4 (P4 list, within-person fixed-effects slope adjusted for quality, miss
rate by time bin, rolling template with time-correct impostors). Every
parameter and decision rule in a frozen plan whose hash is checked in code.
Second clean list built by SFace with the phase-6 audit procedure; a
verdict needs both clean lists to agree. Phase-6 gate: no study runs on
private data until the exclusion list is final. RQ7 skipped by the owner.
Synthetic data only: 441 Python tests pass (34 new), privacy guard clean.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"

git show --stat HEAD
# git push origin main    # only when you decide; the GitHub repo must be private
```

---

## 12. Status and next phase

- **Done (synthetic):** T1 plan · T2 core · T3 RQ1 · T4 RQ2 · T6 RQ4
  analysis and P4 builder · T8 CLI · T9 tests · the SFace sensitivity list.
- **Waiting:**
  - your phase-6 review → final exclusion list;
  - your approval → T5 (real P4 lists) and T10 (real runs on val: SFace
    list, RQ1, RQ2, RQ4);
  - then this document's results section, and phase 7 marked done.
- **Next after phase 7:** phase 8 (RQ3, quality study), which also depends
  only on phase 6, and phase 9 (learned components), which needs 7 and 8.
