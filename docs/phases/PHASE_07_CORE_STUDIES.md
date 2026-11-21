# Phase 7 — Core studies (RQ1, RQ2, RQ4) · part 1: code, frozen plan, synthetic evidence

**Status (2026-11-15): phase 7 complete.** Code and synthetic tests complete;
validation runs done for the SFace clean list, RQ1, RQ2 and RQ4 after phase 6
was final. RQ4 results are recorded in §6.4, RQ1 results in §6.5 and RQ2
results in §6.6. All results are **validation-only research results, not
deployment evidence**; the test split is sealed until phase 11.

| | |
|---|---|
| Questions | RQ1 cross- vs same-quality · RQ2 models, licence, detector, cost · RQ4 template ageing. **RQ7 skipped** (owner) |
| New in this phase | frozen analysis plan · phase-6 gate · RQ1, RQ2, RQ4 · P4 list builder · SFace-built clean list · `bharatface study …` |
| Tests | 441 Python tests pass natively (34 new); in Docker 427 pass + 14 skipped (model tests), coverage 95 % |
| Private data processed | approved processing of validation-split employee data (embeddings, protocol lists, capture times, phase-3 detection records) through the gated `study` commands after phase 6 was final (access log: `study-sface-list`, `study-p4`, `study-rq1/rq2/rq4`, all `split=val`); Claude Code did not open or display employee photos; test split sealed |
| Open data limitation | D-016: the meaning of the registration-photo timestamp is unknown (acknowledged, unresolved). Confirmation from the attendance-system/data owner is a non-blocking follow-up |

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

### 6.4 RQ4 on the validation split — results

> **Validation-only research result, not deployment evidence.** Pretrained
> models, validation identities, thresholds set on the same split. The sealed
> test split (phase 11) is the only independent check.

**Run:** `runs/study-rq4-val-2026-11-15T08-11-48` · frozen plan `10f32228…` ·
1,000 identity-bootstrap replicates, seed 20261112 · FMR = 0.001 · lists raw,
clean, clean-sface · pipelines ArcFace R50 + SCRFD (primary) and SFace + SCRFD ·
P4 lists `39a2a7cb…` (raw), `08ac40c4…` (clean), `6ebeb2e2…` (clean-sface), each
built from the current P1 list. `report.md` is identical to the text
regenerated from `metrics.json`. Two earlier start attempts on 2026-11-15
stopped because P4 had not been built yet (`study p4` must run first); they
wrote nothing.

#### Verdict

| | raw | clean | clean-sface | Decision (clean + clean-sface) |
|---|---|---|---|---|
| H4a — genuine similarity falls with time, after quality | supported | supported | supported | **supported** |
| H4b — a rolling template recovers most of the loss | not testable | not testable | not testable | **not testable** |
| **RQ4 overall** | inconclusive | inconclusive | inconclusive | **INCONCLUSIVE** |

Under the frozen rule (A92), H4b is tested only when the loss — the increase in
miss rate from the first to the last reported time bin — has an interval above
0. It does not on any list, so H4b is not testable and RQ4 cannot be
"supported", although H4a is.

#### H4a — slope of genuine similarity per 100 days (within person)

| List | ArcFace, adjusted for quality | SFace, adjusted for quality |
|---|---|---|
| raw | −0.0349 (−0.0571 to −0.0171) | −0.0192 (−0.0348 to −0.0059) |
| clean | −0.0347 (−0.0560 to −0.0192) | −0.0192 (−0.0332 to −0.0057) |
| clean-sface | −0.0356 (−0.0564 to −0.0198) | −0.0187 (−0.0341 to −0.0059) |

Every interval lies below 0 and beyond the −0.01 "negligible" margin. The
unadjusted slopes are almost the same (ArcFace clean −0.0352), so photo quality
(head turn, roll, eye distance, detector score, face size) does not explain the
decline. In plain terms: a person's punches drift away from their registration
photo by about 0.035 cosine per 100 days (ArcFace), measured mostly within the
first 180 days.

#### The loss over time (precondition for H4b)

Registration-only threshold, fixed at its point value. Loss = miss rate in the
90–180 day bin minus the 0–30 day bin.

| List | ArcFace: 0–30 d | 30–90 d | 90–180 d | Loss (points) | SFace loss (points) |
|---|---|---|---|---|---|
| raw | 2.65 % (1.39–4.27) | 3.30 % (1.27–6.43) | 3.96 % (1.32–8.33) | +1.31 (−1.87 to +6.01) | +5.82 (−2.50 to +17.46) |
| clean | 1.08 % (0.11–2.75) | 0.67 % (0.13–1.53) | 2.76 % (0.47–6.88) | +1.67 (−1.37 to +5.99) | +6.30 (−1.96 to +17.47) |
| clean-sface | 1.02 % (0.06–2.78) | 0.70 % (0.08–1.50) | 2.49 % (0.00–6.77) | +1.46 (−1.58 to +6.19) | +1.68 (−3.02 to +7.39) |

Every loss interval includes 0: the similarity decline does not yet show up as
a measurable rise in misses at FMR 0.001 over this time range.

#### People and probes per elapsed-time bin (analysis set)

| List | 0–30 d | 30–90 d | 90–180 d | 180+ d | All |
|---|---|---|---|---|---|
| raw | 267 people · 1,890 probes | 140 · 1,393 | 66 · 404 | "<10" · 3 | 340 · 3,690 |
| clean | 256 · 1,847 | 139 · 1,348 | 62 · 399 | "<10" · 3 | 326 · 3,597 |
| clean-sface | 241 · 1,761 | 133 · 1,293 | 54 · 362 | "<10" · 1 | 304 · 3,417 |

A person can appear in several bins. The analysis set is slightly smaller than
the P4 lists (raw: 3,690 of 3,698 probes, 340 of 345 people), because probes
without an embedding and people without a usable registration embedding drop
out. The 180+ day count is suppressed by the under-10 rule; from the probe
counts it is at most 3 people (1 in clean-sface).

#### Secondary finding — rolling template vs registration template

Overall miss rate, each template at its own FMR-0.001 threshold. Difference =
registration − rolling (positive = the rolling template misses less), paired
over the same replicates. **Descriptive only**: not a pre-registered hypothesis
and not corrected for multiple comparisons.

| List | Pipeline | Registration | Rolling | Difference (points) | 95 % interval | Reading |
|---|---|---|---|---|---|---|
| raw | ArcFace | 3.04 % | 2.09 % | +0.95 | +0.30 to +1.88 | improvement |
| raw | SFace | 7.26 % | 4.53 % | +2.74 | +0.72 to +5.35 | improvement |
| clean | ArcFace | 1.11 % | 0.42 % | +0.69 | +0.13 to +1.56 | improvement |
| clean | SFace | 5.37 % | 2.92 % | +2.45 | +0.47 to +4.86 | improvement |
| clean-sface | ArcFace | 1.05 % | 0.38 % | +0.67 | +0.11 to +1.51 | improvement |
| clean-sface | SFace | 3.10 % | 2.46 % | +0.64 | **−0.56 to +2.73** | **inconclusive** |

- **ArcFace:** the improvement holds on all three lists, including both lists
  that decide verdicts. On the clean list misses fall from 1.11 % to 0.42 %
  (about 62 % fewer).
- **SFace:** improvement on raw and clean, but the clean-sface interval
  includes 0. Under the cross-list rule (A87), an SFace improvement is **not
  established**.
- The rolling template needs a higher threshold for the same FMR (ArcFace,
  clean: 0.3328 vs 0.3036), because taking the best of several references also
  raises impostor scores; the comparison above already accounts for that.

#### Limitations specific to these results

1. **Registration timestamp not established.** The registration time is
   `captured_ms` in `catalog.parquet`, parsed from the registration file name
   `profile_<epoch_ms>_<employee_id>.jpeg` (`data/records.py`, `PROFILE_NAME`,
   `parse_filename`). RQ4 uses each person's earliest registration photo time.
   No project document establishes that this number is the employee's actual
   registration date (rather than, for example, an upload or replacement time).
   The only check is a plausible range (2001–2100; 0 bad timestamps in phase
   2). **385 of 4,083 raw probes (9.4 %) predate their registration photo**,
   which is evidence against the assumption holding for everyone.
   The within-person H4a slope is insensitive to a constant per-person
   timestamp offset, but remains conditional on the probe-selection rule: 9.4%
   of raw probes precede the filename timestamp and were excluded. Therefore,
   H4a should be interpreted cautiously until the timestamp's meaning is
   confirmed. Bin-based results and H4b testability are additionally
   conditional on the timestamp representing a meaningful reference date.
2. **Pre-registration punches in the reference pool.** Those probes are
   excluded from P4 as *evaluation probes* (raw 385, clean 379, clean-sface
   354, counted in the P4 metadata): they are not in the slope, the bins, the
   thresholds or the overall miss rates. They **can** enter the rolling
   template's reference pool ("the K latest punches from strictly earlier
   days", which does not mention registration time), for the person's own
   later probes and for other people's impostor templates. The effect on the
   rolling result is not quantified.
3. **Optimistic rolling template.** The pool is built from punches whose
   identity is known from the labels (and, on clean lists, after wrong-person
   photos were removed). A real system would add only punches it accepted
   automatically, so false accepts could enter and degrade a template. These
   results are an optimistic estimate under a known-label evaluation and may
   overstate what a deployed rolling template would achieve.
4. **No long-term ageing claim.** The 180+ day bin holds at most 3 people (1
   in clean-sface) and is not reported. The longest reported range is 90–180
   days (54–66 people), so the results say nothing about ageing beyond about
   six months, and do not answer the "8.5 months" in the question.
5. **Validation only, not deployment evidence.** Pretrained models, one
   company's validation identities, thresholds set on the same split, and
   calendar effects (season, lighting) not modelled (§8, item 4).

### 6.5 RQ1 on the validation split — results

> **Validation-only research result, not deployment evidence.** Pretrained
> models, validation identities, thresholds set on the same split. The sealed
> test split (phase 11) is the only independent check.

**Run:** `runs/study-rq1-val-2026-11-15T04-49-12` · frozen plan `10f32228…`
(`studies/v1`) · 1,000 identity-bootstrap replicates, seed 20261112 ·
FMR = 0.001 · lists raw, clean (exclusions `e9994355…`, final), clean-sface
(exclusions `8a7c7b0f…`, final) · pipelines ArcFace R50 + SCRFD (primary),
SFace + SCRFD, YuNet + SFace. P1 / P2 list hashes: raw `41cc5719…` /
`e76ed5c0…`, clean `8c9f3422…` / `40081c51…`, clean-sface `6f7e1b80…` /
`150d6e4a…`. `report.md` is identical to the text regenerated from
`metrics.json`. The access log records the start at 2026-11-14 17:40 UTC and
the end at 2026-11-15 04:49 UTC; the reason for the long duration is not
recorded.

#### Verdict

Primary (frozen plan): ArcFace R50 + SCRFD, end to end. Supported if the ratio
FNMR(P1) / FNMR(P2) has a 95 % interval at or above 2; not supported if it lies
below 2; inconclusive otherwise.

| | raw | clean | clean-sface | Decision (clean + clean-sface) |
|---|---|---|---|---|
| ArcFace, end to end | not supported | inconclusive | inconclusive | **INCONCLUSIVE** |

The deciding lists agree ("the same on every deciding list"), and both say
inconclusive. Raw is reported but does not decide.

#### Who is compared

Only people with a registration photo (P1) **and** punches on at least two
different days (a P2 genuine pair): **249** (raw), **244** (clean), **228**
(clean-sface). P1 and P2 are restricted to the same people and evaluated on
the same bootstrap replicates; each protocol is read at its own threshold for
FMR = 0.001.

| List | P1 genuine attempts | P1 impostor comparisons | P2 genuine pairs | P2 impostor comparisons | P2 same-day pairs excluded |
|---|---|---|---|---|---|
| raw | 3,946 | 974,666 | 37,837 | 7,744,555 | 1,093 |
| clean | 3,856 | 933,156 | 36,533 | 7,394,882 | 1,025 |
| clean-sface | 3,659 | 826,938 | 34,777 | 6,656,558 | 976 |

(ArcFace and SFace + SCRFD; YuNet + SFace has slightly more P1 impostor
comparisons: 978,608 / 937,008 / 830,593.)

#### Results, end to end (failures to acquire or enrol count as misses)

FNMR at FMR = 0.001 with 95 % intervals. Ratio = P1 / P2; difference = P1 − P2
in percentage points. No replicate was dropped for an undefined ratio.

| List | Pipeline | P1 (cross-quality) | P2 (same-quality) | Ratio P1/P2 | Difference (points) | Verdict |
|---|---|---|---|---|---|---|
| raw | ArcFace + SCRFD | 2.99 % (1.74–4.46) | 3.99 % (2.42–5.77) | 0.75 (0.60–0.92) | −1.00 (−1.75 to −0.25) | not supported |
| raw | SFace + SCRFD | 7.75 % (5.29–11.46) | 4.36 % (2.74–6.19) | 1.78 (1.26–2.90) | +3.39 (+1.28 to +6.90) | inconclusive |
| raw | YuNet + SFace | 12.67 % (9.16–16.43) | 5.16 % (3.50–7.04) | 2.45 (1.75–3.72) | +7.51 (+4.19 to +11.28) | inconclusive |
| clean | ArcFace + SCRFD | 1.19 % (0.40–2.22) | 1.06 % (0.19–2.20) | 1.12 (0.69–3.07) | +0.13 (−0.40 to +0.72) | inconclusive |
| clean | SFace + SCRFD | 6.04 % (3.52–9.80) | 1.45 % (0.49–2.65) | 4.17 (2.25–11.14) | +4.59 (+2.30 to +7.98) | supported |
| clean | YuNet + SFace | 11.02 % (7.60–15.08) | 2.39 % (1.26–3.64) | 4.62 (2.84–8.22) | +8.63 (+5.47 to +12.55) | supported |
| clean-sface | ArcFace + SCRFD | 1.15 % (0.36–2.17) | 1.10 % (0.22–2.26) | 1.04 (0.62–2.47) | +0.05 (−0.54 to +0.64) | inconclusive |
| clean-sface | SFace + SCRFD | 3.85 % (2.17–6.66) | 1.42 % (0.47–2.67) | 2.72 (1.55–6.98) | +2.44 (+0.98 to +5.00) | inconclusive |
| clean-sface | YuNet + SFace | 8.75 % (5.91–12.16) | 2.40 % (1.28–3.72) | 3.65 (2.26–6.59) | +6.35 (+3.51 to +9.79) | supported |

#### Results, comparison level (only comparisons that could be made)

| List | Pipeline | P1 | P2 | Ratio P1/P2 | Difference (points) | Verdict |
|---|---|---|---|---|---|---|
| raw | ArcFace + SCRFD | 2.89 % (1.65–4.36) | 3.99 % (2.42–5.77) | 0.72 (0.58–0.90) | −1.10 (−1.86 to −0.34) | not supported |
| raw | SFace + SCRFD | 7.66 % (5.20–11.23) | 4.36 % (2.74–6.19) | 1.76 (1.24–2.87) | +3.30 (+1.19 to +6.82) | inconclusive |
| raw | YuNet + SFace | 12.67 % (9.16–16.43) | 5.16 % (3.50–7.04) | 2.45 (1.75–3.72) | +7.51 (+4.19 to +11.28) | inconclusive |
| clean | ArcFace + SCRFD | 1.09 % (0.33–2.06) | 1.06 % (0.19–2.20) | 1.02 (0.65–2.76) | +0.03 (−0.46 to +0.57) | inconclusive |
| clean | SFace + SCRFD | 5.95 % (3.43–9.59) | 1.45 % (0.49–2.65) | 4.11 (2.22–11.04) | +4.50 (+2.24 to +7.89) | supported |
| clean | YuNet + SFace | 11.02 % (7.60–15.08) | 2.39 % (1.26–3.64) | 4.62 (2.84–8.22) | +8.63 (+5.47 to +12.55) | supported |
| clean-sface | ArcFace + SCRFD | 1.04 % (0.26–2.07) | 1.10 % (0.22–2.26) | 0.94 (0.54–2.06) | −0.06 (−0.61 to +0.49) | inconclusive |
| clean-sface | SFace + SCRFD | 3.75 % (2.00–6.53) | 1.42 % (0.47–2.67) | 2.64 (1.50–6.81) | +2.33 (+0.89 to +4.94) | inconclusive |
| clean-sface | YuNet + SFace | 8.75 % (5.91–12.16) | 2.40 % (1.28–3.72) | 3.65 (2.26–6.59) | +6.35 (+3.51 to +9.79) | supported |

Every verdict is the same at both levels.

#### Interpretation

- **ArcFace (primary): no measurable cross-quality penalty.**
  - On the raw lists the hypothesis is **not supported**: the cross-quality
    miss rate is *lower* than the same-quality one (ratio 0.75, 0.60–0.92;
    difference −1.00 points, interval below 0).
  - On both clean lists the ratio is close to 1 (1.12 and 1.04) and the
    difference is close to 0, with intervals that include 0. But the ratio
    intervals (0.69–3.07, 0.62–2.47) also reach above 2, so "at least 2×"
    can be neither confirmed nor ruled out. The frozen verdict is therefore
    **inconclusive**, not "not supported".
- **SFace pipelines (secondary, descriptive): registration-vs-punch is harder
  than punch-vs-punch.**
  - On every list, for both SFace pipelines, the difference interval lies
    above 0 and the ratio is above 1.
  - The "at least 2×" threshold is met (ratio interval ≥ 2) on clean for
    SFace + SCRFD (4.17, 2.25–11.14) and YuNet + SFace (4.62, 2.84–8.22),
    and on clean-sface for YuNet + SFace (3.65, 2.26–6.59).
  - It is not met for SFace + SCRFD on clean-sface (2.72, 1.55–6.98,
    inconclusive), nor on raw for either pipeline (inconclusive).
  - The RQ1 verdict follows the plan's primary pipeline (ArcFace) only;
    these per-pipeline verdicts do not change it.
- **Cleaning changes both protocols.** For ArcFace, cleaning lowers the
  same-quality miss rate more (3.99 % → 1.06 %) than the cross-quality one
  (2.99 % → 1.19 %). This is why the raw "not supported" becomes
  "inconclusive" on the clean lists. The two cleaners give similar ArcFace
  results (clean 1.12, clean-sface 1.04).

#### Limitations specific to these results

1. **Subset of people.** Only people with a registration photo and punches on
   two different days are compared: 249 / 244 / 228 people, not the whole
   validation split. The results apply to that subset.
2. **Wide intervals for ArcFace.** With miss rates around 1 %, the clean lists
   hold only a few dozen misses per protocol (for example, 1.19 % of 3,856 P1
   attempts is about 46), so the ArcFace ratio intervals are wide
   (0.69–3.07, 0.62–2.47).
3. **More than image quality differs between P1 and P2.** P1 compares a punch
   with the person's registration photo, which is usually older (RQ4: genuine
   similarity falls about 0.035 per 100 days for ArcFace). P2 compares two
   punches from any two different days, which may be close in time. The time
   gap is not controlled in RQ1, so the cross-quality comparison includes an
   ageing component as well as the registration-vs-punch quality difference.
4. **Cleaning circularity.** The clean list was built by ArcFace, which can
   flatter ArcFace on both protocols; the clean-sface list was built by SFace.
   The two clean lists provide complementary sensitivity checks, and both give
   an inconclusive verdict for ArcFace. Neither list is independent ground
   truth (§8, item 2).
5. **Image quality itself is not measured here.** "Cross-quality" means
   registration photo versus punch photo, not measured brightness, blur or
   exposure. Those are not recorded by the pipeline (proposed robustness
   study, not part of the frozen plan).
6. **Validation only, not deployment evidence.** Pretrained models, one
   company's validation identities, thresholds set on the same split; the
   test split stays sealed until phase 11.

### 6.6 RQ2 on the validation split — results

> **Validation-only research result, not deployment evidence.** Pretrained
> models, validation identities, thresholds set on the same split. The sealed
> test split (phase 11) is the only independent check.

**Run:** `runs/study-rq2-val-2026-11-15T07-26-39` · frozen plan `10f32228…`
(`studies/v1`) · 1,000 identity-bootstrap replicates, seed 20261112 ·
FMR = 0.001 · level: end to end (failures to acquire or enrol count as
misses) · lists raw, clean (exclusions `e9994355…`, final), clean-sface
(exclusions `8a7c7b0f…`, final) · pipelines ArcFace R50 + SCRFD
(research-only), SFace + SCRFD, YuNet + SFace (permissive). P1 / P2 list
hashes: raw `41cc5719…` / `e76ed5c0…`, clean `8c9f3422…` / `40081c51…`,
clean-sface `6f7e1b80…` / `150d6e4a…`. Identities evaluated: 357 (raw), 346
(clean), 323 (clean-sface). `report.md` is identical to the text regenerated
from `metrics.json`. The access log records the start at 2026-11-15 07:15 UTC
and the end at 07:26 UTC.

#### Verdict

Frozen rule: H2a = FNMR_P1(YuNet + SFace) − FNMR_P1(ArcFace R50 + SCRFD);
H2b = that gap minus the same gap on P2 ("gap of gaps"). Supported if both
intervals lie above 0; not supported if either lies below 0; inconclusive
otherwise. A verdict stands only if both clean lists give it.

| | raw | clean | clean-sface | Decision (clean + clean-sface) |
|---|---|---|---|---|
| H2a — permissive pair worse on P1 | supported | supported | supported | **supported** |
| H2b — gap larger on cross-quality (P1) than same-quality (P2) | supported | supported | supported | **supported** |
| **RQ2 overall** | supported | supported | supported | **SUPPORTED** |

The deciding lists agree ("the same on every deciding list").

| List | H2a: P1 gap (points) | H2b: gap of gaps (points) |
|---|---|---|
| raw | +9.11 (+6.43 to +12.22) | +7.93 (+5.25 to +10.99) |
| clean | +9.34 (+6.55 to +12.82) | +8.02 (+5.32 to +11.43) |
| clean-sface | +7.22 (+4.84 to +9.87) | +5.93 (+3.53 to +8.53) |

#### Accuracy by pipeline (end to end, FNMR at FMR = 0.001)

| List | Pipeline | P1 (cross-quality) | P2 (same-quality) | P1 EER |
|---|---|---|---|---|
| raw | ArcFace R50 + SCRFD | 3.13 % (1.97–4.53) | 3.99 % (2.50–5.88) | 2.03 % |
| raw | SFace + SCRFD | 7.76 % (5.27–10.66) | 4.36 % (2.80–6.27) | 2.40 % |
| raw | YuNet + SFace | 12.25 % (9.40–15.70) | 5.16 % (3.54–7.10) | 3.16 % |
| clean | ArcFace R50 + SCRFD | 1.26 % (0.53–2.21) | 1.06 % (0.22–2.26) | 0.93 % |
| clean | SFace + SCRFD | 5.82 % (3.63–8.71) | 1.45 % (0.51–2.75) | 1.48 % |
| clean | YuNet + SFace | 10.59 % (7.70–14.24) | 2.38 % (1.32–3.77) | 2.30 % |
| clean-sface | ArcFace R50 + SCRFD | 1.22 % (0.44–2.16) | 1.09 % (0.22–2.34) | 0.95 % |
| clean-sface | SFace + SCRFD | 3.52 % (2.14–5.99) | 1.41 % (0.45–2.72) | 1.08 % |
| clean-sface | YuNet + SFace | 8.44 % (5.93–11.15) | 2.39 % (1.24–3.72) | 1.87 % |

The raw ArcFace result (3.13 %, 1.97–4.53) is the same as the phase-4
benchmark on the same lists. RQ2 uses all validation identities on each list,
so its P1 and P2 rates differ slightly from RQ1's, which uses only people
qualifying for both protocols (§6.5).

#### The three paired comparisons (difference = a − b, in points)

| List | Comparison | P1 | P2 | Gap of gaps |
|---|---|---|---|---|
| raw | Licence cost: ArcFace R50 + SCRFD − SFace + SCRFD | −4.63 (−7.10 to −2.62) | −0.38 (−0.66 to −0.13) | −4.25 (−6.80 to −2.29) |
| clean | Licence cost | −4.57 (−7.13 to −2.71) | −0.39 (−0.69 to −0.16) | −4.18 (−6.75 to −2.35) |
| clean-sface | Licence cost | −2.30 (−4.39 to −1.33) | −0.32 (−0.59 to −0.09) | −1.99 (−4.06 to −1.04) |
| raw | Detector choice: YuNet + SFace − SFace + SCRFD | +4.48 (+2.60 to +6.82) | +0.80 (+0.40 to +1.22) | +3.68 (+1.85 to +6.09) |
| clean | Detector choice | +4.77 (+2.51 to +7.35) | +0.93 (+0.55 to +1.40) | +3.84 (+1.65 to +6.42) |
| clean-sface | Detector choice | +4.92 (+2.58 to +7.06) | +0.98 (+0.57 to +1.45) | +3.94 (+1.60 to +6.06) |
| raw | Full pipelines: ArcFace R50 + SCRFD − YuNet + SFace | −9.11 (−12.22 to −6.43) | −1.18 (−1.73 to −0.67) | −7.93 (−10.99 to −5.25) |
| clean | Full pipelines | −9.34 (−12.82 to −6.55) | −1.32 (−1.90 to −0.76) | −8.02 (−11.43 to −5.32) |
| clean-sface | Full pipelines | −7.22 (−9.87 to −4.84) | −1.29 (−1.86 to −0.80) | −5.93 (−8.53 to −3.53) |

Every interval in this table excludes 0.

#### Accuracy versus CPU time

Median milliseconds per image: detector (phase-3 alignment records, for the
list's photos) plus recogniser (phase-4 embedding run), one thread each.
Values from the raw list; the clean lists differ by at most 0.04 ms.

| Pipeline | Detector ms | Recogniser ms | Total ms | Registration face found | Punch face found | Pareto-optimal |
|---|---|---|---|---|---|---|
| ArcFace R50 + SCRFD | 435.24 | 408.84 | 844.08 | 98.6 % | 100 % | yes |
| SFace + SCRFD | 435.24 | 18.64 | 453.88 | 98.6 % | 100 % | yes |
| YuNet + SFace | 18.88 | 22.61 | 41.49 | 99.4 % | 100 % | yes |

All three pipelines are Pareto-optimal on (total ms, P1 FNMR) on every list:
each faster pipeline is also less accurate, so none dominates another. On the
clean list, YuNet + SFace takes about 1/20 of ArcFace R50 + SCRFD's time
(41.48 vs 844.04 ms) and has about 8× its cross-quality miss rate (10.59 % vs
1.26 %) *(ratios computed from the table values)*. The face-found rates come
from the phase-3 records; YuNet finds a face in slightly more registration
photos than SCRFD.

#### Interpretation

- **The hypothesis is supported on every list.** The permissive YuNet + SFace
  pipeline misses measurably more genuine registration-vs-punch attempts than
  ArcFace R50 + SCRFD (H2a: +7.22 to +9.34 points), and the gap is larger on
  cross-quality than on same-quality matching (H2b: +5.93 to +8.02 points).
- **Both parts of the permissive pipeline contribute.**
  - Changing the recogniser on the same SCRFD crops (ArcFace → SFace) costs
    2.30–4.63 points on P1 and 0.32–0.39 points on P2.
  - Changing the detector for the same SFace model (SCRFD → YuNet crops) costs
    another 4.48–4.92 points on P1 and 0.80–0.98 points on P2.
  - For both changes, the gap-of-gaps confidence intervals exclude 0 (licence
    cost −1.99 to −4.25 points; detector choice +3.68 to +3.94 points),
    indicating that each change affects cross-quality matching more than
    same-quality matching.
- **The cleaning model matters for the size, not the direction.** The
  recogniser gap is smaller on the SFace-built list (−2.30) than on the
  ArcFace-built list (−4.57), as the circularity caveat predicts, but it
  remains below 0 on both.
- **Accuracy per CPU millisecond.** No single best pipeline: a choice trades
  roughly an order of magnitude in CPU time against a several-fold change in
  cross-quality miss rate.

#### Licence implications (stated carefully)

From the project's licence register (`04_DECISIONS.md`) and status file:

- **ArcFace R50 (`buffalo_l`)** is an InsightFace pretrained model: "non-commercial
  research purposes only"; commercial use needs a licence from InsightFace.
- **SCRFD** (detector, also from `buffalo_l`) is recorded as licensed for
  non-commercial research only.
- **SFace** (OpenCV Zoo) is recorded as Apache 2.0, and **YuNet** (OpenCV Zoo)
  as MIT.

Consequences for reading RQ2:

- Only **YuNet + SFace** consists entirely of components recorded as
  permissive.
- **SFace + SCRFD is not a permissive pipeline**, because its detector is
  research-only. The "licence cost" comparison isolates the effect of the
  recogniser's licence class on the same crops; it does not describe a
  deployable permissive pipeline.
- RQ2 therefore estimates, on this validation data, the accuracy given up by
  using only permissively licensed components (the full-pipelines comparison).
- These are summaries of the project's licence register, not legal advice.
  Any production or commercial use would need its own licence review.

#### Limitations specific to these results

1. **Cost figures are recorded medians, not a latency benchmark.**
   - Detector times come from the phase-3 alignment run (three workers, one
     thread each); recogniser times come from the phase-4 embedding run (one
     thread).
   - They exclude alignment, file reading and other overhead, and carry no
     confidence interval.
   - Phase 11 measures latency properly.
2. **Three pipelines only.** EdgeFace was deferred by the owner, and no other
   permissive detector or recogniser was tested. "Best accuracy per CPU
   millisecond" refers to these three.
3. **Cleaning circularity.**
   - The clean list was built by ArcFace, which can flatter ArcFace; the
     clean-sface list was built by SFace, which can flatter SFace.
   - The two clean lists provide complementary sensitivity checks, and both
     support the hypothesis.
   - Neither list is independent ground truth (§8, item 2).
4. **End to end only.** RQ2 reports the plan's end-to-end level, so detector
   failures count as misses. A comparison-level breakdown that excludes
   acquisition and enrolment failures is not part of this run.
5. **Validation only, not deployment evidence.** Pretrained models, one
   company's validation identities, thresholds set on the same split; the
   test split stays sealed until phase 11.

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
   registration timestamp is an unverified assumption: 9.4 % of raw
   probes predate their registration photo (§6.4, limitations 1–2).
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
| 3 | **Recorded as D-016** (acknowledged, unresolved): the meaning of the registration-photo timestamp is unknown. Evidence: 385 of 4,083 raw probes (9.4 %) predate it; no project document defines it. Confirmation from the attendance-system/data owner is a non-blocking follow-up | RQ4 interpretation (§6.4) |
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

- **Phase 7 complete (2026-11-15).**
- **Done (synthetic):** T1 plan · T2 core · T3 RQ1 · T4 RQ2 · T6 RQ4
  analysis and P4 builder · T8 CLI · T9 tests · the SFace sensitivity list.
- **Done (validation, 2026-11-14/15):** SFace clean list · P4 lists (T5) ·
  RQ1, RQ2 and RQ4 runs · RQ4 results recorded (§6.4: overall
  **inconclusive**; H4a supported; H4b not testable) · RQ1 results recorded
  (§6.5: overall **inconclusive**; ArcFace not supported on raw, inconclusive
  on both clean lists) · RQ2 results recorded (§6.6: overall **supported**;
  H2a and H2b supported on every list).
- **Open data limitation (non-blocking):** D-016: the meaning of the
  registration-photo timestamp is unknown. Confirmation from the
  attendance-system/data owner is a follow-up, not a prerequisite for phase 7
  completion; it is not externally verified.
- **Next after phase 7:** phase 8 (RQ3, quality study), which also depends
  only on phase 6, and phase 9 (learned components), which needs 7 and 8.
