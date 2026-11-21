# Project review — BharatFace-1800, 2026-11-19

A whole-project review of condition, quality and direction: what is built, how
good it is, how much remains, and what to do next. Written for the project
owner as a private record; it is not part of the frozen research record and
changes no plan, decision or result.

**Review scope.** Read-only inspection of code, tests, architecture and
documentation. No file was changed, no private employee data, validation or
test data was opened, no real-data experiment was run, and no frozen plan or
decision was altered.

| | |
|---|---|
| Reviewer roles | project reviewer · data-science lead · AI/ML engineer · architect · benchmarking · project manager · QA and security |
| Verified today | 661 Python tests pass · Ruff lint and format clean · privacy guard `--tree` 0 findings on 203 files · 0 TODO/FIXME/HACK markers in source |
| Not re-verified | every real-data result below (RQ1, RQ2, RQ3, RQ4, phase 4 benchmark, phase 6 audit). These are **documented in the phase records**; re-checking them would need private data |
| Could not check | Git state (no Git command was run), so uncommitted work is not quantified |

**How progress was calculated.** Phase weights are the planned-effort days in
`08_DEVELOPMENT_PLAN.md` §5 (about 67 days over 17 phases), not a guess. A
phase counts as complete only when its deliverable ran on real data and its
result is recorded. Phase 9 is counted at 60 % (plan frozen and code built and
tested, no real-data step run). Phases 14 and 15 are counted at their small
built fractions. Optional phases 5 and 16 are included in the denominator.

---

## 1. Completion overview

```
Overall project (17 phases, ~67 planned days)   ############............  53%
Research core (phases 1-9)                      ######################..  93%
Product and delivery (phases 10-17)             #.......................   4%
```

| | Status |
|---|---|
| **Built** | about 32,900 lines: 15,200 library · 8,055 tests · 7,018 documentation · 2,032 frontend · 598 backend |
| **Completed** | data layer, alignment, embeddings, pretrained benchmark, noise audit and review app, RQ1/RQ2/RQ4, RQ3 — all run on real validation data and recorded |
| **In progress** | phase 9 (RQ6): plan frozen (A108), code built and tested on synthetic data; **no real-data run yet** |
| **Blocked** | RQ6 steps R0/R1 — blocked by the validation-isolation rule: many planning rounds, no runs (see §6) |
| **Not started** | phases 10–17: fine-tuning decision, model export, **the single sealed test evaluation**, enrolment service, full dashboard, public demo, archival |

---

## 2. Phase progress

| # | Phase | Progress | State |
|---|---|---|---|
| 1 | Foundation | `##########` | Complete |
| 2 | Data layer | `##########` | Complete (three minor owner decisions open, none blocking) |
| 3 | Face alignment | `##########` | Complete |
| 4 | Embeddings and benchmark | `##########` | Complete — validation benchmark recorded |
| 5 | Public-data sanity check | `..........` | **Skipped** (optional) |
| 6 | Noise audit and review app | `##########` | Complete — exclusion lists are final; the phase document's status line is stale |
| 7 | Core studies RQ1/RQ2/RQ4 | `##########` | Complete — verdicts recorded |
| 8 | Quality study RQ3 | `##########` | Complete — inconclusive, reported honestly |
| 9 | RQ6 learned components | `######....` | 9.0 frozen, 9.1 code done; R0–R3 pending |
| 10 | Fine-tuning decision | `..........` | Not started |
| 11 | **Export and sealed test evaluation** | `..........` | Not started — *this is the deliverable* |
| 12 | Enrolment service | `..........` | Not started |
| 13 | Family generalisation test | `..........` | Not started |
| 14 | Full dashboard | `#.........` | Review page and overview only |
| 15 | Public demo | `#.........` | Demo build configuration exists |
| 16 | LLM report writer | `..........` | Optional |
| 17 | Archival | `..........` | Not started |

---

## 3. Quality assessment

| Module | Lines | Tests | Grade | Note |
|---|---|---|---|---|
| `privacy/` | 991 | 53 | **Excellent** | Keyed HMAC, export gate with known-identifier matching, `forget` across 20+ tables; F1, F3 and F4 all fixed and verified |
| Frozen-plan machinery | ~150 | 20+ | **Excellent** | Plan hash pinned in code; the code refuses to run if the plan changed. Rare discipline |
| `metrics/verification.py` | 267 | 18 | **Excellent** | Two independent evaluation paths cross-checked; millions of comparisons × 1,000 replicates in seconds |
| `fusion/model.py` | 177 | 12 | **Excellent** | Exact Hessian verified against finite differences; damped Newton; two-sided separation rule |
| `metrics/calibration.py` | 142 | 18 | **Excellent** | Exact Cllr_min; run compression proven equivalent and tested to 2.2e-16 |
| `studies/` (RQ1–RQ4) | 3,590 | 26 | **Good** | Clear verdict logic, cross-list rule, paired bootstrap |
| `quality/` (RQ3) | 1,018 | 43 | **Good** | Leakage-safe cross-validation; order-independent error-versus-discard curve |
| `data/`, `vision/` | 3,900 | 95 | **Good** | Resumable, memory-bounded, staged hashing |
| `noise/` (RQ5) | 1,282 | 24 | **Good** | Two independent cleaners break circularity |
| `studies/fusion.py` | 642 | 22 | **Average** | Correct and 92 % covered, but one module does fitting, evaluation and reporting. Should be split |
| `backend/` | 598 | 21 | **Average** | Minimal and correct; review routes only |
| `frontend/` | 2,032 | 35 | **Average** | Review page is solid; no study or benchmark pages yet |
| Documentation accuracy | 7,018 | — | **Weak** | `07_STATUS.md` header dated 2026-11-14; backend reports `CURRENT_PHASE = 4`; the phase 6 document still says "waiting for the owner's review" although its exclusion lists are final and phases 7–8 ran on them |

---

## 4. Top achievements

| # | What was solved | Why it is hard |
|---|---|---|
| 1 | **Pre-registration enforced by hash.** The analysis plan's SHA-256 is pinned in code; any later change leaves a visible trail (A106 records a re-freeze) | Very few applied projects do this. It makes quietly changing an analysis after seeing results structurally impossible |
| 2 | **Identity bootstrap at scale** — 1,000 replicates over millions of comparisons, after the float32 search bottleneck was found and fixed | A naive implementation would take hours per study |
| 3 | **Circularity broken with two cleaners** (ArcFace and SFace), with a verdict standing only if both agree | An audit model can flatter itself; most work misses this entirely |
| 4 | **Privacy that holds under audit** — 203 files guarded with 0 findings, pseudonymous identifiers never leave the private folder, `forget` genuinely erases | Three real defects (F1 regex, F3 CI ordering, F4 identifier exposure) were found and fixed |
| 5 | **Exact Cllr_min via a convex-minorant argument**, verified on 407 generated cases | Genuine applied mathematics, not a library call |
| 6 | **The two-sided separation defect** — the earlier one-sided check reported false convergence at a slope of −221 | A real statistical bug, caught before it produced any number |
| 7 | **Inconclusive results reported as inconclusive** (RQ1 and RQ3) | The hardest discipline in research, and the clearest sign of integrity here |

---

## 5. Important pending work

| Priority | Work | Why it matters |
|---|---|---|
| **P0** | Unblock RQ6 R0/R1 | Many planning rounds, no runs. Phase 9 is the last research phase |
| **P0** | Fix documentation drift (status document, `CURRENT_PHASE`, phase 6 status line) | The project's own documents misstate its state, so any reader is misled |
| **P0** | Commit the work and tag the phase 9 state | A large amount of reviewed change is uncommitted |
| **P1** | Phase 11: model export and the **single sealed test evaluation** | This is the scientific payoff. Everything so far is preparation |
| **P2** | Phase 5 harness validation | Cheap credibility: proves the metrics reproduce a published figure |
| **P3** | Phases 12 and 14: enrolment service and dashboard | Portfolio value rather than research value |

---

## 6. Weaknesses

| Severity | Issue |
|---|---|
| **Critical (research)** | **Statistical power.** ArcFace's clean-list failures sit in very few people (about 5–7 projected on validation). RQ1 and RQ3 were inconclusive, and RQ6 for ArcFace is projected not estimable. The project risks "the data cannot tell" as its headline for the primary model |
| **Critical (process)** | **The isolation rule now costs more than it protects** — see the note below. This is the most important finding in this review |
| **Major** | **Cleaning may remove the hard cases.** In RQ3 the quality signal disappeared after cleaning, which suggests the cleaners also drop difficult genuine photos, so the clean population may understate real-world difficulty. Never investigated |
| **Major** | **The evaluation harness was never externally validated** (phase 5 skipped). No published result has been reproduced |
| **Major** | **R3 compliance is unresolved.** The phase 7 reproduction gate needs the shared embedding stores. If validation must also be re-embedded, last-bit differences could fail the gate and block the study |
| Moderate | Validation is reused by RQ1–RQ4, RQ3, RQ6 and the phase 10 decision. Only the phase 11 test split is independent |
| Moderate | Documentation drift in three known places (§3) |
| Moderate | The lab Docker image predates phase 8, so every real step needs the read-only source workaround |
| Minor | The 11-hour phase 7 RQ1 runtime was never explained; run folders are named to the second, so two runs in one second collide (it fails safely) |
| Minor | `studies/fusion.py` should be split into fitting, evaluation and reporting |

### The isolation-rule finding

The rule that R0 and R1 must not touch validation or test **metadata** is
stricter than the standard under which the project's **already-published
results** were produced. RQ1, RQ2, RQ4 and RQ3 all read the shared embedding
stores, whose index lists every split's image identifiers. Therefore:

- applying the strict rule to R1 does not improve the privacy of anything
  already reported;
- it costs: re-embedding about 10,700 images, roughly 900 bind mounts, a new
  configuration file, a plan re-freeze and new code paths, none of it exercised
  on real data;
- it adds a new scientific risk: if ArcFace re-embedding is not bit-identical
  to phase 4, R1 refuses by design and the work is blocked again;
- it may make R3 impossible without breaking the phase 7 reproduction gate.

**Recommendation.** Keep the strict rule where it matters — never read
validation scores, labels, outcomes or features before the one-shot run — and
accept reading the shared store index for row lookup, exactly as phases 7 and 8
did. R1 could then run under the already-approved plan `8eff9330…` with no
amendment, no re-embedding and no new risk, with the index read disclosed as a
limitation. Keeping the strict rule instead means buying marginal privacy with
weeks of schedule and a real chance of blocking R3.

---

## 7. Project health

| Dimension | Rating | Verdict |
|---|---|---|
| Architecture | 5/5 | Clean layering, no circular dependencies, no TODO markers, every real-data path gated. Professional |
| Research methodology | 5/5 | Pre-registered, hash-frozen, identity-grouped, paired, two cleaners, honest nulls. Better than much published work |
| Implementation quality | 4/5 | 661 tests, 95 % coverage on the newest code, lint and privacy guard clean. One oversized module |
| Privacy and security | 5/5 | Audited (F1–F14); three real defects fixed and verified |
| Documentation | 3/5 | Exceptionally thorough but drifting out of date |
| Delivery and schedule | 2/5 | The research spine is nearly done; nothing is shippable yet. The planning-to-execution ratio has inverted |

**Bottom line.** The engineering and the science are genuinely strong, stronger
than typical industry work. The risk is not quality. It is that rigour has
started to outrun delivery: phase 9 has consumed many planning rounds without a
single real run, while phase 11, the phase that produces the headline result,
has not started.

---

## 8. Next direction, in priority order

| # | Action | Effort |
|---|---|---|
| 1 | **Decide the isolation trade-off**: relax to the phase 7/8 precedent (recommended) or approve the amendment. Nothing else moves until this is settled | one decision |
| 2 | **Run R1** (`fusion fit --split train`; *amended 2026-11-20:* only through `ops/r0/r1-step.sh real`, PHASE_09 §14.11, never `make lab`), review the appendix proposal (R2), resolve the deferred validation-size step, then **run R3 once** | 2–3 days |
| 3 | **Fix the documentation drift**: status document, `CURRENT_PHASE` 4 → 9, phase 6 status line | 30 minutes |
| 4 | **Commit everything** and tag the phase 9 state | 15 minutes |
| 5 | **Write the phase 10 decision** — likely "not justified", since ArcFace shows no measurable gap. Record it and move on rather than fine-tuning | half a day |
| 6 | **Phase 11: export and the sealed test evaluation.** This is the result. Protect the test split until this moment | 4 days |
| 7 | Optional before step 6: **phase 5 harness validation**, reproducing one published figure. Cheap, large credibility gain | 2 days |
| 8 | Then phase 12 (service) and phase 14 (dashboard) for portfolio value | about 11 days |

**In one sentence.** You have built a rigorous, privacy-safe research platform
that is about 93 % through its science and 4 % through its delivery, so stop
planning phase 9, run it, and get to the sealed test evaluation that makes the
whole thing count.
