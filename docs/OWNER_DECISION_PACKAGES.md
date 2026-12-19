# Owner decision packages (prepared 2026-12-15)

**Status: prepared by Claude Code for the owner's review. Nothing here is
decided, approved or in force.** Each recommendation is labelled and may be
rejected. A decision takes effect only when the owner records it (normally as a
decision row the owner commits). No package authorises any real-data operation
by itself: every run still needs its own preflight and the owner's explicit
approval for that run (A137). Delivery: all work stays in local commits; one
final push happens only after the whole project is complete and the owner
authorises it.

Execution depends on them in the order A → B → C → E; package D (Phase 10
rules) is best decided before R3, alongside C; F is independent but F1 can
affect everything downstream. R3's own decisions are named R3-D1 to R3-D5 so
they are not confused with package D.

---

## A. Governance and access logging

**The gap.** The governance rule is "every command reading private data appends a
line" (`06_GOVERNANCE.md`). It has one standing exception, a refused `forget`
(A120 F13). A108 also disclosed a one-off approved host read outside `access.log`
(the phase-7 reference `metrics.json`, `PHASE_09` §3).

Some host-side R0/R1 helpers already record their reads in the attempt's own log,
which is later appended:
- `r0_mounts.py` (action `fusion-embed-mounts`);
- `r0_abort.py`.

These read files in the private folder and append nothing of their own:

| Helper | What it reads | Has it run? |
|---|---|---|
| `r0_pair.py` (pair check) | two store `meta.json` files | not established (A137) |
| `r1_bind.py` in P2 mode (`r1-step.sh real bind`) | both stores' `vectors.npy` and `index.parquet` (hashed in full) and `meta.json`; the attempts' logs, `gate.json`, `result.json` and `APPENDING`/`APPENDED` markers; the appended block of `access.log`; the training configuration; stat-only checks of the training P1/P2 tables and feature files | not established (A137) |
| `r1_bind.py` in R1 mode, the host-side bind before R1's container starts | the same as P2 | no |
| `r1_bind.py --state` | `access.log` lines after the run's offset | no |
| `r0_append.py --verify` | the attempt's markers and log; `access.log` at the recorded offset | yes, for R0a and R0b (A131, A132) |
| `r0_gate.py` | the store and the inputs it re-derives; writes `gate.json` only | yes, for R0a and R0b |

These reads come from a read-only code review (Claude and an independent
reviewer), not a complete trace. A full trace of every
helper's reads is a safe task, and can be done before you decide.

### A1. A138: access-log exception for the R0 pair check

- **Decision:** approve the A138 draft (revised for review 2026-12-15), with
  your five review corrections, which have not reached Claude yet. Or fold it
  into A2.
- **Disclosure it already includes:** the pair check imports
  `bharatface.studies.fusion` through the `.venv` without A119's manifest check
  at run time (the accepted W-4 risk; pair-check clarification).
- **Authorises:** the exception only. The run stays gated (B1).

### A2. One rule for read-only host preflight helpers (covers A1)

- **Decision:** how the helpers in the table are treated under the rule.
- **Choices:**
  - (a) **one record covering all of them.** Conditions: a read-only check of
    store or attempt metadata and file hashes; no person-level output; nothing
    written except each helper's own documented output (`gate.json`, the
    binding result line). Every run is recorded in a later decision row. The
    record also discloses the past `--verify` and gate runs for R0a and R0b.
  - (b) **one exception per helper,** each scoped like A138.
  - (c) **the helpers append aggregate lines themselves.** This is a code change
    in `ops/r0`, then a new manifest.
- **Note:** routing P2 through R1 instead would not help. R1 mode runs the same
  host-side `bind()` before the container starts.
- *Recommendation (Claude, may be rejected):* (a), with A138's conditions
  carried over for the pair check. It covers the past runs honestly in one place.
- **Authorises:** nothing to run.

## B. Phase 9 real-data approvals (A130 order)

Each needs its own preflight and approval for that run. Approving one does not
approve the next.

| # | Operation | Precondition | Command or reference |
|---|---|---|---|
| B1 | Pair check (one run) | A1 or A2 recorded | the hardened command in the pair-check clarification: `cd / && /usr/bin/env -i LC_ALL=C <repo>/.venv/bin/python -I -B -X pycache_prefix=/proc/bf-no-pycache --check-hash-based-pycs always <repo>/ops/r0/r0_pair.py "$HOME/bharatface-private"`, or the documented §14.10 form (the owner chooses; that form lacks the bytecode flags and clean environment, see the note of 2026-12-19 below the `PHASE_09` §14.10 table) |
| B2 | P2, the binding check | B1 passed; A2 decided; `LD_LIBRARY_PATH` unset | `R0_IMAGE_ID=… R0_APPROVED_MANIFEST=… R1_ATTEMPTS=… bash ops/r0/r1-step.sh real bind`; the four store hashes are typed from the phone note at hidden prompts (A132, A135) |
| B3 | Create `fusion/` | B2 passed | `umask 077; mkdir -m 700 "$HOME/bharatface-private/fusion"` (`PHASE_09` §14.11) |
| B4 | R1, the training-only fit | B3 done | `r1-step.sh real` (`PHASE_09` §14.11) |

- *Recommendation (Claude, may be rejected):* approve B1 with the hardened
  command. Approve each later step only after its predecessor's result has been
  recorded in a decision row.

---

## C. R2 and R3 research decisions (after R1)

### C1. R2: the deferred projection step (`PHASE_09` §14.5)

- **Decision:** how the validation-size dependency of the frozen precision
  projection is resolved before the appendix is frozen.
- **Why it matters:** the projection needs "validation people"
  (`plan_rq6.yaml`, `precision_projection`), which R1 must not read. `study
  rq6` refuses until the appendix is complete. The projection rule itself is
  unchanged.
- **Choices:**
  - (a) **interpret "validation people" as the whole validation split's number
    of people, 357,** already recorded in the repository (`PHASE_02` §6.4). RQ3
    did the same (`plan_rq3.yaml` appendix: "the only input from the validation
    split is its number of people (357, from splits.parquet); no validation
    image, score or outcome was read"). No new private read. **This is a new
    owner decision, not only a precedent:** A110 listed "the validation size
    357" among the inputs rejected *for R1*, and §14.5 requires a separately
    approved step to resolve the dependency. The bias is generous in direction,
    but its size is unquantified for RQ6. RQ6's training side is population M per
    list (`training_people`, `studies/fusion.py`). RQ3 used each training
    comparison population and recorded about 1–3 %; that figure does not carry
    over.
  - (b) **a separately approved, counts-only read** of the validation lists'
    people per pipeline and decide list. This is an interpretation too: the
    frozen rule does not say "per list". It is a new read of validation metadata
    before R3.
  - Also needed whichever is chosen: whether 357 still holds after any
    erasure (`forget` changes the lists), and how the projection is written when
    a training people count is reported as "<10".
  - (c) **leave the projection training-side only.** This needs a plan
    amendment, because the frozen rule projects to validation.
- *Recommendation (Claude, may be rejected):* (a). It reuses a value already
  recorded, adds no read of the validation split, and matches how RQ3 was done.
  The appendix would state the interpretation and that the bias is unquantified.
- **Authorises:** the appendix completion method only. R2's appendix review and
  its hash pin remain owner steps; the pin is part of R3-D5's re-approval.

### C2. R3 decisions R3-D1 to R3-D5 (stated in an earlier session; recorded here)

| # | Decision | Choices | *Recommendation (Claude, may be rejected)* |
|---|---|---|---|
| R3-D1 | W-6 (A121): the phase-7 RQ1 reference run's bootstrap and seed provenance | (a) resolve from evidence, which is a separately approved read of that run's own record; (b) rely on the fail-closed reproduction gate, as A121 allows, recorded before R3. Under (b), if the reference run did use an override, the gate refuses for good: it takes replicates and seed from the reference file itself (`studies/fusion.py`). A retry needs "no rule change" (R3-D2), so RQ6 would stay blocked until a plan amendment | (b), plus any evidence (a) yields if you approve that read |
| R3-D2 | What uses up the single R3 run | (a) the run counts as used once any RQ6 quantity is computed (after the gate; `evaluate_list` in `studies/fusion.py`); refusals before that point (input checks, gate mismatch) are recorded and do not use it, and any retry still needs a recorded cause, no rule change and fresh approval; (b) any started run counts (stricter) | (a), unless you prefer (b) |
| R3-D3 | Test-split rows in the shared stores | The shared stores' `index.parquet` holds pseudonymous IDs for every split, and the shared `vectors.npy` holds test-row vectors too: phase 4 embedded the whole research set (`select_items`, scope `research`, `vision/embedding.py`), and the research set spans every split (its 1,794 registrations are all registrations, `PHASE_02` §6.5). R3 would mount both read-only and never use test rows. (a) accept and disclose both; (b) build validation-only copies first (a new step that itself reads the full stores) | (a), disclosed in the RQ6 report, with host-side hashing of the mounted stores (R3-D4) |
| R3-D4 | The R3 route | (a) a new `ops/r0/r3-step.sh` modelled on `r1-step.sh`: A119 preflight, inputs hashed on the host and recorded, read-only mounts of exactly the traced inputs, R1's create-then-start lifecycle, stub tests and a synthetic rehearsal; (b) any other route needs its own design | (a); `make lab CMD="study rq6"` stays not authorised (`PHASE_09` §13.5) |
| R3-D5 | One combined re-approval | the appendix hash pin, the `plan_rq6.yaml` embedding-source amendment and `r3-step.sh` all change manifest-covered files. The order matters: first the plan amendment (it changes `PLAN_SHA256`, and it must keep the `training_config` pin that `load_model` checks), then the appendix naming the new plan hash (R1's proposal records the pre-amendment hash), then the `APPENDIX_SHA256` pin. (a) one A119-style re-approval for all three after R1 (new manifest, a new off-machine anchor, a new row; anchor entered by hidden input); (b) separate re-approvals | (a) |

- **Authorises:** the design. Claude would then build `r3-step.sh` and its
  tests on synthetic data. The plan amendment, the re-approval and the single
  R3 run each stay separately gated.

---

## D. Phase 10 decisions (`PHASE_10_11_PROPOSAL.md` §1)

Best decided **before R3 runs**, because the development plan's rule is "fixed
before any result is seen".

| # | Decision | Choices | *Recommendation (Claude, may be rejected)* |
|---|---|---|---|
| P10-1 | The threshold for condition 3 ("enough" train identities with ≥ 5 usable photos) | a number you set, or a rule (for example, enough for a stated fine-tuning method) | set a number now; Claude can propose one with reasoning if you ask |
| P10-2 | How the condition-3 count is produced, and what "usable" means | (a) counts-only read of the train catalogue (approved step); (b) from existing alignment records, if they suffice | define "usable" first (aligned, not excluded by noise cleaning), then (a) |
| P10-3 | The optional condition-1 target | set one, or record "no target" | record "no target" explicitly, matching `PHASE_09` §8 |
| P10-4 | Condition 4's route | define a CPU feasibility test, or record that B2 (Kaggle) stays unauthorised | decide only if conditions 1–3 hold |
| P10-5 | The clean-list dependency | settled by F1 below | — |

- **Authorises:** the rule only. Phase 10's decision document is written from
  R3's report.

---

## E. Phase 11 decisions (`PHASE_11_PLAN_DRAFT.md` §10)

P11-1 to P11-11 are listed there with options:
- **P11-1:** the final pipeline;
- **P11-2:** licences;
- **P11-3:** INT8;
- **P11-4:** parity tolerance;
- **P11-5:** pre-registration;
- **P11-6:** the opening runner;
- **P11-7:** latency and memory;
- **P11-8:** test-list building;
- **P11-9:** threshold source;
- **P11-10:** raw or clean lists;
- **P11-11:** scope of the standing authorisation.

Four can be answered now, independently of results:
- **P11-7:** the measurement set-up.
- **P11-4:** the parity metric. Its tolerance should be fixed before any export.
- **P11-9:** the threshold source (val or train) and the FMR. Test is excluded by rule.
- **P11-11.**

The rest depend on phase 10. Answering P11-7 would let Claude build the
latency and memory harness on synthetic input outside the code manifest.

- **Authorises:** nothing on test. The plan is frozen only once all answers are
  recorded, and the single opening needs its own approval.

---

## F. Earlier phases (independent of A–E)

| # | Decision | Why it matters |
|---|---|---|
| F1 | **Phase 6/7 status.** `PHASE_06` says it is waiting for your review, but phase 7's code refuses unless the clean lists are `final`, and `PHASE_07` records real runs. Confirm whether the review was completed and the lists frozen, and when. | R3 and phase 10 depend on the frozen clean lists. If they are not final, RQ6's inputs are not valid. |
| F2 | Phase-2 open questions 1–7 (`07_STATUS.md`): the two uncertain folders, the automatic data decisions, the `discovery` folder permissions, D-013, D-014, the excluded local env files | data provenance for the final report |
| F3 | Whether commit `bd7843b` was the owner's | the provenance record |
| F4 | Whether the out-of-date progress table in `08_DEVELOPMENT_PLAN.md` (an approved document) may be corrected by a dated note | documentation consistency |

---

## G. Decisions raised by the pre-completion audit (2026-12-19)

The audit was read-only: seven independent reviewers, each finding checked by
two skeptics, plus a completeness critic. It confirmed 38 findings, all listed
in the dashboard. Most are fixed on `main` (documentation, CI, the review app)
or prepared on the local branch `manifest-changeset-1` (code covered by the
manifest). The items below are yours, because each changes a research procedure,
a policy or the public record.

| # | Decision | Why it matters | Choices | *Recommendation (Claude, may be rejected)* |
|---|---|---|---|---|
| G1 | **Merge `manifest-changeset-1`** (fixes to code the A136 manifest covers) | Any merge changes the manifest, so every real step refuses until you approve a new one | (a) merge with the R3-D5 re-approval, as one new manifest; (b) merge now, with a separate re-approval before the pair check; (c) reject some or all of it | (a), unless you want the export and erasure fixes before any real step |
| G2 | **The RQ6 verdict across lists** (`studies/fusion.py`). The code combines H6a and H6b within each list, then requires both clean lists to agree. The frozen rows `h6a_fusion.not_supported` and `h6b_calibration.not_supported` say "on either decide list". | The two readings give different verdicts when the lists disagree. This must be fixed before R3, while no result has been seen. | (a) implement the rows as frozen: per hypothesis, supported if every decide list supports it, not supported if either list does not, otherwise inconclusive; (b) record that `verdict.lists` ("a verdict stands only if both decide lists give it") overrides the "either" rows | (a): it is the more specific frozen text. Either way, record it before R3 |
| G3 | **Frozen descriptive outputs not produced** (`studies/fusion.py`): C1 invariance on P2 and at comparison level; population F; comparison-level failure counts; the P2 Cllr_cal interval; exp(η) quantiles | The frozen plan lists them as reported | (a) implement them on the branch before R3; (b) record a decision dropping them | (a) |
| G4 | **Owner review verdicts can withdraw exclusions they should keep** (`noise/clean.py`): exclusion reasons are overwritten, so "different people" and "contains other person" verdicts can remove a photo's other exclusion reasons | It affects how the frozen clean lists were or will be built. This is linked to F1. | (a) fix the logic, and check whether any frozen list was affected (needs a counts-only read of the review decisions); (b) record it as a known limitation | (a), after F1 is answered |
| G5 | **Erasure does not survive a rebuild** (`privacy/forget.py`, `data/catalog.py`): a catalogue rebuild brings an erased person back, because no record of who was erased is kept | It makes the erasure promise in `PHASE_02` and the governance document untrue | (a) a private tombstone of erased people (keyed digests), which rebuilds refuse or drop; (b) document that erasure must be repeated after any rebuild | (a). The documentation is corrected meanwhile |
| G6 | **`split` silently overwrites the frozen `splits.parquet`** (`cli_data.py`) | Re-running it after a batch change could move people between train, validation and test, which breaks the sealed test split | (a) refuse to overwrite a frozen split without an explicit owner flag; (b) document only | (a), on the branch |
| G7 | **image_id is an unkeyed hash of the file path** (`data/hashing.py`) | Anyone holding the raw file listing can link image_ids to files. Changing the scheme would invalidate the frozen protocol hashes. | (a) keep it, and treat every table carrying image_id as identifying (now documented); (b) change it to a keyed hash at the next full rebuild | (a) now, (b) only if a rebuild ever happens |
| G8 | **The test split is not unseen.** Phase 0's discovery embedded images before the split existed, and phases 3–4 aligned and embedded the whole research set, including test identities. It was never scored as test, and never read as test. | The Phase 11 plan and the model card must not claim the test images were never processed | (a) disclose it in the Phase 11 plan and model card ("processed for alignment and embedding; never evaluated or read as test"); (b) treat it as disqualifying and choose another held-out set | (a) |
| G9 | **A134's committed home path.** Decision row A134, in local commit `9aaa5a4` (not yet pushed), contains an absolute path that includes this computer's account name | The final push would publish it. Your rule is that history is not rewritten. | (a) accept it, and fix the current text in a new commit (history keeps it); (b) authorise a one-time local history edit of unpushed commits before the final push (your explicit decision) | (a), unless the account name is sensitive to you |
| G10 | **Web container egress** (`compose.yaml`): the Vite proxy that carries the review password, the session cookie and the crops has internet access | A compromised npm dependency could send them out | (a) a no-egress network for `web`, verified with a container egress probe; (b) serve a pre-built static bundle; (c) accept for localhost-only use | (a) or (b); both need a Docker check you approve |
| G11 | **Image reproducibility** (Dockerfiles, `requirements.lock`): base images pinned by tag only, no hashes in the lock file | The approved image cannot be rebuilt exactly. If it is lost, real steps stop until you approve a new image. | (a) pin base images by digest and add lock hashes (needs network access to fetch the digests and hashes, which you approve); (b) keep a `docker save` archive of the approved image in the private folder; (c) both | (c) |
| G12 | **Start Phases 12–17?** Enrolment service, volunteer test, dashboard, demo, report writer, archival | Each phase header shows that a phase starts only on your approval. Phase 12 depends on Phase 11's model. | (a) approve synthetic-only groundwork for phases 12, 14 and 15 now, in `backend/` and `frontend/`, outside the manifest; (b) wait for Phase 11 | (b) for 12; (a) is possible for 14 and 15's synthetic demo, if you want progress there |

---

## Suggested order

1. A1 and A2 together; F1 (it can change everything downstream); G2, G3 and G6
   (they must be settled before R3); G9 before the final push.
2. B1, then B2, B3 and B4, one at a time.
3. C1 and R3-D1 to R3-D5 together, ideally with package D (P10-1 to P10-3)
   and E's four independent items.
4. After R3: phase 10, then E's remaining items, then the single test opening.
