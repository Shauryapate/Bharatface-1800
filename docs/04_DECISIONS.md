# 04 — Decisions and licence register

## Licence register

Checked on the project pages on 2026-11-11. "Research only" is acceptable for
this project (non-commercial research) and blocks any commercial reuse.

| Component | Licence found | Class | Use here |
|---|---|---|---|
| InsightFace code | MIT | permissive | yes |
| InsightFace pretrained models (`buffalo_l` etc.) | "non-commercial research purposes only"; commercial use needs a licence from InsightFace | research only | baseline model |
| OpenCV Zoo YuNet (detector) | MIT | permissive | detector comparison |
| OpenCV Zoo SFace (recognition) | Apache 2.0 (LICENSE file re-read 2026-11-12) | permissive | permissive baseline; downloaded in phase 4 with owner approval, hash from OpenCV's LFS pointer |
| dlib face recognition model | repository is CC0; the 68-point landmark model is excluded from commercial use | permissive (recognition model) | optional third model |
| EdgeFace repository | BSD 3-Clause | permissive (code) | candidate small model; **deferred** (owner, 2026-11-12): PyTorch weights, weight terms unchecked |
| AdaFace repository | MIT; weights trained on MS1M, WebFace and similar research datasets | code permissive, weights unclear | candidate; needs PyTorch, so low priority |
| OFIQ (face image quality, ISO/IEC 29794-5 reference) | MIT for the code; bundled models have separate licence files | to check at build | stretch comparison for RQ3 |
| LFW (public sanity dataset) | original licence no longer on the official site; terms unclear | unclear | user downloads it; nothing redistributed |
| DigiFace-1M (synthetic faces) | "non-commercial research"; full text not read | research only | fallback public dataset |
| ONNX Runtime 1.31.1 (added phase 3) | MIT | permissive | inference engine for SCRFD |
| Astronaut photo, scikit-image v0.24.0 (added phase 3) | public domain (NASA photograph) | permissive | detector smoke tests only; never committed |

Open licence items: EdgeFace weights, OFIQ bundled models, DigiFace-1M full
text, and whichever local LLM is chosen later.

## Decision log

| ID | Decision | Reason | Alternative rejected |
|---|---|---|---|
| A1 | Detect and align every image once; store 112×112 crops; run each recognition model on crops | Detection dominates CPU cost; this makes multi-model comparison affordable | Full pipeline per model: about 16 hours each |
| A2 | Separate project from PunchGuard-AI; port its tested pieces (catalogue parsing, padded retry, thread pinning, checkpointing) | Different purpose and audience; avoids coupling research code to an application | One merged repository |
| A3 | Baseline model is `buffalo_l` | Strong, already validated on this data, allowed for non-commercial research | — |
| A4 | Permissive comparison pipeline is YuNet + SFace | Both verified permissive, both ONNX, both small | dlib alone: older and weaker |
| A5 | ONNX Runtime on CPU, one thread per process, at most 4 processes | Measured: default threading was 14× slower; each process uses about 1 GB | PyTorch runtime: larger install, no benefit for inference |
| A6 | Embeddings as float16 memory-mapped arrays; tables as Parquet; queries with DuckDB | No server, low memory, 52,881 × 512 float16 is about 54 MB per model | PostgreSQL + pgvector: unnecessary at this size |
| A7 | No vector index (FAISS) | A 1,000-identity gallery is a single small matrix product | FAISS: only useful far beyond this scale |
| A8 | Learned components use scikit-learn and NumPy on frozen embeddings | Trains in seconds on CPU | PyTorch only if a projection head in RQ6 needs it |
| A9 | Identity-disjoint 60/40 dev/test split by keyed hash | Stable when data changes; prevents identity leakage | Random image-level split: leaks identities |
| A10 | Confidence intervals by bootstrap over identities | Pairs from one person are correlated | Pair-level bootstrap: intervals too narrow |
| A11 | Pseudonymise IDs at ingest with HMAC | Real IDs never reach outputs | Plain hash: reversible by enumeration of ID numbers |
| A12 | Public sanity check on a user-downloaded public dataset | Lets others verify the code without private data | Publishing any private sample |
| A13 | Experiment tracking with plain run folders (config, git commit, data hash, metrics JSON) first; MLflow local store only if run count makes folders unwieldy | Fewest moving parts | MLflow from day one |
| A14 | GenAI is optional, last, local only | It adds nothing to the research claims; paid APIs are excluded by the brief | Building the project around an LLM |
| A15 | No demographic attribute inference | No labels; inferring them from faces is unreliable and a privacy harm | Running an age/gender classifier |

Decisions are revisited at each phase gate; changes are appended, not edited.

### Revision 2 additions (2026-11-11)

| ID | Decision | Reason | Alternative rejected |
|---|---|---|---|
| A5b | At most 3 worker processes, 4 GB memory limit, raised only after measurement | Owner decision | 4 workers / 8 GB (A5) |
| A9b | Split train 50 / val 20 / test 30 by identity | Training is now in scope, so a separate training split is needed | 60/40 dev/test (A9) |
| A16 | Deduplicate by file content hash; a duplicate batch is skipped and logged, never deleted | One batch exists twice, byte for byte | Dropping folders by name |
| A17 | Align all 52,881 eligible images; run experiments on the ~21.8k research set | Owner requires full processing; the research protocols use at most 24 punches per identity | Aligning only the research set |
| A18 | Registration photos read from both `registration/` and `registered_image/` | 797 registrations were missed by the first ingest | — |
| A19 | Fine-tune only under the pre-stated rule in plan §7 | Avoid tuning effort with no measured need | Fine-tuning by default |
| A20 | Cloud GPU (Kaggle) only after written external-processing authorisation (B2); private dataset and notebook; outputs deleted | Owner and governance requirement | Uploading by default |
| A21 | Export the chosen model to ONNX, INT8 only if accuracy holds on val | Fast CPU inference on Ubuntu | Shipping the training framework |
| A22 | Enrolment = adding templates to a gallery; model weights never change | Requirement R4 | Retraining per new user |
| A23 | No licence file; private-project notice instead | Owner decision | MIT (proposed earlier) |
| A24 | Claude Code never opens employee images and only sees aggregate output from private runs | Claude Code is an online service; governance rule 1 | Inspecting faces through the assistant |
| A25 | Open-set probes come from held-out identities, not unregistered ones | Only 3 identities lack a registration photo | Natural non-mated probes (dropped) |

### Revision 3 additions (2026-11-11)

| ID | Decision | Reason | Alternative rejected |
|---|---|---|---|
| A16b | Uncertain folders get a catalogue status (`suspected_duplicate`, `under_inspection`); never deleted or permanently excluded; decisions logged in `DATA_DECISION_LOG.md` | Owner decision Q-D | Skipping the duplicate batch outright (A16) |
| A26 | Rootless Docker via Docker's official `docker-ce-rootless-extras` only, side by side with Ubuntu's `docker.io` | `docker-ce` conflicts with `docker.io`, which the MoneyLens project uses; the add-on needs neither | Full `docker-ce` switch (kept as fallback B) |
| A27 | After rootless setup, the default Docker context goes back to `default`; BharatFace selects `rootless` in its Makefile | The setup tool switches the default context, which would redirect MoneyLens | Leaving the context switched |
| A28 | FastAPI backend and a separate HTML/CSS/JavaScript frontend (Vite, ECharts, Lucide, self-hosted Inter); OpenAPI is the contract | Owner decision Q-B; redesignable UI | Streamlit; server-rendered templates |
| A29 | Private and demo backends are separate entrypoints; the demo does not import private routers | Separation enforced in code, not only in configuration | One app with a mode flag |
| A30 | Public demo uses synthetic data and synthetic embeddings, no face images, no visitor uploads | No private data online; no collection of visitors' biometric data | Live face uploads in the demo |
| A31 | Demo frontend on Vercel, demo API on Render, free tiers, deployed only with explicit approval; limits and terms checked at deploy time | Owner requirement F4, F9, F10 | Paid hosting |
| A32 | Alignment in two stages: research set (3a), remaining images (3b) | Owner decision Q-A | One 25-hour job |

### Phase 1 additions (2026-11-11)

| ID | Decision | Reason | Alternative rejected |
|---|---|---|---|
| A33 | Containers run as container root under **rootless** Docker | In rootless mode container root is the unprivileged host user, so files written to bind mounts belong to the owner; a non-root container user maps to a subordinate UID and produces files the owner cannot easily manage. Hardening instead: read-only root filesystem, all capabilities dropped, no-new-privileges, no network for data jobs | Non-root user inside the image (planned in rev. 3 §8) |
| A34 | Rootless dry run done unprivileged: apt run as the normal user against copied package lists | Gives the owner a real dry-run result before any `sudo` | Asking the owner to add the repository first just to see the dry run |
| A35 | Privacy guard is standard-library only and fails closed | The Git hook must run with any Python and must block the commit if it cannot check | A guard depending on project packages |
| A36 | Employee IDs are detected by HMAC digests kept in the private folder, never stored in the repository | Lets the guard recognise real IDs without the repository containing them | A plain ID list in the repo |
| A37 | ECharts is added in the first phase that draws a chart (phase 4) | Phase 1 has no data to chart; avoids shipping unused code | Installing it now |


### Phase 1 completion additions (2026-11-11)

| ID | Decision | Reason | Alternative rejected |
|---|---|---|---|
| A38 | All private work runs in Docker, not natively | Measured container overhead on CPU arithmetic is 1–3%, inside this laptop's run-to-run noise, while the containers give kernel-enforced memory limits and real network blocking | Running jobs natively "for speed" |
| A39 | The Vite services bind-mount only `src/`, `public/`, `index.html`, `vite.config.js` and the two mode files, each read-only; `node_modules` stays the image's own copy | A read-only bind over the whole `/app` makes Docker unable to create the `node_modules` mountpoint, so the service cannot start; this keeps live reload and lets the container write nothing into the project folder | Binding the whole `frontend/` folder; making the bind writable |

### Phase 2 additions (2026-11-11)

| ID | Decision | Reason | Alternative rejected |
|---|---|---|---|
| A40 | Catalogue tables stored as Parquet (zstd) via `pyarrow` 26.0.1 (Apache-2.0) | Architecture specifies `catalog.parquet`; typed columns; 52,881 rows in 2 MB. Image grows ~235 MB | SQLite (stdlib, but deviates from the approved layout); CSV (untyped) |
| A41 | `catalog.parquet` keeps `rel_path` | Phase 3 must open each image once; the path contains the folder name, so the file is confined to the `700` private folder and blocked from Git and export by type | A separate reversible id-to-path map: same exposure, more moving parts |
| A42 | Keys stored as 64 hex characters, not raw bytes | Raw keys with an edge whitespace byte changed under `.strip()`, which would silently disable the guard's real-ID check | Raw bytes without stripping: the guard (phase 1) strips, so all readers would have to change |
| A43 | Review sheets read with `zipfile` + `xml.etree`, size-capped and DTD-refusing; no Excel library | Two string columns; avoids a dependency that can open macros and external links in files Claude Code never inspects | `openpyxl`; `defusedxml` (another dependency for the same two checks) |
| A44 | QA comments stored as a category and a length, never as text | Comments sometimes quote another employee's id | Storing the raw comment |
| A45 | Duplicate detection staged by size, then 64 KiB prefix, then full SHA-256 | Exact, and read 1.44 GB instead of 10.1 GB | Hashing every file in full |
| A46 | Split cut per batch on a keyed ordering, not drawn at random | Exact 50/20/30 per batch; reproducible; a new batch moves nobody | Random per-identity draw: proportions only in expectation |
| A47 | Export gate checks any key containing a whole identity word; privacy guard also matches ids written as `<id>.0` | Both gaps found on real data in phase 2 | Exact key-name list; decimal-blind id regex |
| A48 | An identity found in two folders is one identity with the batch key of its first folder in sorted order | One person must have exactly one split | Treating each folder as a separate identity |

### Phase 3 additions (2026-11-11)

| ID | Decision | Reason | Alternative rejected |
|---|---|---|---|
| A49 | SCRFD post-processing (anchor decoding, NMS, letterbox) implemented in NumPy, following the reference code; no `insightface` package | ~100 testable lines instead of a package with a compiler toolchain and many dependencies | `pip install insightface` |
| A50 | SCRFD at 640×640 input, score ≥ 0.5, NMS 0.4 (reference defaults); YuNet score ≥ 0.5, NMS 0.3 | Standard settings, comparable with published results and with the discovery run; YuNet's threshold is set low so later studies can raise it, never lower it | Tuning detector settings on this data before any study |
| A51 | The probe face is the largest box; the second face's relative size and score are recorded | Plan definition; finding E5 (second faces in punch photos) is then measurable in phase 6 | Highest score; most central face |
| A52 | Padded retry: a black border of 0.5 × the longest side, only when the first pass finds nothing | Finding D1: tight registration crops; black adds no fake texture; one retry keeps cost bounded | Always padding (doubles cost for punches); replicate border |
| A53 | Crops stored lossless as PNG at `crops/<pid>/<image_id>_<detector>.png`, owner-only | Lossless keeps embeddings exact; per-identity folders make `forget` a folder removal | JPEG (lossy re-encoding); one big array (erasure needs a rewrite) |
| A54 | YuNet runs with crops on stage 3a (research set), not on 3b | RQ2 and the permissive YuNet+SFace pipeline run on the research set; 3b serves enrolment history | YuNet everywhere (cost and disk for no study) |
| A55 | Chunked checkpointing (200 images), frozen in `meta.json`; workers started with `spawn` | Survives a closed laptop; forking a process holding pyarrow threads can deadlock | Per-image checkpoint files; `fork` |
| A56 | Weights live outside the repository in `~/bharatface-models`, pinned by SHA-256 to independently published values where they exist, mounted read-only; only the `fetch` service has network and write access to them, and it sees no private data | Reproducibility and tamper-evidence; licences forbid redistribution | Weights in the image or repository; trust on first use |
| A57 | ONNX Runtime telemetry switched off: `ORT_DISABLE_TELEMETRY=1` set before import (code and image) plus `disable_telemetry_events()` | Project policy: nothing is sent anywhere. The 3a log showed that the call alone acts too late: runtime start-up still tried to persist a device ID | Relying on the container's lack of network alone; the call alone (insufficient, measured) |
| A58 | Phase 3 records pose covariates from landmarks (eye distance, roll, yaw proxy, face area, alignment residual); pixel-based quality measures wait for phase 8, computed from the lossless crops | Landmark geometry is free at detection time; pixel features belong to the quality study's design | Computing blur/brightness now |
| A59 | Phase-4 recognition models: ArcFace R50 (`w600k_r50.onnx` from the local `buffalo_l`, imported, hash measured locally) and SFace 2021dec (downloaded with owner approval, hash from OpenCV's LFS pointer). EdgeFace deferred | Plan: `buffalo_l`, SFace; EdgeFace only if its terms allow. Owner decision 2026-11-12 | Adding PyTorch for EdgeFace now (large dependency, unchecked weight terms) |
| A60 | Preprocessing follows each model's reference: ArcFace `(RGB − 127.5)/127.5` (InsightFace's rule for graphs without mean/scale nodes; this graph starts with a convolution); SFace through OpenCV's own `FaceRecognizerSF.feature` | A preprocessing slip silently costs accuracy; reference code is the ground truth | Re-implementing SFace's blob preparation |
| A61 | One embedding pass per pipeline over the stage-3a research set; one float16 array + Parquet index per pipeline; erasure rewrites the array | Matrix scoring needs one contiguous array; float16 changes a cosine by < 1e-3 (measured in a test) | One file per person (slow scoring); float32 (twice the size for nothing) |
| A62 | Pipelines benchmarked: `arcface_r50@scrfd`, `sface@scrfd`, `sface@yunet` | Licence cost (same crops, different model) and detector choice (same model, different crops) each isolated, plus the fully permissive pair | Every model on every detector (adds nothing to RQ2) |
| A63 | Protocols are image lists, independent of any model; an image without an embedding is a failure to acquire, an identity without any registration embedding a failure to enrol; rates are reported at **comparison level** and **end to end** (FTA/FTE as misses) | Pipelines are compared on identical attempts; a detector that finds more faces is not penalised for having to match harder ones | Dropping failed images per pipeline (different test sets per pipeline) |
| A64 | P1 compares a probe with an identity template; the template score is the maximum over that identity's registration photos | Most people have one registration photo; max is the simplest fusion and is what an attendance system does with several | Average of embeddings (changes the model's geometry) |
| A65 | P2 genuine pairs need different calendar days in IST (UTC+05:30); same-day pairs are excluded entirely | Same-day photos are near-duplicates and would flatter same-quality accuracy | UTC days (shifts the day boundary to 05:30 local) |
| A66 | P3 open set: identities with a registration are halved by the last byte of SHA-256(`p3-open-set/v1:` + pid); the even half's registrations form the gallery | Plan rule; fixed and keyless (pids are already pseudonymous), so reproducible | Random draw at run time |
| A67 | FNMR at FMR = x uses the most permissive threshold with FMR ≤ x, never splitting ties; a rate is reported only when x × impostor comparisons ≥ 10; identification rank is pessimistic (ties ahead of the mate) | Conservative, reproducible conventions; the estimability rule is the research plan's | Interpolated thresholds; optimistic ranks |
| A68 | Identity bootstrap with two-sided impostor weights (m_a × m_b), 1,000 replicates, seed 20261112, the **same** replicates for every pipeline; paired differences for comparisons | A10; paired intervals answer "is A better than B on these people" | Separate bootstraps per pipeline (cannot be paired) |
| A69 | The test split is refused in code by the protocol builder and the benchmark; embeddings are computed for all research-set images (feature extraction only), but no score involving a test identity is computed before phase 11 | Owner rule: test opened once, logged | Relying on discipline alone |
| A70 | Identity counts below 10 appear as `"<10"` in every benchmark and protocol output | Export-gate rule (groups of fewer than 10 people); keeps the outputs exportable | Leaving them and failing the export gate |
| A71 | ECharts (A37) is not added in phase 4: the benchmark writes DET-curve data into `metrics.json`; the first UI chart is drawn in the dashboard phases | Phase 4 has no UI deliverable; avoids shipping unused code | A chart page in phase 4 |
| A72 | Fast bootstrap path: genuine and impostor scores sorted separately, one cumulative sum, binary searches with float32 keys; proven equal to the full curve by test | 0.67 s → 0.14 s per replicate on 8.3 million impostor pairs (measured), so 1,000 replicates are practical | Fewer replicates; subsampling impostor pairs |
| A73 | Noise audit with one fixed model (ArcFace on SCRFD crops): average-linkage clusters per identity cut at cosine 0.30 (the phase-4 val threshold for FMR 0.001), near-duplicate photos ≥ 0.90 across identities, same-person identities when main-cluster centroids ≥ 0.50; **thresholds fixed before the QA labels or the review were looked at** | Research plan: the clean list is built with one fixed model and frozen; tuning on the labels would make recall and precision meaningless | Thresholds tuned on QA labels; single linkage (one blurry photo bridges two people) |
| A74 | Audit scope: train and validation identities; the test split is audited in phase 11 with this frozen procedure | A69: no score involving test identities before phase 11 | Auditing everything now |
| A75 | Blinded review queue of 50 items: flagged identities sampled round-robin across flag types, 10 unflagged **controls**, 5 suspected same-person pairs; order fixed by hash; the API never sends the reason an item is queued; verdicts from a fixed list, photo marks by position, **no free text**; decisions append-only, latest wins | Measures precision without suggestion, estimates missed noise, keeps names and ids out of the record | Showing the audit's flags to the reviewer; free-text notes |
| A76 | Exclusions: photos outside the main cluster; whole identity for a registration mismatch or two disagreeing photos; the smaller identity of a same-person pair; both copies of a near-duplicate. Owner verdicts override. Clean protocol lists = raw lists minus exclusions, marked **provisional** until every review item is decided | Removes what the audit doubts, never guesses which of two disagreeing photos is right | Removing only owner-confirmed photos (50 items cannot cover 231 flagged identities) |
| A77 | Owner login: scrypt hash (stdlib, N = 2^15) of a password set by the owner with `getpass`; random session token in an HttpOnly, SameSite=Strict cookie on `/api`; `X-BF-Request` header required on every POST; 5 failures → lockout doubling from 60 s; in-memory sessions (8 h absolute, 60 min idle) | Plan §8: password login with hashed credentials and HTTP-only cookie; one user, localhost | A user database; JWTs in local storage (readable by scripts) |
| A78 | The API container mounts the private folder **read-only** (only `review/` and `access.log` writable), sits on an **internal** Docker network with no route out, and publishes no port; the browser reaches it via the web container's `/api` proxy on 127.0.0.1:5173 | It serves employee face crops: no egress, least privilege | API with default network and a published port |
| A79 | FastAPI's OpenTelemetry auto-configuration pinned off in code (`telemetry={"auto_configure": False}`) and `OTEL_SDK_DISABLED=true` in the image | Found in phase 6: FastAPI 0.162 attempts OTLP export set-up when the environment asks; project sends nothing anywhere | Relying on the absence of the exporter package |
| A80 | Two-photo rule: an identity with exactly two photos is judged by their cosine (< 0.30 → flagged, both photos excluded) | First real run: 297 of 1,257 identities (24 %) and 44 of 75 QA-labelled ones had only two photos and were unjudgeable. Added from **photo counts alone**, before any recall number existed (it was "not estimable") | Leaving a quarter of identities unaudited |
| A81 | QA recall reported per group (identity-problem labels, quality-only labels, unlabelled) with 95 % Wilson intervals; groups under 10 identities not reported | Small label set; one flag per person is a binomial trial | Pooling quality complaints into "recall" |
| A82 | The review shows an 8-character pseudonym prefix and the 112×112 aligned crops only; no employee id, no original photo | Owner decision 2026-11-12; the API container then needs no dataset mount | Original photos (needs the raw dataset in the API container) |
| A83 | Aggregate private-corpus numbers (≥ 10 people, no ids) may be committed because the GitHub repository is private; publishing them elsewhere still needs B1b. Pre-push checklist amended | Owner decision 2026-11-12, resolving a conflict between the checklist and phases 1–4 | Removing all numbers from committed documents |
| A84 | Phase-7 scope: RQ1, RQ2, RQ4. **RQ7 skipped.** Code, frozen plan and tests on **synthetic data only**; no real P4 list, SFace list or study run before phase 6 is complete and the owner approves | Owner decision 2026-11-14 | Running studies on the provisional exclusion list |
| A85 | Every phase-7 parameter (lists, pipelines, bins, K, margins, decision rules) lives in `studies/plan.yaml`, frozen 2026-11-14 before any phase-7 number existed; its SHA-256 is a constant in code, a changed plan is refused, every run records the hash | Pre-registration: a choice changed after seeing a result leaves a visible trace | Parameters as CLI flags (silently tunable) |
| A86 | Phase-6 gate in code: every study entry point (`sface-list`, `p4`, `rq1`, `rq2`, `rq4`) refuses unless `noise/clean.json` is `final`; a clean list built from an older or provisional exclusion list is refused | Owner rule: no real-data experiment before phase 6 is fully completed | Relying on discipline |
| A87 | Second clean list built by **SFace** with the same audit procedure: `same_person` = SFace's own P1 threshold at FMR 0.001 on raw val (rounded, as ArcFace's 0.30 was), `same_person_pair` = that + 0.20 (ArcFace's margin), `near_duplicate` 0.90; owner decisions applied **read-only**; outputs in `noise-sface/` and `protocols/<split>-clean-sface/`. A phase-7 verdict stands only if both clean lists give it; raw is reported, never decides | Owner decision 2026-11-14; the ArcFace-built list can flatter ArcFace (circularity found in phase 6) | One clean list with a caveat only; tuning SFace thresholds on labels |
| A88 | RQ1: P1 and P2 on the **same identities** (registration and ≥ 2 punch days), each at its own FMR-0.001 threshold, ratio and difference on the same bootstrap replicates; primary ArcFace end to end; supported if the ratio interval ≥ 2, not supported if < 2 | Separates "harder comparison" from "different people"; same security level for both tasks | One shared threshold; different people per protocol |
| A89 | RQ2: H2a = P1 gap (YuNet+SFace − ArcFace/SCRFD), H2b = P1 gap − P2 gap ("gap of gaps"), both paired; cost = median detector ms (phase 3) + median recogniser ms (phase 4); Pareto front on (ms, P1 FNMR) descriptive | Tests both halves of the hypothesis; uses measured costs without a new timing run | A combined accuracy-per-ms score (arbitrary weighting) |
| A90 | P4: elapsed days from the identity's **earliest** registration photo; probes before it excluded and counted; bins 0–30 / 30–90 / 90–180 / 180+ days; stored next to its P1 list with its own hash and the P1 hash it came from | Plan protocol P4; frozen like P1–P3; a P4 whose P1 changed is refused | Elapsed from the first punch |
| A91 | RQ4 slope: genuine similarity on time with **identity fixed effects**, adjusted for probe quality (|yaw|, |roll|, log eye distance, detector score, face size); bootstrap as per-identity block sums; a fall < 0.01 cosine per 100 days counts as no ageing; bin miss rates at the registration-only threshold fixed at its point value, bins under 10 people not reported | Within-person comparison removes tenure and person effects; block sums make 1,000 replicates cheap | Pooled regression (confounds people with time) |
| A92 | Rolling template: max(registration score, similarity to each of the K = 5 latest punches from strictly earlier IST days); impostor scores use the other person's template as of the probe's day; own FMR-0.001 threshold; recovery tested only if the loss interval is above 0, supported if the recovery interval ≥ 0.5 | Same FMR for both templates; no look-ahead; "most of the loss" made exact | Templates built from all punches (uses the future) |
| A93 | A list or pipeline on which a study is not estimable is recorded as such with an inconclusive verdict; the run continues | Found in testing: one thin list aborted the whole RQ4 run | Failing the run |
