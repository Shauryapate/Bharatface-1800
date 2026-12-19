# 03 — Architecture

## Principles

1. **Private data and public code never share a directory.**
2. **Align once, embed many.** Detection is the expensive step; do it once.
3. **Every stage is resumable** and writes checkpoints.
4. **Research and library code are separate.** Experiments import the
   library; the library never imports experiments.
5. **4 GB RAM budget, 3 workers** (owner decision; raised only after measurement). Embeddings are memory-mapped.

## Layout

```
BharatFace-1800/            public: code, docs, configs, public-data results
├── bharatface/             library (stable, tested)
│   ├── data/               adapters, catalogue, pseudonymise, splits
│   ├── vision/             detect, align, embed, model registry
│   ├── protocols/          pair-list generation P1–P5
│   ├── metrics/            verification, identification, quality, bootstrap; calibration (Cllr, PAV) planned for phase 9.1, not yet implemented
│   ├── privacy/            export gate, forget, audit log
│   ├── store/              parquet + DuckDB + memory-mapped arrays
│   └── cli.py
│   ├── gallery/            enrolment store, verify / identify, template update
│   └── export/             ONNX export, INT8 quantisation, parity checks
├── backend/                FastAPI: app_private.py (local), app_demo.py (public demo)
├── frontend/               HTML/CSS/JavaScript, talks to the backend only over HTTP
├── experiments/            research track: one folder per RQ (config, script, notes)
├── docker/                 Dockerfile, compose files
├── .github/workflows/      lint + synthetic tests (no private data)
├── tests/
└── docs/

~/bharatface-models/        model weights, SHA-256 pinned, mounted read-only (700)
├── det_10g.onnx            SCRFD-10G (buffalo_l), research-only licence
├── face_detection_yunet_2023mar.onnx   YuNet, MIT
├── w600k_r50.onnx          ArcFace R50 (buffalo_l), research-only licence      (phase 4)
├── face_recognition_sface_2021dec.onnx   SFace, Apache 2.0                    (phase 4)
└── testdata/astronaut.png  public-domain smoke-test photo

~/bharatface-private/       private: never in git, never synced (700)
├── catalog.parquet         one row per image: pid (never employee id), rel_path (A41)
├── identities.parquet      one row per identity                       (phase 2)
├── splits.parquet          train / val / test per identity            (phase 2)
├── research_set.parquet    experiment subset                          (phase 2)
├── qa_labels.parquet       reviewer labels as categories, no text     (phase 2)
├── folder_status.yaml      owner overrides of folder status (optional)
├── alignment/3a|3b/        part-NNNNN.parquet per finished chunk + meta.json (phase 3)
├── detections.parquet      all alignment results merged (phase 3)
├── crops/<pid>/            <image_id>_scrfd.png, <image_id>_yunet.png: aligned 112×112, lossless
├── embeddings/<model>__<crops>/   vectors.npy (float16) + index.parquet + meta.json (phase 4)
├── protocols/<split>/      P1/P2/P3.parquet + meta.json with content hashes   (phase 4; no test)
├── runs/                   experiment outputs; benchmark-<split>-<time>/metrics.json, report.md
├── gallery/                enrolled templates
├── noise/                  images/identities/pairs.parquet (audit), meta.json,
│                           exclusions.parquet + clean.json (phase 6)
├── review/                 items.parquet + queue.parquet (blinded queue),
│                           decisions.jsonl (append-only owner verdicts) (phase 6)
├── volunteers/             consented personal/family test data, kept apart
├── secrets/                pseudonym.key, id_hmac.key, id_denylist.txt (hex keys, 600);
│                           dashboard_password.json: scrypt hash only (phase 6)
├── exports/                gate-approved aggregates only
└── access.log
```

## Data flow

```
raw folders (read-only)
   │  data.catalog        IDs replaced by keyed hashes at this boundary
   ▼
catalog.parquet ──► data.splits ──► dev / test identity lists
   │
   │  vision.align        detect + padded retry + 5-point alignment (once)
   ▼
crops/ (112×112) + detection metadata
   │
   │  vision.embed        one pass per model, crops only
   ▼
embeddings/<model>__<crops>/vectors.npy
   │
   │  protocols           P1–P5 image lists (raw and clean), frozen by hash
   ▼
metrics + bootstrap ──► runs/<experiment>/metrics.json, figures
   │
   │  privacy.export      allow-list: aggregates only
   ▼
public report (tables, curves)
```

## Key interfaces

| Interface | Contract |
|---|---|
| `DatasetAdapter` | yields (identity, role, timestamp, path). Implementations: the private corpus; a public dataset. Everything downstream is dataset-agnostic. |
| `FaceModel` | `embed(crops) -> vectors`, plus name, licence class, input size. One registry entry per model. |
| `Detector` | `detect(image) -> boxes, landmarks, score`. SCRFD and YuNet behind the same call. |
| `Protocol` | builds a frozen pair list from the catalogue and a split. |
| `Scorer` | `score(pairs, embeddings) -> similarities`. Baseline cosine; learned scorers from RQ6 plug in here. |
| `VerificationData` (phase 4) | genuine/impostor scores + the identities each belongs to; `summary(weights)` gives EER and FNMR@FMR for any bootstrap replicate |
| `QualityModel` | `quality(image or features) -> float`. |

## Privacy controls built into the code

| Control | Mechanism |
|---|---|
| No real IDs downstream | IDs become keyed hashes (HMAC) at ingest; the key lives only in the private folder |
| No accidental publication | `.gitignore` plus a pre-commit check that rejects images, arrays and parquet files |
| Aggregates only | `export` copies only allow-listed file types and refuses any table with a group smaller than 10 identities |
| Erasure | `forget <id>` deletes that identity's crops, embeddings and pair-list rows and records the action |
| Access trail | every command that reads private data appends to `access.log` |
| Test-split discipline | reading test-split results is a logged action |

## Compute plan

| Step | Cost on this machine | Frequency |
|---|---|---|
| Catalogue + split | seconds | once |
| Detect + align, all 52,881 images | about 25 hours at 3 workers *(estimate scaled from a 5-worker run; measured in phase 3)*, resumable, research set first | once |
| Embed crops, per model | measured in phase 4 on the research set (see `PHASE_04`) | once per model |
| Pair lists, metrics, bootstrap | minutes | per experiment |
| Train heads on frozen embeddings | seconds to minutes | per experiment |

## Service components (from plan revision 2)

- **Enrolment and inference service** (phase 12): FastAPI `/enroll`,
  `/verify`, `/identify`, `/delete` over the local gallery, using the
  exported CPU model. Enrolment adds templates; it never retrains.
- **Dashboard** (phase 14; its review page is built first in phase 6):
  FastAPI backend + separate HTML/CSS/JavaScript frontend (Vite, ECharts).
  Login required, bound to localhost. See `08_DEVELOPMENT_PLAN.md` §8.
- **Public demo** (phase 15): separate backend entrypoint that does not
  import private routers, synthetic data only, no visitor uploads; frontend
  on Vercel and API on Render free tiers, deployed only with the owner's
  explicit approval.
- **GenAI report writer** (phase 15, optional): a small local model turns
  `metrics.json` into prose. A checker rejects any sentence containing a
  number absent from the JSON. Ollama is not installed yet.

Optional cloud training (phase 10) happens only with written authorisation
for external processing (B2). It is not part of the default architecture.

Superseded statements: memory budget is now **4 GB with 3 workers**; the
split is train/val/test 50/20/30; the earlier "5–6 hour" alignment estimate
is replaced by phase-3 measurements.

## Phase 6: noise audit and the review app

```
embeddings/arcface_r50__scrfd ─► noise audit (train + val) ─► noise/{images,identities,pairs}.parquet
                                        │                         │
                                        │ review queue (blinded)  │ QA recall (Wilson intervals)
                                        ▼                         ▼
browser ─127.0.0.1:5173─► web (Vite) ─/api─► api (internal network, private folder read-only)
                                                   │  login (scrypt, HttpOnly cookie, CSRF header)
                                                   │  queue / item / crop PNG / decision
                                                   ▼
                                       review/decisions.jsonl (append-only)
                                                   │
                                  noise freeze ────┴─► noise/exclusions.parquet ─► protocols/<split>-clean
```

| Container | Network | Private folder | Published port |
|---|---|---|---|
| `api` | `app-internal` only (no route out) | read-only; `review/` and `access.log` writable | none |
| `web` | `app-internal` + default | none | 127.0.0.1:5173 |

## Phase 7: core studies (code built; real runs wait for phase 6)

```
studies/plan.yaml (frozen, SHA-256 in code) ──────────────► every study reads its parameters here
                                                              and records the plan hash
noise/clean.json == final ?  ── no ──► every study command refuses (gate)
        │ yes
        ├─► study sface-list: audit with SFace ─► noise-sface/ ─► protocols/<split>-clean-sface
        │      (owner decisions read-only)
        ├─► study p4: protocols/<split>[-<list>]/P4.parquet (+ hash of its P1)
        └─► study rq1 | rq2 | rq4  on raw, clean, clean-sface
                 └─► runs/study-<rq>-<split>-<time>/{metrics.json, report.md}
                     verdict = the same on clean and clean-sface, else inconclusive
```

| Module | Role |
|---|---|
| `studies/plan.py` | loads and hash-checks `plan.yaml` |
| `studies/common.py` | gate, list loading and checks, interval verdicts, cross-list rule, run files |
| `studies/cross_quality.py` | RQ1 |
| `studies/models.py` | RQ2 (accuracy, cost, face-found, Pareto) |
| `studies/longitudinal.py` | P4 builder and RQ4 (fixed-effects slope, bins, rolling template) |
| `studies/sensitivity.py` | the SFace-built clean list |
| `cli_studies.py` | `bharatface study plan|sface-list|p4|rq1|rq2|rq4` |

## Note of 2026-12-19: correction to the layout above

The layout above is kept as written. It is out of date in two ways. The
`metrics/` line says calibration (Cllr, PAV) is "planned for phase 9.1, not yet
implemented"; it is implemented (phase 9.1, `src/bharatface/metrics` and
`src/bharatface/fusion/`, see `phases/PHASE_09_RQ6.md` §13). The tree also
omits packages and modules that now exist. The packages under
`src/bharatface/` on this date are: `data`, `fusion`, `metrics`, `noise`,
`privacy`, `protocols`, `quality`, `store`, `studies`, `vision`. Top-level
modules include `benchmark.py`, `bench.py`, `config.py`, `errors.py`,
`logs.py` and one CLI module per area (`cli.py`, `cli_data.py`, `cli_eval.py`,
`cli_fusion.py`, `cli_noise.py`, `cli_quality.py`, `cli_studies.py`,
`cli_vision.py`). Operational tools for the R0 runs are in `ops/r0/`, outside
the package. The `gallery/` and `export/` packages listed above do not exist
yet.
