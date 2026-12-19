# 01 — Discovery and feasibility

Everything here was measured on the corpus or the machine unless marked
*estimate*. Embedding-level measurements are **pending**: the extraction run
that feeds them is in progress (section 6).

## 1. The corpus

| Fact | Value |
|---|---|
| Identities (folders) | 1,800 in 13 batches |
| Punch photos | 51,084, JPEG 480×640, about 0.18 MB each |
| Registration photos | 1,797: 1,000 in `registration/` (5 batches) and 797 in `registered_image/` (8 batches). Mostly 160×160; 75 at 400×400, 3 at 1080×1440 |
| Identities with a registration photo | 1,797 |
| Identities without one | 3 |
| Time span | 2025-02-27 to 2025-11-10 |
| Punches per identity | min 1, p25 2, median 7, p75 36, max 502, mean 28.4 |
| Human QA labels | 117 identities, free-text comments in 14 Excel sheets |
| Timestamp and ID | in every filename (`punch_photo_<epoch_ms>_<id>.jpeg`) |

Unique eligible images: **52,881**.

**Phase-2 corrections (2026-11-11, measured on the full catalogue):** the 1,800
identity folders hold **1,797 distinct people** (three employee ids each have a
folder in two batches); 16 eligible images are byte-identical duplicates
(52,865 usable); the capture window is **2024-12-06 to 2025-11-16**; the QA
sheets hold **117 rows covering 108 identities**. See
`phases/PHASE_02_DATA_LAYER.md` §6 and §8. Earlier versions of this file said
1,000 registrations and 52,084 images because the ingest code only looked
for `registration/` folders; corrected 2026-11-11.

Layout changes found on 2026-11-11: five batch folders were renamed from
`employee_images_batch_N` to `images_batch_N`; a byte-identical copy of one
batch exists under the old name; an unexplained folder
`segregation_face_images (2)` appeared (389 files). See
`08_DEVELOPMENT_PLAN.md` §2.

## 2. Findings that shape the design

| # | Finding | Consequence |
|---|---|---|
| D1 | The SCRFD detector found **no face** in registration photos as shipped, because the face touches every edge. After padding the image it found a face in 25 of 25 tested. | Alignment needs a padded retry. Detector behaviour on tight crops is itself a research item (RQ2). |
| D2 | Punch counts are extremely skewed. A quarter of identities have 2 photos or fewer. | Protocols must cap pairs per identity or a few heavy users dominate every metric. |
| D3 | ~~800 identities have no registration photo.~~ **Corrected:** only 3 lack one; 797 are in `registered_image/` folders the first ingest missed. | Nearly every identity is in the cross-quality track. Open-set tests hold out test identities' registrations from the gallery. |
| D4 | Folders are not perfectly clean. QA comments include "registration and punch image is not same", "more then one person in punch image", "This Folder Images is same as &lt;another employee id&gt;". | A noise audit must run before any accuracy number is trusted (RQ5). Results are reported on both raw and cleaned lists. |
| D5 | QA labels list only problems, cover about 6% of identities, and use inconsistent wording. | Usable for recall of noise detection. Not usable for precision. |
| D6 | Review-sheet batch names differ from data folder names (`batch4` vs `employee_images_batch_4`). | Batch keys must be normalised; already solved and tested in PunchGuard. |
| D7 | Punch activity runs around the clock with peaks at 08–09h and 18–19h. | Lighting varies by hour; hour of day is a usable capture-condition covariate. |
| D8 | On 4 identities, same-person similarity was 0.61–0.77 and different-person −0.07–0.26 (pretrained ArcFace). | The pretrained baseline is strong. The interesting work is in the hard tail, not the average. Four identities prove nothing statistically. |

## 3. The machine

| Fact | Value |
|---|---|
| CPU | Intel i3-1215U: 2 performance + 4 efficiency cores, 8 threads |
| RAM | 15.6 GB reported by the OS. Owner-set budget: **4 GB, 3 workers** (raised only after measurement). |
| GPU | none |
| Free disk | 153 GB |

| Measurement | Value |
|---|---|
| Detection + embedding, one idle core, 448 px detector input | about 0.45 s per image |
| Same, 640 px input | about 0.54 s per image |
| Sustained, 7 worker processes | about 2.7 images per second (the CPU throttles to under half its top clock) |
| Memory per worker process | about 1 GB |
| 7 workers with default thread settings | 14× slower than expected; load average 155 |
| 7 workers plus other work on this machine | run killed for lack of memory after 32 minutes, nothing saved |

Consequences:

- Threads are pinned to one per process.
- At the 4 GB budget, **3 workers**; memory per worker is re-measured in phase 3.
- Every long job must checkpoint and resume. (Now implemented in PunchGuard's
  extractor; BharatFace inherits the pattern.)
- Full-corpus detection costs roughly 16 hours on this machine (see
  section 7, E7). It must happen once only: see decision A1 in
  `04_DECISIONS.md` (align once, embed many).

## 4. Feasibility of each candidate direction

| Direction | Feasible on this machine? | Why |
|---|---|---|
| Evaluate pretrained models | Yes | inference only |
| Compare several models | Yes, if faces are aligned once and each model runs on 112×112 crops | recognition-only inference is much cheaper than detection *(to be measured in phase 2)* |
| Train a face CNN from scratch or fine-tune one | No | days of GPU work |
| Train small models on frozen 512-number embeddings | Yes | about 52,000 vectors; seconds to minutes on CPU |
| Distil a small CNN | No, without a GPU | and cloud GPUs would mean uploading faces |
| Image-quality research | Yes | labels come free from match scores |
| Template-ageing research | Yes | timestamps already present |
| Demographic fairness study | No | no labels, and inferring them would be its own privacy problem |
| Local LLM report writer | Probably, with a small model | Ollama is not installed; untested on this machine |

## 5. What cannot be known from this data

- Accuracy by gender, age or skin tone.
- Resistance to printed-photo or screen attacks (no attack samples).
- Which capture device took a photo (no device ID in filenames).
- Whether a folder the QA team did not comment on was checked.

## 6. Embedding-level measurements (preliminary)

Source: PunchGuard extraction, pretrained `buffalo_l`, up to 24 punches per
identity (20,001 punches + 1,000 registrations), folders as delivered, no
dev/test split. **Only the 1,000 registrations in `registration/` folders
were loaded**, so the registration-based rows cover those 994 identities
only, and the "unknown-person probes" below were in fact registered people
whose registration photo had not been loaded. The run took 6.5 hours with 5 workers. Script:
`discovery/embedding_discovery.py`; raw output is in the private folder.
**These size the research questions. They are not benchmark results.**

| Measurement | Value |
|---|---|
| Face found, punch photos | 100% |
| Face found, registration photos | 99.4% (92.9% only after padding) |
| Punch photos with more than one detected face | 16.7% |
| Registration-vs-punch: miss rate at 1-in-1,000 false matches | 3.0% (95% interval 2.3–3.7%, 994 identities, 11,859 genuine and 11.8 million impostor comparisons) |
| Same, at 1-in-100 and 1-in-10,000 | 2.7% and 3.2% |
| Registration-vs-punch equal error rate | 2.4% |
| Punch-vs-punch (different days, registered identities): miss rate at 1-in-1,000 | 4.2% (interval 3.3–5.3%) |
| Mean genuine similarity: registration-vs-punch / punch-vs-punch | 0.63 / 0.73 |
| Identification against 994 registrations: rank-1 / rank-5 | 96.6% / 97.2% |
| Open-set: missed or wrong at 1% false alarms (8,142 unknown-person probes) | 4.2% |
| Identities whose median genuine similarity is below 0.35 | 22 of 994 (13 below 0.20) |
| Registration pairs from different IDs with similarity ≥ 0.55 / ≥ 0.70 | 9 / 3 |
| Genuine similarity by time since registration | 0.66 (0–7 d), 0.64 (8–30 d), 0.62 (31–90 d), 0.60 (91–180 d); rank correlation −0.11 |
| Rank correlation of genuine similarity with blur, detector score, brightness, contrast | all between −0.05 and +0.05 |
| Miss rate after discarding the worst 20% by head turn (yaw) / face size | 2.0% / 2.2% (from 3.0%) |

## 7. What these numbers change

| # | Reading | Effect on the plan |
|---|---|---|
| E1 | The miss rate barely moves between 1-in-100 and 1-in-10,000 false matches. Misses are far from the threshold, not near it. About 2% of identities have a low median score, which is about the size of the miss rate. | Most measured "error" is probably wrong-person photos in folders, not model failure. **RQ5 (noise audit) becomes the first study**, and no accuracy claim is made before it. |
| E2 | Registration-vs-punch is not worse than punch-vs-punch at the tail (3.0% vs 4.2%, intervals overlap slightly), although its average similarity is lower. | The RQ1 hypothesis ("cross-quality at least 2× worse") is likely false. It stays as written and will be tested properly on cleaned lists; a refuted hypothesis is a valid result. |
| E3 | Blur, detector confidence, brightness and contrast do not predict failed matches. Head turn and face size help a little. | RQ3 has real room: hand-made quality rules are weak here, so a learned score has something to beat. |
| E4 | Similarity falls slowly with time (0.66 to 0.60 over six months). | RQ4 is worth doing, with a modest expected effect. |
| E5 | One in six punch photos contains a second detected face. | Protocols must define which face is the probe (largest), and RQ5 should check second-face cases. |
| E6 | 1,385 identities have at least 2 embedded punches; 810 have at least 10. | Enough for a 60/40 identity split with intervals of a few percentage points. |
| E7 | Extraction took 6.5 hours for 21,001 images with 5 workers. | Full-corpus alignment is closer to **16 hours** than the 5–6 estimated earlier. Checkpointing is mandatory; run overnight in two sessions. |

PunchGuard's own comparison with the reviewer sheets was poor on this run:
it flagged 23 of 108 reviewer-flagged employees (recall 0.21). Most misses
were "punch image is blur" comments (8 of 60 caught), which fits E3: its blur
rule does not match what reviewers call blur.

**Note of 2026-12-19: status of the phase-0 discovery script.**
`discovery/embedding_discovery.py` predates the access-log and export-gate
rules of phase 2. It prints its full report to standard output, has no
repository test (an earlier status row saying it was "tested on synthetic data"
is not supported), and must not be re-run without the owner's approval. The
numbers in this document that came from it are as measured then and were not
produced under the current rules.
