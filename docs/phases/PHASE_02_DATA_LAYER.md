# Phase 2 — Data layer

**Status:** complete, with three owner decisions pending (§9) · **Date:** 2026-11-11
**Plan:** `08_DEVELOPMENT_PLAN.md` §5, phase 2
**Contains no employee identifier, filename, photo or per-person value.** Every
number below is an aggregate count. The privacy guard, with the real-ID
denylist active, passes on this file.

---

## 1. Objective and requirements

Turn 16 raw folders into a **pseudonymous, verified, split catalogue** that
every later phase reads instead of the raw dataset, without modifying a single
original file and without Claude Code ever seeing a face, a filename or an
employee id.

| # | Deliverable (plan §5, phase 2) | Status | Where |
|---|---|---|---|
| 1 | Adapters for both registration layouts | done | `data/adapters.py`, §4.2 |
| 2 | Folder status (`active` / `suspected_duplicate` / `under_inspection` / `reference`) | done | `data/folders.py`, §4.1 |
| 3 | Inspection report on the two uncertain folders | done | `data/inspect.py`, §6.3 |
| 4 | `DATA_DECISION_LOG.md` | done | `docs/DATA_DECISION_LOG.md` |
| 5 | HMAC pseudonymisation | done | `data/pseudonymise.py`, §4.3 |
| 6 | Train/val/test split, 50/20/30 by identity, stratified by batch | done | `data/splits.py`, §6.4 |
| 7 | Research-set selection | done | `data/research_set.py`, §6.5 |
| 8 | QA-label loader | done | `data/qa_labels.py`, §6.6 |
| 9 | Access log | done | `privacy/access_log.py`, §4.8 |
| 10 | Export gate | done | `privacy/export.py`, §6.8 |
| 11 | `forget` | done | `privacy/forget.py`, §4.10 |
| 12 | Private folder and ID denylist (activates the phase-1 guard's ID check) | done | `bharatface init-private`, §6.7 |
| + | Catalogue integrity checks (added: the task asked for data-integrity verification) | done | `data/integrity.py`, §6.2 |

---

## 2. Headline results (real corpus, measured in the no-network `lab` container)

| Measure | Value |
|---|---|
| Images catalogued | **52,881** (51,084 punch + 1,797 registration), every one parsed: 0 unparsable names, 0 folder/filename id mismatches, 0 bad timestamps |
| Usable images | **52,865** (16 byte-identical duplicates excluded, not deleted) |
| Distinct identities | **1,797** — not 1,800 (§6.2, new finding) |
| Identities without a registration photo | 3 |
| Capture window | 2024-12-06 → 2025-11-16 (wider than the 2025-02-27 → 2025-11-10 previously documented, §8) |
| Split | train **900** · val **357** · test **540** (50.1 / 19.9 / 30.1 %) |
| Research set | **21,791** images: 1,794 registrations + 19,997 punches; 532 identities at the 24-punch cap |
| QA labels | 117 valid rows, **108 identities, 108 of 108 matched** to the catalogue; 9 rows without an id |
| Duplicate batch | `employee_images_batch_5`: all 2,340 files byte-identical to `images_batch_5`, both directions |
| Unexplained folder | `segregation_face_images (2)`: 371 of 389 files are copies of corpus files; **18 PNGs exist nowhere else** |
| Catalogue build time | 21.6 s, reading 1.44 GB of 10.1 GB (size-staged hashing, §4.4) |
| Tests | **206 Python + 26 frontend pass**; 94 % coverage; lint clean |
| Defects found and fixed | **7** (§7), four of them privacy-relevant |

---

## 3. Architecture and data flow

```
 ~/Downloads/... (raw dataset, READ-ONLY bind mount, never modified)
        │
        │ folders.discover()   16 top-level folders → status each
        │                      owner overrides: <private>/folder_status.yaml
        ▼
 ┌──────────────────────────────────────────────────────────────────┐
 │ PrivateCorpusAdapter.scan()   active folders only                │
 │   <batch>/<id>/punch_photo_<ms>_<id>.jpeg          → punch        │
 │   <batch>/<id>/registration/profile_<ms>_<id>.jpeg → registration │
 │   <batch>/<id>/registered_image/profile_*.jpeg     → registration │
 │ yields RawImage (still holds employee_id — lives seconds, never  │
 │ persisted)                                                       │
 └──────────────────────────────────────────────────────────────────┘
        │ Pseudonymiser.pid()   HMAC-SHA256(key, "employee:"+id)[:16]
        │ find_duplicates()     size → 64 KiB prefix → full SHA-256
        ▼
 <private>/catalog.parquet      one row per image (pid, never employee id)
 <private>/identities.parquet   one row per identity
        │
        ├── integrity.check()      13 checks → ok / note / problem
        ├── splits.assign()        → splits.parquet        (keyed, per batch)
        ├── research_set.select()  → research_set.parquet  (≤24 punches, spread in time)
        └── qa_labels.load()       → qa_labels.parquet     (category only, no text)

 Every command → one JSON line in <private>/access.log (counts only)
 Anything leaving <private> → export gate (types + small-group rule, all-or-nothing)
 Erasure of one person → forget (dry run by default)
```

**Where the employee id exists, and where it stops.** Only inside the adapter
(`RawImage.employee_id`) and the pseudonymiser call next to it. It is never
written to any table, log or report. Two deliberate, documented exceptions live
in the private folder only:

1. `catalog.parquet` keeps `rel_path`, because phase 3 must open each image
   once, and the path contains the folder name (decision A41).
2. `secrets/id_denylist.txt` holds HMAC digests of the ids (not the ids) so the
   commit guard can recognise them (decision A36).

**Private folder after this phase** (`~/bharatface-private`, `700`; 2.7 MB):

```
access.log            19 JSON lines (append-only)
catalog.parquet       2.0 MB   52,881 rows
identities.parquet    55 KB    1,797 rows
splits.parquet        28 KB    1,797 rows
research_set.parquet  265 KB   21,791 rows
qa_labels.parquet     3 KB     117 rows
secrets/              pseudonym.key, id_hmac.key, id_denylist.txt (600)
runs/                 folder_inspection.json and phase-2 summaries
exports/              gate-approved aggregates
crops/ embeddings/ protocols/ gallery/ review/   empty, for later phases
```

---

## 4. Code walkthrough

All new library code is in `src/bharatface/data/` and `src/bharatface/privacy/`.

### 4.1 `folders.py` — a status for every folder, decided by rule, overridable by the owner

`discover()` lists the 16 top-level folders and gives each a status:

| Rule (in order) | Status |
|---|---|
| Same batch number as another batch folder, and the longer name | `suspected_duplicate` |
| Named `segregation_face_images` | `reference` |
| Batch-shaped name with identity sub-folders | `active` |
| Anything else | `under_inspection` |
| Listed in `<private>/folder_status.yaml` | **owner's choice wins** |

`normalise_batch()` maps every spelling to one key — `batch4`,
`images_batch_4`, `employee_images_batch_4` and `images_batch_5 (2)` become
`batch4`/`batch5` — which solves finding D6 (review sheets name batches
differently from data folders).

The duplicate rule pairs folders by **batch number only**. It is a suspicion,
not a verdict: the proof is the byte comparison in `inspect.py`. Code proposes;
the owner decides (Q-D).

### 4.2 `adapters.py` — the only module that knows the directory layout

`PrivateCorpusAdapter.scan()` walks active folders → identity folders → files,
and descends into exactly two sub-folder names: `registration` and
`registered_image`. Missing the second one is how the first ingest lost 797
registrations (finding D3). Each file is parsed by `records.parse_filename()`
and then checked:

* **Folder id ≠ filename id → counted as `id_mismatch` and skipped**, never
  reassigned. Guessing which id is right would silently repair the label noise
  that phase 6 measures (decision D-006). Measured: 0.
* **Role in the name disagrees with the location** (a `profile_*` loose in an
  identity folder) → counted; the name wins. Measured: 0.
* **Timestamp outside 2001–2100** → kept but `captured_ms = None`, which makes
  it unusable. This catches seconds-instead-of-milliseconds. Measured: 0.

`ScanStats` carries counts only, so it is safe to print. A `DatasetAdapter`
protocol keeps everything downstream dataset-agnostic: the optional public-data
phase plugs in a second adapter without touching catalogue, splits or
protocols.

### 4.3 `pseudonymise.py` — keyed, so the mapping cannot be reversed

```text
pid = HMAC-SHA256(key, "employee:" + employee_id)[:16 hex characters]
```

**Why HMAC and not SHA-256.** Employee ids are 5–7 digit numbers. All 10 million
of them can be hashed in seconds, so a plain hash would be a lookup table, not
a pseudonym. With a 256-bit secret key, reversing it needs the key, which never
leaves the private folder. 16 hex characters (64 bits) make an accidental
collision among 1,797 identities about 1 in 10¹³, and `catalog build` refuses
to finish if one occurs anyway.

**Key handling.** `ensure_key()` creates the file with `O_CREAT | O_EXCL` and
mode `600` *before* writing, so the key is never briefly world-readable, and
never overwrites an existing key. Keys are stored as **64 hex characters**,
not raw bytes. That is a fix (§7, defect 2): a raw random key starting or ending
with a whitespace byte lost that byte to `.strip()` on reading, about 5 % of the
time.

**Two keys, two purposes.** `pseudonym.key` makes pids; `id_hmac.key` makes the
commit guard's denylist. A leak of one reveals nothing about the other.
`Pseudonymiser.bucket()` derives the split position from the pid under the same
key with a salt, so nobody who learns a pid can predict or choose its split.

### 4.4 `hashing.py` — exact duplicate detection, reading 14 % of the data

Byte-identical files must have the same size, so:

1. Group all 52,881 files by size. **30,732 have a unique size**: they cannot be
   duplicates and are never opened.
2. Hash the first 64 KiB of the other 22,149.
3. Hash in full only the files whose prefixes collide: **32**.

Result: 16 duplicate pairs, found after reading 1.44 GB instead of 10.1 GB.
Duplicates are **marked, never merged** (D-007). Each file keeps its own row,
`duplicate_of` points at the first copy, and `usable = false`. The first copy is
the one met first in sorted scan order, so the result is deterministic.

### 4.5 `catalog.py` — two Parquet tables

`build()` streams the adapter, pseudonymises, runs duplicate detection and
assembles `catalog` (14 typed columns) and `identities` (one row per pid:
counts, first/last capture, span, registration flag). It returns the set of
employee ids **only** so the caller can write the guard denylist. The CLI
never prints it, and a test asserts that.

Tables are written to `*.tmp` and then renamed, so a crash cannot leave a
half-written catalogue. Each table is then set to mode `600`. Parquet with
zstd: 52,881 rows in 2.0 MB. `pyarrow` was added for this (A40).

An identity found in two folders gets the batch key of the first folder in
sorted order, so every identity has exactly one batch and one split.

### 4.6 `integrity.py` — 13 checks over the finished catalogue

Each check returns a count and a verdict: `ok`, `note` (worth knowing,
harmless) or `problem` (must be decided before use). The checks: unique image
ids; unique paths; distinct identities; identity folders vs distinct identities;
identities in several folders; byte-identical duplicates; timestamps present;
timestamps plausible; every identity has a punch; identities without a
registration; identities with several registrations; nothing usable from a
quarantined folder; roles known. `bharatface catalog check` exits non-zero on
any `problem`, so it can gate later phases.

### 4.7 `splits.py` — reproducible, stratified, stable under growth

Within each batch, identities are ordered by `bucket(pid)` (keyed) and cut at
the cumulative 50 % / 70 % boundaries. Three properties, each with a test:

* **Exact per batch, not just on average.** A 100-identity batch gives exactly
  50/20/30. Random assignment would wander by ±5 in a batch that size.
* **Reproducible.** Same catalogue + same key → identical split, on any machine.
* **Stable when a batch is added.** Batches are cut independently, so a new
  batch never moves anyone already assigned (tested). Adding people to an
  *existing* batch would shift that batch's cut points and could move a few of
  its members. That does not happen in this project (batches are delivered
  whole), and the split is frozen in `splits.parquet` regardless (D-008).

Splitting is by **identity**, so a person's photos never span two splits. That
includes the three people whose photos sit in two folders: the split operates
on the identity table, which has one row per person.

### 4.8 `research_set.py` — all registrations, at most 24 punches, spread in time

```text
evenly_spaced(n, k)  →  sorted({round(i·(n−1)/(k−1)) for i in range(k)})
```

This always includes the first and last punch, so each identity's whole
timeline is represented. That matters for template ageing (RQ4). Taking the
first 24 would squeeze most people into their first weeks. Selection is
deterministic: the input order does not matter (tested).

### 4.9 `qa_labels.py` — reading Excel without an Excel library

An `.xlsx` is a ZIP of XML, and these sheets have two string columns, so the
standard library reads them in about 80 lines (A43). Two defences against a
hostile file, since ElementTree has neither: a **64 MB cap on decompressed
size** (zip bomb) and **refusal of any DTD or entity declaration** (entity
bomb).

At the boundary the sheet id becomes a pid, and the comment becomes a
**category** (`wrong_person`, `duplicate_folder`, `multiple_faces`, `blur`,
`occlusion`, `no_face`, `dark`, `other`) plus its length. **The free text is not
stored**, because comments sometimes quote another employee's id; the loader
counts those (`mentions_other_id`) without keeping them.

`normalise_id()` turns `<id>.0` into `<id>` and rejects anything that is not
purely numeric. Leading zeros are kept, because stripping them could turn one
valid id into another. This is the fix for defect 1 (§7).

### 4.10 Privacy controls

**`access_log.py`.** One JSON line per command, opened with `O_APPEND` so
concurrent writers cannot interleave. `_scrub()` drops the keys `pid`,
`employee_id`, `path`, `rel_path` and `id`, and replaces any string with a `/`,
a 4–12 digit run or more than 120 characters with `<redacted>`, whatever the
caller passes. `summary()` counts test-split reads, which is the evidence for
test discipline in phase 11.

**`export.py`.** Two independent gates, and **all or nothing**: if one file
fails, nothing is copied.

1. *Type.* Only `.json .csv .md .txt .yaml` pass, checked by extension **and**
   by a NUL-byte sniff, so `embeddings.npy` renamed to `results.csv` is
   refused.
2. *Small groups.* Any key or column whose name contains an
   identity word (`identities`, `persons`, `people`, `subjects`, `employees`,
   `pids`, `ids`, as whole `_`-separated words) is checked, at any nesting
   depth. A value from 1 to 9 refuses the file. 0 names nobody and is
   allowed.

Plus: dataset-style filenames in content, and id-like numbers in file names.

**`forget.py`.** `forget(private_root, pid, confirm=False)` is a **dry run by
default**. With `--confirm` it rewrites every pid-keyed table without that pid
(atomic, mode `600`) and removes `crops/<pid>`, `embeddings/<pid>` and the
other per-identity folders. It resolves every target and refuses anything
outside the private folder, so the raw dataset cannot be reached. It logs a
random event id (not derived from the pid) and the counts removed. The CLI accepts
`--employee-id` and hashes it in memory at once, so nobody has to look up a pid.

### 4.11 CLI (`cli_data.py`)

| Command | Reads dataset | Writes |
|---|---|---|
| `init-private` | no | private folder, sub-folders, pseudonymisation key |
| `catalog build` | **yes** | catalogue, identity table, guard denylist |
| `catalog status` / `catalog check` | `check` lists folders | — |
| `inspect-folders [--out]` | **yes** | optional JSON report |
| `split [--dry-run]` | no | `splits.parquet` |
| `research-set [--max-punches N]` | no | `research_set.parquet` |
| `qa-labels` | **yes** (sheets) | `qa_labels.parquet` |
| `export SRC DST` | no | DST, only if the gate passes |
| `forget --pid/--employee-id [--confirm]` | no | rewritten tables |
| `access-log [--tail N]` | no | — |

Every command appends to `access.log` and prints JSON aggregates.
`test_no_command_prints_an_identifier` runs every read command and fails if any
employee id, pid, dataset path or image filename appears in the output. Errors
are redacted with the same filter the logger uses.

---

## 5. Files

| Kind | Files |
|---|---|
| **New, library** | `src/bharatface/data/{__init__,records,folders,adapters,pseudonymise,hashing,catalog,integrity,splits,research_set,qa_labels,inspect}.py`, `src/bharatface/privacy/{access_log,export,forget}.py`, `src/bharatface/cli_data.py` |
| **New, tests** | `tests/conftest_data.py` (synthetic corpus builder), `tests/test_data_catalog.py`, `test_data_pseudonymise.py`, `test_data_labels.py`, `test_data_integrity.py`, `test_privacy_controls.py`, `test_cli_data.py`, `frontend/src/data/phases.test.js` |
| **New, docs** | `docs/DATA_DECISION_LOG.md`, this file |
| **Modified** | `src/bharatface/cli.py` (data commands, redacted error output) · `src/bharatface/privacy/guard.py` (ids written as `<id>.0`) · `tests/test_privacy_guard.py` (regression test) · `pyproject.toml`, `requirements.lock` (`pyarrow 26.0.1`) · `backend/.../system.py` (phase 2) · `frontend/src/data/phases.js`, `pages/overview.js` (phase label derived, not hard-coded) · `docs/01_DISCOVERY.md` (real id removed, corrections) · `03_ARCHITECTURE.md`, `04_DECISIONS.md`, `07_STATUS.md`, `08_DEVELOPMENT_PLAN.md`, `README.md` |
| **Removed** | `.probe/` — a temporary structure-probe folder created and deleted during this phase |
| **Raw dataset** | **not modified.** Mounted read-only; `doctor` inside `lab` confirms it |

---

## 6. Tests and verification

### 6.1 Test suites

| Suite | Result |
|---|---|
| ruff lint + format | clean, 61 files |
| pytest, native | **206 passed**; **5 consecutive runs** identical (flakiness check, §7 defect 2) |
| pytest in the `test` container (no network, read-only source) | **206 passed**, privacy guard clean |
| vitest + eslint + prettier + both builds in `web-check` | **26 passed**, both builds succeed |
| Coverage, library + backend | **94 %**. Every `data/` and `privacy/` module ≥ 90 %, `integrity.py` 100 %, `records.py` 100 % |

All tests use a **synthetic corpus** (`conftest_data.make_corpus`): two batches
in both registration layouts, a byte-identical duplicate batch, an unexplained
folder, one identity per batch without a registration, and a generated `.xlsx`
review sheet. It contains no image, only a few bytes per file, because nothing
in the data layer decodes images. CI never touches the real corpus.

What the new tests prove (154 new Python tests):

* **Parsing and layout** — both name shapes and both registration folders;
  wrong-shape names rejected; implausible timestamps neutralised; folder/file
  id mismatch counted, not guessed.
* **Status** — all four statuses assigned by rule; batch-name normalisation;
  owner override wins.
* **Pseudonymisation** — stable; key-dependent; no collisions over 5,000 ids;
  key file and folder `600`/`700`; short and raw-byte keys refused; creation
  and reading return the same key across 200 fresh keys; the guard recognises
  a denylisted id end to end across 20 keys.
* **Duplicates** — a copied batch is found in full; size-unique files are never
  read.
* **Split** — exact 900/360/540 on 1,800 synthetic identities; exact per batch;
  identity-disjoint; reproducible; key-dependent; adding a batch moves nobody;
  bad ratios rejected.
* **Research set** — spacing maths; first and last kept; registrations always
  kept; cap applied; order-independent.
* **QA labels** — read with no Excel library; header skipped; 8 categories;
  free text never stored; another-id mentions flagged; numeric cells
  (`<id>.0`) match (regression); junk rows counted.
* **Integrity** — a clean catalogue passes, and each of 10 injected faults is
  caught with the right verdict.
* **Privacy** — log scrubbing (keys, ids, paths, nesting); export type and
  content rules, small groups in JSON, nested lists and CSV, any people-counting
  key (regression), all-or-nothing copy; `forget` dry run, confirm, log without
  pid, raw data untouched, unknown pid.
* **CLI end to end** — the whole pipeline in order, file permissions, **no
  identifier in any command's output**, inspection, export, forget, idempotent
  rebuild.

### 6.2 Catalogue integrity on the real corpus

`bharatface catalog check`: **0 problems, 4 notes.**

| Check | Count | Verdict |
|---|---|---|
| image ids unique / paths unique | 0 repeats | ok |
| distinct identities | 1,797 | ok |
| **identity folders minus distinct identities** | **3** | note |
| **identities in more than one source folder** | **3** | note |
| byte-identical duplicates | 16 | note |
| timestamps missing / implausible | 0 / 0 | ok |
| identities with no punch | 0 | ok |
| identities without a registration | 3 | note |
| identities with several registrations (usable) | 0 | ok |
| usable images from a quarantined folder | 0 | ok |
| unknown roles | 0 | ok |

**New finding: 1,800 folders hold 1,797 people.** Three employee ids each own
an identity folder in two different batches (159 images between them). A
read-only aggregate query then established how the 16 duplicates relate:

| | Count |
|---|---|
| Duplicate registration photos | 3, one for each of the three two-folder identities (the same registration photo filed in both folders) |
| Duplicate punch photos | 13, each **inside a single identity's own folder** (the same photo stored under two names), across 13 identities |
| Identities without any registration | 3, a **different** three from the two-folder ones |

So after de-duplication every two-folder identity keeps exactly one usable
registration, and the project's "1,800 identities" means **1,800 folders,
1,797 people**. This affects any per-identity count. It does not affect split
integrity: the split operates on people, so each of these three has one split.

### 6.3 Uncertain folders (inspection report, counts and hashes only)

No image was opened. Full report: `<private>/runs/folder_inspection.json`.

**`employee_images_batch_5` — suspected duplicate**

| | Value |
|---|---|
| Files | 2,340 (2,140 punch-pattern + 200 registration-pattern), 370.7 MB, 200 identity folders |
| Compared with | `images_batch_5` (2,340 files) |
| Same relative paths | 2,340 of 2,340 |
| Files only here / only there | **0 / 0** |
| Verdict | **every file is byte-identical to the other folder, in both directions** |

(The "identical contents" count is 2,338 *distinct* contents, because
`images_batch_5` itself contains two internal duplicate pairs among the 16.)

*Recommendation for the owner:* status `suspected_duplicate` is confirmed by
evidence. Keeping it excluded loses nothing.

**`segregation_face_images (2)` — under inspection**

| | Value |
|---|---|
| Files | 389: 371 JPEG + 18 PNG, 71.9 MB, in two sub-folders `b10`, `b5` (not identity-shaped) |
| Filenames | 370 follow the punch pattern, 19 unrecognised |
| Byte-identical to an active-corpus file | **371 of 389** (every JPEG) |
| Employee ids in its filenames | 367, **all 367 already in the corpus** |
| Content found nowhere else | **18 files, all `.png`** |

*Recommendation for the owner:* the JPEGs add nothing, since all are copies.
The 18 PNGs are the only unknown content, and **only you can look at them**
(Claude Code does not open images). They could be screenshots of the review
work, or images belonging to the review pool. Once you know, set the status in
`folder_status.yaml` (§9).

### 6.4 Split (real corpus)

| | train | val | test | total |
|---|---|---|---|---|
| Identities | 900 | 357 | 540 | 1,797 |
| Share | 50.1 % | 19.9 % | 30.1 % | |

Every 100-folder batch: **exactly 50 / 20 / 30.** 200-folder batches:
100/40/60, or 100/39/60 in the three batches that lost one person to the
two-folder finding. `split --dry-run` re-run on the same catalogue reproduced
the assignment. The access log shows **0 test-split reads**.

### 6.5 Research set (real corpus)

| | Value |
|---|---|
| Identities | 1,797 |
| Images | 21,791 = 1,794 registrations + 19,997 punches |
| Punches per identity | min 1 · p25 2 · median 7 · p75 24 · max 24 · mean 11.1 |
| Identities at the 24 cap | 532 |
| Full-catalogue punches per identity, for comparison | min 1 · p25 2 · median 7 · p75 36 · **max 502** · mean 28.4 |

The plan estimated "~21,800". Measured: 21,791. The cap removes the long tail
(max 502 → 24) while leaving the lower three quarters untouched.

### 6.6 QA labels (real corpus)

| | Value |
|---|---|
| Sheets read | 14 |
| Rows with a valid id | 117 (9 more rows have no id and are counted, not loaded) |
| Identities labelled | 108, **108 matched** to the catalogue |
| Categories | blur 73 · other 19 · wrong person 15 · multiple faces 8 · duplicate folder 2 |
| Rows quoting another employee's id | 2 (counted; text not stored) |

`01_DISCOVERY.md` said "117 identities". Measured: 117 **rows** covering **108
identities**; some identities have several comments. Blur dominates (62 %),
which fits discovery finding E3 that a blur rule did not match what reviewers
call blur.

### 6.7 Security and privacy verification

| Check | Method | Result |
|---|---|---|
| Raw dataset unmodified | mounted read-only; `doctor` inside `lab` | "dataset mounted read-only"; no write path exists in the code |
| Private jobs offline | `lab` has `network_mode: none` (verified phase 1) | every real-data command ran there |
| No identifier in any output | CLI test over every command + all real-run output reviewed | none |
| **Real-ID check in the commit guard** | guard `--tree` with the denylist **active** for the first time | **found a real employee id in 3 files** (§7, defect 4); after the fix: **0 findings, 106 files** |
| Keys | file mode | `600`, folder `700`; old raw-byte keys retired (§7) |
| Private folder | `find` for group/other permissions | root `700`, so nothing inside is reachable by other users. 22 files `600`, 12 directories `700`. Exceptions in §8 |
| Ownership | `find ! -user` | 0 files owned by anyone else |
| Access trail | `access-log` | 19 entries, every command logged, 0 test-split reads |
| No absolute private path in docs | `grep` | none |

### 6.8 Export gate on real outputs

| Attempt | Result |
|---|---|
| All 7 phase-2 summaries | **refused**, because `catalog_build` and `catalog_status` contain `identities_without_registration: 3`. **0 files copied** (all-or-nothing) |
| Split + research-set summaries only | **passed**, 2 files copied |

The refusal is the gate working: a count of 3 identities is the kind of small
group that must not leave the private folder.

---

## 7. Defects found and fixed

Seven defects, all found by running against the real corpus or by turning on a
control for the first time, and all fixed with a regression test.

| # | Defect | How it was found | Fix |
|---|---|---|---|
| 1 | **QA labels matched 0 of 126 rows.** Excel stores the `Id` column as a number, so cells read `<id>.0` | real run; shape-only diagnosis (lengths 8–9 vs folder ids 5–7) | `normalise_id()`: strip an all-zero fraction only, keep leading zeros, reject non-numeric. Now 108/108 |
| 2 | **Keys could silently change between writer and reader.** Raw random bytes beginning or ending with a whitespace byte lost it to `.strip()` (~5 % of keys). The guard denylist was computed with the unstripped key and checked with the stripped one, so the **real-ID check could silently never match** | a different test failed on each run | keys stored as 64 hex characters; `ensure_key` returns what a reader reads; 200-key and 20-key end-to-end regression tests; 5 clean consecutive runs |
| 3 | **Inspection reported "0 of 367 ids in the corpus".** The CLI passed an empty set of known ids, so the answer could only be 0 | the number was implausible next to "371 identical files" | known ids taken from the active identity folders (memory only); now 367 of 367; CLI test asserts it |
| 4 | **A real employee id was in `01_DISCOVERY.md`**, quoted from a QA comment in phase 0, and **I had copied it** into a docstring and a test | the commit guard, the first time its ID denylist existed | replaced with placeholders; tests use 4-digit synthetic ids, below the guard's floor and shorter than any real id. **Nothing had been committed** |
| 5 | **The guard missed an id written as `<id>.0`** — exactly how Excel writes it. Its regex skips numbers followed by a decimal | the same number survived in a test helper unflagged | `ID_AS_FLOAT` pattern for all-zero fractions; `234567.5` and `1.234567` still ignored; regression test |
| 6 | **The export gate's small-group rule checked exact key names only**, so `identities_without_registration: 3` would pass | running the gate on real summaries | any key containing a whole identity word is checked; 8-case regression test |
| 7 | **`catalog status` printed a non-monotonic distribution** (p75 below the median) | reading the real output | `distribution()` sorts its own input; regression test |

Also fixed during development: an `.xlsx` is a ZIP of XML and ElementTree
defends against neither zip bombs nor entity bombs, so size and DTD checks were
added. The original catalogue code merged duplicate files; it was redesigned to
mark them (D-007) before any real run.

**Key rotation.** Defect 2 made the keys created earlier in this session invalid
under the new format. Nothing downstream depended on them yet, so they were
moved, **not deleted**, to `secrets/retired-2026-11-11-rawbyte/` (mode `700`),
and every phase-2 table was rebuilt with new keys. All numbers in this report
come from the final rebuild.

---

## 8. Limitations and corrections to earlier documents

**Corrections (made in `01_DISCOVERY.md`):**

* Identities are **1,797 people in 1,800 folders**, not 1,800.
* The capture window is **2024-12-06 → 2025-11-16**, not 2025-02-27 → 2025-11-10.
  The earlier figure came from a partial load.
* QA labels are **117 rows / 108 identities**, not 117 identities.

**Limitations:**

* **Duplicates are byte-identical only.** A photo re-encoded or resized is not
  found here. Near-duplicates are a phase-6 question (they need embeddings).
* **The export gate recognises people-counts by key name.** A small count under
  a generic key, such as `{"check": "...", "count": 3}`, passes. The gate is a
  safety net, not a substitute for writing reports with groups of 10 or more.
* **Comment categories are keyword rules.** "other" holds 19 rows; the
  categories are for measuring recall in phase 6, not a classification claim.
* **The catalogue keeps `rel_path`**, which contains folder names. That is
  necessary for phase 3 and confined to the private folder (A41), but it means
  the catalogue itself must never be exported. Its `.parquet` type is blocked
  by both the commit guard and the export gate.
* **Permissions not set by this phase:** `<private>/discovery/` (`775`, file
  `664`) predates this phase and was left as found. `exports/` uses the normal
  umask because its contents are gate-approved aggregates. Both sit inside the
  `700` root. Suggested command to tighten the first (your call):
  `chmod -R go-rwx ~/bharatface-private/discovery`
* **Image size** grew 601 → 836 MB (runtime) and 741 → 977 MB (test) for
  `pyarrow`.
* **`forget` was not run with `--confirm` on real data**, deliberately: it is
  irreversible and nobody asked for an erasure. It is fully tested on synthetic
  data.

---

## 9. Owner decisions pending

| # | Decision | Evidence | Recommendation |
|---|---|---|---|
| 1 | Final status of `employee_images_batch_5` | §6.3: 0 files differ in either direction | keep `suspected_duplicate` (or record it as a confirmed duplicate); excluded either way |
| 2 | Final status of `segregation_face_images (2)` | §6.3: JPEGs all copies; **18 PNGs unknown** | look at the 18 PNGs yourself in a file browser, then decide |
| 3 | Confirm the automatic decisions D-001, D-004 … D-012 | `DATA_DECISION_LOG.md` | — |

To record a decision, create `~/bharatface-private/folder_status.yaml`, e.g.

```yaml
employee_images_batch_5: suspected_duplicate
segregation_face_images (2): reference
```

then re-run `make lab CMD="catalog build"` and `make lab CMD="split"`.
Overrides are reported as "owner decision" in every output.

---

## 10. How to run

```bash
make build
make lab CMD="init-private"                 # once; idempotent
make lab CMD="catalog build"                # ~20 s
make lab CMD="catalog check"                # exits 1 on any problem
make lab CMD="inspect-folders --out /data/private/runs/folder_inspection.json"
make lab CMD="split"
make lab CMD="research-set"
make lab CMD="qa-labels"
make lab CMD="catalog status"
make lab CMD="access-log"
make lab CMD="export /data/private/runs/<dir> /data/private/exports/<dir>"
make lab CMD="forget --employee-id <id>"    # dry run; add --confirm to erase
```

Every command runs in the no-network `lab` container with the dataset
read-only.

---

## 11. Git commands for the owner

**Claude Code ran no Git command** — no `init`, `add`, `commit` or `push`. As
of this phase the folder is still not a Git repository. If you followed the
Phase 1 commands, continue from step 2; otherwise run Phase 1's first.

```bash
cd ~/Desktop/BharatFace-1800

# 1. the hook must be active, now with the real-ID denylist behind it
git config core.hooksPath .githooks

# 2. stage and check
git add -A
git status --short
.venv/bin/python -m bharatface.privacy.guard --staged   # must say "passed ... ID denylist active"

# 3. commit
git commit -m "Phase 2: data layer

Pseudonymous Parquet catalogue of 52,881 images (1,797 identities in
1,800 folders), folder statuses with owner overrides, size-staged
duplicate detection, 13 integrity checks, 50/20/30 identity split
stratified by batch, research set (21,791 images), QA-label loader,
uncertain-folder inspection, access log, export gate and forget.
Seven defects found on real data and fixed with regression tests,
including a real employee id removed from docs and two privacy-guard
gaps closed. 206 Python and 26 frontend tests pass.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"

git show --stat HEAD
```

Before any push, the governance checklist in `06_GOVERNANCE.md` applies. The
repository must be **private** on GitHub.

---

## 12. Status and next phase

Phase 2 is complete. The catalogue is built, checked and split, every control
is tested and was exercised on real data, and the commit guard now recognises
real employee ids.

**Phase 3 — face alignment** (not started; waits for your approval): detect and
align every eligible image once, with the padded retry for tight registration
crops (finding D1), 3 workers within 4 GB, checkpoint/resume. **Stage 3a** is
the 21,791-image research set (~10 h estimated), **stage 3b** the remaining
~31,000 images. Phase 3 reads only `catalog.parquet` and `research_set.parquet`,
never the folder tree. It also needs model weights, which means a download via
the `fetch` service, so it will ask for that approval first.

**Note of 2026-12-19: `image_id` is not keyed.** `image_id` is the first 16 hex
characters of an unkeyed SHA-256 of the relative path (`stable_id(raw.rel_path)`
in `src/bharatface/data/catalog.py`, `hashing.py`). It is not an HMAC like the
person pseudonym. Anyone who holds the raw file listing (the relative paths)
can recompute the hashes and link each `image_id` to its file. Treat image ids
as linkable to files for anyone with the listing; they do not hide which file
is meant.
