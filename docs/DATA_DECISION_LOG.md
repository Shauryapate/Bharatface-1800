# Data decision log

Every decision about what data is used, excluded or held back, with the
evidence it rests on and who made it. Required by `08_DEVELOPMENT_PLAN.md` §2
(owner decision Q-D).

**Rules for this file**

- Nothing is ever deleted from the dataset. A decision changes a folder's
  *status*, never its contents.
- No employee identifier, filename or per-person number appears here. Evidence
  is counts and hashes.
- A decision made by code (a default rule) is marked **automatic** and stands
  only until the owner confirms or overrides it.
- The owner overrides any status by writing `folder_status.yaml` in the private
  folder; that file is read on every run and the reason is recorded as "owner
  decision".

| Status | Meaning | Used in research? |
|---|---|---|
| `active` | verified identity data | yes |
| `suspected_duplicate` | content matches an active folder | no, until the owner decides |
| `under_inspection` | contents or relevance unknown | no, until the owner decides |
| `reference` | review sheets and review pools | labels only |

---

## D-001 — Thirteen batch folders marked `active`

**Date:** 2026-11-11 · **Decided by:** automatic rule, pending owner confirmation
**Evidence:** each folder is named as a batch and contains identity sub-folders
named by employee id: 1,800 identity folders, 51,084 punch photos and 1,797
registration photos, every file parsed (0 unparsable names, 0 id mismatches,
0 bad timestamps). The 1,800 folders hold **1,797 distinct people** (D-010).

**Decision:** these folders are the research corpus.

---

## D-002 — `employee_images_batch_5` marked `suspected_duplicate`

**Date:** 2026-11-11 · **Decided by:** automatic rule, **owner decision pending**
**Evidence** (`PHASE_02_DATA_LAYER.md` §6.3): same batch number as
`images_batch_5`, pre-rename name. Full byte comparison: 2,340 files each,
2,340 shared relative paths, **0 files only here, 0 only there** — every file is
byte-identical in both directions.

**Decision:** excluded from the catalogue and from every count, not deleted,
not renamed, not moved. The owner decides the final status.

**What changes if the owner marks it `active` instead:** the catalogue would
gain 2,340 duplicate files and 200 identities that already exist, and every
per-identity metric would double-count them. Nothing else depends on it.

---

## D-003 — `segregation_face_images (2)` marked `under_inspection`

**Date:** 2026-11-11 · **Decided by:** automatic rule, **owner decision pending**
**Evidence** (`PHASE_02_DATA_LAYER.md` §6.3): 389 files (371 JPEG, 18 PNG) in
two sub-folders not shaped like identity folders. All 371 JPEGs are
byte-identical to active-corpus files; all 367 employee ids in its filenames
are already in the corpus. **The 18 PNGs exist nowhere else** and have not been
looked at (Claude Code does not open images).

**Decision:** excluded from the catalogue until the owner decides. Not deleted.
**Owner action:** view the 18 PNGs locally, then record a status in
`folder_status.yaml`.

---

## D-004 — `segregation_face_images` marked `reference`

**Date:** 2026-11-11 · **Decided by:** automatic rule
**Evidence:** holds the 14 reviewer spreadsheets and a pool of review images,
in folders named by batch rather than by identity.

**Decision:** its **labels** are loaded (pseudonymised, category only); its
**images** are not catalogued and are not used as research data. The labels
give recall of noise detection in phase 6 and are never used for precision
(finding D5).

---

## D-005 — Three identities have no registration photo

**Date:** 2026-11-11 · **Decided by:** automatic rule
**Evidence:** `has_registration = false` for 3 of 1,797 identities. These are
not the three identities of D-010.

**Decision:** they stay in the catalogue and in the split. They cannot appear
in cross-quality protocols (P1, P3 gallery) for want of a reference image, and
protocol construction in phase 4 skips them with a logged count rather than
dropping them from the corpus.

---

## D-006 — Images whose folder id and filename id disagree are not catalogued

**Date:** 2026-11-11 · **Decided by:** automatic rule
**Evidence:** the adapter counts such files as `id_mismatch`. Measured: **0**.
The rule stands for future data.

**Decision:** such a file is counted and skipped, never reassigned to either
id. Guessing which id is correct would silently repair exactly the label noise
that phase 6 exists to measure.

---

## D-007 — Duplicates are marked, never merged or removed

**Date:** 2026-11-11 · **Decided by:** automatic rule (A16, A16b)
**Evidence:** SHA-256 of file contents, staged by size. Measured in the active
corpus: **16 duplicate pairs** (3 registration, 13 punch). See D-011.

**Decision:** a byte-identical copy keeps its own catalogue row with a
`duplicate_of` pointer and `usable = false`. It is excluded from research
counts but remains visible and reversible.

---

## D-008 — Split frozen at train 50 / val 20 / test 30 by identity

**Date:** 2026-11-11 · **Decided by:** owner decision Q-F, implemented here
**Evidence:** keyed hash of the pseudonymous id, cut per batch. Measured:
train 900 · val 357 · test 540 of 1,797 (50.1 / 19.9 / 30.1 %); every
100-folder batch exactly 50/20/30.

**Decision:** this split is now fixed. Test is opened once, in phase 11, and
that access is logged. Re-running the split on the same catalogue and key
reproduces it exactly; changing the key would invalidate every result that
depends on it.

---

## D-009 — Research set: all registrations plus up to 24 punches per identity

**Date:** 2026-11-11 · **Decided by:** owner decision Q-A, rule from
`02_RESEARCH_PLAN.md`
**Evidence:** punch counts are extremely skewed (max 502, median 7). Measured
research set: 21,791 images (1,794 registrations + 19,997 punches), 532
identities at the cap.

**Decision:** experiments run on this subset; phase 3 still aligns every
eligible image, so the remainder is available for enrolment history (phase 12)
and for a sensitivity check with a different cap.

---

## D-010 — 1,800 folders are 1,797 people

**Date:** 2026-11-11 · **Decided by:** automatic rule, pending owner confirmation
**Evidence:** `catalog check`: 3 employee ids each own an identity folder in two
different batches (159 images between them). Each of the three has the same
registration photo filed in both folders.

**Decision:** each is **one identity**, with one pid, one batch key (the first
folder in sorted order) and one split, so their photos can never fall into two
splits. The duplicate registration copy is marked by D-007. Per-identity counts
use 1,797 from now on.

---

## D-011 — Thirteen punch photos stored twice inside one person's folder

**Date:** 2026-11-11 · **Decided by:** automatic rule (D-007)
**Evidence:** 13 byte-identical punch pairs, each within a single identity's
folder under two different filenames, across 13 identities.

**Decision:** the second copy is marked `duplicate_of` and excluded from
research. Keeping both would create a "genuine pair" with similarity 1.0 in the
same-quality protocol (P2) and flatter the results.

---

## D-012 — Nine review-sheet rows have no employee id

**Date:** 2026-11-11 · **Decided by:** automatic rule
**Evidence:** 9 of 126 rows hold a non-numeric two-character value in the `Id`
column.

**Decision:** counted and skipped. The remaining 117 rows cover 108 identities,
all 108 matched to the catalogue. Free-text comments are reduced to a category
and never stored.

---

## D-013 — 26 people have no detectable face in their only registration photo

**Date:** 2026-11-12 · **Decided by:** automatic rule, **owner decision pending**
**Evidence:** phase-3 alignment of all 52,865 usable images. 26 of the 1,794
registration photos give no SCRFD face even with the padded retry (1 of the
51,071 punch photos does the same). Each of these 26 identities has only one
registration photo, so **26 identities have no aligned registration**. The
secondary detector (YuNet) does find a face in 13 of the 26. Counts from an
aggregate-only audit; no image was opened by the assistant.

**Decision (automatic, until the owner decides):** nothing is excluded or
replaced. The images keep status `no_face` in `detections.parquet`. Studies that
need a registration template (phase 4 onward) use the **1,768 identities with an
aligned registration** and report the 26 (plus the 3 identities that have no
registration photo at all, D-010/phase 2) as "not enrollable" rather than
silently dropping them. Options for the owner, with phase 4 numbers to inform
them: (a) use the YuNet crop where SCRFD failed (13 identities); (b) enrol those
people from an early punch photo instead; (c) keep them out of enrolment and
count them as enrolment failures, which is what a deployed system would face.

**Phase-4 evidence (2026-11-12, validation split, aggregates only).** In val,
5 of 357 identities (1.4 %) cannot be enrolled from SCRFD crops; YuNet crops
enrol 3 of them (failure to enrol 0.56 %). With the permissive SFace model,
YuNet crops are nevertheless worse overall (P1 end-to-end miss rate at FMR
0.001: 12.2 % vs 7.8 %, paired interval excludes 0). The enrolment failures
cost the baseline (ArcFace on SCRFD crops) 0.19 points of end-to-end miss
rate at FMR 0.001 (3.13 % vs 2.94 % comparison level). Option (a) with the
ArcFace model on YuNet crops for the SCRFD failures only has not been measured
yet; it is a small follow-up for phase 6 or 7. Recommendation unchanged: keep
counting them as enrolment failures until then.

---

## D-014 — Unusual alignments are kept and flagged, not removed

**Date:** 2026-11-12 · **Decided by:** automatic rule
**Evidence:** of 52,838 aligned images, 422 (398 punch, 24 registration) carry
at least one geometry flag: eye distance under 20 px (241), roll over 30° (77;
9 over 90°, i.e. upside-down or a mis-detection), yaw proxy over 0.5 (177), or
alignment residual over 8 px (152). 7,561 images contain more than one face; in
612 punch photos the second face is more than half the size of the largest, in
131 more than 80 %. On the 21,791 images where both detectors ran, they chose a
different face (box IoU < 0.5) in 116.

**Decision:** every row stays, with its measurements. The largest face is the
probe (plan rule); no image is removed for geometry alone. These counts are the
input to the noise audit (phase 6) and the quality study (phase 8), where a
human reviewer sees the flagged images in the secure interface and decides. A
threshold chosen now, before anyone has looked, would be a guess.

---

## D-015 — Automatic exclusion list from the noise audit (provisional)

**Date:** 2026-11-12 · **Decided by:** automatic rule (A73, A76, A80), **owner review pending**
**Evidence:** phase-6 audit of the 1,257 train and validation identities
(1,246 judgeable). 231 identities flagged; 580 photos excluded across 223
identities: 278 outside their identity's main cluster, 118 from 11 identities
whose registration disagrees with their punches, 111 from the smaller identity
of 44 suspected same-person pairs, 42 from 22 two-photo identities whose photos
disagree, 31 near-duplicate copies across identities. QA labels: the audit
flags 12 of 16 identities with an identity complaint (75 %, interval 50–90 %),
against 17 % of unlabelled identities.

**Decision:** the clean protocol lists (`protocols/val-clean`) exclude these
photos. The list is **provisional**: the owner's review of 50 blinded items
measures how often the audit is right and overrides it item by item; after the
last decision, `noise freeze` writes the final list and the clean lists are
rebuilt. Raw lists stay frozen and are always reported next to clean ones.
Nothing in the dataset changes.

---

## D-016 — Meaning of registration-photo timestamp unknown

**Date:** 2026-11-15 · **Decided by:** owner decision: recorded as an acknowledged, unresolved limitation · **Resolution:** pending confirmation from the attendance-system/data owner
**Evidence:** a registration photo's `captured_ms` is the epoch-millisecond
number parsed from its file name (pattern `profile_<epoch_ms>_<employee_id>`;
`src/bharatface/data/records.py`, `PROFILE_NAME` and `parse_filename`). The
only check is a plausible range (2001–2100; 0 failures in phase 2); no EXIF or
file-system time is read. No source documentation establishes whether the
number represents capture, upload, synchronisation, replacement or actual
registration time. Phase-7 RQ4 uses each person's earliest registration-photo
timestamp as its elapsed-time reference; 385 of 4,083 raw probes (9.4 %)
precede it (clean 379, clean-sface 354) and were excluded by the frozen
protocol. Counts from the P4 metadata; no image or individual record was
inspected.

**Decision:** the timestamp is treated as an unverified reference time, not as
a verified registration or capture date. Nothing in the dataset, the frozen
plan, the protocols or the recorded results changes. Consequences, recorded
with the results (`phases/PHASE_07_CORE_STUDIES.md` §6.4):

- the uncertainty affects the interpretation of elapsed-time bins, H4b
  testability and probe selection;
- the within-person H4a slope is insensitive to a constant per-person
  timestamp offset, but remains conditional on probe selection;
- RQ1 and RQ2 do not depend on this timestamp.

Resolution requires confirmation from the attendance-system/data owner of what
the number records. That confirmation is a non-blocking follow-up.
