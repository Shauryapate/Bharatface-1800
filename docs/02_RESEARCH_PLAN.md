# 02 — Research plan

## Direction chosen

**An evaluation lab, not a new face model.** With no GPU, training a face
network is out of reach, and the pretrained baseline is already strong. What
this corpus can support, and what most portfolio projects lack, is rigorous
measurement of where recognition breaks under real conditions, followed by
small CPU-trainable fixes evaluated on people the fix has never seen.

Alternatives considered and rejected:

| Alternative | Why not |
|---|---|
| Publish a benchmark dataset | Employee biometric data; no permission to publish |
| Fine-tune or distil a CNN | Needs GPU; cloud GPU means uploading faces |
| Attendance fraud product | Already built as PunchGuard-AI |
| Demographic fairness audit | No labels |

## Research questions

Each has a hypothesis written before any test-split number is seen.

| ID | Question | Hypothesis | Main metric |
|---|---|---|---|
| RQ1 | How much harder is registration-vs-punch matching than punch-vs-punch for the same people? | Cross-quality miss rate is at least 2× the same-quality miss rate at a 1-in-1,000 false match rate. | FNMR at FMR = 0.001 |
| RQ2 | Which freely available models give the best accuracy per CPU millisecond, and what does a permissive licence cost in accuracy? Does the detector choice matter on tight registration crops? | A permissively licensed pair (YuNet + SFace) is measurably worse than research-only `buffalo_l`; the gap is larger on the cross-quality track. | FNMR at FMR = 0.001; ms per image; face-found rate |
| RQ3 | Can an image-quality score predict which genuine comparisons will fail? | A learned score beats blur and detector confidence at removing failures. | Error-versus-discard curve; area under it |
| RQ4 | Does a registration photo "age" over 8.5 months? | Genuine similarity falls with elapsed time after controlling for quality; a rolling template recovers most of the loss. | Similarity slope per 100 days; FNMR by time bin |
| RQ5 | How much label noise is in the folders, and how far does it distort measured accuracy? | Automatic detection recovers most QA-labelled identity problems; cleaning lowers measured FNMR noticeably. | Recall on QA labels; FNMR raw vs cleaned |
| RQ6 | Can small models trained on frozen embeddings narrow the cross-quality gap? | Quality-aware score fusion lowers cross-quality FNMR on unseen identities; calibration makes scores usable as probabilities. | FNMR at FMR = 0.001; calibration cost (Cllr) |
| RQ7 | Does accuracy differ by capture condition (hour of day, pose, brightness, batch)? | Night-hour and high-pose punches have higher miss rates. | FNMR by condition, with intervals |
| RQ8 *(stretch)* | Which face regions drive a match decision? | Occluding the eye region lowers similarity most. | Similarity drop per occluded cell |

RQ1, RQ3, RQ5 and RQ6 are the core. RQ2 and RQ4 follow. RQ7 and RQ8 are done
only if time allows.

## Data protocols

**Identity-disjoint split, fixed once.** Each identity goes to *train*
(50%), *val* (20%) or *test* (30%) by a keyed hash of its pseudonymous ID,
stratified by batch. Learned components train on train and are tuned on
val. Test is opened once, in the final evaluation phase, and that access is
logged. (Revised from 60/40 dev/test because training is now in scope.)

| Protocol | Probes | References | Used for |
|---|---|---|---|
| P1 cross-quality verification | punch photos | own registration (genuine); other identities' registrations (impostor) | RQ1, RQ2, RQ6 |
| P2 same-quality verification | punch photos | same identity's punches on a different day (genuine); other identities' punches (impostor) | RQ1 |
| P3 identification | punch photos | gallery of registration photos. Open-set: the registrations of a held-out half of the evaluated identities are left out of the gallery, making their punches non-mated probes. | RQ2 |
| P4 longitudinal | P1 genuine pairs, binned by days since registration | — | RQ4 |
| P5 quality | P1 genuine pairs with a quality score per probe | — | RQ3 |

Rules for all protocols:

- At most *k* probes per identity (default 24, spread across the timeline) so
  heavy users do not dominate.
- Two lists: **raw** (folders as delivered) and **clean** (after the RQ5 noise
  audit). Both are reported.
- Pair lists are frozen files with a content hash.

## Metrics and statistics

- Verification: FMR, FNMR, DET curve, equal error rate, FNMR at FMR of 0.01,
  0.001 and 0.0001. A rate is reported only when at least 10 errors of that
  kind are expected; otherwise "not estimable".
- Identification: rank-1 and rank-5 hit rate, FNIR at fixed FPIR.
- Quality: error-versus-discard curves.
- Calibration: Cllr and reliability diagrams.
- **Uncertainty:** 95% intervals by bootstrap over identities. Comparisons
  from one person are correlated, so resampling pairs would understate error.
- **Comparing two methods:** paired bootstrap over the same identities.

## Threats to validity

| Threat | Handling |
|---|---|
| Label noise inflates miss rates | RQ5 first; raw and clean lists |
| Tuning on the test split | Fixed split, access log, one-shot final evaluation |
| The noise audit uses the same model it later evaluates | The clean list is built with one fixed model and frozen; stated as a limitation |
| Sampled subset is not the corpus | Sampling rule is fixed and documented; sensitivity check with a different cap |
| Results do not transfer to other populations | Stated; no general claims |
| Small QA label set (117) | Intervals reported; no precision claim |
| Harness bugs | Metrics tested against cases with known answers; public-data sanity check |

## Additional evaluations (from plan revision 2)

| Evaluation | Rule |
|---|---|
| Fine-tuning decision | Fine-tune only if the pre-stated rule in `08_DEVELOPMENT_PLAN.md` §7 holds on val after cleaning |
| Exported model | ONNX (and INT8 if accuracy holds) checked against the original for embedding parity and accuracy, then timed on this CPU |
| Enrolment | A new identity is enrolled from photos only; accuracy and the unchanged weight hash are tested |
| Personal/family generalisation | Consenting adult volunteers, test-only, never used for training or tuning; with few volunteers results are reported as cases, not rates |

## Public sanity check (optional)

Optional phase. A public dataset is chosen only after its licence and
suitability are checked and the owner approves the download. The harness
must then land close to published accuracy for the same model. This lets a reader verify the code without the
private corpus. LFW's licence status is unclear (see `04_DECISIONS.md`), so
nothing from it is redistributed.
