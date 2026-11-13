# 06 — Governance

This is a working checklist, not legal advice. The employer's legal or
privacy contact has the final word.

## Who holds what

| Item | Position |
|---|---|
| Data | Attendance photos of real employees, collected for attendance verification |
| Likely data fiduciary | The organisation that operates the attendance system |
| This project's use | Personal research and a portfolio. That is a **different purpose** from the one the photos were collected for. |

## Permissions

| ID | Item | Status (2026-11-11) |
|---|---|---|
| B1a | Use of the photos for internal research | **Granted** (owner confirmation) |
| B1b | Publication of aggregate results | **Not granted.** Needs separate authorisation |
| B2 | External cloud processing (e.g. Kaggle GPU) | **Not granted.** Needs explicit company authorisation |
| B3 | Code licence / public release | **None.** Private project |

Consequences: all results stay private; no upload of any employee data
anywhere; the repository on GitHub, if the owner pushes it, contains code and
documentation only and should be a private repository.

## India's DPDP Act 2023 — points that apply

| Point | What it means here |
|---|---|
| Purpose limitation | Reuse for research needs the fiduciary's authorisation (B1) |
| Lawful basis | Employment-related processing is a recognised legitimate use for the employer; that does not extend to an individual's side project by itself |
| Research exemption | The Act has an exemption for research and statistical processing where no decision about a specific person is taken and prescribed standards are met. Whether it applies here is for the employer's legal contact to confirm. |
| Security safeguards | Local-only processing, pseudonymous IDs, restricted folder permissions, disk encryption recommended |
| Erasure | `forget <id>` removes one person's derived data; all derived data deleted at project end |
| Rules | DPDP Rules were notified in late 2025 with phased commencement. Check which obligations are in force when the project runs. |

## Hard rules

1. No image, crop, embedding or real ID leaves the machine: no cloud storage,
   no cloud GPU (unless B2 is granted), no paid or free online API, no
   screenshot in a README.
1a. **This includes the AI coding assistant.** Claude Code is an online
   service: anything it reads is sent to its provider. It never opens
   employee photos or crops, and commands it runs on private data print only
   counts and aggregate metrics, never IDs or filenames. Face checks are done
   by the owner in the local review interface.
2. No private file is committed to git. A commit hook enforces it.
3. No face appears in any public figure. Public figures are curves and tables.
4. No output table shows a group of fewer than 10 identities.
5. No decision about any individual is taken from this project's outputs.
6. No demographic attribute is inferred.
7. Embeddings are treated as biometric data, the same as photos.

## Access and retention

| Item | Rule |
|---|---|
| Private folder | one user account, permission 700, on an encrypted disk if available |
| Pseudonymisation key | private folder only; never printed or logged |
| Access log | every command reading private data appends a line |
| Retention | crops and embeddings deleted when the project ends or permission is withdrawn, whichever is first |
| Raw photos | never copied or modified; read in place |
| Deletion proof | the delete command logs counts of files removed |

## Personal/family volunteers (phase 13)

- Voluntary, written, informed consent per person, stored privately.
- **Adults only** (owner decision Q-E). Small samples are reported as
  individual examples, not accuracy rates.
- Photos kept in `volunteers/`, separate from employee data.
- Used for testing only: never for training, tuning or threshold setting.
- Withdrawal at any time; `forget` deletes that person's photos, crops,
  embeddings and results, and the deletion is logged.
- Never uploaded, never shown outside the local dashboard.

## Public demo (phase 15)

- Separate demo build and backend entrypoint; private routers are not
  included.
- Synthetic data only; no employee or volunteer image, embedding, ID or
  result.
- No visitor uploads.
- A privacy gate test must pass before any deployment.
- Deployment to Vercel or Render only with the owner's explicit approval,
  given at that time.

## Uncertain dataset folders

The suspected duplicate batch and `segregation_face_images (2)` are never
modified. Their status changes only by owner decision, recorded in
`DATA_DECISION_LOG.md`.

## Project end (phase 17)

Private archive of code and documents; derived biometric data (crops,
embeddings, galleries, volunteer data) deleted or retained only as the
company's retention policy allows, with the action logged.

## Checklist before every push (code and docs only)

- [ ] `export` gate passed
- [ ] no file under the private folder referenced by absolute path in docs
- [ ] no employee ID, name or batch name that identifies a client site
- [ ] private-corpus numbers in committed files are **aggregates only** (no group
      under 10 people, no ID, no per-person value), and only because the
      repository is private (owner decision 2026-11-12); publishing them
      anywhere else still needs B1b
- [ ] repository is private
- [ ] for any deployment: privacy gate passed and owner approval recorded
