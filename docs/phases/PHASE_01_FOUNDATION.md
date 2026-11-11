1234# Phase 1 — Environment & foundation

**Status:** complete · **Dates:** 2026-11-11 · **Plan:** `08_DEVELOPMENT_PLAN.md` §5, phase 1
**Contains no employee identifiers, filenames, photos or per-person numbers.**

---

## 1. Objective and requirements

Build the skeleton every later phase stands on: a reproducible environment, a
Python research library, a backend, a frontend, container isolation for private
data, and an automatic guard that stops private data from ever entering Git.

| # | Requirement (source) | How it was met | Evidence |
|---|---|---|---|
| R-1 | Rootless Docker, side by side with the system Docker that another project uses (plan §3, A26, A27) | Only `docker-ce-rootless-extras`, `uidmap`, `slirp4netns` installed; default context left pointing at the system engine; BharatFace selects the rootless context in its own Makefile | §6.1, §6.2 |
| R-2 | Nothing leaves the machine from a private job (Q1, rule 2) | `lab` service runs with `network_mode: none`; verified by a connection attempt that fails | §6.2 test D |
| R-3 | 3 workers, 4 GB memory, enforced, not merely requested (Q2, A5b) | Compose `cpus`/`mem_limit`/`memswap_limit`; cgroup limit read from inside the container and an over-limit allocation killed | §6.2 tests B, C |
| R-4 | FastAPI backend, separate HTML/CSS/JS frontend, redesignable independently (Q-B, F1–F3, A28) | `backend/bharatface_api` (no layout code) and `frontend/` (no Python); OpenAPI is the only contract | §4.3, §4.4 |
| R-5 | Private app and public demo separated in code, not by a flag (F6, A29) | Two entrypoints; the demo imports no private router; a test asserts private modules are never loaded | §4.3, §7 |
| R-6 | Claude Code never sees employee data (Q5, A24) | No command in this phase opens an image; CLI prints `<configured>` instead of paths; logging redacts paths and filenames | §4.2 |
| R-7 | Private data cannot be committed (governance) | Pre-commit hook + CI job running a standard-library privacy guard that fails closed | §4.5 |
| R-8 | Lint and synthetic tests in CI, no automatic push (Q7) | GitHub Actions `ci.yml`, two jobs, read-only permissions, no deploy step | §4.6 |
| R-9 | No public licence (Q8, A23) | `PRIVATE_NOTICE.md`; `Private :: Do Not Upload` classifier | §4.7 |
| R-10 | Docker-versus-native speed measured, not assumed (plan §5) | Identical single-thread benchmark run both ways | §6.3 |

**Out of scope for this phase (by design):** any reading of the dataset, model
weights, authentication (phase 6), charts (phase 4, A37).

---

## 2. Work performed, in order

1. Inspected the existing Docker installation read-only and found that another
   project (MoneyLens) depends on Ubuntu's `docker.io` engine, which Docker's
   own `docker-ce` package would replace. Chose route A: take only the rootless
   add-on (decision A26).
2. Produced a real dry-run result without `sudo` by running `apt-get install -s`
   as the normal user against copied package lists (A34): **5 new packages, 0
   removed, 0 upgraded.**
3. The owner ran the three privileged steps (apt key, repository, install).
4. Ran `dockerd-rootless-setuptool.sh install --force`, then set the default
   context back to `default` so MoneyLens keeps talking to the system engine
   (A27).
5. Wrote the research library (`src/bharatface`): configuration, redacting
   logger, CLI, CPU benchmark.
6. Wrote the privacy guard (`src/bharatface/privacy/guard.py`), the pre-commit
   hook and the CI workflow.
7. Wrote the backend (`backend/bharatface_api`): shared app factory, private
   and demo entrypoints, health/system/demo routers, Pydantic schemas.
8. Wrote the frontend (`frontend/`): design tokens, responsive shell, hash
   router, API client, overview page, placeholder pages, unit tests.
9. Wrote the container layer: two multi-stage Dockerfiles, `compose.yaml` with
   seven services, `Makefile`, `.dockerignore`, `.env.example`.
10. Verified the engine pairing (hello-world, cgroup limit, OOM kill, network
    isolation), built every image, ran both test suites inside Docker and
    measured Docker against native.

---

## 3. Architecture and workflow

```
                      ┌──────────────────────────────────────────┐
                      │  rootless dockerd  (your user, no root)  │
                      │  /run/user/1000/docker.sock              │
                      └──────────────────────────────────────────┘
   make <target> ──────────────┘   (DOCKER_CONTEXT=rootless, set only here)

  test        lint + pytest + guard      network: none   2 CPU / 2 GB
  lab         jobs on private data       network: none   3 CPU / 4 GB   ro dataset mount
  bench       same limits, no mounts     network: none
  api         app_private:app            127.0.0.1:8000  1 GB
  web         Vite dev server            127.0.0.1:5173  proxies /api → api
  demo        app_demo:app               127.0.0.1:8001  512 MB
  web-demo    Vite dev server (demo)     127.0.0.1:5174  proxies /api → demo
  web-check   eslint + vitest + builds   network: none   1 GB

  Layering (imports point one way only):

     frontend  ──HTTP──▶  backend/bharatface_api  ──import──▶  src/bharatface
     (no Python)          (no layout, no research maths)        (no web code)
```

Two things are deliberately one-directional:

* **The frontend never imports Python and the backend never renders HTML.**
  The browser receives JSON described by the OpenAPI schema, so the whole UI can
  be redesigned without touching the server (F3).
* **The research library knows nothing about HTTP.** It can be driven from the
  CLI inside the no-network `lab` container, which is how every private job will
  run from phase 2 onward.

### How a private job will flow (from phase 2)

```
make lab CMD="..."
   → compose starts `lab` in the rootless engine
   → dataset bind-mounted READ-ONLY at /data/dataset, private folder read-write
   → network_mode: none  → the process cannot reach any network, by kernel config
   → CLI prints counts and aggregate metrics; the redacting logger strips paths
   → Claude Code sees only that output (A24)
```

---

## 4. Code walkthrough

### 4.1 `src/bharatface/config.py` — one validated settings object

Three layers, lowest priority first: `defaults.yaml` inside the package → an
optional YAML file (`BF_CONFIG` or `--config`) → environment variables listed in
`ENV_OVERRIDES`. `_deep_merge` merges nested sections instead of replacing them,
so a file that sets only `resources.max_workers` keeps every other default.

```python
ENV_OVERRIDES = {"BF_MAX_WORKERS": ("resources", "max_workers"), ...}
```

Each variable maps to a `(section, key)` pair, so adding an override is one line
and the environment can never introduce a key the schema does not know.

The result is **frozen dataclasses** (`Settings`, `Paths`, `Resources`,
`ServerSettings`). Nothing can mutate configuration half-way through a long run
— a real risk when a 10-hour alignment job is resumed.

Validation refuses impossible values rather than clamping them:

```python
if not 1 <= resources_.max_workers <= resources_.worker_ceiling:
    raise ConfigError(...)
```

`worker_ceiling: 8` and `memory_ceiling_gb: 12` exist so a typo (`max_workers:
30`) cannot exhaust the laptop while MoneyLens's containers are also running.
`ConfigError` messages name the *setting*, never the path — `test_missing_config_
file_message_has_no_path` enforces that.

`Settings.source` records where values came from (`"defaults+env:BF_MAX_WORKERS"`),
which is what `bharatface info` prints for diagnosis without revealing paths.

### 4.2 `src/bharatface/logs.py` — redaction as a safety net

`RedactingFilter` sits on the handler, so **every** record is rewritten before it
reaches a stream — including records from third-party libraries and exception
tracebacks:

```python
record.msg, record.args = self.redact(record.getMessage()), ()
```

The message is rendered first and the args cleared, so a `%s` that would later
expand into a path cannot slip through. Replacement pairs are sorted
**longest-first**, so the private folder inside the home directory is replaced
with `<PRIVATE>` before the home prefix can turn into `~`
(`test_nested_paths_replace_longest_first`). A regex additionally replaces
anything shaped like a dataset image filename with `<IMAGE_FILE>`.

This is a net, not a licence: code is required to log counts.

### 4.3 `backend/bharatface_api` — two apps, one factory

`factory.py` builds a FastAPI instance with the cross-cutting concerns and **no
routes**: CORS restricted to the configured origins, three security headers on
every response, and a catch-all exception handler that returns a fixed
`{"detail": "internal error"}` — exception text can contain a path, so it is
never echoed.

`allow_credentials=mode == "private"` — cookies are only ever permitted on the
local app, because the demo has nothing to authenticate and credentialed CORS on
a public host is an unnecessary risk.

The separation that matters (A29):

| | `app_private.py` | `app_demo.py` |
|---|---|---|
| Routers | `common.health`, `private.system` | `common.health`, `demo.info` |
| Config | `load_settings()` | environment only (`CORS_ORIGINS`) |
| `/docs` | yes | **no** (`docs_url=None`, `openapi_url=None`) |

`app_demo.py` does not import `routers.private` at all. This is not a
convention: `test_demo_import_does_not_load_private_code` imports the demo app in
a clean interpreter and asserts no private module appears in `sys.modules`. A
future mistake that wires a private router into the demo fails CI.

Phase 1 routes are deliberately boring: `/api/v1/health`, `/api/v1/system`
(configuration *flags* and limits, never paths) and `/api/v1/demo/info`. Every
response is a Pydantic model in `schemas.py`, with `Literal` types so the mode
cannot drift, and the generated OpenAPI schema is the frontend's contract.

### 4.4 `frontend/` — plain HTML, CSS and JavaScript

No UI framework (Q-B: explainable line by line, no lock-in). Vite is a dev
server and bundler only.

* **`dom.js`** — a 30-line element builder. Every string becomes a **text node**:
  ```js
  parent.append(child instanceof Node ? child : document.createTextNode(String(child)));
  ```
  There is no `innerHTML` anywhere in the app, so API data cannot inject markup.
  XSS is prevented by construction rather than by escaping discipline.
* **`api/client.js`** — the only module that calls `fetch`. One `AbortController`
  timeout per request, errors normalised to `ApiError`. Pages never see a raw
  response, so the transport can change without touching a page. The timeout is
  30 s in demo mode and 8 s locally, because a free-tier API sleeps and needs
  time to wake (F4).
* **`router.js`** — hash routing (`#/overview`). A hash route needs no server
  rewrite rules, so the identical build works on `localhost` and on static
  hosting (phase 15).
* **`config.js`** — reads `VITE_APP_MODE` / `VITE_API_BASE_URL`, validates the
  mode against a fixed set and returns a frozen object. Nothing else reads
  `import.meta.env`.
* **`data/routes.js`** — one source of truth for navigation. `privateOnly: true`
  pages (review queue, volunteers) are filtered out of the demo build by
  `routesForMode`, so the public demo has no link to a private feature.
* **`components/shell.js`** — sidebar, top bar, content region. Keyboard and
  screen-reader details are built in: `aria-current="page"` on the active link,
  `aria-expanded` on the mobile menu button, a focusable `<main>` that receives
  focus on navigation, `role="status"` on the API pill.
* **`theme.js`** — light/dark. Every `localStorage` access is wrapped in
  `try/catch`, because storage throws in a private window; the app then still
  works and simply forgets the choice.
* **`styles/`** — 553 lines of CSS: `tokens.css` holds colour, spacing and type
  as CSS variables with a dark-mode override, and the other three files consume
  only tokens. A redesign is a token change.

`vite.config.js` reads the proxy target from `process.env.BF_PROXY_TARGET`,
**without** the `VITE_` prefix, so the backend's internal address is only ever
known to the dev server and never reaches browser code.

### 4.5 `src/bharatface/privacy/guard.py` — the gate on Git

Standard library only and it **fails closed** (A35): if the check cannot run, the
commit is blocked. It runs in four modes — `--staged` (the hook, which reads
*index* content via `git show :path`, not the working copy, so a clean file
cannot be staged dirty), `--tracked` (CI), `--tree` (no Git needed) and
`--paths`.

What it blocks:

| Rule | Why |
|---|---|
| ~60 blocked extensions: images, `.npy`/`.parquet`/`.pkl`, weights, spreadsheets, archives, databases | the file types private data actually takes |
| Paths under `models/`, `data/`, `private/`, `runs/`, `crops/`, `embeddings/`, `bharatface-private/` | private working folders |
| `.env` and any `.env.*` except the three documented examples | credentials |
| Any file with a NUL byte in its first 8 KB, or over 1.5 MB | catches a renamed binary |
| Text matching a dataset image filename pattern | leaked filename |
| Text containing a **known employee ID** | leaked identifier |

The ID check is the interesting one (A36). The repository must not contain a
list of employee IDs — that would *be* the leak. So the guard extracts every
5–8 digit token, computes `HMAC-SHA256(key, token)` and compares the digest
against a denylist; both key and digests live in the private folder, outside the
repository. The regex deliberately ignores digits inside a longer number or a
decimal, so version strings and measurements do not trigger it.

The report prints the path and the rule and **never the matched text**
(`test_report_never_prints_the_match`). If the path itself looks sensitive it is
printed as `<redacted path 1>`.

The escape hatch is a hash, not a name: `.privacy-allowlist` holds
`<sha256>  <path>` lines, so an allowlisted file that changes is blocked again
(`test_allowlist_by_hash`) and the allowlist cannot be used to wave through
future content.

### 4.6 Containers

`docker/python.Dockerfile`, three stages:

* `builder` installs `requirements.lock` into `/opt/venv`, then installs the
  project with `--no-deps` — the lock file is the single source of versions, so a
  build cannot silently resolve something new.
* `runtime` copies the finished virtualenv only (no compiler, no pip cache) and
  pins `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1`. BLAS otherwise
  starts a thread per core inside each of 3 workers and oversubscribes an 8-CPU
  laptop. `BF_IN_CONTAINER=1` lets the benchmark label its own result.
* `test` adds `git`, because the privacy-guard tests drive a real repository.

No weights and no data are ever copied into an image; both are mounted.

Every service shares a hardening anchor: `read_only: true` root filesystem,
`tmpfs` for `/tmp`, `cap_drop: [ALL]`, `no-new-privileges`. Containers run as
container root, which under rootless Docker *is* the unprivileged host user
(A33) — so files written to the private folder belong to the owner, while a
non-root container user would write files owned by a subordinate UID.

`memswap_limit` is set equal to `mem_limit` on every limited service. Without
it, Docker allows swap equal to the memory limit again, and a job that should
fail fast at 4 GB would instead crawl through 8 GB of swap.

The two Vite services mount live source through the `x-web-source` anchor:
`src/`, `public/`, `index.html`, `vite.config.js` and the two mode files, each
read-only and each a path that already exists in the image. `node_modules` is
never bind-mounted, so Node runs the versions installed from
`package-lock.json` at build time and the container writes nothing into the
project folder. (§7 records why the simpler "mount the whole folder" version
could not start.)

The `Makefile` exports `DOCKER_CONTEXT=rootless` **in one place**, so no command
in this project can reach MoneyLens's engine, and nothing in the environment has
to be changed for other projects to work.

### 4.7 `src/bharatface/bench.py` — the Docker-versus-native measurement

The workload mirrors the per-image arithmetic of later phases without any model
or any real image: a synthetic frame is resized, converted to grey, filtered with
a Laplacian (the blur measure used for quality), cropped to 112×112 and
multiplied by a 512×512 matrix (embedding-sized). `cv2.setNumThreads(1)` and the
thread environment variables keep it single-threaded, so the number reflects one
worker. It reports the **median of 5 repeats** plus min and max, with Python,
NumPy and OpenCV versions, and is only meaningful relative to another run on the
same machine.

---

## 5. Files created

| Area | Files |
|---|---|
| Library | `src/bharatface/{__init__,__main__,config,logs,cli,bench}.py`, `defaults.yaml`, `privacy/{__init__,guard}.py` |
| Backend | `backend/bharatface_api/{__init__,factory,app_private,app_demo,schemas}.py`, `routers/{common/health,private/system,demo/info}.py` + package inits |
| Frontend | `index.html`, `vite.config.js`, `package.json`, `package-lock.json`, `eslint.config.js`, `.prettierrc.json`, `.prettierignore`, `.env.private`, `.env.demo`, `.dockerignore`, `public/favicon.svg`, `src/{main,config,router,dom,theme,icons}.js`, `src/api/client.js`, `src/components/{shell,card}.js`, `src/pages/{overview,placeholder}.js`, `src/data/{routes,phases}.js`, `src/styles/{tokens,base,layout,components}.css`, 5 `*.test.js` |
| Containers | `docker/python.Dockerfile`, `docker/frontend.Dockerfile`, `compose.yaml`, `.dockerignore`, `.env.example` |
| Tooling | `Makefile`, `pyproject.toml`, `requirements.lock`, `.gitignore`, `.githooks/pre-commit`, `.github/workflows/ci.yml` |
| Tests | `tests/{conftest,test_config,test_logs,test_cli,test_api,test_privacy_guard}.py` |
| Docs | `PRIVATE_NOTICE.md`, `README.md`, this file; `04_DECISIONS.md` A33–A37; `07_STATUS.md` |

Nothing was modified or removed outside `docs/`. The raw dataset was not read,
moved or touched in this phase.

---

## 6. Tests and measurements

### 6.1 Rootless engine

```
$ make docker-check
unix:///run/user/1000/docker.sock
rootless=yes cgroup=2 server=29.1.3
```

The daemon runs as a user service (`rootlesskit`, `--net=slirp4netns`,
`--disable-host-loopback`). The default context still points at
`unix:///var/run/docker.sock`, so MoneyLens is unaffected.

### 6.2 Engine-pairing verification

Ubuntu's engine (29.1.3) paired with Docker's rootless scripts (29.9.3) is an
untested combination (plan §3), so the three properties the project depends on
were each verified rather than assumed.

| # | Test | Command | Result |
|---|---|---|---|
| A | engine works at all | `docker run --rm hello-world` | "Hello from Docker!" |
| B | memory limit reaches the kernel | read `/sys/fs/cgroup/memory.max` in a `--memory=256m` container | `268435456` = exactly 256 MiB |
| C | the limit is enforced | allocate 400 MB in that container | killed, exit **137** (OOM) |
| D | network isolation is real | connect to `1.1.1.1:53` with `--network=none` | `OSError: [Errno 101] Network is unreachable` |

Route A is therefore sound; route B (replacing MoneyLens's engine) is not
needed.

### 6.3 Test suites

| Suite | Where | Result |
|---|---|---|
| ruff lint + format | native and `test` container | clean, 37 files |
| pytest (32 functions, **52 cases** with parametrisation) | native and `test` container | all pass, **95 % coverage** of library + backend |
| privacy guard `--tree` | native and `test` container | passed, 83 files checked, 0 findings |
| eslint + prettier | `web-check` container | clean (after the fix in §7) |
| vitest (**24 cases**, 5 files) | `web-check` container | all pass |
| `vite build` private **and** demo | `web-check` container | both succeed; 14.3 kB JS + 9.6 kB CSS gzipped to 5.8 kB + 2.9 kB |

Coverage: `logs.py`, `schemas.py`, every router and `factory.py` at 100 %;
`guard.py` 90 %, `config.py` 96 %, `cli.py` 95 %, `bench.py` 98 %.

What the tests actually prove, beyond "it runs":

* **Configuration** — defaults equal the owner's budget (3 workers / 4 GB), env
  overrides and `~` expansion work, a file override is deep-merged, invalid
  values are rejected, `Settings` is immutable, and an error message never
  contains a path.
* **Redaction** — dataset and private paths, nested paths (longest first), the
  home directory and exception text are all rewritten.
* **CLI** — `info` prints no path, `doctor` flags a world-readable private
  folder, a bad config exits 2.
* **API** — private health and system respond; the demo exposes no private
  route; **importing the demo app loads no private module**; security headers
  and CORS are present; demo CORS comes from the environment.
* **Privacy guard** — every blocked file type and private folder, `.env`
  handling, binary and size limits, dataset filenames in content *or* path, a
  known ID detected without the ID being stored, allowlist-by-hash invalidation,
  the report never printing the match, staged mode reading index content, exit
  codes.
* **Frontend** — config validation, hash parsing and router dispatch, the DOM
  builder's text-node behaviour, client timeout and error mapping, theme
  fallback when storage throws.

### 6.4 Docker versus native CPU speed

Identical benchmark, same machine (12th Gen Intel Core i3-1215U, 8 logical CPUs,
16 GB), single-threaded, median of 5 × 200 frames.

| Run | Native median | Docker median | Docker / native |
|---|---|---|---|
| Idle machine | **434.86** frames/s (421–460) | **431.98** frames/s (424–448) | **99.3 %** |
| Machine busy (repeat, right after image builds) | 232.13 frames/s | 225.89 frames/s | 97.3 % |

**Conclusion: container overhead on CPU arithmetic is 1–3 %, i.e. inside the
run-to-run noise of this laptop.** Both runs were measured back to back in the
same session, so each pair is internally comparable; the absolute numbers differ
between pairs because the machine's load differed, which is exactly why only the
ratio is reported.

The Python patch version differs between the two environments (host 3.12.3,
image 3.12.16) while NumPy 2.5.4 and OpenCV 5.0.0 are identical, so the
arithmetic libraries being compared are the same.

Decision: **all private work runs in Docker.** Isolation costs nothing
measurable, and the kernel-enforced limits and network blocking are worth far
more than 1–3 % of CPU.

### 6.4.1 Image sizes

| Image | Disk usage |
|---|---|
| `bharatface-python:dev` (runtime: lab, api, demo, bench) | 601 MB |
| `bharatface-python-test:dev` (runtime + git) | 741 MB |
| `bharatface-web:dev` / `bharatface-web-ci:dev` | 463 MB each (shared layers) |

No model weights and no data are inside any image.

### 6.4.2 Service smoke tests

Every service was started and queried, not merely built.

| Service | Check | Result |
|---|---|---|
| `api` | `/api/v1/health` | `{"status":"ok","mode":"private","version":"0.1.0"}` |
| `api` | `/api/v1/system` | `max_workers 3`, `memory_limit_gb 4.0`, flags only, no paths |
| `api` | security headers | `nosniff`, `no-referrer`, `no-store` all present |
| `api` | `/docs` | 200 (private app only) |
| `demo` | `/api/v1/health`, `/api/v1/demo/info` | ok; data reported as `synthetic` |
| `demo` | `/docs` and `/api/v1/system` | **404 both** — no API docs and no private route in the demo |
| `web` | `/`, `/src/main.js`, `/favicon.svg` | 200; title `BharatFace-1800` |
| `web` | `/api/v1/health` through the Vite proxy | reaches the private API over the internal network |
| `web-demo` | `/` and `/api/v1/demo/info` through the proxy | both ok on port 5174 |
| `lab` | `bharatface doctor` inside the container | **7 checks passed, 0 failed**: 3 of 8 CPUs budgeted, **dataset mounted read-only**, private root `0o700` and writable |

The `lab` result is the important one: the dataset is mounted and the container
confirms it is **read-only**, the private folder is owner-only (`0o700`), and the
output is counts and flags — no filename, path or identifier.

### 6.5 Gaps, honestly stated

* All eight services were started and answered (§6.4.2), but they have nothing
  behind them yet: `lab` has no job until phase 2, and the API returns
  configuration flags rather than results.
* `dataset_configured` reads `false` from the `api` service. That is correct:
  only `lab` mounts the dataset, and the API must never have access to it.
* Coverage excludes the frontend's rendering code (the page builders); its logic
  modules are covered.
* The benchmark measures one worker's arithmetic, not detector or model speed.
  Recognition speed per model is unknown until phase 4.
* No authentication exists yet. The private app must stay bound to `127.0.0.1`
  until phase 6 adds login — which is why Compose publishes it that way and the
  default host is `127.0.0.1`.

---

## 7. Issues found and fixed

| Issue | Fix |
|---|---|
| Docker's `docker-ce` would have replaced the engine another live project uses | Install only `docker-ce-rootless-extras` (A26); engine untouched |
| `dockerd-rootless-setuptool.sh` switches the **default** context on completion, which would redirect that project's `docker compose` | `docker context use default` afterwards; BharatFace sets `DOCKER_CONTEXT=rootless` in its Makefile only (A27) |
| The setup tool aborts when the system socket is writable (true for `docker` group members) | `--force`, which bypasses only that guard |
| The owner needed a dry run before granting `sudo`, but a dry run needs the repository | Ran `apt-get install -s` unprivileged against copied package lists (A34): 5 new, 0 removed |
| A memory limit without `memswap_limit` silently allows the same amount again as swap | `memswap_limit` set equal to `mem_limit` on every limited service |
| BLAS/OpenMP would start a thread per core inside each of 3 workers | Thread-count variables pinned to 1 in the image and in `bench.py` |
| A non-root container user under rootless Docker writes files owned by a subordinate UID the owner cannot manage | Container root plus read-only rootfs, dropped capabilities, no-new-privileges (A33) |
| The privacy guard cannot ship a list of employee IDs, yet must recognise them | HMAC digests kept in the private folder (A36) |
| The guard checking the working copy would miss a file staged in a different state | `--staged` reads index content via `git show :path` |
| `bench.py` runs `cv2`/`numpy` imports after setting thread variables, which lint reports as module-level import order | Deliberate: variables must be set *before* the import. Suppressed per-line with `# noqa: E402` and explained in the module docstring |
| **`web` and `web-demo` could not start at all.** The source bind mounted `./frontend` read-only over `/app`, and the anonymous `node_modules` volume then needed Docker to *create* `/app/node_modules` inside that read-only mount: `mkdirat ... read-only file system`. The host has no `frontend/node_modules`, so there was no mountpoint to reuse | Mount only the source paths that already exist in the image — `src/`, `public/`, `index.html`, `vite.config.js`, `.env.private`, `.env.demo` — each read-only, via one `x-web-source` anchor. `node_modules` stays the image's own copy, installed from `package-lock.json`, so live reload still works and nothing in the container writes to the project folder |
| Prettier failed the frontend check on 4 files (`shell.js`, `routes.js`, `dom.test.js`, `overview.js`) — written before the formatter ran | Formatted with `prettier --write` inside the CI image; `make test` now passes end to end. The check is in CI, so this cannot pass unnoticed again |
| `docker compose` run **outside** the Makefile fails for *any* service with `required variable BF_DATASET_HOST is missing a value`, because Compose interpolates the whole file before selecting a service | Not a defect: the `:?` guard is deliberate, and the Makefile exports the variable. Documented so the next person uses `make`, or exports `BF_DATASET_HOST` and `BF_PRIVATE_HOST` before calling `docker compose` directly |

---

## 8. Install and run

```bash
# one-time: native virtualenv for editor support and quick checks
make venv

# one-time: enable the privacy hook in this clone
git config core.hooksPath .githooks

# quick native checks
make lint-native test-native privacy

# confirm the rootless engine is the one in use
make docker-check

# everything in Docker
make build          # all images
make test           # python + frontend suites
make bench          # native, then Docker with lab limits

# apps (localhost only)
make app            # private API :8000, UI :5173
make demo           # demo API :8001, UI :5174
make down           # stop everything
```

`make help` lists every target. Paths come from `BF_DATASET_HOST` and
`BF_PRIVATE_HOST` (defaults in the Makefile; override in `.env`, never
committed).

---

## 9. Git commands for the owner

**Claude Code ran no Git command and will not push.** The repository is not yet
initialised. Run these yourself, in this order — the hook must be enabled
*before* the first commit, or the privacy guard will not run on it.

```bash
cd ~/Desktop/BharatFace-1800

# 1. identity (once per machine; the global value is still a placeholder)
git config --global user.name  "Your Name"
git config --global user.email "your-real@email"

# 2. initialise
git init -b main

# 3. enable the privacy guard as a pre-commit hook (per clone, not shared by Git)
git config core.hooksPath .githooks

# 4. check what would be committed, and that nothing private is in it
git add -A
git status --short
.venv/bin/python -m bharatface.privacy.guard --staged    # must print "passed"

# 5. commit
git commit -m "Phase 1: environment, library, backend, frontend, containers, privacy guard

Rootless Docker (route A) verified side by side with the system engine:
cgroup memory limit enforced (OOM 137), --network=none unreachable.
Research library (config, redacting logs, CLI, CPU benchmark), FastAPI
backend with separate private and demo entrypoints, plain HTML/CSS/JS
frontend (Vite), eight Compose services, Makefile, pre-commit privacy
guard and CI. 52 Python tests (95% coverage) and 24 frontend tests pass
in Docker; privacy guard clean. Docker-vs-native CPU overhead 1-3%.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>"

# 6. verify the commit contains only what you expect
git show --stat HEAD
git ls-files | wc -l
```

### Pushing to GitHub (your decision, your command)

Create an **empty, private** repository on GitHub first — no README, no
`.gitignore`, no licence — then:

```bash
git remote add origin git@github.com:<your-user>/BharatFace-1800.git
git push -u origin main
```

Before pushing, confirm the repository is **private** on GitHub. The project has
no licence and the plan forbids publication (Q1, Q8, A23). GitHub Actions will
run lint, the Python and frontend suites and the privacy guard on push; it has
`contents: read` only and no deploy step.

### If the guard ever blocks a commit

It prints the path and the rule, never the content. Remove the file from the
index (`git restore --staged <path>`) and keep it in the private folder
(`~/bharatface-private`). Do **not** add it to `.privacy-allowlist` unless you
have checked the file by hand and it genuinely contains nothing private; the
allowlist is keyed by SHA-256, so it stops applying as soon as the file changes.

---

## 10. Status and next phase

Phase 1 is complete. The environment is reproducible, private jobs cannot reach
a network, resource limits are enforced by the kernel, and private data cannot
be committed.

**Phase 2 — data layer.** Turn folders into a pseudonymous, verified, split
catalogue: adapters for both registration layouts, folder status
(`active` / `suspected_duplicate` / `under_inspection` / `reference`), the
inspection report on the two uncertain folders, `DATA_DECISION_LOG.md`, HMAC
pseudonymisation, the 50/20/30 split by identity, research-set selection, the
QA-label loader, access log, export gate and `forget`. It also creates the ID
denylist that activates the privacy guard's ID check, and the private folder
itself.

Phase 2 opens the dataset for the first time — read-only, through the
no-network `lab` container, reporting counts only.
