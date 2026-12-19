# BharatFace-1800 task runner. `make help` lists targets.
# DOCKER_CONTEXT is set here only, so other projects (e.g. MoneyLens) keep
# using the system Docker engine.
SHELL := /bin/bash
export DOCKER_CONTEXT ?= rootless
export BF_DATASET_HOST ?= $(HOME)/Downloads/payroll punch images segregation
export BF_PRIVATE_HOST ?= $(HOME)/bharatface-private
export BF_MODELS_HOST ?= $(HOME)/bharatface-models
# Where locally available InsightFace weights already live (buffalo_l pack).
export BF_INSIGHTFACE_HOST ?= $(HOME)/.insightface/models
COMPOSE := docker compose
CMD ?= doctor

.PHONY: help venv lint-native test-native privacy docker-check build test test-py test-web \
        lab app demo down bench web-lock private-root models-root models test-vision \
        check check-fast

help: ## list targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-14s %s\n", $$1, $$2}'

venv: ## create the native virtualenv (editor support, quick checks)
	python3.12 -m venv .venv && .venv/bin/pip install -r requirements.lock && .venv/bin/pip install --no-deps -e .

lint-native: ## ruff lint + format check, natively
	.venv/bin/ruff check . && .venv/bin/ruff format --check .

test-native: ## Python tests natively
	.venv/bin/pytest -p no:cacheprovider --cov

privacy: ## privacy guard over the whole folder
	.venv/bin/python -m bharatface.privacy.guard --tree

docker-check: ## confirm the rootless engine is the one in use
	@docker context inspect rootless --format '{{.Endpoints.docker.Host}}'
	@docker info --format 'rootless={{range .SecurityOptions}}{{if eq . "name=rootless"}}yes{{end}}{{end}} cgroup={{.CgroupVersion}} server={{.ServerVersion}}'

build: ## build all images
	$(COMPOSE) --profile tools --profile lab --profile demo build

test: test-py test-web ## all tests in Docker

test-py:
	$(COMPOSE) run --rm test

test-web:
	$(COMPOSE) run --rm web-check

lab: private-root models-root ## run a CLI command on private data: make lab CMD="doctor --require-dataset"
	$(COMPOSE) run --rm lab bharatface $(CMD)

app: private-root ## private app (login + review): UI and /api on 127.0.0.1:5173 only
	mkdir -p "$(BF_PRIVATE_HOST)/review" && chmod 700 "$(BF_PRIVATE_HOST)/review"
	touch "$(BF_PRIVATE_HOST)/access.log" && chmod 600 "$(BF_PRIVATE_HOST)/access.log"
	$(COMPOSE) up --build api web

demo: ## demo app (synthetic): API on 127.0.0.1:8001, UI on 127.0.0.1:5174
	$(COMPOSE) --profile demo up --build demo web-demo

down: ## stop everything
	$(COMPOSE) --profile tools --profile lab --profile demo down --remove-orphans

models: models-root ## import/download detector weights and verify their SHA-256
	$(COMPOSE) --profile tools run --rm fetch

test-vision: ## detector smoke tests with the real weights (no network, no data)
	$(COMPOSE) --profile tools run --rm test-vision

bench: ## CPU benchmark: native, then Docker with lab limits
	.venv/bin/bharatface bench-cpu
	$(COMPOSE) run --rm bench

web-lock: ## create/refresh frontend/package-lock.json
	$(COMPOSE) run --rm web-lock

models-root: ## create the models folder with owner-only permissions
	@mkdir -p "$(BF_MODELS_HOST)" && chmod 700 "$(BF_MODELS_HOST)"

private-root: ## create the private folder with owner-only permissions
	@mkdir -p "$(BF_PRIVATE_HOST)" && chmod 700 "$(BF_PRIVATE_HOST)"

check-fast: ## QA without the full test run: lint, format, privacy guard, docs check
	.venv/bin/ruff check .
	.venv/bin/ruff format --check .
	.venv/bin/python -m bharatface.privacy.guard --tree
	.venv/bin/python -I tools/check_docs.py

check: check-fast ## full local QA: check-fast, then the whole pytest suite
	.venv/bin/pytest -q -p no:cacheprovider
