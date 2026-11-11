# syntax=docker/dockerfile:1
# BharatFace-1800 frontend image (Vite + HTML/CSS/JavaScript). Node never runs on the host.
ARG NODE_IMAGE=node:24-alpine

FROM ${NODE_IMAGE} AS deps
WORKDIR /app
COPY package.json package-lock.json* ./
RUN if [ -f package-lock.json ]; then npm ci --no-audit --no-fund; \
    else npm install --no-audit --no-fund; fi

# Dev server: source is bind-mounted read-only over /app by Compose.
FROM deps AS dev
COPY . .
CMD ["npm", "run", "dev"]

# CI-style check: lint, unit tests, private and demo builds.
FROM deps AS ci
COPY . .
CMD ["npm", "run", "check"]
