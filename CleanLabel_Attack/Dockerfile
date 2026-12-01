# syntax=docker/dockerfile:1
FROM nvidia/cuda:11.8.0-cudnn8-devel-ubuntu22.04

# Install uv (official recommended pattern)
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /workspace

# Minimal dependencies for build (can be removed if not needed)
RUN apt-get update && apt-get install -y --no-install-recommends \
    openssh-client git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# uv: Cache and link mode (recommended to suppress Docker warnings)
ENV UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

# First copy only pyproject to make dependencies easier to cache
COPY pyproject.toml /workspace/
# (recommended to copy uv.lock together if available: improves reproducibility)
# COPY uv.lock /workspace/

# Install dependencies first (project source copied later)
RUN mkdir -m 700 $HOME/.ssh && ssh-keyscan github.com > $HOME/.ssh/known_hosts

RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=ssh \
    uv sync --no-dev --no-install-project

# Copy the source code
COPY . /workspace

# Sync project as well (use --no-editable if you don't want editable installation)
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --no-dev

# Do not fix entrypoint here (to allow running commands via compose run)