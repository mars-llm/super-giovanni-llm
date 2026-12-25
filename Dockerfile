# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Marsmensch <marsmensch+928334@users.noreply.github.com>
#
# Cross-platform (Linux / macOS / Windows) reproducible build and verification container.
# Works with both Docker and Podman:
#   docker build -t super-giovanni .
#   docker run --rm super-giovanni
FROM node:22-bookworm-slim AS node_stage

FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib

# Copy Node.js 22 LTS from official stage (no curl|bash) and install clang + llvm for C99/WASM and NES checks
COPY --from=node_stage /usr/local/bin/node /usr/local/bin/node
COPY --from=node_stage /usr/local/lib/node_modules /usr/local/lib/node_modules
RUN ln -sf /usr/local/lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
    && ln -sf /usr/local/lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx \
    && apt-get update && apt-get install -y --no-install-recommends clang llvm \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd -r giovanni && useradd -r -g giovanni -m -s /bin/bash giovanni

WORKDIR /app

# Install Python dependencies (CPU PyTorch works identically across Linux, Windows, and macOS containers)
COPY requirements.txt ./
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

# Disable PyTorch CPU oneDNN/MKLDNN on ARM64 Linux VMs to avoid SIGILL (no-op on x86_64)
RUN python -c 'import pathlib, site; p = pathlib.Path(site.getsitepackages()[0]) / "sitecustomize.py"; p.write_text("import platform\nif platform.machine() in (\"aarch64\", \"arm64\"):\n    try:\n        import torch\n        torch.backends.mkldnn.enabled = False\n    except Exception:\n        pass\n")'

# Install web/ build dependencies from lockfile
COPY web/package.json web/package-lock.json ./web/
RUN cd web && npm ci

# Copy repository sources (excludes venv, raw data, checkpoints via .dockerignore)
COPY --chown=giovanni:giovanni . .

RUN chmod +x scripts/verify_from_scratch.sh && chown -R giovanni:giovanni /app

USER giovanni

CMD ["bash", "scripts/verify_from_scratch.sh"]
