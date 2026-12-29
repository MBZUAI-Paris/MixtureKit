# MixtureKit Studio (React/TypeScript + FastAPI) as a Hugging Face Space (Docker SDK).
# Build from the repository root:
#   docker build -f space/Dockerfile -t mixturekit-studio .
# Override TORCH_INDEX_URL (e.g. https://download.pytorch.org/whl/cu124) for GPU Spaces.

# ── Stage 1: Build the React + TypeScript Studio UI into MixtureKit/_studio_dist ──
FROM node:22-slim AS frontend

WORKDIR /build/web
COPY web/package.json web/package-lock.json* ./
RUN npm ci || npm install
COPY web/ ./
RUN npm run build

# ── Stage 2: Python runtime with PyTorch + MixtureKit Studio FastAPI backend ──────
FROM python:3.12-slim

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    MIXTUREKIT_LOCK_MODEL=1
WORKDIR /home/user/app

RUN if [ -n "$TORCH_INDEX_URL" ]; then \
        pip install --no-cache-dir --user torch --index-url "$TORCH_INDEX_URL"; \
    else \
        pip install --no-cache-dir --user torch; \
    fi

COPY --chown=user pyproject.toml README.md LICENSE ./
COPY --chown=user MixtureKit ./MixtureKit
COPY --chown=user --from=frontend /build/MixtureKit/_studio_dist ./MixtureKit/_studio_dist
COPY --chown=user space/requirements.txt ./requirements.txt

RUN pip install --no-cache-dir --user ".[studio]"

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7860/api/health')"

CMD ["uvicorn", "MixtureKit.studio_api:create_app", "--factory", "--host", "0.0.0.0", "--port", "7860"]
