# syntax=docker/dockerfile:1

# ---- uv binary (pinned to the same version used locally) ----
FROM ghcr.io/astral-sh/uv:0.13.5 AS uv

# ---- builder: resolve and install dependencies into /app/.venv ----
FROM python:3.12-slim AS builder
COPY --from=uv /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv

WORKDIR /app

# Dependencies first: this layer is cached until pyproject.toml/uv.lock change.
COPY pyproject.toml uv.lock .python-version ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

COPY alembic.ini ./
COPY alembic ./alembic
COPY app ./app

# ---- model-downloader: fetch pinned bge-small-en-v1.5 ONNX weights & verify SHA-256 ----
FROM python:3.12-slim AS model-downloader

ARG BGE_MODEL_REVISION=5c38ec7c405ec4b44b94cc5a9bb96e735b38267a
ARG BGE_ONNX_SHA256=828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35

COPY app/ingestion/assets/bge-small-en-v1.5/tokenizer.json /tmp/bundled/tokenizer.json
COPY app/ingestion/assets/bge-small-en-v1.5/LICENSE /tmp/bundled/LICENSE

RUN python - <<'PY'
import hashlib
import os
import shutil
import urllib.request
from pathlib import Path

rev = os.environ.get("BGE_MODEL_REVISION", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a")
expected_onnx_sha = os.environ.get(
    "BGE_ONNX_SHA256",
    "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35",
)
base_url = f"https://huggingface.co/BAAI/bge-small-en-v1.5/resolve/{rev}"
out_dir = Path("/models/bge-small-en-v1.5")
out_dir.mkdir(parents=True, exist_ok=True)


def download_and_hash(url: str, dest: Path) -> str:
    hasher = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=120) as resp, dest.open("wb") as fh:
        while True:
            buf = resp.read(1024 * 1024)
            if not buf:
                break
            fh.write(buf)
            hasher.update(buf)
    return hasher.hexdigest()


onnx_sha = download_and_hash(f"{base_url}/onnx/model.onnx", out_dir / "model.onnx")
if onnx_sha != expected_onnx_sha:
    raise SystemExit(
        f"model.onnx SHA-256 mismatch: expected {expected_onnx_sha}, got {onnx_sha}"
    )

tok_sha = download_and_hash(f"{base_url}/tokenizer.json", out_dir / "tokenizer.json")
bundled_sha = hashlib.sha256(Path("/tmp/bundled/tokenizer.json").read_bytes()).hexdigest()
if tok_sha != bundled_sha:
    raise SystemExit(
        f"tokenizer.json mismatch against bundled repo asset: "
        f"downloaded={tok_sha}, bundled={bundled_sha}"
    )

shutil.copy2("/tmp/bundled/LICENSE", out_dir / "LICENSE")
print(f"Verified model.onnx ({onnx_sha}) and tokenizer.json ({tok_sha})")
PY

# ---- runtime: slim image, no uv, no build tooling, non-root user ----
FROM python:3.12-slim AS runtime

RUN groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --no-create-home app \
    && mkdir -p /data/uploads \
    && chown app:app /data/uploads

WORKDIR /app
COPY --from=builder --chown=app:app /app /app
COPY --from=model-downloader --chown=app:app /models/bge-small-en-v1.5 /app/models/bge-small-en-v1.5

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    MINDVAULT_EMBEDDING_MODEL_DIR=/app/models/bge-small-en-v1.5

USER app
EXPOSE 8000

# --factory: uvicorn calls create_app() itself, so settings are read at start-up.
CMD ["uvicorn", "app.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
