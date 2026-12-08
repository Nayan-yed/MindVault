"""Embedding backends for MindVault AI (ONNX Runtime production + deterministic test fake).

Design invariants:
* Production uses ``OnnxBgeEmbedder`` backed by ONNX Runtime + NumPy + the
  bundled ``tokenizers`` library (no PyTorch, no runtime network downloads).
* The ONNX session is cached once per worker process via ``get_embedder()``.
* Every input is asserted to be ``<= 512`` tokens (including special tokens)
  with ``no_truncation()`` — inputs are NEVER silently truncated.
* Every output vector is validated for exact dimension (384), finite values,
  and unit L2 norm (``|norm - 1.0| < 1e-3``).
* ``embedding_query_prefix`` is applied ONLY in ``embed_query()`` and NEVER in
  ``embed_passages()``.
"""

from __future__ import annotations

import hashlib
import math
import struct
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np
from tokenizers import Tokenizer

from app.core.config import Settings
from app.ingestion.chunker import get_bge_tokenizer

EMBEDDING_DIMENSIONS = 384
MAX_EMBEDDING_TOKENS = 512
UNIT_NORM_TOLERANCE = 1e-3
MODEL_ONNX_FILENAME = "model.onnx"
TOKENIZER_JSON_FILENAME = "tokenizer.json"


class ModelUnavailableError(RuntimeError):
    """Permanent error: model weights/tokenizer missing, corrupt, or uninitializable."""


class EmbeddingInvalidOutputError(ValueError):
    """Permanent error: input exceeded 512 tokens or output failed dim/finite/norm checks."""


class EmbeddingFailedError(RuntimeError):
    """Transient error: unexpected runtime/inference failure during embedding."""


class Embedder(Protocol):
    @property
    def model_name(self) -> str: ...

    @property
    def dimensions(self) -> int: ...

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def compute_content_hash(content: str) -> str:
    """Return lowercase SHA-256 hex digest (64 chars) of UTF-8 chunk content."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def validate_embeddings(
    vectors: Sequence[Sequence[float]],
    *,
    expected_count: int,
    expected_dims: int = EMBEDDING_DIMENSIONS,
    norm_tolerance: float = UNIT_NORM_TOLERANCE,
) -> None:
    """Assert count, dimensions, finiteness, and unit L2 norm for every vector."""
    if len(vectors) != expected_count:
        raise EmbeddingInvalidOutputError(
            f"Expected {expected_count} embeddings, got {len(vectors)}"
        )
    for idx, vec in enumerate(vectors):
        if len(vec) != expected_dims:
            raise EmbeddingInvalidOutputError(
                f"Embedding {idx} has {len(vec)} dimensions; expected {expected_dims}"
            )
        sq_sum = 0.0
        for val in vec:
            if not math.isfinite(val):
                raise EmbeddingInvalidOutputError(
                    f"Embedding {idx} contains non-finite value {val!r}"
                )
            sq_sum += val * val
        norm = math.sqrt(sq_sum)
        if abs(norm - 1.0) >= norm_tolerance:
            raise EmbeddingInvalidOutputError(
                f"Embedding {idx} norm {norm:.6f} deviates from 1.0 by >= {norm_tolerance}"
            )


def _assert_token_limits(tokenizer: Tokenizer, texts: Sequence[str]) -> list[list[int]]:
    """Tokenize without truncation and assert every input is <= 512 tokens."""
    encodings = tokenizer.encode_batch(list(texts), add_special_tokens=True)
    token_id_lists: list[list[int]] = []
    for idx, enc in enumerate(encodings):
        ids = list(enc.ids)
        if len(ids) > MAX_EMBEDDING_TOKENS:
            raise EmbeddingInvalidOutputError(
                f"Input {idx} has {len(ids)} tokens, exceeding hard limit of {MAX_EMBEDDING_TOKENS}"
            )
        token_id_lists.append(ids)
    return token_id_lists


class OnnxBgeEmbedder:
    """ONNX Runtime CPU embedder for ``BAAI/bge-small-en-v1.5`` (CLS pooling + L2 norm)."""

    def __init__(
        self,
        *,
        model_dir: Path,
        model_name: str = "BAAI/bge-small-en-v1.5",
        intra_op_threads: int = 2,
        query_prefix: str = "Represent this sentence for searching relevant passages: ",
    ) -> None:
        self._model_name = model_name
        self._dimensions = EMBEDDING_DIMENSIONS
        self._query_prefix = query_prefix

        onnx_path = model_dir / MODEL_ONNX_FILENAME
        tokenizer_path = model_dir / TOKENIZER_JSON_FILENAME
        if not onnx_path.is_file():
            raise ModelUnavailableError(f"ONNX model file not found: {onnx_path}")
        if not tokenizer_path.is_file():
            raise ModelUnavailableError(f"Tokenizer file not found: {tokenizer_path}")

        try:
            import onnxruntime as ort

            # Silence harmless telemetry-ID warning under non-root --no-create-home containers.
            ort.set_default_logger_severity(3)

            tokenizer = Tokenizer.from_file(str(tokenizer_path))
            tokenizer.no_truncation()
            tokenizer.no_padding()
            pad_id = tokenizer.token_to_id("[PAD]")
            if pad_id is None:
                raise ModelUnavailableError("Tokenizer is missing [PAD] token")

            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = intra_op_threads
            sess_opts.inter_op_num_threads = 1
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

            session = ort.InferenceSession(
                str(onnx_path),
                sess_options=sess_opts,
                providers=["CPUExecutionProvider"],
            )
        except ModelUnavailableError:
            raise
        except Exception as exc:
            raise ModelUnavailableError(
                f"Failed to initialize ONNX embedding session from {model_dir}: {exc}"
            ) from exc

        self._tokenizer = tokenizer
        self._pad_id = int(pad_id)
        self._session = session
        self._input_names = {inp.name for inp in session.get_inputs()}

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def _embed_raw(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []

        token_id_lists = _assert_token_limits(self._tokenizer, texts)
        max_len = max(len(ids) for ids in token_id_lists)
        batch_size = len(token_id_lists)

        input_ids = np.full((batch_size, max_len), self._pad_id, dtype=np.int64)
        attention_mask = np.zeros((batch_size, max_len), dtype=np.int64)
        for row_idx, ids in enumerate(token_id_lists):
            length = len(ids)
            input_ids[row_idx, :length] = ids
            attention_mask[row_idx, :length] = 1

        feeds: dict[str, np.ndarray] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if "token_type_ids" in self._input_names:
            feeds["token_type_ids"] = np.zeros((batch_size, max_len), dtype=np.int64)

        try:
            outputs = self._session.run(None, feeds)
        except Exception as exc:
            raise EmbeddingFailedError(f"ONNX inference failed: {exc}") from exc

        hidden = np.asarray(outputs[0], dtype=np.float32)
        if hidden.ndim != 3 or hidden.shape[0] != batch_size:
            raise EmbeddingInvalidOutputError(
                f"Unexpected ONNX output shape {hidden.shape!r} for batch size {batch_size}"
            )
        cls_vectors = hidden[:, 0, :]
        norms = np.linalg.norm(cls_vectors, axis=1, keepdims=True)
        if not np.all(np.isfinite(norms)) or np.any(norms == 0.0):
            raise EmbeddingInvalidOutputError("ONNX model returned zero or non-finite vector norm")
        normalized = cls_vectors / norms
        vectors: list[list[float]] = normalized.tolist()
        validate_embeddings(vectors, expected_count=batch_size, expected_dims=self._dimensions)
        return vectors

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed document passages WITHOUT any query instruction prefix."""
        return self._embed_raw(texts)

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query WITH the configured BGE query prefix (if non-empty)."""
        prefixed = f"{self._query_prefix}{text}" if self._query_prefix else text
        return self._embed_raw([prefixed])[0]


class DeterministicFakeEmbedder:
    """Deterministic 384-d unit-norm fake embedder for host pytest (no weights/network).

    Still validates every input against the bundled BGE tokenizer's 512-token
    hard cap so tests catch any silent truncation bugs.
    """

    def __init__(
        self,
        *,
        model_name: str = "BAAI/bge-small-en-v1.5",
        query_prefix: str = "Represent this sentence for searching relevant passages: ",
    ) -> None:
        self._model_name = model_name
        self._dimensions = EMBEDDING_DIMENSIONS
        self._query_prefix = query_prefix
        self._tokenizer = get_bge_tokenizer()

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def _vector_for(self, text: str) -> list[float]:
        # Expand SHA-256 deterministically into 384 signed floats in [-1, 1], then L2-normalize.
        raw: list[float] = []
        counter = 0
        encoded = text.encode("utf-8")
        while len(raw) < self._dimensions:
            digest = hashlib.sha256(encoded + struct.pack(">I", counter)).digest()
            for offset in range(0, len(digest), 4):
                if len(raw) >= self._dimensions:
                    break
                val_u32 = struct.unpack(">I", digest[offset : offset + 4])[0]
                raw.append((val_u32 / 2_147_483_647.5) - 1.0)
            counter += 1
        norm = math.sqrt(sum(v * v for v in raw))
        if norm == 0.0:
            raw[0] = 1.0
            norm = 1.0
        return [v / norm for v in raw]

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        _assert_token_limits(self._tokenizer, texts)
        vectors = [self._vector_for(t) for t in texts]
        validate_embeddings(vectors, expected_count=len(texts), expected_dims=self._dimensions)
        return vectors

    def embed_query(self, text: str) -> list[float]:
        prefixed = f"{self._query_prefix}{text}" if self._query_prefix else text
        _assert_token_limits(self._tokenizer, [prefixed])
        vector = self._vector_for(prefixed)
        validate_embeddings([vector], expected_count=1, expected_dims=self._dimensions)
        return vector


_EMBEDDER_LOCK = threading.Lock()
_EMBEDDER_CACHE: dict[tuple[str, str, int, str], OnnxBgeEmbedder] = {}


def clear_embedder_cache() -> None:
    """Clear the process-wide ONNX embedder cache (intended for tests)."""
    with _EMBEDDER_LOCK:
        _EMBEDDER_CACHE.clear()


def _get_or_load_onnx_embedder(
    model_dir: str,
    model_name: str,
    intra_op_threads: int,
    query_prefix: str,
) -> OnnxBgeEmbedder:
    """Load the ONNX Runtime session once per process under a lock; never cache failures."""
    key = (model_dir, model_name, intra_op_threads, query_prefix)
    cached = _EMBEDDER_CACHE.get(key)
    if cached is not None:
        return cached
    with _EMBEDDER_LOCK:
        cached = _EMBEDDER_CACHE.get(key)
        if cached is not None:
            return cached
        instance = OnnxBgeEmbedder(
            model_dir=Path(model_dir),
            model_name=model_name,
            intra_op_threads=intra_op_threads,
            query_prefix=query_prefix,
        )
        _EMBEDDER_CACHE[key] = instance
        return instance


def get_embedder(settings: Settings) -> Embedder:
    """Return the process-wide worker embedder configured by ``settings``."""
    if settings.embedding_backend == "fake":
        return DeterministicFakeEmbedder(
            model_name=settings.embedding_model_name,
            query_prefix=settings.embedding_query_prefix,
        )
    return _get_or_load_onnx_embedder(
        str(settings.embedding_model_dir),
        settings.embedding_model_name,
        settings.embedding_intra_op_threads,
        settings.embedding_query_prefix,
    )


def get_query_embedder(settings: Settings) -> Embedder:
    """Return the process-wide API query embedder using ``query_embedding_threads``."""
    if settings.embedding_backend == "fake":
        return DeterministicFakeEmbedder(
            model_name=settings.embedding_model_name,
            query_prefix=settings.embedding_query_prefix,
        )
    return _get_or_load_onnx_embedder(
        str(settings.embedding_model_dir),
        settings.embedding_model_name,
        settings.query_embedding_threads,
        settings.embedding_query_prefix,
    )
