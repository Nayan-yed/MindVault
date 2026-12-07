"""Reproducible Phase 3.1 embedding backend spike: ONNX Runtime vs CPU PyTorch.

Compares ``onnxruntime`` (no ``torch``) against ``sentence-transformers`` on
CPU-only ``torch`` for ``BAAI/bge-small-en-v1.5`` (384 dims, CLS pooling,
L2-normalized). Backend libraries are imported lazily so this module and its
unit tests never require spike packages in ``pyproject.toml``.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

BGE_MODEL_ID = "BAAI/bge-small-en-v1.5"
BGE_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
BGE_DIMS = 384

# Generic benchmark queries used purely for latency & cross-backend parity checks.
BENCHMARK_QUERIES: tuple[str, ...] = (
    "automated vulnerability detection in cloud infrastructure",
    "table summary metrics and performance results",
    "how are embeddings normalized for cosine similarity",
    "multilingual text extraction and Unicode handling",
    "chapter narrative summary and character dialogue",
)


@dataclass(frozen=True)
class ParitySummary:
    count: int
    min_cosine: float
    mean_cosine: float
    max_cosine: float
    max_l2_diff: float


def l2_normalize(vec: list[float]) -> list[float]:
    """Return a unit-length L2-normalized copy of ``vec``."""
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return [0.0 for _ in vec]
    return [v / norm for v in vec]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if len(a) != len(b) or not a:
        raise ValueError("Vectors must be non-empty and have equal length")
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def compute_parity_summary(
    vecs_a: list[list[float]],
    vecs_b: list[list[float]],
) -> ParitySummary:
    """Compute pairwise cosine similarity and max L2 diff between two embedding sets."""
    if len(vecs_a) != len(vecs_b) or not vecs_a:
        raise ValueError("Embedding lists must be non-empty and have equal length")
    cosines: list[float] = []
    max_l2 = 0.0
    for a, b in zip(vecs_a, vecs_b, strict=True):
        cosines.append(cosine_similarity(a, b))
        l2 = math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b, strict=True)))
        if l2 > max_l2:
            max_l2 = l2
    return ParitySummary(
        count=len(cosines),
        min_cosine=round(min(cosines), 6),
        mean_cosine=round(statistics.mean(cosines), 6),
        max_cosine=round(max(cosines), 6),
        max_l2_diff=round(max_l2, 6),
    )


def get_peak_rss_mb() -> float:
    """Return process peak RSS memory in MiB (cross-platform Windows + Linux)."""
    if sys.platform == "win32":

        class _ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(_ProcessMemoryCounters)
        kernel32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_bool
        handle = kernel32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return round(float(counters.PeakWorkingSetSize) / (1024 * 1024), 2)
        return 0.0

    import resource

    usage = resource.getrusage(resource.RUSAGE_SELF)
    # Linux reports ru_maxrss in KiB.
    return round(float(usage.ru_maxrss) / 1024.0, 2)


def _export_chunks(samples_dir: Path, out_path: Path) -> None:
    from app.core.config import Settings
    from app.ingestion.chunker import chunk_document
    from app.ingestion.extractors.registry import extract_and_clean
    from app.services.ingestion_service import PermanentIngestionError
    from scripts.pdf_eval import DEFAULT_SAMPLES

    settings = Settings.model_validate(
        {
            "database_url": "postgresql+psycopg://u:p@127.0.0.1:5433/db",
            "jwt_secret": "x" * 32,
        }
    )
    passages: list[str] = []
    per_file: dict[str, int] = {}
    for spec in DEFAULT_SAMPLES:
        pdf_path = samples_dir / spec.pdf_name
        try:
            cleaned = extract_and_clean(pdf_path, "application/pdf", settings)
        except PermanentIngestionError:
            per_file[spec.pdf_name] = 0
            continue
        chunks = chunk_document(cleaned, settings)
        per_file[spec.pdf_name] = len(chunks)
        passages.extend(c.content for c in chunks)

    payload = {
        "per_file": per_file,
        "passages": passages,
        "queries": [BGE_QUERY_PREFIX + q for q in BENCHMARK_QUERIES],
    }
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    print(json.dumps({"exported_passages": len(passages), "per_file": per_file}))


def _run_onnx(
    chunks_file: Path,
    model_path: Path,
    tokenizer_path: Path,
    out_path: Path,
    runs: int,
    batch_size: int,
) -> None:
    import numpy as np  # type: ignore[import-not-found]
    import onnxruntime as ort  # type: ignore[import-not-found]
    from tokenizers import Tokenizer

    data = json.loads(chunks_file.read_text(encoding="utf-8"))
    passages: list[str] = data["passages"]
    queries: list[str] = data["queries"]

    t_load0 = time.perf_counter()
    tok = Tokenizer.from_file(str(tokenizer_path))
    tok.enable_truncation(max_length=512)
    tok.enable_padding(pad_id=0, pad_token="[PAD]")  # noqa: S106
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(
        str(model_path),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )
    input_names = {inp.name for inp in session.get_inputs()}
    cold_start_ms = round((time.perf_counter() - t_load0) * 1000.0, 2)

    def _encode(texts: list[str]) -> list[list[float]]:
        out_vecs: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            encs = tok.encode_batch(batch)
            input_ids = np.array([e.ids for e in encs], dtype=np.int64)
            attention_mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
            feeds: dict[str, Any] = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            }
            if "token_type_ids" in input_names:
                feeds["token_type_ids"] = np.array([e.type_ids for e in encs], dtype=np.int64)
            outputs = session.run(None, feeds)
            # BGE uses CLS pooling (index 0) followed by L2 normalization.
            cls_emb = outputs[0][:, 0, :]
            norms = np.linalg.norm(cls_emb, axis=1, keepdims=True)
            norms = np.where(norms == 0.0, 1.0, norms)
            normed = cls_emb / norms
            out_vecs.extend(normed.tolist())
        return out_vecs

    # Warmup single call so timed runs measure steady-state throughput.
    _ = _encode([queries[0]])

    passage_times_ms: list[float] = []
    passage_vecs: list[list[float]] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        passage_vecs = _encode(passages)
        passage_times_ms.append((time.perf_counter() - t0) * 1000.0)

    query_latencies_ms: list[float] = []
    query_vecs: list[list[float]] = []
    for q in queries:
        t0 = time.perf_counter()
        v = _encode([q])[0]
        query_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        query_vecs.append(v)

    median_batch_ms = round(statistics.median(passage_times_ms), 2)
    chunks_per_sec = round(len(passages) / (median_batch_ms / 1000.0), 2)
    summary = {
        "backend": "onnxruntime",
        "cold_start_ms": cold_start_ms,
        "passage_count": len(passages),
        "batch_size": batch_size,
        "median_batch_ms": median_batch_ms,
        "chunks_per_sec": chunks_per_sec,
        "query_median_ms": round(statistics.median(query_latencies_ms), 2),
        "peak_rss_mb": get_peak_rss_mb(),
        "dims": len(passage_vecs[0]) if passage_vecs else 0,
        "passage_embeddings": passage_vecs,
        "query_embeddings": query_vecs,
    }
    out_path.write_text(json.dumps(summary), encoding="utf-8")
    printable = {k: v for k, v in summary.items() if not k.endswith("_embeddings")}
    print(json.dumps(printable, indent=2))


def _run_torch(
    chunks_file: Path,
    model_dir: Path,
    out_path: Path,
    runs: int,
    batch_size: int,
) -> None:
    from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]

    data = json.loads(chunks_file.read_text(encoding="utf-8"))
    passages: list[str] = data["passages"]
    queries: list[str] = data["queries"]

    t_load0 = time.perf_counter()
    model = SentenceTransformer(str(model_dir), device="cpu", local_files_only=True)
    cold_start_ms = round((time.perf_counter() - t_load0) * 1000.0, 2)

    # Warmup
    _ = model.encode([queries[0]], normalize_embeddings=True, show_progress_bar=False)

    passage_times_ms: list[float] = []
    passage_vecs: list[list[float]] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        arr = model.encode(
            passages,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        passage_times_ms.append((time.perf_counter() - t0) * 1000.0)
        passage_vecs = arr.tolist()

    query_latencies_ms: list[float] = []
    query_vecs: list[list[float]] = []
    for q in queries:
        t0 = time.perf_counter()
        arr_q = model.encode([q], normalize_embeddings=True, show_progress_bar=False)
        query_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        query_vecs.append(arr_q[0].tolist())

    median_batch_ms = round(statistics.median(passage_times_ms), 2)
    chunks_per_sec = round(len(passages) / (median_batch_ms / 1000.0), 2)
    summary = {
        "backend": "sentence-transformers-cpu",
        "cold_start_ms": cold_start_ms,
        "passage_count": len(passages),
        "batch_size": batch_size,
        "median_batch_ms": median_batch_ms,
        "chunks_per_sec": chunks_per_sec,
        "query_median_ms": round(statistics.median(query_latencies_ms), 2),
        "peak_rss_mb": get_peak_rss_mb(),
        "dims": len(passage_vecs[0]) if passage_vecs else 0,
        "passage_embeddings": passage_vecs,
        "query_embeddings": query_vecs,
    }
    out_path.write_text(json.dumps(summary), encoding="utf-8")
    printable = {k: v for k, v in summary.items() if not k.endswith("_embeddings")}
    print(json.dumps(printable, indent=2))


def _compare(path_a: Path, path_b: Path) -> None:
    a = json.loads(path_a.read_text(encoding="utf-8"))
    b = json.loads(path_b.read_text(encoding="utf-8"))
    p_parity = compute_parity_summary(a["passage_embeddings"], b["passage_embeddings"])
    q_parity = compute_parity_summary(a["query_embeddings"], b["query_embeddings"])
    print(
        json.dumps(
            {
                "backend_a": a["backend"],
                "backend_b": b["backend"],
                "passages_parity": asdict(p_parity),
                "queries_parity": asdict(q_parity),
            },
            indent=2,
        )
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 3.1 embedding backend spike runner.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export-chunks")
    p_exp.add_argument("--samples-dir", type=Path, required=True)
    p_exp.add_argument("--out", type=Path, required=True)

    p_onnx = sub.add_parser("run-onnx")
    p_onnx.add_argument("--chunks-file", type=Path, required=True)
    p_onnx.add_argument("--model-path", type=Path, required=True)
    p_onnx.add_argument("--tokenizer-path", type=Path, required=True)
    p_onnx.add_argument("--out", type=Path, required=True)
    p_onnx.add_argument("--runs", type=int, default=3)
    p_onnx.add_argument("--batch-size", type=int, default=16)

    p_torch = sub.add_parser("run-torch")
    p_torch.add_argument("--chunks-file", type=Path, required=True)
    p_torch.add_argument("--model-dir", type=Path, required=True)
    p_torch.add_argument("--out", type=Path, required=True)
    p_torch.add_argument("--runs", type=int, default=3)
    p_torch.add_argument("--batch-size", type=int, default=16)

    p_cmp = sub.add_parser("compare")
    p_cmp.add_argument("--a", type=Path, required=True)
    p_cmp.add_argument("--b", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.cmd == "export-chunks":
        _export_chunks(args.samples_dir, args.out)
    elif args.cmd == "run-onnx":
        _run_onnx(
            args.chunks_file,
            args.model_path,
            args.tokenizer_path,
            args.out,
            args.runs,
            args.batch_size,
        )
    elif args.cmd == "run-torch":
        _run_torch(args.chunks_file, args.model_dir, args.out, args.runs, args.batch_size)
    elif args.cmd == "compare":
        _compare(args.a, args.b)
    return 0


if __name__ == "__main__":
    sys.exit(main())
