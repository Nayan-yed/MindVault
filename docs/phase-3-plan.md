# Phase 3 Plan & Design Notes (Embeddings & Search)

This document records the approved Phase 3 architecture decisions, invariants, and milestone notes.

## Scope & Decisions

- **Model:** `BAAI/bge-small-en-v1.5` only (`384` dims, CLS pooling, L2-normalized, cosine similarity, MIT licence, pinned revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`).
- **Weight handling:** Fetched at Docker image build time with SHA-256 verification; **never committed to Git**, **never downloaded at runtime or in CI**.
- **Query instruction prefix:** Apply the BGE query prefix (`"Represent this sentence for searching relevant passages: "`) to **queries only**, never to stored passages/chunks. Make the prefix configurable and measure with vs without it in 3.4.
- **Ingestion pipeline:** Embedding runs as a dedicated `embedding` stage inside the ingestion job **before** the atomic version swap, so a document becomes `ready` only when it is searchable and a failed reprocess keeps the previous active version readable and searchable.
- **Worker lifecycle:** Load the embedding model once per Celery worker process (lazy singleton per process); account for cold-start cost when tuning `worker_max_tasks_per_child`. With Celery `--concurrency=1`, periodic maintenance tasks (`reap_stale_ingestion_jobs`, `cleanup_storage_and_deleted_docs`) do not run while a long embedding job occupies the worker slot (expired Beat tasks are discarded by their `expires` option); moving maintenance tasks to a separate queue/worker is a planned follow-up.
- **Testing & CI:** Host `pytest` uses a clearly named deterministic 384-d unit-norm `DeterministicFakeEmbedder` so CI never downloads weights; E2E runs against the built Docker image with a real-model golden-vector parity test (within tolerance).

## Milestones

- **3.1 (`phase-3/3.1-embedding-spike`):** Compare `onnxruntime` (no `torch`) vs `sentence-transformers` on CPU-only `torch` in temporary host venvs (installed size, cold start, throughput on sample chunks, peak RSS memory, output parity), delete temp venvs, build Docker image **only for the winner**, and record real numbers in `docs/embedding-backend-evaluation.md`.
- **3.2 (`phase-3/3.2-embeddings-schema`):**
  - Alembic migration `0005`: `chunk_embeddings` (384-d vector, `model` column, HNSW cosine index, composite owner FK + `ON DELETE CASCADE` from `chunks.id`), `chunks.tsv` generated `tsvector` column (`'english'` config) + GIN index, `'embedding'` stage + `embedding_model` on `ingestion_jobs`.
  - Note: PostgreSQL `'english'` `tsvector` stemming is English-centric and has reduced recall for French/Spanish/non-English text (documented limitation; vector search covers multilingual semantics within BGE's training distribution).
  - Idempotent backfill command/task that embeds active-version chunks missing embeddings without re-extracting, plus a UI hint for documents not yet indexed.
- **3.3 (`phase-3/3.3-search-api`):**
  - `VectorStore` protocol (`upsert`, `search`, `delete_by_document`) with only `PgVectorStore`.
  - `POST /api/v1/search` (`mode`: `vector` | `keyword`, `top_k`, filters: `document_ids`, `collection_id`, `page_start`/`page_end`), always user-scoped.
  - Verify installed `pgvector` supports `hnsw.iterative_scan`; benchmark `relaxed_order` vs `strict_order` vs exact sequential scan (recall, p50/p95, `EXPLAIN ANALYZE`, filtered queries).
- **3.4 (`phase-3/3.4-search-eval`):**
  - Evaluation runner (`--questions <path>`, never commit question file) supporting JSONL schema:
    `{"id", "question", "expected": [{"document": "<title>", "pages": [1]}], "answerable": true|false}`.
  - Hit = result from that document whose `[page_start, page_end]` overlaps `expected[].pages`.
  - Unanswerable (`expected: []`, `answerable: false`): report top scores separately, exclude from Recall@K / MRR.
  - Measure vector (with & without BGE query prefix) and keyword modes.
- **3.5 (`phase-3/3.5-search-ui`):** Minimal static-shell `/search` page (plain-text rendering, no `dangerouslySetInnerHTML`) + UI hint for unindexed documents + Playwright E2E test.
