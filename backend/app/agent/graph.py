"""Small reduced-scope LangGraph agent over MindVault's existing RAG pipeline (Phase 6.1).

Graph:
    router (deterministic: question_too_long / no_documents / needs_retrieval)
      -> retrieve (existing retrieve_passages, no LLM)
      -> answer (existing RAG prompt + provider.generate, 1 LLM call)
      -> verify (deterministic: verdict consistent, citations valid, not truncated,
                 untuned weak-retrieval heuristic on refusal)
      -> at most ONE retry via deterministic rewrite_query (no LLM) -> retrieve
      -> finalize (hard cap: max 1 retry, max 2 LLM calls per question)

Checkpointing:
    Uses a bounded in-memory checkpointer (``BoundedInMemorySaver``) rather than
    PostgreSQL tables so ``alembic check`` remains drift-free with zero schema
    collisions. Completed runs delete their thread checkpoints immediately after
    ``finalize`` (and active threads are LRU-bounded so memory never grows
    unbounded even on interrupted runs).
"""

from __future__ import annotations

import asyncio
import logging
import re
import uuid
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import ChannelVersions, Checkpoint, CheckpointMetadata
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.adapters.llm import (
    LLMMessage,
    LLMOutputTruncatedError,
    LLMProvider,
    LLMRequest,
    RateLimitPacer,
    create_llm_provider,
    record_daily_llm_tokens,
    release_daily_llm_call,
    require_llm_consent,
    reserve_daily_llm_call,
)
from app.adapters.vector_store import PgVectorStore
from app.agent.metrics import AgentMetrics
from app.core.config import Settings
from app.core.errors import AppError
from app.models.conversation import DEFAULT_CONVERSATION_TITLE
from app.models.document import Document
from app.models.message import Message
from app.models.user import User
from app.schemas.conversation import MAX_USER_QUESTION_CHARS, MessageResponse
from app.schemas.search import SearchFilters
from app.services.conversation_service import derive_conversation_title, get_conversation
from app.services.rag_service import (
    _FAILED_CONTENT,
    _REFUSAL_NO_CONTEXT,
    _TRUNCATED_CONTENT,
    RAG_MAX_OUTPUT_TOKENS,
    RetrievedPassage,
    _replace_trailing_failed_turn_if_retry,
    build_rag_prompt,
    hydrate_message_responses,
    resolve_grounded_reply,
    retrieve_passages,
)

logger = logging.getLogger(__name__)

# Hard retry limit enforced in graph state (never by prompt).
# Guarantees at most 2 LLM calls per question (normally 1; 0 on deterministic refusal).
MAX_AGENT_RETRIES = 1

# Untuned weak-retrieval heuristic on refusal: Phase 3 showed similarity scores
# cannot separate unanswerable questions (AUROC ~0.63). This threshold is NOT tuned
# and only triggers at most one deterministic query-rewrite retry.
WEAK_RETRIEVAL_SCORE_THRESHOLD = 0.55
WEAK_RETRIEVAL_MIN_PASSAGES = 2

DEFAULT_MAX_CHECKPOINT_THREADS = 256

_STOP_WORDS: frozenset[str] = frozenset(
    {
        "a",
        "about",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "by",
        "can",
        "could",
        "describe",
        "did",
        "do",
        "does",
        "explain",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "i",
        "in",
        "into",
        "is",
        "it",
        "its",
        "me",
        "my",
        "of",
        "on",
        "or",
        "please",
        "should",
        "summarize",
        "tell",
        "that",
        "the",
        "their",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    }
)
_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")

RouteOutcome = Literal["no_documents", "question_too_long", "needs_retrieval"]


def deterministic_rewrite_query(question: str) -> str:
    """Deterministic, zero-LLM query rewrite: strip question framing and stop-words.

    Returns the whitespace-normalized original string if stripping removes all tokens.
    """
    normalized = " ".join(question.split())
    tokens = _WORD_RE.findall(normalized.lower())
    seen: set[str] = set()
    kept: list[str] = []
    for tok in tokens:
        if tok in _STOP_WORDS or len(tok) <= 1 or tok in seen:
            continue
        seen.add(tok)
        kept.append(tok)
    if not kept:
        return normalized
    return " ".join(kept)


class BoundedInMemorySaver(InMemorySaver):
    """In-memory LangGraph checkpointer with LRU thread cap to prevent unbounded growth."""

    def __init__(self, *, max_threads: int = DEFAULT_MAX_CHECKPOINT_THREADS) -> None:
        super().__init__()
        if max_threads < 1:
            raise ValueError("max_threads must be >= 1")
        self.max_threads = max_threads
        self._thread_order: OrderedDict[str, None] = OrderedDict()

    def _track_thread(self, config: RunnableConfig) -> None:
        configurable = config.get("configurable") or {}
        thread_id = configurable.get("thread_id")
        if not isinstance(thread_id, str):
            return
        self._thread_order[thread_id] = None
        self._thread_order.move_to_end(thread_id)
        while len(self._thread_order) > self.max_threads:
            evicted_id, _ = self._thread_order.popitem(last=False)
            super().delete_thread(evicted_id)

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        result = super().put(config, checkpoint, metadata, new_versions)
        self._track_thread(config)
        return result

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        result = await super().aput(config, checkpoint, metadata, new_versions)
        self._track_thread(config)
        return result

    def delete_thread(self, thread_id: str) -> None:
        self._thread_order.pop(thread_id, None)
        super().delete_thread(thread_id)

    async def adelete_thread(self, thread_id: str) -> None:
        self._thread_order.pop(thread_id, None)
        await super().adelete_thread(thread_id)

    def active_thread_count(self) -> int:
        return len(self.storage)


class AgentState(TypedDict, total=False):
    """Serializable LangGraph state (contains no DB handles or providers)."""

    question: str
    current_query: str
    retry_count: int
    llm_calls: int
    nodes_visited: list[str]
    route: RouteOutcome
    passage_count: int
    top_score: float | None
    # Stored as plain dicts so LangGraph's msgpack serializer handles checkpoints cleanly.
    passages: list[dict[str, Any]]
    status: str  # "complete" | "refused" | "truncated" | "failed"
    verdict: str | None  # "answerable" | "unanswerable" | "malformed" | None
    content: str
    citations: list[dict[str, object]]
    model_id: str | None
    prompt_tokens: int
    completion_tokens: int
    thinking_tokens: int
    latency_ms: int
    verify_passed: bool
    retry_reason: str
    weak_retrieval_fired: bool
    first_pass_verdict: str | None
    quota_exhausted_on_retry: bool


@dataclass
class AgentRunResult:
    """Final output of one agent graph execution (privacy-safe metadata + answer)."""

    status: str
    verdict: str | None
    content: str
    citations: list[dict[str, object]]
    model_id: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    thinking_tokens: int | None
    latency_ms: int | None
    route: RouteOutcome
    retry_count: int
    retry_reason: str
    llm_calls: int
    nodes_visited: tuple[str, ...]
    weak_retrieval_fired: bool


@dataclass(frozen=True)
class AgentRuntimeDeps:
    """Non-serializable runtime dependencies bound into graph node closures."""

    session_factory: async_sessionmaker[AsyncSession]
    settings: Settings
    vector_store: PgVectorStore
    embed_semaphore: asyncio.Semaphore
    provider: LLMProvider
    user_id: uuid.UUID
    filters: SearchFilters | None
    metrics: AgentMetrics


def _serialize_passages(passages: Sequence[RetrievedPassage]) -> list[dict[str, Any]]:
    return [
        {
            "marker": p.marker,
            "chunk_id": str(p.chunk_id),
            "document_id": str(p.document_id),
            "document_title": p.document_title,
            "document_version": p.document_version,
            "page_start": p.page_start,
            "page_end": p.page_end,
            "token_count": p.token_count,
            "content": p.content,
            "score": p.score,
        }
        for p in passages
    ]


def _deserialize_passages(raw: Sequence[dict[str, Any]]) -> list[RetrievedPassage]:
    return [
        RetrievedPassage(
            marker=str(p["marker"]),
            chunk_id=uuid.UUID(str(p["chunk_id"])),
            document_id=uuid.UUID(str(p["document_id"])),
            document_title=str(p["document_title"]),
            document_version=int(p["document_version"])
            if p.get("document_version") is not None
            else None,
            page_start=int(p["page_start"]) if p.get("page_start") is not None else None,
            page_end=int(p["page_end"]) if p.get("page_end") is not None else None,
            token_count=int(p["token_count"]),
            content=str(p["content"]),
            score=float(p["score"]) if p.get("score") is not None else None,
        )
        for p in raw
    ]


def build_agent_graph(
    deps: AgentRuntimeDeps,
    *,
    checkpointer: BoundedInMemorySaver | None = None,
    interrupt_before: Sequence[str] | None = None,
) -> Any:
    """Compile the Phase 6.1 StateGraph with runtime dependencies bound in closures."""

    async def router_node(state: AgentState) -> dict[str, Any]:
        deps.metrics.record_node("router")
        visited = [*state.get("nodes_visited", []), "router"]
        question = state["question"]

        if len(question) > MAX_USER_QUESTION_CHARS:
            return {
                "nodes_visited": visited,
                "route": "question_too_long",
                "status": "failed",
                "verdict": None,
                "content": f"Question exceeds the {MAX_USER_QUESTION_CHARS}-character limit.",
                "citations": [],
                "retry_reason": "none",
            }

        async with deps.session_factory() as session:
            await session.execute(text("SET TRANSACTION READ ONLY"))
            has_doc = (
                await session.execute(
                    select(Document.id)
                    .where(
                        Document.user_id == deps.user_id,
                        Document.deleted_at.is_(None),
                        Document.active_version.is_not(None),
                    )
                    .limit(1)
                )
            ).scalar_one_or_none()

        if has_doc is None:
            return {
                "nodes_visited": visited,
                "route": "no_documents",
                "status": "refused",
                "verdict": "unanswerable",
                "content": _REFUSAL_NO_CONTEXT,
                "citations": [],
                "retry_reason": "none",
            }

        return {
            "nodes_visited": visited,
            "route": "needs_retrieval",
            "current_query": question,
            "retry_count": state.get("retry_count", 0),
            "llm_calls": state.get("llm_calls", 0),
            "retry_reason": "none",
            "weak_retrieval_fired": False,
        }

    def route_after_router(state: AgentState) -> Literal["retrieve", "finalize"]:
        if state.get("route") == "needs_retrieval":
            return "retrieve"
        return "finalize"

    async def retrieve_node(state: AgentState) -> dict[str, Any]:
        deps.metrics.record_node("retrieve")
        visited = [*state.get("nodes_visited", []), "retrieve"]
        query = state.get("current_query") or state["question"]

        passages = await retrieve_passages(
            deps.session_factory,
            settings=deps.settings,
            vector_store=deps.vector_store,
            embed_semaphore=deps.embed_semaphore,
            user_id=deps.user_id,
            query=query,
            filters=deps.filters,
        )
        scores = [p.score for p in passages if p.score is not None]
        top_score = max(scores) if scores else None

        update: dict[str, Any] = {
            "nodes_visited": visited,
            "passages": _serialize_passages(passages),
            "passage_count": len(passages),
            "top_score": top_score,
        }
        if not passages:
            update.update(
                {
                    "status": "refused",
                    "verdict": "unanswerable",
                    "content": _REFUSAL_NO_CONTEXT,
                    "citations": [],
                }
            )
        return update

    def route_after_retrieve(state: AgentState) -> Literal["answer", "rewrite_query", "finalize"]:
        if state.get("passage_count", 0) > 0:
            return "answer"
        retry_count = state.get("retry_count", 0)
        if retry_count < MAX_AGENT_RETRIES:
            current_q = state.get("current_query") or state["question"]
            rewritten = deterministic_rewrite_query(current_q)
            if rewritten.lower() != current_q.strip().lower():
                return "rewrite_query"
        return "finalize"

    async def answer_node(state: AgentState) -> dict[str, Any]:
        deps.metrics.record_node("answer")
        visited = [*state.get("nodes_visited", []), "answer"]
        passages = _deserialize_passages(state.get("passages", []))
        llm_calls = state.get("llm_calls", 0)

        # Hard guard against exceeding max 2 LLM calls even if graph state is manipulated.
        if llm_calls >= MAX_AGENT_RETRIES + 1:
            return {"nodes_visited": visited}

        # Reserve 1 daily quota slot in a short TX before the LLM call.
        try:
            async with deps.session_factory() as session:
                usage_day = await reserve_daily_llm_call(
                    session,
                    user_id=deps.user_id,
                    model=deps.provider.model_name,
                    daily_limit=deps.settings.llm_user_daily_limit,
                    tz_name=deps.settings.llm_quota_timezone,
                )
                await session.commit()
        except AppError as exc:
            # If the user already spent their final daily slot on pass 1, keep pass 1's
            # outcome rather than exceeding the daily limit or losing the first response.
            if exc.code == "llm_user_daily_limit_reached" and llm_calls >= 1:
                return {
                    "nodes_visited": visited,
                    "quota_exhausted_on_retry": True,
                }
            raise

        system_instruction, user_prompt = build_rag_prompt(state["question"], passages)
        llm_request = LLMRequest(
            system_instruction=system_instruction,
            messages=(LLMMessage(role="user", content=user_prompt),),
            max_output_tokens=RAG_MAX_OUTPUT_TOKENS,
        )

        prev_prompt = state.get("prompt_tokens", 0)
        prev_completion = state.get("completion_tokens", 0)
        prev_thinking = state.get("thinking_tokens", 0)
        prev_latency = state.get("latency_ms", 0)

        try:
            llm_response = await deps.provider.generate(llm_request)
        except LLMOutputTruncatedError:
            # Output was processed and truncated -> keep the reserved daily call slot.
            return {
                "nodes_visited": visited,
                "llm_calls": llm_calls + 1,
                "status": "truncated",
                "verdict": None,
                "content": _TRUNCATED_CONTENT,
                "citations": [],
                "model_id": deps.provider.model_name,
                "prompt_tokens": prev_prompt,
                "completion_tokens": prev_completion,
                "thinking_tokens": prev_thinking,
                "latency_ms": prev_latency,
            }
        except AppError:
            async with deps.session_factory() as session:
                await release_daily_llm_call(
                    session,
                    user_id=deps.user_id,
                    usage_day=usage_day,
                    model=deps.provider.model_name,
                )
                await session.commit()
            raise

        async with deps.session_factory() as session:
            await record_daily_llm_tokens(
                session,
                user_id=deps.user_id,
                usage_day=usage_day,
                model=deps.provider.model_name,
                tokens=(
                    llm_response.prompt_tokens
                    + llm_response.completion_tokens
                    + llm_response.thinking_tokens
                ),
            )
            await session.commit()

        grounded = resolve_grounded_reply(llm_response.text, passages)
        return {
            "nodes_visited": visited,
            "llm_calls": llm_calls + 1,
            "status": grounded.status,
            "verdict": grounded.verdict,
            "content": grounded.content,
            "citations": grounded.citations,
            "model_id": llm_response.model,
            "prompt_tokens": prev_prompt + llm_response.prompt_tokens,
            "completion_tokens": prev_completion + llm_response.completion_tokens,
            "thinking_tokens": prev_thinking + llm_response.thinking_tokens,
            "latency_ms": prev_latency + llm_response.latency_ms,
        }

    async def verify_node(state: AgentState) -> dict[str, Any]:
        deps.metrics.record_node("verify")
        visited = [*state.get("nodes_visited", []), "verify"]

        if state.get("quota_exhausted_on_retry"):
            return {"nodes_visited": visited, "verify_passed": False}

        status_val = state.get("status", "failed")
        verdict_val = state.get("verdict")
        citations = state.get("citations", [])
        passages = _deserialize_passages(state.get("passages", []))
        valid_doc_ids = {str(p.document_id) for p in passages}
        retry_count = state.get("retry_count", 0)
        weak_fired = bool(state.get("weak_retrieval_fired", False))
        retry_reason = state.get("retry_reason", "none")

        citations_valid = all(
            isinstance(c.get("document_id"), str) and str(c["document_id"]) in valid_doc_ids
            for c in citations
        )

        # Case 1: complete grounded answer with >= 1 valid retrieved citation.
        if (
            status_val == "complete"
            and verdict_val == "answerable"
            and len(citations) >= 1
            and citations_valid
        ):
            return {
                "nodes_visited": visited,
                "verify_passed": True,
                "weak_retrieval_fired": weak_fired,
                "retry_reason": retry_reason,
            }

        # Case 2: clean refusal with 0 citations -> check untuned weak-retrieval heuristic.
        if status_val == "refused" and verdict_val == "unanswerable" and len(citations) == 0:
            top_score = state.get("top_score")
            passage_count = state.get("passage_count", 0)
            is_weak = (
                top_score is not None and top_score < WEAK_RETRIEVAL_SCORE_THRESHOLD
            ) or passage_count < WEAK_RETRIEVAL_MIN_PASSAGES

            if is_weak and retry_count < MAX_AGENT_RETRIES:
                current_q = state.get("current_query") or state["question"]
                rewritten = deterministic_rewrite_query(current_q)
                if rewritten.lower() != current_q.strip().lower():
                    return {
                        "nodes_visited": visited,
                        "verify_passed": False,
                        "weak_retrieval_fired": True,
                        "retry_reason": "weak_retrieval_refusal",
                    }
            return {
                "nodes_visited": visited,
                "verify_passed": True,
                "weak_retrieval_fired": weak_fired,
                "retry_reason": retry_reason,
            }

        # Case 3: verify failure (truncated, malformed, or inconsistent citations).
        next_reason = (
            "verify_failed"
            if retry_count < MAX_AGENT_RETRIES and retry_reason == "none"
            else retry_reason
        )
        return {
            "nodes_visited": visited,
            "verify_passed": False,
            "weak_retrieval_fired": weak_fired,
            "retry_reason": next_reason,
        }

    def route_after_verify(state: AgentState) -> Literal["rewrite_query", "finalize"]:
        if state.get("verify_passed", False):
            return "finalize"
        if state.get("retry_count", 0) >= MAX_AGENT_RETRIES:
            return "finalize"
        if state.get("quota_exhausted_on_retry"):
            return "finalize"
        return "rewrite_query"

    async def rewrite_query_node(state: AgentState) -> dict[str, Any]:
        deps.metrics.record_node("rewrite_query")
        visited = [*state.get("nodes_visited", []), "rewrite_query"]
        current_q = state.get("current_query") or state["question"]
        rewritten = deterministic_rewrite_query(current_q)
        reason = state.get("retry_reason", "none")
        if reason == "none" and state.get("passage_count", 0) == 0:
            reason = "zero_passages"
        return {
            "nodes_visited": visited,
            "current_query": rewritten,
            "retry_count": state.get("retry_count", 0) + 1,
            "retry_reason": reason,
        }

    async def finalize_node(state: AgentState) -> dict[str, Any]:
        deps.metrics.record_node("finalize")
        visited = [*state.get("nodes_visited", []), "finalize"]
        route: RouteOutcome = state.get("route", "needs_retrieval")
        status_val = state.get("status", "failed")
        verdict_val = state.get("verdict")
        retry_count = state.get("retry_count", 0)
        retry_reason = state.get("retry_reason", "none")
        llm_calls = state.get("llm_calls", 0)
        weak_fired = bool(state.get("weak_retrieval_fired", False))

        outcome_bucket = "malformed" if verdict_val == "malformed" else status_val
        retried = retry_count > 0
        recovered = retried and status_val == "complete" and verdict_val == "answerable"
        weak_recovered = weak_fired and recovered

        deps.metrics.record_run(
            route=route,
            outcome=outcome_bucket,
            retry_reason=retry_reason,
            llm_calls=llm_calls,
            retried=retried,
            recovered=recovered,
            weak_retrieval_fired=weak_fired,
            weak_retrieval_recovered=weak_recovered,
        )

        # Privacy rule: log counts/outcomes only — never question, answer, or chunk text.
        logger.info(
            "Agent run finalized",
            extra={
                "user_id": str(deps.user_id),
                "route": route,
                "status": status_val,
                "verdict": verdict_val,
                "retry_count": retry_count,
                "retry_reason": retry_reason,
                "llm_calls": llm_calls,
                "weak_retrieval_fired": weak_fired,
                "nodes_visited": visited,
            },
        )
        return {"nodes_visited": visited}

    graph = StateGraph(AgentState)
    graph.add_node("router", router_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("answer", answer_node)
    graph.add_node("verify", verify_node)
    graph.add_node("rewrite_query", rewrite_query_node)
    graph.add_node("finalize", finalize_node)

    graph.add_edge(START, "router")
    graph.add_conditional_edges(
        "router",
        route_after_router,
        {"retrieve": "retrieve", "finalize": "finalize"},
    )
    graph.add_conditional_edges(
        "retrieve",
        route_after_retrieve,
        {"answer": "answer", "rewrite_query": "rewrite_query", "finalize": "finalize"},
    )
    graph.add_edge("answer", "verify")
    graph.add_conditional_edges(
        "verify",
        route_after_verify,
        {"rewrite_query": "rewrite_query", "finalize": "finalize"},
    )
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_edge("finalize", END)

    return graph.compile(
        checkpointer=checkpointer,
        interrupt_before=list(interrupt_before) if interrupt_before else None,
    )


async def run_agent_graph(
    deps: AgentRuntimeDeps,
    *,
    question: str,
    thread_id: str,
    checkpointer: BoundedInMemorySaver | None = None,
    clear_checkpoint_on_finish: bool = True,
) -> AgentRunResult:
    """Invoke the compiled agent graph for one question and clear thread checkpoints on finish."""
    saver = checkpointer if checkpointer is not None else BoundedInMemorySaver()
    compiled = build_agent_graph(deps, checkpointer=saver)
    config: RunnableConfig = {"configurable": {"thread_id": thread_id}}

    try:
        final_state: AgentState = await compiled.ainvoke(
            {"question": question, "nodes_visited": [], "retry_count": 0, "llm_calls": 0},
            config=config,
        )
    finally:
        if clear_checkpoint_on_finish:
            await saver.adelete_thread(thread_id)

    llm_calls = int(final_state.get("llm_calls", 0))
    return AgentRunResult(
        status=str(final_state.get("status", "failed")),
        verdict=final_state.get("verdict"),
        content=str(final_state.get("content", _FAILED_CONTENT)),
        citations=list(final_state.get("citations", [])),
        model_id=final_state.get("model_id"),
        prompt_tokens=int(final_state["prompt_tokens"]) if llm_calls > 0 else None,
        completion_tokens=int(final_state["completion_tokens"]) if llm_calls > 0 else None,
        thinking_tokens=int(final_state["thinking_tokens"]) if llm_calls > 0 else None,
        latency_ms=int(final_state["latency_ms"]) if llm_calls > 0 else None,
        route=final_state.get("route", "needs_retrieval"),
        retry_count=int(final_state.get("retry_count", 0)),
        retry_reason=str(final_state.get("retry_reason", "none")),
        llm_calls=llm_calls,
        nodes_visited=tuple(final_state.get("nodes_visited", [])),
        weak_retrieval_fired=bool(final_state.get("weak_retrieval_fired", False)),
    )


async def answer_in_conversation_agent(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    settings: Settings,
    vector_store: PgVectorStore,
    embed_semaphore: asyncio.Semaphore,
    provider: LLMProvider | None,
    pacer: RateLimitPacer | None = None,
    checkpointer: BoundedInMemorySaver | None = None,
    metrics: AgentMetrics | None = None,
    user: User,
    conversation_id: uuid.UUID,
    content: str,
    filters: SearchFilters | None = None,
) -> tuple[MessageResponse, MessageResponse]:
    """Run the Phase 6.1 agent graph for a conversation turn with full parity to RAG mode.

    * Enforces conversation ownership (404 for other users), ``llm_cloud_consent``
      (403 ``llm_consent_required``, including with ``FakeLLMProvider``), and
      ``llm_daily_usage`` per actual LLM call.
    * Never holds a database transaction open across an LLM call.
    * Persists the user message first and a single assistant message after the graph finishes.
    """
    # TX 1: verify owner, resolve provider, enforce consent, persist user message.
    async with session_factory() as session:
        conv = await get_conversation(session, user_id=user.id, conversation_id=conversation_id)
        active_provider = (
            provider if provider is not None else create_llm_provider(settings, pacer=pacer)
        )
        require_llm_consent(user.settings, provider_name=active_provider.provider_name)

        if conv.title == DEFAULT_CONVERSATION_TITLE:
            conv.title = derive_conversation_title(content)

        await _replace_trailing_failed_turn_if_retry(
            session,
            conversation_id=conv.id,
            user_id=user.id,
            content=content,
        )

        user_msg = Message(
            conversation_id=conv.id,
            user_id=user.id,
            role="user",
            content=content,
            status="complete",
        )
        session.add(user_msg)
        await session.commit()
        await session.refresh(user_msg)
        user_msg_resp = (
            await hydrate_message_responses(session, user_id=user.id, messages=[user_msg])
        )[0]

    deps = AgentRuntimeDeps(
        session_factory=session_factory,
        settings=settings,
        vector_store=vector_store,
        embed_semaphore=embed_semaphore,
        provider=active_provider,
        user_id=user.id,
        filters=filters,
        metrics=metrics if metrics is not None else AgentMetrics(),
    )

    try:
        result = await run_agent_graph(
            deps,
            question=content,
            thread_id=str(conversation_id),
            checkpointer=checkpointer,
            clear_checkpoint_on_finish=True,
        )
    except AppError:
        async with session_factory() as session:
            failed_msg = Message(
                conversation_id=conversation_id,
                user_id=user.id,
                role="assistant",
                content=_FAILED_CONTENT,
                status="failed",
                verdict=None,
                model_id=active_provider.model_name,
                citations=[],
            )
            session.add(failed_msg)
            await session.commit()
        raise

    async with session_factory() as session:
        assistant_msg = Message(
            conversation_id=conversation_id,
            user_id=user.id,
            role="assistant",
            content=result.content,
            status=result.status,
            verdict=result.verdict,
            model_id=result.model_id,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            thinking_tokens=result.thinking_tokens,
            latency_ms=result.latency_ms,
            citations=result.citations,
        )
        session.add(assistant_msg)
        await session.commit()
        await session.refresh(assistant_msg)
        assistant_msg_resp = (
            await hydrate_message_responses(session, user_id=user.id, messages=[assistant_msg])
        )[0]

    return user_msg_resp, assistant_msg_resp
