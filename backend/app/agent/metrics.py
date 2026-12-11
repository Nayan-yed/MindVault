"""Privacy-safe in-process metrics for the Phase 6.1 LangGraph RAG agent.

Records counts only (per node, per deterministic router outcome, per final outcome,
per retry reason, and LLM call totals). Never stores or logs question, answer,
chunk, or document text.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field


@dataclass
class AgentMetrics:
    """In-process counters for routing and step success measurement."""

    runs_total: int = 0
    llm_calls_total: int = 0
    max_llm_calls_per_run: int = 0
    retry_recovered: int = 0
    weak_retrieval_heuristic_fired: int = 0
    weak_retrieval_retry_recovered: int = 0
    node_counts: Counter[str] = field(default_factory=Counter)
    route_counts: Counter[str] = field(default_factory=Counter)
    outcome_counts: Counter[str] = field(default_factory=Counter)
    retry_reason_counts: Counter[str] = field(default_factory=Counter)

    def record_node(self, node_name: str) -> None:
        self.node_counts[node_name] += 1

    def record_run(
        self,
        *,
        route: str,
        outcome: str,
        retry_reason: str,
        llm_calls: int,
        retried: bool,
        recovered: bool,
        weak_retrieval_fired: bool,
        weak_retrieval_recovered: bool,
    ) -> None:
        self.runs_total += 1
        self.llm_calls_total += llm_calls
        if llm_calls > self.max_llm_calls_per_run:
            self.max_llm_calls_per_run = llm_calls
        self.route_counts[route] += 1
        self.outcome_counts[outcome] += 1
        self.retry_reason_counts[retry_reason] += 1
        if retried and recovered:
            self.retry_recovered += 1
        if weak_retrieval_fired:
            self.weak_retrieval_heuristic_fired += 1
        if weak_retrieval_recovered:
            self.weak_retrieval_retry_recovered += 1

    def snapshot(self) -> dict[str, object]:
        return {
            "runs_total": self.runs_total,
            "llm_calls_total": self.llm_calls_total,
            "max_llm_calls_per_run": self.max_llm_calls_per_run,
            "retry_recovered": self.retry_recovered,
            "weak_retrieval_heuristic_fired": self.weak_retrieval_heuristic_fired,
            "weak_retrieval_retry_recovered": self.weak_retrieval_retry_recovered,
            "node_counts": dict(self.node_counts),
            "route_counts": dict(self.route_counts),
            "outcome_counts": dict(self.outcome_counts),
            "retry_reason_counts": dict(self.retry_reason_counts),
        }

    def reset(self) -> None:
        self.runs_total = 0
        self.llm_calls_total = 0
        self.max_llm_calls_per_run = 0
        self.retry_recovered = 0
        self.weak_retrieval_heuristic_fired = 0
        self.weak_retrieval_retry_recovered = 0
        self.node_counts.clear()
        self.route_counts.clear()
        self.outcome_counts.clear()
        self.retry_reason_counts.clear()
