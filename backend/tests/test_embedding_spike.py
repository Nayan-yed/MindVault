"""Unit tests for Phase 3.1 embedding spike parity and normalization helpers."""

import math

import pytest

from scripts.embedding_spike import (
    compute_parity_summary,
    cosine_similarity,
    l2_normalize,
)


def test_l2_normalize_produces_unit_vector_and_handles_zero() -> None:
    normed = l2_normalize([3.0, 4.0])
    assert math.isclose(normed[0], 0.6, rel_tol=1e-9)
    assert math.isclose(normed[1], 0.8, rel_tol=1e-9)
    assert math.isclose(sum(v * v for v in normed), 1.0, rel_tol=1e-9)
    assert l2_normalize([0.0, 0.0]) == [0.0, 0.0]


def test_cosine_similarity_and_parity_summary() -> None:
    v1 = l2_normalize([1.0, 2.0, 3.0])
    v2 = l2_normalize([1.0, 2.0, 3.0001])
    assert cosine_similarity(v1, v1) == pytest.approx(1.0, abs=1e-9)

    parity = compute_parity_summary([v1, v1], [v1, v2])
    assert parity.count == 2
    assert parity.min_cosine > 0.99999
    assert parity.max_cosine == pytest.approx(1.0, abs=1e-6)
    assert parity.max_l2_diff < 1e-4


def test_cosine_similarity_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="equal length"):
        cosine_similarity([1.0], [1.0, 2.0])
