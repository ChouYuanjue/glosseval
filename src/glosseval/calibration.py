"""Risk-budgeted threshold calibration and risk-coverage curve analysis."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from typing import Any

from .metrics import audit, clean_records, group_key, threshold_rates


def calibrate(
    dev: Iterable[Mapping[str, Any]],
    test: Iterable[Mapping[str, Any]],
    budget: float = 0.1,
) -> dict[str, Any]:
    """Select the lowest score threshold on ``dev`` within a false-accept rate budget.

    Rejects any lexeme-group or ``(dataset, item_id)`` overlap between ``dev`` and ``test``.
    Tied scores are treated atomically. A ``None`` threshold indicates rejecting all candidates.
    """
    if not 0.0 <= budget <= 1.0:
        raise ValueError("Budget must be between 0 and 1")
    dev_clean = clean_records(dev)
    test_clean = clean_records(test)
    for key_fn in (group_key, lambda r: (r["dataset"], r["item_id"])):
        if set(map(key_fn, dev_clean)) & set(map(key_fn, test_clean)):
            raise ValueError("Held-out overlap between dev and test")
    if any({r["label"] for r in split_rows} != {0, 1} for split_rows in (dev_clean, test_clean)):
        raise ValueError("Both positive and negative labels are required in each split")

    neg_by_score: Counter[float] = Counter()
    for r in dev_clean:
        neg_by_score[r["score"]] += 1 - r["label"]
    limit = budget * sum(neg_by_score.values())
    used = 0
    threshold: float | None = None
    for score, neg_count in sorted(neg_by_score.items(), reverse=True):
        if used + neg_count > limit + 1e-12:
            break
        used += neg_count
        threshold = score
    return {
        "budget": budget,
        "dev": threshold_rates(dev_clean, threshold),
        "test": audit(test_clean, threshold),
    }


def risk_curve(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Sweep all distinct score thresholds (plus full rejection) to trace risk vs. coverage."""
    cleaned = clean_records(rows)
    distinct_scores = sorted({r["score"] for r in cleaned}, reverse=True)
    points: list[dict[str, Any]] = [threshold_rates(cleaned, None)]
    for score in distinct_scores:
        points.append(threshold_rates(cleaned, score))
    return points
