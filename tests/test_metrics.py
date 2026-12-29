from __future__ import annotations

import pytest

from glosseval import audit, canon, group_key, norm, usage


def make_row(
    item_id: int | str,
    score: float,
    label: int,
    source_key: str = "bank",
    target_term: str = "银行",
    **extra,
) -> dict:
    return {
        "dataset": "d",
        "language_pair": "en-zh",
        "source_key": source_key,
        "target_term": target_term,
        "item_id": item_id,
        "label": label,
        "score": score,
        **extra,
    }


def test_normalization_helpers() -> None:
    assert canon("  Ｂａｎｋ\tAccount ") == "bank account"
    assert norm("Bank-Account!") == "bank account"
    assert group_key({"dataset": "wmt", "language_pair": "en-de", "term_cluster": "c:Bank"}) == (
        "wmt|en-de|bank"
    )


def test_audit_pairs_and_same_item_exclusion() -> None:
    rows = [make_row(1, 0.5, 1), make_row(1, 0.1, 0), make_row(2, 0.5, 0)]
    report = audit(rows)
    assert report["pairs"] == 1
    assert report["mapping_macro_accuracy"] == 0.5
    assert report["pair_micro_accuracy"] == 0.5
    assert report["auroc"] == 0.75
    assert audit(rows[:2])["mapping_macro_accuracy"] is None


def test_audit_same_fold_restriction() -> None:
    rows = [
        make_row(1, 0.9, 1, fold=0),
        make_row(2, 0.2, 0, fold=1),
        make_row(3, 0.1, 0, fold=0),
    ]
    report = audit(rows, same_fold=True)
    assert report["pairs"] == 1
    assert report["mapping_macro_accuracy"] == 1.0

    with pytest.raises(ValueError, match="Missing fold"):
        audit([make_row(1, 0.9, 1)], same_fold=True)


def test_audit_validation_errors() -> None:
    with pytest.raises(ValueError, match="Nonfinite score"):
        audit([make_row(1, float("nan"), 0)])
    with pytest.raises(ValueError, match="Nonfinite threshold"):
        audit([make_row(1, 0.5, 1)], threshold=float("inf"))
    with pytest.raises(ValueError, match="Invalid label or role"):
        audit([make_row(1, 0.5, 1, role="wrong")])
    with pytest.raises(ValueError, match="No labelled records"):
        audit([make_row(1, 0.5, 1, role="neutral")])


def test_usage_boundaries_and_cjk() -> None:
    rows = [
        {"item_id": 1, "target_term": "cell", "baseline": "cells", "constrained": "CELL"},
        {"item_id": 2, "target_term": "银行", "baseline": "去银行", "constrained": "去银行"},
        {"item_id": 3, "target_term": "bank", "baseline": "bank", "constrained": "river"},
        {"item_id": 4, "target_term": "plant", "baseline": "tree", "constrained": "shrub"},
    ]
    res = usage(rows)
    assert res["counts"] == {"added": 1, "retained": 1, "lost": 1, "absent": 1}
    assert len(res["items"]) == 4
