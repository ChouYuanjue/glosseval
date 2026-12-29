from __future__ import annotations

import pytest

from glosseval import check, split


def make_row(item_id: int, source_key: str, **extra) -> dict:
    return {
        "dataset": "d",
        "language_pair": "en-zh",
        "source_key": source_key,
        "target_term": "t",
        "item_id": item_id,
        "label": item_id % 2,
        "score": 0.5,
        **extra,
    }


def test_lexeme_grouped_split_is_leakage_free_and_deterministic() -> None:
    rows = [
        make_row(1, " Bank ", fold=99),
        make_row(2, "bank"),
        make_row(3, "cell"),
        make_row(4, "plant"),
        make_row(5, "crane"),
    ]
    folds_a = split(rows, k=3)
    folds_b = split(rows, k=3)
    assert folds_a == folds_b
    assert folds_a[0]["legacy_fold"] == 99
    assert folds_a[0]["fold"] == folds_a[1]["fold"]

    report = check(folds_a)
    assert report["leaked_terms"] == []
    assert report["leaked_items"] == []
    assert report["terms"] == 4
    assert report["items"] == 5

    folds_a[1]["fold"] = (folds_a[1]["fold"] + 1) % 3
    leaked = check(folds_a)
    assert leaked["leaked_terms"] == ["d|en-zh|bank"]


def test_split_validation() -> None:
    with pytest.raises(ValueError, match="at least two folds"):
        split([make_row(1, "bank")], k=1)
    with pytest.raises(ValueError, match="Inconsistent item"):
        split([make_row(1, "bank"), make_row(1, "cell")], k=2)
