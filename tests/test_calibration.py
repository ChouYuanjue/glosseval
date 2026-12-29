from __future__ import annotations

import pytest

from glosseval import calibrate, risk_curve


def make_row(item_id: int, score: float, label: int, key: str = "bank") -> dict:
    return {
        "dataset": "d",
        "language_pair": "en-zh",
        "source_key": key,
        "target_term": "银行",
        "item_id": item_id,
        "label": label,
        "score": score,
    }


def test_calibrate_rejects_overlap_and_handles_ties() -> None:
    dev = [make_row(1, 0.5, 1), make_row(2, 0.5, 0)]
    with pytest.raises(ValueError, match="Held-out overlap"):
        calibrate(dev, dev)

    test = [make_row(3, 0.8, 1, "cell"), make_row(4, 0.2, 0, "cell")]
    res = calibrate(dev, test, budget=0.1)
    assert res["dev"]["threshold"] is None
    assert res["test"]["accepted"] == 0


def test_calibrate_budget_and_risk_curve() -> None:
    dev = [
        make_row(1, 0.9, 1, "bank"),
        make_row(2, 0.8, 1, "bank"),
        make_row(3, 0.4, 0, "bank"),
        make_row(4, 0.2, 0, "bank"),
    ]
    test = [
        make_row(10, 0.85, 1, "cell"),
        make_row(11, 0.50, 0, "cell"),
    ]
    res = calibrate(dev, test, budget=0.0)
    assert res["dev"]["threshold"] == 0.8
    assert res["dev"]["false_accept_rate"] == 0.0
    assert res["test"]["accepted"] == 1
    assert res["test"]["false_accept_rate"] == 0.0

    curve = risk_curve(dev)
    assert len(curve) == 5
    assert curve[0]["threshold"] is None
    assert curve[0]["coverage"] == 0.0
    assert curve[-1]["coverage"] == 1.0
