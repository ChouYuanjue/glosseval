"""Core normalization, context-pair auditing, and terminology usage metrics."""

from __future__ import annotations

import math
import re
import unicodedata
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from typing import Any

REQUIRED_FIELDS = ("dataset", "language_pair", "item_id", "source_key", "target_term")


def canon(text: Any) -> str:
    """Normalize text with NFKC, case-folding, and whitespace collapsing."""
    return " ".join(unicodedata.normalize("NFKC", str(text)).casefold().split())


def norm(text: Any) -> str:
    """Extract normalized word tokens for mapping-key grouping."""
    return " ".join(re.findall(r"\w+", canon(text)))


def group_key(record: Mapping[str, Any]) -> str:
    """Resolve the canonical lexeme group key for held-out splitting and leakage checks.

    Priority order:
    1. Suffix after ':' in ``term_cluster``
    2. ``entries[0]['source_key']``
    3. ``gold_term_source``
    4. ``source_key``
    """
    cluster = record.get("term_cluster") or ""
    entries = record.get("entries") or [{}]
    first_entry = entries[0] if isinstance(entries, list) and entries else {}
    focus = (
        cluster.split(":", 1)[1]
        if isinstance(cluster, str) and ":" in cluster
        else (
            (first_entry.get("source_key") if isinstance(first_entry, Mapping) else None)
            or record.get("gold_term_source")
            or record.get("source_key")
        )
    )
    if not focus or not canon(focus):
        raise ValueError("Missing source key for lexeme grouping")
    return f"{record['dataset']}|{record['language_pair']}|{canon(focus)}"


def clean_records(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Validate and normalize labeled terminology records."""
    result: list[dict[str, Any]] = []
    for raw in rows:
        role = raw.get("role")
        if role and role not in ("supported", "wrong"):
            continue
        label_str = str(raw["label"])
        if label_str not in ("0", "1") or (role and (role == "supported") != (label_str == "1")):
            raise ValueError("Invalid label or role")
        raw_score = raw.get("score", raw.get("lexiguard_score"))
        if raw_score is None or raw_score == "":
            raise ValueError("Missing score")
        score = float(raw_score)
        if not math.isfinite(score):
            raise ValueError("Nonfinite score")
        if any(raw.get(k) is None or not str(raw[k]).strip() for k in REQUIRED_FIELDS):
            raise ValueError("Missing mapping or item field")
        cleaned = dict(raw)
        cleaned["label"] = int(label_str)
        cleaned["score"] = score
        cleaned["item_id"] = str(raw["item_id"])
        result.append(cleaned)
    if not result:
        raise ValueError("No labelled records")
    return result


def safe_ratio(numerator: float, denominator: float) -> float | None:
    """Return numerator / denominator, or None when denominator is zero."""
    return numerator / denominator if denominator else None


def _wins(sorted_negatives: list[float], score: float) -> float:
    return (bisect_left(sorted_negatives, score) + bisect_right(sorted_negatives, score)) / 2.0


def threshold_rates(rows: list[dict[str, Any]], threshold: float | None) -> dict[str, Any]:
    """Compute acceptance, false-accept rate, precision, recall, and coverage at a threshold."""
    positives = sum(r["label"] for r in rows)
    negatives = len(rows) - positives
    accepted = [r for r in rows if threshold is not None and r["score"] >= threshold]
    tp = sum(r["label"] for r in accepted)
    fp = len(accepted) - tp
    return {
        "threshold": threshold,
        "accepted": len(accepted),
        "wrong_accepted": fp,
        "false_accept_rate": safe_ratio(fp, negatives),
        "precision": safe_ratio(tp, len(accepted)),
        "recall": safe_ratio(tp, positives),
        "coverage": safe_ratio(len(accepted), len(rows)),
    }


def audit(
    rows: Iterable[Mapping[str, Any]],
    threshold: float | None = 0.5,
    same_fold: bool = False,
) -> dict[str, Any]:
    """Audit context sensitivity of terminology acceptability scores.

    Computes overall AUROC, within-mapping cross-item pairwise accuracy
    (macro-averaged across eligible mappings and micro-averaged across pairs),
    per-mapping breakdowns, and thresholded operating rates.
    """
    cleaned = clean_records(rows)
    if threshold is not None and not math.isfinite(threshold):
        raise ValueError("Nonfinite threshold")

    negatives = sorted(r["score"] for r in cleaned if not r["label"])
    positives_count = len(cleaned) - len(negatives)
    auc = safe_ratio(
        sum(_wins(negatives, r["score"]) for r in cleaned if r["label"]),
        len(negatives) * positives_count,
    )

    groups: dict[tuple[tuple[str, str, str, str], int | None], list[dict[str, Any]]] = defaultdict(
        list
    )
    for r in cleaned:
        fold_val = r.get("outer_test_fold", r.get("fold"))
        if same_fold and fold_val in (None, ""):
            raise ValueError("Missing fold for same_fold evaluation")
        mapping_key = (
            str(r["dataset"]),
            str(r["language_pair"]),
            norm(r["source_key"]),
            norm(r["target_term"]),
        )
        if not all(mapping_key):
            raise ValueError("Empty normalized mapping")
        groups[(mapping_key, int(fold_val) if same_fold else None)].append(r)

    counts: Counter[tuple[str, str, str, str]] = Counter()
    wins: Counter[tuple[str, str, str, str]] = Counter()

    for (mapping_key, _fold), group_rows in groups.items():
        all_neg = sorted(r["score"] for r in group_rows if not r["label"])
        by_item: dict[str, list[float]] = defaultdict(list)
        for r in group_rows:
            if not r["label"]:
                by_item[r["item_id"]].append(r["score"])
        for values in by_item.values():
            values.sort()
        for r in group_rows:
            if r["label"]:
                excluded = by_item[r["item_id"]]
                counts[mapping_key] += len(all_neg) - len(excluded)
                wins[mapping_key] += _wins(all_neg, r["score"]) - _wins(excluded, r["score"])

    by_mapping = [
        {"mapping": list(k), "pairs": n, "accuracy": wins[k] / n}
        for k, n in sorted(counts.items())
        if n
    ]
    total_pairs = sum(counts.values())
    total_wins = sum(wins.values())
    return {
        "rows": len(cleaned),
        "auroc": auc,
        "eligible_mappings": len(by_mapping),
        "pairs": total_pairs,
        "mapping_macro_accuracy": safe_ratio(
            sum(item["accuracy"] for item in by_mapping), len(by_mapping)
        ),
        "pair_micro_accuracy": safe_ratio(total_wins, total_pairs),
        "by_mapping": by_mapping,
        **threshold_rates(cleaned, threshold),
    }


def usage(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Compare target-term realization between baseline and constrained translations.

    Classifies each item into ``retained``, ``lost``, ``added``, or ``absent``.
    ASCII terms enforce alphanumeric/underscore word boundaries; non-ASCII scripts
    (e.g., CJK) match literally after NFKC case-folding.
    """
    counts: Counter[str] = Counter()
    items: list[dict[str, Any]] = []
    for r in rows:
        term = canon(r["target_term"])
        if not term:
            raise ValueError("Empty target term")
        pattern = re.escape(term)
        if re.fullmatch(r"[\w -]+", term, re.ASCII):
            pattern = r"(?<![a-z0-9_])" + pattern + r"(?![a-z0-9_])"
        in_base = bool(re.search(pattern, canon(r["baseline"])))
        in_const = bool(re.search(pattern, canon(r["constrained"])))
        if in_base:
            status = "retained" if in_const else "lost"
        else:
            status = "added" if in_const else "absent"
        counts[status] += 1
        items.append({"item_id": r["item_id"], "target_term": term, "status": status})
    return {"counts": dict(counts), "items": items}
