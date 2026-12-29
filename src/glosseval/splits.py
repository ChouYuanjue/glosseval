"""Deterministic lexeme-grouped k-fold splitting and leakage verification."""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from typing import Any

from .metrics import group_key


def _stable_hash(seed: int, key: str) -> str:
    return hashlib.sha256(f"{seed}\0{key}".encode()).hexdigest()


def split_lexemes(
    rows: Iterable[Mapping[str, Any]],
    k: int = 5,
    seed: int = 20260807,
) -> list[dict[str, Any]]:
    """Assign deterministic lexeme-grouped folds without cross-fold term leakage.

    Groups records by ``group_key`` within each ``(source_dataset or dataset, language_pair)``
    stratum and greedily balances item counts across ``k`` folds.
    """
    if k < 2:
        raise ValueError("Need at least two folds")
    materialized = list(rows)
    groups: dict[tuple[str, str], dict[str, set[tuple[str, str]]]] = defaultdict(
        lambda: defaultdict(set)
    )
    seen: dict[tuple[str, str], str] = {}
    for r in materialized:
        g = group_key(r)
        cell = (str(r.get("source_dataset") or r["dataset"]), str(r["language_pair"]))
        item = (cell[0], str(r["item_id"]))
        if seen.setdefault(item, g) != g:
            raise ValueError(f"Inconsistent item lexeme group: {item}")
        groups[cell][g].add(item)

    total = [0] * k
    folds: dict[str, int] = {}
    for _cell, cell_groups in sorted(groups.items()):
        loads = [0] * k
        ordered = sorted(cell_groups, key=lambda g: (-len(cell_groups[g]), _stable_hash(seed, g)))
        for g in ordered:
            if g in folds:
                raise ValueError("Inconsistent source dataset across lexeme group")
            best = min(
                range(k),
                key=lambda f: (loads[f], total[f], _stable_hash(seed + f, g)),
            )
            folds[g] = best
            size = len(cell_groups[g])
            loads[best] += size
            total[best] += size

    output: list[dict[str, Any]] = []
    for r in materialized:
        g = group_key(r)
        row_out = dict(r)
        if "fold" in r:
            row_out["legacy_fold"] = r["fold"]
        row_out["lexeme_group"] = g
        row_out["fold"] = folds[g]
        output.append(row_out)
    return output


def check_splits(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Audit fold assignments for cross-fold lexeme or item leakage."""
    terms: dict[str, set[int]] = defaultdict(set)
    items: dict[tuple[str, str], set[int]] = defaultdict(set)
    counts: Counter[int] = Counter()
    for r in rows:
        fold = int(r["fold"])
        terms[group_key(r)].add(fold)
        items[(str(r["dataset"]), str(r["item_id"]))].add(fold)
        counts[fold] += 1
    if not counts:
        raise ValueError("Empty split")
    return {
        "counts": dict(sorted(counts.items())),
        "terms": len(terms),
        "items": len(items),
        "leaked_terms": sorted(g for g, v in terms.items() if len(v) > 1),
        "leaked_items": sorted(list(item) for item, v in items.items() if len(v) > 1),
    }
