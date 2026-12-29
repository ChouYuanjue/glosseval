"""CSV and JSONL readers and writers for glosseval."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any


def load_records(path: str | Path) -> list[dict[str, Any]]:
    """Load records from a CSV or JSONL file (UTF-8 with optional BOM)."""
    file_path = Path(path)
    with file_path.open("r", encoding="utf-8-sig", newline="") as handle:
        if file_path.suffix.lower() == ".csv":
            return list(csv.DictReader(handle))
        return [json.loads(line) for line in handle if line.strip()]


def dump_jsonl(records: Iterable[Mapping[str, Any]], path: str | Path) -> None:
    """Write records as UTF-8 JSON Lines."""
    file_path = Path(path)
    with file_path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
