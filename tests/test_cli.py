from __future__ import annotations

import json
from pathlib import Path

from glosseval.cli import main

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_cli_end_to_end(capsys, tmp_path: Path) -> None:
    assert main(["usage", str(EXAMPLES / "usage.jsonl")]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["counts"] == {"added": 1, "retained": 1, "lost": 1, "absent": 1}

    assert main(["audit", str(EXAMPLES / "test.csv"), "--threshold", "0.8"]) == 0
    audited = json.loads(capsys.readouterr().out)
    assert audited["rows"] == 6
    assert audited["accepted"] == 3

    assert main(["split", str(EXAMPLES / "test.csv"), "-k", "2"]) == 0
    split_lines = capsys.readouterr().out.strip().splitlines()
    assert len(split_lines) == 6
    split_file = tmp_path / "split.jsonl"
    split_file.write_text("\n".join(split_lines) + "\n", encoding="utf-8")

    assert main(["check", str(split_file)]) == 0
    checked = json.loads(capsys.readouterr().out)
    assert checked["leaked_terms"] == []
    assert checked["leaked_items"] == []

    assert main(["calibrate", str(EXAMPLES / "dev.csv"), str(EXAMPLES / "test.csv")]) == 0
    cal = json.loads(capsys.readouterr().out)
    assert cal["dev"]["threshold"] == 0.85

    assert main(["curve", str(EXAMPLES / "dev.csv")]) == 0
    curve = json.loads(capsys.readouterr().out)
    assert len(curve) == 5
