# glosseval

**Context-sensitive glossary and terminology evaluation with leakage-free splitting and risk calibration.**

`glosseval` is a lightweight, zero-dependency Python package for evaluating terminology-constrained machine translation and LLM translation systems.

A translation system can achieve high glossary hit rates while still applying glossary entries in the wrong sense (for example, forcing `bank -> 银行` in *"He sat on the river bank"*). `glosseval` provides reproducible metrics, leakage-free lexeme splits, and risk-budgeted threshold calibration to measure whether a model distinguishes valid terminology contexts from false triggers.

## Features

- **Terminology usage (`usage`)**: Compare baseline vs. constrained translations (`retained`, `lost`, `added`, `absent`) with ASCII word-boundary matching and NFKC normalization.
- **Context-sensitivity auditing (`audit`)**: Compute overall AUROC, within-mapping cross-item pairwise accuracy (macro across mappings and micro across pairs), per-mapping breakdowns, and thresholded operating rates.
- **Leakage-free splitting (`split` / `check`)**: Deterministic SHA-256 lexeme-grouped $k$-fold splitting so no source term leaks across folds, plus an explicit leakage auditor.
- **Risk calibration (`calibrate` / `curve`)**: Select the lowest score threshold on a development split satisfying a false-accept rate budget, enforce zero lexeme/item overlap with the held-out test split, and sweep full risk-coverage curves.
- **Zero runtime dependencies**: Pure Python 3.10+ standard library only (`noarch: python`).

## Installation

```bash
pip install glosseval
```

Or with conda-forge:

```bash
conda install -c conda-forge glosseval
```

For local development:

```bash
pip install -e ".[dev]"
```

## Quickstart

### Command Line

```bash
glosseval --version
glosseval usage examples/usage.jsonl --pretty
glosseval audit examples/test.csv --threshold 0.8 --pretty
glosseval split examples/test.csv -k 2 > split.jsonl
glosseval check split.jsonl --pretty
glosseval calibrate examples/dev.csv examples/test.csv --budget 0.10 --pretty
glosseval curve examples/dev.csv --pretty
```

### Python API

```python
from glosseval import audit, calibrate, check, load_records, risk_curve, split, usage

dev = load_records("examples/dev.csv")
test = load_records("examples/test.csv")

report = audit(test, threshold=0.8)
print(report["auroc"], report["mapping_macro_accuracy"])

cal = calibrate(dev, test, budget=0.10)
print(cal["dev"]["threshold"], cal["test"]["false_accept_rate"])

folds = split(test, k=2)
print(check(folds))

curve = risk_curve(dev)
```

## Input Schema

Both CSV and UTF-8 JSONL files are supported.

- **`audit` / `calibrate` / `curve`**: `dataset`, `language_pair`, `item_id`, `source_key`, `target_term`, `label` (`1` = supported, `0` = wrong), `score` (or `lexiguard_score`; higher favors acceptance). Optional `role` (`supported` / `wrong`) and `fold` / `outer_test_fold`.
- **`split` / `check`**: `dataset`, `language_pair`, `item_id`, and one of `term_cluster`, `entries[0].source_key`, `gold_term_source`, or `source_key`. `check` additionally requires `fold`.
- **`usage`**: `item_id`, `target_term`, `baseline`, `constrained`.

## License

MIT License. See [LICENSE](LICENSE).
