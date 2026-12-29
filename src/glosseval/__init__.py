"""glosseval: Context-sensitive glossary and terminology evaluation.

Higher scores favor accepting a glossary term mapping in context.
"""

from __future__ import annotations

from .calibration import calibrate, risk_curve
from .io import dump_jsonl, load_records
from .metrics import audit, canon, group_key, norm, usage
from .splits import check_splits, split_lexemes

__version__ = "0.1.0"

# Concise aliases matching CLI subcommands
split = split_lexemes
check = check_splits

__all__ = [
    "__version__",
    "audit",
    "calibrate",
    "canon",
    "check",
    "check_splits",
    "dump_jsonl",
    "group_key",
    "load_records",
    "norm",
    "risk_curve",
    "split",
    "split_lexemes",
    "usage",
]
