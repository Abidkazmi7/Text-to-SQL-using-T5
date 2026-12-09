"""
Contains two dataclasses. EvaluationRecord stores the result for one
example and EvaluationSummary stores aggregate metrics (total).
"""

from __future__ import annotations
from dataclasses import dataclass

@dataclass
class EvaluationRecord:
    question: str
    db_id: str
    gold_sql: str
    predicted_sql: str
    exact_match: bool
    valid_sql: bool
    execution_match: bool | None  # None if db_path wasn't available
    inference_time_ms: float

@dataclass
class EvaluationSummary:
    n_examples: int
    exact_match_rate: float
    execution_accuracy: float | None
    sql_validity_rate: float
    avg_inference_time_ms: float