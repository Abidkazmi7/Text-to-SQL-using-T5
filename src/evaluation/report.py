"""
Calculates the metrics from a list of EvaluationRecord objects.
"""

from __future__ import annotations
import csv
from dataclasses import asdict, fields
from pathlib import Path

from src.evaluation.records import EvaluationRecord, EvaluationSummary

def summarize(records: list[EvaluationRecord]) -> EvaluationSummary:
    n = len(records)
    if n == 0:
        return EvaluationSummary(0, 0.0, None, 0.0, 0.0)

    exact_match_rate = sum(r.exact_match for r in records) / n
    valid_sql_rate = sum(r.valid_sql for r in records) / n
    avg_time = sum(r.inference_time_ms for r in records) / n

    execution_records = [r for r in records if r.execution_match is not None]
    execution_accuracy = (
        sum(r.execution_match for r in execution_records) / len(execution_records)
        if execution_records
        else None
    )

    return EvaluationSummary(
        n, exact_match_rate, execution_accuracy, valid_sql_rate, avg_time
    )

def format_summary(summary: EvaluationSummary) -> str:
    exec_acc_str = (
        f"{summary.execution_accuracy:.1%}"
        if summary.execution_accuracy is not None
        else "N/A"
    )
    return (
        "====================================\n"
        "Evaluation Summary\n"
        "====================================\n"
        f"Examples: {summary.n_examples}\n"
        f"Exact Match: {summary.exact_match_rate:.1%}\n"
        f"Execution Accuracy: {exec_acc_str}\n"
        f"SQL Validity: {summary.sql_validity_rate:.1%}\n"
        f"Average inference time: {summary.avg_inference_time_ms:.0f} ms\n"
        "===================================="
    )

def write_csv(records: list[EvaluationRecord], out_path: str) -> None:
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [f.name for f in fields(EvaluationRecord)]
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow(asdict(record))