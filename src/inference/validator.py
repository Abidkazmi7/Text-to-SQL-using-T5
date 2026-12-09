"""
Validate predicted SQL structure for correctness before sending it
to a database for retrieval.
"""

from __future__ import annotations
from dataclasses import dataclass
import re

from src.schema.graph import SchemaGraph

@dataclass
class ValidationResult:
    is_valid: bool
    error: str | None = None

class SQLValidator:
    _IDENT_RE = re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\.([a-zA-Z_][a-zA-Z0-9_]*)\b")

    def validate(self, sql: str, graph: SchemaGraph) -> ValidationResult:
        if not sql.strip():
            return ValidationResult(False, "empty SQL")
        if sql.count("(") != sql.count(")"):
            return ValidationResult(False, "unbalanced parentheses")

        for table, column in self._IDENT_RE.findall(sql):
            if not graph.has_table(table):
                continue  # not every dotted token is a table.column ref; skip silently
            if not graph.has_column(table, column):
                return ValidationResult(False, f"unknown column '{table}.{column}'")

        for match in re.finditer(
            r"\b(?:FROM|JOIN)\s+([a-zA-Z_][a-zA-Z0-9_]*)", sql, re.I
        ):
            table = match.group(1)
            if table.lower() != "table" and not graph.has_table(table):
                return ValidationResult(False, f"unknown table '{table}'")

        return ValidationResult(True)