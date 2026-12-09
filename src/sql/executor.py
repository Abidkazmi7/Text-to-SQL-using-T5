"""
Connects to an SQLite database, executes SQL and retrieves results.
"""

from __future__ import annotations
from dataclasses import dataclass
import sqlite3

@dataclass
class ExecutionResult:
    success: bool
    rows: list[tuple] | None
    error: str | None

class SQLExecutor:
    def execute(self, db_path: str, sql: str, timeout_sec: float = 5.0) -> ExecutionResult:
        conn = None
        try:
            conn = sqlite3.connect(db_path, timeout=timeout_sec)
            with conn:
                cursor = conn.cursor()
                cursor.execute(sql)
                rows = cursor.fetchall()
                return ExecutionResult(success=True, rows=rows, error=None)

        except Exception as e:
            return ExecutionResult(success=False, rows=None, error=str(e))

        finally:
            if conn is not None:
                conn.close()

    def results_match(self, result1: ExecutionResult, result2: ExecutionResult) -> bool:
        if not result1.success or not result2.success:
            return False
        return result1.rows == result2.rows