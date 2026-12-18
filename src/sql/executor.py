"""
Connects to an SQLite database, executes SQL and retrieves results.
"""

from __future__ import annotations
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
import sqlite3
from time import monotonic

@dataclass
class ExecutionResult:
    success: bool
    rows: list[tuple] | None
    error: str | None
    columns: tuple[str, ...] = ()
    truncated: bool = False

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

    def execute_read_only(
        self,
        db_path: Path,
        sql: str,
        *,
        row_limit: int = 100,
        timeout_sec: float = 5.0,
    ) -> ExecutionResult:
        uri = f"{db_path.resolve().as_uri()}?mode=ro"
        deadline = monotonic() + timeout_sec

        def stop_at_deadline() -> int:
            return int(monotonic() >= deadline)

        try:
            with closing(sqlite3.connect(uri, uri=True, timeout=timeout_sec)) as conn:
                conn.execute("PRAGMA trusted_schema = OFF")
                conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 1_000_000)
                conn.set_authorizer(self._authorize_read)
                conn.set_progress_handler(stop_at_deadline, 1000)
                cursor = conn.execute(sql)
                if cursor.description is None:
                    return ExecutionResult(False, None, "Expected a query that returns rows.")

                rows = cursor.fetchmany(row_limit + 1)
                if stop_at_deadline():
                    return ExecutionResult(False, None, "Query timed out.")
                return ExecutionResult(
                    success=True,
                    rows=rows[:row_limit],
                    error=None,
                    columns=tuple(column[0] for column in cursor.description),
                    truncated=len(rows) > row_limit,
                )
        except sqlite3.Error as exc:
            if getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_INTERRUPT:
                return ExecutionResult(False, None, "Query timed out.")
            return ExecutionResult(False, None, str(exc))

    @staticmethod
    def _authorize_read(action, _argument1, argument2, database, _source) -> int:
        if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_RECURSIVE):
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_READ:
            # For a table scan without named columns (for example COUNT(*)),
            # SQLite reports an empty column name and may omit the database.
            if database == "main" or (database is None and argument2 == ""):
                return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_FUNCTION and argument2 != "load_extension":
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    def results_match(self, result1: ExecutionResult, result2: ExecutionResult) -> bool:
        if not result1.success or not result2.success:
            return False
        return result1.rows == result2.rows
