"""SQL string normalization so Exact Match isn't fooled by whitespace,
case, or a trailing semicolon."""

from __future__ import annotations
import re

class SQLNormalizer:
    def normalize(self, sql: str) -> str:
        sql = sql.strip().rstrip(";").lower()
        sql = re.sub(r"\s+", " ", sql)
        sql = re.sub(r"\s*([(),])\s*", r"\1", sql)
        return sql