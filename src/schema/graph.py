"""
Stores objects created by parser.py. Each object is of type SchemaGraph:
    SchemaGraph(
        db_id="xy",
        tables=[...],
        foreign_keys=[...]
    )

Also includes method for graph navigation (BFS) for traversal between tables
which require JOINS.
"""

from __future__ import annotations
from dataclasses import dataclass, field

import collections

@dataclass
class Column:
    name: str  # normalized (lowercase, matches serializer output)
    original_name: str  # as it appears in the actual database
    dtype: str
    table: str

@dataclass
class Table:
    name: str
    original_name: str
    columns: list[Column] = field(default_factory=list)

    def column_names(self) -> list[str]:
        return [col.name for col in self.columns]

@dataclass
class ForeignKey:
    from_column: str
    to_column: str

class SchemaGraph:
    """Structured representation of one database's schema built by SchemaParser"""

    def __init__(self, db_id: str, tables: list[Table], foreign_keys: list[ForeignKey]):
        self.db_id = db_id
        self._tables: dict[str, Table] = {t.name: t for t in tables}
        self.foreign_keys = foreign_keys

    def get_table(self, table_name: str) -> Table:
        return self._tables[table_name.lower()]

    def get_column(self, table_name: str, column_name: str) -> Column:
        table = self.get_table(table_name)
        for col in table.columns:
            if col.name == column_name.lower():
                return col
        raise ValueError(f"Column {column_name} not found in table {table_name}")

    def has_table(self, table_name: str) -> bool:
        return table_name.lower() in self._tables

    def has_column(self, table_name: str, column_name: str) -> bool:
        if not self.has_table(table_name):
            return False
        table = self.get_table(table_name)
        return any(col.name == column_name.lower() for col in table.columns)

    def table_names(self) -> list[str]:
        return list(self._tables.keys())

    @property
    def tables(self) -> list[Table]:
        return list(self._tables.values())

    def all_columns(self) -> list[Column]:
        return [col for table in self.tables for col in table.columns]

    def neighbors(self, table_name: str) -> list[str]:
        table_name = table_name.lower()
        neighbors = set()
        for fk in self.foreign_keys:
            if fk.from_column.startswith(table_name + "."):
                neighbors.add(fk.to_column.split(".")[0])
            elif fk.to_column.startswith(table_name + "."):
                neighbors.add(fk.from_column.split(".")[0])
        return sorted(neighbors)

    def shortest_path(self, start_table: str, end_table: str) -> list[str]:
        """Finds the shortest path of tables between start_table and end_table using BFS."""
        start_table = start_table.lower()
        end_table = end_table.lower()
        
        if start_table == end_table:
            return [start_table]
            
        if not self.has_table(start_table) or not self.has_table(end_table):
            return []

        queue = collections.deque([[start_table]])
        visited = {start_table}

        while queue:
            path = queue.popleft()
            current_table = path[-1]

            for neighbor in self.neighbors(current_table):
                if neighbor == end_table:
                    return path + [neighbor]
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(path + [neighbor])
                    
        return []

    def __repr__(self) -> str:
        return (
            f"SchemaGraph(db_id={self.db_id}, "
            f"tables={self.table_names()}, "
            f"foreign_keys={len(self.foreign_keys)})"
        )