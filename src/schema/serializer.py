"""
Receives a SchemaGraph object:
    SchemaGraph(
        db_id="xy",
        tables=[...],
        foreign_keys=[...]
    )
and converts tables into CREATE TABLE statements. It also only 
includes a foreign key if both tables involved in that relationship
are included in the serialized schema.
"""

from __future__ import annotations
from src.schema.graph import SchemaGraph

class SchemaSerializer:
    def serialize(self, schema_graph: SchemaGraph, relevant_tables: list[str] | None = None) -> str:
        """
        Serialize a SchemaGraph into a string representation using CREATE TABLE syntax.
        """
        tables = schema_graph.tables
        if relevant_tables is not None:
            wanted = set(t.lower() for t in relevant_tables)
            tables = [t for t in tables if t.name in wanted]

        schema_strs = []
        for table in tables:
            cols = [f"{col.name} {col.dtype}" for col in table.columns]
            schema_strs.append(f"CREATE TABLE {table.name} ({', '.join(cols)})")

        schema_str = "; ".join(schema_strs)

        if schema_graph.foreign_keys:
            included_tables = {t.name for t in tables}
            fk_strs = []
            for fk in schema_graph.foreign_keys:
                from_tbl, from_col = fk.from_column.split(".")
                to_tbl, to_col = fk.to_column.split(".")
                if from_tbl in included_tables and to_tbl in included_tables:
                    fk_strs.append(f"FOREIGN KEY ({from_col}) REFERENCES {to_tbl}({to_col})")
            if fk_strs:
                schema_str += "; " + " | ".join(fk_strs)

        return schema_str