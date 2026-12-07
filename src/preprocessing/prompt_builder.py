"""
Build the prompt using schema and user question to send to model.
"""

from __future__ import annotations
from src.schema.graph import SchemaGraph
from src.schema.serializer import SchemaSerializer

class PromptBuilder:
    def __init__(self, serializer: SchemaSerializer | None = None):
        self.serializer = serializer or SchemaSerializer()

    def build(self, question: str, graph: SchemaGraph, relevant_tables: list[str] | None = None) -> str:
        schema_str = self.serializer.serialize(graph, relevant_tables=relevant_tables)
        return f"Given the following database schema, generate a valid SQLite query to answer the question.\nSchema: {schema_str}\nQuestion: {question}\nSQL:"