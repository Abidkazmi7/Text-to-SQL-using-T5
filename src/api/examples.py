"""Build website example questions from schema metadata."""

from src.schema.graph import SchemaGraph


def example_questions(schema: SchemaGraph) -> list[str]:
    tables = [table for table in schema.tables if table.columns and not table.name.startswith("sqlite_")]
    if not tables:
        return []

    # Prefer a table named in the database ID, then one with readable text fields.
    db_name = f"_{schema.db_id.lower()}_"
    table = max(
        tables,
        key=lambda table: (
            f"_{table.name.replace(' ', '_')}_" in db_name,
            any(column.dtype == "text" for column in table.columns),
        ),
    )
    columns = sorted(table.columns, key=lambda column: column.dtype != "text")
    names = [column.original_name for column in columns[:2]]
    label = table.original_name
    return [
        f"How many records are stored in the {label} table?",
        f"What are the {' and '.join(names)} values for up to five rows from the {label} table?",
        f"Which distinct {names[-1]} values appear in the {label} table?",
    ]
