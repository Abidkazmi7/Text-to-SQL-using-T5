"""
Reads and interprets database's schema format. It creates:
    - Table objects
    - Column objects
    - Converts numerical foreign keys into text representations for easier lookup
    and then creates ForeignKey objects
"""

from src.schema.graph import Column, ForeignKey, SchemaGraph, Table

class SchemaParseError(ValueError):
    pass

class SchemaParser:
    """
    Parse Spider's tables.json format

    Spider's format (per db_id):
        table_names / table_names_original: list[str]
        column_names / column_names_original: list[[table_idx, col_name]]
        column_types: list[str]
        foreign_keys: list[[from_col_idx, to_col_idx]]
    """

    def parse(self, tables_json_entry: dict) -> SchemaGraph:
        try:
            db_id = tables_json_entry["db_id"]
            table_names = tables_json_entry["table_names"]
            table_names_original = tables_json_entry["table_names_original"]
            column_names = tables_json_entry["column_names"]
            column_names_original = tables_json_entry["column_names_original"]
            column_types = tables_json_entry["column_types"]
            foreign_keys = tables_json_entry.get("foreign_keys", [])
        except KeyError as e:
            raise SchemaParseError(f"Missing key in tables.json entry: {e}")

        tables = [
            Table(
                name=name.lower(),
                original_name=original_name,
            )
            for name, original_name in zip(table_names, table_names_original)
        ]

        for col_idx, (
            (table_idx, col_name),
            (_, col_original_name),
            col_type,
        ) in enumerate(zip(column_names, column_names_original, column_types)):
            if table_idx == -1:
                continue

            if table_idx >= len(tables):
                raise SchemaParseError(
                    f"Column {col_name} references non-existent table index {table_idx}"
                )

            tables[table_idx].columns.append(
                Column(
                    name=col_name.lower(),
                    original_name=col_original_name,
                    dtype=col_type,
                    table=tables[table_idx].name,
                )
            )

        def col_ref(col_idx: int) -> str:
            table_idx, col_name = column_names[col_idx]
            if table_idx == -1:
                raise SchemaParseError(
                    f"Foreign key references non-existent column index {col_idx}"
                )
            return f"{tables[table_idx].name}.{col_name.lower()}"

        foreign_keys = [
            ForeignKey(from_column=col_ref(from_idx), to_column=col_ref(to_idx))
            for from_idx, to_idx in foreign_keys
        ]

        return SchemaGraph(
            db_id=db_id, 
            tables=tables, 
            foreign_keys=foreign_keys
        )