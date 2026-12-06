"""
Implements the Spider specific loader. It defines SpiderDatasetLoader which:
    - Reads Spider's JSON files (train_spider.json, dev.json).
    - Reads tables.json and organizes schemas by db_id.
    - Locates the corresponding SQLite database (db_path).
    - Converts each raw Spider record into an Example object defined in loaders.py.
"""

from __future__ import annotations

import json
from pathlib import Path

from src.data.loaders import Example

class SpiderDatasetLoader:
    """
    Loads the Spider dataset and returns a uniform list
    of Example objects.
    """

    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self._tables_by_db: dict[str, dict] | None = None

    def _load_tables_json(self) -> dict[str, dict]:
        """
        Loads tables.json and indexes schemas using db_id.
        """
        if self._tables_by_db is None:
            with open(self.data_dir / "tables.json", "r") as f:
                tables_data = json.load(f)

            self._tables_by_db = {
                table["db_id"]: table
                for table in tables_data
            }

        return self._tables_by_db

    def raw_schema_for(self, db_id: str) -> dict:
        """
        Returns raw schema information for a database.
        """
        tables_by_db = self._load_tables_json()
        return tables_by_db[db_id]

    def load(self, split: str) -> list[Example]:
        """
        Loads a Spider split into Example objects.
        """
        split_file = {
            "train": "train_spider.json",
            "dev": "dev.json",
        }.get(split, f"{split}.json")

        with open(self.data_dir / split_file, "r") as f:
            data = json.load(f)

        examples = []

        for ex in data:
            db_id = ex["db_id"]

            db_path = (
                self.data_dir
                / "database"
                / db_id
                / f"{db_id}.sqlite"
            )

            example = Example(
                question=ex["question"],
                gold_sql=ex.get("query"),
                db_id=db_id,
                db_path=db_path,
            )

            examples.append(example)

        return examples