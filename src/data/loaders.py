"""
Defines the data structure of a single training example.
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Protocol

@dataclass(frozen=True)
class Example:
    question: str
    gold_sql: str
    db_id: str
    db_path: str = ""


class DatasetLoader(Protocol):
    """Every dataset adapter (Spider, ...) implements this contract."""

    def load(self, split: str) -> list[Example]:
        """Returns a uniform list of Example objects for the given split. Dataset-specific quirks are resolved
        here so nothing downstream needs to know which dataset it came from.
        """
        ...