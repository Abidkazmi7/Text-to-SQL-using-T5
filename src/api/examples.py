"""Load the curated Spider dev evaluation questions for the website."""

from csv import DictReader
from pathlib import Path


def load_evaluation_questions(path: Path) -> dict[str, dict[str, list[str]]]:
    questions = {}
    with path.open(encoding="utf-8", newline="") as file:
        for row in DictReader(file):
            groups = questions.setdefault(row["db_id"], {"correct": [], "wrong": []})
            groups[row["category"].lower()].append(row["question"])
    return questions
