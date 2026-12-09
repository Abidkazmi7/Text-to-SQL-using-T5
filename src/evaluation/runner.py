"""
This component connects inference, normalization & SQL execution against database.
"""

from __future__ import annotations

import time

from tqdm import tqdm

from src.data.loaders import Example
from src.evaluation.records import EvaluationRecord
from src.inference.pipeline import InferencePipeline
from src.sql.executor import SQLExecutor
from src.sql.normalizer import SQLNormalizer
from src.utils.logging import get_logger

logger = get_logger(__name__)

class EvaluationRunner:
    def __init__(
        self,
        inference_pipeline: InferencePipeline,
        executor: SQLExecutor | None = None,
        normalizer: SQLNormalizer | None = None,
    ):
        self.inference_pipeline = inference_pipeline
        self.executor = executor
        self.normalizer = normalizer or SQLNormalizer()

    def _score_one(
        self,
        example: Example,
        predicted_sql: str,
        is_valid: bool,
        elapsed_ms: float,
    ) -> EvaluationRecord:

        gold_sql = example.gold_sql

        exact_match = (
            self.normalizer.normalize(gold_sql)
            == self.normalizer.normalize(predicted_sql)
        )

        execution_match = None

        if self.executor and example.db_path:
            gold_result = self.executor.execute(
                example.db_path, gold_sql
            )
            predicted_result = self.executor.execute(
                example.db_path, predicted_sql
            )

            execution_match = self.executor.results_match(
                gold_result, predicted_result
            )

        return EvaluationRecord(
            question=example.question,
            db_id=example.db_id,
            gold_sql=gold_sql,
            predicted_sql=predicted_sql,
            exact_match=exact_match,
            valid_sql=is_valid,
            execution_match=execution_match,
            inference_time_ms=elapsed_ms,
        )

    def run(self, examples: list[Example]) -> list[EvaluationRecord]:
        logger.info("Starting evaluation on %d examples", len(examples))

        records: list[EvaluationRecord] = []

        for example in tqdm(
            examples, desc="Evaluating", unit="example"
        ):
            start_time = time.time()

            prediction = self.inference_pipeline.predict(
                example.question, example.db_id
            )

            elapsed_ms = (time.time() - start_time) * 1000

            record = self._score_one(
                example,
                predicted_sql=prediction.sql,
                is_valid=prediction.is_valid,
                elapsed_ms=elapsed_ms,
            )

            records.append(record)

        return records