"""
Converts natural language question into SQL by model inference.
Returns SQLPrediction object to runner.
"""

from __future__ import annotations
from dataclasses import dataclass

import torch

from src.inference.decoding import DecodingStrategy, BeamSearchDecoding
from src.inference.validator import SQLValidator, ValidationResult
from src.preprocessing.prompt_builder import PromptBuilder
from src.preprocessing.tokenization import TokenizerWrapper
from src.schema.graph import SchemaGraph
from src.schema.linker import EmbeddingSchemaLinker, GraphAwareSchemaLinker

@dataclass
class SQLPrediction:
    sql: str
    is_valid: bool
    validation_error: str | None
    beam_candidates: list[str]

class InferencePipeline:
    def __init__(
        self,
        model,
        tokenizer_wrapper: TokenizerWrapper,
        schema_store: dict[str, SchemaGraph],
        linker: EmbeddingSchemaLinker | None = None,
        decoding_strategy: DecodingStrategy | None = None,
        prompt_builder: PromptBuilder | None = None,
        validator: SQLValidator | None = None,
        use_schema_linking: bool = False,
    ):
        self.model = model
        self.tokenizer_wrapper = tokenizer_wrapper
        self.decoding_strategy = decoding_strategy or BeamSearchDecoding()
        self.prompt_builder = prompt_builder or PromptBuilder()
        self.validator = validator or SQLValidator()
        self.linker = linker or GraphAwareSchemaLinker()
        self.use_schema_linking = use_schema_linking
        self.schema_store = schema_store

    def predict(self, question: str, db_id: str) -> SQLPrediction:
        graph = self.schema_store[db_id]

        relevant_tables = None
        if self.use_schema_linking:
            relevant_tables = self.linker.relevant_tables(question, graph)

        prompt = self.prompt_builder.build(question, graph, relevant_tables)

        inputs = self.tokenizer_wrapper.encode_pair(prompt)
        # print(f"Input IDs: {inputs['input_ids']}")

        input_ids = torch.tensor([inputs["input_ids"]])
        attention_mask = torch.tensor([inputs["attention_mask"]])

        candidates = self.decoding_strategy.decode(
            self.model, self.tokenizer_wrapper, input_ids, attention_mask
        )
        top_sql = candidates[0]

        validation: ValidationResult = self.validator.validate(top_sql, graph)

        return SQLPrediction(
            sql=top_sql,
            is_valid=validation.is_valid,
            validation_error=validation.error,
            beam_candidates=candidates,
        )