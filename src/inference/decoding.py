"""
Defines how the model generates SQL predictions:
    1. Beam Search Decoding (explores multiple candidate sequences
    and returns the best one).
    
    2. Execution Guided Decoding (explores multiple candidate sequences,
    executes each one against the database and returns the first one that
    executes successfully).
"""

from __future__ import annotations
from typing import Protocol

class DecodingStrategy(Protocol):
    def decode(
        self, model, tokenizer_wrapper, input_ids, attention_mask, **kwargs
    ) -> list[str]: ...

class BeamSearchDecoding:
    def __init__(
        self,
        num_beams: int = 4,
        max_new_tokens: int = 128,
        num_return_sequences: int = 1,
    ):
        self.num_beams = num_beams
        self.max_new_tokens = max_new_tokens
        self.num_return_sequences = num_return_sequences

    def decode(
        self, model, tokenizer_wrapper, input_ids, attention_mask, **kwargs
    ) -> list[str]:
        outputs = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            num_beams=self.num_beams,
            max_new_tokens=self.max_new_tokens,
            num_return_sequences=self.num_return_sequences,
            **kwargs,
            early_stopping=True,
        )
        return tokenizer_wrapper.batch_decode(outputs, skip_special_tokens=True)

class ExecutionGuidedDecoding:
    """Generates several beam candidates, executes each against the real
    database, and returns the first one that doesn't error."""

    def __init__(self, num_candidates: int = 5, max_new_tokens: int = 128):
        self.num_candidates = num_candidates
        self.max_new_tokens = max_new_tokens

    def decode(
        self, model, tokenizer_wrapper, input_ids, attention_mask, db_path, executor
    ):
        beam = BeamSearchDecoding(
            num_beams=self.num_candidates,
            num_return_sequences=self.num_candidates,
            max_new_tokens=self.max_new_tokens,
        )
        candidates = beam.decode(model, tokenizer_wrapper, input_ids, attention_mask)
        for sql in candidates:
            result = executor.execute(db_path, sql)
            if result.success:
                return sql
        return candidates[0]  # nothing executed cleanly; fall back to top beam