"""
Load pre-trained sequence to sequence model and initialize tokenizer.
"""

from __future__ import annotations
from src.config.schema import ModelConfig
from src.preprocessing.tokenization import TokenizerWrapper
from transformers import AutoModelForSeq2SeqLM

class ModelFactory:
    @staticmethod
    def from_config(config: ModelConfig):
        model = AutoModelForSeq2SeqLM.from_pretrained(
            config.checkpoint
        )

        tokenizer = TokenizerWrapper(
            checkpoint=config.checkpoint,
            max_input_length=config.max_input_length,
            max_target_length=config.max_target_length,
        )

        return model, tokenizer