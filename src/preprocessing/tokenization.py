from __future__ import annotations
from transformers import AutoTokenizer

class TokenizerWrapper:
    def __init__(
        self,
        checkpoint: str,
        max_input_length: int = 512,
        max_target_length: int = 128,
    ):
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint)

        self.max_input_length = max_input_length
        self.max_target_length = max_target_length

    def tokenize(self, text: str) -> list[str]:
        return self.tokenizer.tokenize(text)

    def encode_pair(
        self,
        input_text: str,
        target_text: str | None = None,
    ) -> dict:

        model_inputs = self.tokenizer(
            input_text,
            max_length=self.max_input_length,
            truncation=True,
        )

        if target_text is not None:
            labels = self.tokenizer(
                text_target=target_text,
                max_length=self.max_target_length,
                truncation=True,
            )

            model_inputs["labels"] = labels["input_ids"]

        return model_inputs

    def encode_batch(
        self,
        input_texts: list[str],
        target_texts: list[str] | None = None,
    ) -> dict:

        model_inputs = self.tokenizer(
            input_texts,
            max_length=self.max_input_length,
            truncation=True,
        )

        if target_texts is not None:
            labels = self.tokenizer(
                text_target=target_texts,
                max_length=self.max_target_length,
                truncation=True,
            )

            model_inputs["labels"] = labels["input_ids"]

        return model_inputs

    def decode(self, token_ids) -> str:
        return self.tokenizer.decode(
            token_ids,
            skip_special_tokens=True,
        )

    def batch_decode(
        self,
        token_ids,
        skip_special_tokens: bool = True,
    ) -> list[str]:

        return self.tokenizer.batch_decode(
            token_ids,
            skip_special_tokens=skip_special_tokens,
        )