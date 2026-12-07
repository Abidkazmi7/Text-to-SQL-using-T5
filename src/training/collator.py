
"""
Build the data collator for sequence-to-sequence training. that dynamically pads input and target 
sequences. It takes the pre-trained model and tokenizer as argument.
"""

from __future__ import annotations
from transformers import DataCollatorForSeq2Seq
from src.preprocessing.tokenization import TokenizerWrapper

def build_collator(model, tokenizer_wrapper: TokenizerWrapper):
    return DataCollatorForSeq2Seq(
        tokenizer=tokenizer_wrapper.tokenizer,
        model=model,
    )
