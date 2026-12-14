"""
Training pipeline for the Text-to-SQL model.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from inspect import signature

from datasets import Dataset
from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments, EarlyStoppingCallback

from src.config.schema import RunConfig
from src.data.loaders import Example
from src.models.factory import ModelFactory
from src.preprocessing.prompt_builder import PromptBuilder
from src.schema.graph import SchemaGraph
from src.training.collator import build_collator

@dataclass
class TrainingPipelineResult:
    checkpoint_path: str
    train_examples: int
    eval_examples: int

class TrainingPipeline:
    def __init__(
        self,
        config: RunConfig,
        prompt_builder: PromptBuilder | None = None,
    ):
        self.config = config
        self.prompt_builder = prompt_builder or PromptBuilder()

    def _build_pairs(
        self,
        examples: list[Example],
        schema_lookup: dict[str, SchemaGraph],
    ) -> tuple[list[str], list[str]]:
        """
        Convert Spider examples into input prompts and target SQL queries.
        Uses the complete schema for every example.
        """

        inputs = []
        targets = []

        for example in examples:
            schema_graph = schema_lookup.get(example.db_id)

            if schema_graph is None:
                raise ValueError(
                    f"Schema not found for database: {example.db_id}"
                )

            if not example.gold_sql:
                raise ValueError(
                    f"Missing gold SQL for database: {example.db_id}"
                )

            # No relevant_tables argument:
            # serialize the complete database schema.
            prompt = self.prompt_builder.build(
                example.question,
                schema_graph,
            )

            inputs.append(prompt)
            targets.append(example.gold_sql)

        return inputs, targets

    def _build_dataset(
        self,
        inputs: list[str],
        targets: list[str],
        tokenizer,
    ) -> Dataset:
        """
        Tokenize prompts and SQL targets and create a Hugging Face Dataset.
        """

        tokenized_data = tokenizer.encode_batch(
            input_texts=inputs,
            target_texts=targets,
        )

        return Dataset.from_dict(tokenized_data)

    def run(
        self,
        train_examples: list[Example],
        eval_examples: list[Example],
        schema_lookup: dict[str, SchemaGraph],
        resume_from_checkpoint: str | None = None,
    ) -> TrainingPipelineResult:

        if not train_examples:
            raise ValueError("Training dataset is empty.")

        if not eval_examples:
            raise ValueError("Evaluation dataset is empty.")

        # 1. Load model and tokenizer.
        model, tokenizer = ModelFactory.from_config(self.config.model)

        # 2. Build prompts and SQL targets.
        train_inputs, train_targets = self._build_pairs(
            train_examples,
            schema_lookup,
        )

        eval_inputs, eval_targets = self._build_pairs(
            eval_examples,
            schema_lookup,
        )

        # 3. Tokenize and create Hugging Face datasets.
        train_dataset = self._build_dataset(
            train_inputs,
            train_targets,
            tokenizer,
        )

        eval_dataset = self._build_dataset(
            eval_inputs,
            eval_targets,
            tokenizer,
        )

        # 4. Create data collator.
        collator = build_collator(model, tokenizer)

        # 5. Configure training arguments.
        training_args_params = {
            "output_dir": self.config.training.output_dir,
            "learning_rate": self.config.training.learning_rate,
            "per_device_train_batch_size": self.config.training.batch_size,
            "per_device_eval_batch_size": self.config.training.batch_size,
            "num_train_epochs": self.config.training.num_epochs,

            # Save resumable checkpoints periodically.
            "save_strategy": "epoch",
            "save_total_limit": 2,

            "load_best_model_at_end": True,
            "metric_for_best_model": "eval_loss",
            "greater_is_better": False,
            
            # Training logs.
            "logging_strategy": "steps",
            "logging_steps": 50,
            "logging_first_step": True,
    
            "report_to": "tensorboard",
        }

        # Support both newer and older Transformers versions.
        args_parameters = signature(Seq2SeqTrainingArguments).parameters

        if "eval_strategy" in args_parameters:
            training_args_params["eval_strategy"] = "epoch"
        else:
            training_args_params["evaluation_strategy"] = "epoch"

        training_args = Seq2SeqTrainingArguments(
            **training_args_params
        )

        # 6. Initialize the Trainer.
        trainer_params = {
            "model": model,
            "args": training_args,
            "train_dataset": train_dataset,
            "eval_dataset": eval_dataset,
            "data_collator": collator,
            "callbacks": [
                EarlyStoppingCallback(
                    early_stopping_patience=(
                        self.config.training.early_stopping_patience
                    ),
                    early_stopping_threshold=(
                        self.config.training.early_stopping_threshold
                    ),
                )
            ],
        }

        # processing_class is used by newer Transformers versions.
        trainer_signature = signature(Seq2SeqTrainer.__init__).parameters

        if "processing_class" in trainer_signature:
            trainer_params["processing_class"] = tokenizer.tokenizer
        else:
            trainer_params["tokenizer"] = tokenizer.tokenizer

        trainer = Seq2SeqTrainer(**trainer_params)

        print(f"\nTraining device: {trainer.args.device}")

        # 7. Fine-tune the model.
        trainer.train(
            resume_from_checkpoint=resume_from_checkpoint
        )

        # 8. Save the final model and tokenizer.
        final_path = Path(self.config.training.output_dir) / "final"
        final_path.mkdir(parents=True, exist_ok=True)

        trainer.save_model(str(final_path))
        tokenizer.tokenizer.save_pretrained(str(final_path))

        return TrainingPipelineResult(
            checkpoint_path=str(final_path),
            train_examples=len(train_examples),
            eval_examples=len(eval_examples),
        )