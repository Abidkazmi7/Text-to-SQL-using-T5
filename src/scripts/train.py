
"""
Entry point for Text-to-SQL model training.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from transformers.trainer_utils import get_last_checkpoint

from src.config.schema import load_run_config
from src.data.spider_dataset import SpiderDatasetLoader
from src.schema.parser import SchemaParser
from src.training.trainer import TrainingPipeline


def main():

    project_root = Path(__file__).resolve().parents[2]

    # --------------------------------------------------
    # 1. Parse command-line arguments
    # --------------------------------------------------

    parser = argparse.ArgumentParser(
        description="Train the Text-to-SQL model."
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from the latest checkpoint.",
    )

    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help="Resume from a specific checkpoint directory.",
    )

    args = parser.parse_args()

    # --------------------------------------------------
    # 2. Load configuration
    # --------------------------------------------------

    config = load_run_config(
        str(project_root / "configs/model/t5_small.yaml"),
        str(project_root / "configs/training/base.yaml"),
        str(project_root / "configs/data/spider.yaml"),
    )

    # Resolve relative dataset path from project root.
    data_root = Path(config.data.root_dir)

    if not data_root.is_absolute():
        config.data.root_dir = str(project_root / data_root)

    # Resolve output directory from project root.
    output_dir = Path(config.training.output_dir)

    if not output_dir.is_absolute():
        config.training.output_dir = str(project_root / output_dir)

    print("Configuration loaded.")

    # --------------------------------------------------
    # 3. Load Spider examples
    # --------------------------------------------------

    loader = SpiderDatasetLoader(config.data.root_dir)

    train_examples = loader.load("train")
    eval_examples = loader.load("dev")

    if config.data.train_limit is not None:
        train_examples = train_examples[:config.data.train_limit]

    if config.data.eval_limit is not None:
        eval_examples = eval_examples[:config.data.eval_limit]

    print(f"Training examples: {len(train_examples)}")
    print(f"Evaluation examples: {len(eval_examples)}")

    # --------------------------------------------------
    # 4. Parse database schemas
    # --------------------------------------------------

    schema_parser = SchemaParser()
    tables_by_db = loader._load_tables_json()

    schema_lookup = {
        db_id: schema_parser.parse(raw_schema)
        for db_id, raw_schema in tables_by_db.items()
    }

    print(f"Schemas parsed: {len(schema_lookup)}")

    # --------------------------------------------------
    # 5. Determine whether to resume training
    # --------------------------------------------------

    resume_checkpoint = None

    if args.resume_from_checkpoint:
        resume_checkpoint = args.resume_from_checkpoint

    elif args.resume:
        resume_checkpoint = get_last_checkpoint(
            config.training.output_dir
        )

        if resume_checkpoint is None:
            raise ValueError(
                "No checkpoint found to resume from."
            )

    if resume_checkpoint:
        print(f"Resuming from: {resume_checkpoint}")
    else:
        print("Starting a fresh training run.")

    # --------------------------------------------------
    # 6. Initialize and execute training pipeline
    # --------------------------------------------------

    pipeline = TrainingPipeline(config)

    result = pipeline.run(
        train_examples=train_examples,
        eval_examples=eval_examples,
        schema_lookup=schema_lookup,
        resume_from_checkpoint=resume_checkpoint,
    )

    print("\nTraining completed successfully!")
    print("Final checkpoint:", result.checkpoint_path)


if __name__ == "__main__":
    main()