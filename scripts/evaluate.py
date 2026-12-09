import argparse

from src.config.schema import ModelConfig
from src.data.spider_dataset import SpiderDatasetLoader
from src.evaluation.report import format_summary, summarize, write_csv
from src.evaluation.runner import EvaluationRunner
from src.inference.pipeline import InferencePipeline
from src.models.factory import ModelFactory
from src.schema.parser import SchemaParser
from src.sql.executor import SQLExecutor
from src.utils.logging import get_logger

logger = get_logger(__name__)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_dir", required=True)
    parser.add_argument("--checkpoint", default="checkpoints/run/final")
    parser.add_argument("--split", default="dev")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out_csv", default="results/dev_eval.csv")
    parser.add_argument("--out_predictions", default="predictions.txt")
    args = parser.parse_args()

    logger.info("Loading checkpoint: %s", args.checkpoint)
    model, tok = ModelFactory.from_config(ModelConfig(checkpoint=args.checkpoint))

    loader = SpiderDatasetLoader(args.root_dir)
    examples = loader.load(args.split)
    if args.limit:
        examples = examples[: args.limit]
    logger.info("Loaded %d examples from split=%s", len(examples), args.split)

    schema_parser = SchemaParser()
    tables_by_db = loader._load_tables_json()
    schema_lookup = {
        db_id: schema_parser.parse(raw) for db_id, raw in tables_by_db.items()
    }

    pipeline = InferencePipeline(
        model, tok, schema_store=schema_lookup, use_schema_linking=True
    )
    runner = EvaluationRunner(pipeline, executor=SQLExecutor())
    records = runner.run(examples)

    write_csv(records, args.out_csv)
    logger.info("Wrote %d records to %s", len(records), args.out_csv)

    with open(args.out_predictions, "w") as f:
        for record in records:
            f.write(record.predicted_sql + "\n")
    logger.info("Wrote predicted queries to %s", args.out_predictions)

    summary = summarize(records)
    print(format_summary(summary))


if __name__ == "__main__":
    main()