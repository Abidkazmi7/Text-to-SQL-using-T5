#!/usr/bin/env python

"""python scripts/infer.py --question \"...\" --db_id \"...\" --root_dir data/raw/spider"""

import argparse

from src.config.schema import ModelConfig

from src.data.spider_dataset import SpiderDatasetLoader

from src.inference.pipeline import InferencePipeline

from src.models.factory import ModelFactory

from src.schema.parser import SchemaParser

from src.schema.graph import SchemaGraph

def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--question", required=True)

    parser.add_argument("--db_id", required=True)

    parser.add_argument(

        "--root_dir", required=True, help="Spider root dir (for schema lookup)"

    )

    parser.add_argument("--checkpoint", default="checkpoints/run/final")

    args = parser.parse_args()

    model, tok = ModelFactory.from_config(ModelConfig(checkpoint=args.checkpoint))

    loader = SpiderDatasetLoader(args.root_dir)

    graph = SchemaParser().parse(loader.raw_schema_for(args.db_id))

    pipeline = InferencePipeline(

        model, tok, schema_store={args.db_id: graph}, use_schema_linking=True

    )

    prediction = pipeline.predict(args.question, args.db_id)

    print("SQL:", prediction.sql)

    print("Valid:", prediction.is_valid, prediction.validation_error or "")

if __name__ == "__main__":

    main()
