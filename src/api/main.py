"""Serve the Text-to-SQL website and its SQLite results."""

from contextlib import asynccontextmanager
import logging
from math import isfinite
from os import environ
from pathlib import Path
from threading import Lock
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, StringConstraints

from src.api.examples import load_evaluation_questions
from src.config.schema import ModelConfig
from src.data.spider_dataset import SpiderDatasetLoader
from src.inference.pipeline import InferencePipeline
from src.models.factory import ModelFactory
from src.schema.parser import SchemaParser
from src.sql.executor import SQLExecutor

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIST = ROOT / "frontend" / "dist"


class QueryRequest(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]
    db_id: Annotated[str, StringConstraints(min_length=1, max_length=100)]


class QueryResponse(BaseModel):
    sql: str
    columns: tuple[str, ...]
    rows: list[list[str | int | float | None]]
    truncated: bool


def json_cell(value: str | int | float | bytes | None) -> str | int | float | None:
    if isinstance(value, bytes):
        return "0x" + value.hex()
    if isinstance(value, int) and abs(value) > 2**53 - 1:
        return str(value)
    if isinstance(value, float) and not isfinite(value):
        return str(value)
    return value


@asynccontextmanager
async def lifespan(app: FastAPI):
    data_dir = Path(environ.get("SPIDER_ROOT", ROOT / "data" / "spider_data"))
    checkpoint = Path(environ.get("T5_CHECKPOINT", ROOT / "checkpoints" / "run" / "final"))
    if not (data_dir / "tables.json").is_file():
        raise RuntimeError(f"Spider tables.json is missing under {data_dir}. Set SPIDER_ROOT.")
    if not (checkpoint / "config.json").is_file():
        raise RuntimeError(f"T5 checkpoint is missing under {checkpoint}. Set T5_CHECKPOINT.")

    loader = SpiderDatasetLoader(data_dir)
    parser = SchemaParser()
    examples = load_evaluation_questions(ROOT / "dev_eval_questions.csv")
    databases = {}
    schemas = {}
    for db_id in sorted(examples):
        path = data_dir / "database" / db_id / f"{db_id}.sqlite"
        if not path.is_file():
            continue
        try:
            schema = loader.raw_schema_for(db_id)
        except KeyError:
            continue
        schemas[db_id] = parser.parse(schema)
        databases[db_id] = path
    if not databases:
        raise RuntimeError(f"No evaluation SQLite databases with matching schemas under {data_dir}.")

    model, tokenizer = ModelFactory.from_config(ModelConfig(checkpoint=str(checkpoint)))
    model.eval()
    app.state.pipeline = InferencePipeline(model, tokenizer, schemas, use_schema_linking=True)
    app.state.databases = databases
    app.state.examples = {db_id: examples[db_id] for db_id in databases}
    app.state.executor = SQLExecutor()
    app.state.inference_lock = Lock()
    yield


app = FastAPI(title="Text to SQL", lifespan=lifespan)


@app.get("/api/databases")
def list_databases(request: Request) -> list[str]:
    return list(request.app.state.databases)


@app.get("/api/databases/{db_id}/examples")
def database_examples(
    db_id: str, request: Request, grouped: bool = False
) -> list[str] | dict[str, list[str]]:
    examples = request.app.state.examples.get(db_id)
    if examples is None:
        raise HTTPException(404, "Select a database from the available list.")
    if grouped:
        return examples
    return examples["correct"] + examples["wrong"]


@app.post("/api/query", response_model=QueryResponse)
def run_query(body: QueryRequest, request: Request) -> QueryResponse:
    state = request.app.state
    path = state.databases.get(body.db_id)
    if path is None:
        raise HTTPException(404, "Select a database from the available list.")
    if not path.is_file():
        raise HTTPException(503, "The selected database is unavailable.")

    try:
        # The pipeline shares a model and a lazily populated schema embedding index.
        with state.inference_lock:
            prediction = state.pipeline.predict(body.question, body.db_id)
    except Exception:
        logger.exception("SQL generation failed for database %s", body.db_id)
        raise HTTPException(503, "SQL generation is unavailable. Try again in a moment.") from None

    # SQLite checks the statement against the actual schema and applies the read-only policy.
    result = state.executor.execute_read_only(path, prediction.sql)
    if not result.success:
        logger.warning("Query failed for database %s: %s", body.db_id, result.error)
        message = "The generated SQL could not run. Try rephrasing your question."
        if result.error == "Query timed out.":
            message = "The query took too long. Try narrowing your question."
        raise HTTPException(422, {"message": message, "sql": prediction.sql})

    return QueryResponse(
        sql=prediction.sql,
        columns=result.columns,
        rows=[[json_cell(value) for value in row] for row in result.rows or []],
        truncated=result.truncated,
    )


if (FRONTEND_DIST / "index.html").is_file():
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
