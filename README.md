# Schema-Aware Text-to-SQL Pipeline

A schema-aware Text-to-SQL pipeline built with T5. The React website sends a question and a database ID to FastAPI, which generates a SQLite query and returns the SQL and its rows.

## Run the website locally

From the repository root, create and activate a Python virtual environment, then install the backend dependencies.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirments.txt
python -m uvicorn src.api.main:app
```

The API expects Spider's `tables.json` and `database/<db_id>/<db_id>.sqlite` files under `data/spider_data` and the trained checkpoint under `checkpoints/run/final`. Set `SPIDER_ROOT` or `T5_CHECKPOINT` before starting the API if your files are elsewhere. The schema linker downloads its embedding model on first use if it is missing from the local cache.

In a second terminal, run the React frontend with Node.js 22.12 or later.

```bash
npm --prefix frontend ci
npm --prefix frontend run dev
```

Open the URL printed by Vite. The database picker lists the available Spider dev evaluation databases in `dev_eval_questions.csv`. Type a question or choose an example, then press Enter or click **Run query**. The sidebar shows examples the model answered correctly in the evaluation first, followed by the ones it got wrong. The generated SQL appears above the results table. SQLite runs in read-only mode, with a time limit and up to 100 displayed rows per query.

To serve the built frontend and API on one port, run `npm --prefix frontend run build` before starting Uvicorn, then open http://127.0.0.1:8000.
