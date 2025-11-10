# Cognee local sandbox

This folder contains a minimal setup for running [Cognee](https://docs.cognee.ai/) locally so you can point it at your own documents.

## 1. Prerequisites

- Python 3.9–3.12 (Apple Command Line Tools Python 3.9.6 is already installed here).
- macOS 15 currently ships an OpenBLAS build that crashes with `numpy==1.26.4`. We fix that below by upgrading `numpy`/`pandas` after installing Cognee.
- An API key for your LLM provider (OpenAI works out of the box).

## 2. Environment setup

```bash
python3 -m venv .venv
source .venv/bin/activate

# Install Cognee and all of its extras (pulls FastAPI server, LanceDB, etc.).
pip install "cognee==0.1.20"

# Work around the macOS 15 SIGFPE bug in numpy 1.26.4 by overriding numpy/pandas.
pip install --upgrade "numpy==2.0.2" "pandas==2.3.3"

# Restore the numpy.NaN alias expected by LanceDB when running on numpy>=2.
cp sitecustomize.py .venv/lib/python3.9/site-packages/sitecustomize.py

# Optional quality-of-life helpers.
mkdir -p .cache/matplotlib .cache/fontconfig
```

The last step keeps Matplotlib and fontconfig from trying to write to `$HOME`, which is read-only inside this environment.

## 3. Configure secrets

```bash
cp .env.example .env
# edit .env to add your OpenAI key (or change the provider/models)
```

Key variables:

- `LLM_API_KEY` – OpenAI (or other provider) key used for both LLM and embeddings.
- Hydra AI and other OpenAI-compatible providers work the same way: paste the Hydra key into `LLM_API_KEY`. If they require a custom endpoint, set `LLM_PROVIDER=openai`, keep the default models, and add `LLM_ENDPOINT=https://api.hydra.ai/v1` (replace with their actual base URL).
- `DATA_ROOT_DIRECTORY` – where Cognee stores any uploaded files. The default keeps everything inside this repo so it is easy to inspect/clean.
- `XDG_CACHE_HOME` / `MPLCONFIGDIR` – make dependency caches writable.
- `ARROW_USER_SIMD_LEVEL=none` – silences Apache Arrow CPU feature warnings that happen inside the sandbox.
- `TELEMETRY_DISABLED=1` – keeps Cognee from trying to call `https://test.prometh.ai`, which is blocked here anyway.

## 4. Run Cognee on your data

Use the helper script to ingest, cognify, and search:

```bash
source .venv/bin/activate
python run_cognee.py \
  --source ./data/contracts \
  --dataset-name deals_2024 \
  --query "What are the renewal clauses?" \
  --reset
```

What happens:

1. `--reset` wipes previous datasets (via `cognee.prune.prune_data()` and `prune_system(metadata=True)`).
2. `--source` can be a single file or a directory. If it is a directory, Cognee automatically creates nested dataset names for subfolders (`parent.child`).
   - The helper script converts paths into the `file://` / `data://` URIs that Cognee expects, so you don’t have to remember that syntax.
3. The script calls `cognee.add(...)` to load files into the local storage directory, `cognee.cognify(...)` to build the knowledge graph, and `cognee.search(...)` to query it. Use `--skip-cognify` or `--skip-search` if you only need part of the flow.
4. `--query` defaults to `SearchType.SUMMARIES`. You can switch to `INSIGHTS` or `CHUNKS` via `--search-type`.

To ingest plain text instead of files, pass `--text "Cognee turns documents into AI memory."`.

### Markdown and other formats

Cognee’s ingestion stack uses `python-magic` and `filetype` to classify inputs, so `.md` files are processed just like `.txt` or `.docx`. You can point `run_cognee.py --source` to a folder of Markdown notes, and each file will become part of the dataset automatically.

### Estimate cost and runtime before ingesting

Use `estimate_ingest.py` to size a folder before hitting the LLM APIs:

```bash
source .venv/bin/activate
python estimate_ingest.py --path ./notes --chunk-tokens 2000 --parallelism 8
```

Adjust the CLI flags for your provider (e.g. Hydra AI prices, different throughput). The script walks every file, counts tokens with `tiktoken`, and prints the projected LLM/embedding cost plus the time based on your rate limits.

Hydra AI publishes sample tariffs of **5 ₽ per 1 000 000 input tokens** and **20 ₽ per 1 000 000 output tokens** (documentation section “Ценообразование и расчет стоимости”). To mimic that pricing in the estimator, pass:

```bash
python estimate_ingest.py \
  --path ./documents/ \
  --llm-price-in 0.005 \
  --llm-price-out 0.02 \
  --embedding-price 0.005 \
  --chunk-tokens 2000 \
  --tokens-per-minute 60000 \
  --parallelism 10
```

Here:
- `0.005` ₽ per 1K input tokens = 5 ₽ / 1 000 000.
- `0.02` ₽ per 1K output tokens = 20 ₽ / 1 000 000.
- Swap in the actual numbers returned by `GET /v1/models` whenever Hydra updates prices.

If your environment blocks downloading tokenizer files, the script falls back to a character-based estimate and prints a warning; tweak `--chars-per-token` (default 4) for better accuracy on your corpus.

### Run a smoke test before full ingestion

Use `smoke_test_run.py` to ingest a tiny sample (defaults to 5 files), build the graph, and execute a search. This validates Hydra rate limits, retries, and runtime before you process the full dataset:

```bash
source .venv/bin/activate
python smoke_test_run.py \
  --path ./documents \
  --sample 5 \
  --dataset-name smoke_stat \
  --chunk-tokens 1800 \
  --tokens-per-minute 60000 \
  --parallelism 8
```

The script prints:
- Estimated token + chunk counts for the sample.
- Expected runtime based on your throughput limits.
- Actual timings of `cognee.add`, `cognify`, and `search`.

If you observe 429/5xx errors or runtime well above the expectation, lower `--parallelism` or `--chunk-tokens` (fewer tokens per request) before you run the full corpus.

## 5. Testing & maintenance tips

- Verify the install anytime with `python - <<'PY'` `import cognee`.
- Data and indexes accumulate in `.cognee_system/` and `.cognee_data/`. Delete them or run the script with `--reset` to start fresh.
- If you need PostgreSQL/pgvector instead of the default SQLite/LanceDB/Kuzu trio, install the `postgres` extra (`pip install "cognee[postgres]"`) and configure the connection string in `.env`.
- Sandboxed macOS denies CPU feature detection to Apache Arrow (used by LanceDB). The resulting warnings are harmless, but you can silence them with `export ARROW_USER_SIMD_LEVEL=none`.
- Keep note that we deviated from Cognee’s pinned `numpy==1.26.4` / `pandas==2.0.3` duo to avoid the macOS SIGFPE. If you reinstall dependencies on another machine, you may not need this override.

## 6. Next steps

- Try the official [quickstart example](https://docs.cognee.ai/getting-started/quickstart) inside this environment.
- Explore advanced configuration in the docs (custom LLM providers, external databases, Graph stores, etc.) once the basics are working.
