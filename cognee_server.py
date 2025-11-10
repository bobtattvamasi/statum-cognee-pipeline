"""Minimal FastAPI server exposing Cognee add/cognify/search endpoints for bots/n8n."""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

import cognee
from cognee import SearchType


DATA_ROOT = Path(os.getenv("DATA_ROOT_DIRECTORY", ".cognee_data")).resolve()
SYSTEM_ROOT = Path(os.getenv("COGNEE_SYSTEM_DIRECTORY", ".cognee_system")).resolve()
CACHE_ROOT = Path(os.getenv("XDG_CACHE_HOME", ".cache")).resolve()

DATA_ROOT.mkdir(parents=True, exist_ok=True)
SYSTEM_ROOT.mkdir(parents=True, exist_ok=True)
(CACHE_ROOT / "matplotlib").mkdir(parents=True, exist_ok=True)

os.environ.setdefault("DATA_ROOT_DIRECTORY", str(DATA_ROOT))
os.environ.setdefault("COGNEE_SYSTEM_DIRECTORY", str(SYSTEM_ROOT))
os.environ.setdefault("XDG_CACHE_HOME", str(CACHE_ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(CACHE_ROOT / "matplotlib"))

app = FastAPI(title="Cognee Service", version="0.1.0")


class IngestRequest(BaseModel):
    dataset: str
    payloads: List[str]
    reset: bool = False


class CognifyRequest(BaseModel):
    datasets: Optional[List[str]] = None


class SearchRequest(BaseModel):
    dataset: Optional[str] = None
    query: str
    search_type: SearchType = SearchType.SUMMARIES
    limit: int = 5


@app.get("/health")
async def healthcheck():
    return {"status": "ok", "datasets_dir": str(DATA_ROOT)}


@app.post("/ingest")
async def ingest(req: IngestRequest):
    if req.reset:
        await cognee.prune.prune_data()
        await cognee.prune.prune_system(metadata=True)
    if not req.payloads:
        raise HTTPException(status_code=400, detail="payloads must not be empty")

    await cognee.add(req.payloads, dataset_name=req.dataset)
    return {"status": "ingested", "dataset": req.dataset, "items": len(req.payloads)}


@app.post("/cognify")
async def cognify(req: CognifyRequest):
    await cognee.cognify(req.datasets)
    return {"status": "cognify_started", "datasets": req.datasets or ["<all>"]}


@app.post("/search")
async def search(req: SearchRequest):
    results = await cognee.search(req.search_type, query_text=req.query)
    return {"count": len(results[: req.limit]), "results": results[: req.limit]}


@app.delete("/datasets/{dataset_name}")
async def prune_dataset(dataset_name: str):
    # simple helper to wipe a dataset (calls prune_data -> removes all)
    await cognee.prune.prune_data(dataset_name)
    return {"status": "deleted", "dataset": dataset_name}
