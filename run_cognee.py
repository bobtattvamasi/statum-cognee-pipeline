"""Utility script for ingesting, cognifying, and querying your own data with Cognee."""

from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path
from typing import Optional

import cognee
from cognee import SearchType


def configure_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("run_cognee")
    logger.setLevel(logging.INFO)

    if not any(isinstance(h, logging.FileHandler) and h.baseFilename == str(log_path) for h in logger.handlers):
        handler = logging.FileHandler(log_path, encoding="utf-8")
        formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger


def _resolve_data_reference(source: str) -> tuple[str, str]:
    """Return the correct Cognee URI and a default dataset name for the given path."""
    path = Path(source).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Source path not found: {path}")

    if path.is_file():
        return f"file://{path}", path.stem
    return f"data://{path}", path.name or "main_dataset"


async def run_pipeline(
    *,
    dataset_name: Optional[str],
    text: Optional[str],
    source: Optional[str],
    query: Optional[str],
    search_type: SearchType,
    reset: bool,
    skip_cognify: bool,
    skip_search: bool,
) -> None:
    logger = logging.getLogger("run_cognee")

    if reset:
        logger.info("Reset requested, pruning data/system stores.")
        await cognee.prune.prune_data()
        await cognee.prune.prune_system(metadata=True)

    derived_dataset_name: Optional[str] = dataset_name
    payload = None

    if source:
        payload, inferred_name = _resolve_data_reference(source)
        derived_dataset_name = dataset_name or inferred_name
    elif text:
        payload = text
        derived_dataset_name = dataset_name or "main_dataset"

    if payload is None:
        raise ValueError("You must provide either --source PATH or --text 'content'")

    logger.info("Starting ingestion of %s into dataset '%s'", payload, derived_dataset_name)
    await cognee.add(payload, dataset_name=derived_dataset_name)
    logger.info("Ingestion completed for dataset '%s'", derived_dataset_name)

    if not skip_cognify:
        logger.info("Running cognify for dataset '%s'", derived_dataset_name)
        await cognee.cognify([derived_dataset_name])
        logger.info("Cognify finished for dataset '%s'", derived_dataset_name)

    if not skip_search and query:
        logger.info("Executing search (type=%s) for query '%s'", search_type, query)
        results = await cognee.search(search_type, query_text=query)
        if not results:
            logger.info("Search yielded no results for query '%s'", query)
            print("No matches returned.")
        for idx, item in enumerate(results, 1):
            print(f"\nResult #{idx}")
            for key, value in item.items():
                print(f"  {key}: {value}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Cognee ingest > cognify > search flow.")
    parser.add_argument("--source", help="File or directory to ingest.")
    parser.add_argument("--text", help="Raw text to ingest instead of files.")
    parser.add_argument("--dataset-name", help="Name for the dataset (defaults to source name).")
    parser.add_argument("--query", help="Natural language question to run after cognify.")
    parser.add_argument(
        "--search-type",
        default="SUMMARIES",
        choices=[choice.name for choice in SearchType],
        help="Which search strategy to use.",
    )
    parser.add_argument("--reset", action="store_true", help="Wipe all stored data before ingesting.")
    parser.add_argument("--skip-cognify", action="store_true", help="Ingest only, skip cognee.cognify().")
    parser.add_argument("--skip-search", action="store_true", help="Skip querying after cognify.")
    parser.add_argument("--log-file", default="logs/run_cognee.log", help="Path to the log file.")
    args = parser.parse_args()

    if not args.source and not args.text:
        parser.error("Provide either --source PATH or --text 'content'.")

    return args


def main() -> None:
    args = parse_args()
    logger = configure_logger(Path(args.log_file).expanduser())
    logger.info("run_cognee started with dataset=%s source=%s text=%s", args.dataset_name, args.source, bool(args.text))

    search_type = SearchType[args.search_type.upper()]
    asyncio.run(
        run_pipeline(
            dataset_name=args.dataset_name,
            text=args.text,
            source=args.source,
            query=args.query,
            search_type=search_type,
            reset=args.reset,
            skip_cognify=args.skip_cognify,
            skip_search=args.skip_search,
        )
    )


if __name__ == "__main__":
    main()
