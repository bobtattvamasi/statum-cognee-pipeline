"""Quick smoke test for Cognee ingestion/cognify/search on a small sample."""

from __future__ import annotations

import argparse
import asyncio
import time
from pathlib import Path
from typing import Iterable, List, Sequence

import cognee
from cognee import SearchType

try:
    import tiktoken
except ImportError:
    tiktoken = None


def gather_files(root: Path, limit: int) -> List[Path]:
    candidates = [p for p in root.rglob("*") if p.is_file()]
    candidates.sort()
    return candidates[:limit]


def estimate_tokens(paths: Sequence[Path], chars_per_token: float, encoding_name: str) -> int:
    if tiktoken:
        try:
            encoding = tiktoken.encoding_for_model(encoding_name)
        except Exception:
            encoding = None
    else:
        encoding = None

    total = 0
    for path in paths:
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue

        if encoding:
            total += len(encoding.encode(text))
        else:
            total += max(1, int(len(text) / chars_per_token))
    return total


async def run_sample(
    files: Sequence[Path],
    dataset_name: str,
    search_query: str,
    chunk_tokens: int,
    tokens_per_minute: int,
    parallelism: int,
    encoding: str,
) -> None:
    print(f"Selected {len(files)} files for dataset '{dataset_name}'.")
    token_guess = estimate_tokens(files, chars_per_token=4.0, encoding_name=encoding)
    chunk_guess = max(1, round(token_guess / chunk_tokens))
    expected_minutes = (token_guess / tokens_per_minute) / max(1, parallelism)

    print(f"≈{token_guess:,} tokens, ≈{chunk_guess} chunks (@{chunk_tokens} tokens).")
    print(f"With {parallelism} workers and {tokens_per_minute:,} tok/min limit, expect ≈{expected_minutes:.2f} min.")

    payloads = [f"file://{path.resolve()}" for path in files]

    t0 = time.perf_counter()
    await cognee.add(payloads, dataset_name=dataset_name)
    add_time = time.perf_counter() - t0
    print(f"[+] cognee.add completed in {add_time:.2f}s")

    t1 = time.perf_counter()
    await cognee.cognify([dataset_name])
    cognify_time = time.perf_counter() - t1
    print(f"[+] cognee.cognify completed in {cognify_time:.2f}s")

    if search_query:
        t2 = time.perf_counter()
        results = await cognee.search(SearchType.SUMMARIES, query_text=search_query)
        search_time = time.perf_counter() - t2
        print(f"[+] cognee.search returned {len(results)} results in {search_time:.2f}s")
        if results:
            print("Top result snippet:", results[0])

    total_time = time.perf_counter() - t0
    print(f"Total sample pipeline time: {total_time:.2f}s")
    print("Monitor for 429/5xx logs or excessive runtime—if observed, lower parallelism or chunk size.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke-test Cognee on a subset of files.")
    parser.add_argument("--path", default="documents", help="Root folder with source documents.")
    parser.add_argument("--sample", type=int, default=5, help="Number of files to ingest.")
    parser.add_argument("--dataset-name", default="smoke_test_dataset", help="Temporary dataset name.")
    parser.add_argument("--query", default="Какие ключевые темы раскрываются в материалах?", help="Test search query.")
    parser.add_argument("--chunk-tokens", type=int, default=1800, help="Expected chunk size for calculations.")
    parser.add_argument("--tokens-per-minute", type=int, default=60000, help="Provider throughput limit.")
    parser.add_argument("--parallelism", type=int, default=8, help="Number of concurrent workers you plan to use.")
    parser.add_argument("--encoding", default="gpt-4o-mini", help="Tokenizer name for estimates.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.path).expanduser()
    files = gather_files(root, args.sample)
    if not files:
        raise SystemExit(f"No files found under {root}")
    asyncio.run(
        run_sample(
            files=files,
            dataset_name=args.dataset_name,
            search_query=args.query,
            chunk_tokens=args.chunk_tokens,
            tokens_per_minute=args.tokens_per_minute,
            parallelism=args.parallelism,
            encoding=args.encoding,
        )
    )


if __name__ == "__main__":
    main()
