"""Estimate Cognee ingestion/cognify cost and time for a local folder."""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Tuple

import tiktoken


def iter_files(root: Path) -> Iterable[Path]:
    if root.is_file():
        yield root
        return
    for path in root.rglob("*"):
        if path.is_file():
            yield path


def count_tokens(path: Path, encoding, chars_per_token: float) -> Tuple[int, int]:
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return 0, 0
    if encoding:
        tokens = len(encoding.encode(text))
    else:
        tokens = max(1, int(len(text) / chars_per_token))
    return tokens, len(text)


@dataclass
class Summary:
    files: int
    total_bytes: int
    total_tokens: int
    chunk_tokens: int
    chunk_count: int
    llm_input_tokens: int
    llm_output_tokens: int
    embeddings_tokens: int
    llm_cost_usd: float
    embeddings_cost_usd: float
    processing_minutes: float


def analyze(
    path: Path,
    chunk_tokens: int,
    llm_output_tokens: int,
    llm_price_in: float,
    llm_price_out: float,
    embedding_price: float,
    tokens_per_minute: int,
    parallelism: int,
    encoding_name: str,
    chars_per_token: float,
) -> Summary:
    try:
        encoding = tiktoken.encoding_for_model(encoding_name)
    except Exception:
        encoding = None
        print("Warning: could not load tiktoken model; falling back to character-based estimate.")
    total_tokens = 0
    total_bytes = 0
    file_count = 0

    for file_path in iter_files(path):
        tokens, chars = count_tokens(file_path, encoding, chars_per_token)
        total_tokens += tokens
        total_bytes += chars
        file_count += 1

    chunk_count = max(1, math.ceil(total_tokens / chunk_tokens))
    llm_input_tokens = chunk_count * chunk_tokens
    llm_output_total = chunk_count * llm_output_tokens
    embeddings_tokens = total_tokens

    llm_cost = (llm_input_tokens / 1000) * llm_price_in + (llm_output_total / 1000) * llm_price_out
    embeddings_cost = (embeddings_tokens / 1000) * embedding_price
    minutes = (llm_input_tokens / tokens_per_minute) / max(1, parallelism)

    return Summary(
        files=file_count,
        total_bytes=total_bytes,
        total_tokens=total_tokens,
        chunk_tokens=chunk_tokens,
        chunk_count=chunk_count,
        llm_input_tokens=llm_input_tokens,
        llm_output_tokens=llm_output_total,
        embeddings_tokens=embeddings_tokens,
        llm_cost_usd=llm_cost,
        embeddings_cost_usd=embeddings_cost,
        processing_minutes=minutes,
    )


def human_bytes(num: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if num < 1024.0:
            return f"{num:.1f} {unit}"
        num /= 1024.0
    return f"{num:.1f} TB"


def print_summary(summary: Summary) -> None:
    print("=== Dataset overview ===")
    print(f"Files scanned       : {summary.files}")
    print(f"Approx size         : {human_bytes(summary.total_bytes)}")
    print(f"Total tokens        : {summary.total_tokens:,}")
    print()
    print("=== LLM workload assumptions ===")
    print(f"Chunk tokens        : {summary.chunk_tokens}")
    print(f"Chunk count         : {summary.chunk_count:,}")
    print(f"LLM input tokens    : {summary.llm_input_tokens:,}")
    print(f"LLM output tokens   : {summary.llm_output_tokens:,}")
    print(f"Embeddings tokens   : {summary.embeddings_tokens:,}")
    print()
    print("=== Cost & time estimates ===")
    print(f"LLM cost (USD)      : ${summary.llm_cost_usd:,.4f}")
    print(f"Embeddings cost     : ${summary.embeddings_cost_usd:,.4f}")
    print(f"Total cost          : ${summary.llm_cost_usd + summary.embeddings_cost_usd:,.4f}")
    print(f"Processing time     : {summary.processing_minutes:.2f} min")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Estimate Cognee ingestion costs for a folder.")
    parser.add_argument("--path", required=True, help="File or directory containing documents.")
    parser.add_argument("--chunk-tokens", type=int, default=2000, help="Average tokens per chunk sent to the LLM.")
    parser.add_argument("--llm-output-tokens", type=int, default=256, help="Average output tokens per chunk.")
    parser.add_argument("--llm-price-in", type=float, default=0.00015, help="USD price per 1K input tokens.")
    parser.add_argument("--llm-price-out", type=float, default=0.0006, help="USD price per 1K output tokens.")
    parser.add_argument("--embedding-price", type=float, default=0.00002, help="USD price per 1K embedding tokens.")
    parser.add_argument("--tokens-per-minute", type=int, default=20000, help="Throughput budget of your LLM API.")
    parser.add_argument("--parallelism", type=int, default=4, help="Number of concurrent workers you expect to run.")
    parser.add_argument("--encoding", default="gpt-4o-mini", help="Tiktoken encoding to use for token counting.")
    parser.add_argument("--chars-per-token", type=float, default=4.0, help="Used when the tokenizer data is unavailable (approx chars/token).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = analyze(
        path=Path(args.path).expanduser().resolve(),
        chunk_tokens=args.chunk_tokens,
        llm_output_tokens=args.llm_output_tokens,
        llm_price_in=args.llm_price_in,
        llm_price_out=args.llm_price_out,
        embedding_price=args.embedding_price,
        tokens_per_minute=args.tokens_per_minute,
        parallelism=args.parallelism,
        encoding_name=args.encoding,
        chars_per_token=args.chars_per_token,
    )
    print_summary(summary)


if __name__ == "__main__":
    main()
