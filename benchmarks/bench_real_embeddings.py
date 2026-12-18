"""Opt-in role-swap benchmark comparing holomem against a real dense embedding model.

Unlike the simulated bag-of-tokens baseline in `run_all.py`, this script encodes
every directed fact ("svc_i blocks svc_j") and query ("svc_i blocks") with a real
embedding provider (fastembed, sentence-transformers, ollama, or openai).

Examples:
    PYTHONPATH=src python3 benchmarks/bench_real_embeddings.py --provider fastembed
    PYTHONPATH=src python3 benchmarks/bench_real_embeddings.py --provider ollama --model nomic-embed-text
    PYTHONPATH=src python3 benchmarks/bench_real_embeddings.py --provider sentence-transformers --model BAAI/bge-small-en-v1.5
"""

from __future__ import annotations

import argparse
import time
from typing import Callable

import numpy as np

from holomem import (
    FastEmbedEmbedding,
    Memory,
    OllamaEmbedding,
    OpenAIEmbedding,
    SentenceTransformerEmbedding,
)


def _load_embedder(provider: str, model: str | None) -> tuple[str, Callable[[str], np.ndarray]]:
    if provider == "fastembed":
        name = model or "BAAI/bge-small-en-v1.5"
        return name, FastEmbedEmbedding(model_name=name)
    if provider == "sentence-transformers":
        name = model or "all-MiniLM-L6-v2"
        return name, SentenceTransformerEmbedding(model_name=name)
    if provider == "ollama":
        name = model or "nomic-embed-text"
        return name, OllamaEmbedding(model=name)
    if provider == "openai":
        name = model or "text-embedding-3-small"
        return name, OpenAIEmbedding(model=name)
    raise ValueError(f"Unsupported provider: {provider}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark holomem vs. a real dense embedding model on role-swap facts.")
    ap.add_argument("--provider", choices=["fastembed", "sentence-transformers", "ollama", "openai"], default="fastembed")
    ap.add_argument("--model", default=None, help="Optional model name override")
    ap.add_argument("--facts", type=int, default=200, help="Number of directed cycle facts (A blocks B)")
    ap.add_argument("--queries", type=int, default=100, help="Number of role queries to evaluate")
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()

    model_name, embed_fn = _load_embedder(args.provider, args.model)
    rng = np.random.default_rng(args.seed)
    n_facts = max(4, args.facts)
    n_queries = min(args.queries, n_facts)

    entities = [f"svc_{i}" for i in range(n_facts)]
    facts = [(entities[i], entities[(i + 1) % n_facts]) for i in range(n_facts)]
    query_indices = rng.choice(n_facts, size=n_queries, replace=False)

    # holomem
    mem = Memory(initial_episode_capacity=n_facts)
    t0 = time.perf_counter()
    for a, b in facts:
        mem.remember(blocker=a, relation="blocks", blocked=b)
    holo_write_s = time.perf_counter() - t0

    holo_hits = 0
    holo_lat_ms: list[float] = []
    for qi in query_indices:
        a, expected_b = facts[int(qi)]
        t_q = time.perf_counter()
        res = mem.query(blocker=a, relation="blocks", blocked="?", top_k=1)
        holo_lat_ms.append((time.perf_counter() - t_q) * 1000.0)
        if res and res[0].value == expected_b:
            holo_hits += 1

    # Real dense embedding model
    def norm_vec(text: str) -> np.ndarray:
        v = np.asarray(embed_fn(text), dtype=np.float32)
        n = float(np.linalg.norm(v))
        return v / n if n > 0 else v

    t0 = time.perf_counter()
    fact_vecs = np.stack([norm_vec(f"{a} blocks {b}") for a, b in facts], axis=0)
    dense_write_s = time.perf_counter() - t0

    dense_hits = 0
    dense_lat_ms: list[float] = []
    for qi in query_indices:
        a, expected_b = facts[int(qi)]
        q = norm_vec(f"{a} blocks")
        t_q = time.perf_counter()
        best_idx = int(np.argmax(fact_vecs @ q))
        dense_lat_ms.append((time.perf_counter() - t_q) * 1000.0)
        if facts[best_idx] == (a, expected_b):
            dense_hits += 1

    print("=" * 72)
    print(f" Role-Swap Benchmark: holomem vs. {args.provider} ({model_name})")
    print(f" Facts: {n_facts} directed cycle pairs | Queries: {n_queries}")
    print("=" * 72)
    print(f" holomem Top-1 Acc : {100.0 * holo_hits / n_queries:6.2f}% | write: {holo_write_s:.2f}s | query P50: {np.percentile(holo_lat_ms, 50):.2f} ms")
    print(f" Dense   Top-1 Acc : {100.0 * dense_hits / n_queries:6.2f}% | write: {dense_write_s:.2f}s | query P50: {np.percentile(dense_lat_ms, 50):.2f} ms")
    print("=" * 72)


if __name__ == "__main__":
    main()
