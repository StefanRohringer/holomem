"""30-second reproducible CPU benchmark suite for holomem.

Compares Semantic Hyperdimensional Memory (holomem) against a standard
dense embedding bag-of-tokens RAG baseline across four structural failure modes:
  1. Role-Swap Torture Test (10,000 swappable facts: A blocks B vs. B blocks A)
  2. Zero-LLM Kanerva Analogies (500 analogies, 0 API tokens)
  3. Surgical Forgetting & Contradiction Immunity (1,000 updates/deletes)
  4. CPU Scaling (100,000 holographic episodes: RAM, throughput, P50/P99 latency)
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from holomem import Memory, pack_bipolar, random_bipolar


def _dense_rag_embed(tokens: list[str], table: dict[str, np.ndarray], rng: np.random.Generator, d: int = 384) -> np.ndarray:
    """Simulated dense float32 sentence embedding (normalized sum of token embeddings,
    modeling standard bag-of-semantics embeddings where 'A blocks B' ~ 'B blocks A').
    """
    acc = np.zeros(d, dtype=np.float32)
    for tok in tokens:
        v = table.get(tok)
        if v is None:
            v = rng.standard_normal(d).astype(np.float32)
            v /= float(np.linalg.norm(v))
            table[tok] = v
        acc += v
    norm = float(np.linalg.norm(acc))
    return acc / norm if norm > 0 else acc


def bench_role_swap(n_facts: int = 10_000, n_queries: int = 200) -> dict[str, Any]:
    """Benchmark 1: 10,000 directed cycle facts (svc_i blocks svc_{i+1}).

    Every single entity appears ONCE as blocker and ONCE as blocked — creating
    maximum role-swap ambiguity for dense bag-of-semantics embeddings while having
    a unique, unambiguous ground-truth answer per role query.
    """
    rng = np.random.default_rng(123)
    entities = [f"svc_{i}" for i in range(n_facts)]
    facts: list[tuple[str, str]] = [
        (entities[i], entities[(i + 1) % n_facts]) for i in range(n_facts)
    ]

    # --- holomem ---
    mem = Memory(initial_episode_capacity=len(facts))
    t0 = time.perf_counter()
    for a, b in facts:
        mem.remember(blocker=a, relation="blocks", blocked=b)
    holo_write_s = time.perf_counter() - t0

    query_indices = rng.choice(len(facts), size=n_queries, replace=False)
    holo_hits = 0
    holo_lat_ms: list[float] = []
    for qi in query_indices:
        a, expected_b = facts[int(qi)]
        t_q = time.perf_counter()
        res = mem.query(blocker=a, relation="blocks", blocked="?", top_k=3)
        holo_lat_ms.append((time.perf_counter() - t_q) * 1000.0)
        if res and res[0].value == expected_b:
            holo_hits += 1

    # --- Dense Embedding RAG baseline (float32, d=384) ---
    emb_table: dict[str, np.ndarray] = {}
    rag_matrix = np.empty((len(facts), 384), dtype=np.float32)
    t0 = time.perf_counter()
    for i, (a, b) in enumerate(facts):
        rag_matrix[i] = _dense_rag_embed([a, "blocks", b], emb_table, rng)
    rag_write_s = time.perf_counter() - t0

    rag_hits = 0
    rag_lat_ms: list[float] = []
    for qi in query_indices:
        a, expected_b = facts[int(qi)]
        q_vec = _dense_rag_embed([a, "blocks"], emb_table, rng)
        t_q = time.perf_counter()
        sims = rag_matrix @ q_vec
        best_idx = int(np.argmax(sims))
        rag_lat_ms.append((time.perf_counter() - t_q) * 1000.0)
        # RAG returns the document (x, y); check if it actually retrieved the fact where a is blocker!
        if facts[best_idx] == (a, expected_b):
            rag_hits += 1

    return {
        "facts": len(facts),
        "queries": n_queries,
        "holomem_top1_acc": round(100.0 * holo_hits / n_queries, 2),
        "holomem_p50_ms": round(float(np.percentile(holo_lat_ms, 50)), 2),
        "holomem_write_s": round(holo_write_s, 2),
        "dense_rag_top1_acc": round(100.0 * rag_hits / n_queries, 2),
        "dense_rag_p50_ms": round(float(np.percentile(rag_lat_ms, 50)), 2),
        "dense_rag_write_s": round(rag_write_s, 2),
    }


def bench_analogies(n_entities: int = 100, n_queries: int = 500) -> dict[str, Any]:
    """Benchmark 2: 500 Kanerva structural analogies solved with 0 LLM tokens."""
    rng = np.random.default_rng(99)
    mem = Memory()
    attrs = ["currency", "capital", "language", "leader"]
    ground_truth: dict[str, dict[str, str]] = {}

    for i in range(n_entities):
        name = f"Country_{i}"
        entry = {attr: f"{attr}_{i}" for attr in attrs}
        ground_truth[name] = entry
        mem.define(name, entry)

    hits = 0
    lat_us: list[float] = []
    names = list(ground_truth.keys())
    for _ in range(n_queries):
        s_name, t_name = rng.choice(names, size=2, replace=False)
        attr = str(rng.choice(attrs))
        q_val = ground_truth[s_name][attr]
        expected = ground_truth[t_name][attr]

        t0 = time.perf_counter()
        res = mem.analogy(s_name, t_name, q_val, top_k=1)
        lat_us.append((time.perf_counter() - t0) * 1e6)
        if res and res[0].value == expected:
            hits += 1

    return {
        "queries": n_queries,
        "top1_acc": round(100.0 * hits / n_queries, 2),
        "p50_us": round(float(np.percentile(lat_us, 50)), 1),
        "llm_tokens_used": 0,
    }


def bench_forgetting(n_subjects: int = 1_000) -> dict[str, Any]:
    """Benchmark 3: 1,000 belief updates + 200 deletions — measures stale-fact leak rate."""
    mem = Memory(auto_resolve_conflicts=True)
    for i in range(n_subjects):
        mem.assert_fact(f"user_{i}", "city", f"old_city_{i}")
        mem.assert_fact(f"user_{i}", "plan", f"plan_{i % 5}")

    # Update every subject's city (triggering automatic contradiction detection + O(1) subtraction)
    t0 = time.perf_counter()
    conflicts_detected = 0
    for i in range(n_subjects):
        res = mem.update(f"user_{i}", "city", f"new_city_{i}")
        if res.conflict is not None and res.conflict.resolved:
            conflicts_detected += 1
    update_ms = (time.perf_counter() - t0) * 1000.0

    # Check stale-fact leak rate & new-fact accuracy
    stale_leaks = 0
    new_correct = 0
    intact_other = 0
    for i in range(n_subjects):
        city_hits = mem.get_fact(f"user_{i}", "city", top_k=3, threshold=0.08)
        if city_hits and city_hits[0].value == f"new_city_{i}":
            new_correct += 1
        if any(h.value == f"old_city_{i}" for h in city_hits):
            stale_leaks += 1
        plan_hits = mem.get_fact(f"user_{i}", "plan", top_k=1, threshold=0.08)
        if plan_hits and plan_hits[0].value == f"plan_{i % 5}":
            intact_other += 1

    # Explicitly forget 200 subjects' city
    forgot_clean = 0
    for i in range(200):
        mem.forget_fact(f"user_{i}", "city")
        if not mem.get_fact(f"user_{i}", "city", threshold=0.08):
            forgot_clean += 1

    return {
        "subjects": n_subjects,
        "conflicts_auto_resolved": conflicts_detected,
        "new_belief_acc": round(100.0 * new_correct / n_subjects, 2),
        "stale_leak_rate": round(100.0 * stale_leaks / n_subjects, 2),
        "unrelated_fact_preserved": round(100.0 * intact_other / n_subjects, 2),
        "explicit_forget_clean": round(100.0 * forgot_clean / 200, 2),
        "avg_update_us": round((update_ms * 1000.0) / n_subjects, 1),
    }


def bench_scale_100k(n_episodes: int = 100_000, n_queries: int = 50) -> dict[str, Any]:
    """Benchmark 4: 100,000 packed 1.25 KB holographic episodes scanned on pure CPU."""
    from holomem.algebra import DEFAULT_PREFIX_WORDS, hamming_topk_cascade

    dim = 10_240
    words = dim // 64
    rng = np.random.default_rng(2026)

    t0 = time.perf_counter()
    bank = rng.integers(0, np.iinfo(np.uint64).max, size=(n_episodes, words), dtype=np.uint64)
    # Plant 50 realistic 4-role holographic episodes at known positions
    planted_queries: list[tuple[int, np.ndarray]] = []
    for q_i in range(n_queries):
        slot = int(rng.integers(0, n_episodes))
        r1, v1 = random_bipolar(dim, f"r1:{q_i}"), random_bipolar(dim, f"v1:{q_i}")
        r2, v2 = random_bipolar(dim, f"r2:{q_i}"), random_bipolar(dim, f"v2:{q_i}")
        r3, v3 = random_bipolar(dim, f"r3:{q_i}"), random_bipolar(dim, f"v3:{q_i}")
        r4, v4 = random_bipolar(dim, f"r4:{q_i}"), random_bipolar(dim, f"v4:{q_i}")
        ep = r1 * v1 + r2 * v2 + r3 * v3 + r4 * v4
        bank[slot] = pack_bipolar(ep)
        # Query using only 1 of the 4 bindings!
        planted_queries.append((slot, pack_bipolar(r1 * v1)))
    prefix = np.ascontiguousarray(bank[:, :DEFAULT_PREFIX_WORDS])
    build_s = time.perf_counter() - t0

    hits = 0
    lat_ms: list[float] = []
    for target_slot, q_packed in planted_queries:
        t_q = time.perf_counter()
        top_idx, _ = hamming_topk_cascade(bank, prefix, q_packed, top_k=1, dim=dim)
        best = int(top_idx[0])
        lat_ms.append((time.perf_counter() - t_q) * 1000.0)
        if best == target_slot:
            hits += 1

    ram_mb = (bank.nbytes + prefix.nbytes) / (1024 * 1024)
    return {
        "episodes": n_episodes,
        "bank_ram_mb": round(ram_mb, 2),
        "bytes_per_episode": words * 8,
        "recall_at_1": round(100.0 * hits / n_queries, 2),
        "p50_ms": round(float(np.percentile(lat_ms, 50)), 2),
        "p99_ms": round(float(np.percentile(lat_ms, 99)), 2),
        "build_s": round(build_s, 2),
    }


def main() -> None:
    print("=" * 72)
    print(" holomem v0.1 — Zero-GPU Semantic Hyperdimensional Memory Benchmarks")
    print("=" * 72)

    b1 = bench_role_swap()
    print("\n[1] Role-Swap Torture Test (10,000 swappable facts)")
    print(f"    holomem Top-1 Acc : {b1['holomem_top1_acc']:6.2f}%  (P50: {b1['holomem_p50_ms']:.2f} ms)")
    print(f"    Dense RAG Top-1   : {b1['dense_rag_top1_acc']:6.2f}%  (P50: {b1['dense_rag_p50_ms']:.2f} ms)")

    b2 = bench_analogies()
    print("\n[2] Zero-LLM Kanerva Analogies (500 queries across 100 structured frames)")
    print(f"    Top-1 Accuracy    : {b2['top1_acc']:6.2f}%  (P50: {b2['p50_us']:.1f} us | LLM tokens: 0)")

    b3 = bench_forgetting()
    print("\n[3] O(1) Surgical Forgetting & Contradiction Immunity (1,000 updates)")
    print(f"    Conflicts resolved: {b3['conflicts_auto_resolved']}/{b3['subjects']}")
    print(f"    New belief Acc    : {b3['new_belief_acc']:6.2f}%  | Stale leak rate: {b3['stale_leak_rate']:.2f}%")
    print(f"    Other facts intact: {b3['unrelated_fact_preserved']:6.2f}%  | Explicit forget clean: {b3['explicit_forget_clean']:.2f}%")
    print(f"    Avg update latency: {b3['avg_update_us']:.1f} us")

    b4 = bench_scale_100k()
    print("\n[4] CPU Scaling: 100,000 Holographic Episodes (1.25 KB each, pure NumPy)")
    print(f"    Episode Bank RAM  : {b4['bank_ram_mb']:.2f} MB  ({b4['bytes_per_episode']} bytes/episode)")
    print(f"    Recall@1 (1/4 cue): {b4['recall_at_1']:6.2f}%")
    print(f"    Scan Latency      : P50 = {b4['p50_ms']:.2f} ms | P99 = {b4['p99_ms']:.2f} ms")
    print("=" * 72)


if __name__ == "__main__":
    main()
