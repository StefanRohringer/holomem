# holomem

[![CI](https://github.com/StefanRohringer/holomem/actions/workflows/ci.yml/badge.svg)](https://github.com/StefanRohringer/holomem/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/holomem-vsa.svg)](https://pypi.org/project/holomem-vsa/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab.svg)](https://www.python.org/)

**Don't just store vectors — bind them.**

**Zero-GPU Semantic Hyperdimensional Memory (VSA/HDC) for AI Agents — 1.25 KB holographic episodes, $O(1)$ surgical forgetting, zero-LLM analogies, and a ready-to-use MCP server in pure Python + NumPy.**

---

## Why `holomem`?

Modern AI memory is split across two incomplete paradigms:

- **Vector Databases / Dense RAG** have **semantics without structure**. To a standard embedding, *"Alice paid Bob 50 €"* and *"Bob paid Alice 50 €"* are nearly identical. Fixing that requires brittle GraphRAG pipelines and expensive LLM calls on every write.
- **Classical Vector Symbolic Architectures (VSA/HDC)** have **structure without semantics**. Random hypervectors can bind roles cleanly, but `"cat"` and `"kitten"` have zero similarity.

**`holomem` bridges both worlds in one tiny, zero-GPU NumPy core:**

1. **1.25 KB Holographic Episodes (`uint64` packed):** Every structured episode is bound via Bipolar MAP algebra (`XOR` isomorphic) into a 10,240-bit vector. Role swaps (`A -> B` vs. `B -> A`) are **mathematically orthogonal**.
2. **Semantic Bridge (Zero-Download + Bring-Your-Own Embeddings):** Combines orthogonal entity identities (via coordinate-level thinning), an offline morphological n-gram encoder, a **SimHash / Johnson-Lindenstrauss adapter** for any dense embedding model, and **Binarized Random Fourier Features (RFF)** for fuzzy numeric and date matching.
3. **Zero-Training Matryoshka Filtering (Holographic Prefix Cascade):** Because every bit of a hologram carries i.i.d. signal, scanning the first **1,024 bits** filters 100,000 episodes before verifying top candidates on all 10,240 bits — **8× faster on pure CPU with 100 % recall**.
4. **$O(1)$ Surgical Forgetting & Contradiction Immunity:** Mutable entity frames keep a linear accumulator so stale beliefs are automatically detected on write and removed via exact algebraic subtraction (`M - old + new`) — **0.00 % stale leak rate**.
5. **Single-Operation Zero-LLM Analogies:** Solves Kanerva's *"What is the Dollar of Mexico?"* (`USA ⊗ Mexico ⊗ Dollar -> Peso`) in under 1 millisecond with **0 LLM tokens**.
6. **Resonator Network:** Factorizes multi-variable bound products (`User ⊗ Topic ⊗ Month`) iteratively without brute-forcing the Cartesian product.

---

## Benchmarks (Pure CPU, Pure Python + NumPy — No GPU, No Docker, No DB)

Reproduce everything in ~12 seconds on any laptop:

```bash
PYTHONPATH=src python3 benchmarks/run_all.py
```

Measured on Python 3.10 + NumPy 1.26 (single laptop CPU):

| Benchmark | `holomem` v0.1 | Baseline / Notes |
| :--- | :--- | :--- |
| **1. Role-Swap Torture Test** (10,000 swappable `A blocks B` facts) | **100.00% Top-1** (P50: **6.62 ms**) | Simulated bag-of-tokens dense RAG baseline*: **54.50% Top-1** |
| **2. Zero-LLM Kanerva Analogies** (500 queries, 100 structured frames) | **100.00% Top-1** (P50: **0.79 ms**) | **0 LLM tokens**, 0 API calls |
| **3. $O(1)$ Forgetting & Contradiction Immunity** (1,000 updates + 200 deletes) | **100.00% new belief**, **0.00% stale leak** | 1000/1000 conflicts auto-resolved (1.21 ms avg) |
| **4. CPU Scaling** (100,000 × 10,240-bit episodes, 1/4 cue) | **100.00% Recall@1**, **134.3 MB RAM** | Scan P50: **21.37 ms** \| P99: **23.88 ms** |

*\*Note: In `benchmarks/run_all.py`, the dense RAG baseline (`_dense_rag_embed`) simulates a 384-d bag-of-tokens embedding (normalized sum of random unit vectors per token) to illustrate role-swap ambiguity — it is not a benchmark against a pretrained transformer embedding model.*

### Real Embedding Baseline Check (`benchmarks/bench_real_embeddings.py`)

Measured on CPU with **`fastembed` (`BAAI/bge-small-en-v1.5`)** on 500 directed cycle pairs (`svc_i blocks svc_{i+1}`, 200 role queries, `--seed 123`):

```bash
PYTHONPATH=src python3 benchmarks/bench_real_embeddings.py --provider fastembed --facts 500 --queries 200
```

| System | Top-1 Accuracy | Write Time (500 facts) | Query Latency (P50) |
| :--- | :--- | :--- | :--- |
| **`holomem`** | **100.00%** | **0.26 s** | 1.43 ms (full query) |
| `BAAI/bge-small-en-v1.5` (`fastembed`) | **33.00%** | 3.40 s | 0.09 ms *(matrix scan only, excl. query embedding)* |

---

## Quickstart (3 Lines of Python)

```bash
pip install holomem-vsa
# Optional: include MCP server support
pip install "holomem-vsa[mcp]"
# Or install latest directly from GitHub:
# pip install git+https://github.com/StefanRohringer/holomem.git
```

```python
from holomem import Memory

mem = Memory()  # 0 GPU, 0 Docker, 0 model download

# 1. Role-bound holographic episodes (role swaps are mathematically orthogonal)
mem.remember(agent="Alice", action="paid", target="Bob", amount=50, date="2026-03")
mem.remember(agent="Bob", action="paid", target="Alice", amount=900, date="2026-11")

print(mem.query(agent="Alice", action="paid", target="?"))
# -> [QueryHit(value='Bob', score=0.49..., episode_id='ep:1', ...)]

# Fuzzy numeric retrieval (Binarized Random Fourier Features)
print(mem.query(action="paid", amount=52, agent="?"))
# -> [QueryHit(value='Alice', ...)]

# 2. Zero-LLM structural analogies in 1 algebraic operation
mem.define("USA", currency="Dollar", capital="Washington", language="English")
mem.define("Mexico", currency="Peso", capital="MexicoCity", language="Spanish")
print(mem.analogy("USA", "Mexico", "Dollar"))
# -> [QueryHit(value='Peso', ...)]

# 3. Automatic contradiction detection & O(1) surgical forgetting
mem.assert_fact("Alice", "city", "Munich")
res = mem.assert_fact("Alice", "city", "Berlin")
print(res.conflict)
# -> Conflict(subject='Alice', relation='city', old_value='Munich', new_value='Berlin', ..., resolved=True)

mem.forget_fact("Alice", "city")  # exact O(1) algebraic subtraction, 0% residue

# 4. Transparent inspection & single-file persistence (no pickle)
print(mem.inspect("USA"))
mem.save("agent_memory.npz")
```

### Built-In Embedding Adapters (Ollama, OpenAI, FastEmbed, SentenceTransformers)

Plug any dense embedding model directly into `holomem`'s SimHash semantic bridge — HTTP adapters (`OllamaEmbedding`, `OpenAIEmbedding`) use only Python's standard library with zero extra dependencies:

```python
from holomem import Memory, OllamaEmbedding, OpenAIEmbedding, cached_embedding

# Local Ollama (zero extra deps)
mem = Memory(embedding_fn=cached_embedding(OllamaEmbedding(model="nomic-embed-text")))

# Or OpenAI / vLLM / LiteLLM / LM Studio
# mem = Memory(embedding_fn=cached_embedding(OpenAIEmbedding(model="text-embedding-3-small")))

mem.remember(topic="billing issue with invoice", customer="Alice", semantic_fields=["topic"])
```

---

## Interactive Hologram Visualizer

Inspect 10,240-bit (1.25 KB) hypervectors, live role unbinding, Kanerva analogies, and $O(1)$ surgical forgetting right in your browser or terminal:

```bash
PYTHONPATH=src python3 examples/visualize_hologram.py --out holomem_visualizer.html
```

Or generate it directly from Python:

```python
from holomem import export_html_visualizer

export_html_visualizer("holomem_visualizer.html")
```

---

## MCP Server (Drop-In Agent Memory)

Run `holomem` as a local `stdio` Model Context Protocol (MCP) server for Claude Desktop, Cursor, Antigravity, or any MCP-compatible agent:

```bash
holomem-mcp --snapshot ./agent_memory.npz
```

Exposed tools:
- `memory_remember` — store structured role=value episodes as 1.25 KB holograms
- `memory_query` — role-safe, fuzzy-numeric & semantic lookup in milliseconds
- `memory_define` — create/extend holographic entity frames
- `memory_analogy` — single-op structural analogies (0 LLM tokens)
- `memory_assert_fact` — belief storage with automatic contradiction detection & $O(1)$ replacement
- `memory_forget` — surgical $O(1)$ episode or fact removal
- `memory_inspect` — inspect exactly which roles and values resonate inside a hologram
- `memory_stats` — RAM footprint, counts, and theoretical noise floor $\sigma = 1/\sqrt{D}$

---

## Architecture Overview

```text
src/holomem/
├── algebra.py      # Bipolar MAP, uint64 XOR+POPCNT, Holographic Prefix Cascade
├── encoders.py     # Identity, NGramTextEncoder, SimHashAdapter, Binarized RFF, DualChannel
├── adapters.py     # Built-in Ollama, OpenAI, FastEmbed & SentenceTransformers adapters
├── codebook.py     # Contiguous uint64 packed cleanup memory (1.25 KB/symbol)
├── resonator.py    # Gauss-Seidel annealed Resonator Network for multi-factor decoding
├── memory.py       # High-level Memory engine (episodes, analogies, beliefs, conflicts)
├── persistence.py  # Safe, pickle-free .npz snapshot persistence
├── visualizer.py   # Terminal ASCII & self-contained interactive HTML hologram visualizer
└── mcp_server.py   # Ready-to-use stdio MCP server (SDK v1 & v2 compatible)
```

---

## Interactive Playground (Try in 5 Seconds)

```bash
# 5-second guided live tour (built-in sample data)
PYTHONPATH=src python3 examples/interactive_demo.py --tour

# Interactive REPL (remember, query, fact, analogy, forget, inspect)
PYTHONPATH=src python3 examples/interactive_demo.py

# Or import any local CSV / JSON file directly into 1.25 KB holograms
PYTHONPATH=src python3 examples/interactive_demo.py --csv your_data.csv
```

## Running Tests

```bash
PYTHONPATH=src python3 -m pytest -v
```

## Roadmap

- **v0.1:** Pure Python + NumPy core, Semantic Bridge, Holographic Prefix Cascade, Resonator Network, $O(1)$ forgetting, `.npz` persistence, MCP server, reproducible CPU benchmarks.
- **v0.2 (Current):** Zero-dependency `Ollama` & `OpenAI` embedding adapters (+ `FastEmbed` & `SentenceTransformers`), interactive HTML & ASCII hologram visualizer, GitHub Actions CI & PyPI Trusted Publishing.
- **v0.3:** Optional drop-in Rust/SIMD (`PyO3`, AVX2/NEON) backend behind the exact same Python API for 10–50× throughput at multi-million episode scale.

## License

MIT — see [LICENSE](LICENSE).
