"""Core Bipolar MAP Vector Symbolic Architecture (VSA) algebra in pure NumPy.

Sign-to-bit convention for packed binary vectors:
    +1  <->  bit 0
    -1  <->  bit 1

Under this isomorphism, bipolar elementwise multiplication in {-1, +1} maps
EXACTLY to bitwise XOR in {0, 1}, and normalized dot-product similarity maps to:
    sim(p, q) = 1.0 - 2.0 * popcount(p XOR q) / dim
"""

from __future__ import annotations

import hashlib
from typing import Iterable

import numpy as np

DEFAULT_DIM: int = 10_240  # 160 * 64 bits = 1,280 bytes (1.25 KB) per packed vector

_HAS_BITWISE_COUNT: bool = hasattr(np, "bitwise_count")

# Precomputed 64 KB uint16 popcount lookup table (fits cleanly in L2 cache)
# used as a fast vectorized fallback on NumPy 1.x where np.bitwise_count is absent.
_POPCNT_U8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
_POPCNT_U16 = (
    _POPCNT_U8[np.arange(65536, dtype=np.uint16) & 0xFF]
    + _POPCNT_U8[np.arange(65536, dtype=np.uint16) >> 8]
).astype(np.uint8)


def validate_dim(dim: int) -> int:
    if dim <= 0 or dim % 64 != 0:
        raise ValueError(f"Hypervector dimension must be a positive multiple of 64, got {dim}.")
    return dim


def seed_from_key(key: str, salt: str = "holomem.v1") -> int:
    """Deterministic 64-bit integer seed derived from an arbitrary string key."""
    digest = hashlib.blake2b(f"{salt}:{key}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little", signed=False)


def random_bipolar(dim: int, key: str, salt: str = "holomem.v1") -> np.ndarray:
    """Generate a deterministic quasi-orthogonal bipolar vector in {-1, +1}^dim (int8)."""
    validate_dim(dim)
    rng = np.random.default_rng(seed_from_key(key, salt=salt))
    bits = rng.integers(0, 2, size=dim, dtype=np.int8)
    return (bits * 2 - 1).astype(np.int8)


def bind(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Bipolar elementwise multiplication (self-inverse: bind(a, a) == +1)."""
    return a * b


def unbind(composite: np.ndarray, key: np.ndarray) -> np.ndarray:
    """Inverse of bind (identical to bind in Bipolar MAP algebra)."""
    return composite * key


def bind_many(vectors: Iterable[np.ndarray]) -> np.ndarray:
    """Bind an iterable of hypervectors sequentially."""
    it = iter(vectors)
    try:
        acc = next(it).copy()
    except StopIteration as exc:
        raise ValueError("bind_many requires at least one vector.") from exc
    for vec in it:
        acc = acc * vec
    return acc


def bundle(vectors: Iterable[np.ndarray], weights: Iterable[float] | None = None) -> np.ndarray:
    """Linear superposition (returns float32 accumulator for lossless updates/subtraction)."""
    vecs = list(vectors)
    if not vecs:
        raise ValueError("bundle requires at least one vector.")
    if weights is None:
        acc = np.zeros(vecs[0].shape, dtype=np.float32)
        for v in vecs:
            acc += v
        return acc
    w_list = list(weights)
    if len(w_list) != len(vecs):
        raise ValueError(f"Expected {len(vecs)} weights, got {len(w_list)}.")
    acc = np.zeros(vecs[0].shape, dtype=np.float32)
    for v, w in zip(vecs, w_list):
        acc += float(w) * v
    return acc


def binarize(acc: np.ndarray, tie_seed: str | None = None) -> np.ndarray:
    """Project a real/integer accumulator into {-1, +1} (int8) with unbiased tie-breaking."""
    out = np.where(acc > 0, 1, np.where(acc < 0, -1, 0)).astype(np.int8)
    zeros = out == 0
    if np.any(zeros):
        if tie_seed is not None:
            tie = random_bipolar(acc.shape[-1], tie_seed, salt="holomem.tie")
            out[zeros] = tie[zeros]
        else:
            # Deterministic alternating pattern avoids systematic +1 bias
            idx = np.flatnonzero(zeros)
            out.ravel()[idx] = np.where((idx & 1) == 0, 1, -1).astype(np.int8)
    return out


def permute(v: np.ndarray, shifts: int = 1) -> np.ndarray:
    """Cyclic coordinate shift for sequence, time, and tree-depth encoding."""
    if shifts == 0:
        return v.copy()
    return np.roll(v, shifts, axis=-1)


def inverse_permute(v: np.ndarray, shifts: int = 1) -> np.ndarray:
    """Exact inverse of permute."""
    if shifts == 0:
        return v.copy()
    return np.roll(v, -shifts, axis=-1)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity in [-1, 1] between two 1D vectors (bipolar or accumulator)."""
    af = a.astype(np.float32, copy=False)
    bf = b.astype(np.float32, copy=False)
    na = float(np.linalg.norm(af))
    nb = float(np.linalg.norm(bf))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(af, bf) / (na * nb))


def pack_bipolar(v: np.ndarray) -> np.ndarray:
    """Pack {-1, +1} (or accumulator >= 0) into compact uint64 words (+1 -> 0, -1 -> 1).

    Supports both 1D (D,) -> (D//64,) and 2D (N, D) -> (N, D//64).
    """
    dim = v.shape[-1]
    validate_dim(dim)
    # bit 1 where value < 0 (representing -1), bit 0 where value >= 0 (representing +1)
    bits = (v < 0).astype(np.uint8)
    packed_u8 = np.packbits(bits, axis=-1, bitorder="little")
    # Ensure C-contiguous before viewing as uint64
    packed_u8 = np.ascontiguousarray(packed_u8)
    return packed_u8.view(np.uint64)


def unpack_bipolar(packed: np.ndarray) -> np.ndarray:
    """Unpack uint64 packed vectors back into int8 {-1, +1}."""
    packed_c = np.ascontiguousarray(packed)
    bits = np.unpackbits(packed_c.view(np.uint8), axis=-1, bitorder="little")
    return np.where(bits == 0, 1, -1).astype(np.int8)


def bind_packed(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact bipolar binding directly on uint64 packed vectors via bitwise XOR."""
    return np.bitwise_xor(a, b)


def _popcount_u64_rows(xor_arr: np.ndarray) -> np.ndarray:
    """Count total set bits per row of a 2D (N, W) uint64 array."""
    if _HAS_BITWISE_COUNT:
        return np.bitwise_count(xor_arr).sum(axis=1, dtype=np.int32)
    # Fast uint16 LUT path for NumPy 1.x (64 KB LUT stays resident in L2 cache)
    u16 = xor_arr.view(np.uint16)
    return _POPCNT_U16[u16].sum(axis=1, dtype=np.int32)


def hamming_similarity_batch(
    bank_packed: np.ndarray,
    query_packed: np.ndarray,
    dim: int | None = None,
    chunk_size: int = 8192,
) -> np.ndarray:
    """Compute bipolar cosine-equivalent similarity between (N, W) bank and (W,) query.

    Chunking keeps temporary XOR buffers compact in L2/L3 cache even for 100k+ entries.
    """
    if bank_packed.ndim != 2:
        raise ValueError(f"Expected 2D bank_packed (N, W), got shape {bank_packed.shape}.")
    n, words = bank_packed.shape
    if n == 0:
        return np.empty(0, dtype=np.float32)
    actual_dim = words * 64 if dim is None else dim
    inv_scale = np.float32(2.0 / actual_dim)

    if n <= chunk_size:
        xor = np.bitwise_xor(bank_packed, query_packed)
        dist = _popcount_u64_rows(xor)
        return (1.0 - dist * inv_scale).astype(np.float32)

    out = np.empty(n, dtype=np.float32)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        xor = np.bitwise_xor(bank_packed[start:end], query_packed)
        dist = _popcount_u64_rows(xor)
        out[start:end] = 1.0 - dist * inv_scale
    return out


DEFAULT_PREFIX_WORDS: int = 16  # 1,024-bit holographic Matryoshka prefix


def hamming_topk_cascade(
    bank_packed: np.ndarray,
    prefix_packed: np.ndarray,
    query_packed: np.ndarray,
    top_k: int,
    *,
    dim: int | None = None,
    active_mask: np.ndarray | None = None,
    coarse_factor: int = 16,
    min_coarse: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Two-stage Holographic Prefix Cascade (Zero-Training Matryoshka Filtering).

    Because every coordinate of a holographic vector carries i.i.d. signal, the first
    1,024 bits (16 uint64 words) act as a valid coarse hologram at ~10x less bandwidth.
    Stage 1 scans the 1,024-bit prefix bank to select top coarse candidates;
    Stage 2 verifies those candidates on all full D bits with exact Hamming similarity.

    Returns (indices, scores) sorted descending by exact full-dimension similarity.
    """
    n, words = bank_packed.shape
    if n == 0 or top_k <= 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)

    actual_dim = words * 64 if dim is None else dim
    k = min(int(top_k), n)
    p_words = prefix_packed.shape[1]

    if n <= max(512, min_coarse) or words < p_words * 2:
        sims = hamming_similarity_batch(bank_packed, query_packed, dim=actual_dim)
        if active_mask is not None:
            sims = np.where(active_mask, sims, -2.0)
        if k < n:
            top_idx = np.argpartition(sims, -k)[-k:]
            top_idx = top_idx[np.argsort(sims[top_idx])[::-1]]
        else:
            top_idx = np.argsort(sims)[::-1]
        return top_idx.astype(np.int64), sims[top_idx].astype(np.float32)

    # Stage 1: Fast 1,024-bit prefix distance scan (lower Hamming distance = higher similarity)
    q_prefix = query_packed[:p_words]
    coarse_k = min(n, max(min_coarse, k * coarse_factor))
    xor_p = np.bitwise_xor(prefix_packed, q_prefix)
    dist_p = _popcount_u64_rows(xor_p)
    if active_mask is not None:
        dist_p = np.where(active_mask, dist_p, p_words * 64 + 1)

    if coarse_k < n:
        cand_idx = np.argpartition(dist_p, coarse_k)[:coarse_k]
    else:
        cand_idx = np.arange(n, dtype=np.int64)

    # Stage 2: Exact full-dimension verification on coarse candidates
    exact_sims = hamming_similarity_batch(bank_packed[cand_idx], query_packed, dim=actual_dim)
    if active_mask is not None:
        exact_sims = np.where(active_mask[cand_idx], exact_sims, -2.0)

    order = np.argsort(exact_sims)[::-1][:k]
    return cand_idx[order].astype(np.int64), exact_sims[order].astype(np.float32)
