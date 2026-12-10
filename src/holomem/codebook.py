"""Fast packed associative cleanup memory (Codebook) in pure NumPy.

Each registered concept/symbol occupies only dim/8 bytes (1.25 KB at D=10,240)
in a contiguous uint64 matrix for cache-friendly XOR + POPCNT cleanup.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np

from .algebra import (
    DEFAULT_DIM,
    DEFAULT_PREFIX_WORDS,
    hamming_topk_cascade,
    pack_bipolar,
    unpack_bipolar,
    validate_dim,
)


class Codebook:
    """Contiguous uint64 packed cleanup memory with 1,024-bit Holographic Prefix Cascade."""

    def __init__(self, dim: int = DEFAULT_DIM, initial_capacity: int = 256) -> None:
        self.dim = validate_dim(dim)
        self.words = self.dim // 64
        self.prefix_words = min(DEFAULT_PREFIX_WORDS, self.words)
        self._capacity = max(16, int(initial_capacity))
        self._packed = np.empty((self._capacity, self.words), dtype=np.uint64)
        self._prefix = np.empty((self._capacity, self.prefix_words), dtype=np.uint64)
        self._labels: list[str] = []
        self._index: dict[str, int] = {}

    def __len__(self) -> int:
        return len(self._labels)

    def __contains__(self, label: str) -> bool:
        return label in self._index

    @property
    def labels(self) -> list[str]:
        return list(self._labels)

    @property
    def memory_bytes(self) -> int:
        return len(self._labels) * self.words * 8

    def _ensure_capacity(self, needed: int) -> None:
        if needed <= self._capacity:
            return
        new_cap = self._capacity
        while new_cap < needed:
            new_cap *= 2
        grown = np.empty((new_cap, self.words), dtype=np.uint64)
        grown_p = np.empty((new_cap, self.prefix_words), dtype=np.uint64)
        n = len(self._labels)
        grown[:n] = self._packed[:n]
        grown_p[:n] = self._prefix[:n]
        self._packed = grown
        self._prefix = grown_p
        self._capacity = new_cap

    def add(self, label: str, vec: np.ndarray, overwrite: bool = False) -> int:
        """Register a label and its hypervector (bipolar int8/float32 or packed uint64)."""
        packed = vec if vec.dtype == np.uint64 else pack_bipolar(vec)
        if packed.shape != (self.words,):
            raise ValueError(f"Expected packed shape ({self.words},), got {packed.shape}.")
        existing = self._index.get(label)
        if existing is not None:
            if overwrite:
                self._packed[existing] = packed
                self._prefix[existing] = packed[: self.prefix_words]
            return existing
        idx = len(self._labels)
        self._ensure_capacity(idx + 1)
        self._packed[idx] = packed
        self._prefix[idx] = packed[: self.prefix_words]
        self._labels.append(label)
        self._index[label] = idx
        return idx

    def get_packed(self, label: str) -> np.ndarray:
        return self._packed[self._index[label]]

    def get_bipolar(self, label: str) -> np.ndarray:
        return unpack_bipolar(self.get_packed(label))

    def all_packed(self) -> np.ndarray:
        return self._packed[: len(self._labels)]

    def all_bipolar(self) -> np.ndarray:
        if not self._labels:
            return np.empty((0, self.dim), dtype=np.int8)
        return unpack_bipolar(self.all_packed())

    def cleanup(
        self,
        query: np.ndarray,
        top_k: int = 5,
        threshold: float = 0.05,
        exclude: Iterable[str] | None = None,
    ) -> list[tuple[str, float]]:
        """Find top-k labels whose hypervectors resonate with query above threshold."""
        n = len(self._labels)
        if n == 0 or top_k <= 0:
            return []
        q_packed = query if query.dtype == np.uint64 else pack_bipolar(query)
        exclude_set = set(exclude) if exclude else set()
        fetch_k = min(n, top_k + len(exclude_set))

        top_idx, top_sims = hamming_topk_cascade(
            self._packed[:n],
            self._prefix[:n],
            q_packed,
            fetch_k,
            dim=self.dim,
        )

        results: list[tuple[str, float]] = []
        for idx, sc in zip(top_idx, top_sims):
            score = float(sc)
            if score < threshold:
                break
            lbl = self._labels[int(idx)]
            if lbl in exclude_set:
                continue
            results.append((lbl, score))
            if len(results) >= top_k:
                break
        return results

    def snapshot(self) -> tuple[list[str], np.ndarray]:
        return list(self._labels), self.all_packed().copy()

    @classmethod
    def from_snapshot(cls, dim: int, labels: list[str], packed: np.ndarray) -> "Codebook":
        cb = cls(dim=dim, initial_capacity=max(16, len(labels)))
        if labels:
            n = len(labels)
            cb._packed[:n] = packed
            cb._prefix[:n] = packed[:, : cb.prefix_words]
            cb._labels = list(labels)
            cb._index = {lbl: i for i, lbl in enumerate(labels)}
        return cb
