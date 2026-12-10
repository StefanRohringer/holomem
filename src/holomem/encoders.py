"""Semantic Bridge Encoders: map identities, text, dense embeddings, numbers, and dates
into a single shared bipolar hyperdimensional space {-1, +1}^D.
"""

from __future__ import annotations

import datetime as dt
import re
from typing import Any, Callable

import numpy as np

from .algebra import (
    DEFAULT_DIM,
    binarize,
    bundle,
    permute,
    random_bipolar,
    seed_from_key,
    validate_dim,
)

_TOKEN_RE = re.compile(r"[a-zA-Z0-9äöüÄÖÜß_]+")
_ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{2})(?:-(\d{2}))?$")


def try_parse_date_days(value: str) -> float | None:
    """Parse YYYY-MM or YYYY-MM-DD strings into continuous days since 2000-01-01."""
    m = _ISO_DATE_RE.match(value.strip())
    if not m:
        return None
    year = int(m.group(1))
    month = int(m.group(2))
    day = int(m.group(3)) if m.group(3) else 15
    try:
        d = dt.date(year, month, day)
    except ValueError:
        return None
    return float((d - dt.date(2000, 1, 1)).days)


class IdentityEncoder:
    """Maps discrete symbols/IDs to deterministic quasi-orthogonal bipolar hypervectors."""

    def __init__(self, dim: int = DEFAULT_DIM, salt: str = "holomem.id") -> None:
        self.dim = validate_dim(dim)
        self.salt = salt
        self._cache: dict[str, np.ndarray] = {}

    def encode(self, symbol: str) -> np.ndarray:
        vec = self._cache.get(symbol)
        if vec is None:
            vec = random_bipolar(self.dim, symbol, salt=self.salt)
            self._cache[symbol] = vec
        return vec


class NGramTextEncoder:
    """Zero-dependency offline semantic text encoder using char n-grams + word tokens.

    Preserves morphological similarity (stems, inflections, typos, shared words)
    without requiring any downloaded ML models or GPUs.
    """

    def __init__(self, dim: int = DEFAULT_DIM, ngram_sizes: tuple[int, ...] = (3, 4)) -> None:
        self.dim = validate_dim(dim)
        self.ngram_sizes = ngram_sizes
        self._gram_cache: dict[str, np.ndarray] = {}
        self._word_cache: dict[str, np.ndarray] = {}

    def _gram_vec(self, gram: str) -> np.ndarray:
        vec = self._gram_cache.get(gram)
        if vec is None:
            vec = random_bipolar(self.dim, gram, salt="holomem.ngram")
            self._gram_cache[gram] = vec
        return vec

    def _word_vec(self, word: str) -> np.ndarray:
        vec = self._word_cache.get(word)
        if vec is not None:
            return vec
        acc = np.zeros(self.dim, dtype=np.float32)
        # Lightweight whole-word anchor keeps exact matches crisp while letting shared n-grams shine
        acc += 0.5 * random_bipolar(self.dim, word, salt="holomem.word")
        padded = f"<{word}>"
        for n in self.ngram_sizes:
            if len(padded) >= n:
                for i in range(len(padded) - n + 1):
                    acc += self._gram_vec(padded[i : i + n])
        vec = binarize(acc, tie_seed=f"word:{word}")
        self._word_cache[word] = vec
        return vec

    def encode(self, text: str, preserve_order: bool = False) -> np.ndarray:
        tokens = [t.lower() for t in _TOKEN_RE.findall(text)]
        if not tokens:
            return random_bipolar(self.dim, text, salt="holomem.raw")
        if len(tokens) == 1:
            return self._word_vec(tokens[0])
        acc = np.zeros(self.dim, dtype=np.float32)
        for pos, tok in enumerate(tokens):
            wv = self._word_vec(tok)
            if preserve_order:
                acc += permute(wv, pos)
            else:
                acc += wv
                # Add lightweight local bigram binding so word order still nudges similarity
                if pos > 0:
                    prev = self._word_vec(tokens[pos - 1])
                    acc += 0.35 * (permute(prev, 1) * wv)
        return binarize(acc, tie_seed=f"text:{text}")


class SimHashAdapter:
    """Projects any external dense embedding e in R^d into {-1, +1}^D via Signed Random Projection.

    By Charikar's theorem:
        E[dot(h(e1), h(e2)) / D] = 1 - (2 / pi) * arccos(cos(e1, e2))
    so semantic similarity is monotonically preserved while unlocking full VSA algebra.
    """

    def __init__(
        self,
        embedding_fn: Callable[[str], np.ndarray] | None = None,
        dim: int = DEFAULT_DIM,
        salt: str = "holomem.simhash",
    ) -> None:
        self.dim = validate_dim(dim)
        self.embedding_fn = embedding_fn
        self.salt = salt
        self._projections: dict[int, np.ndarray] = {}
        self._text_cache: dict[str, np.ndarray] = {}

    def _projection_matrix(self, input_dim: int) -> np.ndarray:
        proj = self._projections.get(input_dim)
        if proj is None:
            rng = np.random.default_rng(seed_from_key(f"proj:{input_dim}:{self.dim}", salt=self.salt))
            proj = rng.standard_normal(size=(self.dim, input_dim)).astype(np.float32)
            self._projections[input_dim] = proj
        return proj

    def project(self, dense_vec: np.ndarray, tie_seed: str | None = None) -> np.ndarray:
        vec = np.asarray(dense_vec, dtype=np.float32).ravel()
        if vec.size == 0:
            raise ValueError("Cannot project an empty embedding vector.")
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec = vec / norm
        proj = self._projection_matrix(vec.size)
        projected = proj @ vec
        return binarize(projected, tie_seed=tie_seed)

    def encode_text(self, text: str) -> np.ndarray:
        if self.embedding_fn is None:
            raise RuntimeError("SimHashAdapter was initialized without an embedding_fn.")
        cached = self._text_cache.get(text)
        if cached is not None:
            return cached
        dense = self.embedding_fn(text)
        hv = self.project(dense, tie_seed=f"simhash:{text}")
        self._text_cache[text] = hv
        return hv


class ScalarEncoder:
    """Continuous numeric & temporal encoder using Binarized Random Fourier Features (RFF).

    Maps real numbers x to:
        h(x) = sgn(cos((omega / scale) * x + b)) in {-1, +1}^D
    preserving smooth locality (nearby values yield high similarity, distant values ~0).
    """

    def __init__(self, dim: int = DEFAULT_DIM, default_scale: float = 10.0) -> None:
        self.dim = validate_dim(dim)
        self.default_scale = float(default_scale)
        self._params: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}

    def _get_params(self, channel: str, scale: float | None = None) -> tuple[np.ndarray, np.ndarray, float]:
        key = f"{channel}:{scale if scale is not None else self.default_scale}"
        params = self._params.get(key)
        if params is None:
            actual_scale = float(scale if scale is not None else self.default_scale)
            if actual_scale <= 0.0:
                raise ValueError(f"ScalarEncoder scale must be > 0, got {actual_scale}.")
            rng = np.random.default_rng(seed_from_key(f"rff:{channel}", salt="holomem.rff"))
            omega = rng.standard_normal(size=self.dim).astype(np.float32)
            bias = rng.uniform(0.0, 2.0 * np.pi, size=self.dim).astype(np.float32)
            params = (omega, bias, actual_scale)
            self._params[key] = params
        return params

    def encode(self, value: float, channel: str = "number", scale: float | None = None) -> np.ndarray:
        omega, bias, actual_scale = self._get_params(channel, scale=scale)
        phases = (omega / actual_scale) * np.float32(value) + bias
        return binarize(np.cos(phases), tie_seed=f"rff:{channel}:{value}")


class DualChannelEncoder:
    """Unified semantic + identity + continuous encoder for holomem.

    - Roles: pure orthogonal identity vectors (zero cross-role bleed).
    - Exact entities / IDs: pure orthogonal identity vectors (prevents Alice/Bob confusion).
    - Semantic concepts / phrases: SimHash(embedding_fn) if configured, else NGramTextEncoder.
    - Hybrid entities: weighted combination of identity + semantic concept/type.
    - Numbers & ISO dates: Binarized RFF continuous vectors (fuzzy numeric/date proximity).
    """

    def __init__(
        self,
        dim: int = DEFAULT_DIM,
        embedding_fn: Callable[[str], np.ndarray] | None = None,
        number_scale: float = 25.0,
        date_scale_days: float = 45.0,
    ) -> None:
        self.dim = validate_dim(dim)
        self.identity = IdentityEncoder(dim=dim, salt="holomem.entity")
        self.roles = IdentityEncoder(dim=dim, salt="holomem.role")
        self.ngram = NGramTextEncoder(dim=dim)
        self.simhash = SimHashAdapter(embedding_fn=embedding_fn, dim=dim) if embedding_fn is not None else None
        self.scalar = ScalarEncoder(dim=dim, default_scale=number_scale)
        self.number_scale = float(number_scale)
        self.date_scale_days = float(date_scale_days)

    def encode_role(self, role: str) -> np.ndarray:
        return self.roles.encode(role.strip().lower())

    def encode_semantic(self, text: str) -> np.ndarray:
        if self.simhash is not None:
            return self.simhash.encode_text(text)
        return self.ngram.encode(text)

    def encode_hybrid(
        self,
        entity_name: str,
        concept: str,
        id_weight: float = 0.72,
        sem_weight: float = 0.28,
    ) -> np.ndarray:
        """Blend orthogonal entity identity with semantic category via coordinate thinning.

        For two bipolar vectors, linear thresholding `sgn(w1*a + w2*b)` with w1 > w2
        would collapse completely to `a`. Coordinate-level deterministic mixing instead
        preserves exact expected similarities:
            E[sim(h, v_id)]  = w_id
            E[sim(h, v_sem)] = w_sem
            E[sim(h(A), h(B))] = w_sem^2  (for distinct A, B sharing the same concept)
        """
        total = float(id_weight) + float(sem_weight)
        if total <= 0.0:
            raise ValueError("id_weight + sem_weight must be > 0.")
        p_id = float(id_weight) / total
        v_id = self.identity.encode(entity_name)
        v_sem = self.encode_semantic(concept)
        rng = np.random.default_rng(seed_from_key(f"hybrid:{entity_name}:{concept}", salt="holomem.mix"))
        mask = rng.random(self.dim) < p_id
        return np.where(mask, v_id, v_sem).astype(np.int8)

    def encode_value(
        self,
        value: Any,
        *,
        role: str = "value",
        semantic: bool = False,
        scale: float | None = None,
    ) -> tuple[np.ndarray, str]:
        """Encode any Python primitive into (bipolar_vec, canonical_label)."""
        if isinstance(value, bool):
            label = "true" if value else "false"
            return self.identity.encode(label), label

        if isinstance(value, (int, float)):
            label = str(value)
            vec = self.scalar.encode(
                float(value),
                channel=f"num:{role}",
                scale=scale if scale is not None else self.number_scale,
            )
            return vec, label

        text = str(value).strip()
        if not semantic:
            date_days = try_parse_date_days(text)
            if date_days is not None:
                vec = self.scalar.encode(
                    date_days,
                    channel=f"date:{role}",
                    scale=scale if scale is not None else self.date_scale_days,
                )
                return vec, text
            return self.identity.encode(text), text

        return self.encode_semantic(text), text
