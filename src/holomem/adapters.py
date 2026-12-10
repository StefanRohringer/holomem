"""Plug-and-play dense embedding adapters for holomem's SimHash semantic bridge.

All HTTP adapters (`OllamaEmbedding`, `OpenAIEmbedding`) rely strictly on the
Python standard library (`urllib.request`) — zero extra dependencies required.
Local model adapters (`FastEmbedEmbedding`, `SentenceTransformerEmbedding`)
import their respective libraries lazily on demand.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable

import numpy as np


def _validate_http_url(base_url: str) -> str:
    cleaned = base_url.strip().rstrip("/")
    parsed = urllib.parse.urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(
            f"base_url must be a valid http:// or https:// URL, got '{base_url}'."
        )
    return cleaned


class OllamaEmbedding:
    """Zero-dependency embedding adapter for a local Ollama server.

    Example:
        from holomem import Memory
        from holomem.adapters import OllamaEmbedding

        mem = Memory(embedding_fn=OllamaEmbedding(model="nomic-embed-text"))
    """

    def __init__(
        self,
        model: str = "nomic-embed-text",
        base_url: str = "http://localhost:11434",
        timeout: float = 30.0,
    ) -> None:
        self.model = model
        self.base_url = _validate_http_url(base_url)
        self.timeout = float(timeout)

    def __call__(self, text: str) -> np.ndarray:
        payload = json.dumps({"model": self.model, "input": text}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/embed",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            # Fallback to legacy Ollama /api/embeddings endpoint
            if exc.code == 404:
                return self._call_legacy(text)
            raise
        embeddings = data.get("embeddings")
        if embeddings and isinstance(embeddings[0], list):
            return np.asarray(embeddings[0], dtype=np.float32)
        if "embedding" in data:
            return np.asarray(data["embedding"], dtype=np.float32)
        raise RuntimeError(f"Unexpected Ollama response format: {list(data.keys())}")

    def _call_legacy(self, text: str) -> np.ndarray:
        payload = json.dumps({"model": self.model, "prompt": text}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/embeddings",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return np.asarray(data["embedding"], dtype=np.float32)


class OpenAIEmbedding:
    """Zero-dependency adapter for OpenAI or any OpenAI-compatible `/v1/embeddings` API.

    Works with OpenAI, Azure OpenAI, vLLM, LiteLLM, LM Studio, and OpenRouter.
    """

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        api_key: str | None = None,
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 30.0,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = _validate_http_url(base_url)
        self.timeout = float(timeout)

    def __call__(self, text: str) -> np.ndarray:
        if not self.api_key:
            raise RuntimeError(
                "OpenAIEmbedding requires `api_key` or the OPENAI_API_KEY environment variable."
            )
        payload = json.dumps({"model": self.model, "input": text}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/embeddings",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return np.asarray(data["data"][0]["embedding"], dtype=np.float32)


class FastEmbedEmbedding:
    """Local ONNX CPU embedding adapter via `fastembed` (`pip install fastembed`)."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:
            raise ImportError(
                "FastEmbedEmbedding requires `fastembed`. Install with `pip install fastembed`."
            ) from exc
        self.model_name = model_name
        self._model = TextEmbedding(model_name=model_name)

    def __call__(self, text: str) -> np.ndarray:
        vec = next(iter(self._model.embed([text])))
        return np.asarray(vec, dtype=np.float32)


class SentenceTransformerEmbedding:
    """Local embedding adapter via `sentence-transformers` (`pip install sentence-transformers`)."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", device: str = "cpu") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "SentenceTransformerEmbedding requires `sentence-transformers`. "
                "Install with `pip install sentence-transformers`."
            ) from exc
        self.model_name = model_name
        self._model = SentenceTransformer(model_name, device=device)

    def __call__(self, text: str) -> np.ndarray:
        vec = self._model.encode(text, normalize_embeddings=True)
        return np.asarray(vec, dtype=np.float32)


def cached_embedding(fn: Callable[[str], np.ndarray]) -> Callable[[str], np.ndarray]:
    """Wrap any embedding callable with an in-memory dictionary cache."""
    cache: dict[str, np.ndarray] = {}

    def _wrapped(text: str) -> np.ndarray:
        hit = cache.get(text)
        if hit is None:
            hit = np.asarray(fn(text), dtype=np.float32)
            cache[text] = hit
        return hit

    return _wrapped
