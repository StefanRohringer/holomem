"""Unit tests for MCP server construction and embedding adapter configuration/security."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest


def test_mcp_server_creation(tmp_path: Path) -> None:
    from holomem.mcp_server import create_mcp_server

    server, mem = create_mcp_server(snapshot_path=tmp_path / "mcp_mem.npz")
    assert server is not None
    assert mem.stats()["dim"] == 10_240


def test_embedding_adapters_and_caching(monkeypatch: pytest.MonkeyPatch) -> None:
    from holomem import OllamaEmbedding, OpenAIEmbedding, cached_embedding

    calls = {"n": 0}

    def fake_embed(text: str) -> np.ndarray:
        calls["n"] += 1
        rng = np.random.default_rng(abs(hash(text)) % (2**32))
        return rng.standard_normal(128).astype(np.float32)

    cached = cached_embedding(fake_embed)
    v1 = cached("billing issue")
    v2 = cached("billing issue")
    assert calls["n"] == 1
    assert np.array_equal(v1, v2)

    # Verify adapter configuration & missing API key guard
    ollama = OllamaEmbedding(model="nomic-embed-text", base_url="http://localhost:11434/")
    assert ollama.base_url == "http://localhost:11434"

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    openai = OpenAIEmbedding(api_key="")
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        openai("hello")

    # Security: block non-HTTP(S) schemes (e.g. file:// SSRF)
    with pytest.raises(ValueError, match="http://"):
        OllamaEmbedding(base_url="file:///etc/passwd")
    with pytest.raises(ValueError, match="http://"):
        OpenAIEmbedding(api_key="test", base_url="ftp://example.com")
