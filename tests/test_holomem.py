"""Comprehensive test suite for holomem mathematical invariants, Memory API, persistence, and MCP."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from holomem import (
    Codebook,
    DualChannelEncoder,
    Memory,
    NGramTextEncoder,
    ResonatorNetwork,
    ScalarEncoder,
    SimHashAdapter,
    binarize,
    bind,
    bind_many,
    bind_packed,
    bundle,
    cosine_similarity,
    hamming_similarity_batch,
    inverse_permute,
    pack_bipolar,
    permute,
    random_bipolar,
    unbind,
    unpack_bipolar,
)


def test_algebra_isomorphism_and_self_inverse() -> None:
    dim = 10_240
    a = random_bipolar(dim, "alpha")
    b = random_bipolar(dim, "beta")

    # Self-inverse binding
    bound = bind(a, b)
    assert np.array_equal(unbind(bound, b), a)
    assert np.array_equal(unbind(bound, a), b)
    assert abs(cosine_similarity(a, b)) < 0.05
    assert abs(cosine_similarity(bound, a)) < 0.05

    # Exact isomorphism between bipolar multiplication and packed uint64 XOR
    pa = pack_bipolar(a)
    pb = pack_bipolar(b)
    assert pa.nbytes == 1280  # Exactly 1.25 KB
    assert np.array_equal(unpack_bipolar(pa), a)
    assert np.array_equal(unpack_bipolar(bind_packed(pa, pb)), bound)

    # Batch Hamming similarity matches exact bipolar dot product
    bank = np.stack([pa, pb, bind_packed(pa, pb)], axis=0)
    sims = hamming_similarity_batch(bank, pa, dim=dim)
    assert sims[0] == pytest.approx(1.0, abs=1e-5)
    assert sims[1] == pytest.approx(cosine_similarity(a, b), abs=1e-5)
    assert sims[2] == pytest.approx(cosine_similarity(bound, a), abs=1e-5)


def test_permutation_invertibility_and_distributivity() -> None:
    a = random_bipolar(4096, "seq_a")
    b = random_bipolar(4096, "seq_b")
    assert np.array_equal(inverse_permute(permute(a, 7), 7), a)
    assert np.array_equal(permute(bind(a, b), 3), bind(permute(a, 3), permute(b, 3)))


def test_semantic_encoders_ngram_simhash_and_rff() -> None:
    # 1. Zero-dependency NGram encoder preserves morphological similarity
    ng = NGramTextEncoder(dim=10_240)
    v_invoice = ng.encode("invoice")
    v_invoices = ng.encode("invoices")
    v_airplane = ng.encode("airplane")
    assert cosine_similarity(v_invoice, v_invoices) > 0.35
    assert abs(cosine_similarity(v_invoice, v_airplane)) < 0.08

    # 2. SimHash adapter preserves dense cosine similarity monotonically
    rng = np.random.default_rng(7)
    base = rng.standard_normal(384).astype(np.float32)
    near = base + 0.25 * rng.standard_normal(384).astype(np.float32)
    far = rng.standard_normal(384).astype(np.float32)
    sh = SimHashAdapter(dim=10_240)
    h_base = sh.project(base)
    h_near = sh.project(near)
    h_far = sh.project(far)
    assert cosine_similarity(h_base, h_near) > 0.70
    assert abs(cosine_similarity(h_base, h_far)) < 0.12

    # 3. Continuous Binarized RFF preserves numeric proximity
    sc = ScalarEncoder(dim=10_240, default_scale=20.0)
    h50 = sc.encode(50.0)
    h52 = sc.encode(52.0)
    h500 = sc.encode(500.0)
    assert cosine_similarity(h50, h52) > 0.80
    assert abs(cosine_similarity(h50, h500)) < 0.12

    # 4. Dual-channel hybrid keeps identities distinct while sharing concept semantics
    dc = DualChannelEncoder(dim=10_240)
    alice = dc.encode_hybrid("Alice", "customer")
    bob = dc.encode_hybrid("Bob", "customer")
    concept = dc.encode_semantic("customer")
    assert cosine_similarity(alice, concept) > 0.20
    assert cosine_similarity(bob, concept) > 0.20
    assert cosine_similarity(alice, bob) < 0.40


def test_role_swap_immunity_and_fuzzy_numeric_query() -> None:
    mem = Memory()
    mem.remember(agent="Alice", action="paid", target="Bob", amount=50, date="2026-03")
    mem.remember(agent="Bob", action="paid", target="Alice", amount=900, date="2026-11")
    mem.remember(agent="Bob", action="paid", target="Charlie", amount=120, date="2026-03")

    # Role swap must never confuse Alice->Bob with Bob->Alice
    hits_a = mem.query(agent="Alice", action="paid", target="?")
    assert hits_a[0].value == "Bob"
    assert hits_a[0].score > 0.30

    hits_b = mem.query(agent="Bob", action="paid", amount=900, target="?")
    assert hits_b[0].value == "Alice"

    # Fuzzy numeric lookup: amount=52 should still retrieve the amount=50 episode!
    fuzzy = mem.query(action="paid", amount=52, agent="?")
    assert fuzzy[0].value == "Alice"


def test_zero_llm_kanerva_analogy() -> None:
    mem = Memory()
    mem.define("USA", currency="Dollar", capital="Washington", language="English")
    mem.define("Mexico", currency="Peso", capital="MexicoCity", language="Spanish")
    mem.define("Japan", currency="Yen", capital="Tokyo", language="Japanese")

    res1 = mem.analogy("USA", "Mexico", "Dollar")
    assert res1[0].value == "Peso"
    assert res1[0].score > 0.20

    res2 = mem.analogy("USA", "Japan", "Washington")
    assert res2[0].value == "Tokyo"
    assert res2[0].score > 0.20


def test_contradiction_detection_and_o1_surgical_forgetting() -> None:
    mem = Memory(auto_resolve_conflicts=True)

    r1 = mem.assert_fact("Alice", "city", "Munich")
    assert r1.stored and r1.conflict is None
    assert mem.get_fact("Alice", "city")[0].value == "Munich"

    # Second fact on another relation stays untouched
    mem.assert_fact("Alice", "role", "Engineer")

    # Conflicting update replaces Munich with Berlin in O(1)
    r2 = mem.assert_fact("Alice", "city", "Berlin")
    assert r2.stored
    assert r2.conflict is not None
    assert r2.conflict.old_value == "Munich"
    assert r2.conflict.new_value == "Berlin"
    assert r2.conflict.resolved is True

    # Stale belief "Munich" must have ZERO resonance left!
    city_hits = mem.get_fact("Alice", "city", top_k=5, threshold=0.05)
    assert city_hits[0].value == "Berlin"
    assert all(h.value != "Munich" for h in city_hits)
    # Other relation must remain intact
    assert mem.get_fact("Alice", "role")[0].value == "Engineer"

    # Explicit O(1) surgical forgetting
    forgotten = mem.forget_fact("Alice", "city")
    assert forgotten == "Berlin"
    assert mem.get_fact("Alice", "city", threshold=0.08) == []
    assert mem.get_fact("Alice", "role")[0].value == "Engineer"


def test_sequence_encoding_and_decoding() -> None:
    mem = Memory()
    seq_id = mem.remember_sequence(["plan", "code", "test", "ship"])
    assert mem.query_sequence(seq_id, 0)[0].value == "plan"
    assert mem.query_sequence(seq_id, 2)[0].value == "test"
    assert mem.query_sequence(seq_id, 3)[0].value == "ship"


def test_resonator_three_factor_factorization() -> None:
    dim = 10_240
    cb_user = Codebook(dim=dim)
    cb_topic = Codebook(dim=dim)
    cb_month = Codebook(dim=dim)

    for i in range(40):
        cb_user.add(f"user_{i}", random_bipolar(dim, f"u:{i}"))
        cb_topic.add(f"topic_{i}", random_bipolar(dim, f"t:{i}"))
        cb_month.add(f"month_{i}", random_bipolar(dim, f"m:{i}"))

    # 40 * 40 * 40 = 64,000 combinations — solved without brute force!
    composite = bind_many(
        [
            cb_user.get_bipolar("user_17"),
            cb_topic.get_bipolar("topic_29"),
            cb_month.get_bipolar("month_5"),
        ]
    )
    res = ResonatorNetwork({"user": cb_user, "topic": cb_topic, "month": cb_month}).factorize(composite)
    assert res.converged is True
    assert res.factors == {"user": "user_17", "topic": "topic_29", "month": "month_5"}
    assert res.reconstruction_similarity > 0.95


def test_inspect_and_snapshot_persistence(tmp_path: Path) -> None:
    mem = Memory()
    eid = mem.remember(agent="Alice", action="deployed", target="holomem", mutable=True)
    mem.define("Germany", capital="Berlin", currency="Euro")
    mem.assert_fact("Alice", "team", "Core")

    inspected = mem.inspect(eid)
    assert inspected["agent"][0][0] == "Alice"
    assert inspected["target"][0][0] == "holomem"

    snap_file = mem.save(tmp_path / "state.npz")
    assert snap_file.exists()

    restored = Memory.load(snap_file)
    assert restored.query(agent="Alice", action="deployed", target="?")[0].value == "holomem"
    assert restored.get_fact("Alice", "team")[0].value == "Core"
    assert restored.inspect("Germany")["capital"][0][0] == "Berlin"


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


def test_hologram_visualizer_ascii_and_html(tmp_path: Path) -> None:
    from holomem import build_visualization_data, export_html_visualizer, render_ascii_hologram

    data = build_visualization_data()
    assert data["dim"] == 10_240
    assert data["bytes_per_vector"] == 1280
    assert data["episode"]["spectrum"][0]["label"] == "Bob"
    assert data["analogy"]["spectrum"][0]["label"] == "Yen"
    assert data["forgetting"]["conflict_detected"] is True
    assert data["forgetting"]["after_spectrum"][0]["label"] == "Berlin"

    ascii_art = render_ascii_hologram(random_bipolar(10_240, "viz"), width=32, rows=4)
    assert len(ascii_art.splitlines()) == 4

    out_html = export_html_visualizer(tmp_path / "viz.html")
    assert out_html.exists()
    html_text = out_html.read_text(encoding="utf-8")
    assert "holomem — Interactive Hologram Visualizer" in html_text
    assert "USA ⊗ Japan ⊗ Dollar" in html_text

    # Security: untrusted labels containing </script> or HTML must be escaped
    xss_mem = Memory()
    xss_mem.remember(agent="Alice", target="</script><img src=x onerror=alert(1)>")
    xss_html = export_html_visualizer(tmp_path / "xss.html", mem=xss_mem).read_text(encoding="utf-8")
    assert "</script><img" not in xss_html
    assert "\\u003c/script\\u003e" in xss_html

    # Edge case: empty Memory must not crash visualizer
    empty_data = build_visualization_data(Memory())
    assert empty_data["episode"]["id"] is None
