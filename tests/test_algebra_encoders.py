"""Unit tests for Bipolar MAP algebra, packed uint64 isomorphism, encoders, and Resonator Network."""

from __future__ import annotations

import numpy as np
import pytest

from holomem import (
    Codebook,
    DualChannelEncoder,
    NGramTextEncoder,
    ResonatorNetwork,
    ScalarEncoder,
    SimHashAdapter,
    bind,
    bind_many,
    bind_packed,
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
