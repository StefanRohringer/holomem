"""Unit tests for role-bound queries, analogies, contradiction detection, forgetting, and sequences."""

from __future__ import annotations

from holomem import Memory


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
