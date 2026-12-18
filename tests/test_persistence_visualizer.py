"""Unit tests for .npz snapshot persistence, inspection, and ASCII/HTML visualizers."""

from __future__ import annotations

from pathlib import Path

from holomem import Memory, random_bipolar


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
