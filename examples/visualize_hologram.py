"""Generate and preview the interactive holomem hologram visualizer (Terminal + HTML).

Usage:
    PYTHONPATH=src python3 examples/visualize_hologram.py --out hologram_viz.html
"""

from __future__ import annotations

import argparse
from pathlib import Path

from holomem import Memory
from holomem.visualizer import export_html_visualizer, render_ascii_hologram


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize holomem 1.25 KB holograms.")
    parser.add_argument("--out", type=Path, default=Path("holomem_visualizer.html"), help="HTML output path.")
    args = parser.parse_args()

    mem = Memory()
    mem.remember(agent="Alice", action="paid", target="Bob", amount=50, date="2026-03")
    mem.remember(agent="Bob", action="paid", target="Alice", amount=900, date="2026-11")
    mem.define("USA", currency="Dollar", capital="Washington", language="English")
    mem.define("Japan", currency="Yen", capital="Tokyo", language="Japanese")
    mem.define("Mexico", currency="Peso", capital="MexicoCity", language="Spanish")
    mem.assert_fact("Alice", "city", "Munich")
    mem.assert_fact("Alice", "role", "Engineer")

    print("1.25 KB Hologram preview for ep:1 (first 1,024 bits):")
    print(render_ascii_hologram(mem._ep_packed[0], width=64, rows=8))

    out_path = export_html_visualizer(args.out, mem=mem)
    print(f"\nInteractive HTML visualizer written to: {out_path.resolve()}")


if __name__ == "__main__":
    main()
