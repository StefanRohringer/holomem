"""Interactive holomem playground: try built-in sample data, custom facts, or CSV/JSON imports.

Usage:
    PYTHONPATH=src python3 examples/interactive_demo.py          # Interactive REPL
    PYTHONPATH=src python3 examples/interactive_demo.py --tour   # 5-second live tour
    PYTHONPATH=src python3 examples/interactive_demo.py --csv data.csv
    PYTHONPATH=src python3 examples/interactive_demo.py --json data.json
"""

from __future__ import annotations

import argparse
import csv
import json
import shlex
import time
from pathlib import Path
from typing import Any

from holomem import Memory


def _parse_value(raw: str) -> Any:
    raw = raw.strip()
    if raw == "?":
        return "?"
    try:
        if "." in raw:
            return float(raw)
        return int(raw)
    except ValueError:
        return raw


def _parse_kv_pairs(tokens: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for tok in tokens:
        if "=" not in tok:
            raise ValueError(f"Expected key=value, got: '{tok}'")
        k, v = tok.split("=", 1)
        out[k.strip()] = _parse_value(v)
    return out


def load_sample_data(mem: Memory) -> None:
    """Populate holomem with built-in sample scenarios (zero downloads required)."""
    # 1. Role-swappable transaction & dependency episodes
    episodes = [
        dict(agent="Alice", action="paid", target="Bob", amount=50, date="2026-03"),
        dict(agent="Bob", action="paid", target="Alice", amount=900, date="2026-11"),
        dict(agent="Bob", action="paid", target="Charlie", amount=120, date="2026-03"),
        dict(agent="AuthService", action="blocks", target="BillingAPI", priority=1, date="2026-04"),
        dict(agent="BillingAPI", action="blocks", target="InvoiceWorker", priority=2, date="2026-04"),
    ]
    for ep in episodes:
        mem.remember(ep)

    # 2. Structured entity frames for zero-LLM analogies
    mem.define("USA", currency="Dollar", capital="Washington", language="English")
    mem.define("Mexico", currency="Peso", capital="MexicoCity", language="Spanish")
    mem.define("Japan", currency="Yen", capital="Tokyo", language="Japanese")
    mem.define("Germany", currency="Euro", capital="Berlin", language="German")

    # 3. Beliefs for contradiction detection & O(1) surgical forgetting
    mem.assert_fact("Alice", "city", "Munich")
    mem.assert_fact("Alice", "role", "Engineer")
    mem.assert_fact("Bob", "city", "Hamburg")


def import_csv(mem: Memory, csv_path: Path) -> int:
    count = 0
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cleaned = {
                k.strip(): _parse_value(v)
                for k, v in row.items()
                if k and v is not None and v.strip() != ""
            }
            if cleaned:
                mem.remember(cleaned)
                count += 1
    return count


def import_json(mem: Memory, json_path: Path) -> int:
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    items = raw if isinstance(raw, list) else [raw]
    count = 0
    for item in items:
        if isinstance(item, dict):
            cleaned = {str(k): v for k, v in item.items() if isinstance(v, (str, int, float, bool))}
            if cleaned:
                mem.remember(cleaned)
                count += 1
    return count


def run_tour() -> None:
    print("=" * 68)
    print(" holomem — Live Tour (0 GPU, 0 Internet, 0 LLM Tokens)")
    print("=" * 68)
    mem = Memory()
    load_sample_data(mem)

    print("\n1) Role-swap immunity (Alice -> Bob vs. Bob -> Alice):")
    t0 = time.perf_counter()
    h1 = mem.query(agent="Alice", action="paid", target="?")
    dt = (time.perf_counter() - t0) * 1000
    print(f"   Query: Who did Alice pay?           -> {h1[0].value} (score={h1[0].score:.2f}, {dt:.2f} ms)")

    h2 = mem.query(agent="Bob", action="paid", amount=900, target="?")
    print(f"   Query: Who did Bob pay 900 to?      -> {h2[0].value} (score={h2[0].score:.2f})")

    print("\n2) Fuzzy numeric retrieval (Binarized RFF: query ~52 matches stored 50):")
    h3 = mem.query(action="paid", amount=52, agent="?")
    print(f"   Query: Who paid around 52?          -> {h3[0].value} (score={h3[0].score:.2f})")

    print("\n3) Zero-LLM Kanerva analogy in 1 algebraic operation:")
    t0 = time.perf_counter()
    ana = mem.analogy("USA", "Japan", "Dollar")
    dt_us = (time.perf_counter() - t0) * 1e6
    print(f"   What is the 'Dollar' of Japan?      -> {ana[0].value} (score={ana[0].score:.2f}, {dt_us:.0f} us, 0 tokens)")

    ana2 = mem.analogy("Germany", "Mexico", "Berlin")
    print(f"   What is the 'Berlin' of Mexico?     -> {ana2[0].value} (score={ana2[0].score:.2f})")

    print("\n4) Automatic contradiction detection & O(1) surgical forgetting:")
    print(f"   Before: Alice city = {mem.get_fact('Alice', 'city')[0].value}")
    res = mem.assert_fact("Alice", "city", "Berlin")
    assert res.conflict is not None
    print(f"   Update to Berlin -> conflict resolved! Replaced '{res.conflict.old_value}' in O(1).")
    hits_after = mem.get_fact("Alice", "city", top_k=3, threshold=0.05)
    print(f"   After:  {[(h.value, round(h.score, 2)) for h in hits_after]}  (zero stale residue!)")
    print(f"   Unrelated fact preserved: Alice role = {mem.get_fact('Alice', 'role')[0].value}")

    print("\n5) Transparent inspection of 1.25 KB hologram 'ep:1':")
    print(f"   inspect('ep:1') -> { {k: v[0][0] for k, v in mem.inspect('ep:1').items()} }")

    st = mem.stats()
    print(f"\nTotal footprint: {st['episode_bank_mb']} MB episode bank | {st['bytes_per_packed_vector']} bytes/vector")
    print("=" * 68)


def run_repl(mem: Memory, snapshot_path: Path | None) -> None:
    print("=" * 68)
    print(" holomem Interactive Playground (type 'help' or 'quit')")
    print("=" * 68)
    print("Example commands:")
    print("  remember agent=Alex action=bought target=Laptop amount=1200")
    print("  query agent=Alex target=?")
    print("  fact Alice city Cologne")
    print("  analogy USA Japan Dollar")
    print("  forget Alice city")
    print("  inspect ep:1   |   stats   |   samples   |   quit")
    print()

    while True:
        try:
            line = input("holomem> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not line:
            continue
        try:
            parts = shlex.split(line)
        except ValueError as err:
            print(f"Parse error: {err}")
            continue

        cmd, args = parts[0].lower(), parts[1:]
        try:
            if cmd in ("quit", "exit"):
                if snapshot_path:
                    mem.save(snapshot_path)
                    print(f"Saved snapshot to {snapshot_path}")
                break
            elif cmd == "help":
                print("Commands: remember k=v..., query k=v... k2=?, fact <subject> <relation> <value>,")
                print("          analogy <source> <target> <query>, forget <ep_id | subject relation>,")
                print("          inspect <id>, import_csv <path>, samples, stats, save <path.npz>, quit")
            elif cmd == "samples":
                load_sample_data(mem)
                print("Loaded sample data (ep:1..ep:5, frames USA/Mexico/Japan/Germany, beliefs Alice/Bob).")
            elif cmd == "remember":
                eid = mem.remember(_parse_kv_pairs(args))
                print(f"Stored as {eid} (1.25 KB hologram).")
            elif cmd == "query":
                hits = mem.query(_parse_kv_pairs(args))
                if not hits:
                    print("No matches above threshold.")
                for h in hits:
                    print(f"  -> {h.value}  (score={h.score:.3f}, episode={h.episode_id})")
            elif cmd == "fact":
                if len(args) < 3:
                    print("Usage: fact <subject> <relation> <value>")
                    continue
                res = mem.assert_fact(args[0], args[1], _parse_value(" ".join(args[2:])))
                if res.conflict:
                    print(f"Conflict auto-resolved: '{res.conflict.old_value}' -> '{res.value}'")
                else:
                    print(f"Stored belief: ({res.subject}, {res.relation}, {res.value})")
            elif cmd == "analogy":
                if len(args) != 3:
                    print("Usage: analogy <source> <target> <query>  (e.g. analogy USA Japan Dollar)")
                    continue
                hits = mem.analogy(args[0], args[1], args[2], top_k=3)
                for h in hits:
                    print(f"  -> {h.value}  (score={h.score:.3f})")
            elif cmd == "forget":
                if len(args) == 1:
                    ok = mem.forget_episode(args[0])
                    print(f"Forgot episode {args[0]}: {ok}")
                elif len(args) == 2:
                    old = mem.forget_fact(args[0], args[1])
                    print(f"Forgot belief: {old}")
                else:
                    print("Usage: forget <episode_id>  OR  forget <subject> <relation>")
            elif cmd == "inspect":
                if len(args) != 1:
                    print("Usage: inspect <episode_id or entity>")
                    continue
                dec = mem.inspect(args[0])
                for r, vals in dec.items():
                    print(f"  {r}: {[(v, round(s, 3)) for v, s in vals]}")
            elif cmd == "import_csv":
                n = import_csv(mem, Path(args[0]))
                print(f"Imported {n} rows from {args[0]} as 1.25 KB holograms.")
            elif cmd == "save":
                p = mem.save(args[0])
                print(f"Saved snapshot to {p}")
            elif cmd == "stats":
                for k, v in mem.stats().items():
                    print(f"  {k}: {v}")
            else:
                print(f"Unknown command '{cmd}'. Type 'help'.")
        except Exception as exc:
            print(f"Error: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive holomem playground")
    parser.add_argument("--tour", action="store_true", help="Run the 5-second live feature tour.")
    parser.add_argument("--csv", type=Path, help="Import rows from a CSV file into holomem.")
    parser.add_argument("--json", type=Path, help="Import records from a JSON file into holomem.")
    parser.add_argument("--snapshot", type=Path, help="Auto-load and auto-save a .npz snapshot.")
    args = parser.parse_args()

    if args.tour:
        run_tour()
        return

    mem = Memory.load(args.snapshot) if (args.snapshot and args.snapshot.exists()) else Memory()
    if args.csv:
        n = import_csv(mem, args.csv)
        print(f"Imported {n} rows from {args.csv}.")
    elif args.json:
        n = import_json(mem, args.json)
        print(f"Imported {n} records from {args.json}.")
    elif mem.stats()["episodes_active"] == 0 and mem.stats()["entity_frames"] == 0:
        load_sample_data(mem)
        print("Loaded built-in sample data (ready to query!).")

    run_repl(mem, args.snapshot)


if __name__ == "__main__":
    main()
