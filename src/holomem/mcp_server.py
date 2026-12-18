"""Model Context Protocol (MCP) server for holomem — Zero-GPU holographic agent memory.

Run via:
    holomem-mcp --snapshot ./agent_memory.npz
or:
    python -m holomem.mcp_server
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

from .memory import Memory


def _get_mcp_cls() -> Any:
    try:
        from mcp.server import MCPServer

        return MCPServer
    except ImportError:
        try:
            from mcp.server.fastmcp import FastMCP

            return FastMCP
        except ImportError as exc:
            raise ImportError(
                "MCP support requires the `mcp` package. Install it with `pip install holomem-vsa[mcp]`."
            ) from exc


def create_mcp_server(snapshot_path: str | Path | None = None, dim: int = 10_240) -> tuple[Any, Memory]:
    """Create and wire a holomem MCP server backed by an optional persistent .npz snapshot."""
    snap = Path(snapshot_path) if snapshot_path else None
    if snap is not None and snap.exists():
        mem = Memory.load(snap)
    else:
        mem = Memory(dim=dim)

    def _autosave() -> None:
        if snap is not None:
            mem.save(snap)

    mcp_cls = _get_mcp_cls()
    server = mcp_cls("holomem")

    @server.tool(
        description=(
            "Store a structured episode of role=value pairs as a single 1.25 KB holographic vector. "
            "Preserves exact roles (A->B never confuses with B->A) and supports numbers/ISO dates."
        )
    )
    def memory_remember(
        fields: dict[str, Any],
        episode_id: str | None = None,
        semantic_fields: list[str] | None = None,
        mutable: bool = False,
    ) -> dict[str, Any]:
        eid = mem.remember(
            fields,
            episode_id=episode_id,
            semantic_fields=semantic_fields or (),
            mutable=mutable,
        )
        _autosave()
        return {"episode_id": eid, "stored_roles": sorted(k.lower() for k in fields.keys())}

    @server.tool(
        description=(
            "Query holographic episodes by specifying known role=value constraints and '?' for "
            "the role(s) to decode in microseconds on CPU."
        )
    )
    def memory_query(
        constraints: dict[str, Any],
        top_k: int = 5,
        threshold: float = 0.05,
        semantic_fields: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        hits = mem.query(
            constraints,
            top_k=top_k,
            threshold=threshold,
            semantic_fields=semantic_fields or (),
        )
        return [
            {
                "value": h.value,
                "score": round(h.score, 4),
                "episode_id": h.episode_id,
                "episode_score": round(h.episode_score, 4),
                "role": h.role,
            }
            for h in hits
        ]

    @server.tool(
        description=(
            "Define or extend a holographic entity frame (e.g. USA={currency: Dollar, capital: Washington}) "
            "enabling single-operation zero-LLM analogies and O(1) belief revision."
        )
    )
    def memory_define(
        entity: str,
        attributes: dict[str, Any],
        semantic_fields: list[str] | None = None,
    ) -> dict[str, Any]:
        mem.define(entity, attributes, semantic_fields=semantic_fields or ())
        _autosave()
        return {"entity": entity, "roles": sorted(k.lower() for k in attributes.keys())}

    @server.tool(
        description=(
            "Solve a structural analogy across two defined entity frames in one algebraic operation "
            "with zero LLM tokens (e.g. source='USA', target='Mexico', query='Dollar' -> 'Peso')."
        )
    )
    def memory_analogy(
        source: str,
        target: str,
        query: str,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        hits = mem.analogy(source, target, query, top_k=top_k)
        return [{"value": h.value, "score": round(h.score, 4)} for h in hits]

    @server.tool(
        description=(
            "Assert or update a belief (subject, relation, value). Automatically detects contradictions "
            "and replaces stale beliefs in O(1) via exact algebraic subtraction."
        )
    )
    def memory_assert_fact(
        subject: str,
        relation: str,
        value: Any,
        semantic: bool = False,
        resolve_conflict: bool = True,
    ) -> dict[str, Any]:
        res = mem.assert_fact(
            subject,
            relation,
            value,
            semantic=semantic,
            resolve_conflict=resolve_conflict,
        )
        _autosave()
        return {
            "stored": res.stored,
            "subject": res.subject,
            "relation": res.relation,
            "value": res.value,
            "conflict": (
                {
                    "old_value": res.conflict.old_value,
                    "new_value": res.conflict.new_value,
                    "old_score": round(res.conflict.old_score, 4),
                    "resolved": res.conflict.resolved,
                }
                if res.conflict is not None
                else None
            ),
        }

    @server.tool(
        description=(
            "Surgically forget either an entire episode (by episode_id) or a specific belief "
            "(by subject + relation) in O(1) with zero stale residue."
        )
    )
    def memory_forget(
        episode_id: str | None = None,
        subject: str | None = None,
        relation: str | None = None,
    ) -> dict[str, Any]:
        if episode_id is not None:
            removed = mem.forget_episode(episode_id)
            _autosave()
            return {"mode": "episode", "episode_id": episode_id, "removed": removed}
        if subject is not None and relation is not None:
            forgotten = mem.forget_fact(subject, relation)
            _autosave()
            return {"mode": "fact", "subject": subject, "relation": relation, "forgotten": forgotten}
        return {"error": "Provide either episode_id or both subject and relation."}

    @server.tool(
        description=(
            "Transparently inspect what roles and values are currently encoded inside a specific "
            "episode or entity hologram."
        )
    )
    def memory_inspect(identifier: str, threshold: float = 0.12) -> dict[str, Any]:
        decoded = mem.inspect(identifier, threshold=threshold)
        return {
            "identifier": identifier,
            "decoded": {
                role: [{"value": v, "score": round(sc, 4)} for v, sc in hits]
                for role, hits in decoded.items()
            },
        }

    @server.tool(description="Return memory footprint (MB), vector counts, and theoretical noise floor.")
    def memory_stats() -> dict[str, Any]:
        return mem.stats()

    return server, mem


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the holomem MCP server over stdio.")
    parser.add_argument(
        "--snapshot",
        default=os.environ.get("HOLOMEM_SNAPSHOT"),
        help="Optional path to a .npz snapshot file for automatic persistence.",
    )
    parser.add_argument("--dim", type=int, default=10_240, help="Hypervector dimension (multiple of 64).")
    args = parser.parse_args()

    server, _ = create_mcp_server(snapshot_path=args.snapshot, dim=args.dim)
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
