"""Portable single-file .npz persistence for holomem Memory (zero pickle usage)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .codebook import Codebook
from .memory import Conflict, Memory, _EpisodeMeta


def save_memory(mem: Memory, path: str | Path) -> Path:
    """Save the complete Memory state into a safe, self-contained .npz archive."""
    out_path = Path(path)
    if out_path.suffix != ".npz":
        out_path = out_path.with_suffix(".npz")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    arrays: dict[str, np.ndarray] = {}

    # Episode bank
    n_ep = len(mem._ep_meta)
    arrays["ep_packed"] = mem._ep_packed[:n_ep].copy()
    arrays["ep_active"] = mem._ep_active[:n_ep].copy()

    # Global codebook
    g_labels, g_packed = mem.global_codebook.snapshot()
    arrays["cb_global_packed"] = g_packed

    # Role codebooks
    role_cb_meta: dict[str, list[str]] = {}
    for idx, (role, cb) in enumerate(sorted(mem.role_codebooks.items())):
        r_labels, r_packed = cb.snapshot()
        role_cb_meta[role] = r_labels
        arrays[f"cb_role_{idx}"] = r_packed

    # Entity frames
    frame_names = sorted(mem._frames.keys())
    if frame_names:
        arrays["frames_acc"] = np.stack([mem._frames[k] for k in frame_names], axis=0)
    else:
        arrays["frames_acc"] = np.empty((0, mem.dim), dtype=np.float32)

    # Mutable episode accumulators
    mut_ids = sorted(mem._ep_accumulators.keys())
    if mut_ids:
        arrays["mut_ep_acc"] = np.stack([mem._ep_accumulators[k] for k in mut_ids], axis=0)
    else:
        arrays["mut_ep_acc"] = np.empty((0, mem.dim), dtype=np.float32)

    metadata: dict[str, Any] = {
        "format_version": 1,
        "dim": mem.dim,
        "auto_resolve_conflicts": mem.auto_resolve_conflicts,
        "conflict_threshold": mem.conflict_threshold,
        "number_scale": mem.encoder.number_scale,
        "date_scale_days": mem.encoder.date_scale_days,
        "ep_counter": mem._ep_counter,
        "known_roles": sorted(mem._known_roles),
        "global_labels": g_labels,
        "role_codebook_order": sorted(mem.role_codebooks.keys()),
        "role_codebook_labels": role_cb_meta,
        "ep_meta": [
            {
                "episode_id": m.episode_id,
                "roles": list(m.roles),
                "semantic_roles": sorted(m.semantic_roles),
                "active": m.active,
            }
            for m in mem._ep_meta
        ],
        "frame_names": frame_names,
        "frame_roles": {k: sorted(mem._frame_roles.get(k, set())) for k in frame_names},
        "frame_semantic_roles": {
            k: sorted(mem._frame_semantic_roles.get(k, set())) for k in frame_names
        },
        "mut_ep_ids": mut_ids,
        "conflicts": [
            {
                "subject": c.subject,
                "relation": c.relation,
                "old_value": c.old_value,
                "new_value": c.new_value,
                "old_score": c.old_score,
                "resolved": c.resolved,
            }
            for c in mem._conflicts
        ],
    }

    arrays["metadata_json"] = np.frombuffer(json.dumps(metadata).encode("utf-8"), dtype=np.uint8)
    np.savez_compressed(out_path, **arrays)
    return out_path


def load_memory(
    path: str | Path,
    embedding_fn: Callable[[str], np.ndarray] | None = None,
) -> Memory:
    """Restore a Memory instance from a .npz snapshot without pickle."""
    in_path = Path(path)
    with np.load(in_path, allow_pickle=False) as data:
        meta = json.loads(bytes(data["metadata_json"]).decode("utf-8"))
        dim = int(meta["dim"])
        mem = Memory(
            dim=dim,
            embedding_fn=embedding_fn,
            auto_resolve_conflicts=bool(meta["auto_resolve_conflicts"]),
            conflict_threshold=float(meta["conflict_threshold"]),
            number_scale=float(meta["number_scale"]),
            date_scale_days=float(meta["date_scale_days"]),
            initial_episode_capacity=max(16, len(meta["ep_meta"])),
        )
        mem._ep_counter = int(meta["ep_counter"])
        mem._known_roles = set(meta["known_roles"])

        # Restore global & role codebooks
        mem.global_codebook = Codebook.from_snapshot(
            dim=dim,
            labels=list(meta["global_labels"]),
            packed=data["cb_global_packed"],
        )
        for idx, role in enumerate(meta["role_codebook_order"]):
            mem.role_codebooks[role] = Codebook.from_snapshot(
                dim=dim,
                labels=list(meta["role_codebook_labels"][role]),
                packed=data[f"cb_role_{idx}"],
            )

        # Restore episode bank
        ep_packed = data["ep_packed"]
        ep_active = data["ep_active"]
        n_ep = len(meta["ep_meta"])
        mem._ensure_ep_capacity(n_ep)
        if n_ep > 0:
            mem._ep_packed[:n_ep] = ep_packed
            mem._ep_prefix[:n_ep] = ep_packed[:, : mem.prefix_words]
            mem._ep_active[:n_ep] = ep_active
        for idx, em in enumerate(meta["ep_meta"]):
            mem._ep_meta.append(
                _EpisodeMeta(
                    episode_id=em["episode_id"],
                    roles=tuple(em["roles"]),
                    semantic_roles=frozenset(em.get("semantic_roles", [])),
                    active=bool(em["active"]),
                )
            )
            mem._ep_index[em["episode_id"]] = idx

        # Restore mutable episode accumulators
        mut_acc = data["mut_ep_acc"]
        for i, eid in enumerate(meta.get("mut_ep_ids", [])):
            mem._ep_accumulators[eid] = mut_acc[i].astype(np.float32, copy=True)

        # Restore entity frames
        frames_acc = data["frames_acc"]
        for i, name in enumerate(meta["frame_names"]):
            mem._frames[name] = frames_acc[i].astype(np.float32, copy=True)
            mem._frame_roles[name] = set(meta["frame_roles"].get(name, []))
            mem._frame_semantic_roles[name] = set(meta["frame_semantic_roles"].get(name, []))

        # Restore conflict history
        mem._conflicts = [Conflict(**c) for c in meta.get("conflicts", [])]

    return mem
