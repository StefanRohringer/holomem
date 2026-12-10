"""High-level Semantic Hyperdimensional Memory engine (`Memory`).

Combines:
- 1.25 KB packed uint64 Episode Bank (100k episodes in ~128 MB RAM, ms CPU scans)
- Dual-Channel Semantic + Identity + Continuous RFF encoding
- Exact role-bound retrieval (zero role-swap confusion)
- Single-operation Kanerva analogies (0 LLM tokens)
- Lossless per-subject belief frames with automatic contradiction detection and O(1) forgetting
- Transparent inspection of encoded holographic vectors
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

from .algebra import (
    DEFAULT_DIM,
    DEFAULT_PREFIX_WORDS,
    binarize,
    bind,
    bind_packed,
    bundle,
    hamming_similarity_batch,
    hamming_topk_cascade,
    pack_bipolar,
    permute,
    unbind,
    validate_dim,
)
from .codebook import Codebook
from .encoders import DualChannelEncoder
from .resonator import ResonatorNetwork, ResonatorResult


@dataclass(frozen=True)
class QueryHit:
    value: str
    score: float
    episode_id: str | None = None
    episode_score: float = 1.0
    role: str | None = None


@dataclass(frozen=True)
class Conflict:
    subject: str
    relation: str
    old_value: str
    new_value: str
    old_score: float
    resolved: bool


@dataclass(frozen=True)
class WriteResult:
    stored: bool
    subject: str
    relation: str
    value: str
    conflict: Conflict | None = None


@dataclass
class _EpisodeMeta:
    episode_id: str
    roles: tuple[str, ...]
    semantic_roles: frozenset[str] = field(default_factory=frozenset)
    active: bool = True


class Memory:
    """Zero-GPU Semantic Hyperdimensional Memory engine."""

    def __init__(
        self,
        dim: int = DEFAULT_DIM,
        embedding_fn: Callable[[str], np.ndarray] | None = None,
        auto_resolve_conflicts: bool = True,
        conflict_threshold: float = 0.22,
        number_scale: float = 25.0,
        date_scale_days: float = 45.0,
        initial_episode_capacity: int = 256,
    ) -> None:
        self.dim = validate_dim(dim)
        self.words = self.dim // 64
        self.auto_resolve_conflicts = bool(auto_resolve_conflicts)
        self.conflict_threshold = float(conflict_threshold)

        self.encoder = DualChannelEncoder(
            dim=self.dim,
            embedding_fn=embedding_fn,
            number_scale=number_scale,
            date_scale_days=date_scale_days,
        )

        # Global & per-role codebooks (packed uint64, 1.25 KB per unique symbol)
        self.global_codebook = Codebook(dim=self.dim)
        self.role_codebooks: dict[str, Codebook] = {}
        self._known_roles: set[str] = set()

        # Sharded packed Episode Bank (1.25 KB per episode) + 1,024-bit prefix mirror
        self.prefix_words = min(DEFAULT_PREFIX_WORDS, self.words)
        self._ep_capacity = max(16, int(initial_episode_capacity))
        self._ep_packed = np.empty((self._ep_capacity, self.words), dtype=np.uint64)
        self._ep_prefix = np.empty((self._ep_capacity, self.prefix_words), dtype=np.uint64)
        self._ep_active = np.zeros(self._ep_capacity, dtype=bool)
        self._ep_meta: list[_EpisodeMeta] = []
        self._ep_index: dict[str, int] = {}
        self._ep_accumulators: dict[str, np.ndarray] = {}  # Only for mutable episodes
        self._ep_counter: int = 0

        # Mutable holographic frames for entities (`define`) & belief revision (`assert_fact`)
        self._frames: dict[str, np.ndarray] = {}  # float32 lossless linear accumulators
        self._frame_roles: dict[str, set[str]] = {}
        self._frame_semantic_roles: dict[str, set[str]] = {}
        self._conflicts: list[Conflict] = []

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _ensure_ep_capacity(self, needed: int) -> None:
        if needed <= self._ep_capacity:
            return
        new_cap = self._ep_capacity
        while new_cap < needed:
            new_cap *= 2
        grown_packed = np.empty((new_cap, self.words), dtype=np.uint64)
        grown_prefix = np.empty((new_cap, self.prefix_words), dtype=np.uint64)
        grown_active = np.zeros(new_cap, dtype=bool)
        n = len(self._ep_meta)
        grown_packed[:n] = self._ep_packed[:n]
        grown_prefix[:n] = self._ep_prefix[:n]
        grown_active[:n] = self._ep_active[:n]
        self._ep_packed = grown_packed
        self._ep_prefix = grown_prefix
        self._ep_active = grown_active
        self._ep_capacity = new_cap

    def _role_codebook(self, role: str) -> Codebook:
        r = role.strip().lower()
        cb = self.role_codebooks.get(r)
        if cb is None:
            cb = Codebook(dim=self.dim)
            self.role_codebooks[r] = cb
        return cb

    def _register_value(self, role: str, label: str, vec: np.ndarray) -> None:
        r = role.strip().lower()
        self._known_roles.add(r)
        packed = pack_bipolar(vec)
        self.global_codebook.add(label, packed)
        self._role_codebook(r).add(label, packed)

    def _encode_field(
        self,
        role: str,
        value: Any,
        *,
        semantic: bool = False,
        register: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, str]:
        r = role.strip().lower()
        v_role = self.encoder.encode_role(r)
        v_val, label = self.encoder.encode_value(value, role=r, semantic=semantic)
        if register:
            self._register_value(r, label, v_val)
        return v_role, v_val, label

    # ------------------------------------------------------------------
    # 1. Episode Memory (remember / query / forget)
    # ------------------------------------------------------------------

    def remember(
        self,
        fields: dict[str, Any] | None = None,
        *,
        episode_id: str | None = None,
        semantic_fields: Iterable[str] = (),
        mutable: bool = False,
        **kwargs: Any,
    ) -> str:
        """Bind a structured dict of role=value pairs into a 1.25 KB holographic episode."""
        data = dict(fields) if fields is not None else {}
        data.update(kwargs)
        if not data:
            raise ValueError("remember() requires at least one role=value field.")

        sem_set = frozenset(s.strip().lower() for s in semantic_fields)
        bindings: list[np.ndarray] = []
        roles_norm: list[str] = []

        for raw_role, value in data.items():
            r = raw_role.strip().lower()
            v_role, v_val, _ = self._encode_field(r, value, semantic=(r in sem_set), register=True)
            bindings.append(bind(v_role, v_val))
            roles_norm.append(r)

        acc = bundle(bindings)
        if episode_id is None:
            self._ep_counter += 1
            episode_id = f"ep:{self._ep_counter}"
        bipolar = binarize(acc, tie_seed=episode_id)
        packed = pack_bipolar(bipolar)

        existing_idx = self._ep_index.get(episode_id)
        if existing_idx is not None:
            self._ep_packed[existing_idx] = packed
            self._ep_prefix[existing_idx] = packed[: self.prefix_words]
            self._ep_active[existing_idx] = True
            self._ep_meta[existing_idx] = _EpisodeMeta(
                episode_id=episode_id,
                roles=tuple(roles_norm),
                semantic_roles=sem_set,
                active=True,
            )
        else:
            idx = len(self._ep_meta)
            self._ensure_ep_capacity(idx + 1)
            self._ep_packed[idx] = packed
            self._ep_prefix[idx] = packed[: self.prefix_words]
            self._ep_active[idx] = True
            self._ep_meta.append(
                _EpisodeMeta(
                    episode_id=episode_id,
                    roles=tuple(roles_norm),
                    semantic_roles=sem_set,
                    active=True,
                )
            )
            self._ep_index[episode_id] = idx

        if mutable:
            self._ep_accumulators[episode_id] = acc
        elif episode_id in self._ep_accumulators:
            del self._ep_accumulators[episode_id]

        return episode_id

    def remember_sequence(
        self,
        items: list[Any],
        *,
        episode_id: str | None = None,
        role: str = "step",
        semantic: bool = False,
    ) -> str:
        """Encode an ordered sequence via cyclic permutation rho^t(v_t)."""
        if not items:
            raise ValueError("remember_sequence() requires at least one item.")
        r = role.strip().lower()
        v_role = self.encoder.encode_role(r)
        bindings: list[np.ndarray] = []
        for t, item in enumerate(items):
            v_val, label = self.encoder.encode_value(item, role=r, semantic=semantic)
            self._register_value(r, label, v_val)
            bindings.append(bind(v_role, permute(v_val, t)))
        acc = bundle(bindings)
        if episode_id is None:
            self._ep_counter += 1
            episode_id = f"seq:{self._ep_counter}"
        packed = pack_bipolar(binarize(acc, tie_seed=episode_id))
        idx = len(self._ep_meta)
        self._ensure_ep_capacity(idx + 1)
        self._ep_packed[idx] = packed
        self._ep_prefix[idx] = packed[: self.prefix_words]
        self._ep_active[idx] = True
        self._ep_meta.append(_EpisodeMeta(episode_id=episode_id, roles=(r,), active=True))
        self._ep_index[episode_id] = idx
        return episode_id

    def query_sequence(
        self,
        episode_id: str,
        position: int,
        *,
        role: str = "step",
        top_k: int = 3,
        threshold: float = 0.05,
    ) -> list[QueryHit]:
        """Decode the item at a specific sequence position via inverse permutation."""
        idx = self._ep_index.get(episode_id)
        if idx is None or not self._ep_active[idx]:
            return []
        r = role.strip().lower()
        v_role = self.encoder.encode_role(r)
        ep_bip = (
            self._ep_accumulators[episode_id]
            if episode_id in self._ep_accumulators
            else (1 - 2 * np.unpackbits(self._ep_packed[idx].view(np.uint8), bitorder="little")).astype(np.int8)
        )
        unbound = permute(unbind(ep_bip, v_role), -int(position))
        cb = self.role_codebooks.get(r, self.global_codebook)
        hits = cb.cleanup(unbound, top_k=top_k, threshold=threshold)
        return [QueryHit(value=lbl, score=sc, episode_id=episode_id, role=r) for lbl, sc in hits]

    def query(
        self,
        constraints: dict[str, Any] | None = None,
        *,
        top_k: int = 5,
        threshold: float = 0.05,
        constraint_threshold: float = 0.12,
        semantic_fields: Iterable[str] = (),
        candidate_pool: int = 32,
        **kwargs: Any,
    ) -> list[QueryHit]:
        """Role-bound holographic retrieval in microseconds on CPU.

        Pass `"?"` (or `None`) for the role(s) you want to decode; pass known
        values for the constraints to match.
        """
        data = dict(constraints) if constraints is not None else {}
        data.update(kwargs)
        if not data:
            raise ValueError("query() requires at least one constraint or target role.")

        n = len(self._ep_meta)
        if n == 0:
            return []

        sem_set = frozenset(s.strip().lower() for s in semantic_fields)
        known: list[tuple[str, np.ndarray, np.ndarray]] = []  # (role, role_packed, val_packed)
        known_bindings: list[np.ndarray] = []
        target_roles: list[str] = []

        for raw_role, val in data.items():
            r = raw_role.strip().lower()
            if val is None or val == "?":
                target_roles.append(r)
            else:
                v_role, v_val, _ = self._encode_field(r, val, semantic=(r in sem_set), register=False)
                known.append((r, pack_bipolar(v_role), pack_bipolar(v_val)))
                known_bindings.append(bind(v_role, v_val))

        if not known_bindings:
            raise ValueError("query() requires at least one known constraint alongside '?' targets.")

        probe_acc = bundle(known_bindings)
        probe_packed = pack_bipolar(binarize(probe_acc, tie_seed="query_probe"))

        # Step 1: Ultra-fast 2-stage Holographic Prefix Cascade across all packed episodes
        pool = min(n, max(candidate_pool, top_k * 6))
        cand_idx, cand_sims = hamming_topk_cascade(
            self._ep_packed[:n],
            self._ep_prefix[:n],
            probe_packed,
            pool,
            dim=self.dim,
            active_mask=self._ep_active[:n],
        )

        # Step 2: Per-constraint fuzzy-AND verification on top candidates (eliminates partial-match noise)
        verified: list[tuple[int, float]] = []
        if len(known) == 1:
            for idx, sc in zip(cand_idx, cand_sims):
                fsc = float(sc)
                if fsc >= constraint_threshold:
                    verified.append((int(idx), fsc))
        else:
            cand_packed = self._ep_packed[cand_idx]
            per_c_scores = np.empty((len(known), len(cand_idx)), dtype=np.float32)
            for ci, (_, r_packed, v_packed) in enumerate(known):
                # Check if candidate episode binds role r to value v: sim(ep XOR r, v)
                unbound_cand = bind_packed(cand_packed, r_packed)
                per_c_scores[ci] = hamming_similarity_batch(unbound_cand, v_packed, dim=self.dim)
            min_scores = per_c_scores.min(axis=0)
            mean_scores = per_c_scores.mean(axis=0)
            order = np.argsort(mean_scores)[::-1]
            for pos in order:
                if float(min_scores[pos]) >= constraint_threshold:
                    verified.append((int(cand_idx[pos]), float(mean_scores[pos])))

        if not verified:
            return []

        # If no '?' target was specified, return the matching episodes directly
        if not target_roles:
            return [
                QueryHit(
                    value=self._ep_meta[idx].episode_id,
                    score=ep_sc,
                    episode_id=self._ep_meta[idx].episode_id,
                    episode_score=ep_sc,
                )
                for idx, ep_sc in verified[:top_k]
            ]

        # Step 3: Algebraic unbinding for each requested '?' target role
        hits: list[QueryHit] = []
        for idx, ep_sc in verified[: max(top_k, 8)]:
            meta = self._ep_meta[idx]
            ep_p = self._ep_packed[idx]
            for t_role in target_roles:
                r_packed = pack_bipolar(self.encoder.encode_role(t_role))
                unbound_p = bind_packed(ep_p, r_packed)
                cb = self.role_codebooks.get(t_role, self.global_codebook)
                decoded = cb.cleanup(unbound_p, top_k=top_k, threshold=threshold)
                for val_label, val_sc in decoded:
                    hits.append(
                        QueryHit(
                            value=val_label,
                            score=val_sc,
                            episode_id=meta.episode_id,
                            episode_score=ep_sc,
                            role=t_role,
                        )
                    )

        # Deduplicate keeping highest combined ranking (episode match * decoded resonance)
        hits.sort(key=lambda h: (h.episode_score * h.score, h.score), reverse=True)
        return hits[:top_k]

    def forget_episode(self, episode_id: str) -> bool:
        """O(1) removal of an episode from the packed bit-bank."""
        idx = self._ep_index.get(episode_id)
        if idx is None or not self._ep_active[idx]:
            return False
        self._ep_active[idx] = False
        self._ep_meta[idx].active = False
        self._ep_accumulators.pop(episode_id, None)
        return True

    def forget_episode_field(self, episode_id: str, role: str, value: Any, semantic: bool = False) -> bool:
        """O(1) lossless surgical subtraction of a single role=value binding from a mutable episode."""
        acc = self._ep_accumulators.get(episode_id)
        idx = self._ep_index.get(episode_id)
        if acc is None or idx is None or not self._ep_active[idx]:
            return False
        v_role, v_val, _ = self._encode_field(role, value, semantic=semantic, register=False)
        acc -= bind(v_role, v_val).astype(np.float32)
        new_packed = pack_bipolar(binarize(acc, tie_seed=episode_id))
        self._ep_packed[idx] = new_packed
        self._ep_prefix[idx] = new_packed[: self.prefix_words]
        return True

    # ------------------------------------------------------------------
    # 2. Holographic Entity Frames & Zero-LLM Analogies (`define`, `analogy`)
    # ------------------------------------------------------------------

    def define(
        self,
        entity: str,
        attributes: dict[str, Any] | None = None,
        *,
        semantic_fields: Iterable[str] = (),
        **kwargs: Any,
    ) -> np.ndarray:
        """Define or extend a lossless holographic entity frame (e.g. USA, Mexico, User42)."""
        data = dict(attributes) if attributes is not None else {}
        data.update(kwargs)
        if not data:
            raise ValueError("define() requires at least one role=value attribute.")

        key = entity.strip()
        sem_set = {s.strip().lower() for s in semantic_fields}
        acc = self._frames.get(key)
        if acc is None:
            acc = np.zeros(self.dim, dtype=np.float32)
            self._frames[key] = acc
            self._frame_roles[key] = set()
            self._frame_semantic_roles[key] = set()

        for raw_role, val in data.items():
            r = raw_role.strip().lower()
            is_sem = r in sem_set
            v_role, v_val, _ = self._encode_field(r, val, semantic=is_sem, register=True)
            acc += bind(v_role, v_val).astype(np.float32)
            self._frame_roles[key].add(r)
            if is_sem:
                self._frame_semantic_roles[key].add(r)

        return acc

    def analogy(
        self,
        source: str,
        target: str,
        query: Any,
        *,
        top_k: int = 5,
        threshold: float = 0.04,
        semantic: bool = False,
        exclude_query: bool = True,
    ) -> list[QueryHit]:
        """Kanerva's single-operation algebraic analogy (0 LLM tokens!):

        Given source frame E_S and target frame E_T:
            M = E_S * E_T   (roles cancel: r * r == 1, pairing corresponding values!)
            answer = cleanup(M * v_query)
        Example: analogy("USA", "Mexico", "Dollar") -> [("Peso", ...)]
        """
        s_acc = self._frames.get(source.strip())
        t_acc = self._frames.get(target.strip())
        if s_acc is None:
            raise KeyError(f"Unknown source entity frame '{source}'. Call define() first.")
        if t_acc is None:
            raise KeyError(f"Unknown target entity frame '{target}'. Call define() first.")

        v_query, q_label = self.encoder.encode_value(query, role="analogy", semantic=semantic)
        # Use unbinarized accumulators for maximum SNR across multi-attribute frames
        mapping = s_acc * t_acc
        projected = mapping * v_query.astype(np.float32)

        exclude = {q_label} if exclude_query else None
        hits = self.global_codebook.cleanup(projected, top_k=top_k, threshold=threshold, exclude=exclude)
        return [QueryHit(value=lbl, score=sc, episode_id=f"analogy:{source}->{target}") for lbl, sc in hits]

    # ------------------------------------------------------------------
    # 3. Belief Revision, Contradiction Detection & O(1) Surgical Forgetting
    # ------------------------------------------------------------------

    def get_fact(
        self,
        subject: str,
        relation: str,
        *,
        top_k: int = 3,
        threshold: float = 0.08,
    ) -> list[QueryHit]:
        """Retrieve the current belief(s) for (subject, relation) from its holographic frame."""
        acc = self._frames.get(subject.strip())
        if acc is None:
            return []
        r = relation.strip().lower()
        v_role = self.encoder.encode_role(r)
        unbound = unbind(acc, v_role.astype(np.float32))
        cb = self.role_codebooks.get(r, self.global_codebook)
        hits = cb.cleanup(unbound, top_k=top_k, threshold=threshold)
        return [QueryHit(value=lbl, score=sc, episode_id=f"frame:{subject.strip()}", role=r) for lbl, sc in hits]

    def assert_fact(
        self,
        subject: str,
        relation: str,
        value: Any,
        *,
        semantic: bool = False,
        resolve_conflict: bool | None = None,
    ) -> WriteResult:
        """Store (subject, relation, value) with automatic contradiction detection and O(1) update."""
        subj = subject.strip()
        r = relation.strip().lower()
        should_resolve = self.auto_resolve_conflicts if resolve_conflict is None else bool(resolve_conflict)

        v_role, v_new, new_label = self._encode_field(r, value, semantic=semantic, register=True)
        acc = self._frames.get(subj)
        if acc is None:
            acc = np.zeros(self.dim, dtype=np.float32)
            self._frames[subj] = acc
            self._frame_roles[subj] = set()
            self._frame_semantic_roles[subj] = set()

        # Check existing value for (subject, relation) before writing
        existing = self.get_fact(subj, r, top_k=1, threshold=self.conflict_threshold)
        conflict: Conflict | None = None

        if existing:
            old_label = existing[0].value
            old_score = existing[0].score
            if old_label == new_label:
                # Idempotent — already stored, avoid double-weighting
                return WriteResult(stored=False, subject=subj, relation=r, value=new_label, conflict=None)

            conflict = Conflict(
                subject=subj,
                relation=r,
                old_value=old_label,
                new_value=new_label,
                old_score=old_score,
                resolved=should_resolve,
            )
            self._conflicts.append(conflict)

            if should_resolve:
                cb = self.role_codebooks.get(r, self.global_codebook)
                v_old = cb.get_bipolar(old_label)
                # O(1) lossless surgical subtraction of the contradicted belief!
                acc -= bind(v_role, v_old).astype(np.float32)

        acc += bind(v_role, v_new).astype(np.float32)
        self._frame_roles[subj].add(r)
        if semantic:
            self._frame_semantic_roles[subj].add(r)

        return WriteResult(stored=True, subject=subj, relation=r, value=new_label, conflict=conflict)

    def update(self, subject: str, relation: str, value: Any, *, semantic: bool = False) -> WriteResult:
        """Explicitly update (subject, relation) to value, replacing any prior belief in O(1)."""
        return self.assert_fact(subject, relation, value, semantic=semantic, resolve_conflict=True)

    def forget_fact(self, subject: str, relation: str, *, threshold: float = 0.12) -> str | None:
        """O(1) surgical forgetting of (subject, relation) from the subject's hologram.

        Returns the forgotten label if found and removed, else None.
        """
        subj = subject.strip()
        r = relation.strip().lower()
        acc = self._frames.get(subj)
        if acc is None:
            return None
        existing = self.get_fact(subj, r, top_k=1, threshold=threshold)
        if not existing:
            return None
        old_label = existing[0].value
        v_role = self.encoder.encode_role(r)
        cb = self.role_codebooks.get(r, self.global_codebook)
        v_old = cb.get_bipolar(old_label)
        acc -= bind(v_role, v_old).astype(np.float32)
        return old_label

    @property
    def conflicts(self) -> list[Conflict]:
        return list(self._conflicts)

    # ------------------------------------------------------------------
    # 4. Resonator Factorization, Transparency & Introspection
    # ------------------------------------------------------------------

    def factorize(
        self,
        composite: np.ndarray,
        roles: list[str],
        *,
        max_iters: int = 30,
    ) -> ResonatorResult:
        """Factorize a bound composite vector across the codebooks of the named roles."""
        cbs = {}
        for r in roles:
            rn = r.strip().lower()
            cb = self.role_codebooks.get(rn)
            if cb is None or len(cb) == 0:
                raise KeyError(f"No codebook entries registered for role '{r}'.")
            cbs[rn] = cb
        net = ResonatorNetwork(cbs, max_iters=max_iters)
        return net.factorize(composite)

    def inspect(self, identifier: str, *, threshold: float = 0.12) -> dict[str, list[tuple[str, float]]]:
        """Transparently decode every role currently resonating inside an episode or entity frame."""
        key = identifier.strip()
        out: dict[str, list[tuple[str, float]]] = {}

        if key in self._frames:
            acc = self._frames[key]
            roles = sorted(self._frame_roles.get(key, self._known_roles))
            for r in roles:
                v_role = self.encoder.encode_role(r)
                unbound = unbind(acc, v_role.astype(np.float32))
                cb = self.role_codebooks.get(r, self.global_codebook)
                hits = cb.cleanup(unbound, top_k=3, threshold=threshold)
                if hits:
                    out[r] = hits
            return out

        idx = self._ep_index.get(key)
        if idx is not None and self._ep_active[idx]:
            ep_p = self._ep_packed[idx]
            roles = sorted(self._ep_meta[idx].roles)
            for r in roles:
                r_packed = pack_bipolar(self.encoder.encode_role(r))
                unbound_p = bind_packed(ep_p, r_packed)
                cb = self.role_codebooks.get(r, self.global_codebook)
                hits = cb.cleanup(unbound_p, top_k=3, threshold=threshold)
                if hits:
                    out[r] = hits
            return out

        raise KeyError(f"No active episode or entity frame found for '{identifier}'.")

    def stats(self) -> dict[str, Any]:
        """Return memory footprint, counts, and theoretical noise floor."""
        active_episodes = int(np.sum(self._ep_active[: len(self._ep_meta)]))
        ep_bank_bytes = len(self._ep_meta) * self.words * 8
        cb_bytes = self.global_codebook.memory_bytes + sum(
            cb.memory_bytes for cb in self.role_codebooks.values()
        )
        frame_bytes = len(self._frames) * self.dim * 4  # float32 accumulators
        return {
            "dim": self.dim,
            "bytes_per_packed_vector": self.words * 8,
            "noise_floor_sigma": round(1.0 / float(np.sqrt(self.dim)), 5),
            "episodes_active": active_episodes,
            "episodes_total_slots": len(self._ep_meta),
            "entity_frames": len(self._frames),
            "global_codebook_size": len(self.global_codebook),
            "roles": sorted(self._known_roles),
            "conflicts_recorded": len(self._conflicts),
            "episode_bank_mb": round(ep_bank_bytes / (1024 * 1024), 3),
            "codebooks_mb": round(cb_bytes / (1024 * 1024), 3),
            "frames_mb": round(frame_bytes / (1024 * 1024), 3),
        }

    # ------------------------------------------------------------------
    # 5. Persistence shortcuts
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> Path:
        from .persistence import save_memory

        return save_memory(self, path)

    @classmethod
    def load(
        cls,
        path: str | Path,
        embedding_fn: Callable[[str], np.ndarray] | None = None,
    ) -> "Memory":
        from .persistence import load_memory

        return load_memory(path, embedding_fn=embedding_fn)
