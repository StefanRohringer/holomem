"""Resonator Network for iterative factorization of multi-variable bound hypervectors.

Given a composite product s = f_1 * f_2 * ... * f_m (possibly noisy or superposed)
and candidate codebooks C_1, ..., C_m, the resonator avoids O(|C_1| * ... * |C_m|)
brute-force search by iteratively unbinding and projecting onto each factor codebook.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .algebra import binarize, bind_many, cosine_similarity
from .codebook import Codebook


@dataclass(frozen=True)
class ResonatorResult:
    factors: dict[str, str]
    scores: dict[str, float]
    reconstruction_similarity: float
    iterations: int
    converged: bool


class ResonatorNetwork:
    """Gauss-Seidel annealed Resonator Network over named factor codebooks."""

    def __init__(
        self,
        codebooks: dict[str, Codebook],
        max_iters: int = 30,
        beta_start: float = 8.0,
        beta_growth: float = 1.25,
        beta_max: float = 80.0,
        convergence_threshold: float = 0.65,
    ) -> None:
        if len(codebooks) < 2:
            raise ValueError("ResonatorNetwork requires at least 2 factor codebooks.")
        self.codebooks = codebooks
        self.max_iters = int(max_iters)
        self.beta_start = float(beta_start)
        self.beta_growth = float(beta_growth)
        self.beta_max = float(beta_max)
        self.convergence_threshold = float(convergence_threshold)

    def _run_once(
        self,
        composite: np.ndarray,
        names: list[str],
        matrices: list[np.ndarray],
        labels_list: list[list[str]],
        rng: np.random.Generator | None = None,
    ) -> ResonatorResult:
        dim = composite.shape[-1]
        comp_f = composite.astype(np.float32, copy=False)
        m = len(names)

        # Initialize each estimate as normalized superposition of its codebook (or noisy perturbation)
        estimates: list[np.ndarray] = []
        for mat in matrices:
            if rng is None:
                init = mat.mean(axis=0)
            else:
                weights = rng.uniform(0.5, 1.5, size=mat.shape[0]).astype(np.float32)
                init = (weights @ mat) / float(weights.sum())
            norm = float(np.linalg.norm(init))
            estimates.append(init / norm if norm > 0 else np.ones(dim, dtype=np.float32) / np.sqrt(dim))

        prev_argmax: list[int] | None = None
        stable_steps = 0
        beta = self.beta_start
        best_indices = [0] * m
        best_scores = [0.0] * m
        iters_done = 0

        for it in range(1, self.max_iters + 1):
            iters_done = it
            cur_argmax: list[int] = []
            cur_scores: list[float] = []

            for i in range(m):
                # Unbind all other current factor estimates from composite
                probe = comp_f.copy()
                for k in range(m):
                    if k != i:
                        probe *= estimates[k]

                # Project onto factor i codebook
                sims = (matrices[i] @ probe) / float(dim)
                # Normalize scale so beta stays consistent regardless of estimate magnitude
                max_abs = float(np.max(np.abs(sims)))
                scaled = sims / max_abs if max_abs > 1e-8 else sims

                logits = beta * (scaled - float(np.max(scaled)))
                weights = np.exp(logits)
                weights /= float(np.sum(weights))

                top_i = int(np.argmax(sims))
                cur_argmax.append(top_i)
                cur_scores.append(float(sims[top_i]))

                new_est = weights @ matrices[i]
                # Keep estimate close to bipolar magnitude for stable multiplicative unbinding
                estimates[i] = binarize(new_est).astype(np.float32) if beta >= 30.0 else (
                    new_est / max(float(np.linalg.norm(new_est)) / np.sqrt(dim), 1e-8)
                )

            best_indices = cur_argmax
            best_scores = cur_scores
            beta = min(self.beta_max, beta * self.beta_growth)

            if prev_argmax == cur_argmax:
                stable_steps += 1
            else:
                stable_steps = 0
            prev_argmax = cur_argmax

            if stable_steps >= 2:
                recon = bind_many(matrices[i][best_indices[i]] for i in range(m))
                rec_sim = cosine_similarity(comp_f, recon)
                if rec_sim >= self.convergence_threshold:
                    factors = {names[i]: labels_list[i][best_indices[i]] for i in range(m)}
                    scores = {names[i]: best_scores[i] for i in range(m)}
                    return ResonatorResult(
                        factors=factors,
                        scores=scores,
                        reconstruction_similarity=rec_sim,
                        iterations=iters_done,
                        converged=True,
                    )

        recon = bind_many(matrices[i][best_indices[i]] for i in range(m))
        rec_sim = cosine_similarity(comp_f, recon)
        factors = {names[i]: labels_list[i][best_indices[i]] for i in range(m)}
        scores = {names[i]: best_scores[i] for i in range(m)}
        return ResonatorResult(
            factors=factors,
            scores=scores,
            reconstruction_similarity=rec_sim,
            iterations=iters_done,
            converged=rec_sim >= self.convergence_threshold,
        )

    def factorize(self, composite: np.ndarray, restarts: int = 2) -> ResonatorResult:
        """Factorize a bound composite vector into its constituent codebook symbols."""
        names = list(self.codebooks.keys())
        matrices = [self.codebooks[n].all_bipolar().astype(np.float32) for n in names]
        labels_list = [self.codebooks[n].labels for n in names]
        for n, mat in zip(names, matrices):
            if mat.shape[0] == 0:
                raise ValueError(f"Codebook '{n}' is empty.")

        best = self._run_once(composite, names, matrices, labels_list, rng=None)
        if best.converged or restarts <= 0:
            return best

        rng = np.random.default_rng(42)
        for _ in range(restarts):
            cand = self._run_once(composite, names, matrices, labels_list, rng=rng)
            if cand.reconstruction_similarity > best.reconstruction_similarity:
                best = cand
            if best.converged:
                break
        return best
