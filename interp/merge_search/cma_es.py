"""Deterministic pure-NumPy (mu/mu_w, lambda)-CMA-ES (Hansen 2016) for merge optimization."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class CMAESState:
    """Snapshot of CMA-ES internal state for logging/resumption."""

    generation: int
    sigma: float
    mean: np.ndarray
    best_fitness: float
    best_solution: np.ndarray


class CMAES:
    """Covariance Matrix Adaptation Evolution Strategy (Hansen 2016) with box bounds.

    Maximizes a scalar fitness function by default (`maximize=True` in `tell`), using
    strictly seeded `np.random.Generator` for bit-exact ask/tell determinism.
    """

    def __init__(
        self,
        mean: np.ndarray,
        sigma: float,
        *,
        pop_size: int | None = None,
        bounds: tuple[np.ndarray, np.ndarray] | None = None,
        seed: int = 42,
        boundary_penalty: float = 1e-2,
    ) -> None:
        m = np.asarray(mean, dtype=np.float64).copy().reshape(-1)
        self.dim = int(m.size)
        if self.dim < 1:
            raise ValueError("CMA-ES dimension must be >= 1")
        if sigma <= 0.0:
            raise ValueError(f"Initial sigma must be > 0, got {sigma}")

        self.rng = np.random.default_rng(int(seed))
        self.bounds = (
            (np.asarray(bounds[0], dtype=np.float64), np.asarray(bounds[1], dtype=np.float64))
            if bounds is not None
            else None
        )
        if self.bounds is not None:
            lo, hi = self.bounds
            if lo.shape != (self.dim,) or hi.shape != (self.dim,):
                raise ValueError(f"Bounds shape mismatch: expected ({self.dim},)")
            if np.any(lo > hi):
                raise ValueError("Lower bound exceeds upper bound")
            m = np.clip(m, lo, hi)

        self.mean = m
        self.sigma = float(sigma)
        self.boundary_penalty = float(boundary_penalty)

        # Population & recombination parameters (Hansen 2016, Table 1)
        self.lam = int(pop_size) if pop_size is not None else (4 + int(math.floor(3.0 * math.log(max(self.dim, 2)))))
        self.lam = max(4, self.lam)
        self.mu = max(1, self.lam // 2)

        raw_w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1, dtype=np.float64))
        self.weights = raw_w / np.sum(raw_w)
        self.mu_eff = float(1.0 / np.sum(self.weights ** 2))

        d = float(self.dim)
        self.c_sigma = (self.mu_eff + 2.0) / (d + self.mu_eff + 5.0)
        self.d_sigma = 1.0 + 2.0 * max(0.0, math.sqrt((self.mu_eff - 1.0) / (d + 1.0)) - 1.0) + self.c_sigma
        self.c_c = (4.0 + self.mu_eff / d) / (d + 4.0 + 2.0 * self.mu_eff / d)
        self.c_1 = 2.0 / ((d + 1.3) ** 2 + self.mu_eff)
        self.c_mu = min(
            1.0 - self.c_1,
            2.0 * (self.mu_eff - 2.0 + 1.0 / self.mu_eff) / ((d + 2.0) ** 2 + self.mu_eff),
        )
        self.chi_d = math.sqrt(d) * (1.0 - 1.0 / (4.0 * d) + 1.0 / (21.0 * d * d))

        self.p_sigma = np.zeros(self.dim, dtype=np.float64)
        self.p_c = np.zeros(self.dim, dtype=np.float64)
        self.C = np.eye(self.dim, dtype=np.float64)
        self.B = np.eye(self.dim, dtype=np.float64)
        self.D = np.ones(self.dim, dtype=np.float64)
        self.invsqrt_C = np.eye(self.dim, dtype=np.float64)

        self.generation = 0
        self.best_fitness = -float("inf")
        self.best_solution = self.mean.copy()
        self._last_raw_samples: np.ndarray | None = None

    def ask(self) -> np.ndarray:
        """Sample `pop_size` candidate vectors `[lambda, dim]` clipped to bounds if configured."""
        z = self.rng.standard_normal((self.lam, self.dim))
        steps = (z * self.D[None, :]) @ self.B.T
        raw = self.mean[None, :] + self.sigma * steps
        self._last_raw_samples = raw
        if self.bounds is not None:
            lo, hi = self.bounds
            return np.clip(raw, lo[None, :], hi[None, :])
        return raw

    def tell(
        self,
        solutions: np.ndarray,
        fitnesses: Sequence[float] | np.ndarray,
        *,
        maximize: bool = True,
    ) -> CMAESState:
        """Update mean, step size, and covariance from evaluated population fitnesses."""
        sols = np.asarray(solutions, dtype=np.float64)
        fits = np.asarray(fitnesses, dtype=np.float64).reshape(-1)
        if sols.shape != (self.lam, self.dim):
            raise ValueError(f"Expected solutions shape ({self.lam}, {self.dim}), got {sols.shape}")
        if fits.shape != (self.lam,):
            raise ValueError(f"Expected fitnesses shape ({self.lam},), got {fits.shape}")

        # Track best true (unpenalized) evaluated solution
        signed_fits = fits if maximize else -fits
        best_idx = int(np.argmax(signed_fits))
        if float(signed_fits[best_idx]) > self.best_fitness:
            self.best_fitness = float(signed_fits[best_idx])
            self.best_solution = sols[best_idx].copy()

        # Soft quadratic penalty for raw out-of-bounds samples keeps CMA mean inside box
        ranking_scores = signed_fits.copy()
        if self.bounds is not None and self._last_raw_samples is not None and self.boundary_penalty > 0.0:
            lo, hi = self.bounds
            raw = self._last_raw_samples
            viol = np.maximum(0.0, lo[None, :] - raw) + np.maximum(0.0, raw - hi[None, :])
            ranking_scores -= self.boundary_penalty * np.sum(viol ** 2, axis=1)

        order = np.argsort(-ranking_scores)  # descending
        sel = sols[order[: self.mu]]
        old_mean = self.mean.copy()
        self.mean = np.sum(self.weights[:, None] * sel, axis=0)
        if self.bounds is not None:
            self.mean = np.clip(self.mean, self.bounds[0], self.bounds[1])

        mean_step = (self.mean - old_mean) / max(self.sigma, 1e-12)
        self.p_sigma = (1.0 - self.c_sigma) * self.p_sigma + math.sqrt(
            self.c_sigma * (2.0 - self.c_sigma) * self.mu_eff
        ) * (self.invsqrt_C @ mean_step)

        self.generation += 1
        ps_norm = float(np.linalg.norm(self.p_sigma))
        denom_ps = math.sqrt(max(1.0 - (1.0 - self.c_sigma) ** (2.0 * self.generation), 1e-12))
        h_sigma = 1.0 if (ps_norm / denom_ps) < (1.4 + 2.0 / (self.dim + 1.0)) * self.chi_d else 0.0

        self.p_c = (1.0 - self.c_c) * self.p_c + h_sigma * math.sqrt(
            self.c_c * (2.0 - self.c_c) * self.mu_eff
        ) * mean_step

        y_sel = (sel - old_mean[None, :]) / max(self.sigma, 1e-12)
        rank_mu = (y_sel.T * self.weights[None, :]) @ y_sel
        delta_h = (1.0 - h_sigma) * self.c_c * (2.0 - self.c_c)

        self.C = (
            (1.0 - self.c_1 - self.c_mu + self.c_1 * delta_h) * self.C
            + self.c_1 * np.outer(self.p_c, self.p_c)
            + self.c_mu * rank_mu
        )
        self.C = 0.5 * (self.C + self.C.T)

        # CSA step-size update
        self.sigma *= math.exp((self.c_sigma / self.d_sigma) * (ps_norm / self.chi_d - 1.0))
        self.sigma = float(np.clip(self.sigma, 1e-6, 10.0))

        # Refresh symmetric eigendecomposition
        eigvals, eigvecs = np.linalg.eigh(self.C)
        eigvals = np.maximum(eigvals, 1e-20)
        self.D = np.sqrt(eigvals)
        self.B = eigvecs
        self.invsqrt_C = (eigvecs / self.D[None, :]) @ eigvecs.T

        return CMAESState(
            generation=self.generation,
            sigma=self.sigma,
            mean=self.mean.copy(),
            best_fitness=self.best_fitness,
            best_solution=self.best_solution.copy(),
        )
