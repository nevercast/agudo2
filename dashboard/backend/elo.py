"""Regularized MAP Bradley-Terry Elo solver and universal anchor winrate matrix."""
from __future__ import annotations

import math
from typing import Any

ELO_SCALE = 400.0 / math.log(10.0)
DEFAULT_ELO_ANCHOR_NAME = "external_nexto"
RLGYM_ANCHOR_ELO_BY_MODE: dict[str, float] = {
    "1v1": 1102.0,
    "2v2": 1596.0,
    "3v3": 1512.0,
}


def get_anchor_elo_for_mode(mode: str, default: float = 1102.0) -> float:
    return RLGYM_ANCHOR_ELO_BY_MODE.get(mode.strip().lower(), default)


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _solve_linear_system(a: list[list[float]], b: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting for small dense SPD matrices."""
    n = len(b)
    mat = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(mat[r][col]))
        if abs(mat[piv][col]) < 1e-12:
            continue
        if piv != col:
            mat[col], mat[piv] = mat[piv], mat[col]
        diag = mat[col][col]
        inv_diag = 1.0 / diag
        for c in range(col, n + 1):
            mat[col][c] *= inv_diag
        for r in range(n):
            if r == col:
                continue
            factor = mat[r][col]
            if factor == 0.0:
                continue
            for c in range(col, n + 1):
                mat[r][c] -= factor * mat[col][c]
    return [mat[i][n] for i in range(n)]


def _invert_matrix(a: list[list[float]]) -> list[list[float]]:
    """Invert a small dense SPD matrix via Gauss-Jordan with partial pivoting."""
    n = len(a)
    aug = [a[i][:] + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[piv][col]) < 1e-12:
            continue
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
        inv_diag = 1.0 / aug[col][col]
        for c in range(col, 2 * n):
            aug[col][c] *= inv_diag
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor == 0.0:
                continue
            for c in range(col, 2 * n):
                aug[r][c] -= factor * aug[col][c]
    return [row[n:] for row in aug]


def fit_regularized_bt_elo(
    pair_records: list[dict[str, Any]],
    *,
    anchor_hash: str | None = None,
    anchor_elo: float = 1102.0,
    prior_elo_std: float = 600.0,
    max_iters: int = 40,
    tol: float = 1e-7,
) -> dict[str, dict[str, float]]:
    """Fit MAP Bradley-Terry Elo with Gaussian prior N(0, prior_elo_std^2).

    Prevents quasi-separation blowups on 0%/100% sweeps while preserving
    accurate relative ratings and finite Laplace 95% confidence intervals.
    """
    # Aggregate directed pair wins/games
    players_set: set[str] = set()
    agg: dict[tuple[str, str], list[float]] = {}  # (a, b) -> [a_pts, total_games]
    for rec in pair_records:
        a = str(rec["policy_a_hash"])
        b = str(rec["policy_b_hash"])
        games = float(rec.get("games", 0) or 0)
        if not a or not b or a == b or games <= 0:
            continue
        a_pts = max(0.0, min(games, float(rec.get("a_points", 0.0) or 0.0)))
        players_set.add(a)
        players_set.add(b)
        if a < b:
            key = (a, b)
            pts_first = a_pts
        else:
            key = (b, a)
            pts_first = games - a_pts
        entry = agg.setdefault(key, [0.0, 0.0])
        entry[0] += pts_first
        entry[1] += games

    players = sorted(players_set)
    n = len(players)
    if n == 0:
        return {}
    if n == 1:
        p0 = players[0]
        return {
            p0: {
                "elo": anchor_elo,
                "lower_95": anchor_elo,
                "upper_95": anchor_elo,
                "standard_error": 0.0,
            }
        }

    idx_of = {p: i for i, p in enumerate(players)}
    pairs: list[tuple[int, int, float, float]] = [
        (idx_of[a], idx_of[b], vals[0], vals[1]) for (a, b), vals in agg.items()
    ]

    tau = max(1e-3, prior_elo_std / ELO_SCALE)
    inv_tau2 = 1.0 / (tau * tau)

    s = [0.0] * n

    def _log_post(vec: list[float]) -> float:
        val = -0.5 * inv_tau2 * sum(x * x for x in vec)
        for i, j, w_ij, n_ij in pairs:
            diff = vec[i] - vec[j]
            # log(sigma(diff)) = -log(1 + exp(-diff))
            if diff >= 0:
                log_p = -math.log1p(math.exp(-diff))
                log_q = -diff - math.log1p(math.exp(-diff))
            else:
                log_p = diff - math.log1p(math.exp(diff))
                log_q = -math.log1p(math.exp(diff))
            val += w_ij * log_p + (n_ij - w_ij) * log_q
        return val

    for _ in range(max_iters):
        grad = [-inv_tau2 * s[i] for i in range(n)]
        hess = [[inv_tau2 if i == j else 0.0 for j in range(n)] for i in range(n)]
        for i, j, w_ij, n_ij in pairs:
            p = _sigmoid(s[i] - s[j])
            grad[i] += w_ij - n_ij * p
            grad[j] += (n_ij - w_ij) - n_ij * (1.0 - p)
            w_h = n_ij * p * (1.0 - p)
            hess[i][i] += w_h
            hess[j][j] += w_h
            hess[i][j] -= w_h
            hess[j][i] -= w_h

        step_vec = _solve_linear_system(hess, grad)
        max_step = max(abs(x) for x in step_vec)
        base_lp = _log_post(s)

        # Backtracking line search
        alpha = 1.0
        while alpha > 1e-4:
            cand = [s[i] + alpha * step_vec[i] for i in range(n)]
            if _log_post(cand) >= base_lp - 1e-12:
                s = cand
                break
            alpha *= 0.5
        if max_step * alpha < tol:
            break

    # Final Hessian for Laplace covariance
    hess = [[inv_tau2 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for i, j, _w_ij, n_ij in pairs:
        p = _sigmoid(s[i] - s[j])
        w_h = n_ij * p * (1.0 - p)
        hess[i][i] += w_h
        hess[j][j] += w_h
        hess[i][j] -= w_h
        hess[j][i] -= w_h
    cov = _invert_matrix(hess)

    ref_idx = idx_of.get(anchor_hash, -1) if anchor_hash else -1
    if ref_idx >= 0:
        ref_s = s[ref_idx]
    else:
        ref_s = sum(s) / n

    results: dict[str, dict[str, float]] = {}
    for i, ph in enumerate(players):
        elo = anchor_elo + ELO_SCALE * (s[i] - ref_s)
        if ref_idx >= 0:
            if i == ref_idx:
                var = 0.0
            else:
                var = max(0.0, cov[i][i] + cov[ref_idx][ref_idx] - 2.0 * cov[i][ref_idx])
        else:
            var = max(0.0, cov[i][i])
        se = ELO_SCALE * math.sqrt(var)
        results[ph] = {
            "elo": round(elo, 2),
            "lower_95": round(elo - 1.96 * se, 2),
            "upper_95": round(elo + 1.96 * se, 2),
            "standard_error": round(se, 2),
        }
    return results


def compute_elo_delta(winrate: float, games: int) -> float:
    eps = 1.0 / max(2.0 * max(games, 1), 4.0)
    p = max(eps, min(1.0 - eps, winrate))
    return ELO_SCALE * math.log(p / (1.0 - p))


def compute_winrate_ci(winrate: float, games: int) -> tuple[float, list[float]]:
    if games <= 0:
        return 0.0, [0.0, 1.0]
    p = max(0.0, min(1.0, winrate))
    se = math.sqrt(max(0.0, p * (1.0 - p)) / games)
    return se, [max(0.0, p - 1.96 * se), min(1.0, p + 1.96 * se)]
