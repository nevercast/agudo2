"""Pure tournament, paired-seed, and Bradley-Terry rating domain contracts.

Salvaged from agudo/evaluator/domain.py (paired seeds, side-swap fixtures,
fail-closed fixture validation, and batch order-independent Elo-400 BT fit).
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any


class EvaluationError(RuntimeError):
    """Raised when tournament state or evidence is invalid."""


@dataclass(frozen=True)
class Candidate:
    policy_hash: str
    name: str
    step: int
    source_run_id: str
    kind: str = "checkpoint"  # "checkpoint", "cheese", "external"
    anchor: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_hash": self.policy_hash,
            "name": self.name,
            "step": self.step,
            "source_run_id": self.source_run_id,
            "kind": self.kind,
            "anchor": self.anchor,
        }


def canonical_digest(value: Mapping[str, Any] | Sequence[Any]) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def anchor_policy_hash(anchor_name: str) -> str:
    return hashlib.sha256(f"agudo2:anchor:{anchor_name}".encode("utf-8")).hexdigest()


def tournament_id(pool_id: str, ordinal: int, candidates: Sequence[Candidate]) -> str:
    body = {
        "pool_id": pool_id,
        "ordinal": ordinal,
        "policies": sorted(c.policy_hash for c in candidates),
    }
    return f"{pool_id}-t{ordinal:06d}-{canonical_digest(body)[:12]}"


def round_robin_pairs(candidates: Sequence[Candidate]) -> list[tuple[Candidate, Candidate]]:
    ordered = sorted(candidates, key=lambda c: c.policy_hash)
    return list(itertools.combinations(ordered, 2))


def _hash_prefix(left: Candidate, right: Candidate) -> int:
    identity = f"{min(left.policy_hash, right.policy_hash)}:{max(left.policy_hash, right.policy_hash)}"
    digest = hashlib.sha256(identity.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def _splitmix64(value: int) -> int:
    mask = (1 << 64) - 1
    value = (value + 0x9E3779B97F4A7C15) & mask
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & mask
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & mask
    return (value ^ (value >> 31)) & mask


def paired_games(
    left: Candidate,
    right: Candidate,
    *,
    tournament_seed: int,
    seed_pairs: int,
    seed_pair_offset: int = 0,
) -> list[dict[str, Any]]:
    """Generate deterministic paired-seed, team-side-swapped 1v1 fixtures."""
    games: list[dict[str, Any]] = []
    for pair_index in range(seed_pair_offset, seed_pair_offset + seed_pairs):
        seed = _splitmix64(tournament_seed ^ pair_index ^ _hash_prefix(left, right)) & ((1 << 63) - 1)
        games.extend(
            [
                {
                    "left_policy_hash": left.policy_hash,
                    "right_policy_hash": right.policy_hash,
                    "blue_policy_hash": left.policy_hash,
                    "orange_policy_hash": right.policy_hash,
                    "seed": seed,
                    "side": 0,
                },
                {
                    "left_policy_hash": left.policy_hash,
                    "right_policy_hash": right.policy_hash,
                    "blue_policy_hash": right.policy_hash,
                    "orange_policy_hash": left.policy_hash,
                    "seed": seed,
                    "side": 1,
                },
            ]
        )
    return games


def _solve(matrix: list[list[float]], vector: list[float]) -> list[float]:
    size = len(vector)
    augmented = [row[:] + [vector[i]] for i, row in enumerate(matrix)]
    for col in range(size):
        pivot = max(range(col, size), key=lambda r: abs(augmented[r][col]))
        if abs(augmented[pivot][col]) < 1e-12:
            raise EvaluationError("rating information matrix is singular")
        augmented[col], augmented[pivot] = augmented[pivot], augmented[col]
        scale = augmented[col][col]
        augmented[col] = [v / scale for v in augmented[col]]
        for row in range(size):
            if row == col:
                continue
            factor = augmented[row][col]
            if factor:
                augmented[row] = [
                    l - factor * r for l, r in zip(augmented[row], augmented[col], strict=True)
                ]
    return [augmented[i][-1] for i in range(size)]


def _inverse_diagonal(matrix: list[list[float]]) -> list[float]:
    diag: list[float] = []
    for col in range(len(matrix)):
        unit = [0.0] * len(matrix)
        unit[col] = 1.0
        diag.append(_solve(matrix, unit)[col])
    return diag


RLGYM_ANCHOR_NAME = "external_nexto"
RLGYM_ANCHOR_ELO_BY_MODE: dict[str, float] = {
    "1v1": 1102.0,
    "2v2": 1596.0,
    "3v3": 1512.0,
}

# Calibrated RLGym-scale fallback anchor when saturated external_nexto is omitted
RLGYM_RIPPLE_ANCHOR_NAME = "external_ripple"
RLGYM_RIPPLE_ANCHOR_ELO_BY_MODE: dict[str, float] = {
    "1v1": 1398.7,
    "2v2": 2243.1,
    "3v3": 2085.0,
}


def anchor_elo_for_mode(mode: str = "1v1", default: float = 1102.0) -> float:
    return RLGYM_ANCHOR_ELO_BY_MODE.get(mode.strip().lower(), default)


def ripple_anchor_elo_for_mode(mode: str = "1v1", default: float = 1398.7) -> float:
    return RLGYM_RIPPLE_ANCHOR_ELO_BY_MODE.get(mode.strip().lower(), default)


def fit_bradley_terry(
    candidates: Sequence[Candidate],
    results: Iterable[Mapping[str, Any]],
    *,
    anchor_hash: str,
    anchor_elo: float = 1102.0,
    prior_elo_std: float = 600.0,
) -> dict[str, dict[str, float]]:
    """Fit a batch, order-independent MAP Bradley-Terry model on an Elo-400 scale.

    Applies a real Gaussian L2 prior N(0, prior_elo_std^2) to free theta parameters
    (`gradient -= lambda * theta`, `information += lambda`), preventing 100%-0%
    sweeps from drifting to extreme ratings while yielding finite Laplace 95% CIs.
    """
    hashes = sorted({c.policy_hash for c in candidates})
    if anchor_hash not in hashes:
        raise EvaluationError("rating anchor is not in the candidate set")

    evidence: list[tuple[str, str, float, int]] = []
    for raw in results:
        left = str(raw["left_policy_hash"])
        right = str(raw["right_policy_hash"])
        score = float(raw["left_score"])
        if left not in hashes or right not in hashes or left == right or score not in {0.0, 0.5, 1.0}:
            raise EvaluationError("invalid tournament result for rating fit")
        count = int(raw.get("count", 1))
        if count < 1:
            raise EvaluationError("tournament result count must be positive")
        evidence.append((left, right, score, count))
    if not evidence:
        raise EvaluationError("cannot fit ratings without game results")

    scale = 400.0 / math.log(10.0)
    tau = max(1e-3, float(prior_elo_std) / scale)
    l2_lambda = 1.0 / (tau * tau)

    free = [h for h in hashes if h != anchor_hash]
    index = {h: i for i, h in enumerate(free)}
    theta = {h: 0.0 for h in hashes}
    information: list[list[float]] = []

    for _ in range(100):
        gradient = [0.0] * len(free)
        information = [[0.0] * len(free) for _ in free]
        for left, right, score, count in evidence:
            delta = max(-30.0, min(30.0, theta[left] - theta[right]))
            prob = 1.0 / (1.0 + math.exp(-delta))
            weight = prob * (1.0 - prob)
            if left != anchor_hash:
                li = index[left]
                gradient[li] += count * (score - prob)
                information[li][li] += count * weight
            if right != anchor_hash:
                ri = index[right]
                gradient[ri] -= count * (score - prob)
                information[ri][ri] += count * weight
            if left != anchor_hash and right != anchor_hash:
                li, ri = index[left], index[right]
                information[li][ri] -= count * weight
                information[ri][li] -= count * weight
        # Real Gaussian L2 prior on theta: gradient -= lambda * theta, hessian += lambda
        for pos, h in enumerate(free):
            gradient[pos] -= l2_lambda * theta[h]
            information[pos][pos] += l2_lambda
        update = _solve(information, gradient)
        max_upd = max((abs(v) for v in update), default=0.0)
        for h, val in zip(free, update, strict=True):
            theta[h] += max(-1.0, min(1.0, val))
        if max_upd < 1e-9:
            break

    variances = _inverse_diagonal(information) if free else []
    output = {
        anchor_hash: {
            "elo": float(anchor_elo),
            "standard_error": 0.0,
            "lower_95": float(anchor_elo),
            "upper_95": float(anchor_elo),
        }
    }
    for h, var in zip(free, variances, strict=True):
        elo = float(anchor_elo) + theta[h] * scale
        se = math.sqrt(max(0.0, var)) * scale
        output[h] = {
            "elo": elo,
            "standard_error": se,
            "lower_95": elo - 1.96 * se,
            "upper_95": elo + 1.96 * se,
        }
    return output
