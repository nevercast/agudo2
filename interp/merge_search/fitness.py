"""Ripple-free multi-objective fitness, KO/OP balance scoring, and Pareto dominance tracking."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence


def assert_no_ripple_keys(obj: Any, *, context: str = "fitness") -> None:
    """Recursively assert that NO Ripple / BT-Elo key or opponent appears in optimization inputs."""
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            kl = str(k).lower()
            if "ripple" in kl:
                raise ValueError(f"Ripple leakage detected in {context}: forbidden key {k!r}")
            if kl in ("opp", "opp_spec", "opponent", "b_name") and "ripple" in str(v).lower():
                raise ValueError(f"Ripple leakage detected in {context}: forbidden opponent {v!r}")
            assert_no_ripple_keys(v, context=context)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            assert_no_ripple_keys(item, context=context)


@dataclass(frozen=True)
class MatchupStats:
    """Standardized single-matchup summary with strict Kickoff vs Open-Play goal separation."""

    key: str
    games: int
    wins: int
    draws: int
    losses: int
    winrate: float
    se: float
    ko_for: int
    ko_against: int
    op_for: int
    op_against: int
    slow_roller_goals_conceded: int = 0

    @property
    def op_gd_per_game(self) -> float:
        return (self.op_for - self.op_against) / float(max(self.games, 1))

    @property
    def ko_gd_per_game(self) -> float:
        return (self.ko_for - self.ko_against) / float(max(self.games, 1))

    @property
    def total_gd_per_game(self) -> float:
        return ((self.ko_for + self.op_for) - (self.ko_against + self.op_against)) / float(max(self.games, 1))

    @classmethod
    def from_eval_dict(cls, key: str, payload: Mapping[str, Any]) -> "MatchupStats":
        assert_no_ripple_keys({key: payload}, context=f"MatchupStats({key})")
        games = int(payload["games"])
        wins = int(payload.get("wins", 0))
        draws = int(payload.get("draws", 0))
        losses = int(payload.get("losses", max(0, games - wins - draws)))
        wr = float(payload.get("winrate", payload.get("win_rate", (wins + 0.5 * draws) / max(games, 1))))
        se = float(payload.get("se", math.sqrt(max(wr * (1.0 - wr), 1e-4) / max(games, 1))))
        ko_for = int(payload.get("ko_for", payload.get("kickoff_goals_for", 0)))
        ko_against = int(payload.get("ko_against", payload.get("kickoff_goals_against", 0)))
        op_for = int(payload.get("op_for", payload.get("open_for", payload.get("open_play_goals_for", 0))))
        op_against = int(
            payload.get("op_against", payload.get("open_against", payload.get("open_play_goals_against", 0)))
        )
        sr = int(
            payload.get(
                "slow_roller_goals_conceded",
                payload.get("behavioral", {}).get("cand", {}).get("slow_roller_goals_conceded", 0),
            )
        )
        return cls(
            key=key,
            games=games,
            wins=wins,
            draws=draws,
            losses=losses,
            winrate=wr,
            se=se,
            ko_for=ko_for,
            ko_against=ko_against,
            op_for=op_for,
            op_against=op_against,
            slow_roller_goals_conceded=sr,
        )


@dataclass(frozen=True)
class FitnessConfig:
    """Weights and parity guardrails for multi-objective manifold search (Ripple strictly excluded)."""

    # Primary matchup weights (sum doesn't need to be 1, scalarized objective)
    w_1v1_galactus: float = 2.50
    w_1v1_chronos: float = 0.80
    w_2v2_galactus: float = 1.20
    w_2v2_chronos: float = 0.60
    w_3v3_galactus: float = 0.80
    w_3v3_chronos: float = 0.50
    w_1v1_h2h_soup50: float = 0.60
    w_1v3_nexto: float = 0.50

    # Smooth Goal-Diff shaping removes the 0%-winrate plateau
    op_gd_weight: float = 0.25
    ko_gd_weight: float = 0.20
    gd_tanh_scale: float = 4.0

    # Asymmetric collapse penalties (prevents KO 0-215 or OP 10-97 degenerate specialists)
    ko_collapse_threshold_per_game: float = 2.0
    ko_collapse_penalty: float = 0.12
    op_collapse_threshold_per_game: float = 2.5
    op_collapse_penalty: float = 0.12

    # Parity floor penalties relative to existing soup frontier
    parity_floors: dict[str, float] = field(
        default_factory=lambda: {
            "1v1_chronos": 0.40,
            "2v2_chronos": 0.60,
            "2v2_galactus": 0.15,
            "3v3_chronos": 0.65,
            "3v3_galactus": 0.15,
            "1v1_h2h_soup50": 0.45,
        }
    )
    parity_hinge_penalty: float = 1.20

    # Milestone bonus when cracking GalactusV2 > 50% in 1v1
    galactus_50_bonus: float = 1.00

    # Strict monotonicity across Stage-1B gating: skipped expected matchups receive
    # pessimistic imputation + gate_skip_penalty so a gated-out candidate never outscores a gated-in one.
    gate_skip_penalty: float = 0.75


def score_single_matchup(stats: MatchupStats, cfg: FitnessConfig) -> float:
    """Compute smooth KO/OP-balanced score for a single matchup."""
    op_gd = stats.op_gd_per_game
    ko_gd = stats.ko_gd_per_game
    base = (
        stats.winrate
        + cfg.op_gd_weight * math.tanh(op_gd / cfg.gd_tanh_scale)
        + cfg.ko_gd_weight * math.tanh(ko_gd / cfg.gd_tanh_scale)
    )
    ko_coll = max(0.0, (-ko_gd) - cfg.ko_collapse_threshold_per_game)
    op_coll = max(0.0, (-op_gd) - cfg.op_collapse_threshold_per_game)
    return base - cfg.ko_collapse_penalty * ko_coll - cfg.op_collapse_penalty * op_coll


def compute_manifold_fitness(
    matchups: Mapping[str, MatchupStats | Mapping[str, Any]],
    cfg: FitnessConfig | None = None,
    *,
    expected_matchup_keys: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute Ripple-free scalarized fitness + component diagnostics from evaluated matchups.

    When `expected_matchup_keys` is provided (e.g., Stage 1A + Stage 1B), any missing key
    (skipped by a Stage-1B gate) is imputed with pessimistic worst-case stats and fixed
    weight normalization so a gated-out candidate cannot outscore a gated-in candidate.
    """
    assert_no_ripple_keys(matchups, context="compute_manifold_fitness")
    if expected_matchup_keys is not None:
        assert_no_ripple_keys(list(expected_matchup_keys), context="expected_matchup_keys")
    c = cfg or FitnessConfig()

    parsed: dict[str, MatchupStats] = {}
    for k, v in matchups.items():
        parsed[k] = v if isinstance(v, MatchupStats) else MatchupStats.from_eval_dict(k, v)

    weights = {
        "1v1_galactus": c.w_1v1_galactus,
        "1v1_chronos": c.w_1v1_chronos,
        "2v2_galactus": c.w_2v2_galactus,
        "2v2_chronos": c.w_2v2_chronos,
        "3v3_galactus": c.w_3v3_galactus,
        "3v3_chronos": c.w_3v3_chronos,
        "1v1_h2h_soup50": c.w_1v1_h2h_soup50,
        "1v3_nexto": c.w_1v3_nexto,
    }

    all_keys = list(dict.fromkeys([*parsed.keys(), *(expected_matchup_keys or ())]))
    total_score = 0.0
    total_w = 0.0
    per_matchup_scores: dict[str, float] = {}
    parity_penalty = 0.0
    skipped_keys: list[str] = []

    for key in all_keys:
        w = weights.get(key, 0.5)
        if key in parsed:
            st = parsed[key]
        else:
            skipped_keys.append(key)
            # Pessimistic worst-case fallback (0% WR, -5 KO GD/g, -6 OP GD/g)
            st = MatchupStats(
                key=key,
                games=8,
                wins=0,
                draws=0,
                losses=8,
                winrate=0.0,
                se=0.0,
                ko_for=0,
                ko_against=40,
                op_for=0,
                op_against=48,
            )
        ms = score_single_matchup(st, c)
        per_matchup_scores[key] = round(ms, 6)
        total_score += w * ms
        total_w += w

        floor = c.parity_floors.get(key)
        if floor is not None and st.winrate < floor:
            parity_penalty += c.parity_hinge_penalty * (floor - st.winrate)

    norm_score = total_score / max(total_w, 1e-9)
    gal_bonus = 0.0
    if "1v1_galactus" in parsed and parsed["1v1_galactus"].winrate > 0.50:
        gal_bonus = c.galactus_50_bonus * (parsed["1v1_galactus"].winrate - 0.50)

    gate_penalty = c.gate_skip_penalty * float(len(skipped_keys))
    final_fitness = norm_score - parity_penalty - gate_penalty + gal_bonus
    return {
        "fitness": float(final_fitness),
        "normalized_matchup_score": float(norm_score),
        "parity_penalty": float(parity_penalty),
        "gate_skip_penalty": float(gate_penalty),
        "skipped_matchups": skipped_keys,
        "galactus_50_bonus": float(gal_bonus),
        "per_matchup_scores": per_matchup_scores,
    }


def pareto_nondominated_indices(
    objective_vectors: Sequence[Sequence[float]],
) -> list[int]:
    """Return sorted indices of Pareto non-dominated points (all objectives maximized)."""
    n = len(objective_vectors)
    if n == 0:
        return []
    keep: list[int] = []
    for i in range(n):
        vi = objective_vectors[i]
        dominated = False
        for j in range(n):
            if i == j:
                continue
            vj = objective_vectors[j]
            if all(vj[k] >= vi[k] for k in range(len(vi))) and any(vj[k] > vi[k] for k in range(len(vi))):
                dominated = True
                break
        if not dominated:
            keep.append(i)
    return keep
