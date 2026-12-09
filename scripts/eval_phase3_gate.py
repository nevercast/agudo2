#!/usr/bin/env python3
"""Phase-3 Statistical Gate Evaluator (90-game 3-mode pooled H2H + paired OP GD 95% CI).

Implements exact AGENTS.md & GEN5_PLAN.md significance standards:
  - 30 side-swapped games/mode x 3 modes = 90 pooled games (--seed-pairs 15)
  - Exact two-sided binomial p-value (GO: >= 55/90 = 61.1%, p < 0.05, no mode < 40.0%)
  - Paired seed-pair Open-Play Goal Differential 95% CI + two-sided paired t-test
  - Separate Kickoff (KO) and Open-Play (OP) goal reporting per mode and pooled.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.eval.fast_batch import BatchedEvalContext


def _eval_pair(
    ctx: BatchedEvalContext,
    cand_name: str,
    cand_path: Path,
    ref_name: str,
    ref_path: Path,
    *,
    modes: list[int],
    seed_pairs: int,
    temp: float,
    regulation_seconds: float,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    per_mode: dict[str, Any] = {}
    all_pair_op_gd: list[int] = []
    tot_games = tot_w = tot_d = tot_l = 0
    tot_gf = tot_ga = tot_kof = tot_koa = tot_opf = tot_opa = 0
    min_mode_wr = 1.0

    for ts in modes:
        mode = f"{ts}v{ts}"
        ev = ctx.eval_matchup(
            bundle=cand_path,
            opp_spec=str(ref_path),
            team_size=ts,
            temp=temp,
            seed_pairs=seed_pairs,
            regulation_seconds=regulation_seconds,
            base_seed=910000 + ts * 10000,
        )
        per_mode[mode] = ev
        min_mode_wr = min(min_mode_wr, float(ev["winrate"]))
        tot_games += int(ev["games"])
        tot_w += int(ev["wins"])
        tot_d += int(ev["draws"])
        tot_l += int(ev["losses"])
        tot_gf += int(ev["goals_for"])
        tot_ga += int(ev["goals_against"])
        tot_kof += int(ev["ko_for"])
        tot_koa += int(ev["ko_against"])
        tot_opf += int(ev["open_for"])
        tot_opa += int(ev["open_against"])
        all_pair_op_gd.extend(ev.get("pair_op_gd_list", []))
        print(
            f"  [H2H {mode}] {cand_name} vs {ref_name}: "
            f"wr={ev['winrate']*100:5.1f}% +- {ev['se']*100:4.1f}% "
            f"({ev['wins']}-{ev['draws']}-{ev['losses']}) | "
            f"g {ev['goals_for']}-{ev['goals_against']} "
            f"(KO {ev['ko_for']}-{ev['ko_against']}, OP {ev['open_for']}-{ev['open_against']}) | "
            f"pair_OP_GD={ev['pair_op_gd_mean']:+.2f} [{ev['pair_op_gd_ci95_lo']:+.2f}, {ev['pair_op_gd_ci95_hi']:+.2f}]",
            flush=True,
        )

    pts = float(tot_w) + 0.5 * float(tot_d)
    wr = pts / max(tot_games, 1)
    se = math.sqrt(max(wr * (1.0 - wr), 1e-4) / max(tot_games, 1))
    # Exact two-sided binomial p-value on rounded-down integer points (conservative for half-point draws)
    # plus decisive-game binomial p-value (wins vs wins+losses)
    k_cons = int(math.floor(pts))
    p_binom_all = float(stats.binomtest(k_cons, tot_games, 0.5, alternative="two-sided").pvalue) if tot_games > 0 else 1.0
    decisive = tot_w + tot_l
    p_binom_dec = float(stats.binomtest(tot_w, decisive, 0.5, alternative="two-sided").pvalue) if decisive > 0 else 1.0

    gd_arr = np.asarray(all_pair_op_gd, dtype=np.float64)
    n_pairs_tot = int(gd_arr.size)
    gd_mean = float(gd_arr.mean()) if n_pairs_tot > 0 else 0.0
    gd_se = float(gd_arr.std(ddof=1) / math.sqrt(n_pairs_tot)) if n_pairs_tot > 1 else 0.0
    t_crit = float(stats.t.ppf(0.975, df=max(n_pairs_tot - 1, 1))) if n_pairs_tot > 1 else 1.96
    gd_lo = gd_mean - t_crit * gd_se
    gd_hi = gd_mean + t_crit * gd_se
    if n_pairs_tot > 1 and gd_se > 1e-12:
        p_op_gd = float(stats.ttest_1samp(gd_arr, 0.0).pvalue)
    else:
        p_op_gd = 1.0

    wr_go = (pts >= 55.0 if tot_games == 90 else (wr > 0.5 and p_binom_all < 0.05)) and (min_mode_wr >= 0.40)
    op_gd_go = (gd_lo > 0.0) and (min_mode_wr >= 0.40)
    go_verdict = bool(wr_go or op_gd_go)

    pooled = {
        "cand": cand_name,
        "ref": ref_name,
        "cand_path": str(cand_path),
        "ref_path": str(ref_path),
        "modes": modes,
        "games": tot_games,
        "wins": tot_w,
        "draws": tot_d,
        "losses": tot_l,
        "points": round(pts, 1),
        "winrate": round(wr, 4),
        "se": round(se, 4),
        "ci95": [round(max(0.0, wr - 1.96 * se), 4), round(min(1.0, wr + 1.96 * se), 4)],
        "min_mode_wr": round(min_mode_wr, 4),
        "p_binom_two_sided": round(p_binom_all, 6),
        "p_binom_decisive": round(p_binom_dec, 6),
        "goals_for": tot_gf,
        "goals_against": tot_ga,
        "ko_for": tot_kof,
        "ko_against": tot_koa,
        "open_for": tot_opf,
        "open_against": tot_opa,
        "pair_op_gd_n": n_pairs_tot,
        "pair_op_gd_mean": round(gd_mean, 4),
        "pair_op_gd_se": round(gd_se, 4),
        "pair_op_gd_ci95": [round(gd_lo, 4), round(gd_hi, 4)],
        "pair_op_gd_p_two_sided": round(p_op_gd, 6),
        "wr_go": wr_go,
        "op_gd_go": op_gd_go,
        "go_verdict": go_verdict,
        "wall_s": round(time.perf_counter() - t0, 1),
        "per_mode": per_mode,
    }
    print(
        f"==> POOLED ({tot_games}g) {cand_name} vs {ref_name}: "
        f"wr={wr*100:5.1f}% +- {se*100:4.1f}% (pts={pts:.1f}/{tot_games}, p={p_binom_all:.4f}, min_mode={min_mode_wr*100:.1f}%) | "
        f"g {tot_gf}-{tot_ga} (KO {tot_kof}-{tot_koa}, OP {tot_opf}-{tot_opa}) | "
        f"pair_OP_GD={gd_mean:+.2f} [{gd_lo:+.2f}, {gd_hi:+.2f}] (p={p_op_gd:.4f}) | "
        f"GO={go_verdict} [{pooled['wall_s']}s]",
        flush=True,
    )
    return pooled


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase-3 90-game 3-mode H2H Gate Evaluator")
    ap.add_argument("--cand-name", required=True)
    ap.add_argument("--cand-bundle", required=True)
    ap.add_argument("--ref-name", required=True)
    ap.add_argument("--ref-bundle", required=True)
    ap.add_argument("--modes", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--seed-pairs", type=int, default=15)
    ap.add_argument("--regulation-seconds", type=float, default=180.0)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--json-out", required=True)
    args = ap.parse_args()

    ctx = BatchedEvalContext(device=args.device, sim_threads=int(args.workers))
    res = _eval_pair(
        ctx,
        args.cand_name,
        Path(args.cand_bundle),
        args.ref_name,
        Path(args.ref_bundle),
        modes=args.modes,
        seed_pairs=args.seed_pairs,
        temp=args.temp,
        regulation_seconds=args.regulation_seconds,
    )
    out = Path(args.json_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"Saved H2H gate report -> {out}", flush=True)


if __name__ == "__main__":
    main()
