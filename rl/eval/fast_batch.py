"""High-throughput batched GPU/CPU evaluator for multi-mode H2H and external Gauntlets.

Replaces the slow `num_arenas=1, batch=1, CPU-only, reload-per-game` worker loop with:
  1. Cached model/bot instances on CUDA (or CPU) — loaded ONCE per session.
  2. Two paired `SimGroup`s of `seed_pairs` arenas each (exact identical kickoff RNG,
     strictly side-swapped Blue vs Orange) stepped concurrently in C++.
  3. Zero `get_arena_state()` overhead for `EntityTx` vs `EntityTx` H2H (reads
     `buf.entities` directly into two bf16 GPU batches of size `2 * seed_pairs * team_size`).
  4. Single batched GPU forward pass per step for all 5 PyTorch external anchors
     (`element`, `necto`, `nexto`, `london`, `chronos`).
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rl.eval.bots import (
    ACTION_TABLE_90,
    ChronosBot,
    ElementBot,
    GalactusBot,
    LondonBot,
    NectoBot,
    NextoBot,
)
from rl.models import (
    FACTORED_OFFSETS,
    ActorCriticEntityTx,
    factored_bins_to_controls,
    greedy_factored_controls,
)
from rl.zoo.bundle import load_checkpoint_bundle
from sim_core import TERMINAL_NORMAL, make_sim_group

REPO_ROOT = Path(__file__).resolve().parents[2]
EXTERNAL_BOT_NAMES = frozenset({"element", "necto", "nexto", "london", "chronos", "galactus"})


def _resolve_device(device: str) -> torch.device:
    d = str(device or "auto").strip().lower()
    if d == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(d)


def _normal_one_sided_p(points: float, n_games: int, p0: float = 0.5) -> float:
    if n_games <= 0:
        return 1.0
    wr = points / float(n_games)
    se0 = math.sqrt(p0 * (1.0 - p0) / float(n_games))
    z = (wr - p0) / max(se0, 1e-9)
    return 0.5 * math.erfc(z / math.sqrt(2.0))


@torch.inference_mode()
def _entity_tx_act_batch(
    model: ActorCriticEntityTx,
    ent: torch.Tensor,
    emask: torch.Tensor,
    amask: torch.Tensor,
    *,
    device: torch.device,
    use_bf16: bool,
    temperature: float = 0.0,
    rng_gen: torch.Generator | None = None,
) -> torch.Tensor:
    """Run one batched forward pass of EntityTx and return CPU float32 [B, 8] controls."""
    nb = device.type == "cuda"
    if ent.shape[1] > 8:
        trunk = getattr(model, "actor_trunk", None)
        pad_attn = getattr(trunk, "pad_cross_attn", None)
        pad_kv = getattr(pad_attn, "pad_kv", None)
        pad_dim = int(getattr(pad_kv, "in_features", 11))
        e_dev = ent[:, :8, :].to(device=device, dtype=torch.float32, non_blocking=nb)
        p_dev = ent[:, 8:, :pad_dim].to(device=device, dtype=torch.float32, non_blocking=nb)
        m_dev = emask[:, :8].to(device=device, non_blocking=nb)
    else:
        e_dev = ent.to(device=device, dtype=torch.float32, non_blocking=nb)
        p_dev = None
        m_dev = emask.to(device=device, non_blocking=nb)
    a_dev = amask.to(device=device, non_blocking=nb)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and device.type == "cuda")):
        logits = model.actor_logits(e_dev, m_dev, a_dev, pads=p_dev)
    if getattr(model, "is_factored", True):
        if temperature <= 0.0:
            _, ctrls = greedy_factored_controls(logits.float())
            return ctrls.cpu()
        bins_list = []
        lf = logits.float()
        for k in range(8):
            s, e = FACTORED_OFFSETS[k], FACTORED_OFFSETS[k + 1]
            probs = torch.softmax(lf[:, s:e] / float(temperature), dim=-1)
            if rng_gen is not None:
                probs_cpu = probs.cpu()
                bins_list.append(
                    torch.multinomial(probs_cpu, num_samples=1, generator=rng_gen).squeeze(-1)
                )
            else:
                bins_list.append(torch.multinomial(probs, num_samples=1).squeeze(-1))
        return factored_bins_to_controls(torch.stack(bins_list, dim=-1)).cpu()

    # Legacy discrete-90 EntityTx support
    lf = logits.float()
    if temperature <= 0.0:
        idxs = lf.argmax(dim=-1).cpu().numpy()
    else:
        probs = torch.softmax(lf / float(temperature), dim=-1)
        if rng_gen is not None:
            idxs = torch.multinomial(probs.cpu(), num_samples=1, generator=rng_gen).squeeze(-1).numpy()
        else:
            idxs = torch.multinomial(probs, num_samples=1).squeeze(-1).cpu().numpy()
    return torch.from_numpy(ACTION_TABLE_90[idxs].copy())


class BatchedEvalContext:
    """Reusable GPU/CPU model cache + paired-SimGroup multi-mode match evaluator."""

    def __init__(
        self,
        *,
        device: str = "auto",
        sim_threads: int = 0,
        use_bf16: bool = False,
        repo_root: str | Path = REPO_ROOT,
        nexto_hardcoded_kickoffs: bool = False,
    ) -> None:
        self.device = _resolve_device(device)
        self.use_bf16 = bool(use_bf16 and self.device.type == "cuda")
        self.repo_root = Path(repo_root)
        self.nexto_hardcoded_kickoffs = bool(nexto_hardcoded_kickoffs)
        if sim_threads > 0:
            self.sim_threads = int(sim_threads)
        else:
            self.sim_threads = max(2, os.cpu_count() or 4)
        self._entity_cache: dict[str, ActorCriticEntityTx] = {}
        self._ext_cache: dict[str, Any] = {}

    def _get_entity_model(self, bundle_path: str | Path) -> ActorCriticEntityTx:
        key = str(Path(bundle_path).resolve())
        model = self._entity_cache.get(key)
        if model is None:
            model, _, _ = load_checkpoint_bundle(key, device=self.device, load_train_state=False)
            model.eval()
            self._entity_cache[key] = model
        return model

    def _get_external_bot(
        self,
        opp_name: str,
        *,
        nexto_hardcoded_kickoffs: bool | None = None,
    ) -> Any:
        key = opp_name.strip().lower()
        use_nexto_ko = (
            self.nexto_hardcoded_kickoffs
            if nexto_hardcoded_kickoffs is None
            else bool(nexto_hardcoded_kickoffs)
        )
        cache_key = f"nexto:ko{int(use_nexto_ko)}" if key == "nexto" else key
        bot = self._ext_cache.get(cache_key)
        if bot is None:
            tp = self.repo_root / "third_party_bots"
            if key == "necto":
                bot = NectoBot(tp / "necto" / "necto-model.pt", device=self.device)
            elif key == "nexto":
                bot = NextoBot(
                    tp / "nexto" / "nexto-model.pt",
                    device=self.device,
                    hardcoded_kickoffs=use_nexto_ko,
                )
            elif key == "element":
                bot = ElementBot(tp / "element" / "model.p", device=self.device)
            elif key == "london":
                bot = LondonBot(tp / "redd", device=self.device)
            elif key == "chronos":
                bot = ChronosBot(tp / "chronos", device=self.device)
            elif key == "galactus":
                bot = GalactusBot(tp / "galactus", device=self.device, collision_meshes_dir=self.repo_root / "assets")
            else:
                raise ValueError(f"Unsupported external bot for batched eval: {opp_name!r}")
            self._ext_cache[cache_key] = bot
        return bot

    @torch.no_grad()
    def eval_matchup(
        self,
        *,
        bundle: str | Path | None = None,
        opp_spec: str = "",
        team_size: int = 1,
        temp: float = 0.0,
        seed_pairs: int = 15,
        regulation_seconds: float = 180.0,
        base_seed: int = 900000,
        kickoff_window_seconds: float = 5.0,
        model_a: torch.nn.Module | None = None,
        model_b: torch.nn.Module | None = None,
        snapshot_bank: list[Any] | None = None,
        kickoff_weight: float | None = None,
        action_temp: float | None = None,
        opp_temp: float | None = None,
        tick_skip: int = 8,
        action_delay: int = 7,
        rng_gen: torch.Generator | None = None,
    ) -> dict[str, Any]:
        """Run `2 * seed_pairs` paired side-swapped games in two concurrent SimGroups."""
        n_pairs = max(1, int(seed_pairs))
        ts = int(team_size)
        p_per_arena = 2 * ts
        t_skip = max(1, int(tick_skip))
        hz = 120.0 / float(t_skip)
        reg_steps = max(1, int(round(float(regulation_seconds) * hz)))
        ko_steps = int(round(float(kickoff_window_seconds) * hz))

        temp_a = float(action_temp) if action_temp is not None else float(temp)
        if opp_temp is not None:
            temp_b = float(opp_temp)
        elif action_temp is not None:
            temp_b = float(action_temp)
        else:
            temp_b = 0.0

        if model_a is None:
            if bundle is None:
                raise ValueError("eval_matchup requires either `bundle` or `model_a`.")
            resolved_model_a: Any = self._get_entity_model(bundle)
        else:
            resolved_model_a = model_a

        opp_key = str(opp_spec).strip().lower()
        is_external = (model_b is None) and (opp_key in EXTERNAL_BOT_NAMES)
        opp_bot = self._get_external_bot(opp_key) if is_external else None
        if model_b is not None:
            resolved_model_b: Any = model_b
        elif is_external:
            resolved_model_b = None
        else:
            if not str(opp_spec).strip():
                raise ValueError("eval_matchup requires either `opp_spec` or `model_b`.")
            resolved_model_b = self._get_entity_model(opp_spec)

        was_train_a = bool(getattr(resolved_model_a, "training", False))
        was_train_b = bool(getattr(resolved_model_b, "training", False)) if resolved_model_b is not None else False
        if hasattr(resolved_model_a, "eval"):
            resolved_model_a.eval()
        if resolved_model_b is not None and hasattr(resolved_model_b, "eval"):
            resolved_model_b.eval()

        # Split C++ worker threads evenly across the two paired side-swapped SimGroups
        t_per_grp = max(1, min(n_pairs, max(1, self.sim_threads // 2)))
        sim_kwargs: dict[str, Any] = {
            "num_arenas": n_pairs,
            "team_size": ts,
            "base_seed": int(base_seed),
            "num_threads": t_per_grp,
            "tick_skip": t_skip,
            "action_delay": min(t_skip - 1, max(0, int(action_delay))),
            "no_touch_seconds": 0.0,
            "max_episode_seconds": 0.0,
            "collision_meshes_dir": self.repo_root / "assets",
            "pin_memory": self.device.type == "cuda",
            "use_direct_controls": True,
        }
        # Both groups get the EXACT same base_seed so arena k in grp0 (A=Blue) and
        # arena k in grp1 (A=Orange) share identical paired kickoff RNG sequences.
        grp0, buf0 = make_sim_group(**sim_kwargs)
        grp1, buf1 = make_sim_group(**sim_kwargs)
        try:
            if snapshot_bank:
                matching = [
                    s for s in snapshot_bank if s.num_blue == ts and s.num_orange == ts
                ]
                if matching:
                    wk = 0.5 if kickoff_weight is None else max(0.0, min(1.0, float(kickoff_weight)))
                    grp0.push_snapshots(matching)
                    grp1.push_snapshots(matching)
                    grp0.set_setter_weights([wk, 0.0, 1.0 - wk])
                    grp1.set_setter_weights([wk, 0.0, 1.0 - wk])

            grp0.reset_all()
            grp1.reset_all()

            # Precompute flat player indices for Side A and Side B across grp0 (A=Blue) & grp1 (A=Orange)
            blue_idx = torch.tensor(
                [a * p_per_arena + lp for a in range(n_pairs) for lp in range(ts)],
                dtype=torch.long,
            )
            orange_idx = torch.tensor(
                [a * p_per_arena + lp for a in range(n_pairs) for lp in range(ts, p_per_arena)],
                dtype=torch.long,
            )
            n_half = blue_idx.numel()

            if is_external:
                opp_lps_0 = [lp for _a in range(n_pairs) for lp in range(ts, p_per_arena)]
                opp_lps_1 = [lp for _a in range(n_pairs) for lp in range(ts)]
                opp_lps_all = opp_lps_0 + opp_lps_1

            # Per-arena goal & kickoff counters: [0..n_pairs-1] = grp0 (A=Blue), [n_pairs..2*n_pairs-1] = grp1 (A=Orange)
            n_games = 2 * n_pairs
            ag = np.zeros(n_games, dtype=np.int64)
            og = np.zeros(n_games, dtype=np.int64)
            ako = np.zeros(n_games, dtype=np.int64)
            oko = np.zeros(n_games, dtype=np.int64)
            steps_since_ko = np.zeros(n_games, dtype=np.int64)

            for _ in range(reg_steps):
                if resolved_model_b is not None:
                    # Copy observations out of SimGroup buffers first, then overlap 7-tick
                    # C++ Bullet physics with GPU/CPU neural inference for both sides!
                    ent_a = torch.cat([buf0.entities[blue_idx], buf1.entities[orange_idx]], dim=0)
                    em_a = torch.cat([buf0.entity_mask[blue_idx], buf1.entity_mask[orange_idx]], dim=0)
                    am_a = torch.cat([buf0.action_mask[blue_idx], buf1.action_mask[orange_idx]], dim=0)
                    ent_b = torch.cat([buf0.entities[orange_idx], buf1.entities[blue_idx]], dim=0)
                    em_b = torch.cat([buf0.entity_mask[orange_idx], buf1.entity_mask[blue_idx]], dim=0)
                    am_b = torch.cat([buf0.action_mask[orange_idx], buf1.action_mask[blue_idx]], dim=0)

                    grp0.step_first_half_async()
                    grp1.step_first_half_async()

                    ctrls_a = _entity_tx_act_batch(
                        resolved_model_a,
                        ent_a,
                        em_a,
                        am_a,
                        device=self.device,
                        use_bf16=self.use_bf16,
                        temperature=temp_a,
                        rng_gen=rng_gen,
                    )
                    ctrls_b = _entity_tx_act_batch(
                        resolved_model_b,
                        ent_b,
                        em_b,
                        am_b,
                        device=self.device,
                        use_bf16=self.use_bf16,
                        temperature=temp_b,
                        rng_gen=rng_gen,
                    )

                    grp0.sync()
                    grp1.sync()
                    buf0.controls[blue_idx] = ctrls_a[:n_half]
                    buf1.controls[orange_idx] = ctrls_a[n_half:]
                    buf0.controls[orange_idx] = ctrls_b[:n_half]
                    buf1.controls[blue_idx] = ctrls_b[n_half:]
                    grp0.step_second_half_async()
                    grp1.step_second_half_async()
                    grp0.sync()
                    grp1.sync()
                else:
                    # External bot path needs get_arena_state() while job_in_flight == False
                    ent_a = torch.cat([buf0.entities[blue_idx], buf1.entities[orange_idx]], dim=0)
                    em_a = torch.cat([buf0.entity_mask[blue_idx], buf1.entity_mask[orange_idx]], dim=0)
                    am_a = torch.cat([buf0.action_mask[blue_idx], buf1.action_mask[orange_idx]], dim=0)
                    ctrls_a = _entity_tx_act_batch(
                        resolved_model_a,
                        ent_a,
                        em_a,
                        am_a,
                        device=self.device,
                        use_bf16=self.use_bf16,
                        temperature=temp_a,
                        rng_gen=rng_gen,
                    )
                    buf0.controls[blue_idx] = ctrls_a[:n_half]
                    buf1.controls[orange_idx] = ctrls_a[n_half:]

                    assert opp_bot is not None
                    st0 = [grp0.get_arena_state(a) for a in range(n_pairs)]
                    st1 = [grp1.get_arena_state(a) for a in range(n_pairs)]
                    opp_states = [s for s in st0 for _ in range(ts)] + [s for s in st1 for _ in range(ts)]
                    opp_am = torch.cat([buf0.action_mask[orange_idx], buf1.action_mask[blue_idx]], dim=0)
                    _, ctrls_b_np = opp_bot.act_batch_controls(
                        opp_states, opp_lps_all, opp_am, need_action90=False
                    )
                    ctrls_b = torch.from_numpy(np.ascontiguousarray(ctrls_b_np, dtype=np.float32))
                    buf0.controls[orange_idx] = ctrls_b[:n_half]
                    buf1.controls[blue_idx] = ctrls_b[n_half:]

                    grp0.step_first_half_async()
                    grp1.step_first_half_async()
                    grp0.sync()
                    grp1.sync()
                    grp0.step_second_half_async()
                    grp1.step_second_half_async()
                    grp0.sync()
                    grp1.sync()

                steps_since_ko += 1

                # Vectorized goal & kickoff tracking (1 terminal/reward per arena via player slot 0)
                t0 = buf0.terminals[0::p_per_arena].numpy()
                if np.any(t0 == TERMINAL_NORMAL):
                    r0 = buf0.rewards[0::p_per_arena, 0].numpy()
                    for a in np.nonzero(t0 == TERMINAL_NORMAL)[0]:
                        ai = int(a)
                        is_ko = int(steps_since_ko[ai] <= ko_steps)
                        if r0[ai] > 0.0:
                            ag[ai] += 1
                            ako[ai] += is_ko
                        elif r0[ai] < 0.0:
                            og[ai] += 1
                            oko[ai] += is_ko
                        steps_since_ko[ai] = 0

                t1 = buf1.terminals[0::p_per_arena].numpy()
                if np.any(t1 == TERMINAL_NORMAL):
                    r1 = buf1.rewards[0::p_per_arena, 0].numpy()
                    for a in np.nonzero(t1 == TERMINAL_NORMAL)[0]:
                        ai = int(a)
                        gi = n_pairs + ai
                        is_ko = int(steps_since_ko[gi] <= ko_steps)
                        if r1[ai] > 0.0:
                            # In grp1, Blue (slot 0) is Opponent
                            og[gi] += 1
                            oko[gi] += is_ko
                        elif r1[ai] < 0.0:
                            ag[gi] += 1
                            ako[gi] += is_ko
                        steps_since_ko[gi] = 0
        finally:
            del grp0, grp1, buf0, buf1
            if was_train_a and hasattr(resolved_model_a, "train"):
                resolved_model_a.train()
            if resolved_model_b is not None and was_train_b and hasattr(resolved_model_b, "train"):
                resolved_model_b.train()

        wins = int((ag > og).sum())
        draws = int((ag == og).sum())
        losses = int((ag < og).sum())
        pts = float(wins) + 0.5 * float(draws)
        wr = pts / float(n_games)
        se = math.sqrt(max(wr * (1.0 - wr), 1e-4) / float(n_games))
        ci95_lo = round(max(0.0, wr - 1.96 * se), 4)
        ci95_hi = round(min(1.0, wr + 1.96 * se), 4)
        p_val = _normal_one_sided_p(pts, n_games, p0=0.5)
        tot_ag = int(ag.sum())
        tot_og = int(og.sum())
        tot_ako = int(ako.sum())
        tot_oko = int(oko.sum())
        op_a = ag - ako
        op_o = og - oko
        pair_op_gd = (op_a[:n_pairs] - op_o[:n_pairs]) + (op_a[n_pairs:] - op_o[n_pairs:])
        pair_op_gd_f = pair_op_gd.astype(np.float64)
        p_gd_mean = float(pair_op_gd_f.mean()) if n_pairs > 0 else 0.0
        p_gd_se = float(pair_op_gd_f.std(ddof=1) / math.sqrt(n_pairs)) if n_pairs > 1 else 0.0
        return {
            "mode": f"{ts}v{ts}",
            "temp": float(temp_a),
            "opp": str(opp_spec) if str(opp_spec) else "in_memory_model_b",
            "games": n_games,
            "wins": wins,
            "draws": draws,
            "losses": losses,
            "points": round(pts, 1),
            "winrate": round(wr, 4),
            "win_rate": round(wr, 4),
            "se": round(se, 4),
            "ci95_lo": ci95_lo,
            "ci95_hi": ci95_hi,
            "ci95": [ci95_lo, ci95_hi],
            "p_value_one_sided": round(p_val, 6),
            "goals_for": tot_ag,
            "goals_against": tot_og,
            "goals_a": tot_ag,
            "goals_b": tot_og,
            "ko_for": tot_ako,
            "open_for": tot_ag - tot_ako,
            "ko_against": tot_oko,
            "open_against": tot_og - tot_oko,
            "ko_goals_a": tot_ako,
            "ko_goals_b": tot_oko,
            "open_goals_a": tot_ag - tot_ako,
            "open_goals_b": tot_og - tot_oko,
            "kickoff_goals_for": tot_ako,
            "open_play_goals_for": tot_ag - tot_ako,
            "kickoff_goals_against": tot_oko,
            "open_play_goals_against": tot_og - tot_oko,
            "pair_op_gd_list": [int(x) for x in pair_op_gd.tolist()],
            "pair_op_gd_mean": round(p_gd_mean, 4),
            "pair_op_gd_se": round(p_gd_se, 4),
            "pair_op_gd_ci95_lo": round(p_gd_mean - 1.96 * p_gd_se, 4),
            "pair_op_gd_ci95_hi": round(p_gd_mean + 1.96 * p_gd_se, 4),
        }

    @torch.no_grad()
    def eval_models_h2h(
        self,
        *,
        model_a: torch.nn.Module,
        model_b: torch.nn.Module,
        team_size: int = 1,
        seed_pairs: int = 15,
        regulation_seconds: float = 180.0,
        base_seed: int = 900000,
        action_temp: float = 0.0,
        opp_temp: float | None = None,
        snapshot_bank: list[Any] | None = None,
        kickoff_weight: float | None = None,
        kickoff_window_seconds: float = 5.0,
        tick_skip: int = 8,
        action_delay: int = 7,
        label_b: str = "model_b",
        rng_gen: torch.Generator | None = None,
    ) -> dict[str, Any]:
        """Run paired side-swapped raw-policy H2H directly between two in-memory models."""
        return self.eval_matchup(
            bundle=None,
            opp_spec=label_b,
            team_size=team_size,
            temp=float(action_temp),
            seed_pairs=seed_pairs,
            regulation_seconds=regulation_seconds,
            base_seed=base_seed,
            kickoff_window_seconds=kickoff_window_seconds,
            model_a=model_a,
            model_b=model_b,
            snapshot_bank=snapshot_bank,
            kickoff_weight=kickoff_weight,
            action_temp=float(action_temp),
            opp_temp=(float(action_temp) if opp_temp is None else float(opp_temp)),
            tick_skip=tick_skip,
            action_delay=action_delay,
            rng_gen=rng_gen,
        )
