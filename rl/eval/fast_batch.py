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
EXTERNAL_BOT_NAMES = frozenset({"element", "necto", "nexto", "london", "chronos"})


def _resolve_device(device: str) -> torch.device:
    d = str(device or "auto").strip().lower()
    if d == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(d)


@torch.no_grad()
def _entity_tx_act_batch(
    model: ActorCriticEntityTx,
    ent: torch.Tensor,
    emask: torch.Tensor,
    amask: torch.Tensor,
    *,
    device: torch.device,
    use_bf16: bool,
    temperature: float = 0.0,
) -> torch.Tensor:
    """Run one batched forward pass of EntityTx and return CPU float32 [B, 8] controls."""
    e_dev = ent.to(device=device, dtype=torch.float32, non_blocking=True)
    m_dev = emask.to(device=device, non_blocking=True)
    a_dev = amask.to(device=device, non_blocking=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and device.type == "cuda")):
        logits = model.actor_logits(e_dev, m_dev, a_dev)
    if getattr(model, "is_factored", True):
        if temperature <= 0.0:
            _, ctrls = greedy_factored_controls(logits.float())
            return ctrls.cpu()
        bins_list = []
        lf = logits.float()
        for k in range(8):
            s, e = FACTORED_OFFSETS[k], FACTORED_OFFSETS[k + 1]
            probs = torch.softmax(lf[:, s:e] / float(temperature), dim=-1)
            bins_list.append(torch.multinomial(probs, num_samples=1).squeeze(-1))
        return factored_bins_to_controls(torch.stack(bins_list, dim=-1)).cpu()

    # Legacy discrete-90 EntityTx support
    lf = logits.float()
    if temperature <= 0.0:
        idxs = lf.argmax(dim=-1).cpu().numpy()
    else:
        probs = torch.softmax(lf / float(temperature), dim=-1)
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
    ) -> None:
        self.device = _resolve_device(device)
        self.use_bf16 = bool(use_bf16 and self.device.type == "cuda")
        self.repo_root = Path(repo_root)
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

    def _get_external_bot(self, opp_name: str) -> Any:
        key = opp_name.strip().lower()
        bot = self._ext_cache.get(key)
        if bot is None:
            tp = self.repo_root / "third_party_bots"
            if key == "necto":
                bot = NectoBot(tp / "necto" / "necto-model.pt", device=self.device)
            elif key == "nexto":
                bot = NextoBot(tp / "nexto" / "nexto-model.pt", device=self.device)
            elif key == "element":
                bot = ElementBot(tp / "element" / "model.p", device=self.device)
            elif key == "london":
                bot = LondonBot(tp / "redd", device=self.device)
            elif key == "chronos":
                bot = ChronosBot(tp / "chronos", device=self.device)
            else:
                raise ValueError(f"Unsupported external bot for batched eval: {opp_name!r}")
            self._ext_cache[key] = bot
        return bot

    @torch.no_grad()
    def eval_matchup(
        self,
        *,
        bundle: str | Path,
        opp_spec: str,
        team_size: int,
        temp: float = 0.0,
        seed_pairs: int = 15,
        regulation_seconds: float = 180.0,
        base_seed: int = 900000,
        kickoff_window_seconds: float = 5.0,
    ) -> dict[str, Any]:
        """Run `2 * seed_pairs` paired side-swapped games in two concurrent SimGroups."""
        n_pairs = max(1, int(seed_pairs))
        ts = int(team_size)
        p_per_arena = 2 * ts
        reg_steps = max(1, int(round(float(regulation_seconds) * 15.0)))
        ko_steps = int(round(float(kickoff_window_seconds) * 15.0))

        model_a = self._get_entity_model(bundle)
        opp_key = str(opp_spec).strip().lower()
        is_external = opp_key in EXTERNAL_BOT_NAMES
        opp_bot = self._get_external_bot(opp_key) if is_external else None
        model_b = None if is_external else self._get_entity_model(opp_spec)

        # Split C++ worker threads evenly across the two paired side-swapped SimGroups
        t_per_grp = max(1, min(n_pairs, self.sim_threads // 2))
        sim_kwargs: dict[str, Any] = {
            "num_arenas": n_pairs,
            "team_size": ts,
            "base_seed": int(base_seed),
            "num_threads": t_per_grp,
            "tick_skip": 8,
            "action_delay": 7,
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
            # 1) Batched EntityTx inference for Side A (ZERO get_arena_state!)
            ent_a = torch.cat([buf0.entities[blue_idx], buf1.entities[orange_idx]], dim=0)
            em_a = torch.cat([buf0.entity_mask[blue_idx], buf1.entity_mask[orange_idx]], dim=0)
            am_a = torch.cat([buf0.action_mask[blue_idx], buf1.action_mask[orange_idx]], dim=0)
            ctrls_a = _entity_tx_act_batch(
                model_a, ent_a, em_a, am_a, device=self.device, use_bf16=self.use_bf16, temperature=temp
            )
            buf0.controls[blue_idx] = ctrls_a[:n_half]
            buf1.controls[orange_idx] = ctrls_a[n_half:]

            # 2) Batched inference for Side B (EntityTx on GPU OR External bot batched on GPU!)
            if model_b is not None:
                ent_b = torch.cat([buf0.entities[orange_idx], buf1.entities[blue_idx]], dim=0)
                em_b = torch.cat([buf0.entity_mask[orange_idx], buf1.entity_mask[blue_idx]], dim=0)
                am_b = torch.cat([buf0.action_mask[orange_idx], buf1.action_mask[blue_idx]], dim=0)
                ctrls_b = _entity_tx_act_batch(
                    model_b, ent_b, em_b, am_b, device=self.device, use_bf16=self.use_bf16, temperature=0.0
                )
                buf0.controls[orange_idx] = ctrls_b[:n_half]
                buf1.controls[blue_idx] = ctrls_b[n_half:]
            else:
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

            # 3) Concurrent C++ stepping across both SimGroups
            grp0.step_first_half_async()
            grp1.step_first_half_async()
            grp0.sync()
            grp1.sync()
            grp0.step_second_half_async()
            grp1.step_second_half_async()
            grp0.sync()
            grp1.sync()

            steps_since_ko += 1

            # 4) Vectorized goal & kickoff tracking (1 terminal/reward per arena via player slot 0)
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

        pts_arr = np.where(ag > og, 1.0, np.where(ag == og, 0.5, 0.0))
        pts = float(pts_arr.sum())
        wr = pts / n_games
        se = math.sqrt(max(wr * (1.0 - wr), 1e-4) / n_games)
        tot_ag = int(ag.sum())
        tot_og = int(og.sum())
        tot_ako = int(ako.sum())
        tot_oko = int(oko.sum())
        return {
            "mode": f"{ts}v{ts}",
            "temp": float(temp),
            "opp": str(opp_spec),
            "games": n_games,
            "points": round(pts, 1),
            "winrate": round(wr, 4),
            "se": round(se, 4),
            "goals_for": tot_ag,
            "goals_against": tot_og,
            "ko_for": tot_ako,
            "open_for": tot_ag - tot_ako,
            "ko_against": tot_oko,
            "open_against": tot_og - tot_oko,
            "kickoff_goals_for": tot_ako,
            "open_play_goals_for": tot_ag - tot_ako,
            "kickoff_goals_against": tot_oko,
            "open_play_goals_against": tot_og - tot_oko,
        }
