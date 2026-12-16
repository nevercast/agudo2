"""Fast GPU-batched, Ripple-free multi-mode evaluator for manifold merge search."""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from rl.distill.fast_obs import (
    BatchedGalactusBallPredictor,
    RawStateBuffers,
    build_chronos_obs_batch,
    build_galactus_obs_batch,
)
from rl.eval.bots import ACTION90_MIRROR_X_T, ACTION_TABLE_90, ChronosBot, GalactusBot
from rl.eval.fast_batch import BatchedEvalContext
from rl.models import ActorCriticEntityTx, greedy_factored_controls
from rl.zoo.bundle import load_checkpoint_bundle
from sim_core import TERMINAL_NORMAL, make_sim_group

from interp.merge_search.fitness import MatchupStats, assert_no_ripple_keys
from interp.merge_search.recipes import apply_actor_vector_to_model


@dataclass(frozen=True)
class EvalStageSpec:
    """Specification for a single matchup inside Stage-1 prescreen or Stage-2 validation."""

    key: str                  # e.g. "1v1_galactus", "2v2_chronos", "1v1_h2h_soup50"
    opp_spec: str             # "galactus", "chronos", or path to EntityTx bundle
    team_size: int            # 1, 2, or 3
    seed_pairs: int           # paired side-swapped arenas (total games = 2 * seed_pairs)
    regulation_seconds: float # 180.0 for 1v1, 300.0 for 2v2/3v3
    base_seed: int = 910000
    kickoff_window_seconds: float = 10.0


DEFAULT_STAGE1A_SPECS: tuple[EvalStageSpec, ...] = (
    EvalStageSpec("1v1_galactus", "galactus", team_size=1, seed_pairs=4, regulation_seconds=180.0, base_seed=911000),
    EvalStageSpec("1v1_chronos", "chronos", team_size=1, seed_pairs=4, regulation_seconds=180.0, base_seed=912000),
)

DEFAULT_STAGE1B_SPECS: tuple[EvalStageSpec, ...] = (
    EvalStageSpec("2v2_galactus", "galactus", team_size=2, seed_pairs=4, regulation_seconds=300.0, base_seed=921000),
    EvalStageSpec("2v2_chronos", "chronos", team_size=2, seed_pairs=4, regulation_seconds=300.0, base_seed=922000),
)


@dataclass
class _CachedExternalSimEnv:
    grp0: Any
    buf0: Any
    grp1: Any
    buf1: Any
    raw0: RawStateBuffers
    raw1: RawStateBuffers
    pred0: BatchedGalactusBallPredictor | None
    pred1: BatchedGalactusBallPredictor | None
    init_snaps0: list[Any] | None
    init_snaps1: list[Any] | None
    blue_idx: torch.Tensor
    orange_idx: torch.Tensor
    opp_arena_idx: torch.Tensor
    opp_lp_0: torch.Tensor
    opp_lp_1: torch.Tensor
    uses_fast_raw: bool = True


class FastMultiModeEvaluator:
    """In-memory GPU/CPU evaluator using cached `SimGroup`s + single-sync GPU inference.

    Strictly forbids `external_ripple` at runtime to enforce the Ripple hold-out invariant.
    Caches `(grp0, buf0, grp1, buf1, raw0, raw1, pred0, pred1)` keyed by
    `(opp_low, team_size, seed_pairs, base_seed, sim_threads)`, executes both candidate and
    opponent inference on `device` (bf16 autocast on CUDA) with a single `.cpu()` sync per step,
    and provides `close()` to release resources cleanly.
    """

    def __init__(
        self,
        base_bundle_dir: str | Path,
        *,
        repo_root: str | Path = ".",
        device: str = "auto",
        use_bf16: bool = True,
        sim_threads: int = 0,
        cache_sim_groups: bool = True,
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        d = str(device or "auto").strip().lower()
        self.device = torch.device(
            "cuda" if (d == "auto" and torch.cuda.is_available()) else ("cpu" if d == "auto" else d)
        )
        self.use_bf16 = bool(use_bf16 and self.device.type == "cuda")
        self.sim_threads = int(sim_threads) if sim_threads > 0 else max(2, (os.cpu_count() or 4))
        self.cache_sim_groups = bool(cache_sim_groups)

        self.cand_model, _, _ = load_checkpoint_bundle(base_bundle_dir, device=self.device, load_train_state=False)
        self.cand_model.eval()
        self.base_state_dict = {k: v.clone() for k, v in self.cand_model.state_dict().items()}

        self._ref_models: dict[str, ActorCriticEntityTx] = {}
        self._chronos_bot: ChronosBot | None = None
        self._galactus_bot: GalactusBot | None = None
        self._mirror_t = ACTION90_MIRROR_X_T.to(self.device)
        self._action_table_dev = torch.from_numpy(ACTION_TABLE_90).to(device=self.device, dtype=torch.float32)
        self._fallback_ctx: BatchedEvalContext | None = None
        self._idx_cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._sim_cache: dict[tuple[str, int, int, int, int], _CachedExternalSimEnv] = {}

    def __enter__(self) -> "FastMultiModeEvaluator":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Release cached SimGroups, pinned buffers, ball predictors, and external bot weights."""
        for env in self._sim_cache.values():
            if env.pred0 is not None:
                env.pred0.reset()
            if env.pred1 is not None:
                env.pred1.reset()
        self._sim_cache.clear()
        self._idx_cache.clear()
        self._ref_models.clear()
        self._chronos_bot = None
        self._galactus_bot = None
        self._fallback_ctx = None
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _get_chronos(self) -> ChronosBot:
        if self._chronos_bot is None:
            self._chronos_bot = ChronosBot(self.repo_root / "third_party_bots" / "chronos", device=self.device)
        return self._chronos_bot

    def _get_galactus(self) -> GalactusBot:
        if self._galactus_bot is None:
            self._galactus_bot = GalactusBot(
                self.repo_root / "third_party_bots" / "galactus",
                device=self.device,
                collision_meshes_dir=self.repo_root / "assets",
            )
        return self._galactus_bot

    def _get_ref_model(self, bundle_path: str | Path) -> ActorCriticEntityTx:
        key = str(Path(bundle_path).resolve())
        mdl = self._ref_models.get(key)
        if mdl is None:
            mdl, _, _ = load_checkpoint_bundle(key, device=self.device, load_train_state=False)
            mdl.eval()
            self._ref_models[key] = mdl
        return mdl

    def _get_index_tensors(
        self, ts: int, n_pairs: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (ts, n_pairs)
        cached = self._idx_cache.get(key)
        if cached is not None:
            return cached
        p_per = 2 * ts
        blue_idx = torch.tensor([a * p_per + lp for a in range(n_pairs) for lp in range(ts)], dtype=torch.long)
        orange_idx = torch.tensor(
            [a * p_per + lp for a in range(n_pairs) for lp in range(ts, p_per)], dtype=torch.long
        )
        opp_arena_idx = torch.arange(n_pairs, dtype=torch.long, device=self.device).repeat_interleave(ts)
        opp_lp_0 = torch.arange(ts, p_per, dtype=torch.long, device=self.device).repeat(n_pairs)
        opp_lp_1 = torch.arange(0, ts, dtype=torch.long, device=self.device).repeat(n_pairs)
        out = (blue_idx, orange_idx, opp_arena_idx, opp_lp_0, opp_lp_1)
        self._idx_cache[key] = out
        return out

    def patch_candidate_weights(
        self,
        actor_vector: np.ndarray,
        key_slices: Sequence[tuple[str, slice, tuple[int, ...]]],
    ) -> None:
        """Swap candidate actor weights in-place on GPU/CPU with zero disk serialization."""
        apply_actor_vector_to_model(
            self.cand_model,
            actor_vector,
            key_slices,
            base_state_dict=self.base_state_dict,
        )
        self.cand_model.eval()

    @torch.inference_mode()
    def _cand_controls_dev(
        self,
        ent: torch.Tensor,
        emask: torch.Tensor,
        amask: torch.Tensor,
    ) -> torch.Tensor:
        """Run deterministic EntityTx forward pass returning `[B, 8]` float32 controls on `self.device`."""
        nb = self.device.type == "cuda"
        if ent.shape[1] > 8:
            trunk = getattr(self.cand_model, "actor_trunk", None)
            pad_attn = getattr(trunk, "pad_cross_attn", None)
            pad_kv = getattr(pad_attn, "pad_kv", None)
            pad_dim = int(getattr(pad_kv, "in_features", 11))
            e_dev = ent[:, :8, :].to(device=self.device, dtype=torch.float32, non_blocking=nb)
            p_dev = ent[:, 8:, :pad_dim].to(device=self.device, dtype=torch.float32, non_blocking=nb)
            m_dev = emask[:, :8].to(device=self.device, non_blocking=nb)
        else:
            e_dev = ent.to(device=self.device, dtype=torch.float32, non_blocking=nb)
            p_dev = None
            m_dev = emask.to(device=self.device, non_blocking=nb)
        a_dev = amask.to(device=self.device, non_blocking=nb)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
            logits = self.cand_model.actor_logits(e_dev, m_dev, a_dev, pads=p_dev)
        if getattr(self.cand_model, "is_factored", True):
            _, ctrls = greedy_factored_controls(logits.float())
            return ctrls
        return self._action_table_dev[logits.float().argmax(dim=-1)]

    def _get_or_create_sim_env(self, spec: EvalStageSpec, *, opp_kind: str) -> _CachedExternalSimEnv:
        n_pairs = max(1, int(spec.seed_pairs))
        ts = int(spec.team_size)
        t_per_grp = max(1, min(n_pairs, max(1, self.sim_threads // 2)))
        cache_key = (opp_kind, ts, n_pairs, int(spec.base_seed), t_per_grp)

        cached = self._sim_cache.get(cache_key) if self.cache_sim_groups else None
        if cached is not None:
            if cached.init_snaps0 is not None and cached.init_snaps1 is not None:
                cached.grp0.restore_snapshots(cached.init_snaps0)
                cached.grp1.restore_snapshots(cached.init_snaps1)
            else:
                cached.grp0.reset_all()
                cached.grp1.reset_all()
            if cached.pred0 is not None:
                cached.pred0.reset()
            if cached.pred1 is not None:
                cached.pred1.reset()
            return cached

        nb = self.device.type == "cuda"
        sim_kwargs: dict[str, Any] = {
            "num_arenas": n_pairs,
            "team_size": ts,
            "base_seed": int(spec.base_seed),
            "num_threads": t_per_grp,
            "tick_skip": 8,
            "action_delay": 7,
            "no_touch_seconds": 0.0,
            "max_episode_seconds": 0.0,
            "collision_meshes_dir": self.repo_root / "assets",
            "pin_memory": nb,
            "use_direct_controls": True,
        }
        grp0, buf0 = make_sim_group(**sim_kwargs)
        grp1, buf1 = make_sim_group(**sim_kwargs)
        grp0.reset_all()
        grp1.reset_all()

        uses_fast = hasattr(grp0, "fill_raw_states") and hasattr(grp1, "fill_raw_states")
        raw0 = RawStateBuffers(grp0, pin_memory=nb) if uses_fast else None  # type: ignore[assignment]
        raw1 = RawStateBuffers(grp1, pin_memory=nb) if uses_fast else None  # type: ignore[assignment]
        pred0 = BatchedGalactusBallPredictor(self.repo_root / "assets") if (uses_fast and opp_kind == "galactus") else None
        pred1 = BatchedGalactusBallPredictor(self.repo_root / "assets") if (uses_fast and opp_kind == "galactus") else None

        can_snap = hasattr(grp0, "capture_snapshot") and hasattr(grp0, "restore_snapshots")
        snaps0 = [grp0.capture_snapshot(a) for a in range(n_pairs)] if can_snap else None
        snaps1 = [grp1.capture_snapshot(a) for a in range(n_pairs)] if can_snap else None

        blue_idx, orange_idx, opp_arena_idx, opp_lp_0, opp_lp_1 = self._get_index_tensors(ts, n_pairs)

        env = _CachedExternalSimEnv(
            grp0=grp0,
            buf0=buf0,
            grp1=grp1,
            buf1=buf1,
            raw0=raw0,
            raw1=raw1,
            pred0=pred0,
            pred1=pred1,
            init_snaps0=snaps0,
            init_snaps1=snaps1,
            blue_idx=blue_idx,
            orange_idx=orange_idx,
            opp_arena_idx=opp_arena_idx,
            opp_lp_0=opp_lp_0,
            opp_lp_1=opp_lp_1,
            uses_fast_raw=uses_fast,
        )
        if self.cache_sim_groups:
            self._sim_cache[cache_key] = env
        return env

    @torch.inference_mode()
    def eval_spec(self, spec: EvalStageSpec) -> MatchupStats:
        """Evaluate the currently loaded `self.cand_model` on one `EvalStageSpec`."""
        assert_no_ripple_keys({"key": spec.key, "opp_spec": spec.opp_spec}, context="FastMultiModeEvaluator.eval_spec")
        opp_low = spec.opp_spec.strip().lower()
        if opp_low not in ("chronos", "galactus"):
            ref_mdl = self._get_ref_model(spec.opp_spec)
            if self._fallback_ctx is None:
                self._fallback_ctx = BatchedEvalContext(
                    device=str(self.device),
                    sim_threads=self.sim_threads,
                    use_bf16=self.use_bf16,
                    repo_root=self.repo_root,
                )
            res = self._fallback_ctx.eval_models_h2h(
                model_a=self.cand_model,
                model_b=ref_mdl,
                team_size=spec.team_size,
                seed_pairs=spec.seed_pairs,
                regulation_seconds=spec.regulation_seconds,
                base_seed=spec.base_seed,
                kickoff_window_seconds=spec.kickoff_window_seconds,
                label_b=spec.key,
            )
            return MatchupStats.from_eval_dict(spec.key, res)

        return self._eval_fast_external(spec, opp_kind=opp_low)

    @torch.inference_mode()
    def _eval_fast_external(self, spec: EvalStageSpec, *, opp_kind: str) -> MatchupStats:
        n_pairs = max(1, int(spec.seed_pairs))
        ts = int(spec.team_size)
        p_per = 2 * ts
        reg_steps = max(1, int(round(float(spec.regulation_seconds) * 15.0)))
        ko_steps = int(round(float(spec.kickoff_window_seconds) * 15.0))
        nb = self.device.type == "cuda"

        env = self._get_or_create_sim_env(spec, opp_kind=opp_kind)
        if not env.uses_fast_raw:
            if self._fallback_ctx is None:
                self._fallback_ctx = BatchedEvalContext(
                    device=str(self.device),
                    sim_threads=self.sim_threads,
                    use_bf16=self.use_bf16,
                    repo_root=self.repo_root,
                )
            res = self._fallback_ctx.eval_matchup(
                model_a=self.cand_model,
                opp_spec=opp_kind,
                team_size=ts,
                seed_pairs=n_pairs,
                regulation_seconds=spec.regulation_seconds,
                base_seed=spec.base_seed,
                kickoff_window_seconds=spec.kickoff_window_seconds,
            )
            return MatchupStats.from_eval_dict(spec.key, res)

        grp0, buf0 = env.grp0, env.buf0
        grp1, buf1 = env.grp1, env.buf1
        raw0, raw1 = env.raw0, env.raw1
        pred0, pred1 = env.pred0, env.pred1
        blue_idx, orange_idx = env.blue_idx, env.orange_idx
        opp_arena_idx, opp_lp_0, opp_lp_1 = env.opp_arena_idx, env.opp_lp_0, env.opp_lp_1
        n_half = blue_idx.numel()

        opp_bot = self._get_chronos() if opp_kind == "chronos" else self._get_galactus()

        n_games = 2 * n_pairs
        ag = np.zeros(n_games, dtype=np.int64)
        og = np.zeros(n_games, dtype=np.int64)
        ako = np.zeros(n_games, dtype=np.int64)
        oko = np.zeros(n_games, dtype=np.int64)
        steps_since_ko = np.zeros(n_games, dtype=np.int64)

        try:
            for _ in range(reg_steps):
                raw0.capture(grp0)
                raw1.capture(grp1)

                ent_a = torch.cat([buf0.entities[blue_idx], buf1.entities[orange_idx]], dim=0)
                em_a = torch.cat([buf0.entity_mask[blue_idx], buf1.entity_mask[orange_idx]], dim=0)
                am_a = torch.cat([buf0.action_mask[blue_idx], buf1.action_mask[orange_idx]], dim=0)
                o_am_d = torch.cat([buf0.action_mask[orange_idx], buf1.action_mask[blue_idx]], dim=0).to(
                    device=self.device, non_blocking=nb
                ).bool()

                grp0.step_first_half_async()
                grp1.step_first_half_async()

                # Compute BOTH candidate and opponent controls on GPU, then copy in ONE .cpu() sync
                ctrls_a_dev = self._cand_controls_dev(ent_a, em_a, am_a)

                b0, c0, p0 = raw0.to_device(self.device)
                b1, c1, p1 = raw1.to_device(self.device)
                if opp_kind == "chronos":
                    x0, mx0 = build_chronos_obs_batch(b0, c0, p0, opp_arena_idx, opp_lp_0)
                    x1, mx1 = build_chronos_obs_batch(b1, c1, p1, opp_arena_idx, opp_lp_1)
                    x_o = torch.cat([x0, x1], dim=0)
                    mx_o = torch.cat([mx0, mx1], dim=0)
                    # Keep third-party opp_bot strictly in FP32 to match canonical BatchedEvalContext / MatchSim
                    o_logits = opp_bot.policy(opp_bot.shared_head(x_o)).float()
                    o_logits = torch.where(mx_o.unsqueeze(-1), o_logits.index_select(1, self._mirror_t), o_logits)
                else:
                    assert pred0 is not None and pred1 is not None
                    bp0 = pred0.update(raw0.ball, step_ticks=8).to(device=self.device, non_blocking=nb)
                    bp1 = pred1.update(raw1.ball, step_ticks=8).to(device=self.device, non_blocking=nb)
                    x0 = build_galactus_obs_batch(b0, c0, p0, bp0, opp_arena_idx, opp_lp_0)
                    x1 = build_galactus_obs_batch(b1, c1, p1, bp1, opp_arena_idx, opp_lp_1)
                    x_o = torch.cat([x0, x1], dim=0)
                    # Keep third-party opp_bot strictly in FP32 to match canonical BatchedEvalContext / MatchSim
                    o_logits = opp_bot.policy(opp_bot.shared_head(x_o)).float()

                o_logits = o_logits.masked_fill(~o_am_d, -1e9)
                ctrls_b_dev = self._action_table_dev[o_logits.argmax(dim=-1)]

                ctrls_ab_cpu = torch.cat([ctrls_a_dev, ctrls_b_dev], dim=0).cpu()
                ctrls_a = ctrls_ab_cpu[: 2 * n_half]
                ctrls_b = ctrls_ab_cpu[2 * n_half :]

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

                steps_since_ko += 1

                t0 = buf0.terminals[0::p_per].numpy()
                if np.any(t0 == TERMINAL_NORMAL):
                    r0 = buf0.rewards[0::p_per, 0].numpy()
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
                        if pred0 is not None and pred0._age_ticks is not None:
                            pred0._age_ticks[ai] = 10_000

                t1 = buf1.terminals[0::p_per].numpy()
                if np.any(t1 == TERMINAL_NORMAL):
                    r1 = buf1.rewards[0::p_per, 0].numpy()
                    for a in np.nonzero(t1 == TERMINAL_NORMAL)[0]:
                        ai = int(a)
                        gi = n_pairs + ai
                        is_ko = int(steps_since_ko[gi] <= ko_steps)
                        if r1[ai] > 0.0:
                            og[gi] += 1
                            oko[gi] += is_ko
                        elif r1[ai] < 0.0:
                            ag[gi] += 1
                            ako[gi] += is_ko
                        steps_since_ko[gi] = 0
                        if pred1 is not None and pred1._age_ticks is not None:
                            pred1._age_ticks[ai] = 10_000
        finally:
            if not self.cache_sim_groups:
                del grp0, grp1, buf0, buf1

        wins = int((ag > og).sum())
        draws = int((ag == og).sum())
        losses = int((ag < og).sum())
        pts = float(wins) + 0.5 * float(draws)
        wr = pts / float(n_games)
        se = math.sqrt(max(wr * (1.0 - wr), 1e-4) / float(n_games))
        return MatchupStats(
            key=spec.key,
            games=n_games,
            wins=wins,
            draws=draws,
            losses=losses,
            winrate=round(wr, 4),
            se=round(se, 4),
            ko_for=int(ako.sum()),
            ko_against=int(oko.sum()),
            op_for=int((ag - ako).sum()),
            op_against=int((og - oko).sum()),
            slow_roller_goals_conceded=0,
        )

    def evaluate_candidate(
        self,
        actor_vector: np.ndarray,
        key_slices: Sequence[tuple[str, slice, tuple[int, ...]]],
        *,
        stage1a_specs: Sequence[EvalStageSpec] = DEFAULT_STAGE1A_SPECS,
        stage1b_specs: Sequence[EvalStageSpec] = DEFAULT_STAGE1B_SPECS,
        stage1b_gate_fn: Any = None,
    ) -> dict[str, MatchupStats]:
        """Evaluate candidate with optional 2-tier Stage-1 gating (1A fast 1v1 -> 1B 2v2)."""
        self.patch_candidate_weights(actor_vector, key_slices)
        results: dict[str, MatchupStats] = {}
        for sp in stage1a_specs:
            results[sp.key] = self.eval_spec(sp)

        if stage1b_specs and (stage1b_gate_fn is None or bool(stage1b_gate_fn(results))):
            for sp in stage1b_specs:
                results[sp.key] = self.eval_spec(sp)

        return results
