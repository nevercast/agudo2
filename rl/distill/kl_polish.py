"""Stage 3: Short KL-Anchored On-Policy RL Polish (Kickstarting / AlphaStar).

Polishes a Stage 2 (or Stage 1) EntityTx student directly inside sim_core with:
  - Opponents: 70% Frozen Teacher + 30% Zoo / Anchor / Self-Play (prevents overfitting).
  - Reward: Pure sparse goals (+1 / -1) using the calibrated V_sparse critic.
  - On-policy critic warmup (`critic_warmup_steps`, default 2M): freezes actor updates
    while calibrating V_sparse on-policy so noisy initial advantages never corrupt the
    distilled policy.
  - Objective: Standard clipped PPO with linear LR annealing (`anneal_lr=True`,
    Engstrom et al. 2020 / Huang et al. 2022) + decaying KL penalty anchored to the
    frozen Stage 2/1 student:
        L_polish = L_PPO + alpha(t) * D_KL_dir(pi_student, pi_anchor)
    with alpha(t) linearly annealed from 0.1 -> 0.005 after critic warmup.
    - `kl_direction="forward"` (default): Forward KL D_KL(pi_anchor || pi_student),
      matching Kickstarting (Schmitt et al., 2018), AlphaStar (Vinyals et al., 2019),
      and `rl/models/heads.py` (mass-covering so rare mechanics like jump/flip/handbrake
      on `factored8` are preserved).
    - `kl_direction="reverse"`: Reverse KL D_KL(pi_student || pi_anchor), matching
      RLHF / InstructGPT (Ouyang et al., 2022) and VPT (Baker et al., 2022).
    - `kl_direction="blend"`: Weighted blend of Reverse and Forward KL.
  - Enforces a low-SPS watchdog (`min_steady_sps`, auto-enabled at 15k SPS on non-smoke
    CUDA runs) so GPU throughput regressions fail fast.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from rl.config import RewardConfig as PyRewardConfig
from rl.curriculum.dataset import load_snapshot_bank
from rl.distill.fast_obs import RawStateBuffers
from rl.distill.losses import compute_anchor_kl_per_sample
from rl.distill.teachers import DistillTeacher
from rl.eval.bots import ACTION_TABLE_90
from rl.models import (
    ActorCriticEntityTx,
    evaluate_factored_actions,
    factored_active_axis_mask,
    sample_factored_gumbel_max,
    sample_masked_gumbel_max,
)
from rl.ppo.gae import TERMINAL_NORMAL, TERMINAL_TRUNCATED, compute_two_head_gae
from rl.zoo.bundle import load_checkpoint_bundle, save_checkpoint_bundle
from sim_core import (
    ENTITY_COUNT,
    ENTITY_DIM,
    NUM_ACTIONS,
    make_sim_group,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class KLPolishConfig:
    teacher: str
    init_bundle: str
    out_dir: str
    anchor_bundle: str | None = None        # Defaults to init_bundle (frozen pi_stage2)
    repo_root: str = str(REPO_ROOT)
    modes: list[int] | None = None          # Defaults to teacher's supported_modes

    # Budget & layout
    total_steps: int = 50_000_000           # 50M-200M steps (~3-10 min on RTX 4090)
    num_arenas_per_mode: int = 32
    steps_per_rollout: int = 64
    sim_threads: int = 0

    # Opponent mix (default 70% Frozen Teacher + 30% Zoo / Self-Play)
    teacher_arena_fraction: float = 0.70
    zoo_bundles: list[str] = field(default_factory=list)
    mirror_fraction_of_non_teacher: float = 0.50

    # Curriculum / arena settings
    snapshot_banks: dict[int, str] = field(default_factory=dict)
    kickoff_weight: float = 0.50
    subgame_seconds: float = 30.0

    # PPO + KL Anchor hyperparameters
    gamma_sparse: float = 0.995
    gae_lambda: float = 0.95
    clip_range: float = 0.20
    ent_coef: float = 0.003
    kl_alpha_start: float = 0.10
    kl_alpha_end: float = 0.005
    kl_direction: str = "forward"           # forward (Kickstarting/AlphaStar) | reverse (RLHF/VPT) | blend
    critic_warmup_steps: int = 2_000_000    # On-policy V_sparse warmup before unfreezing actor updates
    epochs: int = 2
    minibatch_size: int = 4096
    actor_lr: float = 1.0e-4
    critic_lr: float = 2.0e-4
    anneal_lr: bool = True                  # Linear LR annealing from peak -> 0.1 * peak over total_steps
    weight_decay: float = 0.0
    max_grad_norm: float = 0.5
    target_kl: float = 0.03

    # Reliability & runtime
    # Low-SPS watchdog (abort after 3 slow iters past iter 5):
    #   None -> auto (15,000 SPS on CUDA when total_steps >= 100k; 0.0 on CPU or smoke)
    #   0.0  -> explicitly disabled
    min_steady_sps: float | None = None
    checkpoint_interval_iters: int = 10
    use_bf16: bool = False                  # Pure fp32 default so rollout old_lp, anchor KL, and PPO updates match fp32 eval
    device: str = "auto"
    seed: int = 20260905


def _resolve_device(device: str) -> torch.device:
    d = str(device or "auto").strip().lower()
    if d == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(d)


def _resolve_min_steady_sps(
    min_steady_sps: float | None,
    *,
    device: torch.device,
    total_steps: int,
) -> float:
    """Resolve effective low-SPS watchdog threshold (per AGENTS.md performance guardrail).

    - Explicit numeric value (including 0.0 to disable): honored directly.
    - None (auto): 15,000 SPS on CUDA for non-smoke runs (total_steps >= 100,000);
      0.0 on CPU or smoke runs (total_steps < 100,000).
    """
    if min_steady_sps is not None:
        return max(0.0, float(min_steady_sps))
    if device.type == "cuda" and int(total_steps) >= 100_000:
        return 15_000.0
    return 0.0


def _explained_variance_t(y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
    """Pure tensor explained variance: 1 - Var(y_true - y_pred) / max(Var(y_true), 1e-8)."""
    var_y = torch.var(y_true, unbiased=False)
    var_diff = torch.var(y_true - y_pred, unbiased=False)
    return torch.where(var_y < 1e-8, torch.zeros_like(var_y), 1.0 - var_diff / var_y.clamp_min(1e-8))


def _pure_sparse_reward_cfg() -> PyRewardConfig:
    return PyRewardConfig(
        goal_weight=1.0,
        first_touch_weight=0.0,
        touch_weight=0.0,
        target_distance_weight=0.0,
        ball_progress_weight=0.0,
        vel_to_ball_weight=0.0,
        vel_ball_to_goal_weight=0.0,
        face_ball_weight=0.0,
        touch_accel_weight=0.0,
        aerial_touch_weight=0.0,
        boost_pickup_weight=0.0,
    )


def _alpha_at(step: int, total_steps: int, cfg: KLPolishConfig) -> float:
    """Linear KL anchor weight schedule from kl_alpha_start -> kl_alpha_end after critic warmup."""
    warmup = max(0, int(cfg.critic_warmup_steps))
    if total_steps <= 0 or total_steps <= warmup:
        return float(cfg.kl_alpha_start)
    if step <= warmup:
        return float(cfg.kl_alpha_start)
    frac = min(1.0, max(0.0, float(step - warmup) / float(total_steps - warmup)))
    return float(cfg.kl_alpha_start + frac * (cfg.kl_alpha_end - cfg.kl_alpha_start))


def _lr_at(
    step: int,
    total_steps: int,
    peak_lr: float,
    *,
    anneal_lr: bool = True,
    min_frac: float = 0.1,
) -> float:
    """Linear LR schedule from peak_lr to min_frac * peak_lr over total_steps."""
    lr0 = float(peak_lr)
    if (not anneal_lr) or total_steps <= 0:
        return lr0
    frac = min(1.0, max(0.0, float(step) / float(total_steps)))
    scale = 1.0 - frac * (1.0 - float(min_frac))
    return float(lr0 * scale)


@torch.no_grad()
def _sample_policy_batch(
    model: ActorCriticEntityTx,
    ent: torch.Tensor,
    em: torch.Tensor,
    am: torch.Tensor,
    *,
    device: torch.device,
    use_bf16: bool,
    table90_gpu: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample actions & log_probs from an EntityTx model without GPU->CPU sync.

    Returns:
        actions_stored: [B, 8] int32 (factored8) OR [B] int32 (discrete90) on `device`
        controls_dev:   [B, 8] float32 RocketSim controls on `device`
        log_probs:      [B]    float32 on `device`
    """
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and device.type == "cuda")):
        logits = model.actor_logits(ent, em, am)
    lf = logits.float()
    if getattr(model, "is_factored", True):
        act_m = factored_active_axis_mask(ent, am)
        bins, ctrls, lp = sample_factored_gumbel_max(lf, act_m)
        return bins, ctrls, lp
    acts, lp = sample_masked_gumbel_max(lf)
    ctrls = table90_gpu.index_select(0, acts.long())
    return acts, ctrls, lp


def run_stage3_kl_polish(cfg: KLPolishConfig) -> dict[str, Any]:
    """Run Stage 3 KL-Anchored PPO polish and save final polished EntityTx bundle."""
    t_all = time.perf_counter()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    kl_dir = str(cfg.kl_direction).strip().lower()
    if kl_dir not in ("forward", "reverse", "blend"):
        raise ValueError(
            f"Unknown kl_direction: {cfg.kl_direction!r}; expected 'forward', 'reverse', or 'blend'"
        )

    device = _resolve_device(cfg.device)
    use_bf16 = bool(cfg.use_bf16 and device.type == "cuda")
    effective_min_sps = _resolve_min_steady_sps(
        cfg.min_steady_sps, device=device, total_steps=int(cfg.total_steps)
    )
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load student & frozen Stage-2/1 anchor
    student, init_meta, _ = load_checkpoint_bundle(cfg.init_bundle, device=device, load_train_state=False)
    anchor_path = cfg.anchor_bundle if cfg.anchor_bundle else cfg.init_bundle
    anchor, _, _ = load_checkpoint_bundle(anchor_path, device=device, load_train_state=False)
    anchor.eval()
    for p in anchor.parameters():
        p.requires_grad_(False)

    is_factored = bool(getattr(student, "is_factored", True))
    action_dim = 8 if is_factored else 1

    teacher = DistillTeacher(cfg.teacher, device=device, repo_root=cfg.repo_root)
    modes = list(cfg.modes) if cfg.modes else list(teacher.supported_modes)

    # Load optional Zoo opponent bundles (always include frozen anchor as fallback Zoo opponent)
    zoo_models: list[ActorCriticEntityTx] = [anchor]
    for zb in cfg.zoo_bundles:
        if Path(zb).is_dir():
            zm, _, _ = load_checkpoint_bundle(zb, device=device, load_train_state=False)
            zm.eval()
            for p in zm.parameters():
                p.requires_grad_(False)
            zoo_models.append(zm)

    # Build one SimGroup per mode with pure sparse goal rewards
    n_modes = len(modes)
    total_threads = int(cfg.sim_threads) if cfg.sim_threads > 0 else max(1, os.cpu_count() or 4)
    threads_per_mode = max(1, total_threads // n_modes)
    sparse_rcfg = _pure_sparse_reward_cfg()

    groups = []
    buffers = []
    mode_layouts: list[dict[str, Any]] = []
    total_train_players = 0

    for g_idx, ts in enumerate(modes):
        n_arenas = max(2, int(cfg.num_arenas_per_mode))
        snap_path = cfg.snapshot_banks.get(ts)
        has_snaps = bool(snap_path and Path(snap_path).is_file())
        grp, buf = make_sim_group(
            num_arenas=n_arenas,
            team_size=ts,
            base_seed=cfg.seed + g_idx * 10007,
            num_threads=min(n_arenas, threads_per_mode),
            tick_skip=8,
            action_delay=7,
            no_touch_seconds=10.0,
            max_episode_seconds=cfg.subgame_seconds if has_snaps else 90.0,
            collision_meshes_dir=Path(cfg.repo_root) / "assets",
            pin_memory=(device.type == "cuda"),
            reward_cfg=sparse_rcfg,
            use_direct_controls=True,
        )
        if has_snaps and snap_path is not None:
            snaps, _ = load_snapshot_bank(snap_path)
            snaps = [s for s in snaps if s.num_blue == ts and s.num_orange == ts]
            if snaps:
                grp.push_snapshots(snaps)
                grp.set_setter_weights([cfg.kickoff_weight, 0.0, max(0.0, 1.0 - cfg.kickoff_weight)])
        grp.reset_all()

        # Partition arenas: [0..n_t) Teacher, [n_t..n_t+n_z) Zoo/Anchor, [n_t+n_z..n_arenas) Mirror
        n_t = int(round(n_arenas * max(0.0, min(1.0, cfg.teacher_arena_fraction))))
        n_rem = n_arenas - n_t
        n_mirror = int(round(n_rem * max(0.0, min(1.0, cfg.mirror_fraction_of_non_teacher))))
        n_zoo = n_rem - n_mirror

        p_per = 2 * ts
        train_slots: list[int] = []
        teacher_slots: list[int] = []
        teacher_arenas: list[int] = []
        teacher_lps: list[int] = []
        zoo_slots_by_model: list[list[int]] = [[] for _ in zoo_models]
        teacher_probe_train_pos: list[int] = []  # index within train_slots for teacher goal tracking

        for a in range(n_arenas):
            base = a * p_per
            if a < n_t:
                # Alternate Blue/Orange side to prevent side bias
                stu_is_blue = (a % 2 == 0)
                if stu_is_blue:
                    teacher_probe_train_pos.append(len(train_slots))
                    for lp in range(ts):
                        train_slots.append(base + lp)
                    for lp in range(ts, p_per):
                        teacher_slots.append(base + lp)
                        teacher_arenas.append(a)
                        teacher_lps.append(lp)
                else:
                    for lp in range(ts):
                        teacher_slots.append(base + lp)
                        teacher_arenas.append(a)
                        teacher_lps.append(lp)
                    teacher_probe_train_pos.append(len(train_slots))
                    for lp in range(ts, p_per):
                        train_slots.append(base + lp)
            elif a < n_t + n_zoo:
                zm_i = (a - n_t) % len(zoo_models)
                stu_is_blue = (a % 2 == 0)
                if stu_is_blue:
                    for lp in range(ts):
                        train_slots.append(base + lp)
                    for lp in range(ts, p_per):
                        zoo_slots_by_model[zm_i].append(base + lp)
                else:
                    for lp in range(ts):
                        zoo_slots_by_model[zm_i].append(base + lp)
                    for lp in range(ts, p_per):
                        train_slots.append(base + lp)
            else:
                # Mirror self-play: all cars controlled and trained by student
                for lp in range(p_per):
                    train_slots.append(base + lp)

        raw_buf: RawStateBuffers | None = None
        if teacher.needs_arena_state and teacher_slots and hasattr(grp, "fill_raw_states"):
            raw_buf = RawStateBuffers(grp, pin_memory=(device.type == "cuda"))

        train_slots_t = torch.tensor(train_slots, dtype=torch.long)
        teacher_slots_t = torch.tensor(teacher_slots, dtype=torch.long)
        zoo_slots_t = [torch.tensor(zs, dtype=torch.long) for zs in zoo_slots_by_model]

        groups.append(grp)
        buffers.append(buf)
        mode_layouts.append(
            {
                "team_size": ts,
                "num_arenas": n_arenas,
                "p_per": p_per,
                "n_teacher_arenas": n_t,
                "n_zoo_arenas": n_zoo,
                "n_mirror_arenas": n_mirror,
                "train_slots": train_slots_t,
                "train_slots_g": train_slots_t.to(device),
                "train_flat_to_pos": {fp: pos for pos, fp in enumerate(train_slots)},
                "teacher_slots": teacher_slots_t,
                "teacher_slots_g": teacher_slots_t.to(device),
                "teacher_arenas": teacher_arenas,
                "teacher_arenas_t": torch.tensor(teacher_arenas, dtype=torch.long, device=device),
                "teacher_lps": teacher_lps,
                "teacher_lps_t": torch.tensor(teacher_lps, dtype=torch.long, device=device),
                "raw_buf": raw_buf,
                "zoo_slots": zoo_slots_t,
                "zoo_slots_g": [zs.to(device) for zs in zoo_slots_t],
                "ctrls_gpu": torch.zeros((n_arenas * p_per, 8), dtype=torch.float32, device=device),
                "teacher_probe_train_pos": torch.tensor(teacher_probe_train_pos, dtype=torch.long),
                "global_offset": total_train_players,
                "n_train": len(train_slots),
            }
        )
        total_train_players += len(train_slots)

    # Decoupled AdamW optimizers matching agudo2 architecture
    actor_params = list(student.actor_trunk.parameters()) + list(student.actor_head.parameters())
    critic_params = list(student.critic_trunk.parameters()) + list(student.critic_head.parameters())
    opt_kw: dict[str, Any] = {"eps": 1e-8, "weight_decay": float(cfg.weight_decay)}
    if device.type == "cuda":
        opt_kw["fused"] = True
    actor_opt = torch.optim.AdamW(actor_params, lr=float(cfg.actor_lr), **opt_kw)
    critic_opt = torch.optim.AdamW(critic_params, lr=float(cfg.critic_lr), **opt_kw)

    table90_gpu = torch.from_numpy(ACTION_TABLE_90.astype(np.float32)).to(device)
    t_len = max(2, int(cfg.steps_per_rollout))
    steps_per_iter = t_len * total_train_players

    # Pre-allocate GPU rollout buffers for trained players only
    r_ent = torch.empty((t_len, total_train_players, ENTITY_COUNT, ENTITY_DIM), dtype=torch.float32, device=device)
    r_em = torch.empty((t_len, total_train_players, ENTITY_COUNT), dtype=torch.uint8, device=device)
    r_am = torch.empty((t_len, total_train_players, NUM_ACTIONS), dtype=torch.uint8, device=device)
    r_act = (
        torch.empty((t_len, total_train_players, action_dim), dtype=torch.int32, device=device)
        if is_factored
        else torch.empty((t_len, total_train_players), dtype=torch.int32, device=device)
    )
    r_lp = torch.empty((t_len, total_train_players), dtype=torch.float32, device=device)
    r_rew = torch.zeros((t_len, total_train_players, 2), dtype=torch.float32, device=device)
    r_term = torch.zeros((t_len, total_train_players), dtype=torch.int8, device=device)

    print(
        f"[Stage 3] KL-Anchored PPO Polish: teacher={teacher.name} modes={modes} "
        f"train_players={total_train_players} steps_per_iter={steps_per_iter:,} "
        f"total_steps={cfg.total_steps:,} warmup={cfg.critic_warmup_steps:,} "
        f"alpha={cfg.kl_alpha_start}->{cfg.kl_alpha_end} ({kl_dir}) "
        f"anneal_lr={cfg.anneal_lr} min_sps={effective_min_sps:,.0f} "
        f"device={device}",
        flush=True,
    )

    timesteps = 0
    iteration = 0
    low_sps_streak = 0
    history: list[dict[str, Any]] = []
    vs_teacher_gf = 0
    vs_teacher_ga = 0

    while timesteps < int(cfg.total_steps):
        it_t0 = time.perf_counter()
        student.eval()

        boot_t_list: list[int] = []
        boot_p_list: list[int] = []
        boot_e_list: list[torch.Tensor] = []
        boot_m_list: list[torch.Tensor] = []
        iter_gf = 0
        iter_ga = 0

        # 1) Rollout collection across all modes (single pinned H2D + zero-sync GPU scatter + single D2H + physics overlap!)
        for t in range(t_len):
            step_inputs: list[dict[str, Any]] = []
            # Phase A: single contiguous pinned H2D copy of obs & raw_states, then launch 7-tick physics async!
            for grp, buf, lay in zip(groups, buffers, mode_layouts):
                all_ent_g = buf.entities.to(device=device, dtype=torch.float32, non_blocking=True)
                all_em_g = buf.entity_mask.to(device=device, non_blocking=True)
                all_am_g = buf.action_mask.to(device=device, non_blocking=True)

                tch_slots_g = lay["teacher_slots_g"]
                raw_dev = None
                tch_states = None
                if tch_slots_g.numel() > 0:
                    raw_buf_m: RawStateBuffers | None = lay["raw_buf"]
                    if raw_buf_m is not None:
                        raw_buf_m.capture(grp)
                        raw_dev = raw_buf_m.to_device(device)
                    elif teacher.needs_arena_state:
                        tch_states = [grp.get_arena_state(a) for a in lay["teacher_arenas"]]

                grp.step_first_half_async()
                step_inputs.append(
                    {
                        "all_ent_g": all_ent_g,
                        "all_em_g": all_em_g,
                        "all_am_g": all_am_g,
                        "raw_dev": raw_dev,
                        "tch_states": tch_states,
                    }
                )

            # Phase B: pipeline ALL GPU inference (student + teacher + zoo) with ZERO intermediate GPU->CPU syncs!
            for lay, inp in zip(mode_layouts, step_inputs):
                all_ent_g = inp["all_ent_g"]
                all_em_g = inp["all_em_g"]
                all_am_g = inp["all_am_g"]
                ts_idx_g = lay["train_slots_g"]
                ctrls_gpu = lay["ctrls_gpu"]
                off = lay["global_offset"]
                nt = lay["n_train"]

                ent_t = all_ent_g.index_select(0, ts_idx_g)
                em_t = all_em_g.index_select(0, ts_idx_g)
                am_t = all_am_g.index_select(0, ts_idx_g)
                r_ent[t, off : off + nt] = ent_t
                r_em[t, off : off + nt] = em_t
                r_am[t, off : off + nt] = am_t

                acts_t, stu_ctrls_g, lp_t = _sample_policy_batch(
                    student, ent_t, em_t, am_t, device=device, use_bf16=use_bf16, table90_gpu=table90_gpu
                )
                r_act[t, off : off + nt] = acts_t
                r_lp[t, off : off + nt] = lp_t
                ctrls_gpu.index_copy_(0, ts_idx_g, stu_ctrls_g)

                tch_idx_g = lay["teacher_slots_g"]
                if tch_idx_g.numel() > 0:
                    tch_ctrls_g = teacher.act_batch_controls_gpu(
                        entities=all_ent_g.index_select(0, tch_idx_g),
                        entity_mask=all_em_g.index_select(0, tch_idx_g),
                        action_mask=all_am_g.index_select(0, tch_idx_g),
                        arena_states=inp["tch_states"],
                        player_indices=lay["teacher_lps_t"] if inp["raw_dev"] is not None else (lay["teacher_lps"] if inp["tch_states"] is not None else None),
                        raw_states=inp["raw_dev"],
                        arena_indices=lay["teacher_arenas_t"] if inp["raw_dev"] is not None else None,
                        temperature=0.0,
                    )
                    ctrls_gpu.index_copy_(0, tch_idx_g, tch_ctrls_g)

                for zm, z_idx_g in zip(zoo_models, lay["zoo_slots_g"]):
                    if z_idx_g.numel() > 0:
                        _, z_c_g, _ = _sample_policy_batch(
                            zm,
                            all_ent_g.index_select(0, z_idx_g),
                            all_em_g.index_select(0, z_idx_g),
                            all_am_g.index_select(0, z_idx_g),
                            device=device,
                            use_bf16=use_bf16,
                            table90_gpu=table90_gpu,
                        )
                        ctrls_gpu.index_copy_(0, z_idx_g, z_c_g)

            # Phase C: sync first half, ONE single contiguous D2H controls copy per mode, launch second half
            for grp, buf, lay in zip(groups, buffers, mode_layouts):
                grp.sync()
                buf.controls.copy_(lay["ctrls_gpu"])
                grp.step_second_half_async()

            for grp, buf, lay in zip(groups, buffers, mode_layouts):
                n_boot = grp.sync()
                ts_idx = lay["train_slots"]
                ts_idx_g = lay["train_slots_g"]
                off = lay["global_offset"]
                nt = lay["n_train"]

                rew_all_g = buf.rewards.to(device=device, non_blocking=True)
                term_all_g = buf.terminals.to(device=device, non_blocking=True)
                r_rew[t, off : off + nt, 0] = rew_all_g.index_select(0, ts_idx_g)[:, 0]
                r_rew[t, off : off + nt, 1] = 0.0  # Pure sparse goals only
                r_term[t, off : off + nt] = term_all_g.index_select(0, ts_idx_g)

                # Track Student vs Teacher goals
                probes = lay["teacher_probe_train_pos"]
                if probes.numel() > 0:
                    p_terms = buf.terminals[ts_idx[probes]]
                    if bool((p_terms == TERMINAL_NORMAL).any()):
                        p_rews = buf.rewards[ts_idx[probes], 0]
                        for rv, tv in zip(p_rews.tolist(), p_terms.tolist()):
                            if tv == TERMINAL_NORMAL:
                                if rv > 0.0:
                                    iter_gf += 1
                                elif rv < 0.0:
                                    iter_ga += 1

                # Record truncation bootstrap states for trained players
                if n_boot > 0:
                    flat_to_pos = lay["train_flat_to_pos"]
                    b_idxs = buf.boot_indices[:n_boot].tolist()
                    for bi, fp in enumerate(b_idxs):
                        pos = flat_to_pos.get(fp)
                        if pos is not None:
                            boot_t_list.append(t)
                            boot_p_list.append(off + pos)
                            boot_e_list.append(buf.boot_entities[bi].clone())
                            boot_m_list.append(buf.boot_entity_mask[bi].clone())

        vs_teacher_gf += iter_gf
        vs_teacher_ga += iter_ga

        # Horizon observations for GAE bootstrapping
        hor_e_parts = []
        hor_m_parts = []
        for buf, lay in zip(buffers, mode_layouts):
            ts_idx = lay["train_slots"]
            hor_e_parts.append(buf.entities[ts_idx].to(device=device, dtype=torch.float32))
            hor_m_parts.append(buf.entity_mask[ts_idx].to(device=device))
        hor_ent = torch.cat(hor_e_parts, dim=0)
        hor_em = torch.cat(hor_m_parts, dim=0)

        # 2) Critic values + pure sparse GAE
        n_samples = t_len * total_train_players
        flat_ent = r_ent.view(n_samples, ENTITY_COUNT, ENTITY_DIM)
        flat_em = r_em.view(n_samples, ENTITY_COUNT)
        flat_am = r_am.view(n_samples, NUM_ACTIONS)
        flat_act = r_act.view(n_samples, action_dim) if is_factored else r_act.view(n_samples)
        flat_old_lp = r_lp.view(n_samples)

        eval_bs = min(4096, max(n_samples, 1))
        with torch.no_grad():
            vals_s = torch.empty((n_samples,), dtype=torch.float32, device=device)
            for s in range(0, n_samples, eval_bs):
                e = min(s + eval_bs, n_samples)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    vs, _ = student.critic_values(flat_ent[s:e], flat_em[s:e])
                vals_s[s:e] = vs.float()
            values_2ch = torch.zeros((t_len, total_train_players, 2), dtype=torch.float32, device=device)
            values_2ch[..., 0] = vals_s.view(t_len, total_train_players)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                hor_vs, _ = student.critic_values(hor_ent, hor_em)
            boot_vals_2ch = torch.zeros((t_len, total_train_players, 2), dtype=torch.float32, device=device)
            has_boot = torch.zeros((t_len, total_train_players), dtype=torch.bool, device=device)
            boot_vals_2ch[-1, :, 0] = hor_vs.float()
            has_boot[-1] = r_term[-1] != TERMINAL_NORMAL
            if boot_t_list:
                be = torch.stack(boot_e_list, dim=0).to(device=device, dtype=torch.float32)
                bm = torch.stack(boot_m_list, dim=0).to(device=device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    b_vs, _ = student.critic_values(be, bm)
                bt_t = torch.tensor(boot_t_list, dtype=torch.long, device=device)
                bp_t = torch.tensor(boot_p_list, dtype=torch.long, device=device)
                boot_vals_2ch[bt_t, bp_t, 0] = b_vs.float()
                has_boot[bt_t, bp_t] = True

            adv_2ch, tgt_2ch = compute_two_head_gae(
                r_rew,
                r_term,
                values_2ch,
                boot_vals_2ch,
                gamma_sparse=cfg.gamma_sparse,
                gamma_shape=0.99,
                gae_lambda=cfg.gae_lambda,
                has_bootstrap=has_boot,
            )
            adv = adv_2ch[..., 0].reshape(n_samples)
            adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-8)
            tgt_sparse = tgt_2ch[..., 0].reshape(n_samples)
            ev_sparse_t = _explained_variance_t(vals_s, tgt_sparse)

            actor_frozen = timesteps < int(cfg.critic_warmup_steps)

            # Precompute frozen anchor logits once per rollout (skipped during critic warmup)
            anchor_logits_all: torch.Tensor | None = None
            if not actor_frozen:
                anchor_logits_all = torch.empty(
                    (n_samples, 29 if is_factored else NUM_ACTIONS), dtype=torch.float32, device=device
                )
                for s in range(0, n_samples, eval_bs):
                    e = min(s + eval_bs, n_samples)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        al = anchor.actor_logits(flat_ent[s:e], flat_em[s:e], flat_am[s:e])
                    anchor_logits_all[s:e] = al.float()

        # 3) PPO + Decaying KL Anchor minibatch updates (with optional linear LR annealing)
        student.train()
        cur_alpha = _alpha_at(timesteps, int(cfg.total_steps), cfg)
        cur_actor_lr = _lr_at(
            timesteps, int(cfg.total_steps), cfg.actor_lr, anneal_lr=bool(cfg.anneal_lr)
        )
        cur_critic_lr = _lr_at(
            timesteps, int(cfg.total_steps), cfg.critic_lr, anneal_lr=bool(cfg.anneal_lr)
        )
        for pg in actor_opt.param_groups:
            pg["lr"] = cur_actor_lr
        for pg in critic_opt.param_groups:
            pg["lr"] = cur_critic_lr

        mb_size = min(int(cfg.minibatch_size), max(n_samples, 1))
        kl_stop = 1.5 * float(cfg.target_kl) if cfg.target_kl > 0 else 0.0

        sum_pg_t = torch.zeros((), dtype=torch.float32, device=device)
        sum_ent_t = torch.zeros((), dtype=torch.float32, device=device)
        sum_kl_anc_t = torch.zeros((), dtype=torch.float32, device=device)
        sum_approx_kl_t = torch.zeros((), dtype=torch.float32, device=device)
        sum_vloss_t = torch.zeros((), dtype=torch.float32, device=device)
        n_act_upd = n_crit_upd = 0
        stop_actor = actor_frozen

        for _ep in range(max(1, int(cfg.epochs))):
            perm = torch.randperm(n_samples, device=device)
            ep_kl_t = torch.zeros((), dtype=torch.float32, device=device)
            ep_steps = 0
            for s in range(0, n_samples, mb_size):
                idx = perm[s : s + mb_size]
                mb_e = flat_ent[idx]
                mb_em = flat_em[idx]
                mb_am = flat_am[idx]
                mb_a = flat_act[idx]
                mb_olp = flat_old_lp[idx]
                mb_adv = adv[idx]
                mb_tgt = tgt_sparse[idx]

                # Critic update (V_sparse MSE)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    v_s, _ = student.critic_values(mb_e, mb_em)
                v_loss = F.mse_loss(v_s.float(), mb_tgt)
                critic_opt.zero_grad(set_to_none=True)
                v_loss.backward()
                if cfg.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(critic_params, cfg.max_grad_norm)
                critic_opt.step()
                sum_vloss_t = sum_vloss_t + v_loss.detach()
                n_crit_upd += 1

                if stop_actor:
                    continue

                assert anchor_logits_all is not None
                mb_anc = anchor_logits_all[idx]

                # Actor update (Clipped PPO + alpha(t) * D_KL_dir to frozen anchor)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    logits = student.actor_logits(mb_e, mb_em, mb_am)
                lf = logits.float()
                if is_factored:
                    act_m = factored_active_axis_mask(mb_e, mb_am)
                    new_lp, ent_per, _ = evaluate_factored_actions(lf, mb_a, act_m)
                    kl_anc_per = compute_anchor_kl_per_sample(
                        lf, mb_anc, is_factored=True, active_mask8=act_m, direction=kl_dir
                    )
                else:
                    log_p_all = F.log_softmax(lf, dim=-1)
                    new_lp = log_p_all.gather(1, mb_a.long().unsqueeze(-1)).squeeze(-1)
                    legal = mb_am.bool()
                    probs = torch.where(legal, log_p_all.exp(), torch.zeros_like(log_p_all))
                    ent_per = (-torch.where(legal, probs * log_p_all.clamp_min(-100.0), torch.zeros_like(probs)).sum(-1))
                    kl_anc_per = compute_anchor_kl_per_sample(
                        lf, mb_anc, is_factored=False, action_mask90=mb_am, direction=kl_dir
                    )

                log_ratio = (new_lp - mb_olp).clamp(-20.0, 20.0)
                ratio = log_ratio.exp()
                pg1 = ratio * mb_adv
                pg2 = ratio.clamp(1.0 - cfg.clip_range, 1.0 + cfg.clip_range) * mb_adv
                pg_loss = -torch.min(pg1, pg2).mean()
                entropy = ent_per.mean()
                kl_anc = kl_anc_per.mean()
                actor_loss = pg_loss - float(cfg.ent_coef) * entropy + cur_alpha * kl_anc

                actor_opt.zero_grad(set_to_none=True)
                actor_loss.backward()
                if cfg.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(actor_params, cfg.max_grad_norm)
                actor_opt.step()

                with torch.no_grad():
                    approx_kl_t = ((ratio - 1.0) - log_ratio).mean()
                sum_pg_t = sum_pg_t + pg_loss.detach()
                sum_ent_t = sum_ent_t + entropy.detach()
                sum_kl_anc_t = sum_kl_anc_t + kl_anc.detach()
                sum_approx_kl_t = sum_approx_kl_t + approx_kl_t
                ep_kl_t = ep_kl_t + approx_kl_t
                n_act_upd += 1
                ep_steps += 1

            # Sync once per epoch for KL early-stop (eliminates per-minibatch GPU-CPU stalls!)
            if (not stop_actor) and kl_stop > 0.0 and ep_steps > 0:
                if float((ep_kl_t / ep_steps).item()) > kl_stop:
                    stop_actor = True

        # Single batched GPU->CPU scalar sync at end of iteration
        scalars = torch.stack(
            [sum_pg_t, sum_ent_t, sum_kl_anc_t, sum_approx_kl_t, sum_vloss_t, ev_sparse_t]
        ).cpu().tolist()
        sum_pg, sum_ent, sum_kl_anc, sum_approx_kl, sum_vloss, explained_var = scalars

        timesteps += steps_per_iter
        iteration += 1
        iter_wall = max(1e-6, time.perf_counter() - it_t0)
        sps = steps_per_iter / iter_wall
        g_tot = iter_gf + iter_ga
        goal_share = (iter_gf / g_tot) if g_tot > 0 else 0.5

        rec = {
            "iteration": iteration,
            "timesteps": timesteps,
            "sps": round(sps, 1),
            "actor_frozen": bool(actor_frozen),
            "actor_lr": float(cur_actor_lr),
            "critic_lr": float(cur_critic_lr),
            "kl_alpha": round(cur_alpha, 5),
            "pg_loss": round(sum_pg / max(n_act_upd, 1), 5),
            "v_loss": round(sum_vloss / max(n_crit_upd, 1), 5),
            "explained_variance": round(float(explained_var), 4),
            "entropy": round(sum_ent / max(n_act_upd, 1), 4),
            "kl_anchor": round(sum_kl_anc / max(n_act_upd, 1), 4),
            "approx_kl": round(sum_approx_kl / max(n_act_upd, 1), 5),
            "vs_teacher_goals": [iter_gf, iter_ga],
            "vs_teacher_goal_share": round(goal_share, 4),
        }
        history.append(rec)

        if iteration == 1 or iteration % max(1, cfg.checkpoint_interval_iters) == 0 or timesteps >= int(cfg.total_steps):
            warmup_tag = "[CRITIC WARMUP] " if actor_frozen else ""
            print(
                f"  [Stage 3] iter={iteration:4d} steps={timesteps:10,d} sps={sps:8,.0f} "
                f"{warmup_tag}alpha={cur_alpha:.4f} kl_anc={rec['kl_anchor']:.4f} ent={rec['entropy']:.3f} "
                f"v_loss={rec['v_loss']:.4f} ev={rec['explained_variance']:.3f} "
                f"lr=({cur_actor_lr:.2e}/{cur_critic_lr:.2e}) "
                f"vs_tch={iter_gf}-{iter_ga} ({goal_share*100:.1f}%)",
                flush=True,
            )

        # Low-SPS Watchdog (per AGENTS.md performance guardrail)
        if effective_min_sps > 0.0 and iteration > 5:
            if sps < effective_min_sps:
                low_sps_streak += 1
                if low_sps_streak >= 3:
                    raise RuntimeError(
                        f"Stage 3 low-SPS watchdog triggered: {sps:,.1f} SPS < "
                        f"min_steady_sps={effective_min_sps:,.1f} for 3 consecutive iterations."
                    )
            else:
                low_sps_streak = 0

        if cfg.checkpoint_interval_iters > 0 and (iteration % cfg.checkpoint_interval_iters == 0):
            ckpt_dir = out_dir / "bundles" / f"stage3_{teacher.name}_iter{iteration:04d}"
            save_checkpoint_bundle(
                ckpt_dir,
                student,
                step=timesteps,
                iteration=iteration,
                run_name=f"distill-s3-{teacher.name}",
                parent_policy_hash=init_meta.policy_hash,
            )

    final_bundle = out_dir / "bundles" / f"stage3_{teacher.name}_final"
    final_meta = save_checkpoint_bundle(
        final_bundle,
        student,
        step=timesteps,
        iteration=iteration,
        run_name=f"distill-s3-{teacher.name}-final",
        parent_policy_hash=init_meta.policy_hash,
    )
    summary = {
        "stage": 3,
        "teacher": teacher.name,
        "modes": modes,
        "final_bundle": str(final_bundle),
        "policy_hash": final_meta.policy_hash,
        "timesteps": timesteps,
        "iterations": iteration,
        "effective_min_steady_sps": effective_min_sps,
        "vs_teacher_total_goals": [vs_teacher_gf, vs_teacher_ga],
        "wall_seconds": round(time.perf_counter() - t_all, 2),
        "history": history,
        "config": asdict(cfg),
    }
    (out_dir / "stage3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
