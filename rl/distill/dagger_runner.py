"""Stage 1: Denoised DAgger Warm-Start & Sparse-Goal HL-Gauss Critic Calibration.

Replaces raw Forward-KL DAgger with:
  1. Per-state entropy-capped teacher targets (solving T(s) <= 1 so H <= H_max)
     while keeping student logits strictly at T = 1.0.
  2. Mode-seeking Reverse/Forward KL blend (default 0.7 Reverse + 0.3 Forward).
  3. Trajectory outcome tracking during DAgger rollouts to train a calibrated
     standalone sparse-goal HL-Gauss EntityTx critic V(s) in [-1, 1] (and warm-sync
     the student bundle's native `critic_trunk` + `v_sparse` head for Stage 3 PPO).
"""
from __future__ import annotations

import gc
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from rl.config import ModelConfig
from rl.curriculum.dataset import load_snapshot_bank
from rl.distill.fast_obs import RawStateBuffers
from rl.distill.losses import (
    HLGaussCritic,
    compute_denoised_kl_discrete90,
    compute_denoised_kl_factored8,
    hl_gauss_loss,
    sync_hl_gauss_to_student_critic,
)
from rl.distill.teachers import DistillTeacher
from rl.eval.bots import ACTION_TABLE_90
from rl.models import (
    ACTION90_JUMP_PROBE_IDX,
    ActorCriticEntityTx,
    FACTORED_OFFSETS,
    FACTORED_TOTAL_LOGITS,
    factored_active_axis_mask,
    factored_bins_to_controls,
    greedy_factored_controls,
)
from rl.zoo.bundle import load_checkpoint_bundle, save_checkpoint_bundle
from sim_core import (
    ENTITY_COUNT,
    ENTITY_DIM,
    NUM_ACTIONS,
    TERMINAL_NORMAL,
    TERMINAL_NOT_TERMINAL,
    make_sim_group,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class DaggerConfig:
    teacher: str
    out_dir: str
    work_dir: str | None = None
    repo_root: str = str(REPO_ROOT)
    modes: list[int] | None = None
    action_space: str = "factored8"         # factored8 | discrete90
    equivariant_x_mirror: bool = False
    d_model: int = 256
    n_heads: int = 4
    n_layers: int = 3
    ffn_dim: int = 768
    init_bundle: str | None = None

    # Target distribution & KL hyperparameters
    teacher_temp: float | None = None       # None -> teacher.default_teacher_temp (<=0 opts into legacy h_max cap)
    h_max: float = 0.75                     # Legacy per-state entropy cap in nats (only used if teacher_temp <= 0)
    t_min: float = 0.02                     # Minimum temperature floor for legacy entropy cap
    reverse_kl_weight: float = 0.0          # 0.0 = pure Forward KL (ablate 0.0 vs 0.3..0.7)

    # DAgger schedule
    dagger_rounds: int = 3
    base_frames_per_mode: int = 600_000
    dagger_frames_per_mode: int = 400_000
    val_frames_per_mode: int = 40_000
    stoch_frac: float = 0.25
    stoch_temp: float = 0.70
    kickoff_weight: float = 0.50
    subgame_seconds: float = 15.0
    snapshot_banks: dict[int, str] = field(default_factory=dict)

    # Optimization
    epochs: int = 10
    batch_size: int = 4096
    lr: float = 6e-4
    lr_decay_per_round: float = 0.80
    weight_decay: float = 1e-4
    preserve_optimizer: bool = True         # Preserve AdamW moments across DAgger rounds with short LR warmup
    last_controls_dropout_prob: float = 0.0 # Opt-in: randomly zero entities[:, 7, 18:26] during actor training

    # Sparse-Goal HL-Gauss Critic Calibration
    train_critic: bool = True
    critic_gamma: float = 0.995
    critic_num_bins: int = 51
    critic_sigma_ratio: float = 0.75
    critic_epochs: int = 6
    critic_batch_size: int = 2048
    critic_lr: float = 4e-4
    critic_sync_to_student: bool = True

    # Runtime
    num_arenas: int = 16
    sim_threads: int = 0
    device: str = "auto"
    use_bf16: bool = False                   # Opt-in training autocast; rollout & val inference always run in fp32
    seed: int = 20260905
    keep_shards: bool = False


def compute_stratified_stoch_arenas(
    num_arenas: int,
    n_vs_teacher: int,
    stoch_frac: float,
) -> set[int]:
    """Stratify stochastic exploration arenas proportionally across vs-teacher and vs-student strata.

    Arenas ``[0, n_vs_teacher)`` are Student-vs-Teacher (1 recorded team per arena) and
    ``[n_vs_teacher, num_arenas)`` are Student-vs-Student (2 recorded teams per arena).
    Stratifying ensures both strata — and the total recorded frame pool — receive the
    exact requested ``stoch_frac`` exploration rate rather than concentrating all
    stochasticity inside vs-teacher arenas.
    """
    f = max(0.0, min(1.0, float(stoch_frac)))
    if f <= 0.0 or num_arenas <= 0:
        return set()
    n_t = max(0, min(int(n_vs_teacher), int(num_arenas)))
    n_s = int(num_arenas) - n_t
    n_stoch_t = int(round(n_t * f))
    n_stoch_s = int(round(n_s * f))
    stoch: set[int] = set(range(n_stoch_t))
    stoch.update(range(n_t, n_t + n_stoch_s))
    return stoch


def _compute_round_lr(
    step: int,
    total_steps: int,
    peak_lr: float,
    *,
    warmup_steps: int = 0,
    min_lr_ratio: float = 0.06,
    warmup_start_ratio: float = 0.08,
) -> float:
    """Smooth per-step learning rate: optional linear warmup followed by cosine decay."""
    total = max(1, int(total_steps))
    min_lr = float(peak_lr) * float(min_lr_ratio)
    eff_warmup = min(max(0, int(warmup_steps)), total // 4)
    if eff_warmup > 0 and step < eff_warmup:
        start_lr = float(peak_lr) * float(warmup_start_ratio)
        return start_lr + (float(peak_lr) - start_lr) * (float(step) / float(eff_warmup))
    decay_steps = max(1, total - eff_warmup)
    progress = min(1.0, max(0.0, float(step - eff_warmup) / float(decay_steps)))
    return min_lr + 0.5 * (float(peak_lr) - min_lr) * (1.0 + math.cos(math.pi * progress))


def _resolve_device(device: str) -> torch.device:
    d = str(device or "auto").strip().lower()
    if d == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(d)


@torch.no_grad()
def _student_act_batch(
    student: ActorCriticEntityTx,
    ent: torch.Tensor,
    emask: torch.Tensor,
    amask: torch.Tensor,
    *,
    device: torch.device,
    use_bf16: bool = False,
    temperature: float = 0.0,
) -> np.ndarray:
    e_dev = ent.to(device=device, dtype=torch.float32, non_blocking=True)
    m_dev = emask.to(device=device, non_blocking=True)
    a_dev = amask.to(device=device, non_blocking=True)
    # Rollout inference runs strictly in fp32 unless explicitly overridden so rollouts match fp32 eval bit-for-bit.
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and device.type == "cuda")):
        logits = student.actor_logits(e_dev, m_dev, a_dev)
    lf = logits.float()
    if getattr(student, "is_factored", True):
        if temperature <= 0.0:
            _, ctrls = greedy_factored_controls(lf)
            return ctrls.cpu().numpy().astype(np.float32)
        bins_list = []
        for k in range(8):
            s, e = FACTORED_OFFSETS[k], FACTORED_OFFSETS[k + 1]
            probs = torch.softmax(lf[:, s:e] / float(temperature), dim=-1)
            bins_list.append(torch.multinomial(probs, num_samples=1).squeeze(-1))
        return factored_bins_to_controls(torch.stack(bins_list, dim=-1)).cpu().numpy().astype(np.float32)

    if temperature <= 0.0:
        idxs = lf.argmax(dim=-1).cpu().numpy().astype(np.int32)
    else:
        probs = torch.softmax(lf / float(temperature), dim=-1)
        idxs = torch.multinomial(probs, num_samples=1).squeeze(-1).cpu().numpy().astype(np.int32)
    return ACTION_TABLE_90[idxs].copy()


@torch.no_grad()
def collect_dagger_shard(
    *,
    teacher: DistillTeacher,
    student: ActorCriticEntityTx | None,
    team_size: int,
    target_frames: int,
    out_shard: Path,
    cfg: DaggerConfig,
    device: torch.device,
    seed: int,
    vs_teacher_frac: float = 0.5,
    stoch_frac: float = 0.25,
) -> dict[str, Any]:
    """Collect a single batched DAgger shard with denoised teacher targets and discounted goal outcomes."""
    t0 = time.perf_counter()
    num_arenas = max(1, int(cfg.num_arenas))
    sim_threads = int(cfg.sim_threads) if cfg.sim_threads > 0 else max(1, min(num_arenas, os.cpu_count() or 4))
    snap_path = cfg.snapshot_banks.get(team_size)
    has_snaps = bool(snap_path and Path(snap_path).is_file())

    grp, buf = make_sim_group(
        num_arenas=num_arenas,
        team_size=team_size,
        base_seed=seed,
        num_threads=sim_threads,
        tick_skip=8,
        action_delay=7,
        no_touch_seconds=10.0,
        max_episode_seconds=cfg.subgame_seconds if has_snaps else 90.0,
        collision_meshes_dir=Path(cfg.repo_root) / "assets",
        pin_memory=(device.type == "cuda"),
        use_direct_controls=True,
    )
    if has_snaps and snap_path is not None:
        snaps, _ = load_snapshot_bank(snap_path)
        snaps = [s for s in snaps if s.num_blue == team_size and s.num_orange == team_size]
        if snaps:
            grp.push_snapshots(snaps)
            grp.set_setter_weights([cfg.kickoff_weight, 0.0, max(0.0, 1.0 - cfg.kickoff_weight)])
    grp.reset_all()

    p_per_arena = 2 * team_size
    total_players = num_arenas * p_per_arena

    # Split arenas cleanly: in DAgger rounds (student != None), first half plays Student (Blue) vs Teacher (Orange),
    # second half plays Student vs Student (all players recorded).
    n_vs_teacher = int(round(num_arenas * vs_teacher_frac)) if student is not None else 0
    rec_flat: list[int] = []
    rec_arena_of: list[int] = []
    rec_local_of: list[int] = []
    opp_flat: list[int] = []
    opp_arena_of: list[int] = []
    opp_local_of: list[int] = []

    for a in range(num_arenas):
        if a < n_vs_teacher:
            for lp in range(team_size):
                rec_flat.append(a * p_per_arena + lp)
                rec_arena_of.append(a)
                rec_local_of.append(lp)
            for lp in range(team_size, p_per_arena):
                opp_flat.append(a * p_per_arena + lp)
                opp_arena_of.append(a)
                opp_local_of.append(lp)
        else:
            for lp in range(p_per_arena):
                rec_flat.append(a * p_per_arena + lp)
                rec_arena_of.append(a)
                rec_local_of.append(lp)

    rec_per_step = len(rec_flat)
    n_steps = max(1, math.ceil(target_frames / rec_per_step))
    total = n_steps * rec_per_step
    is_factored = cfg.action_space == "factored8"
    tgt_dim = FACTORED_TOTAL_LOGITS if is_factored else NUM_ACTIONS

    ent_out = torch.empty((total, ENTITY_COUNT, ENTITY_DIM), dtype=torch.bfloat16)
    emask_out = torch.empty((total, ENTITY_COUNT), dtype=torch.uint8)
    amask_out = torch.empty((total, NUM_ACTIONS), dtype=torch.uint8)
    target_probs_out = torch.empty((total, tgt_dim), dtype=torch.bfloat16)
    goal_return_out = torch.zeros((total,), dtype=torch.float32)
    has_goal_out = torch.zeros((total,), dtype=torch.uint8)

    rec_flat_t = torch.tensor(rec_flat, dtype=torch.long)
    opp_flat_t = torch.tensor(opp_flat, dtype=torch.long) if opp_flat else None
    q_flat_t = torch.cat([rec_flat_t, opp_flat_t], dim=0) if opp_flat_t is not None else rec_flat_t
    q_arena_t = torch.tensor(rec_arena_of + opp_arena_of, dtype=torch.long, device=device)
    q_lp_t = torch.tensor(rec_local_of + opp_local_of, dtype=torch.long, device=device)

    raw_buf: RawStateBuffers | None = None
    if teacher.needs_arena_state and hasattr(grp, "fill_raw_states"):
        raw_buf = RawStateBuffers(grp, pin_memory=(device.type == "cuda"))

    # Determine stochastic vs greedy arenas stratified across vs-teacher and vs-student arenas
    stoch_arenas = (
        compute_stratified_stoch_arenas(num_arenas, n_vs_teacher, stoch_frac)
        if student is not None
        else set()
    )
    rec_greedy_pos = [i for i, a in enumerate(rec_arena_of) if a not in stoch_arenas]
    rec_stoch_pos = [i for i, a in enumerate(rec_arena_of) if a in stoch_arenas]
    gp_t = torch.tensor(rec_greedy_pos, dtype=torch.long) if rec_greedy_pos else None
    sp_t = torch.tensor(rec_stoch_pos, dtype=torch.long) if rec_stoch_pos else None

    raw_temp = cfg.teacher_temp if cfg.teacher_temp is not None else teacher.default_teacher_temp
    eff_teacher_temp: float | None = float(raw_temp) if float(raw_temp) > 0.0 else None

    # Per-arena trajectory buffers for sparse-goal return attribution:
    # arena_segments[a] holds list of (global_row_idx, is_blue_bool) for current rally.
    arena_segments: list[list[tuple[int, bool]]] = [[] for _ in range(num_arenas)]
    gamma = float(cfg.critic_gamma)

    ent_before_sum = 0.0
    ent_after_sum = 0.0
    temp_sum = 0.0
    n_ent_samples = 0
    agree_hits = 0
    agree_total = 0
    goals_recorded = 0

    cursor = 0
    # Student DAgger rollouts always run in fp32 so closed-loop trajectories match fp32 evaluation bit-for-bit.
    rollout_bf16 = False

    for _step in range(n_steps):
        # 1) Snapshot current-step obs & raw state, then overlap 7-tick physics first-half with GPU inference!
        q_ent = buf.entities[q_flat_t]
        q_em = buf.entity_mask[q_flat_t]
        q_am = buf.action_mask[q_flat_t]
        rec_ent = q_ent[:rec_per_step]
        rec_em = q_em[:rec_per_step]
        rec_am = q_am[:rec_per_step]

        states: list[dict[str, Any]] | None = None
        raw_dev: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        if raw_buf is not None:
            raw_buf.capture(grp)
            raw_dev = raw_buf.to_device(device)
        elif teacher.needs_arena_state:
            states = [grp.get_arena_state(a) for a in range(num_arenas)]

        # Overlap 7-tick Bullet physics step (uses previous controls) with GPU teacher + student forward!
        grp.step_first_half_async()

        q_states = (
            [states[a] for a in rec_arena_of] + [states[a] for a in opp_arena_of]
            if states is not None
            else None
        )
        q_lps_arg: list[int] | torch.Tensor | None = (
            q_lp_t if raw_dev is not None else (rec_local_of + opp_local_of if states is not None else None)
        )

        t_out = teacher.denoised_targets(
            entities=q_ent,
            entity_mask=q_em,
            action_mask=q_am,
            arena_states=q_states,
            player_indices=q_lps_arg,
            raw_states=raw_dev,
            arena_indices=q_arena_t if raw_dev is not None else None,
            target_action_space=cfg.action_space,
            teacher_temp=eff_teacher_temp,
            h_max=cfg.h_max,
            t_min=cfg.t_min,
            return_logits90=False,
        )

        rec_probs = t_out.target_probs[:rec_per_step]
        rec_t_ctrls = t_out.controls[:rec_per_step]
        opp_t_ctrls = t_out.controls[rec_per_step:] if opp_flat else None

        ent_before_sum += float(t_out.ent_before[:rec_per_step].sum().item())
        ent_after_sum += float(t_out.ent_after[:rec_per_step].sum().item())
        temp_sum += float(t_out.temps[:rec_per_step].sum().item())
        n_ent_samples += rec_per_step

        end = cursor + rec_per_step
        ent_out[cursor:end] = rec_ent.to(torch.bfloat16)
        emask_out[cursor:end] = rec_em
        amask_out[cursor:end] = rec_am
        target_probs_out[cursor:end] = rec_probs.to(torch.bfloat16)

        for i in range(rec_per_step):
            a = rec_arena_of[i]
            is_blue = rec_local_of[i] < team_size
            arena_segments[a].append((cursor + i, is_blue))
        cursor = end

        exec_ctrls = np.zeros((total_players, 8), dtype=np.float32)
        if student is None:
            exec_ctrls[rec_flat] = rec_t_ctrls
        else:
            stu_c = np.zeros((rec_per_step, 8), dtype=np.float32)
            if gp_t is not None:
                stu_c[rec_greedy_pos] = _student_act_batch(
                    student,
                    rec_ent[gp_t],
                    rec_em[gp_t],
                    rec_am[gp_t],
                    device=device,
                    use_bf16=rollout_bf16,
                    temperature=0.0,
                )
                act_m_g = factored_active_axis_mask(rec_ent[gp_t], rec_am[gp_t]).numpy() > 0.5
                eq = np.all((np.abs(stu_c[rec_greedy_pos] - rec_t_ctrls[rec_greedy_pos]) < 0.25) | (~act_m_g), axis=-1)
                agree_hits += int(eq.sum())
                agree_total += int(eq.shape[0])
            if sp_t is not None:
                stu_c[rec_stoch_pos] = _student_act_batch(
                    student,
                    rec_ent[sp_t],
                    rec_em[sp_t],
                    rec_am[sp_t],
                    device=device,
                    use_bf16=rollout_bf16,
                    temperature=cfg.stoch_temp,
                )
            exec_ctrls[rec_flat] = stu_c

        if opp_flat and opp_t_ctrls is not None:
            exec_ctrls[opp_flat] = opp_t_ctrls

        grp.sync()
        buf.controls.copy_(torch.from_numpy(exec_ctrls))
        grp.step_second_half_async()
        grp.sync()

        # Assign discounted sparse-goal returns upon episode termination
        terms_a = buf.terminals[0::p_per_arena].numpy()
        if np.any(terms_a != TERMINAL_NOT_TERMINAL):
            rews_a = buf.rewards[0::p_per_arena, 0].numpy()
            for a_idx in np.nonzero(terms_a != TERMINAL_NOT_TERMINAL)[0]:
                a = int(a_idx)
                seg = arena_segments[a]
                if int(terms_a[a]) == TERMINAL_NORMAL and abs(float(rews_a[a])) > 0.5:
                    blue_outcome = 1.0 if float(rews_a[a]) > 0.0 else -1.0
                    # Unique time-step count in this arena segment (multiple cars per step share step index)
                    # Determine step distance backwards from goal
                    # Number of recorded cars per step in arena a:
                    cars_per_step = team_size if a < n_vs_teacher else p_per_arena
                    n_seg = len(seg)
                    n_seg_steps = max(1, (n_seg + cars_per_step - 1) // cars_per_step)
                    for pos_i, (row_idx, is_blue) in enumerate(seg):
                        step_i = pos_i // cars_per_step
                        steps_to_goal = (n_seg_steps - 1) - step_i
                        y = (blue_outcome if is_blue else -blue_outcome) * (gamma ** steps_to_goal)
                        goal_return_out[row_idx] = float(y)
                        has_goal_out[row_idx] = 1
                    goals_recorded += 1
                arena_segments[a] = []

    out_shard.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "entities": ent_out,
            "entity_mask": emask_out,
            "action_mask": amask_out,
            "target_probs": target_probs_out,
            "goal_return": goal_return_out,
            "has_goal": has_goal_out,
        },
        out_shard,
    )
    wall_s = time.perf_counter() - t0
    return {
        "shard": str(out_shard),
        "team_size": team_size,
        "frames": total,
        "wall_s": round(wall_s, 2),
        "fps": round(total / max(wall_s, 1e-6), 1),
        "mean_ent_before": round(ent_before_sum / max(n_ent_samples, 1), 4),
        "mean_ent_after": round(ent_after_sum / max(n_ent_samples, 1), 4),
        "mean_temp": round(temp_sum / max(n_ent_samples, 1), 4),
        "goals_recorded": goals_recorded,
        "goal_labeled_frames": int(has_goal_out.sum().item()),
        "online_exact8": round(agree_hits / max(agree_total, 1), 4) if agree_total > 0 else None,
    }


def load_dagger_shards(paths: list[str], cap: int | None = None) -> dict[str, torch.Tensor]:
    parts = [torch.load(p, map_location="cpu", weights_only=True) for p in paths]
    keys = ("entities", "entity_mask", "action_mask", "target_probs", "goal_return", "has_goal")
    out = {k: torch.cat([d[k] for d in parts], dim=0) for k in keys}
    if cap is not None and out["entities"].shape[0] > cap:
        idx = torch.randperm(out["entities"].shape[0])[:cap]
        out = {k: v[idx].contiguous() for k, v in out.items()}
    return out


def _compute_student_loss(
    model: ActorCriticEntityTx,
    ent: torch.Tensor,
    em: torch.Tensor,
    am: torch.Tensor,
    tgt_probs: torch.Tensor,
    *,
    reverse_weight: float,
    use_bf16: bool,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, float]]:
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and device.type == "cuda")):
        logits = model.actor_logits(ent, em, am)
    if getattr(model, "is_factored", True):
        active = factored_active_axis_mask(ent, am)
        return compute_denoised_kl_factored8(logits, tgt_probs, active, reverse_weight=reverse_weight)
    return compute_denoised_kl_discrete90(logits, tgt_probs, am, reverse_weight=reverse_weight)


@torch.no_grad()
def evaluate_dagger_val(
    model: ActorCriticEntityTx,
    val_by_mode: dict[str, dict[str, torch.Tensor]],
    *,
    reverse_weight: float,
    device: torch.device,
    use_bf16: bool,
    batch_size: int = 4096,
) -> dict[str, dict[str, float]]:
    model.eval()
    out: dict[str, dict[str, float]] = {}
    for mode_name, vd in val_by_mode.items():
        n = vd["entities"].shape[0]
        sums: dict[str, float] = {}
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            ent = vd["entities"][s:e].to(device=device, dtype=torch.float32)
            em = vd["entity_mask"][s:e].to(device=device)
            am = vd["action_mask"][s:e].to(device=device)
            tp = vd["target_probs"][s:e].to(device=device, dtype=torch.float32)
            _, st = _compute_student_loss(
                model, ent, em, am, tp, reverse_weight=reverse_weight, use_bf16=use_bf16, device=device
            )
            w = float(e - s)
            for k, v in st.items():
                sums[k] = sums.get(k, 0.0) + float(v) * w
        out[mode_name] = {k: round(v / max(n, 1), 4) for k, v in sums.items()}
    return out


def train_dagger_actor_round(
    model: ActorCriticEntityTx,
    shards: list[str],
    val_by_mode: dict[str, dict[str, torch.Tensor]],
    *,
    out_bundle: Path,
    run_name: str,
    round_idx: int,
    cfg: DaggerConfig,
    lr: float,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    warmup_steps: int = 0,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    data = load_dagger_shards(shards)
    n = data["entities"].shape[0]
    for p in model.critic_trunk.parameters():
        p.requires_grad_(False)
    for p in model.critic_head.parameters():
        p.requires_grad_(False)
    for p in model.actor_trunk.parameters():
        p.requires_grad_(True)
    for p in model.actor_head.parameters():
        p.requires_grad_(True)

    actor_params = list(model.actor_trunk.parameters()) + list(model.actor_head.parameters())
    if optimizer is not None:
        opt = optimizer
    else:
        opt_kw: dict[str, Any] = {"lr": float(lr), "weight_decay": float(cfg.weight_decay)}
        if device.type == "cuda":
            opt_kw["fused"] = True
        opt = torch.optim.AdamW(actor_params, **opt_kw)
    bs = min(int(cfg.batch_size), max(n, 1))
    total_steps = max(1, int(cfg.epochs) * math.ceil(n / bs))
    use_bf16 = bool(cfg.use_bf16 and device.type == "cuda")
    lc_drop = float(max(0.0, min(1.0, cfg.last_controls_dropout_prob)))

    last_val: dict[str, dict[str, float]] = {}
    last_train_loss = 0.0
    step_idx = 0
    for _ep in range(1, int(cfg.epochs) + 1):
        model.train()
        perm = torch.randperm(n)
        tr_loss = 0.0
        for s in range(0, n, bs):
            cur_lr = _compute_round_lr(step_idx, total_steps, float(lr), warmup_steps=warmup_steps)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            idx = perm[s : s + bs]
            ent = data["entities"][idx].to(device=device, dtype=torch.float32)
            em = data["entity_mask"][idx].to(device=device)
            am = data["action_mask"][idx].to(device=device)
            tp = data["target_probs"][idx].to(device=device, dtype=torch.float32)
            if lc_drop > 0.0:
                drop_mask = torch.rand((ent.shape[0],), device=device) < lc_drop
                if bool(drop_mask.any()):
                    ent[drop_mask, 7, 18:26] = 0.0
            loss, _ = _compute_student_loss(
                model, ent, em, am, tp, reverse_weight=cfg.reverse_kl_weight, use_bf16=use_bf16, device=device
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor_params, 1.0)
            opt.step()
            step_idx += 1
            tr_loss += float(loss.item()) * idx.numel()
        last_train_loss = tr_loss / max(n, 1)
        # Always evaluate validation in fp32 so reported metrics match fp32 evaluation bit-for-bit.
        last_val = evaluate_dagger_val(
            model, val_by_mode, reverse_weight=cfg.reverse_kl_weight, device=device, use_bf16=False
        )

    meta = save_checkpoint_bundle(out_bundle, model, step=round_idx, iteration=round_idx, run_name=run_name)
    wall_s = round(time.perf_counter() - t0, 2)
    del data
    gc.collect()
    return {
        "round": round_idx,
        "bundle": str(out_bundle),
        "policy_hash": meta.policy_hash[:12],
        "train_frames": n,
        "train_loss": round(last_train_loss, 4),
        "wall_s": wall_s,
        "val_by_mode": last_val,
    }


def calibrate_sparse_goal_critic(
    shards: list[str],
    model_cfg: ModelConfig,
    *,
    cfg: DaggerConfig,
    device: torch.device,
    student_model: ActorCriticEntityTx | None = None,
    out_path: Path | None = None,
) -> tuple[HLGaussCritic, dict[str, float]]:
    """Train a standalone sparse-goal HL-Gauss EntityTx critic on discounted Stage 1 outcomes.

    If `student_model` is provided and `cfg.critic_sync_to_student` is True, copies the calibrated
    trunk into `student_model.critic_trunk` and fits `student_model.critic_head.v_sparse` directly
    on the same outcomes so Stage 3 PPO starts with a warm calibrated V_sparse critic.
    """
    t0 = time.perf_counter()
    data = load_dagger_shards(shards)
    has_goal = data["has_goal"].bool()
    n_goal = int(has_goal.sum().item())

    # Prefer genuine goal-terminated trajectories; fall back to all frames if very few goals (e.g. tiny smoke run)
    if n_goal >= 256:
        ent_all = data["entities"][has_goal]
        em_all = data["entity_mask"][has_goal]
        y_all = data["goal_return"][has_goal]
        used_goal_only = True
    else:
        ent_all = data["entities"]
        em_all = data["entity_mask"]
        y_all = data["goal_return"]
        used_goal_only = False

    n = int(ent_all.shape[0])
    n_val = max(1, int(round(0.1 * n))) if n >= 20 else 0
    perm_split = torch.randperm(n)
    val_idx = perm_split[:n_val]
    tr_idx = perm_split[n_val:] if n_val > 0 else perm_split

    hl_critic = HLGaussCritic(
        model_cfg,
        num_bins=cfg.critic_num_bins,
        v_min=-1.0,
        v_max=1.0,
        sigma_ratio=cfg.critic_sigma_ratio,
    ).to(device)
    opt_kw: dict[str, Any] = {"lr": float(cfg.critic_lr), "weight_decay": float(cfg.weight_decay)}
    if device.type == "cuda":
        opt_kw["fused"] = True
    opt = torch.optim.AdamW(hl_critic.parameters(), **opt_kw)
    n_tr = int(tr_idx.numel())
    bs = min(int(cfg.critic_batch_size), max(n_tr, 1))
    use_bf16 = bool(cfg.use_bf16 and device.type == "cuda")

    last_tr_ce = 0.0
    for _ep in range(max(1, int(cfg.critic_epochs))):
        hl_critic.train()
        order = tr_idx[torch.randperm(n_tr)]
        ep_loss = 0.0
        for s in range(0, n_tr, bs):
            idx = order[s : s + bs]
            eb = ent_all[idx].to(device=device, dtype=torch.float32)
            mb = em_all[idx].to(device=device)
            yb = y_all[idx].to(device=device, dtype=torch.float32)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = hl_critic.forward_logits(eb, mb)
            loss = hl_gauss_loss(logits, yb, v_min=-1.0, v_max=1.0, sigma_ratio=cfg.critic_sigma_ratio)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(hl_critic.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item()) * idx.numel()
        last_tr_ce = ep_loss / max(n_tr, 1)

    # Validation calibration metrics (MSE + sign accuracy on non-trivial states)
    val_mse = 0.0
    val_sign_acc = 0.0
    hl_critic.eval()
    eval_idx = val_idx if n_val > 0 else tr_idx
    with torch.no_grad():
        preds_l = []
        for s in range(0, int(eval_idx.numel()), bs):
            idx = eval_idx[s : s + bs]
            eb = ent_all[idx].to(device=device, dtype=torch.float32)
            mb = em_all[idx].to(device=device)
            preds_l.append(hl_critic.predict_value(eb, mb).cpu())
        preds = torch.cat(preds_l, dim=0)
        y_ev = y_all[eval_idx]
        val_mse = float(F.mse_loss(preds, y_ev).item())
        nz = y_ev.abs() > 0.05
        if bool(nz.any()):
            val_sign_acc = float(((preds[nz] > 0.0) == (y_ev[nz] > 0.0)).float().mean().item())

    # Warm-sync into student_model's native TwoHeadCritic (preserves exact EntityTx schema!)
    if student_model is not None and cfg.critic_sync_to_student:
        sync_hl_gauss_to_student_critic(hl_critic, student_model)
        # Quick 2-epoch linear-head calibration of v_sparse on frozen trunk for exact MSE calibration
        for p in student_model.critic_trunk.parameters():
            p.requires_grad_(False)
        for p in student_model.critic_head.parameters():
            p.requires_grad_(True)
        head_opt = torch.optim.AdamW(student_model.critic_head.v_sparse.parameters(), lr=2e-3)
        student_model.critic_trunk.eval()
        student_model.critic_head.train()
        for _ in range(2):
            order = tr_idx[torch.randperm(n_tr)]
            for s in range(0, n_tr, bs):
                idx = order[s : s + bs]
                eb = ent_all[idx].to(device=device, dtype=torch.float32)
                mb = em_all[idx].to(device=device)
                yb = y_all[idx].to(device=device, dtype=torch.float32)
                with torch.no_grad():
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        feat = student_model.critic_trunk(eb, mb)
                v_s, _ = student_model.critic_head(feat)
                loss_v = F.mse_loss(v_s, yb)
                head_opt.zero_grad(set_to_none=True)
                loss_v.backward()
                head_opt.step()
        for p in student_model.critic_trunk.parameters():
            p.requires_grad_(True)

    metrics = {
        "train_hl_ce": round(last_tr_ce, 4),
        "val_mse": round(val_mse, 4),
        "val_sign_acc": round(val_sign_acc, 4),
        "samples": float(n),
        "goal_samples_available": float(n_goal),
        "used_goal_only": float(1.0 if used_goal_only else 0.0),
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    if out_path is not None:
        hl_critic.save(out_path, metadata=metrics)
    del data
    gc.collect()
    return hl_critic, metrics


def run_stage1_dagger(cfg: DaggerConfig) -> dict[str, Any]:
    """Run full Stage 1: Denoised DAgger warm-start + sparse-goal HL-Gauss critic calibration."""
    t_all = time.perf_counter()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    device = _resolve_device(cfg.device)
    out_dir = Path(cfg.out_dir)
    work_dir = Path(cfg.work_dir) if cfg.work_dir else (out_dir / "stage1_shards")
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    teacher = DistillTeacher(cfg.teacher, device=device, repo_root=cfg.repo_root)
    modes = list(cfg.modes) if cfg.modes else list(teacher.supported_modes)

    if cfg.init_bundle and Path(cfg.init_bundle).is_dir():
        model, _, _ = load_checkpoint_bundle(cfg.init_bundle, device=device, load_train_state=False)
        mcfg = model.cfg
    else:
        mcfg = ModelConfig(
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            n_layers=cfg.n_layers,
            ffn_dim=cfg.ffn_dim,
            action_space=cfg.action_space,
            equivariant_x_mirror=cfg.equivariant_x_mirror,
        )
        model = ActorCriticEntityTx(mcfg).to(device)

    val_by_mode: dict[str, dict[str, torch.Tensor]] = {}
    all_shards: list[str] = []
    collect_logs: list[dict[str, Any]] = []
    rounds_log: list[dict[str, Any]] = []

    raw_temp = cfg.teacher_temp if cfg.teacher_temp is not None else teacher.default_teacher_temp
    eff_temp_desc = f"T={float(raw_temp):.3f}" if float(raw_temp) > 0.0 else f"h_max={cfg.h_max}"

    # Create persistent actor optimizer once so AdamW moments carry cleanly across DAgger rounds
    actor_opt: torch.optim.Optimizer | None = None
    if cfg.preserve_optimizer:
        actor_params = list(model.actor_trunk.parameters()) + list(model.actor_head.parameters())
        opt_kw: dict[str, Any] = {"lr": float(cfg.lr), "weight_decay": float(cfg.weight_decay)}
        if device.type == "cuda":
            opt_kw["fused"] = True
        actor_opt = torch.optim.AdamW(actor_params, **opt_kw)

    print(
        f"[Stage 1] Denoised DAgger: teacher={teacher.name} modes={modes} "
        f"target={eff_temp_desc} rev_w={cfg.reverse_kl_weight} lc_drop={cfg.last_controls_dropout_prob} "
        f"preserve_opt={cfg.preserve_optimizer} action_space={mcfg.action_space} device={device}",
        flush=True,
    )

    # Collect validation + Round 0 teacher-driven base shards
    for ts in modes:
        mode = f"{ts}v{ts}"
        v_shard = work_dir / f"val_{mode}.pt"
        v_info = collect_dagger_shard(
            teacher=teacher,
            student=None,
            team_size=ts,
            target_frames=cfg.val_frames_per_mode,
            out_shard=v_shard,
            cfg=cfg,
            device=device,
            seed=cfg.seed + 91000 + ts * 1000,
            vs_teacher_frac=0.0,
            stoch_frac=0.0,
        )
        val_by_mode[mode] = load_dagger_shards([str(v_shard)], cap=cfg.val_frames_per_mode)

        b_shard = work_dir / f"r0_{mode}.pt"
        b_info = collect_dagger_shard(
            teacher=teacher,
            student=None,
            team_size=ts,
            target_frames=cfg.base_frames_per_mode,
            out_shard=b_shard,
            cfg=cfg,
            device=device,
            seed=cfg.seed + 11000 + ts * 1000,
            vs_teacher_frac=0.0,
            stoch_frac=0.0,
        )
        all_shards.append(str(b_shard))
        collect_logs.append({"round": 0, "mode": mode, **b_info})
        print(
            f"  [Stage 1] R0 {mode}: {b_info['frames']:,}f @ {b_info['fps']:,.0f} fps | "
            f"H: {b_info['mean_ent_before']:.2f}->{b_info['mean_ent_after']:.2f} (T={b_info['mean_temp']:.2f}) | "
            f"goals={b_info['goals_recorded']}",
            flush=True,
        )
        _ = v_info

    # Train Round 0
    r0_bundle = out_dir / "bundles" / f"stage1_{teacher.name}_r0"
    tr0 = train_dagger_actor_round(
        model,
        all_shards,
        val_by_mode,
        out_bundle=r0_bundle,
        run_name=f"distill-s1-{teacher.name}-r0",
        round_idx=0,
        cfg=cfg,
        lr=cfg.lr,
        device=device,
        optimizer=actor_opt,
        warmup_steps=0,
    )
    rounds_log.append(tr0)
    cur_bundle = r0_bundle
    print(
        f"  [Stage 1] Train R0 ({tr0['wall_s']}s): loss={tr0['train_loss']:.4f} | "
        + " | ".join(
            f"{m}:fwd={v.get('fwd_kl',0):.3f},rev={v.get('rev_kl',0):.3f},acc={v.get('exact8_acc',0):.3f}"
            for m, v in tr0["val_by_mode"].items()
        ),
        flush=True,
    )

    # Rounds 1..dagger_rounds: Student-driven DAgger
    for r in range(1, int(cfg.dagger_rounds) + 1):
        model.eval()
        for ts in modes:
            mode = f"{ts}v{ts}"
            d_shard = work_dir / f"r{r}_{mode}.pt"
            d_info = collect_dagger_shard(
                teacher=teacher,
                student=model,
                team_size=ts,
                target_frames=cfg.dagger_frames_per_mode,
                out_shard=d_shard,
                cfg=cfg,
                device=device,
                seed=cfg.seed + 100000 * r + ts * 1000,
                vs_teacher_frac=0.5,
                stoch_frac=cfg.stoch_frac,
            )
            all_shards.append(str(d_shard))
            collect_logs.append({"round": r, "mode": mode, **d_info})
            print(
                f"  [Stage 1] Collect R{r} {mode}: {d_info['frames']:,}f @ {d_info['fps']:,.0f} fps | "
                f"online_ex8={d_info['online_exact8']} | goals={d_info['goals_recorded']}",
                flush=True,
            )

        rb = out_dir / "bundles" / f"stage1_{teacher.name}_r{r}"
        tr = train_dagger_actor_round(
            model,
            all_shards,
            val_by_mode,
            out_bundle=rb,
            run_name=f"distill-s1-{teacher.name}-r{r}",
            round_idx=r,
            cfg=cfg,
            lr=cfg.lr * (cfg.lr_decay_per_round ** r),
            device=device,
            optimizer=actor_opt,
            warmup_steps=50 if actor_opt is not None else 0,
        )
        rounds_log.append(tr)
        cur_bundle = rb
        print(
            f"  [Stage 1] Train R{r} ({tr['wall_s']}s): loss={tr['train_loss']:.4f} | "
            + " | ".join(
                f"{m}:fwd={v.get('fwd_kl',0):.3f},rev={v.get('rev_kl',0):.3f},acc={v.get('exact8_acc',0):.3f}"
                for m, v in tr["val_by_mode"].items()
            ),
            flush=True,
        )

    # Calibrate standalone HL-Gauss sparse-goal critic (and sync warm V_sparse into final Stage 1 bundle)
    critic_path: Path | None = None
    critic_metrics: dict[str, float] = {}
    if cfg.train_critic:
        critic_path = out_dir / f"stage1_{teacher.name}_hl_critic.pt"
        _, critic_metrics = calibrate_sparse_goal_critic(
            all_shards,
            mcfg,
            cfg=cfg,
            device=device,
            student_model=model,
            out_path=critic_path,
        )
        # Re-save final Stage 1 bundle so it includes the warm-calibrated V_sparse critic!
        final_bundle = out_dir / "bundles" / f"stage1_{teacher.name}_final"
        save_checkpoint_bundle(
            final_bundle,
            model,
            step=int(cfg.dagger_rounds),
            iteration=int(cfg.dagger_rounds),
            run_name=f"distill-s1-{teacher.name}-final",
        )
        cur_bundle = final_bundle
        print(
            f"  [Stage 1] Calibrated HL-Gauss Critic ({critic_metrics['wall_s']}s): "
            f"val_mse={critic_metrics['val_mse']:.4f}, sign_acc={critic_metrics['val_sign_acc']:.3f}, "
            f"samples={int(critic_metrics['samples']):,}",
            flush=True,
        )

    if not cfg.keep_shards:
        for p in work_dir.glob("*.pt"):
            try:
                p.unlink()
            except OSError:
                pass

    summary = {
        "stage": 1,
        "teacher": teacher.name,
        "modes": modes,
        "final_bundle": str(cur_bundle),
        "critic_path": str(critic_path) if critic_path is not None else None,
        "critic_metrics": critic_metrics,
        "shards": all_shards if cfg.keep_shards else [],
        "rounds": rounds_log,
        "collect": collect_logs,
        "wall_seconds": round(time.perf_counter() - t_all, 2),
        "config": asdict(cfg),
    }
    (out_dir / "stage1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
