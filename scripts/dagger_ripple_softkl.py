#!/usr/bin/env python3
"""Time-Aligned Shifted-Logit-Queue 3x Soft-KL DAgger Distiller for Ripple v1.1.

Distills Rolv-Arild's multi-mode (1v1 / 2v2 / 3v3) Ripple v1.1 (mode=kl) into a standard
Agudo EntityTx v2 (d_model=256, n_heads=4, n_layers=3, ffn_dim=768, factored8) policy:

  1. Exact barycentric 276 -> 29 projection (`M_276_TO_29`) preserving expected controls.
  2. Contrastive KL / CFG soft target distribution (`cfg` default, `kl_mix`, or `rl`) using
     both `ripple-v1.1.onnx` and `ripple-v1.1-bcm.onnx`.
  3. Shifted-logit-queue time alignment eliminating Ripple's 200 ms queue lag:
     - Round 0 (pure Ripple at 30 Hz, tick_skip=4): pairs `EntityObs(t)` with `prob_queue[-3]`
       (the exact target executing at `[t+8..t+11]`, centered inside Agudo's `action_delay=7`
       window `[t+7..t+14]`), skipping Ripple's idle kickoff wait frames (`valid_queue[-3]==False`).
     - Rounds 1..3 (DAgger at 120 Hz native cadence: Student 15 Hz delay=7 vs Ripple 30 Hz
       delay=0, plus Student vs Student): buffers each 30 Hz Student episode and shadow-labels
       `EntityObs(4k + 16)` by querying Ripple at `s_k` conditioned on the Student's actual
       executed 6-step future controls `[a_{k+5}..a_k]`. Zero hallucinated action queues!
  4. Native 120 Hz multi-mode calibration evaluation (greedy T=0 and T=0.3) vs:
     - Real Ripple v1.1 (mode=kl) in 1v1, 2v2, and 3v3
     - Native London in 1v1 (kickoff starts AND open-play snapshot starts)
     - Optional reference EntityTx bundle (e.g. gen2_750m) in 1v1.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gc
import json
import math
import multiprocessing
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.config import ModelConfig
from rl.curriculum.dataset import load_snapshot_bank
from rl.eval.bots import ElementBot, EntityTxPolicy, LondonBot, NectoBot, NextoBot, policy_act_controls
from rl.eval.ripple import (
    RIPPLE_QUEUE_STEPS,
    RIPPLE_TICK_SKIP,
    RippleActionMode,
    RippleBot,
    ripple_probs_276_to_29,
    ripple_target_probs_276,
)
from rl.models import (
    ACTION90_JUMP_PROBE_IDX,
    FACTORED_OFFSETS,
    FACTORED_TOTAL_LOGITS,
    ActorCriticEntityTx,
    factored_active_axis_mask,
    factored_bins_to_controls,
    greedy_factored_controls,
)
from rl.zoo import load_checkpoint_bundle, save_checkpoint_bundle
from scripts.dagger_softkl_suite import (
    _student_act_batch,
    compute_soft_kl_29,
    evaluate_val,
    load_shards,
    train_round,
)
from sim_core import ENTITY_COUNT, ENTITY_DIM, TERMINAL_NORMAL, make_sim_group


class RippleProbQueue:
    """6-step FIFO probability queue synchronized 1:1 with ``RippleBot.action_queue``.

    Before ``push()`` at Ripple step ``k`` (tick ``t = 4k``):
      - ``probs[-1]`` corresponds to the control executing on ``[t .. t+3]`` (+0 ticks)
      - ``probs[-2]`` corresponds to the control executing on ``[t+4 .. t+7]`` (+4 ticks)
      - ``probs[-3]`` corresponds to the control executing on ``[t+8 .. t+11]`` (+8 ticks)
      - ``probs[-4]`` corresponds to the control executing on ``[t+12 .. t+15]`` (+12 ticks)
    """

    def __init__(self, n_ctrl: int) -> None:
        self.n_ctrl = int(n_ctrl)
        self.probs = np.zeros((RIPPLE_QUEUE_STEPS, self.n_ctrl, FACTORED_TOTAL_LOGITS), dtype=np.float32)
        self.valid = np.zeros((RIPPLE_QUEUE_STEPS, self.n_ctrl), dtype=bool)

    def reset(self) -> None:
        self.probs.fill(0.0)
        self.valid.fill(False)

    def read_aligned_target(self, *, queue_blend: str = "slot3") -> tuple[np.ndarray, np.ndarray]:
        """Return ``(valid_mask[n_ctrl], probs29[n_ctrl, 29])`` aligned to student latency.

        Supported ``queue_blend`` values:
          - ``"slot1"``: ``probs[-1]`` (+0 ticks, matches 30 Hz delay=0)
          - ``"slot2"``: ``probs[-2]`` (+4 ticks, matches 30 Hz tick_skip=4, action_delay=3)
          - ``"slot3"``: ``probs[-3]`` (+8 ticks, matches 15 Hz tick_skip=8, action_delay=7)
          - ``"slot34"``: ``0.5 * (probs[-3] + probs[-4])`` (+8..+12 ticks)
        """
        if queue_blend == "slot1":
            return self.valid[-1].copy(), self.probs[-1].copy()
        if queue_blend == "slot2":
            return self.valid[-2].copy(), self.probs[-2].copy()
        if queue_blend == "slot3":
            return self.valid[-3].copy(), self.probs[-3].copy()
        if queue_blend == "slot34":
            mask = self.valid[-3].copy()
            p3 = self.probs[-3]
            p4 = self.probs[-4]
            both = (self.valid[-3] & self.valid[-4])[:, None]
            blended = np.where(both, 0.5 * (p3 + p4), p3).astype(np.float32)
            return mask, blended
        raise ValueError(
            f"Unsupported queue_blend={queue_blend!r} (expected 'slot1', 'slot2', 'slot3', or 'slot34')"
        )

    def push(self, new_probs29: np.ndarray, *, reset_fill: np.ndarray | None = None) -> None:
        """Advance the queue identically to ``RippleBot._push_and_pop_queue``."""
        p = np.asarray(new_probs29, dtype=np.float32)
        assert p.shape == (self.n_ctrl, FACTORED_TOTAL_LOGITS), f"Bad probs29 shape: {p.shape}"
        if reset_fill is not None and np.any(reset_fill):
            for i in np.where(reset_fill)[0]:
                self.probs[:, i, :] = p[i]
                self.valid[:, i] = True
        self.probs[1:] = self.probs[:-1]
        self.probs[0] = p
        self.valid[1:] = self.valid[:-1]
        self.valid[0] = True


def _make_ripple_bot(
    repo_root: Path,
    *,
    ripple_mode: str = "kl",
    seed: int = 0,
    load_base: bool = True,
) -> RippleBot:
    return RippleBot(
        model_path=repo_root / "third_party_bots" / "ripple" / "ripple-v1.1.onnx",
        base_path=repo_root / "third_party_bots" / "ripple" / "ripple-v1.1-bcm.onnx",
        mode=RippleActionMode(ripple_mode),
        load_base=load_base,
        stochastic_kickoffs=False,
        seed=seed,
        collision_meshes_dir=repo_root / "assets",
    )


def _compute_p29(
    logits_rl: np.ndarray,
    logits_bcm: np.ndarray | None,
    *,
    target_mode: str,
    cfg_alpha: float,
    log_ratio_clip: float,
    kl_argmax_weight: float,
) -> np.ndarray:
    p276 = ripple_target_probs_276(
        logits_rl,
        logits_bcm,
        target_mode=target_mode,
        cfg_alpha=cfg_alpha,
        log_ratio_clip=log_ratio_clip,
        kl_argmax_weight=kl_argmax_weight,
    )
    return ripple_probs_276_to_29(p276)


def shadow_label_student_episode(
    shadow_bot: RippleBot,
    *,
    ep_states: list[dict[str, Any]],
    ep_ent: list[torch.Tensor],
    ep_emask: list[torch.Tensor],
    ep_aj: list[torch.Tensor],
    ep_ctrl: list[np.ndarray],
    controlled_indices: list[int],
    sample_stride: int = 2,
    target_mode: str = "cfg",
    cfg_alpha: float = 0.5,
    log_ratio_clip: float = 4.0,
    kl_argmax_weight: float = 0.5,
    queue_blend: str = "slot3",
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[np.ndarray]]:
    """Offline shadow-label a buffered 30 Hz episode using exact future executed controls.

    For each step ``k`` in ``0 .. T - 7``:
      - Feeds ``shadow_bot`` ``arena_states[k]`` and ``override_action_queue = [a_{k+5}..a_k]``
        (the exact controls applied on ticks ``[4k .. 4k+23]``).
      - Obtains Ripple's target distribution ``p29[k]`` planned for ticks ``[4k+24 .. 4k+27]``.
      - Pairs ``p29[k]`` (or ``0.5*(p29[k] + p29[k+1])`` for ``slot34``) with observation
        ``k_obs = k + 4`` (tick ``4k + 16``), which sits exactly 8 ticks before ``4k + 24``
        (matching Agudo's ``action_delay = 7`` execution window ``[4k+23 .. 4k+30]``).
    """
    n_steps = len(ep_states)
    n_labels = n_steps - RIPPLE_QUEUE_STEPS
    if n_labels <= 0:
        return [], [], [], []

    shadow_bot.reset()
    p29_seq: list[np.ndarray] = []
    for k in range(n_labels):
        # q_true[0] executes latest ([4k+20..4k+23]), q_true[-1] executes earliest ([4k..4k+3])
        q_true = np.stack(
            [ep_ctrl[k + 5], ep_ctrl[k + 4], ep_ctrl[k + 3], ep_ctrl[k + 2], ep_ctrl[k + 1], ep_ctrl[k]],
            axis=0,
        )
        logits_rl, logits_bcm = shadow_bot.predict_logits(
            ep_states[k],
            controlled_indices,
            elapsed_ticks=RIPPLE_TICK_SKIP,
            override_action_queue=q_true,
        )
        p29_seq.append(
            _compute_p29(
                logits_rl,
                logits_bcm,
                target_mode=target_mode,
                cfg_alpha=cfg_alpha,
                log_ratio_clip=log_ratio_clip,
                kl_argmax_weight=kl_argmax_weight,
            )
        )

    out_ent: list[torch.Tensor] = []
    out_emask: list[torch.Tensor] = []
    out_aj: list[torch.Tensor] = []
    out_p29: list[np.ndarray] = []

    slot_obs_offset = {"slot1": 6, "slot2": 5, "slot3": 4, "slot34": 4}
    if queue_blend not in slot_obs_offset:
        raise ValueError(f"Unsupported queue_blend={queue_blend!r}")
    obs_shift = slot_obs_offset[queue_blend]

    stride = max(1, int(sample_stride))
    for k in range(0, n_labels, stride):
        k_obs = k + obs_shift
        if k_obs >= n_steps:
            break
        if queue_blend == "slot34" and (k + 1) < n_labels:
            tgt = (0.5 * (p29_seq[k] + p29_seq[k + 1])).astype(np.float32)
        else:
            tgt = p29_seq[k]
        out_ent.append(ep_ent[k_obs])
        out_emask.append(ep_emask[k_obs])
        out_aj.append(ep_aj[k_obs])
        out_p29.append(tgt)

    return out_ent, out_emask, out_aj, out_p29


def _collect_ripple_teacher_worker(payload: dict[str, Any]) -> dict[str, Any]:
    """Round-0 pure Ripple v1.1 (30 Hz) collection with shifted-logit-queue alignment."""
    torch.set_num_threads(1)
    repo_root = Path(payload["repo_root"])
    team_size = int(payload["team_size"])
    num_arenas = int(payload["num_arenas"])
    target_frames = int(payload["target_frames"])
    seed = int(payload["seed"])
    snap_path = payload["snapshot_bank"]
    kickoff_weight = float(payload["kickoff_weight"])
    subgame_seconds = float(payload["subgame_seconds"])
    out_shard = Path(payload["out_shard"])
    sample_stride = max(1, int(payload["sample_stride"]))
    target_mode = str(payload["target_mode"])
    cfg_alpha = float(payload["cfg_alpha"])
    log_ratio_clip = float(payload["log_ratio_clip"])
    kl_argmax_weight = float(payload["kl_argmax_weight"])
    queue_blend = str(payload["queue_blend"])
    ripple_mode = str(payload["ripple_mode"])

    t0 = time.perf_counter()
    p_per_arena = 2 * team_size
    all_local = list(range(p_per_arena))
    need_base = target_mode != "rl" or ripple_mode in ("kl", "inverse-kl")

    bots = [
        _make_ripple_bot(repo_root, ripple_mode=ripple_mode, seed=seed + a * 31, load_base=need_base)
        for a in range(num_arenas)
    ]
    pqueues = [RippleProbQueue(p_per_arena) for _ in range(num_arenas)]
    step_in_ep = [0 for _ in range(num_arenas)]

    grp, buf = make_sim_group(
        num_arenas=num_arenas,
        team_size=team_size,
        base_seed=seed,
        num_threads=1,
        tick_skip=RIPPLE_TICK_SKIP,
        action_delay=0,
        no_touch_seconds=10.0,
        max_episode_seconds=subgame_seconds if snap_path else 120.0,
        collision_meshes_dir=repo_root / "assets",
        pin_memory=False,
        use_direct_controls=True,
    )
    if snap_path and Path(snap_path).is_file():
        snaps, _ = load_snapshot_bank(snap_path)
        grp.push_snapshots(snaps)
        grp.set_setter_weights([kickoff_weight, 0.0, 1.0 - kickoff_weight])
    grp.reset_all()

    ent_out = torch.empty((target_frames, ENTITY_COUNT, ENTITY_DIM), dtype=torch.bfloat16)
    emask_out = torch.empty((target_frames, ENTITY_COUNT), dtype=torch.uint8)
    allow_jump_out = torch.empty((target_frames,), dtype=torch.uint8)
    probs29_out = torch.empty((target_frames, FACTORED_TOTAL_LOGITS), dtype=torch.bfloat16)

    cursor = 0
    total_players = num_arenas * p_per_arena
    exec_ctrls = np.zeros((total_players, 8), dtype=np.float32)
    sim_steps = 0
    skipped_idle = 0

    while cursor < target_frames:
        for a in range(num_arenas):
            base = a * p_per_arena
            if (step_in_ep[a] % sample_stride) == 0 and cursor < target_frames:
                valid_mask, aligned_p29 = pqueues[a].read_aligned_target(queue_blend=queue_blend)
                valid_idxs = np.where(valid_mask)[0]
                if len(valid_idxs) > 0:
                    take = min(len(valid_idxs), target_frames - cursor)
                    sel_local = valid_idxs[:take]
                    sel_flat = torch.tensor([base + int(lp) for lp in sel_local], dtype=torch.long)
                    end = cursor + take
                    ent_out[cursor:end] = buf.entities[sel_flat].to(torch.bfloat16)
                    emask_out[cursor:end] = buf.entity_mask[sel_flat]
                    allow_jump_out[cursor:end] = buf.action_mask[sel_flat, ACTION90_JUMP_PROBE_IDX]
                    probs29_out[cursor:end] = torch.from_numpy(aligned_p29[sel_local]).to(torch.bfloat16)
                    cursor = end
                else:
                    skipped_idle += p_per_arena

            st = grp.get_arena_state(a)
            ctrls = bots[a].act_team_controls(st, all_local, elapsed_ticks=RIPPLE_TICK_SKIP)
            exec_ctrls[base : base + p_per_arena] = ctrls
            assert bots[a].last_logits is not None
            p29_new = _compute_p29(
                bots[a].last_logits,
                bots[a].last_base_logits,
                target_mode=target_mode,
                cfg_alpha=cfg_alpha,
                log_ratio_clip=log_ratio_clip,
                kl_argmax_weight=kl_argmax_weight,
            )
            pqueues[a].push(p29_new, reset_fill=bots[a].last_reset_fill)
            step_in_ep[a] += 1

        buf.controls.copy_(torch.from_numpy(exec_ctrls))
        grp.step_first_half_async()
        grp.sync()
        grp.step_second_half_async()
        grp.sync()
        sim_steps += 1

        for a in range(num_arenas):
            if int(buf.terminals[a * p_per_arena].item()) != 0:
                bots[a].reset()
                pqueues[a].reset()
                step_in_ep[a] = 0

    out_shard.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "entities": ent_out[:cursor].contiguous(),
            "entity_mask": emask_out[:cursor].contiguous(),
            "allow_jump": allow_jump_out[:cursor].contiguous(),
            "probs29": probs29_out[:cursor].contiguous(),
        },
        out_shard,
    )
    wall_s = time.perf_counter() - t0
    return {
        "shard": str(out_shard),
        "team_size": team_size,
        "frames": cursor,
        "sim_steps": sim_steps,
        "skipped_idle_frames": skipped_idle,
        "wall_s": round(wall_s, 2),
        "fps": round(cursor / max(wall_s, 1e-6), 1),
        "vs_teacher": False,
        "exact8_agree": None,
    }


def _collect_ripple_dagger_worker(payload: dict[str, Any]) -> dict[str, Any]:
    """Rounds 1..3 DAgger collector at 120 Hz native cadence with exact offline shadow-labeling."""
    torch.set_num_threads(1)
    repo_root = Path(payload["repo_root"])
    team_size = int(payload["team_size"])
    num_arenas = int(payload["num_arenas"])
    target_frames = int(payload["target_frames"])
    seed = int(payload["seed"])
    snap_path = payload["snapshot_bank"]
    kickoff_weight = float(payload["kickoff_weight"])
    subgame_seconds = float(payload["subgame_seconds"])
    out_shard = Path(payload["out_shard"])
    student_bundle = str(payload["student_bundle"])
    vs_teacher = bool(payload["vs_teacher"])
    stoch_frac = float(payload["stoch_frac"])
    sample_stride = max(1, int(payload["sample_stride"]))
    target_mode = str(payload["target_mode"])
    cfg_alpha = float(payload["cfg_alpha"])
    log_ratio_clip = float(payload["log_ratio_clip"])
    kl_argmax_weight = float(payload["kl_argmax_weight"])
    queue_blend = str(payload["queue_blend"])
    ripple_mode = str(payload["ripple_mode"])
    student_tick_skip = int(payload.get("student_tick_skip", 8))
    student_delay = int(payload.get("student_action_delay", 7))

    t0 = time.perf_counter()
    student, _, _ = load_checkpoint_bundle(student_bundle, device="cpu", load_train_state=False)
    student.eval()

    p_per_arena = 2 * team_size
    total_players = num_arenas * p_per_arena
    need_base = target_mode != "rl" or ripple_mode in ("kl", "inverse-kl")

    if vs_teacher:
        stu_local = list(range(team_size))
        opp_local = list(range(team_size, p_per_arena))
        opp_bots = [
            _make_ripple_bot(repo_root, ripple_mode=ripple_mode, seed=seed + 100 + a * 37, load_base=need_base)
            for a in range(num_arenas)
        ]
    else:
        stu_local = list(range(p_per_arena))
        opp_local = []
        opp_bots = []

    shadow_bot = _make_ripple_bot(repo_root, ripple_mode=ripple_mode, seed=seed + 999, load_base=need_base)

    grp, buf = make_sim_group(
        num_arenas=num_arenas,
        team_size=team_size,
        base_seed=seed,
        num_threads=1,
        tick_skip=1,
        action_delay=0,
        no_touch_seconds=10.0,
        max_episode_seconds=subgame_seconds if snap_path else 45.0,
        collision_meshes_dir=repo_root / "assets",
        pin_memory=False,
        use_direct_controls=True,
    )
    if snap_path and Path(snap_path).is_file():
        snaps, _ = load_snapshot_bank(snap_path)
        grp.push_snapshots(snaps)
        grp.set_setter_weights([kickoff_weight, 0.0, 1.0 - kickoff_weight])
    grp.reset_all()

    n_stoch = int(round(num_arenas * stoch_frac))
    arena_is_stoch = [a < n_stoch for a in range(num_arenas)]

    # Per-arena 120 Hz state + delayed control buffers
    ticks_since_reset = [0 for _ in range(num_arenas)]
    active_ctrl = np.zeros((total_players, 8), dtype=np.float32)
    pending_ctrl: list[np.ndarray | None] = [None for _ in range(total_players)]
    apply_at_tick = [-1 for _ in range(total_players)]

    # Per-arena 30 Hz Student episode buffers for exact offline shadow-labeling
    ep_states: list[list[dict[str, Any]]] = [[] for _ in range(num_arenas)]
    ep_ent: list[list[torch.Tensor]] = [[] for _ in range(num_arenas)]
    ep_emask: list[list[torch.Tensor]] = [[] for _ in range(num_arenas)]
    ep_aj: list[list[torch.Tensor]] = [[] for _ in range(num_arenas)]
    ep_ctrl: list[list[np.ndarray]] = [[] for _ in range(num_arenas)]

    ent_out = torch.empty((target_frames, ENTITY_COUNT, ENTITY_DIM), dtype=torch.bfloat16)
    emask_out = torch.empty((target_frames, ENTITY_COUNT), dtype=torch.uint8)
    allow_jump_out = torch.empty((target_frames,), dtype=torch.uint8)
    probs29_out = torch.empty((target_frames, FACTORED_TOTAL_LOGITS), dtype=torch.bfloat16)

    cursor = 0
    episodes_labeled = 0
    agree_hits = 0
    agree_total = 0

    def _flush_arena(a: int) -> None:
        nonlocal cursor, episodes_labeled, agree_hits, agree_total
        if cursor >= target_frames or len(ep_states[a]) <= RIPPLE_QUEUE_STEPS:
            ep_states[a].clear()
            ep_ent[a].clear()
            ep_emask[a].clear()
            ep_aj[a].clear()
            ep_ctrl[a].clear()
            return

        l_ent, l_em, l_aj, l_p29 = shadow_label_student_episode(
            shadow_bot,
            ep_states=ep_states[a],
            ep_ent=ep_ent[a],
            ep_emask=ep_emask[a],
            ep_aj=ep_aj[a],
            ep_ctrl=ep_ctrl[a],
            controlled_indices=stu_local,
            sample_stride=sample_stride,
            target_mode=target_mode,
            cfg_alpha=cfg_alpha,
            log_ratio_clip=log_ratio_clip,
            kl_argmax_weight=kl_argmax_weight,
            queue_blend=queue_blend,
        )
        episodes_labeled += 1
        for ent_k, em_k, aj_k, p29_k in zip(l_ent, l_em, l_aj, l_p29):
            if cursor >= target_frames:
                break
            n_row = ent_k.shape[0]
            take = min(n_row, target_frames - cursor)
            end = cursor + take
            ent_out[cursor:end] = ent_k[:take]
            emask_out[cursor:end] = em_k[:take]
            allow_jump_out[cursor:end] = aj_k[:take]
            probs29_out[cursor:end] = torch.from_numpy(p29_k[:take]).to(torch.bfloat16)
            cursor = end

            if not arena_is_stoch[a]:
                with torch.no_grad():
                    am = torch.zeros((take, 90), dtype=torch.uint8)
                    am[:, ACTION90_JUMP_PROBE_IDX] = aj_k[:take]
                    ent_f = ent_k[:take].float()
                    lg = student.actor_logits(ent_f, em_k[:take], am)
                    active_m = factored_active_axis_mask(ent_f, am)
                    eq = torch.ones((take,), dtype=torch.bool)
                    p29_t = torch.from_numpy(p29_k[:take])
                    for h in range(8):
                        s_i, e_i = FACTORED_OFFSETS[h], FACTORED_OFFSETS[h + 1]
                        eq &= (lg[:, s_i:e_i].argmax(dim=-1) == p29_t[:, s_i:e_i].argmax(dim=-1)) | (active_m[:, h] < 0.5)
                    agree_hits += int(eq.sum().item())
                    agree_total += take

        ep_states[a].clear()
        ep_ent[a].clear()
        ep_emask[a].clear()
        ep_aj[a].clear()
        ep_ctrl[a].clear()

    stu_flat_by_arena = [[a * p_per_arena + lp for lp in stu_local] for a in range(num_arenas)]
    stu_flat_t_by_arena = [torch.tensor(fl, dtype=torch.long) for fl in stu_flat_by_arena]

    # Cap max ticks to guarantee termination even if episodes are unusually short/long
    max_ticks = max(12000, int(target_frames * 24))
    tick = 0
    while cursor < target_frames and tick < max_ticks:
        greedy_flat: list[int] = []
        stoch_flat: list[int] = []
        state_cache: dict[int, dict[str, Any]] = {}

        # 1) Query Student (15 Hz) and opponent Ripple (30 Hz)
        for a in range(num_arenas):
            t_ep = ticks_since_reset[a]
            if (t_ep % student_tick_skip) == 0:
                if arena_is_stoch[a]:
                    stoch_flat.extend(stu_flat_by_arena[a])
                else:
                    greedy_flat.extend(stu_flat_by_arena[a])

            if (t_ep % RIPPLE_TICK_SKIP) == 0:
                st = grp.get_arena_state(a)
                state_cache[a] = st
                if vs_teacher:
                    opp_c = opp_bots[a].act_team_controls(st, opp_local, elapsed_ticks=RIPPLE_TICK_SKIP)
                    base = a * p_per_arena
                    for i_o, lp in enumerate(opp_local):
                        active_ctrl[base + lp] = opp_c[i_o]

        if greedy_flat:
            gf = torch.tensor(greedy_flat, dtype=torch.long)
            ctrls_g = _student_act_batch(student, buf.entities[gf], buf.entity_mask[gf], buf.action_mask[gf], temperature=0.0)
            for idx_f, c in zip(greedy_flat, ctrls_g):
                a = idx_f // p_per_arena
                pending_ctrl[idx_f] = c
                apply_at_tick[idx_f] = ticks_since_reset[a] + student_delay

        if stoch_flat:
            sf = torch.tensor(stoch_flat, dtype=torch.long)
            ctrls_s = _student_act_batch(student, buf.entities[sf], buf.entity_mask[sf], buf.action_mask[sf], temperature=0.7)
            for idx_f, c in zip(stoch_flat, ctrls_s):
                a = idx_f // p_per_arena
                pending_ctrl[idx_f] = c
                apply_at_tick[idx_f] = ticks_since_reset[a] + student_delay

        # 2) Apply Student controls whose 7-tick delay just matured
        for a in range(num_arenas):
            t_ep = ticks_since_reset[a]
            for idx_f in stu_flat_by_arena[a]:
                if pending_ctrl[idx_f] is not None and t_ep >= apply_at_tick[idx_f]:
                    active_ctrl[idx_f] = pending_ctrl[idx_f]
                    pending_ctrl[idx_f] = None
                    apply_at_tick[idx_f] = -1

        # 3) Record 30 Hz Student snapshot + exact active control BEFORE stepping
        for a, st in state_cache.items():
            fl_t = stu_flat_t_by_arena[a]
            ep_states[a].append(st)
            ep_ent[a].append(buf.entities[fl_t].to(torch.bfloat16).clone())
            ep_emask[a].append(buf.entity_mask[fl_t].clone())
            ep_aj[a].append(buf.action_mask[fl_t, ACTION90_JUMP_PROBE_IDX].clone())
            ep_ctrl[a].append(active_ctrl[stu_flat_by_arena[a]].copy())

        # 4) Step 1 physics tick (120 Hz)
        buf.controls.copy_(torch.from_numpy(active_ctrl))
        grp.step_first_half_async()
        grp.sync()
        grp.step_second_half_async()
        grp.sync()
        tick += 1

        for a in range(num_arenas):
            ticks_since_reset[a] += 1
            if int(buf.terminals[a * p_per_arena].item()) != 0:
                _flush_arena(a)
                ticks_since_reset[a] = 0
                base = a * p_per_arena
                active_ctrl[base : base + p_per_arena] = 0.0
                for lp in range(p_per_arena):
                    pending_ctrl[base + lp] = None
                    apply_at_tick[base + lp] = -1
                if vs_teacher:
                    opp_bots[a].reset()

    # Flush any buffered partial episodes if we still need frames
    for a in range(num_arenas):
        if cursor < target_frames:
            _flush_arena(a)

    out_shard.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "entities": ent_out[:cursor].contiguous(),
            "entity_mask": emask_out[:cursor].contiguous(),
            "allow_jump": allow_jump_out[:cursor].contiguous(),
            "probs29": probs29_out[:cursor].contiguous(),
        },
        out_shard,
    )
    wall_s = time.perf_counter() - t0
    return {
        "shard": str(out_shard),
        "team_size": team_size,
        "frames": cursor,
        "episodes_labeled": episodes_labeled,
        "wall_s": round(wall_s, 2),
        "fps": round(cursor / max(wall_s, 1e-6), 1),
        "vs_teacher": vs_teacher,
        "exact8_agree": round(agree_hits / max(agree_total, 1), 4) if agree_total > 0 else None,
    }


def collect_ripple_mode(
    pool: concurrent.futures.ProcessPoolExecutor | None,
    *,
    tag: str,
    team_size: int,
    total_frames: int,
    work_dir: Path,
    snap_path: str | None,
    kickoff_weight: float,
    subgame_seconds: float,
    workers: int,
    arenas_per_worker: int,
    base_seed: int,
    student_bundle: str | None,
    stoch_frac: float,
    sample_stride: int,
    target_mode: str,
    cfg_alpha: float,
    log_ratio_clip: float,
    kl_argmax_weight: float,
    queue_blend: str,
    ripple_mode: str,
    student_tick_skip: int = 8,
    student_action_delay: int = 7,
) -> list[dict[str, Any]]:
    n_w = max(1, int(workers))
    per_w = max(1, math.ceil(total_frames / n_w))
    worker_fn = _collect_ripple_teacher_worker if student_bundle is None else _collect_ripple_dagger_worker
    payloads = []
    for wi in range(n_w):
        vs_t = (student_bundle is not None) and (wi % 2 == 0)
        payloads.append(
            {
                "repo_root": str(REPO_ROOT),
                "team_size": team_size,
                "num_arenas": arenas_per_worker,
                "target_frames": per_w,
                "seed": base_seed + wi * 1009,
                "snapshot_bank": snap_path,
                "kickoff_weight": kickoff_weight,
                "subgame_seconds": subgame_seconds,
                "out_shard": str(work_dir / f"{tag}_w{wi:02d}.pt"),
                "student_bundle": student_bundle,
                "vs_teacher": vs_t,
                "stoch_frac": stoch_frac,
                "sample_stride": sample_stride,
                "target_mode": target_mode,
                "cfg_alpha": cfg_alpha,
                "log_ratio_clip": log_ratio_clip,
                "kl_argmax_weight": kl_argmax_weight,
                "queue_blend": queue_blend,
                "ripple_mode": ripple_mode,
                "student_tick_skip": int(student_tick_skip),
                "student_action_delay": int(student_action_delay),
            }
        )
    if pool is None or n_w == 1:
        return [worker_fn(p) for p in payloads]
    return [f.result() for f in [pool.submit(worker_fn, p) for p in payloads]]


def run_match_multimode_native_cadence(
    *,
    repo_root: Path,
    team_size: int,
    bundle_a: str,
    temp_a: float,
    opp_spec: str,
    seed: int,
    swap: bool,
    regulation_seconds: float,
    ripple_mode: str = "kl",
    open_play_snapshot_bank: str | None = None,
    kickoff_window_seconds: float = 10.0,
    student_tick_skip: int = 8,
    student_action_delay: int = 7,
) -> dict[str, Any]:
    """Run one 120 Hz native-cadence match (1v1/2v2/3v3) for Student vs Ripple/London/Nexto/Necto/Element/Bundle."""
    stu_pol = EntityTxPolicy(bundle_a, device="cpu", deterministic=(temp_a <= 0.0))
    opp_is_ripple = opp_spec == "ripple"
    opp_is_london = opp_spec == "london"

    if opp_is_ripple:
        opp_bot: Any = _make_ripple_bot(repo_root, ripple_mode=ripple_mode, seed=seed + 77)
        opp_skip, opp_delay = RIPPLE_TICK_SKIP, 0
    elif opp_is_london:
        assert team_size == 1, "LondonBot only supports 1v1"
        opp_bot = LondonBot(repo_root / "third_party_bots" / "redd", device="cpu")
        opp_skip, opp_delay = 8, 7
    elif opp_spec == "nexto":
        opp_bot = NextoBot(repo_root / "third_party_bots" / "nexto" / "nexto-model.pt", device="cpu")
        opp_skip, opp_delay = 8, 7
    elif opp_spec == "necto":
        opp_bot = NectoBot(repo_root / "third_party_bots" / "necto" / "necto-model.pt", device="cpu")
        opp_skip, opp_delay = 8, 7
    elif opp_spec == "element":
        assert team_size == 1, "ElementBot only supports 1v1"
        opp_bot = ElementBot(repo_root / "third_party_bots" / "element" / "model.p", device="cpu")
        opp_skip, opp_delay = 8, 7
    else:
        opp_bot = EntityTxPolicy(opp_spec, device="cpu", deterministic=True)
        opp_skip, opp_delay = 8, 7

    stu_skip, stu_delay = int(student_tick_skip), int(student_action_delay)
    grp, buf = make_sim_group(
        num_arenas=1,
        team_size=team_size,
        base_seed=int(seed),
        num_threads=1,
        tick_skip=1,
        action_delay=0,
        no_touch_seconds=0.0,
        max_episode_seconds=0.0,
        collision_meshes_dir=repo_root / "assets",
        pin_memory=False,
        use_direct_controls=True,
    )
    is_snapshot_mode = bool(open_play_snapshot_bank and Path(open_play_snapshot_bank).is_file())
    if is_snapshot_mode:
        snaps, _ = load_snapshot_bank(open_play_snapshot_bank)
        grp.push_snapshots(snaps)
        grp.set_setter_weights([0.0, 0.0, 1.0])
    grp.reset_all()
    stu_pol.reset()
    opp_bot.reset()

    p_per_arena = 2 * team_size
    blue_is_stu = not swap
    stu_local = list(range(team_size)) if blue_is_stu else list(range(team_size, p_per_arena))
    opp_local = list(range(team_size, p_per_arena)) if blue_is_stu else list(range(team_size))
    stu_t = torch.tensor(stu_local, dtype=torch.long)

    active_ctrl = np.zeros((p_per_arena, 8), dtype=np.float32)
    pending_ctrl: list[np.ndarray | None] = [None for _ in range(p_per_arena)]
    apply_at_tick = [-1 for _ in range(p_per_arena)]

    total_ticks = max(1, int(round(regulation_seconds * 120.0)))
    ticks_since_reset = 0
    sg = og = sko = oko = 0

    for _ in range(total_ticks):
        need_stu = (ticks_since_reset % stu_skip) == 0
        need_opp = (ticks_since_reset % opp_skip) == 0
        if need_stu or need_opp:
            st = grp.get_arena_state(0)
            if need_stu:
                c_stu = _student_act_batch(
                    stu_pol.model,
                    buf.entities[stu_t],
                    buf.entity_mask[stu_t],
                    buf.action_mask[stu_t],
                    temperature=temp_a,
                )
                for i_s, lp in enumerate(stu_local):
                    pending_ctrl[lp] = c_stu[i_s]
                    apply_at_tick[lp] = ticks_since_reset + stu_delay
            if need_opp:
                if opp_is_ripple:
                    c_opp = opp_bot.act_team_controls(st, opp_local, elapsed_ticks=RIPPLE_TICK_SKIP)
                    for i_o, lp in enumerate(opp_local):
                        active_ctrl[lp] = c_opp[i_o]
                else:
                    for lp in opp_local:
                        c_o = policy_act_controls(
                            opp_bot, st, lp, buf.entities[lp], buf.entity_mask[lp], buf.action_mask[lp]
                        )
                        pending_ctrl[lp] = c_o
                        apply_at_tick[lp] = ticks_since_reset + opp_delay

        for lp in range(p_per_arena):
            if pending_ctrl[lp] is not None and ticks_since_reset >= apply_at_tick[lp]:
                active_ctrl[lp] = pending_ctrl[lp]
                pending_ctrl[lp] = None
                apply_at_tick[lp] = -1

        buf.controls.copy_(torch.from_numpy(active_ctrl))
        grp.step_first_half_async()
        grp.sync()
        grp.step_second_half_async()
        grp.sync()
        ticks_since_reset += 1

        if int(buf.terminals[0].item()) == TERMINAL_NORMAL:
            r_blue = float(buf.rewards[0, 0].item())
            is_ko = (not is_snapshot_mode) and ((ticks_since_reset / 120.0) <= kickoff_window_seconds)
            if r_blue > 0.0:
                if blue_is_stu:
                    sg += 1
                    sko += int(is_ko)
                else:
                    og += 1
                    oko += int(is_ko)
            elif r_blue < 0.0:
                if blue_is_stu:
                    og += 1
                    oko += int(is_ko)
                else:
                    sg += 1
                    sko += int(is_ko)
            ticks_since_reset = 0
            active_ctrl.fill(0.0)
            for lp in range(p_per_arena):
                pending_ctrl[lp] = None
                apply_at_tick[lp] = -1
            stu_pol.reset()
            opp_bot.reset()

    pts = 1.0 if sg > og else (0.5 if sg == og else 0.0)
    return {"pts": pts, "sg": sg, "og": og, "sko": sko, "oko": oko}


def _eval_ripple_match_worker(payload: dict[str, Any]) -> dict[str, Any]:
    torch.set_num_threads(1)
    return run_match_multimode_native_cadence(
        repo_root=Path(payload["repo_root"]),
        team_size=int(payload["team_size"]),
        bundle_a=str(payload["bundle_a"]),
        temp_a=float(payload["temp_a"]),
        opp_spec=str(payload["opp_spec"]),
        seed=int(payload["seed"]),
        swap=bool(payload["swap"]),
        regulation_seconds=float(payload["regulation_seconds"]),
        ripple_mode=str(payload["ripple_mode"]),
        open_play_snapshot_bank=payload["open_play_snapshot_bank"],
        student_tick_skip=int(payload.get("student_tick_skip", 8)),
        student_action_delay=int(payload.get("student_action_delay", 7)),
    )


def eval_ripple_matchup(
    pool: concurrent.futures.ProcessPoolExecutor | None,
    *,
    bundle: Path,
    opp_spec: str,
    team_size: int,
    temp: float,
    seed_pairs: int,
    regulation_seconds: float,
    base_seed: int,
    ripple_mode: str = "kl",
    open_play_snapshot_bank: str | None = None,
    student_tick_skip: int = 8,
    student_action_delay: int = 7,
) -> dict[str, Any]:
    payloads = [
        {
            "repo_root": str(REPO_ROOT),
            "team_size": team_size,
            "bundle_a": str(bundle),
            "temp_a": float(temp),
            "opp_spec": opp_spec,
            "seed": base_seed + p * 7919,
            "swap": sw,
            "regulation_seconds": regulation_seconds,
            "ripple_mode": ripple_mode,
            "open_play_snapshot_bank": open_play_snapshot_bank,
            "student_tick_skip": int(student_tick_skip),
            "student_action_delay": int(student_action_delay),
        }
        for p in range(seed_pairs)
        for sw in (False, True)
    ]
    if pool is None:
        res = [_eval_ripple_match_worker(pl) for pl in payloads]
    else:
        res = [f.result() for f in [pool.submit(_eval_ripple_match_worker, pl) for pl in payloads]]
    n = len(res)
    pts = sum(r["pts"] for r in res)
    wr = pts / n
    se = math.sqrt(max(wr * (1.0 - wr), 1e-4) / n)
    sg, og = sum(r["sg"] for r in res), sum(r["og"] for r in res)
    sko, oko = sum(r["sko"] for r in res), sum(r["oko"] for r in res)
    return {
        "mode": f"{team_size}v{team_size}",
        "start_mode": "open_play" if open_play_snapshot_bank else "kickoff",
        "temp": temp,
        "opp": opp_spec,
        "games": n,
        "points": round(pts, 1),
        "winrate": round(wr, 4),
        "se": round(se, 4),
        "ci95_low": round(max(0.0, wr - 1.96 * se), 4),
        "ci95_high": round(min(1.0, wr + 1.96 * se), 4),
        "goals_for": sg,
        "goals_against": og,
        "ko_for": sko,
        "open_for": sg - sko,
        "ko_against": oko,
        "open_against": og - oko,
    }


def _resolve_snapshot_banks(
    modes: list[int],
    *,
    subgames_dir: str,
    tactical_1v1_bank: str,
) -> tuple[dict[int, str | None], str | None]:
    sub_dir = Path(subgames_dir)
    tact_1v1 = Path(tactical_1v1_bank)
    local_sub_dir = REPO_ROOT / "data" / "kaggle_replays"
    local_tact_1v1 = REPO_ROOT / "data" / "kaggle_replays_v2" / "subgames_tactical_1v1.bin"

    snaps: dict[int, str | None] = {}
    for ts in modes:
        if ts == 1:
            for cand in (tact_1v1, local_tact_1v1, sub_dir / "subgames_1v1.bin", local_sub_dir / "subgames_1v1.bin"):
                if cand.is_file():
                    snaps[ts] = str(cand)
                    break
            else:
                snaps[ts] = None
        else:
            for cand in (sub_dir / f"subgames_{ts}v{ts}.bin", local_sub_dir / f"subgames_{ts}v{ts}.bin"):
                if cand.is_file():
                    snaps[ts] = str(cand)
                    break
            else:
                snaps[ts] = None

    open_play_1v1 = None
    for cand in (sub_dir / "subgames_1v1.bin", local_sub_dir / "subgames_1v1.bin", tact_1v1, local_tact_1v1):
        if cand.is_file():
            open_play_1v1 = str(cand)
            break
    return snaps, open_play_1v1


def run_ripple_distillation(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    modes = [int(m) for m in args.modes]
    out_dir = Path(args.out_dir)
    work_dir = Path(args.work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    snaps, open_play_1v1 = _resolve_snapshot_banks(
        modes, subgames_dir=args.subgames_dir, tactical_1v1_bank=args.tactical_1v1_bank
    )

    print(
        f"\n============================================================\n"
        f"RIPPLE v1.1 SHIFTED-QUEUE SOFT-KL DAGGER | modes={modes}\n"
        f"target={args.target_mode}(alpha={args.cfg_alpha}) blend={args.queue_blend} "
        f"student_cadence=({args.student_tick_skip},{args.student_action_delay}) "
        f"d={args.d_model} L={args.n_layers} device={device}\n"
        f"============================================================",
        flush=True,
    )

    use_pool = int(args.workers) > 1
    ctx = multiprocessing.get_context("spawn")
    pool = concurrent.futures.ProcessPoolExecutor(max_workers=int(args.workers), mp_context=ctx) if use_pool else None

    try:
        val_by_mode: dict[str, dict[str, torch.Tensor]] = {}
        all_shards: list[str] = []

        # Validation + Round-0 Pure-Ripple shifted-queue collection
        for ts in modes:
            mode = f"{ts}v{ts}"
            v_stats = collect_ripple_mode(
                pool,
                tag=f"val_{mode}",
                team_size=ts,
                total_frames=args.val_frames_per_mode,
                work_dir=work_dir,
                snap_path=snaps[ts],
                kickoff_weight=args.kickoff_weight,
                subgame_seconds=args.subgame_seconds,
                workers=args.workers,
                arenas_per_worker=args.arenas_per_worker,
                base_seed=91000 + ts * 10000,
                student_bundle=None,
                stoch_frac=0.0,
                sample_stride=args.sample_stride,
                target_mode=args.target_mode,
                cfg_alpha=args.cfg_alpha,
                log_ratio_clip=args.log_ratio_clip,
                kl_argmax_weight=args.kl_argmax_weight,
                queue_blend=args.queue_blend,
                ripple_mode=args.ripple_mode,
            )
            val_by_mode[mode] = load_shards([s["shard"] for s in v_stats], cap=args.val_frames_per_mode)

            b_stats = collect_ripple_mode(
                pool,
                tag=f"r0_{mode}",
                team_size=ts,
                total_frames=args.r0_frames_per_mode,
                work_dir=work_dir,
                snap_path=snaps[ts],
                kickoff_weight=args.kickoff_weight,
                subgame_seconds=args.subgame_seconds,
                workers=args.workers,
                arenas_per_worker=args.arenas_per_worker,
                base_seed=11000 + ts * 10000,
                student_bundle=None,
                stoch_frac=0.0,
                sample_stride=args.sample_stride,
                target_mode=args.target_mode,
                cfg_alpha=args.cfg_alpha,
                log_ratio_clip=args.log_ratio_clip,
                kl_argmax_weight=args.kl_argmax_weight,
                queue_blend=args.queue_blend,
                ripple_mode=args.ripple_mode,
            )
            all_shards.extend([s["shard"] for s in b_stats])
            print(
                f"  [ripple] R0 {mode}: {sum(s['frames'] for s in b_stats):,}f @ "
                f"{sum(s['fps'] for s in b_stats):,.0f} fps (snap={snaps[ts]})",
                flush=True,
            )

        mcfg = ModelConfig(
            d_model=args.d_model,
            n_heads=4,
            n_layers=args.n_layers,
            ffn_dim=args.ffn_dim,
            action_space="factored8",
        )
        model = ActorCriticEntityTx(mcfg).to(device)
        rounds_log: list[dict[str, Any]] = []

        # Round 0 training
        r0_bundle = out_dir / "bundles" / "distil_ripple_softkl_r0"
        tr0 = train_round(
            model,
            all_shards,
            val_by_mode,
            out_bundle=r0_bundle,
            run_name="distil-ripple-softkl-r0",
            round_idx=0,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            device=device,
        )
        rounds_log.append(tr0)
        print(
            f"  [ripple] Train R0: {tr0['train_frames']:,}f ({tr0['wall_s']}s) | "
            + " | ".join(f"{m}:KL={v['kl']:.4f}(ex8={v['exact8_acc']:.3f})" for m, v in tr0["val_by_mode"].items()),
            flush=True,
        )
        cur_bundle = r0_bundle

        # Rounds 1..K DAgger (offline shadow-labeled Student trajectories)
        for r in range(1, args.rounds + 1):
            for ts in modes:
                mode = f"{ts}v{ts}"
                d_stats = collect_ripple_mode(
                    pool,
                    tag=f"r{r}_{mode}",
                    team_size=ts,
                    total_frames=args.dagger_frames_per_mode,
                    work_dir=work_dir,
                    snap_path=snaps[ts],
                    kickoff_weight=args.kickoff_weight,
                    subgame_seconds=args.subgame_seconds,
                    workers=args.workers,
                    arenas_per_worker=args.arenas_per_worker,
                    base_seed=100000 * r + ts * 10000,
                    student_bundle=str(cur_bundle),
                    stoch_frac=args.stoch_frac,
                    sample_stride=args.sample_stride,
                    target_mode=args.target_mode,
                    cfg_alpha=args.cfg_alpha,
                    log_ratio_clip=args.log_ratio_clip,
                    kl_argmax_weight=args.kl_argmax_weight,
                    queue_blend=args.queue_blend,
                    ripple_mode=args.ripple_mode,
                    student_tick_skip=args.student_tick_skip,
                    student_action_delay=args.student_action_delay,
                )
                all_shards.extend([s["shard"] for s in d_stats])
                ags = [s["exact8_agree"] for s in d_stats if s["exact8_agree"] is not None]
                ag_s = f"{np.mean(ags)*100:.1f}%" if ags else "n/a"
                print(
                    f"  [ripple] Collect R{r} {mode}: {sum(s['frames'] for s in d_stats):,}f @ "
                    f"{sum(s['fps'] for s in d_stats):,.0f} fps | online_ex8={ag_s}",
                    flush=True,
                )

            rb = out_dir / "bundles" / f"distil_ripple_softkl_r{r}"
            tr = train_round(
                model,
                all_shards,
                val_by_mode,
                out_bundle=rb,
                run_name=f"distil-ripple-softkl-r{r}",
                round_idx=r,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr * (0.8**r),
                device=device,
            )
            rounds_log.append(tr)
            cur_bundle = rb
            print(
                f"  [ripple] Train R{r}: {tr['train_frames']:,}f ({tr['wall_s']}s) | "
                + " | ".join(
                    f"{m}:KL={v['kl']:.4f}(ex8={v['exact8_acc']:.3f})" for m, v in tr["val_by_mode"].items()
                ),
                flush=True,
            )

        seed_name = args.seed_name or f"distil_ripple_softkl_r{args.rounds}"
        final_seed_dir = Path(args.zoo_seeds_dir) / seed_name if args.zoo_seeds_dir else None
        if final_seed_dir is not None:
            save_checkpoint_bundle(
                final_seed_dir,
                model,
                step=args.rounds,
                iteration=args.rounds,
                run_name=seed_name.replace("_", "-"),
            )

        if not args.keep_shards:
            for p in work_dir.glob("*.pt"):
                try:
                    p.unlink()
                except OSError:
                    pass
        del val_by_mode
        gc.collect()

        # Calibration Evaluations at 120 Hz native cadence
        evals: dict[str, Any] = {}
        if not args.skip_eval:
            temps = (("greedy", 0.0),) if args.fixed_temp <= 0.0 else (("greedy", 0.0), ("t03", float(args.fixed_temp)))
            for temp_lbl, temp_val in temps:
                for ts in modes:
                    k = f"vs_ripple_{temp_lbl}_{ts}v{ts}"
                    ev = eval_ripple_matchup(
                        pool,
                        bundle=cur_bundle,
                        opp_spec="ripple",
                        team_size=ts,
                        temp=temp_val,
                        seed_pairs=args.eval_pairs,
                        regulation_seconds=args.regulation_seconds,
                        base_seed=600000 + ts * 1000,
                        ripple_mode=args.ripple_mode,
                        student_tick_skip=args.student_tick_skip,
                        student_action_delay=args.student_action_delay,
                    )
                    evals[k] = ev
                    print(
                        f"  [ripple] {k:30s}: wr={ev['winrate']*100:5.1f}% ± {ev['se']*100:4.1f}% "
                        f"(pts={ev['points']:4.1f}/{ev['games']}, goals={ev['goals_for']}-{ev['goals_against']}, "
                        f"ko={ev['ko_for']}-{ev['ko_against']}, open={ev['open_for']}-{ev['open_against']})",
                        flush=True,
                    )
                if 1 in modes and (REPO_ROOT / "third_party_bots" / "redd").is_dir():
                    for start_lbl, snap_b in (("ko", None), ("openplay", open_play_1v1)):
                        if start_lbl == "openplay" and snap_b is None:
                            continue
                        k = f"vs_london_{start_lbl}_{temp_lbl}_1v1"
                        ev = eval_ripple_matchup(
                            pool,
                            bundle=cur_bundle,
                            opp_spec="london",
                            team_size=1,
                            temp=temp_val,
                            seed_pairs=args.eval_pairs,
                            regulation_seconds=args.regulation_seconds,
                            base_seed=650000 + (1000 if start_lbl == "openplay" else 0),
                            open_play_snapshot_bank=snap_b,
                            student_tick_skip=args.student_tick_skip,
                            student_action_delay=args.student_action_delay,
                        )
                        evals[k] = ev
                        print(
                            f"  [ripple] {k:30s}: wr={ev['winrate']*100:5.1f}% ± {ev['se']*100:4.1f}% "
                            f"(pts={ev['points']:4.1f}/{ev['games']}, goals={ev['goals_for']}-{ev['goals_against']})",
                            flush=True,
                        )
                if 1 in modes and args.eval_anchors:
                    for anc_i, anc in enumerate(("element", "nexto", "necto")):
                        k = f"vs_{anc}_{temp_lbl}_1v1"
                        ev = eval_ripple_matchup(
                            pool,
                            bundle=cur_bundle,
                            opp_spec=anc,
                            team_size=1,
                            temp=temp_val,
                            seed_pairs=args.eval_pairs,
                            regulation_seconds=args.regulation_seconds,
                            base_seed=680000 + anc_i * 1000,
                            student_tick_skip=args.student_tick_skip,
                            student_action_delay=args.student_action_delay,
                        )
                        evals[k] = ev
                        print(
                            f"  [ripple] {k:30s}: wr={ev['winrate']*100:5.1f}% ± {ev['se']*100:4.1f}% "
                            f"(pts={ev['points']:4.1f}/{ev['games']}, goals={ev['goals_for']}-{ev['goals_against']})",
                            flush=True,
                        )
                if 1 in modes and args.ref_bundle and Path(args.ref_bundle).is_dir():
                    k = f"vs_ref_{temp_lbl}_1v1"
                    ev = eval_ripple_matchup(
                        pool,
                        bundle=cur_bundle,
                        opp_spec=args.ref_bundle,
                        team_size=1,
                        temp=temp_val,
                        seed_pairs=args.eval_pairs,
                        regulation_seconds=args.regulation_seconds,
                        base_seed=700000,
                        student_tick_skip=args.student_tick_skip,
                        student_action_delay=args.student_action_delay,
                    )
                    evals[k] = ev
                    print(
                        f"  [ripple] {k:30s}: wr={ev['winrate']*100:5.1f}% ± {ev['se']*100:4.1f}% "
                        f"(pts={ev['points']:4.1f}/{ev['games']}, goals={ev['goals_for']}-{ev['goals_against']})",
                        flush=True,
                    )
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    res = {
        "teacher": "ripple_v1_1",
        "config": vars(args),
        "modes": modes,
        "snapshot_banks": snaps,
        "final_bundle": str(cur_bundle),
        "zoo_seed_bundle": str(final_seed_dir) if final_seed_dir is not None else None,
        "wall_seconds": round(time.perf_counter() - t0, 1),
        "rounds": rounds_log,
        "evals": evals,
    }
    summary_path = out_dir / "softkl_ripple_summary.json"
    summary_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nRIPPLE SOFT-KL DAGGER COMPLETE -> {summary_path} (wall={res['wall_seconds']}s)", flush=True)
    return res


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Time-Aligned Shifted-Queue Soft-KL DAgger for Ripple v1.1")
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--work-dir", type=str, default="/tmp/softkl_ripple_shards")
    ap.add_argument("--zoo-seeds-dir", type=str, default="/workspace/runs/zoo_seeds")
    ap.add_argument("--subgames-dir", type=str, default="/workspace/data/kaggle_replays")
    ap.add_argument(
        "--tactical-1v1-bank", type=str, default="/workspace/data/kaggle_replays_v2/subgames_tactical_1v1.bin"
    )
    ap.add_argument("--ref-bundle", type=str, default="/workspace/runs/zoo_seeds/gen2_750m")
    ap.add_argument("--modes", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--ripple-mode", type=str, default="kl", choices=["kl", "inverse-kl", "deterministic", "stochastic"])
    ap.add_argument("--target-mode", type=str, default="kl_mix", choices=["kl_mix", "cfg", "rl"])
    ap.add_argument("--cfg-alpha", type=float, default=1.0)
    ap.add_argument("--log-ratio-clip", type=float, default=4.0)
    ap.add_argument("--kl-argmax-weight", type=float, default=0.5)
    ap.add_argument("--queue-blend", type=str, default="slot3", choices=["slot1", "slot2", "slot3", "slot34"])
    ap.add_argument("--student-tick-skip", type=int, default=8, help="Student decision cadence in 120Hz ticks (8=15Hz, 4=30Hz)")
    ap.add_argument("--student-action-delay", type=int, default=7, help="Student action delay in 120Hz ticks (7 for 15Hz, 3 for 30Hz)")
    ap.add_argument("--seed-name", type=str, default="", help="Optional custom bundle name inside --zoo-seeds-dir")
    ap.add_argument("--eval-anchors", action="store_true", help="Also evaluate 1v1 against Element, Nexto, and Necto")
    ap.add_argument("--sample-stride", type=int, default=2, help="30Hz step stride (2 = 15Hz, 1 = 30Hz)")
    ap.add_argument("--kickoff-weight", type=float, default=0.25)
    ap.add_argument("--subgame-seconds", type=float, default=15.0)
    ap.add_argument("--r0-frames-per-mode", type=int, default=400_000)
    ap.add_argument("--dagger-frames-per-mode", type=int, default=250_000)
    ap.add_argument("--val-frames-per-mode", type=int, default=30_000)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--n-layers", type=int, default=3)
    ap.add_argument("--ffn-dim", type=int, default=768)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--arenas-per-worker", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--stoch-frac", type=float, default=0.25)
    ap.add_argument("--fixed-temp", type=float, default=0.3)
    ap.add_argument("--eval-pairs", type=int, default=8)
    ap.add_argument("--regulation-seconds", type=float, default=180.0)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--keep-shards", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="Tiny fast end-to-end local CPU verification run")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.dry_run:
        args.r0_frames_per_mode = 240
        args.dagger_frames_per_mode = 160
        args.val_frames_per_mode = 120
        args.rounds = 1
        args.workers = 1
        args.arenas_per_worker = 2
        args.epochs = 2
        args.batch_size = 128
        args.eval_pairs = 1
        args.regulation_seconds = 5.0
        args.fixed_temp = 0.0
        args.zoo_seeds_dir = ""
        args.ref_bundle = ""
        args.device = "cpu"
    run_ripple_distillation(args)


if __name__ == "__main__":
    main()
