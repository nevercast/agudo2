"""Export real EntityTx-v2 forward-pass traces and causal weights to compact JSON for 3D WebGL viz.

Usage:
    python interp/viz_3d/export_trace.py
    python -m interp.viz_3d.export_trace --out interp/viz_3d/sample_trace.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.eval.bots import ACTION_TABLE_90  # noqa: E402
from rl.models.entity_tx import (  # noqa: E402
    DYNAMIC_TYPE_IDS,
    NUM_DYNAMIC_TOKENS,
    PAD_FEATURE_DIM,
    ActorCriticEntityTx,
    compute_x_mirror_mask,
)
from rl.zoo.bundle import load_checkpoint_bundle  # noqa: E402
from sim_core import (  # noqa: E402
    build_snapshot_from_state,
    make_sim_group,
)

ENTITY_SLOT_NAMES: tuple[str, ...] = (
    "Ego",
    "Ball",
    "Tm0",
    "Tm1",
    "Opp0",
    "Opp1",
    "Opp2",
    "Context",
)

CAR_FEATURE_NAMES: tuple[str, ...] = (
    "pos.x",
    "pos.y",
    "pos.z",
    "loc_vel/rel.x",
    "loc_vel/rel.y",
    "loc_vel/rel.z",
    "vel.x",
    "vel.y",
    "vel.z",
    "fwd.x",
    "fwd.y",
    "fwd.z",
    "up.x",
    "up.y",
    "up.z",
    "ang.x",
    "ang.y",
    "ang.z",
    "boost",
    "on_ground",
    "has_flip_jump",
    "is_demoed",
    "demo_timer",
    "supersonic",
    "has_jumped",
    "is_flipping",
)

BALL_FEATURE_NAMES: tuple[str, ...] = (
    "pos.x",
    "pos.y",
    "pos.z",
    "loc_pos.x",
    "loc_pos.y",
    "loc_pos.z",
    "vel.x",
    "vel.y",
    "vel.z",
    "loc_vel.x",
    "loc_vel.y",
    "loc_vel.z",
    "ang.x",
    "ang.y",
    "ang.z",
    "to_opp.x",
    "to_opp.y",
    "to_opp.z",
    "loc_dir.x",
    "loc_dir.y",
    "loc_dir.z",
    "speed",
    "dist",
    "is_ball",
    "pad24",
    "pad25",
)

CONTEXT_FEATURE_NAMES: tuple[str, ...] = (
    "to_opp_goal.x",
    "to_opp_goal.y",
    "to_opp_goal.z",
    "to_own_goal.x",
    "to_own_goal.y",
    "to_own_goal.z",
    "tm_count",
    "opp_count",
    "has_jumped",
    "has_dbl_jump",
    "has_flipped",
    "is_jumping",
    "is_flipping",
    "is_auto_flip",
    "jump_time",
    "flip_time",
    "air_time",
    "handbrake",
    "last_throttle",
    "last_steer",
    "last_pitch",
    "last_yaw",
    "last_roll",
    "last_boost",
    "last_jump",
    "last_hb",
)

DEFAULT_CHECKPOINTS: tuple[tuple[str, str], ...] = (
    ("soup_19b_20b_50", "interp/outputs/candidates/soup_19b_20b_50"),
    ("gen5_19b", "runs/tier2_ablations/checkpoints/gen5_19b"),
)

QUANT_SCALE = 250.0
WEIGHT_QUANT_SCALE = 500.0


def format_action90_label(idx: int) -> str:
    """Return a concise, human-readable Rocket League control label for DefaultAction90V2."""
    row = ACTION_TABLE_90[int(idx)]
    thr, steer, pitch, yaw, roll, jump, boost, hb = [float(v) for v in row]

    is_aerial = (pitch != 0.0) or (roll != 0.0) or (jump != 0.0)
    parts: list[str] = []
    if not is_aerial:
        if thr > 0.5:
            parts.append("Fwd")
        elif thr < -0.5:
            parts.append("Rev")
        else:
            parts.append("Coast")

        if steer < -0.5:
            parts.append("L")
        elif steer > 0.5:
            parts.append("R")

        if boost > 0.5:
            parts.append("+Boost")
        if hb > 0.5:
            parts.append("+Drift")
    else:
        if jump > 0.5:
            parts.append("Jump")
        if pitch > 0.5:
            parts.append("Pitch+")
        elif pitch < -0.5:
            parts.append("Pitch-")
        if yaw < -0.5:
            parts.append("YawL")
        elif yaw > 0.5:
            parts.append("YawR")
        if roll < -0.5:
            parts.append("RollL")
        elif roll > 0.5:
            parts.append("RollR")
        if boost > 0.5:
            parts.append("+Boost")
        if hb > 0.5 and jump < 0.5:
            parts.append("+AR")
    return "".join(parts) if parts else f"Act{idx}"


def _quantize_1d(arr: np.ndarray | torch.Tensor, scale: float = QUANT_SCALE) -> list[int]:
    if isinstance(arr, torch.Tensor):
        arr = arr.detach().cpu().float().numpy()
    q = np.rint(np.asarray(arr, dtype=np.float32).reshape(-1) * float(scale)).astype(np.int64)
    return q.tolist()


def _quantize_nested(arr: np.ndarray | torch.Tensor, scale: float = QUANT_SCALE) -> Any:
    if isinstance(arr, torch.Tensor):
        arr = arr.detach().cpu().float().numpy()
    q = np.rint(np.asarray(arr, dtype=np.float32) * float(scale)).astype(np.int64)
    return q.tolist()


def _topk_2d(mat: torch.Tensor, k: int = 16, axis: int = 1) -> tuple[list[list[int]], list[list[int]]]:
    """Return `(top_indices, top_weights_q)` sorted by descending `|weight|` along `axis`."""
    w = mat.detach().cpu().float()
    if axis == 0:
        w = w.t()
    n_rows, n_cols = w.shape
    kk = min(int(k), n_cols)
    top_idx = torch.topk(w.abs(), k=kk, dim=1, largest=True, sorted=True).indices
    top_val = torch.gather(w, 1, top_idx)
    top_q = torch.round(top_val * WEIGHT_QUANT_SCALE).to(torch.int64)
    return top_idx.tolist(), top_q.tolist()


def _extract_pitch_scene(
    entities_raw: torch.Tensor,
    entity_mask: torch.Tensor,
    *,
    x_mirrored: bool,
) -> dict[str, Any]:
    """Extract canonical ego-frame field coordinates from raw EntityObs `[42, 26]`."""
    ent = entities_raw.detach().cpu().float().numpy()
    mask = entity_mask.detach().cpu().numpy()

    entities_out: list[dict[str, Any]] = []
    for slot in range(NUM_DYNAMIC_TOKENS):
        valid = bool(mask[slot] > 0)
        row = ent[slot]
        item: dict[str, Any] = {
            "slot": slot,
            "name": ENTITY_SLOT_NAMES[slot],
            "valid": valid,
            "type_id": int(DYNAMIC_TYPE_IDS[slot]),
        }
        if slot == 7:
            item["pos"] = [0.0, 0.0, 0.0]
            item["vel"] = [0.0, 0.0, 0.0]
            item["boost"] = 0.0
        elif slot == 1:
            item["pos"] = [
                round(float(row[0] * 4096.0), 1),
                round(float(row[1] * 5120.0), 1),
                round(float(row[2] * 2044.0), 1),
            ]
            item["vel"] = [
                round(float(row[6] * 2300.0), 1),
                round(float(row[7] * 2300.0), 1),
                round(float(row[8] * 2300.0), 1),
            ]
            item["boost"] = 0.0
        else:
            item["pos"] = [
                round(float(row[0] * 4096.0), 1),
                round(float(row[1] * 5120.0), 1),
                round(float(row[2] * 2044.0), 1),
            ] if valid else [0.0, 0.0, 0.0]
            item["vel"] = [
                round(float(row[6] * 2300.0), 1),
                round(float(row[7] * 2300.0), 1),
                round(float(row[8] * 2300.0), 1),
            ] if valid else [0.0, 0.0, 0.0]
            item["fwd"] = [
                round(float(row[9]), 3),
                round(float(row[10]), 3),
                round(float(row[11]), 3),
            ] if valid else [0.0, 1.0, 0.0]
            item["boost"] = round(float(row[18] * 100.0), 1) if valid else 0.0
            item["on_ground"] = bool(row[19] > 0.5) if valid else True
            item["is_demoed"] = bool(row[21] > 0.5) if valid else False
        entities_out.append(item)

    pads_out: list[dict[str, Any]] = []
    for k in range(34):
        prow = ent[8 + k]
        pads_out.append(
            {
                "idx": k,
                "pos": [
                    round(float(prow[0] * 4096.0), 1),
                    round(float(prow[1] * 5120.0), 1),
                    round(float(prow[2] * 2044.0), 1),
                ],
                "is_big": bool(prow[6] > 0.5),
                "is_active": bool(prow[7] > 0.5),
                "cooldown": round(float(prow[8] * 10.0), 2),
            }
        )

    return {
        "x_mirrored": bool(x_mirrored),
        "entities": entities_out,
        "pads": pads_out,
    }


@torch.inference_mode()
def trace_single_frame(
    model: ActorCriticEntityTx,
    entities: torch.Tensor,
    entity_mask: torch.Tensor,
    action_mask: torch.Tensor,
    *,
    frame_id: str,
    label: str,
    description: str,
    mode: str,
    include_extras: bool = True,
) -> dict[str, Any]:
    """Run exact instrumented forward pass on a single `(42, 26)` observation."""
    model.eval()
    ent_b = entities.unsqueeze(0).float()
    em_b = entity_mask.unsqueeze(0).to(torch.uint8)
    am_b = action_mask.unsqueeze(0).to(torch.uint8)

    trunk = model.actor_trunk
    if ent_b.shape[-1] > trunk.cfg.entity_dim:
        ent_b = ent_b[..., : trunk.cfg.entity_dim]

    dyn_entities = ent_b[:, :NUM_DYNAMIC_TOKENS, :]
    dyn_valid = em_b[:, :NUM_DYNAMIC_TOKENS].bool()
    pad_dim = trunk.pad_cross_attn.pad_kv.in_features
    pad_x = ent_b[:, NUM_DYNAMIC_TOKENS:, :pad_dim]

    flip_mask: torch.Tensor | None = None
    x_mirrored = False
    if trunk.equivariant_x_mirror:
        flip_mask = compute_x_mirror_mask(dyn_entities)
        x_mirrored = bool(flip_mask[0].item())
        if x_mirrored:
            dyn_entities = dyn_entities * trunk._dyn_mirror_sign.to(dtype=dyn_entities.dtype)
            pad_x = pad_x * trunk._pad_mirror_sign.to(dtype=pad_x.dtype)

    # 1) in_proj + type_emb
    x_in = trunk.in_proj(dyn_entities) + trunk.type_emb(trunk.dyn_type_ids).to(dyn_entities.dtype).unsqueeze(0)
    x_in = x_in * dyn_valid.unsqueeze(-1).to(x_in.dtype)

    # 2) pad_cross_attn with explicit 4 x 8 x 34 weights
    pca = trunk.pad_cross_attn
    q_p = pca.q_proj(pca.norm_q(x_in)).view(1, NUM_DYNAMIC_TOKENS, pca.n_heads, pca.head_dim).transpose(1, 2)
    kv_p = pca.pad_kv(pad_x).view(1, 34, 2, pca.n_heads, pca.head_dim)
    k_p, v_p = kv_p.unbind(dim=2)
    k_p = k_p.transpose(1, 2)
    v_p = v_p.transpose(1, 2)
    pad_scores = (q_p @ k_p.transpose(-2, -1)) / math.sqrt(float(pca.head_dim))
    pad_attn = F.softmax(pad_scores, dim=-1)  # [1, 4, 8, 34]
    pad_attn_out = (pad_attn @ v_p).transpose(1, 2).contiguous().view(1, NUM_DYNAMIC_TOKENS, pca.d_model)
    x = (x_in + pca.out_proj(pad_attn_out)) * dyn_valid.unsqueeze(-1).to(x_in.dtype)
    x_pad = x.clone()

    # 3) 3x EntityTxBlock
    blocks_data: list[dict[str, Any]] = []
    valid_attn_mask = dyn_valid[:, None, None, :]  # [1, 1, 1, 8]
    for blk in trunk.blocks:
        h1 = blk.norm1(x)
        qkv = blk.qkv(h1).view(1, NUM_DYNAMIC_TOKENS, 3, blk.n_heads, blk.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(float(blk.head_dim))
        scores = scores.masked_fill(~valid_attn_mask, -1e4)
        self_attn = F.softmax(scores, dim=-1)  # [1, 4, 8, 8]
        attn_out = (self_attn @ v).transpose(1, 2).contiguous().view(1, NUM_DYNAMIC_TOKENS, blk.d_model)
        x_mid = x + blk.proj(attn_out)

        h2 = blk.norm2(x_mid)
        ffn_act = blk.act(blk.fc1(h2))  # [1, 8, 768]
        x = x_mid + blk.fc2(ffn_act)

        blk_entry: dict[str, Any] = {
            "self_attn_q": _quantize_1d(self_attn[0]),     # 4 * 8 * 8 = 256
            "ffn_act_q": _quantize_1d(ffn_act[0]),         # 8 * 768 = 6144
            "resid_q": _quantize_1d(x[0]),                 # 8 * 256 = 2048
        }
        if include_extras:
            blk_entry["h2_q"] = _quantize_1d(h2[0])        # 8 * 256 = 2048
        blocks_data.append(blk_entry)

    # 4) final_norm + pool_proj
    x_final = trunk.final_norm(x)
    valid_f = dyn_valid.unsqueeze(-1).to(x_final.dtype)
    denom = valid_f.sum(dim=1).clamp_min(1.0)
    mean_pool = (x_final * valid_f).sum(dim=1) / denom
    pooled_in = torch.cat([x_final[:, 0], x_final[:, 1], x_final[:, 7], mean_pool], dim=-1)  # [1, 1024]
    pool_out = trunk.pool_norm(trunk.pool_act(trunk.pool_proj(pooled_in)))  # [1, 256]

    # 5) actor_head (exact parity check against model.actor_logits)
    logits_canon = model.actor_head(pool_out, am_b if not x_mirrored else am_b.index_select(-1, model._action_mirror_perm))
    if x_mirrored:
        logits_world = logits_canon.index_select(-1, model._action_mirror_perm)
    else:
        logits_world = logits_canon

    ref_logits = model.actor_logits(ent_b, em_b, am_b)
    max_diff = float((logits_world - ref_logits).abs().max().item())
    if max_diff > 1e-4:
        raise AssertionError(f"Traced logits drifted from model.actor_logits by {max_diff:.6f}")

    probs = F.softmax(logits_world.float(), dim=-1)[0]
    v_sparse, v_shape = model.critic_values(ent_b, em_b)

    top_probs, top_idxs = torch.topk(probs, k=5)
    top_actions = [
        {
            "idx": int(a_i),
            "label": format_action90_label(int(a_i)),
            "prob": round(float(p_i), 4),
            "logit": round(float(logits_world[0, int(a_i)].item()), 3),
        }
        for a_i, p_i in zip(top_idxs.tolist(), top_probs.tolist(), strict=True)
    ]

    frame_out: dict[str, Any] = {
        "id": frame_id,
        "label": label,
        "description": description,
        "mode": mode,
        "x_mirrored": x_mirrored,
        "in_proj_q": _quantize_1d(x_in[0]),                       # 8 * 256 = 2048
        "pad_attn_q": _quantize_1d(pad_attn[0]),                   # 4 * 8 * 34 = 1088
        "pad_out_q": _quantize_1d(x_pad[0]),                      # 8 * 256 = 2048
        "blocks": blocks_data,
        "pool_in_q": _quantize_1d(pooled_in[0]),                   # 1024
        "pool_out_q": _quantize_1d(pool_out[0]),                   # 256
        "actor_logits_q": _quantize_1d(logits_world[0].clamp(-30.0, 30.0)),
        "actor_probs_q": _quantize_1d(probs),
        "top_actions": top_actions,
        "critic": {
            "v_sparse": round(float(v_sparse[0].item()), 4),
            "v_shape": round(float(v_shape[0].item()), 4),
        },
        "trace_parity_err": round(max_diff, 7),
    }
    if include_extras:
        frame_out["valid_mask"] = [bool(v) for v in dyn_valid[0].tolist()]
        frame_out["action_mask"] = [bool(v) for v in am_b[0].bool().tolist()]
        frame_out["pitch"] = _extract_pitch_scene(ent_b[0], em_b[0], x_mirrored=x_mirrored)
        frame_out["dyn_features_q"] = _quantize_1d(dyn_entities[0])
    return frame_out


def extract_static_causal_graph(
    model: ActorCriticEntityTx,
    *,
    topk: int = 16,
    geva_topk: int = 6,
) -> dict[str, Any]:
    """Extract compact Top-K static weight edges and Geva action biases for interactive ray tracing."""
    trunk = model.actor_trunk
    w_head = model.actor_head.logits.weight.detach().cpu().float()  # [90, 256]
    w_pool = trunk.pool_proj.weight.detach().cpu().float()          # [256, 1024]
    w_final = trunk.final_norm.weight.detach().cpu().float()        # [256]
    w_pnorm = trunk.pool_norm.weight.detach().cpu().float()         # [256]

    # Effective linearized Ego + Mean(1/6) pooling path for Geva action bias estimation
    w_pool_ego = w_pool[:, :256] + (1.0 / 6.0) * w_pool[:, 768:1024]
    ego_to_logits = w_head @ (w_pnorm.unsqueeze(1) * w_pool_ego) * w_final.unsqueeze(0)  # [90, 256]

    in_up_i, in_up_w = _topk_2d(trunk.in_proj.weight, k=topk, axis=1)
    pad_up_i, pad_up_w = _topk_2d(trunk.pad_cross_attn.out_proj.weight, k=topk, axis=1)
    pool_up_i, pool_up_w = _topk_2d(w_pool, k=topk, axis=1)
    head_up_i, head_up_w = _topk_2d(w_head, k=topk, axis=1)

    blocks_graph: list[dict[str, Any]] = []
    for blk in trunk.blocks:
        fc1_up_i, fc1_up_w = _topk_2d(blk.fc1.weight, k=topk, axis=1)        # [768, K] from 256
        fc2_dn_i, fc2_dn_w = _topk_2d(blk.fc2.weight, k=topk, axis=0)        # [768, K] into 256
        geva_mat = (ego_to_logits @ blk.fc2.weight.detach().cpu().float()).t()  # [768, 90]
        geva_i, geva_w = _topk_2d(geva_mat, k=geva_topk, axis=1)
        blocks_graph.append(
            {
                "fc1_up_i": fc1_up_i,
                "fc1_up_w": fc1_up_w,
                "fc2_dn_i": fc2_dn_i,
                "fc2_dn_w": fc2_dn_w,
                "geva_i": geva_i,
                "geva_w": geva_w,
            }
        )

    return {
        "topk": int(topk),
        "geva_topk": int(geva_topk),
        "quant_scale": WEIGHT_QUANT_SCALE,
        "in_proj_up_i": in_up_i,
        "in_proj_up_w": in_up_w,
        "pad_out_up_i": pad_up_i,
        "pad_out_up_w": pad_up_w,
        "blocks": blocks_graph,
        "pool_up_i": pool_up_i,
        "pool_up_w": pool_up_w,
        "head_up_i": head_up_i,
        "head_up_w": head_up_w,
    }


def _step_snapshot_for_obs(
    snap: Any,
    team_size: int,
    ego_idx: int = 0,
    steps: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Restore a RocketSim snapshot into a tiny CPU SimGroup to get exact entities + action_mask."""
    grp, buf = make_sim_group(
        num_arenas=1,
        team_size=team_size,
        base_seed=777,
        num_threads=1,
        tick_skip=8,
        action_delay=7,
        no_touch_seconds=12.0,
        max_episode_seconds=120.0,
        collision_meshes_dir=REPO_ROOT / "assets",
        pin_memory=False,
        use_direct_controls=True,
    )
    try:
        grp.restore_snapshots([snap])
        for _ in range(max(0, int(steps))):
            grp.step_first_half_async()
            grp.sync()
            buf.controls.zero_()
            buf.controls[:, 0] = 1.0  # throttle forward slightly so car states are live
            grp.step_second_half_async()
            grp.sync()
        return (
            buf.entities[ego_idx].clone(),
            buf.entity_mask[ego_idx].clone(),
            buf.action_mask[ego_idx].clone(),
        )
    finally:
        del grp


@torch.inference_mode()
def collect_representative_frames(
    model_blue: ActorCriticEntityTx,
    model_orange: ActorCriticEntityTx | None = None,
    *,
    seed: int = 2026,
) -> list[dict[str, Any]]:
    """Capture 4 diverse tactical RocketSim snapshots (kickoff, midfield, shadow, aerial)."""
    orange_mdl = model_orange or model_blue
    action_table = torch.from_numpy(ACTION_TABLE_90.copy())

    collected: dict[str, dict[str, Any]] = {}

    # 1) Kickoff (3v3, step 4 ticks so cars are actively accelerating into kickoff)
    grp_ko, buf_ko = make_sim_group(
        num_arenas=1,
        team_size=3,
        base_seed=seed,
        num_threads=1,
        tick_skip=8,
        action_delay=7,
        collision_meshes_dir=REPO_ROOT / "assets",
        pin_memory=False,
        use_direct_controls=True,
    )
    try:
        grp_ko.reset_all()
        for _ in range(4):
            grp_ko.step_first_half_async()
            logits = model_blue.actor_logits(buf_ko.entities, buf_ko.entity_mask, buf_ko.action_mask)
            acts = logits.argmax(dim=-1)
            grp_ko.sync()
            buf_ko.controls.copy_(action_table[acts])
            grp_ko.step_second_half_async()
            grp_ko.sync()
        collected["kickoff"] = {
            "id": "kickoff",
            "label": "3v3 Kickoff",
            "description": "3v3 kickoff diagonal rush with all 8 entity tracks & 34 boost pads active.",
            "mode": "3v3",
            "entities": buf_ko.entities[0].clone(),
            "entity_mask": buf_ko.entity_mask[0].clone(),
            "action_mask": buf_ko.action_mask[0].clone(),
        }
    finally:
        del grp_ko

    # 2) Roll out 3v3 & 2v2 matches to harvest organic midfield_challenge, shadow_defense, high_aerial
    for team_size, mode_tag, rollout_seed in ((3, "3v3", seed + 11), (2, "2v2", seed + 29)):
        num_arenas = 8
        p_per_arena = 2 * team_size
        grp, buf = make_sim_group(
            num_arenas=num_arenas,
            team_size=team_size,
            base_seed=rollout_seed,
            num_threads=2,
            tick_skip=8,
            action_delay=7,
            no_touch_seconds=12.0,
            max_episode_seconds=120.0,
            collision_meshes_dir=REPO_ROOT / "assets",
            pin_memory=False,
            use_direct_controls=True,
        )
        try:
            grp.reset_all()
            gen = torch.Generator(device="cpu").manual_seed(rollout_seed)
            blue_mask = torch.zeros(num_arenas * p_per_arena, dtype=torch.bool)
            for a in range(num_arenas):
                blue_mask[a * p_per_arena : a * p_per_arena + team_size] = True

            for step_idx in range(140):
                if step_idx >= 12 and step_idx % 4 == 0:
                    for idx in range(num_arenas * p_per_arena):
                        ent = buf.entities[idx]
                        em = buf.entity_mask[idx]
                        am = buf.action_mask[idx]
                        if ent[0, 21] > 0.5:  # skip demoed ego
                            continue
                        ego_x, ego_y, ego_z = float(ent[0, 0] * 4096.0), float(ent[0, 1] * 5120.0), float(ent[0, 2] * 2044.0)
                        ball_x, ball_y, ball_z = float(ent[1, 0] * 4096.0), float(ent[1, 1] * 5120.0), float(ent[1, 2] * 2044.0)
                        ball_vy = float(ent[1, 7] * 2300.0)
                        ball_dist = math.hypot(ball_x - ego_x, ball_y - ego_y)
                        opp_x, opp_y = float(ent[4, 0] * 4096.0), float(ent[4, 1] * 5120.0)
                        opp_dist = math.hypot(ball_x - opp_x, ball_y - opp_y)

                        if (
                            "midfield_challenge" not in collected
                            and mode_tag == "3v3"
                            and abs(ball_y) < 1600.0
                            and ball_z < 350.0
                            and ball_dist < 1400.0
                            and opp_dist < 1600.0
                        ):
                            collected["midfield_challenge"] = {
                                "id": "midfield_challenge",
                                "label": "3v3 Midfield 50/50",
                                "description": "3v3 live midfield 50/50 contest with all 8 entity rails active.",
                                "mode": "3v3",
                                "entities": ent.clone(),
                                "entity_mask": em.clone(),
                                "action_mask": am.clone(),
                            }

                        if (
                            "shadow_defense" not in collected
                            and ball_vy < -350.0
                            and -3600.0 < ball_y < 500.0
                            and ego_y < ball_y + 400.0
                            and ego_y > -4600.0
                            and opp_dist < 1900.0
                        ):
                            collected["shadow_defense"] = {
                                "id": "shadow_defense",
                                "label": f"{mode_tag} Shadow Defense",
                                "description": "Opponent driving ball toward own net; ego shadowing on defensive half.",
                                "mode": mode_tag,
                                "entities": ent.clone(),
                                "entity_mask": em.clone(),
                                "action_mask": am.clone(),
                            }

                        if (
                            "high_aerial" not in collected
                            and ball_z > 520.0
                            and ego_z > 160.0
                            and ent[0, 19] < 0.5
                            and ball_dist < 2200.0
                        ):
                            collected["high_aerial"] = {
                                "id": "high_aerial",
                                "label": f"{mode_tag} High Aerial",
                                "description": "Airborne ego boosting/adjusting pitch toward high aerial ball.",
                                "mode": mode_tag,
                                "entities": ent.clone(),
                                "entity_mask": em.clone(),
                                "action_mask": am.clone(),
                            }

                if len(collected) >= 4:
                    break

                grp.step_first_half_async()
                ctrls = torch.empty((num_arenas * p_per_arena, 8), dtype=torch.float32)
                for side_mask, mdl in ((blue_mask, model_blue), (~blue_mask, orange_mdl)):
                    logits = mdl.actor_logits(buf.entities[side_mask], buf.entity_mask[side_mask], buf.action_mask[side_mask])
                    probs = torch.softmax(logits.float() / 0.35, dim=-1)
                    acts = torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1)
                    ctrls[side_mask] = action_table[acts]
                grp.sync()
                buf.controls.copy_(ctrls)
                grp.step_second_half_async()
                grp.sync()
        finally:
            del grp
        if len(collected) >= 4:
            break

    # Deterministic RocketSim snapshot fallbacks if a rare tactical state wasn't hit in 140 steps
    if "midfield_challenge" not in collected:
        snap = build_snapshot_from_state(
            num_blue=3,
            num_orange=3,
            tick_count=48,
            ball_pos=(280.0, 140.0, 165.0),
            ball_vel=(-180.0, 420.0, 90.0),
            cars=[
                {"team": 0, "pos": (460.0, -720.0, 17.0), "vel": (-120.0, 1450.0, 0.0), "yaw": 1.68, "boost": 52.0, "is_on_ground": True},
                {"team": 0, "pos": (-1650.0, -1400.0, 17.0), "vel": (300.0, 900.0, 0.0), "yaw": 1.2, "boost": 78.0, "is_on_ground": True},
                {"team": 0, "pos": (120.0, -2950.0, 17.0), "vel": (50.0, 650.0, 0.0), "yaw": 1.55, "boost": 88.0, "is_on_ground": True},
                {"team": 1, "pos": (220.0, 940.0, 17.0), "vel": (40.0, -1380.0, 0.0), "yaw": -1.52, "boost": 48.0, "is_on_ground": True},
                {"team": 1, "pos": (-1300.0, 1650.0, 17.0), "vel": (240.0, -700.0, 0.0), "yaw": -1.8, "boost": 70.0, "is_on_ground": True},
                {"team": 1, "pos": (450.0, 3200.0, 17.0), "vel": (-90.0, -500.0, 0.0), "yaw": -1.6, "boost": 92.0, "is_on_ground": True},
            ],
        )
        ent, em, am = _step_snapshot_for_obs(snap, team_size=3, ego_idx=0, steps=1)
        collected["midfield_challenge"] = {
            "id": "midfield_challenge",
            "label": "3v3 Midfield 50/50",
            "description": "3v3 midfield 50/50 contest with all 8 entity tracks active.",
            "mode": "3v3",
            "entities": ent,
            "entity_mask": em,
            "action_mask": am,
        }

    if "shadow_defense" not in collected:
        snap = build_snapshot_from_state(
            num_blue=2,
            num_orange=2,
            tick_count=96,
            ball_pos=(1150.0, -950.0, 140.0),
            ball_vel=(-320.0, -1350.0, 40.0),
            cars=[
                {"team": 0, "pos": (420.0, -2450.0, 17.0), "vel": (-180.0, -1420.0, 0.0), "yaw": -1.7, "boost": 34.0, "is_on_ground": True},
                {"team": 0, "pos": (-1800.0, -3300.0, 17.0), "vel": (550.0, -500.0, 0.0), "yaw": -0.75, "boost": 80.0, "is_on_ground": True},
                {"team": 1, "pos": (1320.0, -320.0, 17.0), "vel": (-260.0, -1580.0, 0.0), "yaw": -1.72, "boost": 62.0, "is_on_ground": True},
                {"team": 1, "pos": (-900.0, 950.0, 17.0), "vel": (120.0, -1100.0, 0.0), "yaw": -1.45, "boost": 75.0, "is_on_ground": True},
            ],
        )
        ent, em, am = _step_snapshot_for_obs(snap, team_size=2, ego_idx=0, steps=1)
        collected["shadow_defense"] = {
            "id": "shadow_defense",
            "label": "2v2 Shadow Defense",
            "description": "Opponent attacking own net; ego shadowing on back-post lane.",
            "mode": "2v2",
            "entities": ent,
            "entity_mask": em,
            "action_mask": am,
        }

    if "high_aerial" not in collected:
        snap = build_snapshot_from_state(
            num_blue=2,
            num_orange=2,
            tick_count=120,
            ball_pos=(520.0, 1850.0, 960.0),
            ball_vel=(140.0, 480.0, 180.0),
            cars=[
                {"team": 0, "pos": (380.0, 980.0, 540.0), "vel": (160.0, 980.0, 460.0), "yaw": 1.42, "pitch": 0.58, "roll": -0.25, "boost": 58.0, "is_on_ground": False},
                {"team": 0, "pos": (-1450.0, -750.0, 17.0), "vel": (220.0, 820.0, 0.0), "yaw": 1.3, "boost": 90.0, "is_on_ground": True},
                {"team": 1, "pos": (760.0, 3150.0, 340.0), "vel": (-140.0, -820.0, 320.0), "yaw": -1.78, "pitch": 0.42, "boost": 44.0, "is_on_ground": False},
                {"team": 1, "pos": (-500.0, 4200.0, 17.0), "vel": (80.0, -450.0, 0.0), "yaw": -1.5, "boost": 95.0, "is_on_ground": True},
            ],
        )
        ent, em, am = _step_snapshot_for_obs(snap, team_size=2, ego_idx=0, steps=1)
        collected["high_aerial"] = {
            "id": "high_aerial",
            "label": "2v2 High Aerial",
            "description": "Airborne ego boosting toward high aerial ball above midfield.",
            "mode": "2v2",
            "entities": ent,
            "entity_mask": em,
            "action_mask": am,
        }

    ordered_keys = ("kickoff", "midfield_challenge", "shadow_defense", "high_aerial")
    return [collected[k] for k in ordered_keys]


def build_trace_payload(
    checkpoint_specs: Sequence[tuple[str, str | Path]] = DEFAULT_CHECKPOINTS,
    *,
    seed: int = 2026,
    topk: int = 16,
) -> dict[str, Any]:
    """Build complete multi-checkpoint, multi-frame JSON payload for `interp/viz_3d`."""
    loaded: list[tuple[str, ActorCriticEntityTx, Any]] = []
    for name, rel_or_abs in checkpoint_specs:
        p = Path(rel_or_abs)
        if not p.is_absolute():
            p = (REPO_ROOT / p).resolve()
        if not (p / "weights.pt").is_file():
            continue
        mdl, meta, _ = load_checkpoint_bundle(p, device="cpu", load_train_state=False)
        mdl.eval()
        loaded.append((name, mdl, meta))

    if not loaded:
        raise FileNotFoundError(f"No valid checkpoints found in {checkpoint_specs}")

    primary_name, primary_mdl, primary_meta = loaded[0]
    secondary_mdl = loaded[1][1] if len(loaded) > 1 else None

    raw_frames = collect_representative_frames(primary_mdl, secondary_mdl, seed=seed)

    action_labels = [format_action90_label(i) for i in range(90)]
    action_mirror_perm = primary_mdl._action_mirror_perm.detach().cpu().tolist()

    checkpoints_out: dict[str, Any] = {}
    for ckpt_idx, (ckpt_name, mdl, meta) in enumerate(loaded):
        frames_out: list[dict[str, Any]] = []
        for rf in raw_frames:
            frames_out.append(
                trace_single_frame(
                    mdl,
                    rf["entities"],
                    rf["entity_mask"],
                    rf["action_mask"],
                    frame_id=rf["id"],
                    label=rf["label"],
                    description=rf["description"],
                    mode=rf["mode"],
                    include_extras=(ckpt_idx == 0),
                )
            )
        checkpoints_out[ckpt_name] = {
            "name": ckpt_name,
            "run_name": str(meta.run_name),
            "step": int(meta.step),
            "policy_hash": str(meta.policy_hash)[:12],
            "causal_graph": extract_static_causal_graph(mdl, topk=topk, geva_topk=6) if ckpt_idx == 0 else None,
            "frames": frames_out,
        }

    # Drop null causal_graph keys cleanly so secondary checkpoints stay tiny
    for ckpt_data in checkpoints_out.values():
        if ckpt_data["causal_graph"] is None:
            del ckpt_data["causal_graph"]

    cfg = primary_mdl.cfg
    payload: dict[str, Any] = {
        "schema_version": 1,
        "arch": {
            "name": "ActorCriticEntityTx-v2",
            "d_model": int(cfg.d_model),
            "n_heads": int(cfg.n_heads),
            "n_layers": int(cfg.n_layers),
            "ffn_dim": int(cfg.ffn_dim),
            "activation": str(cfg.activation),
            "entity_count": int(cfg.entity_count),
            "entity_dim": int(cfg.entity_dim),
            "num_dynamic_tokens": NUM_DYNAMIC_TOKENS,
            "num_pads": 34,
            "pad_feature_dim": PAD_FEATURE_DIM,
            "num_actions": int(cfg.num_actions),
            "equivariant_x_mirror": bool(cfg.equivariant_x_mirror),
            "actor_params": int(primary_mdl.parameter_counts()["actor"]),
            "total_params": int(primary_mdl.parameter_counts()["total"]),
            "slot_names": list(ENTITY_SLOT_NAMES),
            "dynamic_type_ids": list(DYNAMIC_TYPE_IDS),
            "pool_slots": ["Ego", "Ball", "Context", "Mean"],
            "action_labels": action_labels,
            "action_mirror_perm": action_mirror_perm,
            "car_feature_names": list(CAR_FEATURE_NAMES),
            "ball_feature_names": list(BALL_FEATURE_NAMES),
            "context_feature_names": list(CONTEXT_FEATURE_NAMES),
        },
        "default_checkpoint": primary_name,
        "checkpoint_order": [name for name, _, _ in loaded],
        "quant_scale": QUANT_SCALE,
        "checkpoints": checkpoints_out,
    }
    return payload


def export_trace_json(
    output_path: str | Path = Path("interp/viz_3d/sample_trace.json"),
    checkpoint_specs: Sequence[tuple[str, str | Path]] = DEFAULT_CHECKPOINTS,
    *,
    seed: int = 2026,
    topk: int = 16,
) -> Path:
    """Generate and write compact JSON trace file."""
    out = Path(output_path)
    if not out.is_absolute():
        out = (REPO_ROOT / out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = build_trace_payload(checkpoint_specs, seed=seed, topk=topk)
    raw = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    out.write_text(raw, encoding="utf-8")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Export EntityTx-v2 3D WebGL trace JSON on local CPU.")
    ap.add_argument(
        "--out",
        type=str,
        default="interp/viz_3d/sample_trace.json",
        help="Destination JSON path (default: interp/viz_3d/sample_trace.json)",
    )
    ap.add_argument("--seed", type=int, default=2026, help="Deterministic rollout seed")
    ap.add_argument("--topk", type=int, default=16, help="Top-K upstream/downstream causal links")
    args = ap.parse_args(argv)

    out_path = export_trace_json(args.out, seed=args.seed, topk=args.topk)
    size_kb = out_path.stat().st_size / 1024.0
    print(f"Exported EntityTx-v2 trace -> {out_path} ({size_kb:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
