"""Counterfactual ExIt Wayfinder: gradient compass, candidate alignment, and block-soup steering.

Computes the steepest-descent parameter direction `g = -grad_theta KL(pi_ExIt || pi_0)` over
a bank of critic-surprise blunder states, partitions it across the 10 functional `EntityTx` actor
blocks (`interp.merge_search.blocks`), scores candidate checkpoints by both per-block gradient
alignment and exact post-blunder `Delta_KL`, and optimizes bounded per-block linear-soup weights
via differentiable `torch.func.functional_call` with trust-region anchor regularization.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call

from interp.checkpoints import extract_shared_keys, load_parameter_matrix
from interp.merge_search.blocks import (
    BlockPartition,
    _bundle_record_from_dir,
    partition_actor_keys,
)
from interp.merge_search.recipes import apply_actor_vector_to_model
from rl.distill.losses import (
    discrete90_forward_kl_per_sample,
    factored8_forward_kl_per_sample,
)
from rl.distill.teachers import M_90_TO_29
from rl.models import (
    ActorCriticEntityTx,
    compute_x_mirror_mask,
    factored_active_axis_mask,
)
from rl.models.heads import NEG_INF_MASK_VALUE

ACTOR_PREFIXES: tuple[str, ...] = ("actor_trunk.", "actor_head.")


def _assert_no_ripple_refs(*items: str) -> None:
    for item in items:
        if "ripple" in str(item).lower():
            raise ValueError(f"Held-out Ripple reference strictly forbidden in wayfinder: {item!r}")


def actor_key_slices_from_model(
    model: ActorCriticEntityTx,
    *,
    prefixes: Sequence[str] = ACTOR_PREFIXES,
    preset: str = "10block",
) -> tuple[tuple[tuple[str, slice, tuple[int, ...]], ...], BlockPartition]:
    """Extract sorted actor `(key, slice, shape)` metadata and validated `BlockPartition`."""
    sd = model.state_dict()
    keys = sorted(
        k for k in sd.keys() if not prefixes or any(k.startswith(p) for p in prefixes)
    )
    key_slices: list[tuple[str, slice, tuple[int, ...]]] = []
    offset = 0
    for key in keys:
        t = sd[key]
        end = offset + int(t.numel())
        key_slices.append((key, slice(offset, end), tuple(t.shape)))
        offset = end
    partition = partition_actor_keys(key_slices, preset=preset)
    return tuple(key_slices), partition


def flatten_actor_vector(
    model: ActorCriticEntityTx,
    key_slices: Sequence[tuple[str, slice, tuple[int, ...]]],
) -> np.ndarray:
    """Flatten `model` actor parameters matching `key_slices` into a float64 `[D]` vector."""
    if not key_slices:
        return np.zeros((0,), dtype=np.float64)
    sd = model.state_dict()
    total_dim = max(slc.stop for _, slc, _ in key_slices)
    out = np.empty((total_dim,), dtype=np.float64)
    for key, slc, _ in key_slices:
        out[slc] = sd[key].detach().cpu().numpy().astype(np.float64, copy=False).reshape(-1)
    return out


def load_candidate_vectors(
    base_bundle: str | Path,
    candidate_bundles: Sequence[str | Path | tuple[str, str | Path]],
    *,
    partition_preset: str = "10block",
) -> tuple[
    np.ndarray,
    dict[str, np.ndarray],
    tuple[tuple[str, slice, tuple[int, ...]], ...],
    BlockPartition,
]:
    """Load `base` and `candidates` actor vectors on their exact shared parameter intersection."""
    base_p = Path(base_bundle)
    _assert_no_ripple_refs(str(base_p))

    labeled_cands: list[tuple[str, Path]] = []
    seen_labels: set[str] = set()
    for item in candidate_bundles:
        if isinstance(item, tuple):
            lbl, raw_p = str(item[0]), Path(item[1])
        else:
            raw_p = Path(item)
            lbl = raw_p.name
        _assert_no_ripple_refs(lbl, str(raw_p))
        base_lbl = lbl
        suffix = 2
        while lbl in seen_labels or lbl == "base":
            lbl = f"{base_lbl}_{suffix}"
            suffix += 1
        seen_labels.add(lbl)
        labeled_cands.append((lbl, raw_p))

    base_rec = _bundle_record_from_dir("base", base_p)
    cand_recs = [_bundle_record_from_dir(lbl, p) for lbl, p in labeled_cands]
    all_recs = [base_rec, *cand_recs]

    shared_keys, _ = extract_shared_keys(all_recs, prefixes=ACTOR_PREFIXES)
    param_mat, key_slices = load_parameter_matrix(
        all_recs, shared_keys, dtype=np.dtype(np.float64)
    )
    partition = partition_actor_keys(key_slices, preset=partition_preset)

    base_vec = param_mat[0].copy()
    cand_vecs = {rec.name: param_mat[i + 1].copy() for i, rec in enumerate(cand_recs)}
    return base_vec, cand_vecs, tuple(key_slices), partition


def _masked_probs_from_logits(
    logits: torch.Tensor,
    entities: torch.Tensor,
    action_mask: torch.Tensor,
    *,
    is_factored: bool,
) -> torch.Tensor:
    """Compute FP32 legal-masked probabilities `[B, A]` (90 or 29) from actor logits."""
    z = logits.float()
    if not is_factored:
        legal = action_mask.bool() & (z > -1e8)
        any_leg = legal.any(dim=-1, keepdim=True)
        legal = torch.where(any_leg, legal, torch.ones_like(legal))
        lp = F.log_softmax(z.masked_fill(~legal, NEG_INF_MASK_VALUE), dim=-1)
        p = torch.where(legal, lp.exp(), torch.zeros_like(lp))
        return p / p.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    # Factored8 [B, 29] per-head probabilities
    from rl.models.heads import FACTORED_OFFSETS

    parts = []
    for k in range(8):
        s, e = FACTORED_OFFSETS[k], FACTORED_OFFSETS[k + 1]
        zk = z[:, s:e]
        legal_k = zk > -1e8
        any_leg = legal_k.any(dim=-1, keepdim=True)
        legal_k = torch.where(any_leg, legal_k, torch.ones_like(legal_k))
        lpk = F.log_softmax(zk.masked_fill(~legal_k, NEG_INF_MASK_VALUE), dim=-1)
        pk = torch.where(legal_k, lpk.exp(), torch.zeros_like(lpk))
        pk = pk / pk.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        parts.append(pk)
    del entities
    return torch.cat(parts, dim=-1)


def _forward_kl_per_sample(
    logits: torch.Tensor,
    target_probs: torch.Tensor,
    entities: torch.Tensor,
    action_mask: torch.Tensor,
    *,
    is_factored: bool,
) -> torch.Tensor:
    """Compute exact masked FP32 `KL(target_probs || softmax(logits))` per state `[B]`."""
    if not is_factored:
        return discrete90_forward_kl_per_sample(logits, target_probs, action_mask)
    if target_probs.shape[-1] == 90:
        tgt29 = target_probs.float() @ M_90_TO_29.to(
            device=target_probs.device, dtype=torch.float32
        )
    else:
        tgt29 = target_probs.float()
    act8 = factored_active_axis_mask(entities, action_mask)
    return factored8_forward_kl_per_sample(logits, tgt29, act8)


def _action_match_mask(
    logits: torch.Tensor,
    target_probs: torch.Tensor,
    action_mask: torch.Tensor,
    *,
    is_factored: bool,
) -> torch.Tensor:
    """Return `[B]` bool mask where greedy actor action matches greedy `target_probs`."""
    z = logits.float()
    if not is_factored:
        legal = action_mask.bool() & (z > -1e8)
        any_leg = legal.any(dim=-1, keepdim=True)
        legal = torch.where(any_leg, legal, torch.ones_like(legal))
        pred = z.masked_fill(~legal, NEG_INF_MASK_VALUE).argmax(dim=-1)
        tgt_masked = torch.where(legal, target_probs.float(), torch.full_like(z, -1.0))
        return pred == tgt_masked.argmax(dim=-1)

    from rl.models.heads import FACTORED_OFFSETS

    tgt = (
        target_probs.float() @ M_90_TO_29.to(device=target_probs.device, dtype=torch.float32)
        if target_probs.shape[-1] == 90
        else target_probs.float()
    )
    agree = torch.ones((z.shape[0],), dtype=torch.bool, device=z.device)
    for k in range(8):
        s, e = FACTORED_OFFSETS[k], FACTORED_OFFSETS[k + 1]
        agree = agree & (z[:, s:e].argmax(dim=-1) == tgt[:, s:e].argmax(dim=-1))
    return agree


def _resolve_model_device(
    model: ActorCriticEntityTx, device: str | torch.device | None
) -> torch.device:
    if device is not None:
        return torch.device(device)
    for p in model.parameters():
        return p.device
    return torch.device("cpu")


def _normalize_sample_weights(
    sample_weights: torch.Tensor | None, n_states: int
) -> torch.Tensor:
    if sample_weights is None:
        return torch.full((n_states,), 1.0 / float(max(1, n_states)), dtype=torch.float32)
    w = sample_weights.detach().cpu().float().reshape(-1)
    if w.numel() != n_states:
        raise ValueError(f"Expected {n_states} sample_weights, got {w.numel()}")
    w = w.clamp_min(0.0)
    w_sum = float(w.sum().item())
    if w_sum <= 1e-12:
        return torch.full((n_states,), 1.0 / float(max(1, n_states)), dtype=torch.float32)
    return w / w_sum


@dataclass
class WayfinderGradResult:
    """Block-partitioned ExIt steepest-descent gradient `g = -grad_theta KL(pi_ExIt || pi_0)`."""

    grad_flat: np.ndarray                 # [D] float64
    kl_base_mean: float
    kl_base_per_state: np.ndarray         # [N] float64
    block_grad_norms: dict[str, float]
    total_grad_norm: float
    action_match_rate: float
    num_states: int
    partition: BlockPartition
    key_slices: tuple[tuple[str, slice, tuple[int, ...]], ...]


def compute_block_wayfinder_grad(
    model: ActorCriticEntityTx,
    entities: torch.Tensor,
    entity_mask: torch.Tensor,
    action_mask: torch.Tensor,
    pi_exit: torch.Tensor,
    *,
    key_slices: Sequence[tuple[str, slice, tuple[int, ...]]] | None = None,
    partition: BlockPartition | None = None,
    partition_preset: str = "10block",
    sample_weights: torch.Tensor | None = None,
    batch_size: int = 64,
    device: str | torch.device | None = None,
) -> WayfinderGradResult:
    """Compute `g = -grad_theta KL(pi_ExIt || pi_0)` in FP32, partitioned by actor blocks."""
    n_states = int(entities.shape[0])
    if n_states == 0:
        raise ValueError("compute_block_wayfinder_grad requires at least 1 state")
    if (
        entity_mask.shape[0] != n_states
        or action_mask.shape[0] != n_states
        or pi_exit.shape[0] != n_states
    ):
        raise ValueError("Mismatched batch sizes across entities, masks, and pi_exit")

    dev = _resolve_model_device(model, device)
    was_training = bool(model.training)
    model.to(device=dev, dtype=torch.float32)
    model.eval()

    if key_slices is None:
        ks_tuple, part = actor_key_slices_from_model(model, preset=partition_preset)
    else:
        ks_tuple = tuple(key_slices)
        part = (
            partition
            if partition is not None
            else partition_actor_keys(ks_tuple, preset=partition_preset)
        )

    actor_keys = [k for k, _, _ in ks_tuple]
    actor_key_set = set(actor_keys)
    named_params = dict(model.named_parameters())
    missing = [k for k in actor_keys if k not in named_params]
    if missing:
        raise KeyError(f"Model missing actor keys from key_slices: {missing[:5]}")

    prev_req_grad = {k: p.requires_grad for k, p in named_params.items()}
    is_factored = bool(getattr(model, "is_factored", False))
    weights_cpu = _normalize_sample_weights(sample_weights, n_states)
    bs = max(1, int(batch_size))

    kl_per_state = np.zeros((n_states,), dtype=np.float64)
    matches = 0

    try:
        for k, p in named_params.items():
            p.requires_grad_(k in actor_key_set)
        model.zero_grad(set_to_none=True)

        for s in range(0, n_states, bs):
            e = min(s + bs, n_states)
            eb = entities[s:e].to(device=dev, dtype=torch.float32)
            mb = entity_mask[s:e].to(device=dev)
            ab = action_mask[s:e].to(device=dev)
            pb = pi_exit[s:e].to(device=dev, dtype=torch.float32)
            wb = weights_cpu[s:e].to(device=dev, dtype=torch.float32)

            logits = model.actor_logits(eb, mb, ab).float()
            kl_vec = _forward_kl_per_sample(
                logits, pb, eb, ab, is_factored=is_factored
            )
            if not bool(torch.isfinite(kl_vec).all()):
                raise FloatingPointError("Non-finite KL encountered in compute_block_wayfinder_grad")
            loss = (kl_vec * wb).sum()
            loss.backward()

            kl_per_state[s:e] = kl_vec.detach().cpu().numpy().astype(np.float64)
            with torch.no_grad():
                matches += int(
                    _action_match_mask(logits, pb, ab, is_factored=is_factored)
                    .sum()
                    .item()
                )

        grad_flat = np.zeros((part.total_dim,), dtype=np.float64)
        for key, slc, _ in ks_tuple:
            g_t = named_params[key].grad
            if g_t is not None:
                g_np = g_t.detach().cpu().numpy().astype(np.float64, copy=False).reshape(-1)
                if not np.all(np.isfinite(g_np)):
                    raise FloatingPointError(f"Non-finite gradient in parameter {key}")
                grad_flat[slc] = -g_np
    finally:
        model.zero_grad(set_to_none=True)
        for k, p in named_params.items():
            p.requires_grad_(prev_req_grad[k])
        if was_training:
            model.train()

    w_np = weights_cpu.numpy().astype(np.float64)
    kl_mean = float(np.sum(kl_per_state * w_np))
    block_norms = {
        blk.name: float(np.linalg.norm(grad_flat[blk.indices]))
        for blk in part.blocks
    }
    return WayfinderGradResult(
        grad_flat=grad_flat,
        kl_base_mean=kl_mean,
        kl_base_per_state=kl_per_state,
        block_grad_norms=block_norms,
        total_grad_norm=float(np.linalg.norm(grad_flat)),
        action_match_rate=float(matches) / float(n_states),
        num_states=n_states,
        partition=part,
        key_slices=ks_tuple,
    )


@dataclass
class CandidateAlignmentScore:
    """Blockwise gradient alignment + functional post-blunder KL for one candidate."""

    name: str
    delta_l2: float
    total_dot: float
    total_cosine: float
    block_dot: dict[str, float]
    block_cosine: dict[str, float]
    block_delta_l2: dict[str, float]
    kl_exit: float
    delta_kl: float
    kl_baseline: float | None = None
    action_match_rate: float = 0.0


@torch.no_grad()
def _eval_model_kl_and_match(
    model: ActorCriticEntityTx,
    entities: torch.Tensor,
    entity_mask: torch.Tensor,
    action_mask: torch.Tensor,
    target_probs: torch.Tensor,
    *,
    sample_weights: torch.Tensor | None = None,
    batch_size: int = 64,
    device: torch.device,
) -> tuple[float, float]:
    n_states = int(entities.shape[0])
    w_cpu = _normalize_sample_weights(sample_weights, n_states).numpy().astype(np.float64)
    is_factored = bool(getattr(model, "is_factored", False))
    bs = max(1, int(batch_size))

    kl_arr = np.zeros((n_states,), dtype=np.float64)
    matches = 0
    for s in range(0, n_states, bs):
        e = min(s + bs, n_states)
        eb = entities[s:e].to(device=device, dtype=torch.float32)
        mb = entity_mask[s:e].to(device=device)
        ab = action_mask[s:e].to(device=device)
        pb = target_probs[s:e].to(device=device, dtype=torch.float32)
        logits = model.actor_logits(eb, mb, ab).float()
        kl_vec = _forward_kl_per_sample(logits, pb, eb, ab, is_factored=is_factored)
        kl_arr[s:e] = kl_vec.cpu().numpy().astype(np.float64)
        matches += int(
            _action_match_mask(logits, pb, ab, is_factored=is_factored).sum().item()
        )
    return float(np.sum(kl_arr * w_cpu)), float(matches) / float(n_states)


@torch.no_grad()
def _compute_reference_probs(
    model: ActorCriticEntityTx,
    entities: torch.Tensor,
    entity_mask: torch.Tensor,
    action_mask: torch.Tensor,
    *,
    batch_size: int = 64,
    device: torch.device,
) -> torch.Tensor:
    n_states = int(entities.shape[0])
    is_factored = bool(getattr(model, "is_factored", False))
    bs = max(1, int(batch_size))
    chunks: list[torch.Tensor] = []
    for s in range(0, n_states, bs):
        e = min(s + bs, n_states)
        eb = entities[s:e].to(device=device, dtype=torch.float32)
        mb = entity_mask[s:e].to(device=device)
        ab = action_mask[s:e].to(device=device)
        logits = model.actor_logits(eb, mb, ab).float()
        probs = _masked_probs_from_logits(logits, eb, ab, is_factored=is_factored)
        chunks.append(probs.cpu())
    return torch.cat(chunks, dim=0)


def _safe_cosine(dot_val: float, norm_a: float, norm_b: float) -> float:
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return 0.0
    return float(np.clip(dot_val / (norm_a * norm_b), -1.0, 1.0))


@torch.no_grad()
def score_candidate_alignment(
    base_model: ActorCriticEntityTx,
    base_vector: np.ndarray,
    candidates: Mapping[str, np.ndarray] | Sequence[tuple[str, np.ndarray]],
    wayfinder: WayfinderGradResult,
    entities: torch.Tensor,
    entity_mask: torch.Tensor,
    action_mask: torch.Tensor,
    pi_exit: torch.Tensor,
    *,
    baseline_entities: torch.Tensor | None = None,
    baseline_entity_mask: torch.Tensor | None = None,
    baseline_action_mask: torch.Tensor | None = None,
    sample_weights: torch.Tensor | None = None,
    batch_size: int = 64,
    device: str | torch.device | None = None,
) -> list[CandidateAlignmentScore]:
    """Score each candidate on per-block ExIt gradient alignment and exact post-blunder Delta_KL."""
    dev = _resolve_model_device(base_model, device)
    was_training = bool(base_model.training)
    base_model.to(device=dev, dtype=torch.float32)
    base_model.eval()

    cand_items = list(candidates.items()) if isinstance(candidates, Mapping) else list(candidates)
    orig_sd = {k: v.clone() for k, v in base_model.state_dict().items()}
    apply_actor_vector_to_model(
        base_model, base_vector, wayfinder.key_slices, base_state_dict=orig_sd
    )

    has_baseline = (
        baseline_entities is not None
        and baseline_entity_mask is not None
        and baseline_action_mask is not None
    )
    pi_base_anchor: torch.Tensor | None = None
    if has_baseline:
        assert baseline_entities is not None
        assert baseline_entity_mask is not None
        assert baseline_action_mask is not None
        pi_base_anchor = _compute_reference_probs(
            base_model,
            baseline_entities,
            baseline_entity_mask,
            baseline_action_mask,
            batch_size=batch_size,
            device=dev,
        )

    g = wayfinder.grad_flat
    g_norm = wayfinder.total_grad_norm
    part = wayfinder.partition
    results: list[CandidateAlignmentScore] = []

    try:
        for name, cand_vec in cand_items:
            delta = np.asarray(cand_vec, dtype=np.float64) - np.asarray(
                base_vector, dtype=np.float64
            )
            delta_l2 = float(np.linalg.norm(delta))
            total_dot = float(np.dot(delta, g))
            total_cos = _safe_cosine(total_dot, delta_l2, g_norm)

            b_dot: dict[str, float] = {}
            b_cos: dict[str, float] = {}
            b_l2: dict[str, float] = {}
            for blk in part.blocks:
                d_b = delta[blk.indices]
                g_b = g[blk.indices]
                n_db = float(np.linalg.norm(d_b))
                n_gb = wayfinder.block_grad_norms[blk.name]
                dot_b = float(np.dot(d_b, g_b))
                b_dot[blk.name] = dot_b
                b_cos[blk.name] = _safe_cosine(dot_b, n_db, n_gb)
                b_l2[blk.name] = n_db

            apply_actor_vector_to_model(
                base_model, cand_vec, wayfinder.key_slices, base_state_dict=orig_sd
            )
            kl_exit, match_rate = _eval_model_kl_and_match(
                base_model,
                entities,
                entity_mask,
                action_mask,
                pi_exit,
                sample_weights=sample_weights,
                batch_size=batch_size,
                device=dev,
            )
            kl_base: float | None = None
            if has_baseline and pi_base_anchor is not None:
                assert baseline_entities is not None
                assert baseline_entity_mask is not None
                assert baseline_action_mask is not None
                kl_base, _ = _eval_model_kl_and_match(
                    base_model,
                    baseline_entities,
                    baseline_entity_mask,
                    baseline_action_mask,
                    pi_base_anchor,
                    batch_size=batch_size,
                    device=dev,
                )

            results.append(
                CandidateAlignmentScore(
                    name=str(name),
                    delta_l2=delta_l2,
                    total_dot=total_dot,
                    total_cosine=total_cos,
                    block_dot=b_dot,
                    block_cosine=b_cos,
                    block_delta_l2=b_l2,
                    kl_exit=kl_exit,
                    delta_kl=float(wayfinder.kl_base_mean - kl_exit),
                    kl_baseline=kl_base,
                    action_match_rate=match_rate,
                )
            )
    finally:
        base_model.load_state_dict(orig_sd, strict=True)
        if was_training:
            base_model.train()

    return results


@dataclass
class WayfinderSoupResult:
    """Optimized per-block linear-soup steering result and single-block swap rankings."""

    base_name: str
    task_names: tuple[str, ...]
    block_names: tuple[str, ...]
    block_weights: np.ndarray            # [B, M] float64
    soup_vector: np.ndarray              # [D] float64
    kl_exit_before: float
    kl_exit_after: float
    delta_kl_exit: float
    kl_baseline_after: float
    delta_l2: float
    action_match_before: float
    action_match_after: float
    objective_before: float
    objective_after: float
    history: list[dict[str, float]] = field(default_factory=list)
    top_block_swaps: list[dict[str, Any]] = field(default_factory=list)


def _functional_actor_logits(
    model: ActorCriticEntityTx,
    actor_params: dict[str, torch.Tensor],
    trunk_buffers: dict[str, torch.Tensor],
    head_buffers: dict[str, torch.Tensor],
    entities: torch.Tensor,
    entity_mask: torch.Tensor,
    action_mask: torch.Tensor,
) -> torch.Tensor:
    trunk_p = {
        k[len("actor_trunk.") :]: v
        for k, v in actor_params.items()
        if k.startswith("actor_trunk.")
    }
    head_p = {
        k[len("actor_head.") :]: v
        for k, v in actor_params.items()
        if k.startswith("actor_head.")
    }
    trunk_state = {**trunk_buffers, **trunk_p}
    head_state = {**head_buffers, **head_p}

    features = functional_call(model.actor_trunk, trunk_state, (entities, entity_mask))
    if model.is_factored:
        logits = functional_call(model.actor_head, head_state, (features, entities, action_mask))
    else:
        logits = functional_call(model.actor_head, head_state, (features, action_mask))
    if model.equivariant_x_mirror:
        flip = compute_x_mirror_mask(entities)
        logits = torch.where(
            flip.unsqueeze(-1),
            logits.index_select(-1, model._action_mirror_perm),
            logits,
        )
    return logits


def _key_to_block_index(
    key_slices: Sequence[tuple[str, slice, tuple[int, ...]]],
    partition: BlockPartition,
) -> dict[str, int]:
    key_to_b: dict[str, int] = {}
    for b_idx, blk in enumerate(partition.blocks):
        for key in blk.keys:
            key_to_b[key] = b_idx
    if len(key_to_b) != len(key_slices):
        missing = [k for k, _, _ in key_slices if k not in key_to_b]
        raise ValueError(f"Unmapped actor keys in block partition: {missing}")
    return key_to_b


def steer_block_soup(
    base_model: ActorCriticEntityTx,
    base_vector: np.ndarray,
    candidates: Mapping[str, np.ndarray] | Sequence[tuple[str, np.ndarray]],
    wayfinder: WayfinderGradResult,
    entities: torch.Tensor,
    entity_mask: torch.Tensor,
    action_mask: torch.Tensor,
    pi_exit: torch.Tensor,
    *,
    base_name: str = "base",
    baseline_entities: torch.Tensor | None = None,
    baseline_entity_mask: torch.Tensor | None = None,
    baseline_action_mask: torch.Tensor | None = None,
    sample_weights: torch.Tensor | None = None,
    kl_anchor_weight: float = 0.25,
    l2_weight: float = 1e-3,
    weight_bounds: tuple[float, float] = (-0.50, 1.50),
    steps: int = 60,
    lr: float = 0.08,
    batch_size: int = 64,
    top_k_swaps: int = 8,
    device: str | torch.device | None = None,
) -> WayfinderSoupResult:
    """Optimize bounded per-block linear-soup weights `(w_{b,m})` via exact differentiable KL."""
    cand_items = list(candidates.items()) if isinstance(candidates, Mapping) else list(candidates)
    if not cand_items:
        raise ValueError("steer_block_soup requires at least one candidate vector")

    w_lo, w_hi = float(weight_bounds[0]), float(weight_bounds[1])
    if w_lo > 0.0 or w_hi < 0.0 or w_lo >= w_hi:
        raise ValueError(f"weight_bounds must bracket 0.0 with lo < hi, got {weight_bounds}")

    dev = _resolve_model_device(base_model, device)
    was_training = bool(base_model.training)
    base_model.to(device=dev, dtype=torch.float32)
    base_model.eval()

    orig_sd = {k: v.clone() for k, v in base_model.state_dict().items()}
    apply_actor_vector_to_model(
        base_model, base_vector, wayfinder.key_slices, base_state_dict=orig_sd
    )

    task_names = tuple(nm for nm, _ in cand_items)
    part = wayfinder.partition
    ks_tuple = wayfinder.key_slices
    n_blocks = part.num_blocks
    n_tasks = len(cand_items)

    base_vec_f64 = np.asarray(base_vector, dtype=np.float64)
    task_mat_f64 = np.stack(
        [np.asarray(vec, dtype=np.float64) - base_vec_f64 for _, vec in cand_items],
        axis=0,
    )  # [M, D]

    has_baseline = (
        baseline_entities is not None
        and baseline_entity_mask is not None
        and baseline_action_mask is not None
    )
    anc_ent = baseline_entities if has_baseline else entities
    anc_em = baseline_entity_mask if has_baseline else entity_mask
    anc_am = baseline_action_mask if has_baseline else action_mask
    assert anc_ent is not None and anc_em is not None and anc_am is not None

    is_factored = bool(getattr(base_model, "is_factored", False))
    n_states = int(entities.shape[0])
    n_anc = int(anc_ent.shape[0])
    weights_cpu = _normalize_sample_weights(sample_weights, n_states)
    anc_weights_cpu = _normalize_sample_weights(None, n_anc)
    bs = max(1, int(batch_size))

    key_to_b = _key_to_block_index(ks_tuple, part)
    base_key_tensors: dict[str, torch.Tensor] = {}
    task_key_tensors: dict[str, torch.Tensor] = {}
    for key, slc, shape in ks_tuple:
        b_arr = base_vec_f64[slc].reshape(shape)
        base_key_tensors[key] = torch.from_numpy(b_arr).to(device=dev, dtype=torch.float32)
        t_arr = task_mat_f64[:, slc].reshape(n_tasks, -1)
        task_key_tensors[key] = torch.from_numpy(t_arr).to(device=dev, dtype=torch.float32)

    trunk_buffers = {k: v.detach().to(device=dev) for k, v in base_model.actor_trunk.named_buffers()}
    head_buffers = {k: v.detach().to(device=dev) for k, v in base_model.actor_head.named_buffers()}

    pi_anc_target = _compute_reference_probs(
        base_model, anc_ent, anc_em, anc_am, batch_size=bs, device=dev
    )
    kl_exit_before = float(wayfinder.kl_base_mean)
    match_before = float(wayfinder.action_match_rate)

    w_param = torch.zeros((n_blocks, n_tasks), dtype=torch.float32, device=dev, requires_grad=True)
    opt = torch.optim.Adam([w_param], lr=float(lr))
    n_steps = max(1, int(steps))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=n_steps, eta_min=float(lr) * 0.1
    )

    best_w = np.zeros((n_blocks, n_tasks), dtype=np.float64)
    best_obj = kl_exit_before
    history: list[dict[str, float]] = []

    def _build_soup_actor_params(w_t: torch.Tensor) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for key, _, shape in ks_tuple:
            b_idx = key_to_b[key]
            delta_k = (w_t[b_idx] @ task_key_tensors[key]).reshape(shape)
            out[key] = base_key_tensors[key] + delta_k
        return out

    def _eval_and_backward(do_backward: bool) -> tuple[float, float, float]:
        if do_backward:
            opt.zero_grad(set_to_none=True)
        kl_ex_val = 0.0
        kl_an_val = 0.0

        # Accumulate KL(pi_ExIt || pi_soup) over mini-batches
        for s in range(0, n_states, bs):
            e = min(s + bs, n_states)
            eb = entities[s:e].to(device=dev, dtype=torch.float32)
            mb = entity_mask[s:e].to(device=dev)
            ab = action_mask[s:e].to(device=dev)
            pb = pi_exit[s:e].to(device=dev, dtype=torch.float32)
            wb = weights_cpu[s:e].to(device=dev, dtype=torch.float32)

            actor_p = _build_soup_actor_params(w_param)
            logits = _functional_actor_logits(
                base_model, actor_p, trunk_buffers, head_buffers, eb, mb, ab
            )
            kl_vec = _forward_kl_per_sample(logits, pb, eb, ab, is_factored=is_factored)
            term = (kl_vec * wb).sum()
            kl_ex_val += float(term.item())
            if do_backward:
                term.backward()

        # Accumulate trust-region anchor KL(pi_0 || pi_soup)
        if float(kl_anchor_weight) > 0.0:
            for s in range(0, n_anc, bs):
                e = min(s + bs, n_anc)
                eb = anc_ent[s:e].to(device=dev, dtype=torch.float32)
                mb = anc_em[s:e].to(device=dev)
                ab = anc_am[s:e].to(device=dev)
                pb = pi_anc_target[s:e].to(device=dev, dtype=torch.float32)
                wb = anc_weights_cpu[s:e].to(device=dev, dtype=torch.float32)

                actor_p = _build_soup_actor_params(w_param)
                logits = _functional_actor_logits(
                    base_model, actor_p, trunk_buffers, head_buffers, eb, mb, ab
                )
                kl_vec = _forward_kl_per_sample(logits, pb, eb, ab, is_factored=is_factored)
                term = float(kl_anchor_weight) * (kl_vec * wb).sum()
                kl_an_val += float((kl_vec * wb).sum().item())
                if do_backward:
                    term.backward()

        reg_t = float(l2_weight) * (w_param ** 2).mean()
        if do_backward and float(l2_weight) > 0.0:
            reg_t.backward()
        obj_val = kl_ex_val + float(kl_anchor_weight) * kl_an_val + float(reg_t.item())
        return obj_val, kl_ex_val, kl_an_val

    try:
        for step_idx in range(n_steps):
            obj_v, kl_ex_v, kl_an_v = _eval_and_backward(do_backward=True)
            if np.isfinite(obj_v) and obj_v < best_obj:
                best_obj = obj_v
                best_w = w_param.detach().cpu().numpy().astype(np.float64).copy()
            history.append(
                {
                    "step": float(step_idx),
                    "objective": float(obj_v),
                    "kl_exit": float(kl_ex_v),
                    "kl_anchor": float(kl_an_v),
                }
            )
            opt.step()
            sched.step()
            with torch.no_grad():
                w_param.clamp_(w_lo, w_hi)

        # Evaluate final clamped iterate as well
        with torch.no_grad():
            obj_f, kl_ex_f, kl_an_f = _eval_and_backward(do_backward=False)
            if np.isfinite(obj_f) and obj_f < best_obj:
                best_obj = obj_f
                best_w = w_param.detach().cpu().numpy().astype(np.float64).copy()
            history.append(
                {
                    "step": float(n_steps),
                    "objective": float(obj_f),
                    "kl_exit": float(kl_ex_f),
                    "kl_anchor": float(kl_an_f),
                }
            )

        soup_vec = base_vec_f64.copy()
        for b_idx, blk in enumerate(part.blocks):
            idx = blk.indices
            soup_vec[idx] = base_vec_f64[idx] + best_w[b_idx] @ task_mat_f64[:, idx]

        apply_actor_vector_to_model(
            base_model, soup_vec, ks_tuple, base_state_dict=orig_sd
        )
        kl_exit_after, match_after = _eval_model_kl_and_match(
            base_model,
            entities,
            entity_mask,
            action_mask,
            pi_exit,
            sample_weights=sample_weights,
            batch_size=bs,
            device=dev,
        )
        kl_baseline_after, _ = _eval_model_kl_and_match(
            base_model,
            anc_ent,
            anc_em,
            anc_am,
            pi_anc_target,
            batch_size=bs,
            device=dev,
        )

        # Rank single-block swaps by first-order Wayfinder prediction <tau_{m,b}, g_b>,
        # then verify the top `top_k_swaps` exact KL reductions.
        swap_candidates: list[tuple[float, int, int]] = []
        g = wayfinder.grad_flat
        for b_idx, blk in enumerate(part.blocks):
            idx = blk.indices
            g_b = g[idx]
            for m_idx in range(n_tasks):
                pred_gain = float(np.dot(task_mat_f64[m_idx, idx], g_b))
                swap_candidates.append((pred_gain, b_idx, m_idx))
        swap_candidates.sort(key=lambda item: item[0], reverse=True)

        top_swaps: list[dict[str, Any]] = []
        for pred_gain, b_idx, m_idx in swap_candidates[: max(0, int(top_k_swaps))]:
            blk = part.blocks[b_idx]
            swap_vec = base_vec_f64.copy()
            swap_vec[blk.indices] = base_vec_f64[blk.indices] + task_mat_f64[m_idx, blk.indices]
            apply_actor_vector_to_model(
                base_model, swap_vec, ks_tuple, base_state_dict=orig_sd
            )
            kl_sw, match_sw = _eval_model_kl_and_match(
                base_model,
                entities,
                entity_mask,
                action_mask,
                pi_exit,
                sample_weights=sample_weights,
                batch_size=bs,
                device=dev,
            )
            kl_sw_anc, _ = _eval_model_kl_and_match(
                base_model,
                anc_ent,
                anc_em,
                anc_am,
                pi_anc_target,
                batch_size=bs,
                device=dev,
            )
            top_swaps.append(
                {
                    "block": blk.name,
                    "candidate": task_names[m_idx],
                    "linear_dot_pred": float(pred_gain),
                    "kl_exit": float(kl_sw),
                    "delta_kl_exit": float(kl_exit_before - kl_sw),
                    "kl_anchor": float(kl_sw_anc),
                    "action_match_rate": float(match_sw),
                }
            )
    finally:
        base_model.load_state_dict(orig_sd, strict=True)
        if was_training:
            base_model.train()

    delta_l2 = float(np.linalg.norm(soup_vec - base_vec_f64))
    return WayfinderSoupResult(
        base_name=str(base_name),
        task_names=task_names,
        block_names=part.block_names,
        block_weights=best_w,
        soup_vector=soup_vec,
        kl_exit_before=kl_exit_before,
        kl_exit_after=kl_exit_after,
        delta_kl_exit=float(kl_exit_before - kl_exit_after),
        kl_baseline_after=kl_baseline_after,
        delta_l2=delta_l2,
        action_match_before=match_before,
        action_match_after=match_after,
        objective_before=float(kl_exit_before),
        objective_after=float(best_obj),
        history=history,
        top_block_swaps=top_swaps,
    )


__all__ = [
    "ACTOR_PREFIXES",
    "CandidateAlignmentScore",
    "WayfinderGradResult",
    "WayfinderSoupResult",
    "actor_key_slices_from_model",
    "compute_block_wayfinder_grad",
    "flatten_actor_vector",
    "load_candidate_vectors",
    "score_candidate_alignment",
    "steer_block_soup",
]
