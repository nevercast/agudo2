from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch.nn.attention import SDPBackend, sdpa_kernel
except ImportError:  # pragma: no cover
    SDPBackend = None  # type: ignore[assignment]
    sdpa_kernel = None  # type: ignore[assignment]

from rl.config import ModelConfig
from rl.models.heads import (
    FactoredActionHead,
    HLGaussAuxValueHead,
    HLGaussTwoHeadCritic,
    MaskedCategoricalHead,
    SpatialPhysicsAuxHead,
    TwoHeadCritic,
    _logits29_to_padded8x5,
    _padded8x5_to_probs29,
)
from rl.models.micro_attn import micro_scaled_dot_product_attention

# Dynamic token slots [0..7] matching sim_core/src/obs_entity.hpp:
#   0: Ego, 1: Ball, 2..3: Teammates, 4..6: Opponents, 7: Context
# Boost pad token slots [8..41] carry 11 active physics features (dims 0..10).
NUM_DYNAMIC_TOKENS = 8
PAD_FEATURE_DIM = 11
DYNAMIC_TYPE_IDS: list[int] = [0, 1, 2, 2, 3, 3, 3, 4]

# Centerline tie-break band (50 uu / 4096 side-wall norm) for equivariant_x_mirror:
# prevents micro-jitter chatter when ego drives straight down x == 0.
X_MIRROR_CENTERLINE_NORM: float = 50.0 / 4096.0

# Exact factored8 (3,5,5,5,5,2,2,2 = 29) logit permutation under X-reflection (steer, yaw, roll negated).
FACTORED8_X_MIRROR_PERM: tuple[int, ...] = (
    0, 1, 2,                # throttle (-1, 0, +1) -> unchanged
    7, 6, 5, 4, 3,          # steer (-1, -0.5, 0, +0.5, +1) -> reversed
    8, 9, 10, 11, 12,       # pitch -> unchanged
    17, 16, 15, 14, 13,     # yaw -> reversed
    22, 21, 20, 19, 18,     # roll -> reversed
    23, 24,                 # jump -> unchanged
    25, 26,                 # boost -> unchanged
    27, 28,                 # handbrake -> unchanged
)


def build_dyn_x_mirror_sign(entity_dim: int = 26) -> torch.Tensor:
    """Exact [1, 8, entity_dim] sign vector for physical X-reflection of EntityObs dynamic slots.

    Derived directly from `sim_core/src/obs_entity.cpp` & `sim_core/src/snapshot.cpp`:
      - Car slots (0, 2..6): negate pos.x (0), local_right (4), vel.x (6), fwd.x (9),
        up.x (12), ang.y (16), ang.z (17).
      - Ball slot (1): negate pos.x (0), loc_pos.y (4), vel.x (6), loc_vel.y (10),
        ang.y (13), ang.z (14), to_opp.x (15), loc_dir.y (19).
      - Context slot (7): negate opp_loc.y (1), own_loc.y (4), last_steer (19),
        last_yaw (21), last_roll (22).
    """
    sign = torch.ones((NUM_DYNAMIC_TOKENS, 26), dtype=torch.float32)
    for slot in (0, 2, 3, 4, 5, 6):
        sign[slot, [0, 4, 6, 9, 12, 16, 17]] = -1.0
    sign[1, [0, 4, 6, 10, 13, 14, 15, 19]] = -1.0
    sign[7, [1, 4, 19, 21, 22]] = -1.0
    return sign[:, :entity_dim].unsqueeze(0).contiguous()


def build_pad_x_mirror_sign(pad_dim: int = PAD_FEATURE_DIM) -> torch.Tensor:
    """Exact [1, 1, pad_dim] sign vector for physical X-reflection of boost-pad tokens (pos.x, loc.y)."""
    sign = torch.ones((PAD_FEATURE_DIM,), dtype=torch.float32)
    sign[[0, 4]] = -1.0
    return sign[:pad_dim].view(1, 1, -1).contiguous()


def build_action90_x_mirror_perm() -> torch.Tensor:
    """Exact [90] action-index permutation for DefaultAction90V2 under X-reflection."""
    tri = (-1.0, 0.0, 1.0)
    actions: list[tuple[float, ...]] = []
    for throttle in tri:
        for steer in tri:
            for boost in (0.0, 1.0):
                for hb in (0.0, 1.0):
                    if boost == 1.0 and throttle != 1.0:
                        continue
                    actions.append((throttle, steer, 0.0, steer, 0.0, 0.0, boost, hb))
    for pitch in tri:
        for yaw in tri:
            for roll in tri:
                for jump in (0.0, 1.0):
                    for boost in (0.0, 1.0):
                        if jump == 1.0 and yaw != 0.0:
                            continue
                        if pitch == 0.0 and roll == 0.0 and jump == 0.0:
                            continue
                        hb = 1.0 if (jump == 1.0 and (pitch != 0.0 or yaw != 0.0 or roll != 0.0)) else 0.0
                        actions.append((boost, yaw, pitch, yaw, roll, jump, boost, hb))
    lookup = {a: i for i, a in enumerate(actions)}
    perm = [
        lookup[(a[0], -a[1] if a[1] != 0.0 else 0.0, a[2], -a[3] if a[3] != 0.0 else 0.0, -a[4] if a[4] != 0.0 else 0.0, a[5], a[6], a[7])]
        for a in actions
    ]
    return torch.tensor(perm, dtype=torch.long)


def compute_x_mirror_mask(entities: torch.Tensor) -> torch.Tensor:
    """Return [B] bool mask indicating which batch elements should be X-mirrored to canonical x >= 0.

    Uses ego.x < 0 away from center, and tie-breaks via ball.x < 0 inside |ego.x| < 50 uu to avoid
    centerline chatter while preserving exact equivariance everywhere off (ego.x == 0, ball.x == 0).
    """
    ego_x = entities[:, 0, 0]
    ball_x = entities[:, 1, 0]
    return torch.where(ego_x.abs() < X_MIRROR_CENTERLINE_NORM, ball_x < 0.0, ego_x < 0.0)


def compute_x_mirror_seam_weights(
    entities: torch.Tensor,
    seam_norm: float = X_MIRROR_CENTERLINE_NORM,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute C^1 cubic-smoothstep seam weights for `|ego.x| < seam_norm`.

    Inside `|ego.x| < seam_norm`:
      u = clamp(0.5 * (1.0 - ego.x / seam_norm), 0.0, 1.0)
      w = u * u * (3.0 - 2.0 * u)  # 0 at +seam_norm, 0.5 at 0, 1 at -seam_norm
    Returns `(w [B] fp32, primary_flip [B] bool, in_seam [B] bool)` where `primary_flip` is
    `ego.x < 0.0` (canonical x >= 0 outside the strip) and `w` is the weight of the X-mirrored
    orientation.
    """
    ego_x = entities[:, 0, 0].float()
    if seam_norm <= 0.0:
        primary_flip = ego_x < 0.0
        return primary_flip.to(dtype=torch.float32), primary_flip, torch.zeros_like(primary_flip)
    inv_seam = 1.0 / float(seam_norm)
    u = torch.clamp(0.5 * (1.0 - ego_x * inv_seam), 0.0, 1.0)
    w = u * u * (3.0 - 2.0 * u)
    primary_flip = ego_x < 0.0
    in_seam = ego_x.abs() < float(seam_norm)
    return w, primary_flip, in_seam


def _is_static_capture_or_compile(tensor: torch.Tensor) -> bool:
    compiler_mod = getattr(torch, "compiler", None)
    if compiler_mod is not None and compiler_mod.is_compiling():
        return True
    if tensor.is_cuda and torch.cuda.is_current_stream_capturing():
        return True
    return False


def _blend_log_prob_logits(
    z_pri: torch.Tensor,
    z_sec: torch.Tensor,
    w_sec: torch.Tensor,
) -> torch.Tensor:
    """Blend two logit tensors `[..., C]` in probability space while preserving log-sum-exp scale.

    Computes `log((1 - w) * softmax(z_pri) + w * softmax(z_sec)) + (1 - w) * lse_pri + w * lse_sec`
    in FP32 so softmax probabilities equal the exact `(1 - w, w)` mixture while raw logits stay
    C^1-continuous at `w -> 0` and `w -> 1` with zero NaN gradients.
    """
    z0 = z_pri.float()
    z1 = z_sec.float()
    w = w_sec.float()
    while w.ndim < z0.ndim:
        w = w.unsqueeze(-1)
    lse0 = torch.logsumexp(z0, dim=-1, keepdim=True)
    lse1 = torch.logsumexp(z1, dim=-1, keepdim=True)
    lp0 = z0 - lse0
    lp1 = z1 - lse1
    m = torch.maximum(lp0, lp1)
    mix_p = (1.0 - w) * torch.exp(lp0 - m) + w * torch.exp(lp1 - m)
    return m + torch.log(mix_p.clamp_min(1e-37)) + (1.0 - w) * lse0 + w * lse1


def _blend_scalar(pri: torch.Tensor, sec: torch.Tensor, w_sec: torch.Tensor) -> torch.Tensor:
    """Blend two X-mirror-invariant tensors in FP32 with weight `w_sec` on `sec`."""
    w = w_sec.float()
    while w.ndim < pri.ndim:
        w = w.unsqueeze(-1)
    return (1.0 - w) * pri.float() + w * sec.float()


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(F, "rms_norm"):
            return F.rms_norm(x.float(), (x.shape[-1],), self.weight.float(), self.eps).to(x.dtype)
        x_f = x.float()
        normed = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


class PadCrossAttention(nn.Module):
    """Single-layer cross-attention from the 8 dynamic tokens onto all 34 boost pads.

    Preserves full per-pad awareness (big/small, active/cooldown, ego/ball distances)
    while avoiding 3x FFN + 42x42 self-attention over static boost pads (~4.5x fewer FLOPs).
    """

    def __init__(self, d_model: int, n_heads: int, pad_in_dim: int = PAD_FEATURE_DIM) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.norm_q = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.pad_kv = nn.Linear(pad_in_dim, 2 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        dyn_x: torch.Tensor,
        pad_x: torch.Tensor,
        pad_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, n_dyn, dim = dyn_x.shape
        n_pads = pad_x.shape[1]

        q = self.q_proj(self.norm_q(dyn_x)).view(bsz, n_dyn, self.n_heads, self.head_dim)
        kv = self.pad_kv(pad_x).view(bsz, n_pads, 2, self.n_heads, self.head_dim)
        k, v = kv.unbind(dim=2)

        q = q.transpose(1, 2)  # [B, H, 8, Dh]
        k = k.transpose(1, 2)  # [B, H, 34, Dh]
        v = v.transpose(1, 2)

        if pad_bias is None:
            attn_out = micro_scaled_dot_product_attention(
                q, k, v, None, prefer_efficient_fallback=True
            )
        elif q.is_cuda and sdpa_kernel is not None and SDPBackend is not None:
            with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=pad_bias)
        else:
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=pad_bias)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, n_dyn, dim)
        return dyn_x + self.out_proj(attn_out)


class EntityTxBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ffn_dim: int,
        activation: str = "silu",
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)

        self.norm2 = RMSNorm(d_model)
        self.fc1 = nn.Linear(d_model, ffn_dim, bias=False)
        self.fc2 = nn.Linear(ffn_dim, d_model, bias=False)
        self.act = nn.GELU() if activation == "gelu" else nn.SiLU()

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        key_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [B, H, 8, Dh]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if attn_mask is None:
            attn_out = micro_scaled_dot_product_attention(q, k, v, key_valid)
        else:
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        x = x + self.proj(attn_out)

        ffn_out = self.fc2(self.act(self.fc1(self.norm2(x))))
        return x + ffn_out

    def forward_with_ffn_act(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        key_valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Diagnostic forward returning `(out, act(fc1(norm2(x))))` for periodic FFN telemetry/ReDo."""
        bsz, seq_len, dim = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if attn_mask is None:
            attn_out = micro_scaled_dot_product_attention(q, k, v, key_valid)
        else:
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        x = x + self.proj(attn_out)

        ffn_act = self.act(self.fc1(self.norm2(x)))
        return x + self.fc2(ffn_act), ffn_act


class EntityTxTrunk(nn.Module):
    """Optimized Variable-Lineup Entity Transformer (1v1/2v2/3v3).

    Architecture (v2):
      1) Embed the 8 dynamic entities (ego, ball, teammates, opponents, context).
      2) Single cross-attention layer from the 8 dynamic tokens -> all 34 boost pads.
      3) Deep Pre-Norm RMSNorm + Self-Attention + FFN strictly over the 8 dynamic tokens.
      4) Pool [ego, ball, context, masked_mean] -> d_model.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.equivariant_x_mirror = bool(getattr(cfg, "equivariant_x_mirror", False))
        self.smooth_x_mirror_seam = bool(getattr(cfg, "smooth_x_mirror_seam", False))
        self.x_mirror_seam_norm = max(0.0, float(getattr(cfg, "x_mirror_seam_uu", 50.0))) / 4096.0
        self.in_proj = nn.Linear(cfg.entity_dim, cfg.d_model)
        self.type_emb = nn.Embedding(5, cfg.d_model)
        self.register_buffer(
            "dyn_type_ids",
            torch.tensor(DYNAMIC_TYPE_IDS, dtype=torch.long),
            persistent=False,
        )
        pad_dim = min(PAD_FEATURE_DIM, cfg.entity_dim)
        self.register_buffer(
            "_dyn_mirror_sign",
            build_dyn_x_mirror_sign(cfg.entity_dim),
            persistent=False,
        )
        self.register_buffer(
            "_pad_mirror_sign",
            build_pad_x_mirror_sign(pad_dim),
            persistent=False,
        )

        self.pad_cross_attn = PadCrossAttention(
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            pad_in_dim=pad_dim,
        )

        self.blocks = nn.ModuleList(
            [
                EntityTxBlock(
                    d_model=cfg.d_model,
                    n_heads=cfg.n_heads,
                    ffn_dim=cfg.ffn_dim,
                    activation=cfg.activation,
                )
                for _ in range(cfg.n_layers)
            ]
        )
        self.final_norm = RMSNorm(cfg.d_model)
        # Pool [ego (0), ball (1), context (7), masked_mean(dyn)] -> d_model
        self.pool_proj = nn.Linear(4 * cfg.d_model, cfg.d_model)
        self.pool_act = nn.GELU() if cfg.activation == "gelu" else nn.SiLU()
        self.pool_norm = RMSNorm(cfg.d_model)

    def forward(
        self,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        pads: torch.Tensor | None = None,
        *,
        collect_ffn_activations: bool = False,
        flip_mask: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        # entities: [B, 42, D] full obs OR compact dyn [B, 8, D] when `pads` ([B, 34, 11]) is supplied.
        if entities.shape[-1] > self.cfg.entity_dim:
            entities = entities[..., : self.cfg.entity_dim]
        dyn_entities = (
            entities[:, :NUM_DYNAMIC_TOKENS, :]
            if entities.shape[1] > NUM_DYNAMIC_TOKENS
            else entities
        )
        dyn_valid = (
            entity_mask[:, :NUM_DYNAMIC_TOKENS]
            if entity_mask.shape[1] > NUM_DYNAMIC_TOKENS
            else entity_mask
        ).bool()

        eff_flip_mask: torch.Tensor | None = None
        if self.equivariant_x_mirror:
            if flip_mask is not None:
                eff_flip_mask = flip_mask
            elif self.smooth_x_mirror_seam and self.x_mirror_seam_norm > 0.0:
                eff_flip_mask = dyn_entities[:, 0, 0] < 0.0
            else:
                eff_flip_mask = compute_x_mirror_mask(dyn_entities)
            dyn_sign = self._dyn_mirror_sign.to(dtype=dyn_entities.dtype)
            dyn_entities = torch.where(
                eff_flip_mask[:, None, None], dyn_entities * dyn_sign, dyn_entities
            )

        x = self.in_proj(dyn_entities)
        x = x + self.type_emb(self.dyn_type_ids).to(x.dtype).unsqueeze(0)
        x = x * dyn_valid.unsqueeze(-1).to(x.dtype)

        # Cross-attend dynamic tokens onto the 34 boost pads (all 34 valid in Soccar).
        # PadCrossAttention has no positional index embedding over the 34 pad slots, so negating
        # (pad_pos.x, pad_loc.y) yields exact X-reflection invariance over the pad multiset.
        pad_dim = self.pad_cross_attn.pad_kv.in_features
        if pads is not None:
            pad_x = (pads[..., :pad_dim] if pads.shape[-1] > pad_dim else pads).to(x.dtype)
            if eff_flip_mask is not None:
                pad_sign = self._pad_mirror_sign.to(dtype=pad_x.dtype)
                pad_x = torch.where(eff_flip_mask[:, None, None], pad_x * pad_sign, pad_x)
            x = self.pad_cross_attn(x, pad_x, pad_bias=None)
            x = x * dyn_valid.unsqueeze(-1).to(x.dtype)
        elif entities.shape[1] > NUM_DYNAMIC_TOKENS:
            pad_x = entities[:, NUM_DYNAMIC_TOKENS:, :pad_dim].to(x.dtype)
            if eff_flip_mask is not None:
                pad_sign = self._pad_mirror_sign.to(dtype=pad_x.dtype)
                pad_x = torch.where(eff_flip_mask[:, None, None], pad_x * pad_sign, pad_x)
            x = self.pad_cross_attn(x, pad_x, pad_bias=None)
            x = x * dyn_valid.unsqueeze(-1).to(x.dtype)

        if collect_ffn_activations:
            ffn_acts: list[torch.Tensor] = []
            for blk in self.blocks:
                x, act_l = blk.forward_with_ffn_act(x, key_valid=dyn_valid)
                ffn_acts.append(act_l[dyn_valid].detach())
        else:
            for blk in self.blocks:
                x = blk(x, key_valid=dyn_valid)

        x = self.final_norm(x)

        valid_f = dyn_valid.unsqueeze(-1).to(x.dtype)
        denom = valid_f.sum(dim=1).clamp_min(1.0)
        mean_pool = (x * valid_f).sum(dim=1) / denom

        # Slots 0 (ego), 1 (ball), 7 (context) are always valid across 1v1/2v2/3v3.
        pooled = torch.cat([x[:, 0], x[:, 1], x[:, 7], mean_pool], dim=-1)
        out = self.pool_norm(self.pool_act(self.pool_proj(pooled)))
        if collect_ffn_activations:
            return out, ffn_acts
        return out


class ActorCriticEntityTx(nn.Module):
    """Decoupled Actor & Critic EntityTx trunks with 2-head value decomposition (V_sparse, V_shape)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.equivariant_x_mirror = bool(getattr(cfg, "equivariant_x_mirror", False))
        self.smooth_x_mirror_seam = bool(getattr(cfg, "smooth_x_mirror_seam", False))
        self.x_mirror_seam_norm = max(0.0, float(getattr(cfg, "x_mirror_seam_uu", 50.0))) / 4096.0
        self._use_smooth_seam = bool(
            self.equivariant_x_mirror
            and self.smooth_x_mirror_seam
            and self.x_mirror_seam_norm > 0.0
        )
        self.actor_trunk = EntityTxTrunk(cfg)
        self.is_factored = cfg.action_space == "factored8"
        if self.is_factored:
            self.actor_head: nn.Module = FactoredActionHead(cfg.d_model)
            action_perm = torch.tensor(FACTORED8_X_MIRROR_PERM, dtype=torch.long)
        else:
            self.actor_head = MaskedCategoricalHead(cfg.d_model, cfg.num_actions)
            if cfg.num_actions == 90:
                action_perm = build_action90_x_mirror_perm()
            else:
                if self.equivariant_x_mirror:
                    raise ValueError(
                        f"equivariant_x_mirror requires factored8 or num_actions==90, got {cfg.num_actions}"
                    )
                action_perm = torch.arange(cfg.num_actions, dtype=torch.long)
        self.register_buffer("_action_mirror_perm", action_perm, persistent=False)

        self.ppg_aux_enabled = bool(getattr(cfg, "ppg_aux_enabled", False))
        if self.ppg_aux_enabled:
            self.actor_aux_value_head: HLGaussAuxValueHead | None = HLGaussAuxValueHead(
                cfg.d_model,
                num_bins=int(getattr(cfg, "critic_hl_bins", 51)),
                v_min=float(getattr(cfg, "critic_hl_vmin", -1.0)),
                v_max=float(getattr(cfg, "critic_hl_vmax", 1.0)),
                sigma_ratio=float(getattr(cfg, "critic_hl_sigma_ratio", 0.75)),
            )
        else:
            self.actor_aux_value_head = None

        self.actor_spatial_aux_enabled = bool(getattr(cfg, "actor_spatial_aux_enabled", False))
        if self.actor_spatial_aux_enabled:
            self.actor_aux_spatial_head: SpatialPhysicsAuxHead | None = SpatialPhysicsAuxHead(
                cfg.d_model,
                hidden_dim=int(getattr(cfg, "actor_spatial_aux_hidden_dim", 128)),
            )
        else:
            self.actor_aux_spatial_head = None

        self.critic_trunk = EntityTxTrunk(cfg)
        self.critic_type = str(getattr(cfg, "critic_type", "scalar") or "scalar").strip().lower()
        aux_critic = bool(getattr(cfg, "aux_critic_enabled", False))
        if self.critic_type == "hl_gauss":
            self.critic_head: nn.Module = HLGaussTwoHeadCritic(
                cfg.d_model,
                num_bins=int(getattr(cfg, "critic_hl_bins", 51)),
                v_min=float(getattr(cfg, "critic_hl_vmin", -1.0)),
                v_max=float(getattr(cfg, "critic_hl_vmax", 1.0)),
                sigma_ratio=float(getattr(cfg, "critic_hl_sigma_ratio", 0.75)),
                aux_critic_enabled=aux_critic,
            )
        elif self.critic_type == "scalar":
            if aux_critic:
                raise ValueError("ModelConfig.aux_critic_enabled=True requires critic_type='hl_gauss'")
            self.critic_head = TwoHeadCritic(cfg.d_model)
        else:
            raise ValueError(f"Unsupported ModelConfig.critic_type: {self.critic_type!r}")

    def _logits_from_features(
        self,
        features: torch.Tensor,
        entities: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> torch.Tensor:
        if self.is_factored:
            logits = self.actor_head(features, entities, action_mask)
        else:
            logits = self.actor_head(features, action_mask)
        if self.equivariant_x_mirror:
            flip = compute_x_mirror_mask(entities)
            logits = torch.where(
                flip.unsqueeze(-1),
                logits.index_select(-1, self._action_mirror_perm),
                logits,
            )
        return logits

    def _logits_from_oriented_features(
        self,
        features: torch.Tensor,
        entities: torch.Tensor,
        action_mask: torch.Tensor,
        flip_mask: torch.Tensor,
    ) -> torch.Tensor:
        if self.is_factored:
            logits = self.actor_head(features, entities, action_mask)
        else:
            amask_in = torch.where(
                flip_mask.unsqueeze(-1),
                action_mask.index_select(-1, self._action_mirror_perm),
                action_mask,
            )
            logits = self.actor_head(features, amask_in)
        return torch.where(
            flip_mask.unsqueeze(-1),
            logits.index_select(-1, self._action_mirror_perm),
            logits,
        )

    def _blend_actor_logits(
        self,
        logits_pri: torch.Tensor,
        logits_sec: torch.Tensor,
        w_sec: torch.Tensor,
    ) -> torch.Tensor:
        with torch.amp.autocast(device_type=logits_pri.device.type, enabled=False):
            if self.is_factored:
                z_mix_8x5 = _blend_log_prob_logits(
                    _logits29_to_padded8x5(logits_pri),
                    _logits29_to_padded8x5(logits_sec),
                    w_sec,
                )
                z_mix = _padded8x5_to_probs29(z_mix_8x5)
            else:
                z_mix = _blend_log_prob_logits(logits_pri, logits_sec, w_sec)
            return torch.where(logits_pri <= -1e8, logits_pri.float(), z_mix)

    @staticmethod
    def _scale_trunk_grad(features: torch.Tensor, trunk_grad_scale: float) -> torch.Tensor:
        s = float(trunk_grad_scale)
        if s <= 0.0:
            return features.detach()
        if s >= 1.0:
            return features
        return s * features + (1.0 - s) * features.detach()

    def _seam_routing(
        self, entities: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        w_mir, primary_flip, in_seam = compute_x_mirror_seam_weights(
            entities, self.x_mirror_seam_norm
        )
        w_sec = torch.where(primary_flip, 1.0 - w_mir, w_mir)
        return primary_flip, in_seam, w_sec

    def _actor_smoothed_forward(
        self,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
        pads: torch.Tensor | None = None,
        *,
        with_aux_value: bool = False,
        with_spatial_aux: bool = False,
        trunk_grad_scale: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        primary_flip, in_seam, w_sec = self._seam_routing(entities)

        if _is_static_capture_or_compile(entities):
            bsz = entities.shape[0]
            flip_sec = torch.where(in_seam, ~primary_flip, primary_flip)
            ent_2b = torch.cat([entities, entities], dim=0)
            emask_2b = torch.cat([entity_mask, entity_mask], dim=0)
            pads_2b = torch.cat([pads, pads], dim=0) if pads is not None else None
            amask_2b = torch.cat([action_mask, action_mask], dim=0)
            flip_2b = torch.cat([primary_flip, flip_sec], dim=0)

            feat_2b = self.actor_trunk(ent_2b, emask_2b, pads=pads_2b, flip_mask=flip_2b)
            logits_2b = self._logits_from_oriented_features(feat_2b, ent_2b, amask_2b, flip_2b)
            logits_pri, logits_sec = logits_2b[:bsz], logits_2b[bsz:]
            logits = torch.where(
                in_seam.unsqueeze(-1),
                self._blend_actor_logits(logits_pri, logits_sec, w_sec),
                logits_pri,
            )

            aux_l: torch.Tensor | None = None
            aux_v: torch.Tensor | None = None
            if with_aux_value:
                assert self.actor_aux_value_head is not None
                aux_l_2b, aux_v_2b = self.actor_aux_value_head.forward_logits_and_value(feat_2b)
                al_pri, al_sec = aux_l_2b[:bsz], aux_l_2b[bsz:]
                av_pri, av_sec = aux_v_2b[:bsz], aux_v_2b[bsz:]
                with torch.amp.autocast(device_type=entities.device.type, enabled=False):
                    al_mix = _blend_log_prob_logits(al_pri, al_sec, w_sec)
                    av_mix = _blend_scalar(av_pri, av_sec, w_sec)
                aux_l = torch.where(in_seam.unsqueeze(-1), al_mix, al_pri)
                aux_v = torch.where(in_seam, av_mix, av_pri)

            spatial_pred: torch.Tensor | None = None
            if with_spatial_aux:
                assert self.actor_aux_spatial_head is not None
                feat_in_2b = self._scale_trunk_grad(feat_2b, trunk_grad_scale)
                sp_2b = self.actor_aux_spatial_head(feat_in_2b)
                sp_pri, sp_sec = sp_2b[:bsz], sp_2b[bsz:]
                with torch.amp.autocast(device_type=entities.device.type, enabled=False):
                    sp_mix = _blend_scalar(sp_pri, sp_sec, w_sec)
                spatial_pred = torch.where(in_seam.unsqueeze(-1), sp_mix, sp_pri)

            return logits, aux_l, aux_v, spatial_pred

        # Eager sparse path: only compute secondary orientation on rows inside |ego.x| < seam_norm.
        feat_pri = self.actor_trunk(entities, entity_mask, pads=pads, flip_mask=primary_flip)
        logits = self._logits_from_oriented_features(feat_pri, entities, action_mask, primary_flip)

        aux_l = None
        aux_v = None
        if with_aux_value:
            assert self.actor_aux_value_head is not None
            aux_l, aux_v = self.actor_aux_value_head.forward_logits_and_value(feat_pri)

        spatial_pred = None
        if with_spatial_aux:
            assert self.actor_aux_spatial_head is not None
            spatial_pred = self.actor_aux_spatial_head(
                self._scale_trunk_grad(feat_pri, trunk_grad_scale)
            )

        if bool(in_seam.any().item()):
            idx = in_seam.nonzero(as_tuple=False).squeeze(-1)
            ent_s = entities.index_select(0, idx)
            emask_s = entity_mask.index_select(0, idx)
            amask_s = action_mask.index_select(0, idx)
            pads_s = pads.index_select(0, idx) if pads is not None else None
            flip_s = ~primary_flip.index_select(0, idx)
            w_s = w_sec.index_select(0, idx)

            feat_s = self.actor_trunk(ent_s, emask_s, pads=pads_s, flip_mask=flip_s)
            logits_s = self._logits_from_oriented_features(feat_s, ent_s, amask_s, flip_s)
            logits = logits.index_copy(
                0, idx, self._blend_actor_logits(logits.index_select(0, idx), logits_s, w_s)
            )

            if with_aux_value:
                assert self.actor_aux_value_head is not None
                assert aux_l is not None and aux_v is not None
                al_s, av_s = self.actor_aux_value_head.forward_logits_and_value(feat_s)
                with torch.amp.autocast(device_type=entities.device.type, enabled=False):
                    al_blend = _blend_log_prob_logits(aux_l.index_select(0, idx), al_s, w_s)
                    av_blend = _blend_scalar(aux_v.index_select(0, idx), av_s, w_s)
                aux_l = aux_l.index_copy(0, idx, al_blend)
                aux_v = aux_v.index_copy(0, idx, av_blend)

            if with_spatial_aux:
                assert self.actor_aux_spatial_head is not None
                assert spatial_pred is not None
                sp_s = self.actor_aux_spatial_head(
                    self._scale_trunk_grad(feat_s, trunk_grad_scale)
                )
                with torch.amp.autocast(device_type=entities.device.type, enabled=False):
                    sp_blend = _blend_scalar(spatial_pred.index_select(0, idx), sp_s, w_s)
                spatial_pred = spatial_pred.index_copy(0, idx, sp_blend)

        return logits, aux_l, aux_v, spatial_pred

    def _critic_smoothed_eval(
        self,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        pads: torch.Tensor | None,
        head_fn: Callable[[torch.Tensor], tuple[torch.Tensor, ...]],
        is_log_prob_flags: tuple[bool, ...],
    ) -> tuple[torch.Tensor, ...]:
        primary_flip, in_seam, w_sec = self._seam_routing(entities)

        def _blend_one(pri: torch.Tensor, sec: torch.Tensor, w: torch.Tensor, is_lp: bool) -> torch.Tensor:
            return _blend_log_prob_logits(pri, sec, w) if is_lp else _blend_scalar(pri, sec, w)

        if _is_static_capture_or_compile(entities):
            bsz = entities.shape[0]
            flip_sec = torch.where(in_seam, ~primary_flip, primary_flip)
            ent_2b = torch.cat([entities, entities], dim=0)
            emask_2b = torch.cat([entity_mask, entity_mask], dim=0)
            pads_2b = torch.cat([pads, pads], dim=0) if pads is not None else None
            flip_2b = torch.cat([primary_flip, flip_sec], dim=0)
            feat_2b = self.critic_trunk(ent_2b, emask_2b, pads=pads_2b, flip_mask=flip_2b)
            outs_2b = head_fn(feat_2b)
            out_list: list[torch.Tensor] = []
            with torch.amp.autocast(device_type=entities.device.type, enabled=False):
                for out_t, is_lp in zip(outs_2b, is_log_prob_flags, strict=True):
                    pri, sec = out_t[:bsz], out_t[bsz:]
                    mixed = _blend_one(pri, sec, w_sec, is_lp)
                    mask = in_seam.unsqueeze(-1) if pri.ndim > 1 else in_seam
                    out_list.append(torch.where(mask, mixed, pri))
            return tuple(out_list)

        feat_pri = self.critic_trunk(entities, entity_mask, pads=pads, flip_mask=primary_flip)
        outs_pri = list(head_fn(feat_pri))
        if bool(in_seam.any().item()):
            idx = in_seam.nonzero(as_tuple=False).squeeze(-1)
            ent_s = entities.index_select(0, idx)
            emask_s = entity_mask.index_select(0, idx)
            pads_s = pads.index_select(0, idx) if pads is not None else None
            flip_s = ~primary_flip.index_select(0, idx)
            w_s = w_sec.index_select(0, idx)
            feat_sec = self.critic_trunk(ent_s, emask_s, pads=pads_s, flip_mask=flip_s)
            outs_sec = head_fn(feat_sec)
            with torch.amp.autocast(device_type=entities.device.type, enabled=False):
                for i, (out_p, out_s, is_lp) in enumerate(
                    zip(outs_pri, outs_sec, is_log_prob_flags, strict=True)
                ):
                    blended = _blend_one(out_p.index_select(0, idx), out_s, w_s, is_lp)
                    outs_pri[i] = out_p.index_copy(0, idx, blended)
        return tuple(outs_pri)

    def actor_logits(
        self,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
        pads: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self._use_smooth_seam:
            logits, _, _, _ = self._actor_smoothed_forward(
                entities, entity_mask, action_mask, pads=pads
            )
            return logits
        features = self.actor_trunk(entities, entity_mask, pads=pads)
        return self._logits_from_features(features, entities, action_mask)

    def actor_logits_and_aux_value(
        self,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
        pads: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single actor_trunk pass returning `(logits, aux_v_logits, aux_v)` for Dual-Network PPG."""
        if self.actor_aux_value_head is None:
            raise RuntimeError("actor_logits_and_aux_value requires ModelConfig.ppg_aux_enabled=True")
        if self._use_smooth_seam:
            logits, aux_v_logits, aux_v, _ = self._actor_smoothed_forward(
                entities, entity_mask, action_mask, pads=pads, with_aux_value=True
            )
            assert aux_v_logits is not None and aux_v is not None
            return logits, aux_v_logits, aux_v
        features = self.actor_trunk(entities, entity_mask, pads=pads)
        logits = self._logits_from_features(features, entities, action_mask)
        aux_v_logits, aux_v = self.actor_aux_value_head.forward_logits_and_value(features)
        return logits, aux_v_logits, aux_v

    def actor_logits_and_spatial_aux(
        self,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
        pads: torch.Tensor | None = None,
        *,
        trunk_grad_scale: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single actor_trunk pass returning `(logits, spatial_pred)` with eased trunk grad scaling."""
        if self.actor_aux_spatial_head is None:
            raise RuntimeError(
                "actor_logits_and_spatial_aux requires ModelConfig.actor_spatial_aux_enabled=True"
            )
        if self._use_smooth_seam:
            logits, _, _, spatial_pred = self._actor_smoothed_forward(
                entities,
                entity_mask,
                action_mask,
                pads=pads,
                with_spatial_aux=True,
                trunk_grad_scale=trunk_grad_scale,
            )
            assert spatial_pred is not None
            return logits, spatial_pred
        features = self.actor_trunk(entities, entity_mask, pads=pads)
        logits = self._logits_from_features(features, entities, action_mask)
        feat_in = self._scale_trunk_grad(features, trunk_grad_scale)
        return logits, self.actor_aux_spatial_head(feat_in)

    def critic_values(
        self,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        pads: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._use_smooth_seam:
            vs, vh = self._critic_smoothed_eval(
                entities, entity_mask, pads, self.critic_head, (False, False)
            )
            return vs, vh
        features = self.critic_trunk(entities, entity_mask, pads=pads)
        return self.critic_head(features)

    def critic_values_multi(
        self,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        pads: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute `(v_sparse, v_shape, v_short, v_long)` in a single critic_trunk pass."""
        assert isinstance(self.critic_head, HLGaussTwoHeadCritic)
        if self._use_smooth_seam:
            vs, vh, vsh, vl = self._critic_smoothed_eval(
                entities,
                entity_mask,
                pads,
                self.critic_head.forward_all_values,
                (False, False, False, False),
            )
            return vs, vh, vsh, vl
        features = self.critic_trunk(entities, entity_mask, pads=pads)
        return self.critic_head.forward_all_values(features)

    def critic_logits_and_values(
        self,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        pads: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
        if self._use_smooth_seam:
            if isinstance(self.critic_head, HLGaussTwoHeadCritic):
                lg, vs, vh = self._critic_smoothed_eval(
                    entities,
                    entity_mask,
                    pads,
                    self.critic_head.forward_logits_and_values,
                    (True, False, False),
                )
                return lg, vs, vh
            vs, vh = self._critic_smoothed_eval(
                entities, entity_mask, pads, self.critic_head, (False, False)
            )
            return None, vs, vh
        features = self.critic_trunk(entities, entity_mask, pads=pads)
        if isinstance(self.critic_head, HLGaussTwoHeadCritic):
            return self.critic_head.forward_logits_and_values(features)
        v_s, v_h = self.critic_head(features)
        return None, v_s, v_h

    def parameter_counts(self) -> dict[str, int]:
        actor_params = sum(p.numel() for p in self.actor_trunk.parameters()) + sum(
            p.numel() for p in self.actor_head.parameters()
        )
        critic_params = sum(p.numel() for p in self.critic_trunk.parameters()) + sum(
            p.numel() for p in self.critic_head.parameters()
        )
        return {
            "actor": actor_params,
            "critic": critic_params,
            "total": actor_params + critic_params,
        }
