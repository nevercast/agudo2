from __future__ import annotations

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

        flip_mask: torch.Tensor | None = None
        if self.equivariant_x_mirror:
            flip_mask = compute_x_mirror_mask(dyn_entities)
            dyn_sign = self._dyn_mirror_sign.to(dtype=dyn_entities.dtype)
            dyn_entities = torch.where(flip_mask[:, None, None], dyn_entities * dyn_sign, dyn_entities)

        x = self.in_proj(dyn_entities)
        x = x + self.type_emb(self.dyn_type_ids).to(x.dtype).unsqueeze(0)
        x = x * dyn_valid.unsqueeze(-1).to(x.dtype)

        # Cross-attend dynamic tokens onto the 34 boost pads (all 34 valid in Soccar).
        # PadCrossAttention has no positional index embedding over the 34 pad slots, so negating
        # (pad_pos.x, pad_loc.y) yields exact X-reflection invariance over the pad multiset.
        pad_dim = self.pad_cross_attn.pad_kv.in_features
        if pads is not None:
            pad_x = (pads[..., :pad_dim] if pads.shape[-1] > pad_dim else pads).to(x.dtype)
            if flip_mask is not None:
                pad_sign = self._pad_mirror_sign.to(dtype=pad_x.dtype)
                pad_x = torch.where(flip_mask[:, None, None], pad_x * pad_sign, pad_x)
            x = self.pad_cross_attn(x, pad_x, pad_bias=None)
            x = x * dyn_valid.unsqueeze(-1).to(x.dtype)
        elif entities.shape[1] > NUM_DYNAMIC_TOKENS:
            pad_x = entities[:, NUM_DYNAMIC_TOKENS:, :pad_dim].to(x.dtype)
            if flip_mask is not None:
                pad_sign = self._pad_mirror_sign.to(dtype=pad_x.dtype)
                pad_x = torch.where(flip_mask[:, None, None], pad_x * pad_sign, pad_x)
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

    def actor_logits(
        self,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
        pads: torch.Tensor | None = None,
    ) -> torch.Tensor:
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
        features = self.actor_trunk(entities, entity_mask, pads=pads)
        logits = self._logits_from_features(features, entities, action_mask)
        s = float(trunk_grad_scale)
        if s <= 0.0:
            feat_in = features.detach()
        elif s >= 1.0:
            feat_in = features
        else:
            feat_in = s * features + (1.0 - s) * features.detach()
        return logits, self.actor_aux_spatial_head(feat_in)

    def critic_values(
        self,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        pads: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.critic_trunk(entities, entity_mask, pads=pads)
        return self.critic_head(features)

    def critic_values_multi(
        self,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        pads: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute `(v_sparse, v_shape, v_short, v_long)` in a single critic_trunk pass."""
        features = self.critic_trunk(entities, entity_mask, pads=pads)
        assert isinstance(self.critic_head, HLGaussTwoHeadCritic)
        return self.critic_head.forward_all_values(features)

    def critic_logits_and_values(
        self,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        pads: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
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
