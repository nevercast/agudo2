from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from rl.config import ModelConfig
from rl.models.heads import FactoredActionHead, MaskedCategoricalHead, TwoHeadCritic

# Dynamic token slots [0..7] matching sim_core/src/obs_entity.hpp:
#   0: Ego, 1: Ball, 2..3: Teammates, 4..6: Opponents, 7: Context
# Boost pad token slots [8..41] carry 11 active physics features (dims 0..10).
NUM_DYNAMIC_TOKENS = 8
PAD_FEATURE_DIM = 11
DYNAMIC_TYPE_IDS: list[int] = [0, 1, 2, 2, 3, 3, 3, 4]


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(F, "rms_norm"):
            return F.rms_norm(x, (x.shape[-1],), self.weight.to(x.dtype), self.eps)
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

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [B, H, 8, Dh]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        x = x + self.proj(attn_out)

        ffn_out = self.fc2(self.act(self.fc1(self.norm2(x))))
        return x + ffn_out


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
        self.in_proj = nn.Linear(cfg.entity_dim, cfg.d_model)
        self.type_emb = nn.Embedding(5, cfg.d_model)
        self.register_buffer(
            "dyn_type_ids",
            torch.tensor(DYNAMIC_TYPE_IDS, dtype=torch.long),
            persistent=False,
        )

        self.pad_cross_attn = PadCrossAttention(
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            pad_in_dim=min(PAD_FEATURE_DIM, cfg.entity_dim),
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

    def forward(self, entities: torch.Tensor, entity_mask: torch.Tensor) -> torch.Tensor:
        # entities: [B, 42, D] where D >= cfg.entity_dim (auto-slices for backward compatibility)
        if entities.shape[-1] > self.cfg.entity_dim:
            entities = entities[..., : self.cfg.entity_dim]
        dyn_entities = entities[:, :NUM_DYNAMIC_TOKENS, :]
        dyn_valid = entity_mask[:, :NUM_DYNAMIC_TOKENS].bool()

        x = self.in_proj(dyn_entities)
        x = x + self.type_emb(self.dyn_type_ids).to(x.dtype).unsqueeze(0)
        x = x * dyn_valid.unsqueeze(-1).to(x.dtype)

        # Cross-attend dynamic tokens onto the 34 boost pads (all 34 valid in Soccar;
        # still honor pad mask if any custom subset masks pads).
        if entities.shape[1] > NUM_DYNAMIC_TOKENS:
            pad_dim = self.pad_cross_attn.pad_kv.in_features
            pad_x = entities[:, NUM_DYNAMIC_TOKENS:, :pad_dim].to(x.dtype)
            x = self.pad_cross_attn(x, pad_x, pad_bias=None)
            x = x * dyn_valid.unsqueeze(-1).to(x.dtype)

        # Additive key padding bias in input dtype [B, 1, 1, 8] (fast BF16 SDPA on Ada/4090)
        attn_bias = torch.where(
            dyn_valid,
            torch.zeros((), dtype=x.dtype, device=x.device),
            torch.full((), -1e4, dtype=x.dtype, device=x.device),
        )[:, None, None, :]

        for blk in self.blocks:
            x = blk(x, attn_mask=attn_bias)

        x = self.final_norm(x)

        valid_f = dyn_valid.unsqueeze(-1).to(x.dtype)
        denom = valid_f.sum(dim=1).clamp_min(1.0)
        mean_pool = (x * valid_f).sum(dim=1) / denom

        # Slots 0 (ego), 1 (ball), 7 (context) are always valid across 1v1/2v2/3v3.
        pooled = torch.cat([x[:, 0], x[:, 1], x[:, 7], mean_pool], dim=-1)
        return self.pool_norm(self.pool_act(self.pool_proj(pooled)))


class ActorCriticEntityTx(nn.Module):
    """Decoupled Actor & Critic EntityTx trunks with 2-head value decomposition (V_sparse, V_shape)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.actor_trunk = EntityTxTrunk(cfg)
        self.is_factored = cfg.action_space == "factored8"
        if self.is_factored:
            self.actor_head: nn.Module = FactoredActionHead(cfg.d_model)
        else:
            self.actor_head = MaskedCategoricalHead(cfg.d_model, cfg.num_actions)

        self.critic_trunk = EntityTxTrunk(cfg)
        self.critic_head = TwoHeadCritic(cfg.d_model)

    def actor_logits(
        self,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> torch.Tensor:
        features = self.actor_trunk(entities, entity_mask)
        if self.is_factored:
            return self.actor_head(features, entities, action_mask)
        return self.actor_head(features, action_mask)

    def critic_values(
        self,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.critic_trunk(entities, entity_mask)
        return self.critic_head(features)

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
