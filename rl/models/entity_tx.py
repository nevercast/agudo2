from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from rl.config import ModelConfig
from rl.models.heads import MaskedCategoricalHead, TwoHeadCritic

# Fixed token type IDs matching sim_core/src/obs_entity.hpp:
#   0: Ego (slot 0)
#   1: Ball (slot 1)
#   2: Teammates (slots 2..3)
#   3: Opponents (slots 4..6)
#   4: Context (slot 7)
#   5: Boost pads (slots 8..41)
TOKEN_TYPE_IDS: list[int] = [0, 1, 2, 2, 3, 3, 3, 4] + [5] * 34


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
        q = q.transpose(1, 2)  # [B, H, E, Dh]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        x = x + self.proj(attn_out)

        ffn_out = self.fc2(self.act(self.fc1(self.norm2(x))))
        return x + ffn_out


class EntityTxTrunk(nn.Module):
    """Variable-lineup Entity Transformer trunk (1v1/2v2/3v3) with RMSNorm + SiLU/GELU."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.in_proj = nn.Linear(cfg.entity_dim, cfg.d_model)
        self.type_emb = nn.Embedding(6, cfg.d_model)
        self.register_buffer(
            "token_type_ids",
            torch.tensor(TOKEN_TYPE_IDS[: cfg.entity_count], dtype=torch.long),
            persistent=False,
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
        # Pool [ego, ball, context, masked_mean] -> d_model
        self.pool_proj = nn.Linear(4 * cfg.d_model, cfg.d_model)
        self.pool_act = nn.GELU() if cfg.activation == "gelu" else nn.SiLU()
        self.pool_norm = RMSNorm(cfg.d_model)

    def forward(self, entities: torch.Tensor, entity_mask: torch.Tensor) -> torch.Tensor:
        # entities: [B, E, D_e], entity_mask: [B, E] (uint8 or bool; 1=valid, 0=pad)
        valid = entity_mask.bool()
        x = self.in_proj(entities)
        x = x + self.type_emb(self.token_type_ids).to(x.dtype).unsqueeze(0)
        x = x * valid.unsqueeze(-1).to(x.dtype)

        # Additive key padding bias in input dtype [B, 1, 1, E] (34% faster SDPA than bool mask on Ada/4090)
        attn_bias = torch.where(
            valid,
            torch.zeros((), dtype=x.dtype, device=x.device),
            torch.full((), -1e4, dtype=x.dtype, device=x.device),
        )[:, None, None, :]
        for blk in self.blocks:
            x = blk(x, attn_mask=attn_bias)

        x = self.final_norm(x)

        valid_f = valid.unsqueeze(-1).to(x.dtype)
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
