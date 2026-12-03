from __future__ import annotations

import contextlib
import time
from typing import Any

import torch
import torch.nn.functional as F

from rl.config import PPOConfig
from rl.models import (
    ActorCriticEntityTx,
    dormant_neuron_fraction,
    effective_feature_rank,
)
from rl.ppo.buffer import RolloutSlot
from rl.ppo.gae import (
    TERMINAL_NORMAL,
    combine_advantages,
    compute_two_head_gae,
)


def _explained_variance(y_pred: torch.Tensor, y_true: torch.Tensor) -> float:
    var_y = torch.var(y_true, unbiased=False)
    if var_y.item() < 1e-8:
        return 0.0
    return float(1.0 - torch.var(y_true - y_pred, unbiased=False).item() / var_y.item())


class PPOLearner:
    """Decoupled Actor & Critic 2-head PPO learner with BF16 + optional torch.compile.

    - Separate AdamW optimizers for actor and critic (zero shared trunk).
    - 2-head value decomposition (V_sparse, V_shape) with independent discount factors
      (gamma_sparse, gamma_shape) and policy-only advantage mixing lambda(t).
    - KL early-stop guard and plasticity telemetry (SVD effective feature rank & dormant neurons).
    """

    def __init__(
        self,
        model: ActorCriticEntityTx,
        cfg: PPOConfig,
        device: torch.device,
    ) -> None:
        self.model = model.to(device)
        self.cfg = cfg
        self.device = device
        self.is_cuda = device.type == "cuda"
        self.use_bf16 = bool(cfg.use_bf16 and self.is_cuda)

        self.actor_params = list(self.model.actor_trunk.parameters()) + list(
            self.model.actor_head.parameters()
        )
        self.critic_params = list(self.model.critic_trunk.parameters()) + list(
            self.model.critic_head.parameters()
        )

        opt_kwargs: dict[str, Any] = {
            "eps": cfg.adam_eps,
            "weight_decay": cfg.weight_decay,
        }
        if self.is_cuda:
            opt_kwargs["fused"] = True

        self.actor_optimizer = torch.optim.AdamW(self.actor_params, lr=cfg.actor_lr, **opt_kwargs)
        self.critic_optimizer = torch.optim.AdamW(self.critic_params, lr=cfg.critic_lr, **opt_kwargs)

        self._actor_fwd = self._raw_actor_fwd
        self._critic_fwd = self._raw_critic_fwd
        if cfg.compile_learner and self.is_cuda:
            self._actor_fwd = torch.compile(self._raw_actor_fwd)
            self._critic_fwd = torch.compile(self._raw_critic_fwd)

    def _autocast(self):
        if self.use_bf16:
            return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    def _raw_actor_fwd(
        self,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> torch.Tensor:
        with self._autocast():
            return self.model.actor_logits(entities, entity_mask, action_mask)

    def _raw_critic_fwd(
        self,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with self._autocast():
            return self.model.critic_values(entities, entity_mask)

    def shape_lambda_at(self, timesteps: int) -> float:
        if self.cfg.shape_lambda_anneal_steps <= 0:
            return float(self.cfg.shape_lambda_start)
        frac = min(1.0, max(0.0, timesteps / float(self.cfg.shape_lambda_anneal_steps)))
        return float(
            self.cfg.shape_lambda_start
            + frac * (self.cfg.shape_lambda_end - self.cfg.shape_lambda_start)
        )

    @torch.no_grad()
    def _eval_critic_batched(
        self,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        batch_size: int = 4096,
    ) -> torch.Tensor:
        n = entities.shape[0]
        out = torch.empty((n, 2), dtype=torch.float32, device=self.device)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            vs, vh = self._critic_fwd(entities[start:end], entity_mask[start:end])
            out[start:end, 0] = vs
            out[start:end, 1] = vh
        return out

    def update(
        self,
        slot: RolloutSlot,
        *,
        timesteps: int = 0,
        shape_lambda_override: float | None = None,
        compute_plasticity: bool = False,
    ) -> dict[str, float]:
        t0 = time.perf_counter()
        self.model.train()

        t_len, p_len = slot.steps, slot.num_players
        n_total = t_len * p_len
        eval_bs = min(max(self.cfg.minibatch_size, 1024), n_total)

        # 1) Evaluate critic on rollout states, horizon states, and compact truncated bootstrap states.
        flat_entities = slot.entities.reshape(n_total, slot.entities.shape[2], slot.entities.shape[3])
        flat_emask = slot.entity_mask.reshape(n_total, slot.entity_mask.shape[2])
        flat_amask = slot.action_mask.reshape(n_total, slot.action_mask.shape[2])
        flat_actions = slot.actions.reshape(n_total)
        flat_old_lp = slot.log_probs.reshape(n_total)

        values = self._eval_critic_batched(flat_entities, flat_emask, batch_size=eval_bs).view(
            t_len, p_len, 2
        )

        bootstrap_values = torch.zeros((t_len, p_len, 2), dtype=torch.float32, device=self.device)
        has_bootstrap = torch.zeros((t_len, p_len), dtype=torch.bool, device=self.device)

        # Horizon bootstrap at t = T - 1 for all non-NORMAL players
        horizon_vals = self._eval_critic_batched(
            slot.horizon_entities, slot.horizon_entity_mask, batch_size=eval_bs
        )
        non_normal_last = slot.terminals[-1] != TERMINAL_NORMAL
        bootstrap_values[-1] = horizon_vals
        has_bootstrap[-1] = non_normal_last

        # Truncation bootstrap (overwrites t = T - 1 if the final row itself truncated!)
        if slot.boot_count > 0:
            n_boot = slot.boot_count
            boot_vals = self._eval_critic_batched(
                slot.boot_entities[:n_boot],
                slot.boot_entity_mask[:n_boot],
                batch_size=eval_bs,
            )
            bt = slot.boot_t[:n_boot]
            bp = slot.boot_p[:n_boot]
            bootstrap_values[bt, bp] = boot_vals
            has_bootstrap[bt, bp] = True

        # 2) Decoupled 2-head GAE
        advantages_2ch, targets_2ch = compute_two_head_gae(
            slot.rewards,
            slot.terminals,
            values,
            bootstrap_values,
            gamma_sparse=self.cfg.gamma_sparse,
            gamma_shape=self.cfg.gamma_shape,
            gae_lambda=self.cfg.gae_lambda,
            has_bootstrap=has_bootstrap,
        )

        ev_sparse = _explained_variance(values[..., 0].reshape(-1), targets_2ch[..., 0].reshape(-1))
        ev_shape = _explained_variance(values[..., 1].reshape(-1), targets_2ch[..., 1].reshape(-1))

        shape_lambda = (
            float(shape_lambda_override)
            if shape_lambda_override is not None
            else self.shape_lambda_at(timesteps)
        )
        pol_adv = combine_advantages(
            advantages_2ch,
            shape_weight=shape_lambda,
            normalize=self.cfg.normalize_advantages,
        ).reshape(n_total)

        flat_tgt_sparse = targets_2ch[..., 0].reshape(n_total)
        flat_tgt_shape = targets_2ch[..., 1].reshape(n_total)

        # 3) Minibatch PPO epochs (GPU-side shuffle, independent actor & critic updates)
        mb_size = min(self.cfg.minibatch_size, n_total)
        clip_eps = self.cfg.clip_range
        kl_stop_threshold = 1.5 * self.cfg.target_kl if self.cfg.target_kl > 0 else 0.0

        sum_pg_loss = 0.0
        sum_entropy = 0.0
        sum_kl = 0.0
        sum_clip_frac = 0.0
        sum_vs_loss = 0.0
        sum_vh_loss = 0.0
        actor_updates = 0
        critic_updates = 0
        actor_stopped = False

        for _epoch in range(self.cfg.epochs):
            perm = torch.randperm(n_total, device=self.device)
            epoch_kl_sum = 0.0
            epoch_actor_steps = 0

            for start in range(0, n_total, mb_size):
                idx = perm[start : start + mb_size]
                mb_ent = flat_entities[idx]
                mb_emask = flat_emask[idx]

                # --- Critic update (independent trunk + optimizer; always completes) ---
                self.critic_optimizer.zero_grad(set_to_none=True)
                v_s, v_h = self._critic_fwd(mb_ent, mb_emask)
                loss_vs = F.mse_loss(v_s, flat_tgt_sparse[idx])
                loss_vh = F.mse_loss(v_h, flat_tgt_shape[idx])
                critic_loss = self.cfg.v_sparse_coef * loss_vs + self.cfg.v_shape_coef * loss_vh
                critic_loss.backward()
                if self.cfg.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(self.critic_params, self.cfg.max_grad_norm)
                self.critic_optimizer.step()

                sum_vs_loss += float(loss_vs.item())
                sum_vh_loss += float(loss_vh.item())
                critic_updates += 1

                # --- Actor update (independent trunk + optimizer; respects KL early-stop) ---
                if actor_stopped:
                    continue

                mb_amask = flat_amask[idx]
                mb_act = flat_actions[idx].long()
                mb_old_lp = flat_old_lp[idx]
                mb_adv = pol_adv[idx]

                self.actor_optimizer.zero_grad(set_to_none=True)
                logits = self._actor_fwd(mb_ent, mb_emask, mb_amask)
                log_probs_all = F.log_softmax(logits, dim=-1)
                new_lp = log_probs_all.gather(1, mb_act.unsqueeze(-1)).squeeze(-1)

                # Safe masked entropy (avoids 0 * -inf = NaN on illegal actions)
                legal = mb_amask.bool()
                probs = log_probs_all.exp()
                entropy = -torch.where(legal, probs * log_probs_all, torch.zeros_like(probs)).sum(
                    dim=-1
                ).mean()

                log_ratio = (new_lp - mb_old_lp).clamp(-20.0, 20.0)
                ratio = log_ratio.exp()
                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean()
                    clip_frac = ((ratio - 1.0).abs() > clip_eps).float().mean()

                pg1 = ratio * mb_adv
                pg2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * mb_adv
                pg_loss = -torch.min(pg1, pg2).mean()
                actor_loss = pg_loss - self.cfg.ent_coef * entropy
                actor_loss.backward()
                if self.cfg.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(self.actor_params, self.cfg.max_grad_norm)
                self.actor_optimizer.step()

                kl_val = float(approx_kl.item())
                sum_pg_loss += float(pg_loss.item())
                sum_entropy += float(entropy.item())
                sum_kl += kl_val
                sum_clip_frac += float(clip_frac.item())
                actor_updates += 1
                epoch_kl_sum += kl_val
                epoch_actor_steps += 1

            if (
                not actor_stopped
                and kl_stop_threshold > 0.0
                and epoch_actor_steps > 0
                and (epoch_kl_sum / epoch_actor_steps) > kl_stop_threshold
            ):
                actor_stopped = True

        denom_a = max(actor_updates, 1)
        denom_c = max(critic_updates, 1)

        metrics: dict[str, float] = {
            "ppo/policy_loss": sum_pg_loss / denom_a,
            "ppo/entropy": sum_entropy / denom_a,
            "ppo/approx_kl": sum_kl / denom_a,
            "ppo/clip_fraction": sum_clip_frac / denom_a,
            "ppo/kl_early_stopped": 1.0 if actor_stopped else 0.0,
            "ppo/v_sparse_loss": sum_vs_loss / denom_c,
            "ppo/v_shape_loss": sum_vh_loss / denom_c,
            "ppo/ev_sparse": ev_sparse,
            "ppo/ev_shape": ev_shape,
            "ppo/shape_lambda": shape_lambda,
            "ppo/reward_sparse_mean": float(slot.rewards[..., 0].mean().item()),
            "ppo/reward_shape_mean": float(slot.rewards[..., 1].mean().item()),
            "ppo/boot_count": float(slot.boot_count),
            "ppo/update_ms": (time.perf_counter() - t0) * 1000.0,
        }

        if compute_plasticity:
            with torch.no_grad(), self._autocast():
                sample_n = min(512, n_total)
                s_ent = flat_entities[:sample_n]
                s_mask = flat_emask[:sample_n]
                a_feat = self.model.actor_trunk(s_ent, s_mask)
                c_feat = self.model.critic_trunk(s_ent, s_mask)
                metrics["plasticity/actor_effective_rank"] = effective_feature_rank(a_feat)
                metrics["plasticity/actor_dormant_frac"] = dormant_neuron_fraction(a_feat)
                metrics["plasticity/critic_effective_rank"] = effective_feature_rank(c_feat)
                metrics["plasticity/critic_dormant_frac"] = dormant_neuron_fraction(c_feat)

        return metrics
