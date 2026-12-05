from __future__ import annotations

import contextlib
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from rl.config import PPOConfig
from rl.models import (
    ActorCriticEntityTx,
    dormant_neuron_fraction,
    effective_feature_rank,
    evaluate_factored_actions,
    factored_active_axis_mask,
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
        *,
        phi_replay_model: nn.Module | None = None,
        phi_replay_weight: float = 0.0,
        kl_prior_model: ActorCriticEntityTx | None = None,
        step_dt: float = 8.0 / 120.0,
        warmup_origin_step: int = 0,
    ) -> None:
        self.model = model.to(device)
        self.is_factored = bool(getattr(model, "is_factored", False))
        self.cfg = cfg
        self.device = device
        self.is_cuda = device.type == "cuda"
        self.use_bf16 = bool(cfg.use_bf16 and self.is_cuda)
        self.step_dt = float(step_dt)
        self.warmup_origin_step = int(warmup_origin_step)
        self.phi_replay_weight = float(phi_replay_weight)
        self.phi_replay_model: nn.Module | None = None
        if phi_replay_model is not None and self.phi_replay_weight > 0.0:
            self.phi_replay_model = phi_replay_model.to(device).eval()
            for p in self.phi_replay_model.parameters():
                p.requires_grad_(False)
        self.kl_prior_model: ActorCriticEntityTx | None = None
        if kl_prior_model is not None:
            self.kl_prior_model = kl_prior_model.to(device).eval()
            for p in self.kl_prior_model.parameters():
                p.requires_grad_(False)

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

        self._actor_loss_fn = self._raw_actor_loss
        self._actor_loss_prior_fn = self._raw_actor_loss_with_prior
        self._critic_loss_fn = self._raw_critic_loss
        self._critic_eval_fn = self._raw_critic_fwd
        self._gae_fn = compute_two_head_gae
        if cfg.compile_learner and self.is_cuda:
            self._actor_loss_fn = torch.compile(self._raw_actor_loss)
            self._actor_loss_prior_fn = torch.compile(self._raw_actor_loss_with_prior)
            self._critic_loss_fn = torch.compile(self._raw_critic_loss)
            self._critic_eval_fn = torch.compile(self._raw_critic_fwd)

    def _autocast(self):
        if self.use_bf16:
            return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    def _raw_critic_fwd(
        self,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with self._autocast():
            return self.model.critic_values(entities, entity_mask)

    def _raw_critic_loss(
        self,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        tgt_sparse: torch.Tensor,
        tgt_shape: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with self._autocast():
            v_s, v_h = self.model.critic_values(entities, entity_mask)
        loss_vs = F.mse_loss(v_s, tgt_sparse)
        loss_vh = F.mse_loss(v_h, tgt_shape)
        total = self.cfg.v_sparse_coef * loss_vs + self.cfg.v_shape_coef * loss_vh
        return total, loss_vs.detach(), loss_vh.detach()

    def _raw_actor_loss(
        self,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
        actions: torch.Tensor,
        old_log_probs: torch.Tensor,
        advantages: torch.Tensor,
        ent_coef: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        with self._autocast():
            logits = self.model.actor_logits(entities, entity_mask, action_mask)
        if self.is_factored:
            active_mask = factored_active_axis_mask(entities, action_mask)
            new_lp, ent_per, _ = evaluate_factored_actions(logits, actions, active_mask)
            entropy = ent_per.mean()
        else:
            log_probs_all = F.log_softmax(logits, dim=-1)
            new_lp = log_probs_all.gather(1, actions.long().unsqueeze(-1)).squeeze(-1)
            legal = action_mask.bool()
            probs = log_probs_all.exp()
            entropy = -torch.where(legal, probs * log_probs_all, torch.zeros_like(probs)).sum(
                dim=-1
            ).mean()

        log_ratio = (new_lp - old_log_probs).clamp(-20.0, 20.0)
        ratio = log_ratio.exp()
        clip_eps = self.cfg.clip_range
        pg1 = ratio * advantages
        pg2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * advantages
        pg_loss = -torch.min(pg1, pg2).mean()
        actor_loss = pg_loss - ent_coef * entropy

        with torch.no_grad():
            approx_kl = ((ratio - 1.0) - log_ratio).mean()
            clip_frac = ((ratio - 1.0).abs() > clip_eps).float().mean()
        return actor_loss, pg_loss.detach(), entropy.detach(), approx_kl, clip_frac

    def _raw_actor_loss_with_prior(
        self,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
        actions: torch.Tensor,
        old_log_probs: torch.Tensor,
        advantages: torch.Tensor,
        ent_coef: torch.Tensor,
        prior_logits: torch.Tensor,
        kl_prior_coef: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        with self._autocast():
            logits = self.model.actor_logits(entities, entity_mask, action_mask)
        if self.is_factored:
            active_mask = factored_active_axis_mask(entities, action_mask)
            new_lp, ent_per, kl_prior_per = evaluate_factored_actions(
                logits, actions, active_mask, prior_logits29=prior_logits
            )
            entropy = ent_per.mean()
            kl_prior = kl_prior_per.mean()
        else:
            log_probs_all = F.log_softmax(logits, dim=-1)
            prior_lp_all = F.log_softmax(prior_logits, dim=-1)
            new_lp = log_probs_all.gather(1, actions.long().unsqueeze(-1)).squeeze(-1)
            legal = action_mask.bool()
            probs = log_probs_all.exp()
            entropy = -torch.where(legal, probs * log_probs_all, torch.zeros_like(probs)).sum(
                dim=-1
            ).mean()
            prior_p_all = prior_lp_all.exp()
            kl_prior = torch.where(
                legal,
                prior_p_all * (prior_lp_all - log_probs_all).clamp(-100.0, 100.0),
                torch.zeros_like(prior_p_all),
            ).sum(dim=-1).mean()

        log_ratio = (new_lp - old_log_probs).clamp(-20.0, 20.0)
        ratio = log_ratio.exp()
        clip_eps = self.cfg.clip_range
        pg1 = ratio * advantages
        pg2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * advantages
        pg_loss = -torch.min(pg1, pg2).mean()
        actor_loss = pg_loss - ent_coef * entropy + kl_prior_coef * kl_prior

        with torch.no_grad():
            approx_kl = ((ratio - 1.0) - log_ratio).mean()
            clip_frac = ((ratio - 1.0).abs() > clip_eps).float().mean()
        return actor_loss, pg_loss.detach(), entropy.detach(), approx_kl, clip_frac, kl_prior.detach()

    def actor_lr_at(self, timesteps: int) -> float:
        base_lr = float(self.cfg.actor_lr)
        warmup = int(self.cfg.actor_lr_warmup_steps)
        if warmup <= 0:
            return base_lr
        rel_steps = max(0, int(timesteps) - self.warmup_origin_step)
        elapsed = max(0, rel_steps - int(self.cfg.critic_warmup_steps))
        scale = min(1.0, max(0.05, elapsed / float(warmup)))
        return base_lr * scale

    def kl_prior_coef_at(self, timesteps: int) -> float:
        if self.kl_prior_model is None or self.cfg.kl_prior_coef_start <= 0.0:
            return 0.0
        rel_steps = max(0, int(timesteps) - self.warmup_origin_step)
        elapsed = max(0, rel_steps - int(self.cfg.critic_warmup_steps))
        if self.cfg.kl_prior_anneal_steps <= 0:
            return float(self.cfg.kl_prior_coef_start)
        frac = min(1.0, max(0.0, elapsed / float(self.cfg.kl_prior_anneal_steps)))
        return float(
            self.cfg.kl_prior_coef_start
            + frac * (self.cfg.kl_prior_coef_end - self.cfg.kl_prior_coef_start)
        )

    def shape_lambda_at(self, timesteps: int) -> float:
        if self.cfg.shape_lambda_anneal_steps <= 0:
            return float(self.cfg.shape_lambda_start)
        frac = min(1.0, max(0.0, timesteps / float(self.cfg.shape_lambda_anneal_steps)))
        return float(
            self.cfg.shape_lambda_start
            + frac * (self.cfg.shape_lambda_end - self.cfg.shape_lambda_start)
        )

    def gamma_sparse_at(self, timesteps: int) -> float:
        g_start = float(
            self.cfg.gamma_sparse
            if self.cfg.gamma_sparse_start is None
            else self.cfg.gamma_sparse_start
        )
        g_end = float(
            g_start if self.cfg.gamma_sparse_end is None else self.cfg.gamma_sparse_end
        )
        if self.cfg.gamma_sparse_anneal_steps <= 0:
            return g_start
        frac = min(1.0, max(0.0, timesteps / float(self.cfg.gamma_sparse_anneal_steps)))
        return float(g_start + frac * (g_end - g_start))

    def ent_coef_at(self, timesteps: int) -> float:
        e_start = float(
            self.cfg.ent_coef if self.cfg.ent_coef_start is None else self.cfg.ent_coef_start
        )
        e_end = float(e_start if self.cfg.ent_coef_end is None else self.cfg.ent_coef_end)
        if self.cfg.ent_coef_anneal_steps <= 0:
            return e_start
        frac = min(1.0, max(0.0, timesteps / float(self.cfg.ent_coef_anneal_steps)))
        return float(e_start + frac * (e_end - e_start))

    @torch.no_grad()
    def _eval_phi_batched(
        self,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        batch_size: int = 4096,
    ) -> torch.Tensor:
        assert self.phi_replay_model is not None
        n = entities.shape[0]
        out = torch.empty((n,), dtype=torch.float32, device=self.device)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            with self._autocast():
                out[start:end] = self.phi_replay_model(
                    entities[start:end], entity_mask[start:end]
                ).float()
        return out

    @torch.no_grad()
    def _compute_phi_replay_pbrs(
        self,
        slot: RolloutSlot,
        flat_entities: torch.Tensor,
        flat_emask: torch.Tensor,
        batch_size: int,
    ) -> tuple[torch.Tensor, float]:
        """Boundary-aware GPU PBRS: r_phi = gamma_shape * Phi(s') - Phi(s).
        NORMAL (goal) zeroes Phi(s'); TRUNCATED & horizon preserve exact bootstrap potential.
        """
        t_len, p_len = slot.steps, slot.num_players
        phi_cur = self._eval_phi_batched(flat_entities, flat_emask, batch_size=batch_size).view(
            t_len, p_len
        )
        phi_next = torch.empty_like(phi_cur)
        if t_len > 1:
            phi_next[:-1] = phi_cur[1:]
        phi_next[-1] = self._eval_phi_batched(
            slot.horizon_entities, slot.horizon_entity_mask, batch_size=batch_size
        )
        if slot.boot_count > 0:
            n_boot = slot.boot_count
            phi_boot = self._eval_phi_batched(
                slot.boot_entities[:n_boot],
                slot.boot_entity_mask[:n_boot],
                batch_size=batch_size,
            )
            phi_next[slot.boot_t[:n_boot], slot.boot_p[:n_boot]] = phi_boot
        # NORMAL (goal) strictly zeroes successor potential (Ng et al. boundary-aware PBRS)
        phi_next = torch.where(slot.terminals == TERMINAL_NORMAL, torch.zeros_like(phi_next), phi_next)
        r_phi = self.cfg.gamma_shape * phi_next - phi_cur
        return r_phi, float(phi_cur.mean().item())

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
            vs, vh = self._critic_eval_fn(entities[start:end], entity_mask[start:end])
            out[start:end, 0] = vs
            out[start:end, 1] = vh
        return out

    @torch.no_grad()
    def _eval_actor_log_probs_batched(
        self,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
        actions: torch.Tensor,
        batch_size: int = 4096,
    ) -> torch.Tensor:
        """Compute current learner policy log-probs over a rollout for APPO 1-lag rebase."""
        n = entities.shape[0]
        out = torch.empty((n,), dtype=torch.float32, device=self.device)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            mb_e = entities[start:end]
            mb_em = entity_mask[start:end]
            mb_am = action_mask[start:end]
            mb_a = actions[start:end]
            with self._autocast():
                logits = self.model.actor_logits(mb_e, mb_em, mb_am)
            if self.is_factored:
                act_m = factored_active_axis_mask(mb_e, mb_am)
                lp, _, _ = evaluate_factored_actions(logits, mb_a, act_m)
            else:
                log_probs_all = F.log_softmax(logits, dim=-1)
                lp = log_probs_all.gather(1, mb_a.long().unsqueeze(-1)).squeeze(-1)
            out[start:end] = lp.float()
        return out

    def update(
        self,
        slot: RolloutSlot,
        *,
        timesteps: int = 0,
        shape_lambda_override: float | None = None,
        gamma_sparse_override: float | None = None,
        ent_coef_override: float | None = None,
        train_player_mask: torch.Tensor | None = None,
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
        flat_actions = (
            slot.actions.reshape(n_total, slot.action_dim)
            if slot.action_dim > 1
            else slot.actions.reshape(n_total)
        )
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

        # Optional GPU-side learned Phi_replay(s) boundary-aware PBRS into shaping channel
        eff_rewards = slot.rewards
        phi_replay_mean: float | None = None
        phi_replay_pbrs_std: float | None = None
        if self.phi_replay_model is not None and self.phi_replay_weight > 0.0:
            r_phi, phi_replay_mean = self._compute_phi_replay_pbrs(
                slot, flat_entities, flat_emask, eval_bs
            )
            phi_replay_pbrs_std = float(r_phi.std(unbiased=False).item())
            eff_rewards = slot.rewards.clone()
            eff_rewards[..., 1] = eff_rewards[..., 1] + self.phi_replay_weight * r_phi

        # 2) Decoupled 2-head GAE
        cur_gamma_sparse = (
            float(gamma_sparse_override)
            if gamma_sparse_override is not None
            else self.gamma_sparse_at(timesteps)
        )
        advantages_2ch, targets_2ch = self._gae_fn(
            eff_rewards,
            slot.terminals,
            values,
            bootstrap_values,
            gamma_sparse=cur_gamma_sparse,
            gamma_shape=self.cfg.gamma_shape,
            gae_lambda=self.cfg.gae_lambda,
            has_bootstrap=None if (self.cfg.compile_learner and self.is_cuda) else has_bootstrap,
        )

        # Optional player filter (Phase 3 Zoo routing: train ONLY on Main Agent slots, never frozen opponents)
        if train_player_mask is not None:
            p_mask = train_player_mask.to(device=self.device, dtype=torch.bool)
            sel_values = values[:, p_mask, :]
            sel_adv_2ch = advantages_2ch[:, p_mask, :]
            sel_tgt_2ch = targets_2ch[:, p_mask, :]
            train_entities = slot.entities[:, p_mask, :, :].reshape(
                -1, slot.entities.shape[2], slot.entities.shape[3]
            )
            train_emask = slot.entity_mask[:, p_mask, :].reshape(-1, slot.entity_mask.shape[2])
            train_amask = slot.action_mask[:, p_mask, :].reshape(-1, slot.action_mask.shape[2])
            train_actions = (
                slot.actions[:, p_mask, :].reshape(-1, slot.action_dim)
                if slot.action_dim > 1
                else slot.actions[:, p_mask].reshape(-1)
            )
            train_old_lp = slot.log_probs[:, p_mask].reshape(-1)
            n_train = train_entities.shape[0]
        else:
            sel_values = values
            sel_adv_2ch = advantages_2ch
            sel_tgt_2ch = targets_2ch
            train_entities = flat_entities
            train_emask = flat_emask
            train_amask = flat_amask
            train_actions = flat_actions
            train_old_lp = flat_old_lp
            n_train = n_total

        ev_sparse = _explained_variance(
            sel_values[..., 0].reshape(-1), sel_tgt_2ch[..., 0].reshape(-1)
        )
        ev_shape = _explained_variance(
            sel_values[..., 1].reshape(-1), sel_tgt_2ch[..., 1].reshape(-1)
        )

        shape_lambda = (
            float(shape_lambda_override)
            if shape_lambda_override is not None
            else self.shape_lambda_at(timesteps)
        )
        pol_adv = combine_advantages(
            sel_adv_2ch,
            shape_weight=shape_lambda,
            normalize=self.cfg.normalize_advantages,
        ).reshape(n_train)

        flat_tgt_sparse = sel_tgt_2ch[..., 0].reshape(n_train)
        flat_tgt_shape = sel_tgt_2ch[..., 1].reshape(n_train)

        cur_ent_coef = (
            float(ent_coef_override)
            if ent_coef_override is not None
            else self.ent_coef_at(timesteps)
        )
        ent_coef_t = torch.tensor(cur_ent_coef, dtype=torch.float32, device=self.device)
        rel_steps = max(0, int(timesteps) - self.warmup_origin_step)
        actor_frozen = rel_steps < int(self.cfg.critic_warmup_steps)
        cur_actor_lr = 0.0 if actor_frozen else self.actor_lr_at(timesteps)
        if not actor_frozen and self.cfg.actor_lr_warmup_steps > 0:
            for pg in self.actor_optimizer.param_groups:
                pg["lr"] = cur_actor_lr
        cur_kl_prior_coef = 0.0 if actor_frozen else self.kl_prior_coef_at(timesteps)
        kl_prior_coef_t = torch.tensor(cur_kl_prior_coef, dtype=torch.float32, device=self.device)

        # APPO / V-trace 1-lag decoupling: when async_learner=True, slot.log_probs was recorded
        # under behavior policy theta_{k-1} while learner starts at theta_k. Rebasing PPO's trust
        # region to init_lp = log pi(theta_k) and scaling advantages by capped importance weight
        # rho = clip(pi(theta_k)/pi(theta_{k-1}), max=appo_rho_clip) eliminates the ~12-iter 1-lag
        # KL sawtooth and positive pg_loss bias while preserving full 1-lag async GPU overlap.
        behavior_kl = 0.0
        behavior_rho_mean = 1.0
        if (not actor_frozen) and self.cfg.async_learner and self.cfg.appo_rho_clip > 0.0:
            init_lp = self._eval_actor_log_probs_batched(
                train_entities, train_emask, train_amask, train_actions, batch_size=eval_bs
            )
            beh_log_ratio = (init_lp - train_old_lp).clamp(-20.0, 20.0)
            beh_ratio = beh_log_ratio.exp()
            behavior_kl = float(((beh_ratio - 1.0) - beh_log_ratio).mean().item())
            rho = beh_ratio.clamp(max=float(self.cfg.appo_rho_clip))
            behavior_rho_mean = float(rho.mean().item())
            pol_adv = pol_adv * rho
            train_old_lp = init_lp

        # 3) Minibatch PPO epochs (GPU-side shuffle, fused compiled losses, zero mid-epoch host sync)
        mb_size = min(self.cfg.minibatch_size, max(n_train, 1))
        kl_stop_threshold = 1.5 * self.cfg.target_kl if self.cfg.target_kl > 0 else 0.0

        sum_pg_loss = torch.zeros((), dtype=torch.float32, device=self.device)
        sum_entropy = torch.zeros((), dtype=torch.float32, device=self.device)
        sum_kl = torch.zeros((), dtype=torch.float32, device=self.device)
        sum_kl_prior = torch.zeros((), dtype=torch.float32, device=self.device)
        sum_clip_frac = torch.zeros((), dtype=torch.float32, device=self.device)
        sum_vs_loss = torch.zeros((), dtype=torch.float32, device=self.device)
        sum_vh_loss = torch.zeros((), dtype=torch.float32, device=self.device)
        actor_updates = 0
        critic_updates = 0
        actor_stopped = actor_frozen

        for _epoch in range(self.cfg.epochs):
            perm = torch.randperm(n_train, device=self.device)
            epoch_kl_sum = torch.zeros((), dtype=torch.float32, device=self.device)
            epoch_actor_steps = 0

            for start in range(0, n_train, mb_size):
                idx = perm[start : start + mb_size]
                mb_ent = train_entities[idx]
                mb_emask = train_emask[idx]

                # --- Critic update (independent trunk + optimizer; always completes) ---
                self.critic_optimizer.zero_grad(set_to_none=True)
                critic_loss, loss_vs, loss_vh = self._critic_loss_fn(
                    mb_ent, mb_emask, flat_tgt_sparse[idx], flat_tgt_shape[idx]
                )
                critic_loss.backward()
                if self.cfg.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(self.critic_params, self.cfg.max_grad_norm)
                self.critic_optimizer.step()

                sum_vs_loss += loss_vs
                sum_vh_loss += loss_vh
                critic_updates += 1

                # --- Actor update (independent trunk + optimizer; respects critic warmup & KL early-stop) ---
                if actor_stopped:
                    continue

                self.actor_optimizer.zero_grad(set_to_none=True)
                if cur_kl_prior_coef > 0.0 and self.kl_prior_model is not None:
                    with torch.no_grad(), self._autocast():
                        mb_prior_logits = self.kl_prior_model.actor_logits(
                            mb_ent, mb_emask, train_amask[idx]
                        )
                    actor_loss, pg_loss, entropy, approx_kl, clip_frac, kl_prior = (
                        self._actor_loss_prior_fn(
                            mb_ent,
                            mb_emask,
                            train_amask[idx],
                            train_actions[idx],
                            train_old_lp[idx],
                            pol_adv[idx],
                            ent_coef_t,
                            mb_prior_logits,
                            kl_prior_coef_t,
                        )
                    )
                    sum_kl_prior += kl_prior
                else:
                    actor_loss, pg_loss, entropy, approx_kl, clip_frac = self._actor_loss_fn(
                        mb_ent,
                        mb_emask,
                        train_amask[idx],
                        train_actions[idx],
                        train_old_lp[idx],
                        pol_adv[idx],
                        ent_coef_t,
                    )
                actor_loss.backward()
                if self.cfg.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(self.actor_params, self.cfg.max_grad_norm)
                self.actor_optimizer.step()

                sum_pg_loss += pg_loss
                sum_entropy += entropy
                sum_kl += approx_kl
                sum_clip_frac += clip_frac
                actor_updates += 1
                epoch_kl_sum += approx_kl
                epoch_actor_steps += 1

                # Mid-epoch KL guard (checked every 2 minibatches) so a single epoch
                # can never blow through target_kl on an SL-warm-started factored policy.
                if (
                    kl_stop_threshold > 0.0
                    and epoch_actor_steps >= 2
                    and (epoch_actor_steps % 2 == 0)
                    and (epoch_kl_sum.item() / epoch_actor_steps) > kl_stop_threshold
                ):
                    actor_stopped = True

            if (
                not actor_stopped
                and kl_stop_threshold > 0.0
                and epoch_actor_steps > 0
                and (epoch_kl_sum.item() / epoch_actor_steps) > kl_stop_threshold
            ):
                actor_stopped = True

        denom_a = max(actor_updates, 1)
        denom_c = max(critic_updates, 1)

        # Exact goals/min per arena (independent of team_size because TERMINAL_NORMAL marks all arena players)
        goal_step_frac = float((slot.terminals == TERMINAL_NORMAL).float().mean().item())
        goals_per_min = goal_step_frac * (60.0 / max(self.step_dt, 1e-6))

        metrics: dict[str, float] = {
            "ppo/policy_loss": float(sum_pg_loss.item()) / denom_a,
            "ppo/entropy": float(sum_entropy.item()) / denom_a,
            "ppo/ent_coef": cur_ent_coef,
            "ppo/approx_kl": float(sum_kl.item()) / denom_a,
            "ppo/behavior_kl": behavior_kl,
            "ppo/behavior_rho_mean": behavior_rho_mean,
            "ppo/kl_prior": float(sum_kl_prior.item()) / denom_a,
            "ppo/kl_prior_coef": cur_kl_prior_coef,
            "ppo/actor_lr": cur_actor_lr,
            "ppo/actor_frozen": 1.0 if actor_frozen else 0.0,
            "ppo/clip_fraction": float(sum_clip_frac.item()) / denom_a,
            "ppo/kl_early_stopped": 1.0 if (actor_stopped and not actor_frozen) else 0.0,
            "ppo/v_sparse_loss": float(sum_vs_loss.item()) / denom_c,
            "ppo/v_shape_loss": float(sum_vh_loss.item()) / denom_c,
            "ppo/ev_sparse": ev_sparse,
            "ppo/ev_shape": ev_shape,
            "ppo/shape_lambda": shape_lambda,
            "ppo/gamma_sparse": cur_gamma_sparse,
            "ppo/goals_per_min": goals_per_min,
            "ppo/reward_sparse_mean": float(eff_rewards[..., 0].mean().item()),
            "ppo/reward_shape_mean": float(eff_rewards[..., 1].mean().item()),
            "ppo/boot_count": float(slot.boot_count),
            "ppo/update_ms": (time.perf_counter() - t0) * 1000.0,
        }
        if phi_replay_mean is not None:
            metrics["ppo/phi_replay_mean"] = phi_replay_mean
            metrics["ppo/phi_replay_pbrs_std"] = float(phi_replay_pbrs_std or 0.0)

        if compute_plasticity:
            with torch.no_grad(), self._autocast():
                sample_n = min(512, n_train)
                s_ent = train_entities[:sample_n]
                s_mask = train_emask[:sample_n]
                a_feat = self.model.actor_trunk(s_ent, s_mask)
                c_feat = self.model.critic_trunk(s_ent, s_mask)
                metrics["plasticity/actor_effective_rank"] = effective_feature_rank(a_feat)
                metrics["plasticity/actor_dormant_frac"] = dormant_neuron_fraction(a_feat)
                metrics["plasticity/critic_effective_rank"] = effective_feature_rank(c_feat)
                metrics["plasticity/critic_dormant_frac"] = dormant_neuron_fraction(c_feat)

        return metrics
