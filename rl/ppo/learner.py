from __future__ import annotations

import contextlib
import gc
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
from rl.models.diagnostics import ffn_dormant_neuron_fraction, recycle_dormant_ffn_neurons
from rl.models.entity_tx import NUM_DYNAMIC_TOKENS, PAD_FEATURE_DIM, compute_x_mirror_mask
from rl.models.heads import (
    HLGaussTwoHeadCritic,
    NEG_INF_MASK_VALUE,
    _logits29_to_padded8x5,
    extract_spatial_physics_targets,
)
from rl.ppo.buffer import RolloutSlot
from rl.ppo.gae import (
    TERMINAL_NORMAL,
    combine_advantages,
    compute_two_head_gae,
)


def actor_alive_mask(entities: torch.Tensor) -> torch.Tensor:
    """Return float32 mask (1.0 alive or pre-respawn, 0.0 demoed with timer > 0.126s).

    While a car is demolished (3.0s / ~45 steps), RocketSim ignores control inputs so
    actor PG/entropy/KL updates on those frames are pure exogenous noise. Leaving the
    final 1-2 pre-respawn steps active (`demo_respawn_timer/3.0 <= 0.042`, i.e. <= 0.126s)
    preserves action preparation for `action_delay=7, tick_skip=8`.
    Critic loss and GAE stay 100% active on demoed frames so V(s_demoed, tau) learns demo cost.
    """
    is_demoed = entities[..., 0, 21] > 0.5
    waiting_respawn = entities[..., 0, 22] > 0.042
    return (~(is_demoed & waiting_respawn)).to(dtype=torch.float32)


def _demo_masked_actor_weights(mb_weights: torch.Tensor, entities: torch.Tensor) -> torch.Tensor:
    """Apply demolition actor-mask to `mb_weights` while preserving microbatch weight sum."""
    w_base = mb_weights.float()
    w_raw = w_base * actor_alive_mask(entities)
    w_sum = w_raw.sum()
    target_sum = w_base.sum()
    return torch.where(
        w_sum > 1e-8,
        w_raw * (target_sum / w_sum.clamp_min(1e-8)),
        torch.zeros_like(w_raw),
    )


def _explained_variance_t(y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
    """Pure tensor explained variance (zero GPU-CPU host sync)."""
    var_y = torch.var(y_true, unbiased=False)
    var_diff = torch.var(y_true - y_pred, unbiased=False)
    return torch.where(var_y < 1e-8, torch.zeros_like(var_y), 1.0 - var_diff / var_y.clamp_min(1e-8))


def _pad_to_batch(t: torch.Tensor, target_bs: int) -> torch.Tensor:
    """Pad dim 0 of `t` from `rem` to `target_bs` by zero-padding (or repeating row 0 for masks)."""
    rem = t.shape[0]
    if rem == target_bs:
        return t
    pad_n = target_bs - rem
    pad_shape = (pad_n,) + tuple(t.shape[1:])
    pad_t = torch.zeros(pad_shape, dtype=t.dtype, device=t.device)
    return torch.cat([t, pad_t], dim=0)


@torch.no_grad()
def compute_katago_aux_targets(
    entities: torch.Tensor,
    entity_mask: torch.Tensor,
    terminals: torch.Tensor,
    *,
    lookahead_steps: int = 15,
    equivariant_x_mirror: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute right-censored KataGo physical short-horizon targets at `t + Delta`.

    - Future ball `(pos.xyz, vel.xyz)` at `t + Delta` (6 dims from slot 1, dims `[0..2, 6..8]`).
      When `equivariant_x_mirror=True`, applies exact `compute_x_mirror_mask(s_t)` sign-flip
      to future `(ball_pos.x, ball_vel.x)` so predictions from the X-mirror-invariant critic
      trunk are mathematically exact under X-reflection.
    - Future team boost-control delta `mean(own_boost) - mean(opp_boost)` at `t + Delta`
      (1 dim from car slots `[0,2,3]` vs `[4,5,6]`, feature `18`, masked by `entity_mask[t+Delta]`,
      inherently X-mirror invariant).
    - Right-censoring mask `valid_mask[t, p] == 1.0` iff `t + Delta < T` AND no step `k` in
      `[t, t + Delta - 1]` has `terminals[k] != 0` (zero cross-episode leakage).
    """
    t_len, p_len = int(entities.shape[0]), int(entities.shape[1])
    delta = int(lookahead_steps)
    dev = entities.device
    tgt_ball6 = torch.zeros((t_len, p_len, 6), dtype=torch.float32, device=dev)
    tgt_boost1 = torch.zeros((t_len, p_len), dtype=torch.float32, device=dev)
    valid_mask = torch.zeros((t_len, p_len), dtype=torch.float32, device=dev)
    if delta <= 0 or delta >= t_len or p_len <= 0:
        return tgt_ball6, tgt_boost1, valid_mask

    done_i = (terminals != 0).to(dtype=torch.int32)
    cs = torch.zeros((t_len + 1, p_len), dtype=torch.int32, device=dev)
    cs[1:] = done_i.cumsum(dim=0)
    n_span = t_len - delta
    valid_slice = ((cs[delta:t_len] - cs[:n_span]) == 0).to(dtype=torch.float32)
    valid_mask[:n_span] = valid_slice

    fut_ent = entities[delta:t_len]
    fut_ball6 = torch.cat(
        [fut_ent[:, :, 1, 0:3].float(), fut_ent[:, :, 1, 6:9].float()],
        dim=-1,
    )
    if equivariant_x_mirror:
        cur_ent_flat = entities[:n_span].reshape(n_span * p_len, entities.shape[2], entities.shape[3])
        flip_t = compute_x_mirror_mask(cur_ent_flat).view(n_span, p_len)
        sgn = torch.where(flip_t, -1.0, 1.0).to(dtype=torch.float32)
        fut_ball6[..., 0] = fut_ball6[..., 0] * sgn
        fut_ball6[..., 3] = fut_ball6[..., 3] * sgn
    tgt_ball6[:n_span] = fut_ball6 * valid_slice.unsqueeze(-1)

    fut_emask = entity_mask[delta:t_len]
    own_m = (fut_emask[:, :, (0, 2, 3)] > 0).to(dtype=torch.float32)
    opp_m = (fut_emask[:, :, (4, 5, 6)] > 0).to(dtype=torch.float32)
    own_b = (fut_ent[:, :, (0, 2, 3), 18].float() * own_m).sum(dim=-1) / own_m.sum(dim=-1).clamp_min(1.0)
    opp_b = (fut_ent[:, :, (4, 5, 6), 18].float() * opp_m).sum(dim=-1) / opp_m.sum(dim=-1).clamp_min(1.0)
    tgt_boost1[:n_span] = (own_b - opp_b) * valid_slice
    return tgt_ball6, tgt_boost1, valid_mask


class PPOLearner:
    """Decoupled Actor & Critic 2-head PPO learner with BF16 + static-shape torch.compile.

    - Separate AdamW optimizers for actor and critic (zero shared trunk).
    - 2-head value decomposition (V_sparse, V_shape) with independent discount factors
      (gamma_sparse, gamma_shape) and policy-only advantage mixing lambda(t).
    - Static-shape compiled critic eval, APPO init_lp eval, and PPO minibatch losses
      (tail-masked padding eliminates symbolic dynamic-shape recompilations/degradation).
    - Single-kernel Triton GAE on CUDA, 1-check-lag async KL early-stop guard, and single
      batched scalar sync at end of update (eliminates mid-update GPU-CPU stalls).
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
        kickstart_models: dict[str, ActorCriticEntityTx] | None = None,
        kickstart_mode_weights: dict[str, list[tuple[str, float]]] | None = None,
        step_dt: float = 8.0 / 120.0,
        warmup_origin_step: int = 0,
        exit_buffer: Any | None = None,
        exit_aux_kl_lambda: float = 0.0,
        exit_aux_batch_size: int = 512,
        exit_aux_decay_with_age: bool = True,
    ) -> None:
        self.model = model.to(device)
        self.is_factored = bool(getattr(model, "is_factored", False))
        self._is_hl_gauss_critic = isinstance(self.model.critic_head, HLGaussTwoHeadCritic)
        self._aux_critic_enabled = bool(
            self._is_hl_gauss_critic and getattr(self.model.critic_head, "aux_critic_enabled", False)
        )
        self._aux_gamma_short = float(getattr(cfg, "aux_gamma_short", 0.985))
        self._aux_gamma_long = float(getattr(cfg, "aux_gamma_long", 0.999))
        self._aux_lookahead_steps = int(getattr(cfg, "aux_lookahead_steps", 15))
        self._aux_gamma_coef = float(getattr(cfg, "aux_gamma_coef", 0.25))
        self._aux_ball_coef = float(getattr(cfg, "aux_ball_coef", 0.50))
        self._aux_boost_coef = float(getattr(cfg, "aux_boost_coef", 0.25))
        self._critic_max_grad_norm = (
            float(cfg.max_grad_norm)
            if getattr(cfg, "critic_max_grad_norm", None) is None
            else float(cfg.critic_max_grad_norm)
        )
        self._update_count = 0
        self.cfg = cfg
        self.device = device
        self.is_cuda = device.type == "cuda"
        self.use_bf16 = bool(cfg.use_bf16 and self.is_cuda)
        self.step_dt = float(step_dt)
        self.warmup_origin_step = int(warmup_origin_step)
        self._exit_buffer = exit_buffer
        self._exit_aux_kl_lambda = float(exit_aux_kl_lambda)
        self._exit_aux_batch_size = max(1, int(exit_aux_batch_size))
        self._exit_aux_decay_with_age = bool(exit_aux_decay_with_age)
        self._exit_aux_active = bool(
            exit_buffer is not None and self._exit_aux_kl_lambda > 0.0
        )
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
        kl_dir = str(getattr(cfg, "kl_prior_direction", "forward") or "forward").strip().lower()
        if kl_dir not in ("forward", "reverse"):
            raise ValueError(f"ppo.kl_prior_direction must be 'forward' or 'reverse', got {kl_dir!r}")
        self._kl_prior_direction = kl_dir
        ema_tau = float(getattr(cfg, "kl_prior_ema_tau", 0.0) or 0.0)
        if not (0.0 <= ema_tau <= 1.0):
            raise ValueError(f"ppo.kl_prior_ema_tau must be in [0.0, 1.0], got {ema_tau}")
        self._kl_prior_ema_tau = ema_tau
        raw_ema_iv = getattr(cfg, "kl_prior_ema_interval_iters", 1)
        ema_iv = 1 if raw_ema_iv is None else int(raw_ema_iv)
        if ema_iv < 1:
            raise ValueError(f"ppo.kl_prior_ema_interval_iters must be >= 1, got {ema_iv}")
        self._kl_prior_ema_interval_iters = ema_iv

        ks_temp = float(getattr(cfg, "kickstart_temperature", 1.0) or 1.0)
        if ks_temp <= 0.0:
            raise ValueError(f"ppo.kickstart_temperature must be > 0, got {ks_temp}")
        self._kickstart_temp = ks_temp
        self.kickstart_models: dict[str, ActorCriticEntityTx] = {}
        if kickstart_models:
            for k, m in kickstart_models.items():
                frozen = m.to(device).eval()
                for p in frozen.parameters():
                    p.requires_grad_(False)
                self.kickstart_models[str(k)] = frozen
        self.kickstart_mode_weights: dict[str, list[tuple[str, float]]] = dict(
            kickstart_mode_weights or {}
        )
        ks_start = float(getattr(cfg, "kickstart_coef_start", 0.0) or 0.0)
        ks_end = float(getattr(cfg, "kickstart_coef_end", 0.0) or 0.0)
        self._kickstart_enabled = bool(
            self.kickstart_models and self.kickstart_mode_weights and max(ks_start, ks_end) > 0.0
        )
        if self._kickstart_enabled and self.is_factored:
            raise NotImplementedError("ppo.kickstart_teachers currently supports discrete90 action space only")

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
            opt_kwargs["capturable"] = True
            self._actor_lr_buf = torch.tensor(float(cfg.actor_lr), dtype=torch.float32, device=self.device)
            self._critic_lr_buf = torch.tensor(float(cfg.critic_lr), dtype=torch.float32, device=self.device)
            actor_lr_init: float | torch.Tensor = self._actor_lr_buf
            critic_lr_init: float | torch.Tensor = self._critic_lr_buf
        else:
            self._actor_lr_buf = None
            self._critic_lr_buf = None
            actor_lr_init = float(cfg.actor_lr)
            critic_lr_init = float(cfg.critic_lr)

        critic_wd = (
            float(cfg.weight_decay)
            if getattr(cfg, "critic_weight_decay", None) is None
            else float(cfg.critic_weight_decay)
        )
        critic_opt_kwargs = dict(opt_kwargs)
        critic_opt_kwargs["weight_decay"] = critic_wd
        self.actor_optimizer = torch.optim.AdamW(self.actor_params, lr=actor_lr_init, **opt_kwargs)
        self.critic_optimizer = torch.optim.AdamW(self.critic_params, lr=critic_lr_init, **critic_opt_kwargs)

        # Optional Dual-Network PPG Auxiliary Phase (Cobbe et al., ICML 2021; 100% inert when False)
        self._ppg_aux_enabled = bool(getattr(cfg, "ppg_aux_enabled", False))
        self._ppg_n_pi = max(1, int(getattr(cfg, "ppg_n_pi", 32)))
        self._ppg_e_aux = max(1, int(getattr(cfg, "ppg_e_aux", 4)))
        self._ppg_beta_clone = float(getattr(cfg, "ppg_beta_clone", 1.0))
        self._ppg_samples_per_iter = max(1, int(getattr(cfg, "ppg_samples_per_iter", 4096)))
        self._ppg_aux_minibatch_size = max(1, int(getattr(cfg, "ppg_aux_minibatch_size", 4096)))
        self._ppg_aux_head_lr = float(getattr(cfg, "ppg_aux_head_lr", 3.0e-4))
        self._ppg_aux_max_grad_norm = float(getattr(cfg, "ppg_aux_max_grad_norm", 0.5))
        self._ppg_buffer: list[dict[str, torch.Tensor | None]] = []
        self._ppg_phases_completed = 0
        self.ppg_aux_optimizer: torch.optim.Optimizer | None = None
        if self._ppg_aux_enabled:
            if self.is_factored:
                raise NotImplementedError("Dual-Network PPG currently supports discrete90 action space only")
            if self.model.actor_aux_value_head is None:
                raise ValueError(
                    "PPOConfig.ppg_aux_enabled=True requires ModelConfig.ppg_aux_enabled=True "
                    "(model.actor_aux_value_head is None)"
                )
            ppg_head_params = list(self.model.actor_aux_value_head.parameters())
            self._ppg_all_params = list(self.actor_params) + ppg_head_params
            self.ppg_aux_optimizer = torch.optim.AdamW(
                [
                    {"params": list(self.actor_params), "lr": float(cfg.actor_lr)},
                    {"params": ppg_head_params, "lr": self._ppg_aux_head_lr},
                ],
                eps=cfg.adam_eps,
                weight_decay=cfg.weight_decay,
            )

        # Safe Eased-On Actor Spatial Physics Aux Phase (Stage 3.3; 100% inert when False)
        self._spatial_aux_enabled = bool(getattr(cfg, "spatial_aux_enabled", False))
        self._spatial_aux_n_pi = max(1, int(getattr(cfg, "spatial_aux_n_pi", 8)))
        self._spatial_aux_e_aux = max(1, int(getattr(cfg, "spatial_aux_e_aux", 2)))
        self._spatial_aux_samples_per_iter = max(
            1, int(getattr(cfg, "spatial_aux_samples_per_iter", 1024))
        )
        self._spatial_aux_minibatch_size = max(
            1, int(getattr(cfg, "spatial_aux_minibatch_size", 2048))
        )
        self._spatial_aux_head_warmup_steps = max(
            0, int(getattr(cfg, "spatial_aux_head_warmup_steps", 200_000_000))
        )
        self._spatial_aux_ramp_steps = max(
            0, int(getattr(cfg, "spatial_aux_ramp_steps", 600_000_000))
        )
        self._spatial_aux_coef = float(getattr(cfg, "spatial_aux_coef", 0.08))
        self._spatial_aux_beta_clone = float(getattr(cfg, "spatial_aux_beta_clone", 1.5))
        self._spatial_aux_head_lr = float(getattr(cfg, "spatial_aux_head_lr", 3.0e-4))
        self._spatial_aux_max_grad_norm = float(getattr(cfg, "spatial_aux_max_grad_norm", 0.5))
        self._spatial_aux_buffer: list[dict[str, torch.Tensor | None]] = []
        self._spatial_aux_phases_completed = 0
        self.spatial_aux_optimizer: torch.optim.Optimizer | None = None
        if self._spatial_aux_enabled:
            if self.model.actor_aux_spatial_head is None:
                raise ValueError(
                    "PPOConfig.spatial_aux_enabled=True requires ModelConfig.actor_spatial_aux_enabled=True "
                    "(model.actor_aux_spatial_head is None)"
                )
            s_head_params = list(self.model.actor_aux_spatial_head.parameters())
            self._spatial_aux_all_params = list(self.actor_params) + s_head_params
            self._spatial_aux_head_params = s_head_params
            self.spatial_aux_optimizer = torch.optim.AdamW(
                [
                    {"params": list(self.actor_params), "lr": float(cfg.actor_lr)},
                    {"params": s_head_params, "lr": self._spatial_aux_head_lr},
                ],
                eps=cfg.adam_eps,
                weight_decay=cfg.weight_decay,
            )

        self._actor_loss_fn = self._raw_actor_loss
        self._actor_loss_prior_fn = self._raw_actor_loss_with_prior
        self._actor_loss_magnet_fn = self._raw_actor_loss_with_magnet
        self._actor_loss_ks_fn = self._raw_actor_loss_with_ks
        self._actor_loss_prior_ks_fn = self._raw_actor_loss_with_prior_ks
        self._actor_loss_magnet_ks_fn = self._raw_actor_loss_with_magnet_ks
        self._critic_loss_fn = self._raw_critic_loss
        self._critic_loss_aux_fn = self._raw_critic_loss_aux
        self._critic_eval_fn = self._raw_critic_fwd
        self._critic_multi_eval_fn = self._raw_critic_multi_fwd
        self._actor_lp_eval_fn = self._raw_actor_lp_fwd
        self._actor_ent_eval_fn = self._raw_actor_entropy_fwd
        self._gae_fn = compute_two_head_gae
        self._compile_mode = str(getattr(cfg, "compile_learner_mode", "default") or "default")
        self._compile_learner = bool(cfg.compile_learner and self.is_cuda)
        c_kw: dict[str, Any] = {}
        if self._compile_learner:
            if self._compile_mode != "default":
                c_kw["mode"] = self._compile_mode
            self._actor_loss_fn = torch.compile(self._raw_actor_loss, **c_kw)
            self._actor_loss_prior_fn = torch.compile(self._raw_actor_loss_with_prior, **c_kw)
            if self.kl_prior_model is not None:
                self._actor_loss_magnet_fn = torch.compile(self._raw_actor_loss_with_magnet, **c_kw)
            if self._kickstart_enabled:
                self._actor_loss_ks_fn = torch.compile(self._raw_actor_loss_with_ks, **c_kw)
                self._actor_loss_prior_ks_fn = torch.compile(self._raw_actor_loss_with_prior_ks, **c_kw)
                if self.kl_prior_model is not None:
                    self._actor_loss_magnet_ks_fn = torch.compile(self._raw_actor_loss_with_magnet_ks, **c_kw)
            if self._aux_critic_enabled:
                self._critic_loss_aux_fn = torch.compile(self._raw_critic_loss_aux, **c_kw)
                self._critic_multi_eval_fn = torch.compile(self._raw_critic_multi_fwd, **c_kw)
            else:
                self._critic_loss_fn = torch.compile(self._raw_critic_loss, **c_kw)
                self._critic_eval_fn = torch.compile(self._raw_critic_fwd, **c_kw)
            self._actor_lp_eval_fn = torch.compile(self._raw_actor_lp_fwd, **c_kw)

        # Optional PPO-phase ExIt auxiliary forward-KL (100% inert when inactive: zero allocs/compiles)
        self._lambda_exit_buf: torch.Tensor | None = None
        self._exit_aux_kl_fn = None
        self._factored8_kl_fn = None
        self._discrete90_kl_fn = None
        self._exit_bins90_t: torch.Tensor | None = None
        if self._exit_aux_active:
            from rl.distill.losses import (
                discrete90_forward_kl_per_sample,
                factored8_forward_kl_per_sample,
            )

            self._factored8_kl_fn = factored8_forward_kl_per_sample
            self._discrete90_kl_fn = discrete90_forward_kl_per_sample
            if self.is_factored and int(getattr(exit_buffer, "target_dim", 29)) == 90:
                from rl.distill.teachers import BINS_90_TO_8

                # Device-resident [8, 90] table avoids CPU->GPU copy inside CUDA-graph capture
                self._exit_bins90_t = BINS_90_TO_8.t().contiguous().to(self.device)
            self._lambda_exit_buf = torch.zeros((), dtype=torch.float32, device=self.device)
            if self._compile_learner:
                c_kw_exit = dict(c_kw)
                c_kw_exit["dynamic"] = False
                self._exit_aux_kl_fn = torch.compile(self._raw_exit_aux_kl_loss, **c_kw_exit)
            else:
                self._exit_aux_kl_fn = self._raw_exit_aux_kl_loss

        # Reusable 0-d GPU scalar buffers (avoids repeated tiny H2D allocs)
        self._ent_coef_buf = torch.zeros((), dtype=torch.float32, device=self.device)
        self._kl_prior_coef_buf = torch.zeros((), dtype=torch.float32, device=self.device)
        self._ks_coef_buf = torch.zeros((), dtype=torch.float32, device=self.device)
        # Double-buffered pinned CPU scalars + events for non-blocking 1-check-lag mid-epoch KL guard
        if self.is_cuda:
            self._kl_host_buf = torch.zeros((2,), dtype=torch.float32, pin_memory=True)
            self._kl_events = [torch.cuda.Event(), torch.cuda.Event()]
        else:
            self._kl_host_buf = None
            self._kl_events = None
        # Cache for static full-minibatch weight vector
        self._cached_full_w: tuple[int, torch.Tensor] | None = None
        # Static CUDA-graphed learner minibatch state (Rank 6a: fwd+bwd+clip+fused AdamW in 1 launch)
        self._use_step_graphs = bool(getattr(cfg, "use_learner_cuda_graph", True) and self.is_cuda)
        self._step_graph_state: dict[str, Any] | None = None
        self._fallback_graph_stream: torch.cuda.Stream | None = None

    @torch.no_grad()
    def reset_actor_momentum_inplace(self) -> None:
        """Zero Adam first-moment (`exp_avg`) on actor params in-place, preserving `exp_avg_sq`
        and tensor storage addresses so captured learner CUDA graphs remain valid."""
        for p in self.actor_params:
            st = self.actor_optimizer.state.get(p)
            if st is not None and "exp_avg" in st:
                st["exp_avg"].zero_()

    @torch.no_grad()
    def update_kl_prior_ema_inplace(self, tau: float) -> None:
        """In-place Polyak EMA update of moving magnet actor weights: theta_rho <- (1-tau)*theta_rho + tau*theta_pi.

        Strictly mutates parameter tensors in-place so captured CUDA graphs preserve valid `.data_ptr()`.
        """
        if self.kl_prior_model is None or tau <= 0.0:
            return
        t = min(1.0, max(0.0, float(tau)))
        for src_mod, dst_mod in (
            (self.model.actor_trunk, self.kl_prior_model.actor_trunk),
            (self.model.actor_head, self.kl_prior_model.actor_head),
        ):
            for p_src, p_dst in zip(src_mod.parameters(), dst_mod.parameters(), strict=True):
                if t >= 1.0:
                    p_dst.data.copy_(p_src.data.to(dtype=p_dst.dtype))
                else:
                    p_dst.data.lerp_(p_src.data.to(dtype=p_dst.dtype), t)
            for b_src, b_dst in zip(src_mod.buffers(), dst_mod.buffers(), strict=True):
                b_dst.copy_(b_src.to(dtype=b_dst.dtype))

    def kl_prior_actor_state_dict(self) -> dict[str, dict[str, torch.Tensor]] | None:
        """CPU snapshot of moving-magnet actor weights for crash-safe checkpoint persistence."""
        if self.kl_prior_model is None:
            return None
        return {
            "actor_trunk": {
                k: v.detach().to("cpu", copy=True)
                for k, v in self.kl_prior_model.actor_trunk.state_dict().items()
            },
            "actor_head": {
                k: v.detach().to("cpu", copy=True)
                for k, v in self.kl_prior_model.actor_head.state_dict().items()
            },
        }

    @torch.no_grad()
    def load_kl_prior_actor_state_dict(self, state: dict[str, dict[str, torch.Tensor]]) -> None:
        """Restore moving-magnet actor weights in-place (preserves CUDA-graph `.data_ptr()`)."""
        if self.kl_prior_model is None:
            return
        for key, mod in (
            ("actor_trunk", self.kl_prior_model.actor_trunk),
            ("actor_head", self.kl_prior_model.actor_head),
        ):
            sub = state.get(key)
            if not isinstance(sub, dict):
                continue
            cur = mod.state_dict()
            for name, dst_t in cur.items():
                if name in sub:
                    dst_t.copy_(sub[name].to(device=dst_t.device, dtype=dst_t.dtype))

    def invalidate_step_graphs(self) -> None:
        """Drop captured learner minibatch CUDA graphs (call after optimizer.load_state_dict)."""
        self._step_graph_state = None
        if self.is_cuda:
            self._ensure_capturable_optimizers()

    def needs_graph_capture(self, current_step: int | None = None) -> bool:
        """Return True if the next CUDA-graphed learner update will capture a new CUDA graph.

        Used by AsyncPPORunner (only when ExIt is enabled) to run that single graph-capture
        iteration synchronously so learn_stream capture never overlaps with infer_stream
        CUDAGraph replays (which share PyTorch's device-global CUDAGenerator capture state).
        """
        if not (self._use_step_graphs and self.is_cuda):
            return False
        st = self._step_graph_state
        if st is None:
            return True
        if st.get("critic_graph") is None:
            return True
        use_exit = False
        if self._exit_aux_active and self._exit_buffer is not None and current_step is not None:
            eff_lam = self._exit_buffer.effective_lambda(
                self._exit_aux_kl_lambda,
                int(current_step),
                decay_with_age=self._exit_aux_decay_with_age,
            )
            use_exit = eff_lam > 0.0
        if use_exit:
            return st.get("actor_exit_graph") is None
        if (
            self.kl_prior_model is not None
            and current_step is not None
            and self.kl_prior_coef_at(int(current_step)) > 0.0
        ):
            return st.get("actor_prior_graph") is None
        return st.get("actor_graph") is None

    def _ensure_capturable_optimizers(self) -> None:
        """Ensure CUDA AdamW optimizers keep capturable=True and 0-d CUDA tensor LRs after resume."""
        if not self.is_cuda:
            return
        for opt, lr_buf_attr in (
            (self.actor_optimizer, "_actor_lr_buf"),
            (self.critic_optimizer, "_critic_lr_buf"),
        ):
            lr_buf = getattr(self, lr_buf_attr)
            for pg in opt.param_groups:
                pg["capturable"] = True
                lr_val = pg["lr"]
                if isinstance(lr_val, torch.Tensor):
                    if lr_val.device != self.device:
                        lr_t = lr_val.to(device=self.device, dtype=torch.float32)
                        pg["lr"] = lr_t
                        if lr_buf is None:
                            setattr(self, lr_buf_attr, lr_t)
                    elif lr_buf is not None and lr_val is not lr_buf:
                        lr_buf.fill_(float(lr_val.item()))
                        pg["lr"] = lr_buf
                else:
                    if lr_buf is None:
                        lr_buf = torch.tensor(float(lr_val), dtype=torch.float32, device=self.device)
                        setattr(self, lr_buf_attr, lr_buf)
                    else:
                        lr_buf.fill_(float(lr_val))
                    pg["lr"] = lr_buf

    def _resolve_microbatch_size(self, mb_size: int) -> int:
        """Choose an exact divisor of `mb_size` <= `cfg.microbatch_size` for L2-resident grad accum."""
        cfg_micro = int(getattr(self.cfg, "microbatch_size", 0) or 0)
        if cfg_micro <= 0 or cfg_micro >= mb_size:
            return mb_size
        if mb_size % cfg_micro == 0:
            return cfg_micro
        # Smallest exact accum factor >= 2 whose microbatch fits within cfg_micro
        min_accum = (mb_size + cfg_micro - 1) // cfg_micro
        for accum in range(max(2, min_accum), mb_size + 1):
            if mb_size % accum == 0:
                return mb_size // accum
        return mb_size

    def _resolve_eval_batch_size(self, mb_size: int, micro_bs: int) -> int:
        """Choose static eval batch size matching L2 sweet spot (4320/4096) without tiny-chunk loop overhead."""
        if mb_size <= 4320:
            return mb_size
        if micro_bs >= 3072:
            return micro_bs
        for accum in range(2, mb_size + 1):
            if mb_size % accum == 0 and (mb_size // accum) <= 4320:
                cand = mb_size // accum
                return cand if cand >= 2048 else mb_size
        return mb_size

    def _get_step_graph_state(
        self,
        *,
        mb_size: int,
        micro_bs: int,
        train_entities: torch.Tensor,
        train_emask: torch.Tensor,
        train_pads: torch.Tensor | None,
        train_amask: torch.Tensor,
        train_actions: torch.Tensor,
    ) -> dict[str, Any]:
        sig = (
            int(mb_size),
            int(micro_bs),
            tuple(train_entities.shape[1:]),
            train_entities.dtype,
            tuple(train_emask.shape[1:]),
            train_emask.dtype,
            tuple(train_pads.shape[1:]) if train_pads is not None else None,
            train_pads.dtype if train_pads is not None else None,
            tuple(train_amask.shape[1:]),
            tuple(train_actions.shape[1:]),
            train_actions.dtype,
        )
        st = self._step_graph_state
        if st is not None and st["sig"] == sig:
            return st
        self._ensure_capturable_optimizers()
        dev = self.device
        st = {
            "sig": sig,
            "mb_size": int(mb_size),
            "micro_bs": int(micro_bs),
            "accum": int(mb_size // micro_bs),
            "s_ent": torch.empty((mb_size, *train_entities.shape[1:]), dtype=train_entities.dtype, device=dev),
            "s_emask": torch.empty((mb_size, *train_emask.shape[1:]), dtype=train_emask.dtype, device=dev),
            "s_pads": (
                torch.empty((mb_size, *train_pads.shape[1:]), dtype=train_pads.dtype, device=dev)
                if train_pads is not None
                else None
            ),
            "s_w": torch.empty((mb_size,), dtype=torch.float32, device=dev),
            "s_tgt_s": torch.empty((mb_size,), dtype=torch.float32, device=dev),
            "s_tgt_h": torch.empty((mb_size,), dtype=torch.float32, device=dev),
            "s_amask": torch.empty((mb_size, *train_amask.shape[1:]), dtype=train_amask.dtype, device=dev),
            "s_act": torch.empty((mb_size, *train_actions.shape[1:]), dtype=train_actions.dtype, device=dev),
            "s_olp": torch.empty((mb_size,), dtype=torch.float32, device=dev),
            "s_adv": torch.empty((mb_size,), dtype=torch.float32, device=dev),
            "out_vs": torch.zeros((), dtype=torch.float32, device=dev),
            "out_vh": torch.zeros((), dtype=torch.float32, device=dev),
            "out_c_gn": torch.zeros((), dtype=torch.float32, device=dev),
            "out_c_cf": torch.zeros((), dtype=torch.float32, device=dev),
            "out_pg": torch.zeros((), dtype=torch.float32, device=dev),
            "out_ent": torch.zeros((), dtype=torch.float32, device=dev),
            "out_kl": torch.zeros((), dtype=torch.float32, device=dev),
            "out_clip": torch.zeros((), dtype=torch.float32, device=dev),
            "out_kl_prior": torch.zeros((), dtype=torch.float32, device=dev),
            "critic_graph": None,
            "actor_graph": None,
            "actor_prior_graph": None,
            "critic_warmup": 0,
            "actor_warmup": 0,
            "actor_prior_warmup": 0,
        }
        if self._aux_critic_enabled:
            st["s_tgt_short"] = torch.empty((mb_size,), dtype=torch.float32, device=dev)
            st["s_tgt_long"] = torch.empty((mb_size,), dtype=torch.float32, device=dev)
            st["s_tgt_ball"] = torch.empty((mb_size, 6), dtype=torch.float32, device=dev)
            st["s_tgt_boost"] = torch.empty((mb_size,), dtype=torch.float32, device=dev)
            st["s_aux_w"] = torch.empty((mb_size,), dtype=torch.float32, device=dev)
            st["out_vs_short"] = torch.zeros((), dtype=torch.float32, device=dev)
            st["out_vs_long"] = torch.zeros((), dtype=torch.float32, device=dev)
            st["out_aux_ball"] = torch.zeros((), dtype=torch.float32, device=dev)
            st["out_aux_boost"] = torch.zeros((), dtype=torch.float32, device=dev)
        if self._kickstart_enabled:
            st["s_ks_probs"] = torch.empty((mb_size, int(self.model.cfg.num_actions)), dtype=torch.float32, device=dev)
            st["out_kl_ks"] = torch.zeros((), dtype=torch.float32, device=dev)
            st["actor_ks_graph"] = None
            st["actor_ks_warmup"] = 0
            st["actor_prior_ks_graph"] = None
            st["actor_prior_ks_warmup"] = 0
        self._step_graph_state = st
        return st

    def _clip_critic_grads(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute pre-clip critic grad norm & clip indicator (0-d fp32 tensors, CUDA-graph safe)."""
        if self._critic_max_grad_norm > 0.0:
            gn = torch.nn.utils.clip_grad_norm_(self.critic_params, self._critic_max_grad_norm)
            if not isinstance(gn, torch.Tensor):
                gn = torch.tensor(float(gn), dtype=torch.float32, device=self.device)
            else:
                gn = gn.to(dtype=torch.float32)
            clipped = (gn > self._critic_max_grad_norm).to(dtype=torch.float32)
            return gn, clipped
        grads = [p.grad for p in self.critic_params if p.grad is not None]
        if grads:
            gn = torch.linalg.vector_norm(
                torch.stack([torch.linalg.vector_norm(g.detach().float()) for g in grads])
            )
        else:
            gn = torch.zeros((), dtype=torch.float32, device=self.device)
        return gn, torch.zeros((), dtype=torch.float32, device=self.device)

    def _run_graphed_critic_step(
        self, st: dict[str, Any]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        micro_bs = int(st["micro_bs"])
        accum = int(st["accum"])

        def _body() -> None:
            self.critic_optimizer.zero_grad(set_to_none=False)
            if self._aux_critic_enabled:
                if accum == 1:
                    loss, l_vs, l_vh, l_short, l_long, l_ball, l_boost = self._critic_loss_aux_fn(
                        st["s_ent"],
                        st["s_emask"],
                        st["s_tgt_s"],
                        st["s_tgt_h"],
                        st["s_tgt_short"],
                        st["s_tgt_long"],
                        st["s_tgt_ball"],
                        st["s_tgt_boost"],
                        st["s_aux_w"],
                        st["s_w"],
                        st["s_pads"],
                    )
                    loss.backward()
                else:
                    l_vs = l_vh = l_short = l_long = l_ball = l_boost = None
                    s_pads = st["s_pads"]
                    for k in range(accum):
                        a = k * micro_bs
                        b = a + micro_bs
                        loss, k_vs, k_vh, k_sh, k_lg, k_bl, k_bo = self._critic_loss_aux_fn(
                            st["s_ent"][a:b],
                            st["s_emask"][a:b],
                            st["s_tgt_s"][a:b],
                            st["s_tgt_h"][a:b],
                            st["s_tgt_short"][a:b],
                            st["s_tgt_long"][a:b],
                            st["s_tgt_ball"][a:b],
                            st["s_tgt_boost"][a:b],
                            st["s_aux_w"][a:b],
                            st["s_w"][a:b],
                            s_pads[a:b] if s_pads is not None else None,
                        )
                        loss.backward()
                        l_vs = k_vs if l_vs is None else (l_vs + k_vs)
                        l_vh = k_vh if l_vh is None else (l_vh + k_vh)
                        l_short = k_sh if l_short is None else (l_short + k_sh)
                        l_long = k_lg if l_long is None else (l_long + k_lg)
                        l_ball = k_bl if l_ball is None else (l_ball + k_bl)
                        l_boost = k_bo if l_boost is None else (l_boost + k_bo)
                c_gn, c_cf = self._clip_critic_grads()
                self.critic_optimizer.step()
                st["out_vs"].copy_(l_vs)
                st["out_vh"].copy_(l_vh)
                st["out_vs_short"].copy_(l_short)
                st["out_vs_long"].copy_(l_long)
                st["out_aux_ball"].copy_(l_ball)
                st["out_aux_boost"].copy_(l_boost)
                st["out_c_gn"].copy_(c_gn)
                st["out_c_cf"].copy_(c_cf)
                return
            if accum == 1:
                loss, l_vs, l_vh = self._critic_loss_fn(
                    st["s_ent"], st["s_emask"], st["s_tgt_s"], st["s_tgt_h"], st["s_w"], st["s_pads"]
                )
                loss.backward()
            else:
                l_vs = None
                l_vh = None
                s_pads = st["s_pads"]
                for k in range(accum):
                    a = k * micro_bs
                    b = a + micro_bs
                    loss, k_vs, k_vh = self._critic_loss_fn(
                        st["s_ent"][a:b],
                        st["s_emask"][a:b],
                        st["s_tgt_s"][a:b],
                        st["s_tgt_h"][a:b],
                        st["s_w"][a:b],
                        s_pads[a:b] if s_pads is not None else None,
                    )
                    loss.backward()
                    l_vs = k_vs if l_vs is None else (l_vs + k_vs)
                    l_vh = k_vh if l_vh is None else (l_vh + k_vh)
            c_gn, c_cf = self._clip_critic_grads()
            self.critic_optimizer.step()
            st["out_vs"].copy_(l_vs)
            st["out_vh"].copy_(l_vh)
            st["out_c_gn"].copy_(c_gn)
            st["out_c_cf"].copy_(c_cf)

        g = st["critic_graph"]
        if g is not None:
            g.replay()
            return st["out_vs"], st["out_vh"], st["out_c_gn"], st["out_c_cf"]

        if st["critic_warmup"] < 2:
            _body()
            st["critic_warmup"] += 1
            return st["out_vs"], st["out_vh"], st["out_c_gn"], st["out_c_cf"]

        cur_stream = torch.cuda.current_stream(self.device)
        use_fb = cur_stream == torch.cuda.default_stream(self.device)
        if use_fb:
            if self._fallback_graph_stream is None:
                self._fallback_graph_stream = torch.cuda.Stream(device=self.device)
            cap_stream = self._fallback_graph_stream
            cap_stream.wait_stream(cur_stream)
        else:
            cap_stream = cur_stream

        cap_stream.synchronize()
        gc.collect()
        g = torch.cuda.CUDAGraph()
        was_gc = gc.isenabled()
        gc.disable()
        try:
            with torch.cuda.graph(g, stream=cap_stream):
                _body()
        finally:
            if was_gc:
                gc.enable()
        st["critic_graph"] = g
        if use_fb:
            with torch.cuda.stream(cap_stream):
                g.replay()
            cur_stream.wait_stream(cap_stream)
        else:
            g.replay()
        return st["out_vs"], st["out_vh"], st["out_c_gn"], st["out_c_cf"]

    def _run_graphed_actor_step(
        self, st: dict[str, Any]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        micro_bs = int(st["micro_bs"])
        accum = int(st["accum"])

        def _body() -> None:
            self.actor_optimizer.zero_grad(set_to_none=False)
            if accum == 1:
                loss, pg, ent, kl, cf = self._actor_loss_fn(
                    st["s_ent"],
                    st["s_emask"],
                    st["s_amask"],
                    st["s_act"],
                    st["s_olp"],
                    st["s_adv"],
                    self._ent_coef_buf,
                    st["s_w"],
                    st["s_pads"],
                )
                loss.backward()
            else:
                pg = ent = kl = cf = None
                s_pads = st["s_pads"]
                for k in range(accum):
                    a = k * micro_bs
                    b = a + micro_bs
                    loss, k_pg, k_ent, k_kl, k_cf = self._actor_loss_fn(
                        st["s_ent"][a:b],
                        st["s_emask"][a:b],
                        st["s_amask"][a:b],
                        st["s_act"][a:b],
                        st["s_olp"][a:b],
                        st["s_adv"][a:b],
                        self._ent_coef_buf,
                        st["s_w"][a:b],
                        s_pads[a:b] if s_pads is not None else None,
                    )
                    loss.backward()
                    pg = k_pg if pg is None else (pg + k_pg)
                    ent = k_ent if ent is None else (ent + k_ent)
                    kl = k_kl if kl is None else (kl + k_kl)
                    cf = k_cf if cf is None else (cf + k_cf)
            if self.cfg.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(self.actor_params, self.cfg.max_grad_norm)
            self.actor_optimizer.step()
            st["out_pg"].copy_(pg)
            st["out_ent"].copy_(ent)
            st["out_kl"].copy_(kl)
            st["out_clip"].copy_(cf)

        g = st["actor_graph"]
        if g is not None:
            g.replay()
            return st["out_pg"], st["out_ent"], st["out_kl"], st["out_clip"]

        if st["actor_warmup"] < 2:
            _body()
            st["actor_warmup"] += 1
            return st["out_pg"], st["out_ent"], st["out_kl"], st["out_clip"]

        cur_stream = torch.cuda.current_stream(self.device)
        use_fb = cur_stream == torch.cuda.default_stream(self.device)
        if use_fb:
            if self._fallback_graph_stream is None:
                self._fallback_graph_stream = torch.cuda.Stream(device=self.device)
            cap_stream = self._fallback_graph_stream
            cap_stream.wait_stream(cur_stream)
        else:
            cap_stream = cur_stream

        cap_stream.synchronize()
        gc.collect()
        g = torch.cuda.CUDAGraph()
        was_gc = gc.isenabled()
        gc.disable()
        try:
            with torch.cuda.graph(g, stream=cap_stream):
                _body()
        finally:
            if was_gc:
                gc.enable()
        st["actor_graph"] = g
        if use_fb:
            with torch.cuda.stream(cap_stream):
                g.replay()
            cur_stream.wait_stream(cap_stream)
        else:
            g.replay()
        return st["out_pg"], st["out_ent"], st["out_kl"], st["out_clip"]

    def _capture_or_replay_actor_graph(
        self,
        st: dict[str, Any],
        graph_key: str,
        warmup_key: str,
        body_fn: Any,
        out_keys: tuple[str, ...],
    ) -> tuple[torch.Tensor, ...]:
        """Warmup, capture, or replay a static CUDA Graph for an actor update step."""
        g = st[graph_key]
        if g is not None:
            g.replay()
            return tuple(st[k] for k in out_keys)

        if st[warmup_key] < 2:
            body_fn()
            st[warmup_key] += 1
            return tuple(st[k] for k in out_keys)

        cur_stream = torch.cuda.current_stream(self.device)
        use_fb = cur_stream == torch.cuda.default_stream(self.device)
        if use_fb:
            if self._fallback_graph_stream is None:
                self._fallback_graph_stream = torch.cuda.Stream(device=self.device)
            cap_stream = self._fallback_graph_stream
            cap_stream.wait_stream(cur_stream)
        else:
            cap_stream = cur_stream

        cap_stream.synchronize()
        gc.collect()
        g = torch.cuda.CUDAGraph()
        was_gc = gc.isenabled()
        gc.disable()
        try:
            with torch.cuda.graph(g, stream=cap_stream):
                body_fn()
        finally:
            if was_gc:
                gc.enable()
        st[graph_key] = g
        if use_fb:
            with torch.cuda.stream(cap_stream):
                g.replay()
            cur_stream.wait_stream(cap_stream)
        else:
            g.replay()
        return tuple(st[k] for k in out_keys)

    def _run_graphed_actor_ks_step(
        self, st: dict[str, Any]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Dedicated CUDA-graphed actor step combining PPO loss + multi-teacher kickstart KL."""
        micro_bs = int(st["micro_bs"])
        accum = int(st["accum"])

        def _body() -> None:
            self.actor_optimizer.zero_grad(set_to_none=False)
            if accum == 1:
                loss, pg, ent, kl, cf, kl_ks = self._actor_loss_ks_fn(
                    st["s_ent"],
                    st["s_emask"],
                    st["s_amask"],
                    st["s_act"],
                    st["s_olp"],
                    st["s_adv"],
                    self._ent_coef_buf,
                    st["s_ks_probs"],
                    self._ks_coef_buf,
                    st["s_w"],
                    st["s_pads"],
                )
                loss.backward()
            else:
                pg = ent = kl = cf = kl_ks = None
                s_pads = st["s_pads"]
                for k in range(accum):
                    a = k * micro_bs
                    b = a + micro_bs
                    loss, k_pg, k_ent, k_kl, k_cf, k_ks = self._actor_loss_ks_fn(
                        st["s_ent"][a:b],
                        st["s_emask"][a:b],
                        st["s_amask"][a:b],
                        st["s_act"][a:b],
                        st["s_olp"][a:b],
                        st["s_adv"][a:b],
                        self._ent_coef_buf,
                        st["s_ks_probs"][a:b],
                        self._ks_coef_buf,
                        st["s_w"][a:b],
                        s_pads[a:b] if s_pads is not None else None,
                    )
                    loss.backward()
                    pg = k_pg if pg is None else (pg + k_pg)
                    ent = k_ent if ent is None else (ent + k_ent)
                    kl = k_kl if kl is None else (kl + k_kl)
                    cf = k_cf if cf is None else (cf + k_cf)
                    kl_ks = k_ks if kl_ks is None else (kl_ks + k_ks)
            if self.cfg.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(self.actor_params, self.cfg.max_grad_norm)
            self.actor_optimizer.step()
            st["out_pg"].copy_(pg)
            st["out_ent"].copy_(ent)
            st["out_kl"].copy_(kl)
            st["out_clip"].copy_(cf)
            st["out_kl_ks"].copy_(kl_ks)

        out = self._capture_or_replay_actor_graph(
            st,
            "actor_ks_graph",
            "actor_ks_warmup",
            _body,
            ("out_pg", "out_ent", "out_kl", "out_clip", "out_kl_ks"),
        )
        return out  # type: ignore[return-value]

    def _run_graphed_actor_prior_ks_step(
        self, st: dict[str, Any]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Dedicated CUDA-graphed actor step combining PPO + MMD magnet + multi-teacher kickstart KL."""
        micro_bs = int(st["micro_bs"])
        accum = int(st["accum"])

        def _body() -> None:
            self.actor_optimizer.zero_grad(set_to_none=False)
            if accum == 1:
                loss, pg, ent, kl, cf, klp, kl_ks = self._actor_loss_magnet_ks_fn(
                    st["s_ent"],
                    st["s_emask"],
                    st["s_amask"],
                    st["s_act"],
                    st["s_olp"],
                    st["s_adv"],
                    self._ent_coef_buf,
                    self._kl_prior_coef_buf,
                    st["s_ks_probs"],
                    self._ks_coef_buf,
                    st["s_w"],
                    st["s_pads"],
                )
                loss.backward()
            else:
                pg = ent = kl = cf = klp = kl_ks = None
                s_pads = st["s_pads"]
                for k in range(accum):
                    a = k * micro_bs
                    b = a + micro_bs
                    loss, k_pg, k_ent, k_kl, k_cf, k_klp, k_ks = self._actor_loss_magnet_ks_fn(
                        st["s_ent"][a:b],
                        st["s_emask"][a:b],
                        st["s_amask"][a:b],
                        st["s_act"][a:b],
                        st["s_olp"][a:b],
                        st["s_adv"][a:b],
                        self._ent_coef_buf,
                        self._kl_prior_coef_buf,
                        st["s_ks_probs"][a:b],
                        self._ks_coef_buf,
                        st["s_w"][a:b],
                        s_pads[a:b] if s_pads is not None else None,
                    )
                    loss.backward()
                    pg = k_pg if pg is None else (pg + k_pg)
                    ent = k_ent if ent is None else (ent + k_ent)
                    kl = k_kl if kl is None else (kl + k_kl)
                    cf = k_cf if cf is None else (cf + k_cf)
                    klp = k_klp if klp is None else (klp + k_klp)
                    kl_ks = k_ks if kl_ks is None else (kl_ks + k_ks)
            if self.cfg.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(self.actor_params, self.cfg.max_grad_norm)
            self.actor_optimizer.step()
            st["out_pg"].copy_(pg)
            st["out_ent"].copy_(ent)
            st["out_kl"].copy_(kl)
            st["out_clip"].copy_(cf)
            st["out_kl_prior"].copy_(klp)
            st["out_kl_ks"].copy_(kl_ks)

        out = self._capture_or_replay_actor_graph(
            st,
            "actor_prior_ks_graph",
            "actor_prior_ks_warmup",
            _body,
            ("out_pg", "out_ent", "out_kl", "out_clip", "out_kl_prior", "out_kl_ks"),
        )
        return out  # type: ignore[return-value]

    def _run_graphed_actor_prior_step(
        self, st: dict[str, Any]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Dedicated CUDA-graphed actor step combining PPO loss + compiled KL-to-magnet regularization."""
        micro_bs = int(st["micro_bs"])
        accum = int(st["accum"])

        def _body() -> None:
            self.actor_optimizer.zero_grad(set_to_none=False)
            if accum == 1:
                loss, pg, ent, kl, cf, klp = self._actor_loss_magnet_fn(
                    st["s_ent"],
                    st["s_emask"],
                    st["s_amask"],
                    st["s_act"],
                    st["s_olp"],
                    st["s_adv"],
                    self._ent_coef_buf,
                    self._kl_prior_coef_buf,
                    st["s_w"],
                    st["s_pads"],
                )
                loss.backward()
            else:
                pg = ent = kl = cf = klp = None
                s_pads = st["s_pads"]
                for k in range(accum):
                    a = k * micro_bs
                    b = a + micro_bs
                    loss, k_pg, k_ent, k_kl, k_cf, k_klp = self._actor_loss_magnet_fn(
                        st["s_ent"][a:b],
                        st["s_emask"][a:b],
                        st["s_amask"][a:b],
                        st["s_act"][a:b],
                        st["s_olp"][a:b],
                        st["s_adv"][a:b],
                        self._ent_coef_buf,
                        self._kl_prior_coef_buf,
                        st["s_w"][a:b],
                        s_pads[a:b] if s_pads is not None else None,
                    )
                    loss.backward()
                    pg = k_pg if pg is None else (pg + k_pg)
                    ent = k_ent if ent is None else (ent + k_ent)
                    kl = k_kl if kl is None else (kl + k_kl)
                    cf = k_cf if cf is None else (cf + k_cf)
                    klp = k_klp if klp is None else (klp + k_klp)
            if self.cfg.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(self.actor_params, self.cfg.max_grad_norm)
            self.actor_optimizer.step()
            st["out_pg"].copy_(pg)
            st["out_ent"].copy_(ent)
            st["out_kl"].copy_(kl)
            st["out_clip"].copy_(cf)
            st["out_kl_prior"].copy_(klp)

        g = st["actor_prior_graph"]
        if g is not None:
            g.replay()
            return st["out_pg"], st["out_ent"], st["out_kl"], st["out_clip"], st["out_kl_prior"]

        if st["actor_prior_warmup"] < 2:
            _body()
            st["actor_prior_warmup"] += 1
            return st["out_pg"], st["out_ent"], st["out_kl"], st["out_clip"], st["out_kl_prior"]

        cur_stream = torch.cuda.current_stream(self.device)
        use_fb = cur_stream == torch.cuda.default_stream(self.device)
        if use_fb:
            if self._fallback_graph_stream is None:
                self._fallback_graph_stream = torch.cuda.Stream(device=self.device)
            cap_stream = self._fallback_graph_stream
            cap_stream.wait_stream(cur_stream)
        else:
            cap_stream = cur_stream

        cap_stream.synchronize()
        gc.collect()
        g = torch.cuda.CUDAGraph()
        was_gc = gc.isenabled()
        gc.disable()
        try:
            with torch.cuda.graph(g, stream=cap_stream):
                _body()
        finally:
            if was_gc:
                gc.enable()
        st["actor_prior_graph"] = g
        if use_fb:
            with torch.cuda.stream(cap_stream):
                g.replay()
            cur_stream.wait_stream(cap_stream)
        else:
            g.replay()
        return st["out_pg"], st["out_ent"], st["out_kl"], st["out_clip"], st["out_kl_prior"]

    def _ensure_exit_aux_graph_buffers(self, st: dict[str, Any]) -> None:
        """Lazily allocate static CUDA-graph buffers for ExIt aux KL ONLY when active & eff_lambda > 0."""
        bs = int(self._exit_aux_batch_size)
        if "s_aux_dyn" in st and st.get("s_aux_bs") == bs:
            return
        buf = self._exit_buffer
        assert buf is not None
        dev = self.device
        obs_dtype = getattr(buf, "obs_dtype", torch.bfloat16 if self.use_bf16 else torch.float32)
        for attr in ("dyn", "_dyn", "dyn_entities"):
            t = getattr(buf, attr, None)
            if isinstance(t, torch.Tensor):
                obs_dtype = t.dtype
                break
        entity_dim = int(self.model.cfg.entity_dim)
        num_actions = int(self.model.cfg.num_actions)
        target_dim = int(getattr(buf, "target_dim", 29 if self.is_factored else num_actions))
        pad_shape = (
            tuple(st["s_pads"].shape[1:])
            if st.get("s_pads") is not None
            else (34, PAD_FEATURE_DIM)
        )
        st["s_aux_bs"] = bs
        st["s_aux_dyn"] = torch.empty((bs, NUM_DYNAMIC_TOKENS, entity_dim), dtype=obs_dtype, device=dev)
        st["s_aux_pad"] = torch.empty((bs, *pad_shape), dtype=obs_dtype, device=dev)
        st["s_aux_emask"] = torch.empty((bs, NUM_DYNAMIC_TOKENS), dtype=torch.uint8, device=dev)
        st["s_aux_amask"] = torch.empty((bs, num_actions), dtype=torch.uint8, device=dev)
        st["s_aux_probs"] = torch.empty((bs, target_dim), dtype=torch.float32, device=dev)
        st["out_exit_kl"] = torch.zeros((), dtype=torch.float32, device=dev)
        st["actor_exit_graph"] = None
        st["actor_exit_warmup"] = 0

    def _run_graphed_actor_exit_step(
        self, st: dict[str, Any]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Dedicated CUDA-graphed actor step combining PPO loss + ExIt aux forward KL."""
        micro_bs = int(st["micro_bs"])
        accum = int(st["accum"])
        assert self._exit_aux_kl_fn is not None and self._lambda_exit_buf is not None

        def _body() -> None:
            self.actor_optimizer.zero_grad(set_to_none=False)
            if accum == 1:
                loss, pg, ent, kl, cf = self._actor_loss_fn(
                    st["s_ent"],
                    st["s_emask"],
                    st["s_amask"],
                    st["s_act"],
                    st["s_olp"],
                    st["s_adv"],
                    self._ent_coef_buf,
                    st["s_w"],
                    st["s_pads"],
                )
                loss.backward()
            else:
                pg = ent = kl = cf = None
                s_pads = st["s_pads"]
                for k in range(accum):
                    a = k * micro_bs
                    b = a + micro_bs
                    loss, k_pg, k_ent, k_kl, k_cf = self._actor_loss_fn(
                        st["s_ent"][a:b],
                        st["s_emask"][a:b],
                        st["s_amask"][a:b],
                        st["s_act"][a:b],
                        st["s_olp"][a:b],
                        st["s_adv"][a:b],
                        self._ent_coef_buf,
                        st["s_w"][a:b],
                        s_pads[a:b] if s_pads is not None else None,
                    )
                    loss.backward()
                    pg = k_pg if pg is None else (pg + k_pg)
                    ent = k_ent if ent is None else (ent + k_ent)
                    kl = k_kl if kl is None else (kl + k_kl)
                    cf = k_cf if cf is None else (cf + k_cf)
            aux_loss, aux_kl = self._exit_aux_kl_fn(
                st["s_aux_dyn"],
                st["s_aux_pad"],
                st["s_aux_emask"],
                st["s_aux_amask"],
                st["s_aux_probs"],
                self._lambda_exit_buf,
            )
            aux_loss.backward()
            if self.cfg.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(self.actor_params, self.cfg.max_grad_norm)
            self.actor_optimizer.step()
            st["out_pg"].copy_(pg)
            st["out_ent"].copy_(ent)
            st["out_kl"].copy_(kl)
            st["out_clip"].copy_(cf)
            st["out_exit_kl"].copy_(aux_kl)

        g = st["actor_exit_graph"]
        if g is not None:
            g.replay()
            return st["out_pg"], st["out_ent"], st["out_kl"], st["out_clip"], st["out_exit_kl"]

        if st["actor_exit_warmup"] < 2:
            _body()
            st["actor_exit_warmup"] += 1
            return st["out_pg"], st["out_ent"], st["out_kl"], st["out_clip"], st["out_exit_kl"]

        cur_stream = torch.cuda.current_stream(self.device)
        use_fb = cur_stream == torch.cuda.default_stream(self.device)
        if use_fb:
            if self._fallback_graph_stream is None:
                self._fallback_graph_stream = torch.cuda.Stream(device=self.device)
            cap_stream = self._fallback_graph_stream
            cap_stream.wait_stream(cur_stream)
        else:
            cap_stream = cur_stream

        cap_stream.synchronize()
        gc.collect()
        g = torch.cuda.CUDAGraph()
        was_gc = gc.isenabled()
        gc.disable()
        try:
            with torch.cuda.graph(g, stream=cap_stream):
                _body()
        finally:
            if was_gc:
                gc.enable()
        st["actor_exit_graph"] = g
        if use_fb:
            with torch.cuda.stream(cap_stream):
                g.replay()
            cur_stream.wait_stream(cap_stream)
        else:
            g.replay()
        return st["out_pg"], st["out_ent"], st["out_kl"], st["out_clip"], st["out_exit_kl"]

    def _raw_exit_aux_kl_loss(
        self,
        dyn: torch.Tensor,
        pad: torch.Tensor,
        emask: torch.Tensor,
        amask: torch.Tensor,
        target_probs: torch.Tensor,
        lambda_buf: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with self._autocast():
            logits = self.model.actor_logits(dyn, emask, amask, pads=pad)
        if target_probs.shape[-1] == 90 or not self.is_factored:
            kl_fn = self._discrete90_kl_fn
            if kl_fn is None:
                from rl.distill.losses import discrete90_forward_kl_per_sample

                kl_fn = discrete90_forward_kl_per_sample
            if self.is_factored and target_probs.shape[-1] == 90:
                active_mask = factored_active_axis_mask(dyn, amask)
                if self._exit_bins90_t is not None:
                    z = logits.float()
                    padded = _logits29_to_padded8x5(z)
                    legal_bins = padded > -1e8
                    any_leg = legal_bins.any(dim=-1, keepdim=True)
                    legal_bins = torch.where(any_leg, legal_bins, torch.ones_like(legal_bins))
                    lp8x5 = F.log_softmax(
                        padded.masked_fill(~legal_bins, NEG_INF_MASK_VALUE), dim=-1
                    )
                    idx = self._exit_bins90_t.unsqueeze(0).expand(z.shape[0], 8, 90)
                    gathered = lp8x5.gather(2, idx)
                    act = active_mask.to(dtype=torch.float32).unsqueeze(-1)
                    gathered = torch.where(act > 0.0, gathered * act, torch.zeros_like(gathered))
                    logits = gathered.sum(dim=1).masked_fill(~amask.bool(), NEG_INF_MASK_VALUE)
                else:
                    from rl.distill.teachers import factored29_logits_to_action90_logits

                    logits = factored29_logits_to_action90_logits(
                        logits, amask, active_mask8=active_mask
                    )
            kl_per = kl_fn(logits, target_probs, amask)
        else:
            kl_fn = self._factored8_kl_fn
            if kl_fn is None:
                from rl.distill.losses import factored8_forward_kl_per_sample

                kl_fn = factored8_forward_kl_per_sample
            active_mask = factored_active_axis_mask(dyn, amask)
            kl_per = kl_fn(logits, target_probs, active_mask)
        mean_kl = kl_per.mean()
        loss = lambda_buf * mean_kl
        return loss, mean_kl.detach()

    @torch.no_grad()
    def _exit_buffer_stats(self, current_step: int) -> tuple[int, float]:
        """Return `(fresh_count, mean_age_steps)` for logging at end of PPO update."""
        buf = self._exit_buffer
        if buf is None:
            return 0, 0.0
        fresh_n = int(buf.fresh_count(current_step))
        if fresh_n <= 0:
            return 0, 0.0
        mean_age_fn = getattr(buf, "mean_age_steps", None)
        if callable(mean_age_fn):
            return fresh_n, float(mean_age_fn(current_step))
        created = getattr(buf, "created_step", None)
        if isinstance(created, torch.Tensor):
            fresh_idx = getattr(buf, "_fresh_indices", None)
            if isinstance(fresh_idx, torch.Tensor) and int(fresh_idx.numel()) > 0:
                ages = (int(current_step) - created.index_select(0, fresh_idx)).clamp_min(0)
                return fresh_n, float(ages.float().mean().item())
            size = int(getattr(buf, "size", 0))
            if size > 0:
                ages = (int(current_step) - created[:size]).clamp_min(0)
                return fresh_n, float(ages.float().mean().item())
        return fresh_n, 0.0

    def _get_full_mb_weights(self, mb_size: int) -> torch.Tensor:
        if self._cached_full_w is None or self._cached_full_w[0] != mb_size:
            w = torch.full((mb_size,), 1.0 / float(mb_size), dtype=torch.float32, device=self.device)
            self._cached_full_w = (mb_size, w)
        return self._cached_full_w[1]

    def _autocast(self):
        if self.use_bf16:
            return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    def _raw_critic_fwd(
        self,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        pads: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with self._autocast():
            return self.model.critic_values(entities, entity_mask, pads=pads)

    def _raw_critic_multi_fwd(
        self,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        pads: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        with self._autocast():
            return self.model.critic_values_multi(entities, entity_mask, pads=pads)

    def _raw_actor_lp_fwd(
        self,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
        actions: torch.Tensor,
        pads: torch.Tensor | None = None,
    ) -> torch.Tensor:
        with self._autocast():
            logits = self.model.actor_logits(entities, entity_mask, action_mask, pads=pads)
        if self.is_factored:
            act_m = factored_active_axis_mask(entities, action_mask)
            lp, _, _ = evaluate_factored_actions(logits, actions, act_m)
        else:
            log_probs_all = F.log_softmax(logits, dim=-1)
            lp = log_probs_all.gather(1, actions.long().unsqueeze(-1)).squeeze(-1)
        return lp.float()

    def _raw_actor_entropy_fwd(
        self,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
        pads: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with self._autocast():
            logits = self.model.actor_logits(entities, entity_mask, action_mask, pads=pads)
        if self.is_factored:
            act_m = factored_active_axis_mask(entities, action_mask)
            padded = _logits29_to_padded8x5(logits.float())
            lp = F.log_softmax(padded, dim=-1)
            p = lp.exp()
            ent = -(p * lp.clamp_min(-100.0)).sum(dim=-1)
            ent_per = (act_m * ent).sum(dim=-1)
        else:
            log_probs_all = F.log_softmax(logits.float(), dim=-1)
            legal = action_mask.bool()
            probs = log_probs_all.exp()
            ent_per = -torch.where(legal, probs * log_probs_all, torch.zeros_like(probs)).sum(
                dim=-1
            )
        alive = actor_alive_mask(entities)
        return ent_per, alive

    def _raw_critic_loss(
        self,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        tgt_sparse: torch.Tensor,
        tgt_shape: torch.Tensor,
        mb_weights: torch.Tensor,
        pads: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._is_hl_gauss_critic:
            with self._autocast():
                features = self.model.critic_trunk(entities, entity_mask, pads=pads)
            # Strictly FP32 outside autocast for HL-Gauss logits, erf bin targets, and weighted CE.
            with torch.amp.autocast(device_type=features.device.type, enabled=False):
                logits_s, _, v_h = self.model.critic_head.forward_logits_and_values(features)
                tgt_probs = self.model.critic_head.target_probs(tgt_sparse)
                log_probs = F.log_softmax(logits_s.float(), dim=-1)
                ce_per = -(tgt_probs * log_probs).sum(dim=-1)
                w_f = mb_weights.float()
                loss_vs = (ce_per * w_f).sum()
                loss_vh = ((v_h.float() - tgt_shape.float()).pow(2) * w_f).sum()
        else:
            with self._autocast():
                v_s, v_h = self.model.critic_values(entities, entity_mask, pads=pads)
            loss_vs = ((v_s - tgt_sparse).pow(2) * mb_weights).sum()
            loss_vh = ((v_h - tgt_shape).pow(2) * mb_weights).sum()
        total = self.cfg.v_sparse_coef * loss_vs + self.cfg.v_shape_coef * loss_vh
        return total, loss_vs.detach(), loss_vh.detach()

    def _raw_critic_loss_aux(
        self,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        tgt_sparse: torch.Tensor,
        tgt_shape: torch.Tensor,
        tgt_short: torch.Tensor,
        tgt_long: torch.Tensor,
        tgt_ball: torch.Tensor,
        tgt_boost: torch.Tensor,
        aux_w: torch.Tensor,
        mb_weights: torch.Tensor,
        pads: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        with self._autocast():
            features = self.model.critic_trunk(entities, entity_mask, pads=pads)
        # Strictly FP32 outside autocast for primary + multi-gamma HL-Gauss CE & physical aux losses.
        with torch.amp.autocast(device_type=features.device.type, enabled=False):
            (
                logits_s,
                _,
                v_h,
                logits_short,
                logits_long,
                pred_ball6,
                pred_boost1,
            ) = self.model.critic_head.forward_with_aux(features)
            w_f = mb_weights.float()
            ce_s = -(self.model.critic_head.target_probs(tgt_sparse) * F.log_softmax(logits_s.float(), dim=-1)).sum(dim=-1)
            ce_short = -(self.model.critic_head.target_probs(tgt_short) * F.log_softmax(logits_short.float(), dim=-1)).sum(dim=-1)
            ce_long = -(self.model.critic_head.target_probs(tgt_long) * F.log_softmax(logits_long.float(), dim=-1)).sum(dim=-1)
            loss_vs = (ce_s * w_f).sum()
            loss_vh = ((v_h.float() - tgt_shape.float()).pow(2) * w_f).sum()
            loss_vs_short = (ce_short * w_f).sum()
            loss_vs_long = (ce_long * w_f).sum()
            w_phys = w_f * aux_w.float()
            loss_ball = ((pred_ball6.float() - tgt_ball.float()).pow(2).mean(dim=-1) * w_phys).sum()
            loss_boost = ((pred_boost1.float() - tgt_boost.float()).pow(2) * w_phys).sum()
        total = (
            self.cfg.v_sparse_coef * loss_vs
            + self.cfg.v_shape_coef * loss_vh
            + self._aux_gamma_coef * (loss_vs_short + loss_vs_long)
            + self._aux_ball_coef * loss_ball
            + self._aux_boost_coef * loss_boost
        )
        return (
            total,
            loss_vs.detach(),
            loss_vh.detach(),
            loss_vs_short.detach(),
            loss_vs_long.detach(),
            loss_ball.detach(),
            loss_boost.detach(),
        )

    def _raw_actor_loss(
        self,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
        actions: torch.Tensor,
        old_log_probs: torch.Tensor,
        advantages: torch.Tensor,
        ent_coef: torch.Tensor,
        mb_weights: torch.Tensor,
        pads: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        with self._autocast():
            logits = self.model.actor_logits(entities, entity_mask, action_mask, pads=pads)
        w_f = _demo_masked_actor_weights(mb_weights, entities)
        if self.is_factored:
            active_mask = factored_active_axis_mask(entities, action_mask)
            new_lp, ent_per, _ = evaluate_factored_actions(logits, actions, active_mask)
            entropy = (ent_per * w_f).sum()
        else:
            log_probs_all = F.log_softmax(logits.float(), dim=-1)
            new_lp = log_probs_all.gather(1, actions.long().unsqueeze(-1)).squeeze(-1)
            legal = action_mask.bool()
            probs = log_probs_all.exp()
            ent_per = -torch.where(legal, probs * log_probs_all, torch.zeros_like(probs)).sum(
                dim=-1
            )
            entropy = (ent_per * w_f).sum()

        log_ratio = (new_lp - old_log_probs.float()).clamp(-20.0, 20.0)
        ratio = log_ratio.exp()
        clip_eps = self.cfg.clip_range
        pg1 = ratio * advantages.float()
        pg2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * advantages.float()
        pg_loss = -(torch.min(pg1, pg2) * w_f).sum()
        actor_loss = pg_loss - ent_coef.float() * entropy

        with torch.no_grad():
            approx_kl = (((ratio - 1.0) - log_ratio) * w_f).sum()
            clip_frac = (((ratio - 1.0).abs() > clip_eps).float() * w_f).sum()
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
        mb_weights: torch.Tensor,
        pads: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        with self._autocast():
            logits = self.model.actor_logits(entities, entity_mask, action_mask, pads=pads)
        w_f = _demo_masked_actor_weights(mb_weights, entities)
        if self.is_factored:
            active_mask = factored_active_axis_mask(entities, action_mask)
            new_lp, ent_per, kl_prior_per = evaluate_factored_actions(
                logits,
                actions,
                active_mask,
                prior_logits29=prior_logits,
                kl_direction=self._kl_prior_direction,
            )
            entropy = (ent_per * w_f).sum()
            kl_prior = (kl_prior_per * w_f).sum()
        else:
            log_probs_all = F.log_softmax(logits.float(), dim=-1)
            prior_lp_all = F.log_softmax(prior_logits.detach().float(), dim=-1)
            new_lp = log_probs_all.gather(1, actions.long().unsqueeze(-1)).squeeze(-1)
            legal = action_mask.bool()
            probs = log_probs_all.exp()
            ent_per = -torch.where(legal, probs * log_probs_all, torch.zeros_like(probs)).sum(
                dim=-1
            )
            entropy = (ent_per * w_f).sum()
            if self._kl_prior_direction == "reverse":
                # Reverse KL(pi_theta || rho) = sum_{a legal} pi_theta(a) * (log pi_theta(a) - log rho(a))
                # Strictly convex in pi_theta (Magnetic Mirror Descent, Sokota et al. ICLR 2023; R-NaD, Perolat et al. 2022).
                kl_prior_per = torch.where(
                    legal,
                    probs * (log_probs_all - prior_lp_all).clamp(-100.0, 100.0),
                    torch.zeros_like(probs),
                ).sum(dim=-1)
            else:
                prior_p_all = prior_lp_all.exp()
                kl_prior_per = torch.where(
                    legal,
                    prior_p_all * (prior_lp_all - log_probs_all).clamp(-100.0, 100.0),
                    torch.zeros_like(prior_p_all),
                ).sum(dim=-1)
            kl_prior = (kl_prior_per * w_f).sum()

        log_ratio = (new_lp - old_log_probs.float()).clamp(-20.0, 20.0)
        ratio = log_ratio.exp()
        clip_eps = self.cfg.clip_range
        pg1 = ratio * advantages.float()
        pg2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * advantages.float()
        pg_loss = -(torch.min(pg1, pg2) * w_f).sum()
        actor_loss = pg_loss - ent_coef.float() * entropy + kl_prior_coef.float() * kl_prior

        with torch.no_grad():
            approx_kl = (((ratio - 1.0) - log_ratio) * w_f).sum()
            clip_frac = (((ratio - 1.0).abs() > clip_eps).float() * w_f).sum()
        return actor_loss, pg_loss.detach(), entropy.detach(), approx_kl, clip_frac, kl_prior.detach()

    def _raw_actor_loss_with_magnet(
        self,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
        actions: torch.Tensor,
        old_log_probs: torch.Tensor,
        advantages: torch.Tensor,
        ent_coef: torch.Tensor,
        kl_prior_coef: torch.Tensor,
        mb_weights: torch.Tensor,
        pads: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.kl_prior_model is not None
        with torch.no_grad(), self._autocast():
            prior_logits = self.kl_prior_model.actor_logits(
                entities, entity_mask, action_mask, pads=pads
            )
        return self._raw_actor_loss_with_prior(
            entities,
            entity_mask,
            action_mask,
            actions,
            old_log_probs,
            advantages,
            ent_coef,
            prior_logits,
            kl_prior_coef,
            mb_weights,
            pads,
        )

    @staticmethod
    def _discrete_forward_kl_probs(
        log_probs_all: torch.Tensor,
        legal: torch.Tensor,
        teacher_probs: torch.Tensor,
        w_f: torch.Tensor,
    ) -> torch.Tensor:
        """Compute masked forward KL(P_teacher || pi_theta) on valid teacher rows."""
        tp = teacher_probs.float()
        tp_log = tp.clamp_min(1e-8).log()
        kl_per = torch.where(
            legal,
            tp * (tp_log - log_probs_all).clamp(-100.0, 100.0),
            torch.zeros_like(log_probs_all),
        ).sum(dim=-1)
        has_teacher = (tp.sum(dim=-1) > 0.5).to(dtype=w_f.dtype)
        return (kl_per * has_teacher * w_f).sum()

    def _raw_actor_loss_with_ks(
        self,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
        actions: torch.Tensor,
        old_log_probs: torch.Tensor,
        advantages: torch.Tensor,
        ent_coef: torch.Tensor,
        ks_probs: torch.Tensor,
        ks_coef: torch.Tensor,
        mb_weights: torch.Tensor,
        pads: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        with self._autocast():
            logits = self.model.actor_logits(entities, entity_mask, action_mask, pads=pads)
        w_f = _demo_masked_actor_weights(mb_weights, entities)
        log_probs_all = F.log_softmax(logits.float(), dim=-1)
        new_lp = log_probs_all.gather(1, actions.long().unsqueeze(-1)).squeeze(-1)
        legal = action_mask.bool()
        probs = log_probs_all.exp()
        entropy = -(torch.where(legal, probs * log_probs_all, torch.zeros_like(probs)).sum(dim=-1) * w_f).sum()
        kl_ks = self._discrete_forward_kl_probs(log_probs_all, legal, ks_probs, w_f)
        log_ratio = (new_lp - old_log_probs.float()).clamp(-20.0, 20.0)
        ratio = log_ratio.exp()
        clip_eps = self.cfg.clip_range
        pg1 = ratio * advantages.float()
        pg2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * advantages.float()
        pg_loss = -(torch.min(pg1, pg2) * w_f).sum()
        actor_loss = pg_loss - ent_coef.float() * entropy + ks_coef.float() * kl_ks
        with torch.no_grad():
            approx_kl = (((ratio - 1.0) - log_ratio) * w_f).sum()
            clip_frac = (((ratio - 1.0).abs() > clip_eps).float() * w_f).sum()
        return actor_loss, pg_loss.detach(), entropy.detach(), approx_kl, clip_frac, kl_ks.detach()

    def _raw_actor_loss_with_prior_ks(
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
        ks_probs: torch.Tensor,
        ks_coef: torch.Tensor,
        mb_weights: torch.Tensor,
        pads: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        with self._autocast():
            logits = self.model.actor_logits(entities, entity_mask, action_mask, pads=pads)
        w_f = _demo_masked_actor_weights(mb_weights, entities)
        log_probs_all = F.log_softmax(logits.float(), dim=-1)
        prior_lp_all = F.log_softmax(prior_logits.detach().float(), dim=-1)
        new_lp = log_probs_all.gather(1, actions.long().unsqueeze(-1)).squeeze(-1)
        legal = action_mask.bool()
        probs = log_probs_all.exp()
        entropy = -(torch.where(legal, probs * log_probs_all, torch.zeros_like(probs)).sum(dim=-1) * w_f).sum()
        if self._kl_prior_direction == "reverse":
            kl_prior_per = torch.where(
                legal,
                probs * (log_probs_all - prior_lp_all).clamp(-100.0, 100.0),
                torch.zeros_like(probs),
            ).sum(dim=-1)
        else:
            prior_p_all = prior_lp_all.exp()
            kl_prior_per = torch.where(
                legal,
                prior_p_all * (prior_lp_all - log_probs_all).clamp(-100.0, 100.0),
                torch.zeros_like(prior_p_all),
            ).sum(dim=-1)
        kl_prior = (kl_prior_per * w_f).sum()
        kl_ks = self._discrete_forward_kl_probs(log_probs_all, legal, ks_probs, w_f)
        log_ratio = (new_lp - old_log_probs.float()).clamp(-20.0, 20.0)
        ratio = log_ratio.exp()
        clip_eps = self.cfg.clip_range
        pg1 = ratio * advantages.float()
        pg2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * advantages.float()
        pg_loss = -(torch.min(pg1, pg2) * w_f).sum()
        actor_loss = (
            pg_loss
            - ent_coef.float() * entropy
            + kl_prior_coef.float() * kl_prior
            + ks_coef.float() * kl_ks
        )
        with torch.no_grad():
            approx_kl = (((ratio - 1.0) - log_ratio) * w_f).sum()
            clip_frac = (((ratio - 1.0).abs() > clip_eps).float() * w_f).sum()
        return (
            actor_loss,
            pg_loss.detach(),
            entropy.detach(),
            approx_kl,
            clip_frac,
            kl_prior.detach(),
            kl_ks.detach(),
        )

    def _raw_actor_loss_with_magnet_ks(
        self,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
        actions: torch.Tensor,
        old_log_probs: torch.Tensor,
        advantages: torch.Tensor,
        ent_coef: torch.Tensor,
        kl_prior_coef: torch.Tensor,
        ks_probs: torch.Tensor,
        ks_coef: torch.Tensor,
        mb_weights: torch.Tensor,
        pads: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.kl_prior_model is not None
        with torch.no_grad(), self._autocast():
            prior_logits = self.kl_prior_model.actor_logits(
                entities, entity_mask, action_mask, pads=pads
            )
        return self._raw_actor_loss_with_prior_ks(
            entities,
            entity_mask,
            action_mask,
            actions,
            old_log_probs,
            advantages,
            ent_coef,
            prior_logits,
            kl_prior_coef,
            ks_probs,
            ks_coef,
            mb_weights,
            pads,
        )

    def actor_lr_at(self, timesteps: int) -> float:
        base_lr = float(self.cfg.actor_lr)
        warmup = int(self.cfg.actor_lr_warmup_steps)
        if warmup <= 0:
            return base_lr
        rel_steps = max(0, int(timesteps) - self.warmup_origin_step)
        elapsed = max(0, rel_steps - int(self.cfg.critic_warmup_steps))
        scale = min(1.0, max(0.05, elapsed / float(warmup)))
        return base_lr * scale

    @staticmethod
    def _anneal_linear(start: float, end: float, anneal_steps: int, elapsed: int) -> float:
        if anneal_steps <= 0:
            return float(start)
        frac = min(1.0, max(0.0, elapsed / float(anneal_steps)))
        return float(start + frac * (end - start))

    def kl_prior_coef_at(self, timesteps: int) -> float:
        if self.kl_prior_model is None or self.cfg.kl_prior_coef_start <= 0.0:
            return 0.0
        rel_steps = max(0, int(timesteps) - self.warmup_origin_step)
        elapsed = max(0, rel_steps - int(self.cfg.critic_warmup_steps))
        return self._anneal_linear(
            float(self.cfg.kl_prior_coef_start),
            float(self.cfg.kl_prior_coef_end),
            int(self.cfg.kl_prior_anneal_steps),
            elapsed,
        )

    def kickstart_coef_at(self, timesteps: int) -> float:
        if not self._kickstart_enabled:
            return 0.0
        rel_steps = max(0, int(timesteps) - self.warmup_origin_step)
        elapsed = max(0, rel_steps - int(self.cfg.critic_warmup_steps))
        return max(
            0.0,
            self._anneal_linear(
                float(getattr(self.cfg, "kickstart_coef_start", 0.0) or 0.0),
                float(getattr(self.cfg, "kickstart_coef_end", 0.0) or 0.0),
                int(getattr(self.cfg, "kickstart_anneal_steps", 0) or 0),
                elapsed,
            ),
        )

    def spatial_aux_trunk_scale_at(self, timesteps: int) -> float:
        """Return eased trunk-gradient scale in [0.0, 1.0] after head-only warmup."""
        if not self._spatial_aux_enabled:
            return 0.0
        rel_steps = max(0, int(timesteps) - self.warmup_origin_step)
        elapsed = max(0, rel_steps - int(self.cfg.critic_warmup_steps))
        warmup = self._spatial_aux_head_warmup_steps
        if elapsed < warmup:
            return 0.0
        ramp = self._spatial_aux_ramp_steps
        if ramp <= 0:
            return 1.0
        return min(1.0, max(0.0, (elapsed - warmup) / float(ramp)))

    def _resolve_kickstart_teachers_for_mode(self, mode_str: str) -> list[tuple[str, float]] | None:
        if mode_str in self.kickstart_mode_weights:
            return self.kickstart_mode_weights[mode_str]
        if "v" in mode_str:
            parts = mode_str.split("v", 1)
            if len(parts) == 2 and parts[0] != parts[1] and "uneven" in self.kickstart_mode_weights:
                return self.kickstart_mode_weights["uneven"]
        return self.kickstart_mode_weights.get("*")

    @torch.no_grad()
    def _eval_teacher_blend_flat(
        self,
        teachers: list[tuple[str, float]],
        flat_ent: torch.Tensor,
        flat_emask: torch.Tensor,
        flat_amask: torch.Tensor,
        flat_pads: torch.Tensor | None,
        batch_size: int,
    ) -> torch.Tensor:
        n = int(flat_ent.shape[0])
        num_actions = int(self.model.cfg.num_actions)
        out = torch.zeros((n, num_actions), dtype=torch.float32, device=self.device)
        temp = self._kickstart_temp
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            ent_c = flat_ent[start:end]
            emask_c = flat_emask[start:end]
            amask_c = flat_amask[start:end]
            pads_c = flat_pads[start:end] if flat_pads is not None else None
            legal_c = amask_c.bool()
            blend = torch.zeros((end - start, num_actions), dtype=torch.float32, device=self.device)
            for model_key, weight in teachers:
                t_model = self.kickstart_models[model_key]
                with self._autocast():
                    t_logits = t_model.actor_logits(ent_c, emask_c, amask_c, pads=pads_c)
                t_logits_f = torch.where(
                    legal_c,
                    t_logits.float() / temp,
                    torch.full_like(t_logits, -1e9, dtype=torch.float32),
                )
                blend.add_(F.softmax(t_logits_f, dim=-1), alpha=float(weight))
            blend = torch.where(legal_c, blend, torch.zeros_like(blend))
            out[start:end] = blend / blend.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return out

    @torch.no_grad()
    def _compute_kickstart_probs(
        self,
        sel_ent: torch.Tensor,
        sel_emask: torch.Tensor,
        sel_amask: torch.Tensor,
        sel_pad: torch.Tensor | None,
        batch_size: int,
        mode_player_ranges: list[tuple[str, int, int]] | None,
    ) -> torch.Tensor:
        t_len, p_len = int(sel_ent.shape[0]), int(sel_ent.shape[1])
        num_actions = int(self.model.cfg.num_actions)
        if mode_player_ranges:
            ks_probs = torch.zeros((t_len, p_len, num_actions), dtype=torch.float32, device=self.device)
            for mode_str, s, e in mode_player_ranges:
                if e <= s:
                    continue
                teachers = self._resolve_kickstart_teachers_for_mode(mode_str)
                if not teachers:
                    continue
                n_cols = e - s
                flat_n = t_len * n_cols
                f_ent = sel_ent[:, s:e].reshape(flat_n, sel_ent.shape[2], sel_ent.shape[3])
                f_emask = sel_emask[:, s:e].reshape(flat_n, sel_emask.shape[2])
                f_amask = sel_amask[:, s:e].reshape(flat_n, sel_amask.shape[2])
                f_pad = (
                    sel_pad[:, s:e].reshape(flat_n, sel_pad.shape[2], sel_pad.shape[3])
                    if sel_pad is not None
                    else None
                )
                ks_probs[:, s:e] = self._eval_teacher_blend_flat(
                    teachers, f_ent, f_emask, f_amask, f_pad, batch_size
                ).view(t_len, n_cols, num_actions)
            return ks_probs.reshape(t_len * p_len, num_actions)

        flat_n = t_len * p_len
        f_ent = sel_ent.reshape(flat_n, sel_ent.shape[2], sel_ent.shape[3])
        f_emask = sel_emask.reshape(flat_n, sel_emask.shape[2])
        f_amask = sel_amask.reshape(flat_n, sel_amask.shape[2])
        f_pad = (
            sel_pad.reshape(flat_n, sel_pad.shape[2], sel_pad.shape[3])
            if sel_pad is not None
            else None
        )
        out = torch.zeros((flat_n, num_actions), dtype=torch.float32, device=self.device)
        n_blue = 1 + (f_emask[:, 2:4] > 0.5).sum(dim=-1)
        n_orange = (f_emask[:, 4:7] > 0.5).sum(dim=-1)
        pairs_cpu = torch.stack([n_blue, n_orange], dim=-1).unique(dim=0).tolist()
        for b_sz, o_sz in pairs_cpu:
            teachers = self._resolve_kickstart_teachers_for_mode(f"{int(b_sz)}v{int(o_sz)}")
            if not teachers:
                continue
            row_idx = ((n_blue == int(b_sz)) & (n_orange == int(o_sz))).nonzero(as_tuple=False).squeeze(-1)
            if row_idx.numel() == 0:
                continue
            out[row_idx] = self._eval_teacher_blend_flat(
                teachers,
                f_ent[row_idx],
                f_emask[row_idx],
                f_amask[row_idx],
                f_pad[row_idx] if f_pad is not None else None,
                batch_size,
            )
        return out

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
        pads: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert self.phi_replay_model is not None
        n = entities.shape[0]
        out = torch.empty((n,), dtype=torch.float32, device=self.device)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            mb_p = pads[start:end] if pads is not None else None
            with self._autocast():
                out[start:end] = self.phi_replay_model(
                    entities[start:end], entity_mask[start:end], pads=mb_p
                ).float()
        return out

    @torch.no_grad()
    def _compute_phi_replay_pbrs(
        self,
        t_len: int,
        p_len: int,
        flat_entities: torch.Tensor,
        flat_emask: torch.Tensor,
        flat_pads: torch.Tensor | None,
        horizon_entities: torch.Tensor,
        horizon_emask: torch.Tensor,
        horizon_pads: torch.Tensor | None,
        terminals: torch.Tensor,
        boot_count: int,
        boot_t: torch.Tensor,
        boot_p: torch.Tensor,
        boot_entities: torch.Tensor | None,
        boot_emask: torch.Tensor | None,
        boot_pads: torch.Tensor | None,
        batch_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Boundary-aware GPU PBRS: r_phi = gamma_shape * Phi(s') - Phi(s).
        NORMAL (goal) zeroes Phi(s'); TRUNCATED & horizon preserve exact bootstrap potential.
        """
        phi_cur = self._eval_phi_batched(
            flat_entities, flat_emask, batch_size=batch_size, pads=flat_pads
        ).view(t_len, p_len)
        phi_next = torch.empty_like(phi_cur)
        if t_len > 1:
            phi_next[:-1] = phi_cur[1:]
        phi_next[-1] = self._eval_phi_batched(
            horizon_entities, horizon_emask, batch_size=batch_size, pads=horizon_pads
        )
        if boot_count > 0 and boot_entities is not None and boot_emask is not None:
            phi_boot = self._eval_phi_batched(
                boot_entities, boot_emask, batch_size=batch_size, pads=boot_pads
            )
            phi_next[boot_t, boot_p] = phi_boot
        # NORMAL (goal) strictly zeroes successor potential (Ng et al. boundary-aware PBRS)
        phi_next = torch.where(terminals == TERMINAL_NORMAL, torch.zeros_like(phi_next), phi_next)
        r_phi = self.cfg.gamma_shape * phi_next - phi_cur
        return r_phi, phi_cur.mean()

    @torch.no_grad()
    def _eval_critic_all_static(
        self,
        flat_entities: torch.Tensor,
        flat_emask: torch.Tensor,
        flat_pads: torch.Tensor | None,
        horizon_entities: torch.Tensor,
        horizon_emask: torch.Tensor,
        horizon_pads: torch.Tensor | None,
        boot_entities: torch.Tensor | None,
        boot_emask: torch.Tensor | None,
        boot_pads: torch.Tensor | None,
        batch_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Evaluate critic over rollout + horizon + boot using strictly static `batch_size` chunks.

        Avoids full-rollout concatenation copy while guaranteeing `_critic_eval_fn` never sees
        variable batch sizes (eliminating dynamic shapes from tail/horizon/boot_count).
        """
        n_flat = flat_entities.shape[0]
        n_hor = horizon_entities.shape[0]
        n_boot = boot_entities.shape[0] if boot_entities is not None else 0
        out_flat = torch.empty((n_flat, 2), dtype=torch.float32, device=self.device)

        use_static_pad = bool(self.cfg.compile_learner and self.is_cuda)
        n_full = (n_flat // batch_size) * batch_size
        for start in range(0, n_full, batch_size):
            end = start + batch_size
            mb_p = flat_pads[start:end] if flat_pads is not None else None
            vs, vh = self._critic_eval_fn(flat_entities[start:end], flat_emask[start:end], mb_p)
            out_flat[start:end, 0] = vs
            out_flat[start:end, 1] = vh

        # Pack [flat_tail, horizon, boot] into one small buffer and run in static `batch_size` chunks
        tail_e_parts: list[torch.Tensor] = []
        tail_m_parts: list[torch.Tensor] = []
        tail_p_parts: list[torch.Tensor] = []
        n_flat_tail = n_flat - n_full
        if n_flat_tail > 0:
            tail_e_parts.append(flat_entities[n_full:])
            tail_m_parts.append(flat_emask[n_full:])
            if flat_pads is not None:
                tail_p_parts.append(flat_pads[n_full:])
        tail_e_parts.append(horizon_entities)
        tail_m_parts.append(horizon_emask)
        if horizon_pads is not None:
            tail_p_parts.append(horizon_pads)
        if n_boot > 0 and boot_entities is not None and boot_emask is not None:
            tail_e_parts.append(boot_entities)
            tail_m_parts.append(boot_emask)
            if boot_pads is not None:
                tail_p_parts.append(boot_pads)

        comb_e = torch.cat(tail_e_parts, dim=0)
        comb_m = torch.cat(tail_m_parts, dim=0)
        comb_p = torch.cat(tail_p_parts, dim=0) if tail_p_parts else None
        n_comb = comb_e.shape[0]
        out_comb = torch.empty((n_comb, 2), dtype=torch.float32, device=self.device)

        for start in range(0, n_comb, batch_size):
            end = min(start + batch_size, n_comb)
            rem = end - start
            ce = comb_e[start:end]
            cm = comb_m[start:end]
            cp = comb_p[start:end] if comb_p is not None else None
            if use_static_pad and rem < batch_size:
                ce = _pad_to_batch(ce, batch_size)
                cm = _pad_to_batch(cm, batch_size)
                if cp is not None:
                    cp = _pad_to_batch(cp, batch_size)
                vs, vh = self._critic_eval_fn(ce, cm, cp)
                out_comb[start:end, 0] = vs[:rem]
                out_comb[start:end, 1] = vh[:rem]
            else:
                vs, vh = self._critic_eval_fn(ce, cm, cp)
                out_comb[start:end, 0] = vs
                out_comb[start:end, 1] = vh

        cursor = 0
        if n_flat_tail > 0:
            out_flat[n_full:] = out_comb[cursor : cursor + n_flat_tail]
            cursor += n_flat_tail
        horizon_vals = out_comb[cursor : cursor + n_hor]
        cursor += n_hor
        boot_vals = out_comb[cursor : cursor + n_boot] if n_boot > 0 else None
        return out_flat, horizon_vals, boot_vals

    @torch.no_grad()
    def _eval_critic_multi_all_static(
        self,
        flat_entities: torch.Tensor,
        flat_emask: torch.Tensor,
        flat_pads: torch.Tensor | None,
        horizon_entities: torch.Tensor,
        horizon_emask: torch.Tensor,
        horizon_pads: torch.Tensor | None,
        boot_entities: torch.Tensor | None,
        boot_emask: torch.Tensor | None,
        boot_pads: torch.Tensor | None,
        batch_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Single-pass static-shape eval returning `[N, 4]` = `(v_sparse, v_shape, v_short, v_long)`."""
        n_flat = flat_entities.shape[0]
        n_hor = horizon_entities.shape[0]
        n_boot = boot_entities.shape[0] if boot_entities is not None else 0
        out_flat = torch.empty((n_flat, 4), dtype=torch.float32, device=self.device)

        use_static_pad = bool(self.cfg.compile_learner and self.is_cuda)
        n_full = (n_flat // batch_size) * batch_size
        for start in range(0, n_full, batch_size):
            end = start + batch_size
            mb_p = flat_pads[start:end] if flat_pads is not None else None
            vs, vh, vsh, vlg = self._critic_multi_eval_fn(flat_entities[start:end], flat_emask[start:end], mb_p)
            out_flat[start:end, 0] = vs
            out_flat[start:end, 1] = vh
            out_flat[start:end, 2] = vsh
            out_flat[start:end, 3] = vlg

        tail_e_parts: list[torch.Tensor] = []
        tail_m_parts: list[torch.Tensor] = []
        tail_p_parts: list[torch.Tensor] = []
        n_flat_tail = n_flat - n_full
        if n_flat_tail > 0:
            tail_e_parts.append(flat_entities[n_full:])
            tail_m_parts.append(flat_emask[n_full:])
            if flat_pads is not None:
                tail_p_parts.append(flat_pads[n_full:])
        tail_e_parts.append(horizon_entities)
        tail_m_parts.append(horizon_emask)
        if horizon_pads is not None:
            tail_p_parts.append(horizon_pads)
        if n_boot > 0 and boot_entities is not None and boot_emask is not None:
            tail_e_parts.append(boot_entities)
            tail_m_parts.append(boot_emask)
            if boot_pads is not None:
                tail_p_parts.append(boot_pads)

        comb_e = torch.cat(tail_e_parts, dim=0)
        comb_m = torch.cat(tail_m_parts, dim=0)
        comb_p = torch.cat(tail_p_parts, dim=0) if tail_p_parts else None
        n_comb = comb_e.shape[0]
        out_comb = torch.empty((n_comb, 4), dtype=torch.float32, device=self.device)

        for start in range(0, n_comb, batch_size):
            end = min(start + batch_size, n_comb)
            rem = end - start
            ce = comb_e[start:end]
            cm = comb_m[start:end]
            cp = comb_p[start:end] if comb_p is not None else None
            if use_static_pad and rem < batch_size:
                ce = _pad_to_batch(ce, batch_size)
                cm = _pad_to_batch(cm, batch_size)
                if cp is not None:
                    cp = _pad_to_batch(cp, batch_size)
                vs, vh, vsh, vlg = self._critic_multi_eval_fn(ce, cm, cp)
                out_comb[start:end, 0] = vs[:rem]
                out_comb[start:end, 1] = vh[:rem]
                out_comb[start:end, 2] = vsh[:rem]
                out_comb[start:end, 3] = vlg[:rem]
            else:
                vs, vh, vsh, vlg = self._critic_multi_eval_fn(ce, cm, cp)
                out_comb[start:end, 0] = vs
                out_comb[start:end, 1] = vh
                out_comb[start:end, 2] = vsh
                out_comb[start:end, 3] = vlg

        cursor = 0
        if n_flat_tail > 0:
            out_flat[n_full:] = out_comb[cursor : cursor + n_flat_tail]
            cursor += n_flat_tail
        horizon_vals = out_comb[cursor : cursor + n_hor]
        cursor += n_hor
        boot_vals = out_comb[cursor : cursor + n_boot] if n_boot > 0 else None
        return out_flat, horizon_vals, boot_vals

    @torch.no_grad()
    def _eval_actor_log_probs_batched(
        self,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
        actions: torch.Tensor,
        batch_size: int = 4096,
        pads: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compiled static-shape current learner policy log-probs over a rollout for APPO rebase."""
        n = entities.shape[0]
        out = torch.empty((n,), dtype=torch.float32, device=self.device)
        use_static_pad = bool(self.cfg.compile_learner and self.is_cuda)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            rem = end - start
            mb_e = entities[start:end]
            mb_em = entity_mask[start:end]
            mb_am = action_mask[start:end]
            mb_a = actions[start:end]
            mb_p = pads[start:end] if pads is not None else None
            if use_static_pad and rem < batch_size:
                mb_e = _pad_to_batch(mb_e, batch_size)
                mb_em = _pad_to_batch(mb_em, batch_size)
                mb_am = _pad_to_batch(mb_am, batch_size)
                mb_a = _pad_to_batch(mb_a, batch_size)
                if mb_p is not None:
                    mb_p = _pad_to_batch(mb_p, batch_size)
                lp = self._actor_lp_eval_fn(mb_e, mb_em, mb_am, mb_a, mb_p)
                out[start:end] = lp[:rem]
            else:
                out[start:end] = self._actor_lp_eval_fn(mb_e, mb_em, mb_am, mb_a, mb_p)
        return out

    @torch.no_grad()
    def _eval_actor_entropy_batched(
        self,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
        batch_size: int = 4096,
        pads: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute mean policy entropy over alive frames when actor updates were skipped."""
        n = int(entities.shape[0])
        if n == 0:
            return torch.zeros((), dtype=torch.float32, device=self.device)
        if self._compile_learner and self._actor_ent_eval_fn is self._raw_actor_entropy_fwd:
            c_kw: dict[str, Any] = {}
            if self._compile_mode != "default":
                c_kw["mode"] = self._compile_mode
            self._actor_ent_eval_fn = torch.compile(self._raw_actor_entropy_fwd, **c_kw)

        use_static_pad = bool(self.cfg.compile_learner and self.is_cuda)
        ent_weighted_sum = torch.zeros((), dtype=torch.float32, device=self.device)
        alive_sum = torch.zeros((), dtype=torch.float32, device=self.device)
        unweighted_sum = torch.zeros((), dtype=torch.float32, device=self.device)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            rem = end - start
            mb_e = entities[start:end]
            mb_em = entity_mask[start:end]
            mb_am = action_mask[start:end]
            mb_p = pads[start:end] if pads is not None else None
            if use_static_pad and rem < batch_size:
                mb_e = _pad_to_batch(mb_e, batch_size)
                mb_em = _pad_to_batch(mb_em, batch_size)
                mb_am = _pad_to_batch(mb_am, batch_size)
                if mb_p is not None:
                    mb_p = _pad_to_batch(mb_p, batch_size)
                ent_b, alive_b = self._actor_ent_eval_fn(mb_e, mb_em, mb_am, mb_p)
                ent_b = ent_b[:rem]
                alive_b = alive_b[:rem]
            else:
                ent_b, alive_b = self._actor_ent_eval_fn(mb_e, mb_em, mb_am, mb_p)
            ent_weighted_sum = ent_weighted_sum + (ent_b * alive_b).sum()
            alive_sum = alive_sum + alive_b.sum()
            unweighted_sum = unweighted_sum + ent_b.sum()
        return torch.where(
            alive_sum > 1e-8,
            ent_weighted_sum / alive_sum.clamp_min(1e-8),
            unweighted_sum / float(n),
        )

    def update(
        self,
        slot: RolloutSlot,
        *,
        timesteps: int = 0,
        shape_lambda_override: float | None = None,
        gamma_sparse_override: float | None = None,
        ent_coef_override: float | None = None,
        train_player_mask: torch.Tensor | None = None,
        mode_train_slices: list[tuple[int, int]] | None = None,
        mode_player_ranges: list[tuple[str, int, int]] | None = None,
        compute_plasticity: bool = False,
        run_redo: bool | None = None,
        current_step: int | None = None,
    ) -> dict[str, float]:
        t0 = time.perf_counter()
        self._update_count += 1
        self.model.train()

        t_len = slot.steps
        is_compact = bool(getattr(slot, "compact_obs", False))

        # 0) Pre-filter to trained players BEFORE critic eval & GAE when `train_player_mask` is passed
        #    (When AsyncPPORunner pre-filters directly into `RolloutSlot`, `train_player_mask` is None
        #    and `slot.active_players == P_train` with zero copy!)
        if train_player_mask is not None:
            p_mask = train_player_mask.to(device=self.device, dtype=torch.bool)
            p_len = int(p_mask.sum().item())
            if is_compact:
                assert slot.dyn_entities is not None and slot.pad_entities is not None
                assert slot.horizon_dyn is not None and slot.horizon_pad is not None
                sel_ent = slot.dyn_entities[:, p_mask, :, :].contiguous()
                sel_pad: torch.Tensor | None = slot.pad_entities[:, p_mask, :, :].contiguous()
                hor_ent = slot.horizon_dyn[p_mask].contiguous()
                hor_pad: torch.Tensor | None = slot.horizon_pad[p_mask].contiguous()
            else:
                assert slot.entities is not None and slot.horizon_entities is not None
                sel_ent = slot.entities[:, p_mask, :, :].contiguous()
                sel_pad = None
                hor_ent = slot.horizon_entities[p_mask].contiguous()
                hor_pad = None
            sel_emask = slot.entity_mask[:, p_mask, :].contiguous()
            hor_emask = slot.horizon_entity_mask[p_mask].contiguous()
            sel_amask = slot.action_mask[:, p_mask, :].contiguous()
            sel_actions = (
                slot.actions[:, p_mask, :].contiguous()
                if slot.action_dim > 1
                else slot.actions[:, p_mask].contiguous()
            )
            sel_old_lp = slot.log_probs[:, p_mask].contiguous()
            sel_rewards = slot.rewards[:, p_mask, :].contiguous()
            sel_terminals = slot.terminals[:, p_mask].contiguous()

            # Map bootstrap player indices into filtered [0..p_len)
            if slot.boot_count > 0:
                n_raw_boot = slot.boot_count
                full_p = slot.active_players
                p_to_sel = torch.full((full_p,), -1, dtype=torch.long, device=self.device)
                p_to_sel[p_mask] = torch.arange(p_len, dtype=torch.long, device=self.device)
                raw_bp = slot.boot_p[:n_raw_boot]
                mapped_bp = p_to_sel[raw_bp]
                b_keep = mapped_bp >= 0
                boot_t = slot.boot_t[:n_raw_boot][b_keep]
                boot_p = mapped_bp[b_keep]
                n_boot = int(boot_p.shape[0])
                if n_boot > 0:
                    if is_compact:
                        assert slot.boot_dyn is not None and slot.boot_pad is not None
                        boot_ent: torch.Tensor | None = slot.boot_dyn[:n_raw_boot][b_keep]
                        boot_pad: torch.Tensor | None = slot.boot_pad[:n_raw_boot][b_keep]
                    else:
                        assert slot.boot_entities is not None
                        boot_ent = slot.boot_entities[:n_raw_boot][b_keep]
                        boot_pad = None
                    boot_emask: torch.Tensor | None = slot.boot_entity_mask[:n_raw_boot][b_keep]
                else:
                    boot_ent, boot_pad, boot_emask = None, None, None
            else:
                n_boot = 0
                boot_t = slot.boot_t[:0]
                boot_p = slot.boot_p[:0]
                boot_ent, boot_pad, boot_emask = None, None, None
        else:
            p_len = slot.active_players
            if is_compact:
                assert slot.dyn_entities is not None and slot.pad_entities is not None
                assert slot.horizon_dyn is not None and slot.horizon_pad is not None
                sel_ent = slot.dyn_entities
                sel_pad = slot.pad_entities
                hor_ent = slot.horizon_dyn
                hor_pad = slot.horizon_pad
            else:
                assert slot.entities is not None and slot.horizon_entities is not None
                sel_ent = slot.entities
                sel_pad = None
                hor_ent = slot.horizon_entities
                hor_pad = None
            sel_emask = slot.entity_mask
            hor_emask = slot.horizon_entity_mask
            sel_amask = slot.action_mask
            sel_actions = slot.actions
            sel_old_lp = slot.log_probs
            sel_rewards = slot.rewards
            sel_terminals = slot.terminals

            n_boot = slot.boot_count
            boot_t = slot.boot_t[:n_boot]
            boot_p = slot.boot_p[:n_boot]
            if n_boot > 0:
                if is_compact:
                    assert slot.boot_dyn is not None and slot.boot_pad is not None
                    boot_ent = slot.boot_dyn[:n_boot]
                    boot_pad = slot.boot_pad[:n_boot]
                else:
                    assert slot.boot_entities is not None
                    boot_ent = slot.boot_entities[:n_boot]
                    boot_pad = None
                boot_emask = slot.boot_entity_mask[:n_boot]
            else:
                boot_ent, boot_pad, boot_emask = None, None, None

        n_train = t_len * p_len
        mb_size = min(self.cfg.minibatch_size, max(n_train, 1))
        micro_bs = self._resolve_microbatch_size(mb_size)
        eval_bs = self._resolve_eval_batch_size(mb_size, micro_bs)

        train_entities = sel_ent.reshape(n_train, sel_ent.shape[2], sel_ent.shape[3])
        train_pads = (
            sel_pad.reshape(n_train, sel_pad.shape[2], sel_pad.shape[3])
            if sel_pad is not None
            else None
        )
        train_emask = sel_emask.reshape(n_train, sel_emask.shape[2])
        train_amask = sel_amask.reshape(n_train, sel_amask.shape[2])
        train_actions = (
            sel_actions.reshape(n_train, slot.action_dim)
            if slot.action_dim > 1
            else sel_actions.reshape(n_train)
        )
        train_old_lp = sel_old_lp.reshape(n_train)

        # 1) Static-shape critic eval across rollout + horizon + boot in one unified pass
        values_aux: torch.Tensor | None = None
        bootstrap_values_aux: torch.Tensor | None = None
        if self._aux_critic_enabled:
            flat_vals4, horizon_vals4, boot_vals4 = self._eval_critic_multi_all_static(
                train_entities,
                train_emask,
                train_pads,
                hor_ent,
                hor_emask,
                hor_pad,
                boot_ent,
                boot_emask,
                boot_pad,
                batch_size=eval_bs,
            )
            values = flat_vals4[:, :2].view(t_len, p_len, 2)
            values_aux = flat_vals4[:, 2:4].view(t_len, p_len, 2)
            horizon_vals = horizon_vals4[:, :2]
            boot_vals = boot_vals4[:, :2] if boot_vals4 is not None else None
            bootstrap_values_aux = torch.zeros((t_len, p_len, 2), dtype=torch.float32, device=self.device)
            bootstrap_values_aux[-1] = horizon_vals4[:, 2:4]
            if n_boot > 0 and boot_vals4 is not None:
                bootstrap_values_aux[boot_t, boot_p] = boot_vals4[:, 2:4]
        else:
            flat_vals, horizon_vals, boot_vals = self._eval_critic_all_static(
                train_entities,
                train_emask,
                train_pads,
                hor_ent,
                hor_emask,
                hor_pad,
                boot_ent,
                boot_emask,
                boot_pad,
                batch_size=eval_bs,
            )
            values = flat_vals.view(t_len, p_len, 2)

        bootstrap_values = torch.zeros((t_len, p_len, 2), dtype=torch.float32, device=self.device)
        has_bootstrap: torch.Tensor | None = None
        if not (self.cfg.compile_learner and self.is_cuda):
            has_bootstrap = torch.zeros((t_len, p_len), dtype=torch.bool, device=self.device)
            has_bootstrap[-1] = sel_terminals[-1] != TERMINAL_NORMAL

        bootstrap_values[-1] = horizon_vals
        if n_boot > 0 and boot_vals is not None:
            bootstrap_values[boot_t, boot_p] = boot_vals
            if has_bootstrap is not None:
                has_bootstrap[boot_t, boot_p] = True

        # Optional GPU-side learned Phi_replay(s) boundary-aware PBRS into shaping channel
        eff_rewards = sel_rewards
        phi_replay_mean_t: torch.Tensor | None = None
        phi_replay_pbrs_std_t: torch.Tensor | None = None
        if self.phi_replay_model is not None and self.phi_replay_weight > 0.0:
            r_phi, phi_replay_mean_t = self._compute_phi_replay_pbrs(
                t_len,
                p_len,
                train_entities,
                train_emask,
                train_pads,
                hor_ent,
                hor_emask,
                hor_pad,
                sel_terminals,
                n_boot,
                boot_t,
                boot_p,
                boot_ent,
                boot_emask,
                boot_pad,
                eval_bs,
            )
            phi_replay_pbrs_std_t = r_phi.std(unbiased=False)
            eff_rewards = sel_rewards.clone()
            eff_rewards[..., 1] = eff_rewards[..., 1] + self.phi_replay_weight * r_phi

        # 2) Decoupled 2-head GAE (1-kernel Triton backward scan on CUDA)
        cur_gamma_sparse = (
            float(gamma_sparse_override)
            if gamma_sparse_override is not None
            else self.gamma_sparse_at(timesteps)
        )
        advantages_2ch, targets_2ch = self._gae_fn(
            eff_rewards,
            sel_terminals,
            values,
            bootstrap_values,
            gamma_sparse=cur_gamma_sparse,
            gamma_shape=self.cfg.gamma_shape,
            gae_lambda=self.cfg.gae_lambda,
            has_bootstrap=has_bootstrap,
        )

        ev_sparse_t = _explained_variance_t(
            values[..., 0].reshape(-1), targets_2ch[..., 0].reshape(-1)
        )
        ev_shape_t = _explained_variance_t(
            values[..., 1].reshape(-1), targets_2ch[..., 1].reshape(-1)
        )

        shape_lambda = (
            float(shape_lambda_override)
            if shape_lambda_override is not None
            else self.shape_lambda_at(timesteps)
        )
        eff_mode_slices = (
            mode_train_slices
            if (
                self.cfg.normalize_advantages
                and bool(getattr(self.cfg, "normalize_advantages_per_mode", False))
                and mode_train_slices
            )
            else None
        )
        actor_alive_2d = actor_alive_mask(sel_ent) > 0.5
        pol_adv = combine_advantages(
            advantages_2ch,
            shape_weight=shape_lambda,
            normalize=self.cfg.normalize_advantages,
            mode_slices=eff_mode_slices,
            valid_mask=actor_alive_2d,
        ).reshape(n_train)

        flat_tgt_sparse = targets_2ch[..., 0].reshape(n_train)
        flat_tgt_shape = targets_2ch[..., 1].reshape(n_train)

        # Optional KataGo Auxiliary Critic + Multi-Gamma HL-Gauss targets (critic-only, zero policy confound)
        flat_tgt_short: torch.Tensor | None = None
        flat_tgt_long: torch.Tensor | None = None
        flat_tgt_ball: torch.Tensor | None = None
        flat_tgt_boost: torch.Tensor | None = None
        flat_aux_w: torch.Tensor | None = None
        ev_short_t: torch.Tensor | None = None
        ev_long_t: torch.Tensor | None = None
        aux_valid_frac_t: torch.Tensor | None = None
        if self._aux_critic_enabled:
            assert values_aux is not None and bootstrap_values_aux is not None
            aux_rewards_2ch = eff_rewards[..., 0:1].expand(-1, -1, 2).contiguous()
            _, targets_aux_2ch = self._gae_fn(
                aux_rewards_2ch,
                sel_terminals,
                values_aux,
                bootstrap_values_aux,
                gamma_sparse=self._aux_gamma_short,
                gamma_shape=self._aux_gamma_long,
                gae_lambda=self.cfg.gae_lambda,
                has_bootstrap=has_bootstrap,
            )
            ev_short_t = _explained_variance_t(
                values_aux[..., 0].reshape(-1), targets_aux_2ch[..., 0].reshape(-1)
            )
            ev_long_t = _explained_variance_t(
                values_aux[..., 1].reshape(-1), targets_aux_2ch[..., 1].reshape(-1)
            )
            flat_tgt_short = targets_aux_2ch[..., 0].reshape(n_train)
            flat_tgt_long = targets_aux_2ch[..., 1].reshape(n_train)

            tgt_ball6, tgt_boost1, aux_valid_mask = compute_katago_aux_targets(
                sel_ent,
                sel_emask,
                sel_terminals,
                lookahead_steps=self._aux_lookahead_steps,
                equivariant_x_mirror=bool(getattr(self.model, "equivariant_x_mirror", False)),
            )
            aux_valid_frac_t = aux_valid_mask.mean()
            aux_phys_w = torch.where(
                aux_valid_mask > 0.5,
                aux_valid_mask / aux_valid_frac_t.clamp_min(1e-4),
                torch.zeros_like(aux_valid_mask),
            )
            flat_tgt_ball = tgt_ball6.reshape(n_train, 6)
            flat_tgt_boost = tgt_boost1.reshape(n_train)
            flat_aux_w = aux_phys_w.reshape(n_train)

        cur_ent_coef = (
            float(ent_coef_override)
            if ent_coef_override is not None
            else self.ent_coef_at(timesteps)
        )
        self._ent_coef_buf.fill_(cur_ent_coef)
        ent_coef_t = self._ent_coef_buf

        rel_steps = max(0, int(timesteps) - self.warmup_origin_step)
        actor_frozen = rel_steps < int(self.cfg.critic_warmup_steps)
        cur_actor_lr = 0.0 if actor_frozen else self.actor_lr_at(timesteps)
        if not actor_frozen and self.cfg.actor_lr_warmup_steps > 0:
            for pg in self.actor_optimizer.param_groups:
                if isinstance(pg["lr"], torch.Tensor):
                    pg["lr"].fill_(cur_actor_lr)
                else:
                    pg["lr"] = cur_actor_lr
        cur_kl_prior_coef = 0.0 if actor_frozen else self.kl_prior_coef_at(timesteps)
        self._kl_prior_coef_buf.fill_(cur_kl_prior_coef)
        kl_prior_coef_t = self._kl_prior_coef_buf

        cur_ks_coef = 0.0 if actor_frozen else self.kickstart_coef_at(timesteps)
        self._ks_coef_buf.fill_(cur_ks_coef)
        ks_coef_t = self._ks_coef_buf
        train_ks_probs: torch.Tensor | None = None
        if self._kickstart_enabled and cur_ks_coef > 0.0 and not actor_frozen:
            train_ks_probs = self._compute_kickstart_probs(
                sel_ent, sel_emask, sel_amask, sel_pad, eval_bs, mode_player_ranges
            )

        eff_step = int(timesteps) if current_step is None else int(current_step)
        eff_exit_lambda = 0.0
        exit_aux_step_active = False
        if self._exit_aux_active and self._exit_buffer is not None and not actor_frozen:
            eff_exit_lambda = float(
                self._exit_buffer.effective_lambda(
                    self._exit_aux_kl_lambda,
                    eff_step,
                    decay_with_age=self._exit_aux_decay_with_age,
                )
            )
            if eff_exit_lambda > 0.0:
                assert self._lambda_exit_buf is not None
                self._lambda_exit_buf.fill_(eff_exit_lambda)
                exit_aux_step_active = True

        # APPO / V-trace 1-lag decoupling (compiled static-shape actor log-prob pass, zero host sync)
        behavior_kl_t = torch.zeros((), dtype=torch.float32, device=self.device)
        behavior_rho_mean_t = torch.ones((), dtype=torch.float32, device=self.device)
        if (not actor_frozen) and self.cfg.async_learner and self.cfg.appo_rho_clip > 0.0:
            init_lp = self._eval_actor_log_probs_batched(
                train_entities,
                train_emask,
                train_amask,
                train_actions,
                batch_size=eval_bs,
                pads=train_pads,
            )
            beh_log_ratio = (init_lp - train_old_lp).clamp(-20.0, 20.0)
            beh_ratio = beh_log_ratio.exp()
            behavior_kl_t = ((beh_ratio - 1.0) - beh_log_ratio).mean()
            rho = beh_ratio.clamp(max=float(self.cfg.appo_rho_clip))
            behavior_rho_mean_t = rho.mean()
            pol_adv = pol_adv * rho
            train_old_lp = init_lp

        # 3) Minibatch PPO epochs (GPU-side shuffle, static-shape compiled losses + CUDA graphs, async KL guard)
        kl_stop_threshold = 1.5 * self.cfg.target_kl if self.cfg.target_kl > 0 else 0.0
        use_static_pad = bool((self.cfg.compile_learner or self._use_step_graphs) and self.is_cuda)
        full_mb_w = self._get_full_mb_weights(mb_size)
        step_st = (
            self._get_step_graph_state(
                mb_size=mb_size,
                micro_bs=micro_bs,
                train_entities=train_entities,
                train_emask=train_emask,
                train_pads=train_pads,
                train_amask=train_amask,
                train_actions=train_actions,
            )
            if (self._use_step_graphs and use_static_pad)
            else None
        )

        sum_pg_loss = torch.zeros((), dtype=torch.float32, device=self.device)
        sum_entropy = torch.zeros((), dtype=torch.float32, device=self.device)
        sum_kl = torch.zeros((), dtype=torch.float32, device=self.device)
        sum_kl_prior = torch.zeros((), dtype=torch.float32, device=self.device)
        sum_kl_ks = torch.zeros((), dtype=torch.float32, device=self.device)
        sum_clip_frac = torch.zeros((), dtype=torch.float32, device=self.device)
        sum_vs_loss = torch.zeros((), dtype=torch.float32, device=self.device)
        sum_vh_loss = torch.zeros((), dtype=torch.float32, device=self.device)
        sum_vs_short_loss = torch.zeros((), dtype=torch.float32, device=self.device)
        sum_vs_long_loss = torch.zeros((), dtype=torch.float32, device=self.device)
        sum_aux_ball_loss = torch.zeros((), dtype=torch.float32, device=self.device)
        sum_aux_boost_loss = torch.zeros((), dtype=torch.float32, device=self.device)
        sum_critic_grad_norm = torch.zeros((), dtype=torch.float32, device=self.device)
        sum_critic_clip_frac = torch.zeros((), dtype=torch.float32, device=self.device)
        sum_exit_aux_kl: torch.Tensor | None = (
            torch.zeros((), dtype=torch.float32, device=self.device)
            if exit_aux_step_active
            else None
        )
        actor_updates = 0
        critic_updates = 0
        actor_stopped = actor_frozen

        actor_epochs = int(self.cfg.epochs)
        critic_epochs = (
            int(self.cfg.critic_epochs)
            if self.cfg.critic_epochs is not None
            else actor_epochs
        )
        total_epochs = max(actor_epochs, critic_epochs)

        for _epoch in range(total_epochs):
            do_critic = _epoch < critic_epochs
            do_actor_epoch = (not actor_stopped) and (_epoch < actor_epochs)
            if not do_critic and not do_actor_epoch:
                break
            perm = torch.randperm(n_train, device=self.device)
            epoch_kl_sum = torch.zeros((), dtype=torch.float32, device=self.device)
            epoch_actor_steps = 0

            # Async 1-check-lag mid-epoch KL check state on CUDA
            pending_kl_slot = -1
            pending_kl_steps = 0
            next_kl_slot = 0

            for start in range(0, n_train, mb_size):
                do_actor = (not actor_stopped) and (_epoch < actor_epochs)
                if not do_critic and not do_actor:
                    break
                raw_idx = perm[start : start + mb_size]
                rem = int(raw_idx.shape[0])
                if use_static_pad and rem < mb_size:
                    pad_idx = raw_idx[0].expand(mb_size - rem)
                    idx = torch.cat([raw_idx, pad_idx], dim=0)
                    mb_w = torch.zeros((mb_size,), dtype=torch.float32, device=self.device)
                    mb_w[:rem] = 1.0 / float(rem)
                elif rem == mb_size:
                    idx = raw_idx
                    mb_w = full_mb_w
                else:
                    idx = raw_idx
                    mb_w = torch.full((rem,), 1.0 / float(rem), dtype=torch.float32, device=self.device)

                if step_st is not None:
                    # Direct zero-allocation gather into shared static CUDA-graph input buffers
                    torch.index_select(train_entities, 0, idx, out=step_st["s_ent"])
                    torch.index_select(train_emask, 0, idx, out=step_st["s_emask"])
                    if train_pads is not None and step_st["s_pads"] is not None:
                        torch.index_select(train_pads, 0, idx, out=step_st["s_pads"])
                    step_st["s_w"].copy_(mb_w)

                    if do_critic:
                        torch.index_select(flat_tgt_sparse, 0, idx, out=step_st["s_tgt_s"])
                        torch.index_select(flat_tgt_shape, 0, idx, out=step_st["s_tgt_h"])
                        if self._aux_critic_enabled:
                            assert (
                                flat_tgt_short is not None
                                and flat_tgt_long is not None
                                and flat_tgt_ball is not None
                                and flat_tgt_boost is not None
                                and flat_aux_w is not None
                            )
                            torch.index_select(flat_tgt_short, 0, idx, out=step_st["s_tgt_short"])
                            torch.index_select(flat_tgt_long, 0, idx, out=step_st["s_tgt_long"])
                            torch.index_select(flat_tgt_ball, 0, idx, out=step_st["s_tgt_ball"])
                            torch.index_select(flat_tgt_boost, 0, idx, out=step_st["s_tgt_boost"])
                            torch.index_select(flat_aux_w, 0, idx, out=step_st["s_aux_w"])
                        # --- Critic update (single CUDA Graph replay: zero_grad + fwd + bwd + clip + AdamW) ---
                        loss_vs, loss_vh, c_gn, c_cf = self._run_graphed_critic_step(step_st)
                        sum_vs_loss += loss_vs
                        sum_vh_loss += loss_vh
                        if self._aux_critic_enabled:
                            sum_vs_short_loss += step_st["out_vs_short"]
                            sum_vs_long_loss += step_st["out_vs_long"]
                            sum_aux_ball_loss += step_st["out_aux_ball"]
                            sum_aux_boost_loss += step_st["out_aux_boost"]
                        sum_critic_grad_norm += c_gn
                        sum_critic_clip_frac += c_cf
                        critic_updates += 1

                    if not do_actor:
                        continue

                    prior_active = bool(cur_kl_prior_coef > 0.0 and self.kl_prior_model is not None)
                    ks_active = bool(cur_ks_coef > 0.0 and train_ks_probs is not None)
                    if prior_active and ks_active and not exit_aux_step_active:
                        torch.index_select(train_amask, 0, idx, out=step_st["s_amask"])
                        torch.index_select(train_actions, 0, idx, out=step_st["s_act"])
                        torch.index_select(train_old_lp, 0, idx, out=step_st["s_olp"])
                        torch.index_select(pol_adv, 0, idx, out=step_st["s_adv"])
                        torch.index_select(train_ks_probs, 0, idx, out=step_st["s_ks_probs"])
                        pg_loss, entropy, approx_kl, clip_frac, kl_prior, kl_ks = (
                            self._run_graphed_actor_prior_ks_step(step_st)
                        )
                        sum_kl_prior += kl_prior
                        sum_kl_ks += kl_ks
                    elif prior_active:
                        torch.index_select(train_amask, 0, idx, out=step_st["s_amask"])
                        torch.index_select(train_actions, 0, idx, out=step_st["s_act"])
                        torch.index_select(train_old_lp, 0, idx, out=step_st["s_olp"])
                        torch.index_select(pol_adv, 0, idx, out=step_st["s_adv"])
                        if not exit_aux_step_active:
                            pg_loss, entropy, approx_kl, clip_frac, kl_prior = (
                                self._run_graphed_actor_prior_step(step_st)
                            )
                            sum_kl_prior += kl_prior
                        else:
                            mb_ent = step_st["s_ent"]
                            mb_emask = step_st["s_emask"]
                            mb_pads = step_st["s_pads"]
                            self.actor_optimizer.zero_grad(set_to_none=False)
                            accum = int(step_st["accum"])
                            pg_loss = entropy = approx_kl = clip_frac = kl_prior = None
                            for k in range(accum):
                                a = k * micro_bs
                                b = a + micro_bs
                                k_pads = mb_pads[a:b] if mb_pads is not None else None
                                k_loss, k_pg, k_ent_v, k_kl, k_cf, k_klp = self._actor_loss_magnet_fn(
                                    mb_ent[a:b],
                                    mb_emask[a:b],
                                    step_st["s_amask"][a:b],
                                    step_st["s_act"][a:b],
                                    step_st["s_olp"][a:b],
                                    step_st["s_adv"][a:b],
                                    ent_coef_t,
                                    kl_prior_coef_t,
                                    step_st["s_w"][a:b],
                                    k_pads,
                                )
                                k_loss.backward()
                                pg_loss = k_pg if pg_loss is None else (pg_loss + k_pg)
                                entropy = k_ent_v if entropy is None else (entropy + k_ent_v)
                                approx_kl = k_kl if approx_kl is None else (approx_kl + k_kl)
                                clip_frac = k_cf if clip_frac is None else (clip_frac + k_cf)
                                kl_prior = k_klp if kl_prior is None else (kl_prior + k_klp)
                            assert (
                                self._exit_buffer is not None
                                and self._exit_aux_kl_fn is not None
                                and self._lambda_exit_buf is not None
                                and sum_exit_aux_kl is not None
                            )
                            aux_dyn, aux_pad, aux_emask, aux_amask, aux_probs = (
                                self._exit_buffer.sample(
                                    self._exit_aux_batch_size, current_step=eff_step
                                )
                            )
                            aux_loss, aux_kl = self._exit_aux_kl_fn(
                                aux_dyn,
                                aux_pad,
                                aux_emask,
                                aux_amask,
                                aux_probs,
                                self._lambda_exit_buf,
                            )
                            aux_loss.backward()
                            sum_exit_aux_kl += aux_kl
                            if self.cfg.max_grad_norm > 0:
                                torch.nn.utils.clip_grad_norm_(self.actor_params, self.cfg.max_grad_norm)
                            self.actor_optimizer.step()
                            assert pg_loss is not None and entropy is not None and approx_kl is not None
                            assert clip_frac is not None and kl_prior is not None
                            sum_kl_prior += kl_prior
                    elif ks_active and not exit_aux_step_active:
                        torch.index_select(train_amask, 0, idx, out=step_st["s_amask"])
                        torch.index_select(train_actions, 0, idx, out=step_st["s_act"])
                        torch.index_select(train_old_lp, 0, idx, out=step_st["s_olp"])
                        torch.index_select(pol_adv, 0, idx, out=step_st["s_adv"])
                        torch.index_select(train_ks_probs, 0, idx, out=step_st["s_ks_probs"])
                        pg_loss, entropy, approx_kl, clip_frac, kl_ks = (
                            self._run_graphed_actor_ks_step(step_st)
                        )
                        sum_kl_ks += kl_ks
                    else:
                        torch.index_select(train_amask, 0, idx, out=step_st["s_amask"])
                        torch.index_select(train_actions, 0, idx, out=step_st["s_act"])
                        torch.index_select(train_old_lp, 0, idx, out=step_st["s_olp"])
                        torch.index_select(pol_adv, 0, idx, out=step_st["s_adv"])
                        if exit_aux_step_active:
                            assert self._exit_buffer is not None and sum_exit_aux_kl is not None
                            self._ensure_exit_aux_graph_buffers(step_st)
                            self._exit_buffer.sample_into(
                                step_st["s_aux_dyn"],
                                step_st["s_aux_pad"],
                                step_st["s_aux_emask"],
                                step_st["s_aux_amask"],
                                step_st["s_aux_probs"],
                                current_step=eff_step,
                            )
                            pg_loss, entropy, approx_kl, clip_frac, aux_kl = (
                                self._run_graphed_actor_exit_step(step_st)
                            )
                            sum_exit_aux_kl += aux_kl
                        else:
                            pg_loss, entropy, approx_kl, clip_frac = self._run_graphed_actor_step(step_st)
                else:
                    mb_ent = train_entities[idx]
                    mb_emask = train_emask[idx]
                    mb_pads = train_pads[idx] if train_pads is not None else None
                    mb_n = int(idx.shape[0])
                    step_micro = micro_bs if (mb_n % micro_bs == 0 and micro_bs < mb_n) else mb_n

                    if do_critic:
                        mb_tgt_s = flat_tgt_sparse[idx]
                        mb_tgt_h = flat_tgt_shape[idx]
                        # --- Critic update (independent trunk + optimizer; always completes) ---
                        self.critic_optimizer.zero_grad(set_to_none=True)
                        loss_vs = loss_vh = None
                        if self._aux_critic_enabled:
                            assert (
                                flat_tgt_short is not None
                                and flat_tgt_long is not None
                                and flat_tgt_ball is not None
                                and flat_tgt_boost is not None
                                and flat_aux_w is not None
                            )
                            mb_tgt_short = flat_tgt_short[idx]
                            mb_tgt_long = flat_tgt_long[idx]
                            mb_tgt_ball = flat_tgt_ball[idx]
                            mb_tgt_boost = flat_tgt_boost[idx]
                            mb_aux_w = flat_aux_w[idx]
                            loss_sh = loss_lg = loss_bl = loss_bo = None
                            for a in range(0, mb_n, step_micro):
                                b = a + step_micro
                                k_loss, k_vs, k_vh, k_sh, k_lg, k_bl, k_bo = self._critic_loss_aux_fn(
                                    mb_ent[a:b],
                                    mb_emask[a:b],
                                    mb_tgt_s[a:b],
                                    mb_tgt_h[a:b],
                                    mb_tgt_short[a:b],
                                    mb_tgt_long[a:b],
                                    mb_tgt_ball[a:b],
                                    mb_tgt_boost[a:b],
                                    mb_aux_w[a:b],
                                    mb_w[a:b],
                                    mb_pads[a:b] if mb_pads is not None else None,
                                )
                                k_loss.backward()
                                loss_vs = k_vs if loss_vs is None else (loss_vs + k_vs)
                                loss_vh = k_vh if loss_vh is None else (loss_vh + k_vh)
                                loss_sh = k_sh if loss_sh is None else (loss_sh + k_sh)
                                loss_lg = k_lg if loss_lg is None else (loss_lg + k_lg)
                                loss_bl = k_bl if loss_bl is None else (loss_bl + k_bl)
                                loss_bo = k_bo if loss_bo is None else (loss_bo + k_bo)
                            assert loss_sh is not None and loss_lg is not None and loss_bl is not None and loss_bo is not None
                            sum_vs_short_loss += loss_sh
                            sum_vs_long_loss += loss_lg
                            sum_aux_ball_loss += loss_bl
                            sum_aux_boost_loss += loss_bo
                        else:
                            for a in range(0, mb_n, step_micro):
                                b = a + step_micro
                                k_loss, k_vs, k_vh = self._critic_loss_fn(
                                    mb_ent[a:b],
                                    mb_emask[a:b],
                                    mb_tgt_s[a:b],
                                    mb_tgt_h[a:b],
                                    mb_w[a:b],
                                    mb_pads[a:b] if mb_pads is not None else None,
                                )
                                k_loss.backward()
                                loss_vs = k_vs if loss_vs is None else (loss_vs + k_vs)
                                loss_vh = k_vh if loss_vh is None else (loss_vh + k_vh)
                        c_gn, c_cf = self._clip_critic_grads()
                        self.critic_optimizer.step()

                        assert loss_vs is not None and loss_vh is not None
                        sum_vs_loss += loss_vs
                        sum_vh_loss += loss_vh
                        sum_critic_grad_norm += c_gn
                        sum_critic_clip_frac += c_cf
                        critic_updates += 1

                    # --- Actor update (independent trunk + optimizer; respects critic warmup & KL early-stop) ---
                    if not do_actor:
                        continue

                    mb_amask = train_amask[idx]
                    mb_act = train_actions[idx]
                    mb_olp = train_old_lp[idx]
                    mb_adv = pol_adv[idx]
                    self.actor_optimizer.zero_grad(set_to_none=True)
                    pg_loss = entropy = approx_kl = clip_frac = None
                    prior_active = bool(cur_kl_prior_coef > 0.0 and self.kl_prior_model is not None)
                    ks_active = bool(cur_ks_coef > 0.0 and train_ks_probs is not None)
                    if prior_active and ks_active:
                        mb_ks = train_ks_probs[idx]
                        kl_prior = kl_ks = None
                        for a in range(0, mb_n, step_micro):
                            b = a + step_micro
                            k_pads = mb_pads[a:b] if mb_pads is not None else None
                            with torch.no_grad(), self._autocast():
                                k_prior_logits = self.kl_prior_model.actor_logits(
                                    mb_ent[a:b], mb_emask[a:b], mb_amask[a:b], pads=k_pads
                                )
                            k_loss, k_pg, k_ent_v, k_kl, k_cf, k_klp, k_ks = self._actor_loss_prior_ks_fn(
                                mb_ent[a:b],
                                mb_emask[a:b],
                                mb_amask[a:b],
                                mb_act[a:b],
                                mb_olp[a:b],
                                mb_adv[a:b],
                                ent_coef_t,
                                k_prior_logits,
                                kl_prior_coef_t,
                                mb_ks[a:b],
                                ks_coef_t,
                                mb_w[a:b],
                                k_pads,
                            )
                            k_loss.backward()
                            pg_loss = k_pg if pg_loss is None else (pg_loss + k_pg)
                            entropy = k_ent_v if entropy is None else (entropy + k_ent_v)
                            approx_kl = k_kl if approx_kl is None else (approx_kl + k_kl)
                            clip_frac = k_cf if clip_frac is None else (clip_frac + k_cf)
                            kl_prior = k_klp if kl_prior is None else (kl_prior + k_klp)
                            kl_ks = k_ks if kl_ks is None else (kl_ks + k_ks)
                        assert kl_prior is not None and kl_ks is not None
                        sum_kl_prior += kl_prior
                        sum_kl_ks += kl_ks
                    elif prior_active:
                        kl_prior = None
                        for a in range(0, mb_n, step_micro):
                            b = a + step_micro
                            k_pads = mb_pads[a:b] if mb_pads is not None else None
                            with torch.no_grad(), self._autocast():
                                k_prior_logits = self.kl_prior_model.actor_logits(
                                    mb_ent[a:b], mb_emask[a:b], mb_amask[a:b], pads=k_pads
                                )
                            k_loss, k_pg, k_ent_v, k_kl, k_cf, k_klp = self._actor_loss_prior_fn(
                                mb_ent[a:b],
                                mb_emask[a:b],
                                mb_amask[a:b],
                                mb_act[a:b],
                                mb_olp[a:b],
                                mb_adv[a:b],
                                ent_coef_t,
                                k_prior_logits,
                                kl_prior_coef_t,
                                mb_w[a:b],
                                k_pads,
                            )
                            k_loss.backward()
                            pg_loss = k_pg if pg_loss is None else (pg_loss + k_pg)
                            entropy = k_ent_v if entropy is None else (entropy + k_ent_v)
                            approx_kl = k_kl if approx_kl is None else (approx_kl + k_kl)
                            clip_frac = k_cf if clip_frac is None else (clip_frac + k_cf)
                            kl_prior = k_klp if kl_prior is None else (kl_prior + k_klp)
                        assert kl_prior is not None
                        sum_kl_prior += kl_prior
                    elif ks_active:
                        mb_ks = train_ks_probs[idx]
                        kl_ks = None
                        for a in range(0, mb_n, step_micro):
                            b = a + step_micro
                            k_pads = mb_pads[a:b] if mb_pads is not None else None
                            k_loss, k_pg, k_ent_v, k_kl, k_cf, k_ks = self._actor_loss_ks_fn(
                                mb_ent[a:b],
                                mb_emask[a:b],
                                mb_amask[a:b],
                                mb_act[a:b],
                                mb_olp[a:b],
                                mb_adv[a:b],
                                ent_coef_t,
                                mb_ks[a:b],
                                ks_coef_t,
                                mb_w[a:b],
                                k_pads,
                            )
                            k_loss.backward()
                            pg_loss = k_pg if pg_loss is None else (pg_loss + k_pg)
                            entropy = k_ent_v if entropy is None else (entropy + k_ent_v)
                            approx_kl = k_kl if approx_kl is None else (approx_kl + k_kl)
                            clip_frac = k_cf if clip_frac is None else (clip_frac + k_cf)
                            kl_ks = k_ks if kl_ks is None else (kl_ks + k_ks)
                        assert kl_ks is not None
                        sum_kl_ks += kl_ks
                    else:
                        for a in range(0, mb_n, step_micro):
                            b = a + step_micro
                            k_loss, k_pg, k_ent_v, k_kl, k_cf = self._actor_loss_fn(
                                mb_ent[a:b],
                                mb_emask[a:b],
                                mb_amask[a:b],
                                mb_act[a:b],
                                mb_olp[a:b],
                                mb_adv[a:b],
                                ent_coef_t,
                                mb_w[a:b],
                                mb_pads[a:b] if mb_pads is not None else None,
                            )
                            k_loss.backward()
                            pg_loss = k_pg if pg_loss is None else (pg_loss + k_pg)
                            entropy = k_ent_v if entropy is None else (entropy + k_ent_v)
                            approx_kl = k_kl if approx_kl is None else (approx_kl + k_kl)
                            clip_frac = k_cf if clip_frac is None else (clip_frac + k_cf)
                    if exit_aux_step_active:
                        assert (
                            self._exit_buffer is not None
                            and self._exit_aux_kl_fn is not None
                            and self._lambda_exit_buf is not None
                            and sum_exit_aux_kl is not None
                        )
                        aux_dyn, aux_pad, aux_emask, aux_amask, aux_probs = (
                            self._exit_buffer.sample(
                                self._exit_aux_batch_size, current_step=eff_step
                            )
                        )
                        aux_loss, aux_kl = self._exit_aux_kl_fn(
                            aux_dyn,
                            aux_pad,
                            aux_emask,
                            aux_amask,
                            aux_probs,
                            self._lambda_exit_buf,
                        )
                        aux_loss.backward()
                        sum_exit_aux_kl += aux_kl
                    if self.cfg.max_grad_norm > 0:
                        torch.nn.utils.clip_grad_norm_(self.actor_params, self.cfg.max_grad_norm)
                    self.actor_optimizer.step()
                    assert pg_loss is not None and entropy is not None and approx_kl is not None
                    assert clip_frac is not None

                sum_pg_loss += pg_loss
                sum_entropy += entropy
                sum_kl += approx_kl
                sum_clip_frac += clip_frac
                actor_updates += 1
                epoch_kl_sum += approx_kl
                epoch_actor_steps += 1

                # Mid-epoch KL guard: on CUDA use 1-check-lag async D2H copy (zero pipeline drain!),
                # checking prior snapshot once 2 new minibatches have queued.
                if kl_stop_threshold > 0.0 and epoch_actor_steps >= 2 and (epoch_actor_steps % 2 == 0):
                    if self.is_cuda and self._kl_host_buf is not None and self._kl_events is not None:
                        if pending_kl_slot >= 0 and self._kl_events[pending_kl_slot].query():
                            if (
                                float(self._kl_host_buf[pending_kl_slot].item())
                                / float(pending_kl_steps)
                            ) > kl_stop_threshold:
                                actor_stopped = True
                            pending_kl_slot = -1
                        if not actor_stopped:
                            self._kl_host_buf[next_kl_slot].copy_(epoch_kl_sum, non_blocking=True)
                            self._kl_events[next_kl_slot].record()
                            pending_kl_slot = next_kl_slot
                            pending_kl_steps = epoch_actor_steps
                            next_kl_slot ^= 1
                    else:
                        if (epoch_kl_sum.item() / epoch_actor_steps) > kl_stop_threshold:
                            actor_stopped = True

            # End-of-epoch KL guard (needed before entering next epoch; skip after final epoch)
            if (
                not actor_stopped
                and kl_stop_threshold > 0.0
                and epoch_actor_steps > 0
                and (_epoch + 1 < actor_epochs or not self.is_cuda)
            ):
                if (epoch_kl_sum.item() / epoch_actor_steps) > kl_stop_threshold:
                    actor_stopped = True
            elif (
                not actor_stopped
                and kl_stop_threshold > 0.0
                and epoch_actor_steps > 0
                and self.is_cuda
            ):
                # Final epoch: check without extra sync by comparing after batched metrics sync below
                pass

        if actor_updates == 0:
            sum_entropy = self._eval_actor_entropy_batched(
                train_entities,
                train_emask,
                train_amask,
                batch_size=eval_bs,
                pads=train_pads,
            )

        denom_a = max(actor_updates, 1)
        denom_c = max(critic_updates, 1)

        # Exact goals/min per arena (TERMINAL_NORMAL marks all arena players uniformly)
        goal_step_frac_t = (sel_terminals == TERMINAL_NORMAL).float().mean()
        r_sparse_mean_t = eff_rewards[..., 0].mean()
        r_shape_mean_t = eff_rewards[..., 1].mean()
        final_epoch_kl_t = (
            epoch_kl_sum / float(max(epoch_actor_steps, 1))
            if (not actor_frozen and epoch_actor_steps > 0)
            else torch.zeros((), dtype=torch.float32, device=self.device)
        )

        # Single batched GPU -> CPU scalar transfer for ALL update metrics (zero scattered .item() stalls!)
        scalar_tensors = [
            sum_pg_loss,
            sum_entropy,
            sum_kl,
            sum_kl_prior,
            sum_kl_ks,
            sum_clip_frac,
            sum_vs_loss,
            sum_vh_loss,
            sum_critic_grad_norm,
            sum_critic_clip_frac,
            ev_sparse_t,
            ev_shape_t,
            behavior_kl_t,
            behavior_rho_mean_t,
            goal_step_frac_t,
            r_sparse_mean_t,
            r_shape_mean_t,
            final_epoch_kl_t,
        ]
        phi_idx = -1
        if phi_replay_mean_t is not None and phi_replay_pbrs_std_t is not None:
            phi_idx = len(scalar_tensors)
            scalar_tensors.extend([phi_replay_mean_t, phi_replay_pbrs_std_t])
        exit_aux_idx = -1
        if exit_aux_step_active and sum_exit_aux_kl is not None:
            exit_aux_idx = len(scalar_tensors)
            scalar_tensors.append(sum_exit_aux_kl)
        aux_critic_idx = -1
        if self._aux_critic_enabled and ev_short_t is not None and ev_long_t is not None and aux_valid_frac_t is not None:
            aux_critic_idx = len(scalar_tensors)
            scalar_tensors.extend([
                sum_vs_short_loss,
                sum_vs_long_loss,
                sum_aux_ball_loss,
                sum_aux_boost_loss,
                ev_short_t,
                ev_long_t,
                aux_valid_frac_t,
            ])

        vals_cpu = torch.stack(scalar_tensors).detach().cpu().tolist()
        (
            v_pg_loss,
            v_entropy,
            v_kl,
            v_kl_prior,
            v_kl_ks,
            v_clip_frac,
            v_vs_loss,
            v_vh_loss,
            v_critic_grad_norm,
            v_critic_clip_frac,
            ev_sparse,
            ev_shape,
            behavior_kl,
            behavior_rho_mean,
            goal_step_frac,
            r_sparse_mean,
            r_shape_mean,
            final_epoch_kl,
        ) = vals_cpu[:18]

        if (
            not actor_stopped
            and not actor_frozen
            and kl_stop_threshold > 0.0
            and final_epoch_kl > kl_stop_threshold
        ):
            actor_stopped = True

        goals_per_min = float(goal_step_frac) * (60.0 / max(self.step_dt, 1e-6))

        metrics: dict[str, float] = {
            "ppo/policy_loss": float(v_pg_loss) / denom_a,
            "ppo/entropy": float(v_entropy) / denom_a,
            "ppo/ent_coef": cur_ent_coef,
            "ppo/approx_kl": float(v_kl) / denom_a,
            "ppo/behavior_kl": float(behavior_kl),
            "ppo/behavior_rho_mean": float(behavior_rho_mean),
            "ppo/kl_prior": float(v_kl_prior) / denom_a,
            "ppo/kl_prior_coef": cur_kl_prior_coef,
            "ppo/kl_kickstart": float(v_kl_ks) / denom_a,
            "ppo/kl_kickstart_coef": cur_ks_coef,
            "ppo/actor_lr": cur_actor_lr,
            "ppo/actor_frozen": 1.0 if actor_frozen else 0.0,
            "ppo/clip_fraction": float(v_clip_frac) / denom_a,
            "ppo/kl_early_stopped": 1.0 if (actor_stopped and not actor_frozen) else 0.0,
            "ppo/v_sparse_loss": float(v_vs_loss) / denom_c,
            "ppo/v_shape_loss": float(v_vh_loss) / denom_c,
            "ppo/critic_grad_norm": float(v_critic_grad_norm) / denom_c,
            "ppo/critic_clip_frac": float(v_critic_clip_frac) / denom_c,
            "ppo/ev_sparse": float(ev_sparse),
            "ppo/ev_shape": float(ev_shape),
            "ppo/shape_lambda": shape_lambda,
            "ppo/gamma_sparse": cur_gamma_sparse,
            "ppo/goals_per_min": goals_per_min,
            "ppo/reward_sparse_mean": float(r_sparse_mean),
            "ppo/reward_shape_mean": float(r_shape_mean),
            "ppo/boot_count": float(n_boot),
            "ppo/update_ms": (time.perf_counter() - t0) * 1000.0,
        }
        if phi_idx >= 0:
            metrics["ppo/phi_replay_mean"] = float(vals_cpu[phi_idx])
            metrics["ppo/phi_replay_pbrs_std"] = float(vals_cpu[phi_idx + 1])
        if aux_critic_idx >= 0:
            metrics["ppo/aux_v_short_loss"] = float(vals_cpu[aux_critic_idx]) / denom_c
            metrics["ppo/aux_v_long_loss"] = float(vals_cpu[aux_critic_idx + 1]) / denom_c
            metrics["ppo/aux_ball_loss"] = float(vals_cpu[aux_critic_idx + 2]) / denom_c
            metrics["ppo/aux_boost_loss"] = float(vals_cpu[aux_critic_idx + 3]) / denom_c
            metrics["ppo/ev_short"] = float(vals_cpu[aux_critic_idx + 4])
            metrics["ppo/ev_long"] = float(vals_cpu[aux_critic_idx + 5])
            metrics["ppo/aux_valid_frac"] = float(vals_cpu[aux_critic_idx + 6])
        if self._exit_aux_active and self._exit_buffer is not None:
            v_exit_aux_kl = float(vals_cpu[exit_aux_idx]) if exit_aux_idx >= 0 else 0.0
            fresh_n, mean_age = self._exit_buffer_stats(eff_step)
            metrics["exit/ppo_aux_kl_loss"] = (
                v_exit_aux_kl / denom_a if exit_aux_step_active else 0.0
            )
            metrics["exit/ppo_aux_kl_lambda"] = float(eff_exit_lambda)
            metrics["exit/buffer_size"] = float(fresh_n)
            metrics["exit/buffer_mean_age_steps"] = float(mean_age)

        should_redo = (
            bool(run_redo)
            if run_redo is not None
            else bool(
                getattr(self.cfg, "redo_enabled", False)
                and int(getattr(self.cfg, "redo_interval_iters", 0)) > 0
                and (self._update_count % int(self.cfg.redo_interval_iters) == 0)
            )
        )
        if compute_plasticity or should_redo:
            redo_tau = float(getattr(self.cfg, "redo_tau", 0.025))
            with torch.no_grad(), self._autocast():
                sample_n = min(512, n_train)
                s_ent = train_entities[:sample_n]
                s_mask = train_emask[:sample_n]
                s_pads = train_pads[:sample_n] if train_pads is not None else None
                c_feat, c_ffn_acts = self.model.critic_trunk(
                    s_ent, s_mask, pads=s_pads, collect_ffn_activations=True
                )
                if compute_plasticity:
                    a_feat, a_ffn_acts = self.model.actor_trunk(
                        s_ent, s_mask, pads=s_pads, collect_ffn_activations=True
                    )
                    metrics["plasticity/actor_effective_rank"] = effective_feature_rank(a_feat)
                    metrics["plasticity/actor_dormant_frac"] = dormant_neuron_fraction(a_feat)
                    metrics["plasticity/actor_dormant_ffn"] = ffn_dormant_neuron_fraction(
                        a_ffn_acts, tau=redo_tau
                    )
                    metrics["plasticity/critic_effective_rank"] = effective_feature_rank(c_feat)
                    metrics["plasticity/critic_dormant_frac"] = dormant_neuron_fraction(c_feat)
                    metrics["plasticity/critic_dormant_ffn"] = ffn_dormant_neuron_fraction(
                        c_ffn_acts, tau=redo_tau
                    )
                if should_redo:
                    redo_stats = recycle_dormant_ffn_neurons(
                        self.model.critic_trunk,
                        self.critic_optimizer,
                        c_ffn_acts,
                        tau=redo_tau,
                    )
                    metrics["plasticity/critic_redo_recycled"] = redo_stats["recycled_neurons"]
                    metrics["plasticity/critic_redo_frac"] = redo_stats["recycled_frac"]

        # Moving magnet in-place EMA update (R-NaD / MMD): strictly outside CUDA graphs!
        if (
            self.kl_prior_model is not None
            and self._kl_prior_ema_tau > 0.0
            and actor_updates > 0
            and (self._update_count % self._kl_prior_ema_interval_iters == 0)
        ):
            self.update_kl_prior_ema_inplace(self._kl_prior_ema_tau)

        # Optional Dual-Network PPG Auxiliary Phase (Cobbe et al., ICML 2021):
        # Strictly outside Policy-Phase CUDA graphs; critic_trunk/critic_head untouched (E_V=1).
        if self._ppg_aux_enabled and not actor_frozen:
            self._ppg_buffer.append(
                self._subsample_actor_aux_batch(
                    train_entities=train_entities,
                    train_pads=train_pads,
                    train_emask=train_emask,
                    train_amask=train_amask,
                    max_samples=self._ppg_samples_per_iter,
                    flat_tgt_sparse=flat_tgt_sparse,
                )
            )
            if len(self._ppg_buffer) >= self._ppg_n_pi:
                ppg_metrics = self._run_ppg_aux_phase(cur_actor_lr=cur_actor_lr)
                metrics.update(ppg_metrics)

        # Optional Safe Eased-On Actor Spatial Physics Auxiliary Phase (Stage 3.3):
        if self._spatial_aux_enabled and not actor_frozen:
            self._spatial_aux_buffer.append(
                self._subsample_actor_aux_batch(
                    train_entities=train_entities,
                    train_pads=train_pads,
                    train_emask=train_emask,
                    train_amask=train_amask,
                    max_samples=self._spatial_aux_samples_per_iter,
                )
            )
            if len(self._spatial_aux_buffer) >= self._spatial_aux_n_pi:
                s_aux_metrics = self._run_spatial_aux_phase(
                    cur_actor_lr=cur_actor_lr,
                    timesteps=timesteps,
                )
                metrics.update(s_aux_metrics)

        return metrics

    @torch.no_grad()
    def _ppg_record_rollout_sample(
        self,
        *,
        train_entities: torch.Tensor,
        train_pads: torch.Tensor | None,
        train_emask: torch.Tensor,
        train_amask: torch.Tensor,
        flat_tgt_sparse: torch.Tensor,
    ) -> None:
        """Append subsampled PPG batch into CPU buffer via shared helper."""
        self._ppg_buffer.append(
            self._subsample_actor_aux_batch(
                train_entities=train_entities,
                train_pads=train_pads,
                train_emask=train_emask,
                train_amask=train_amask,
                max_samples=self._ppg_samples_per_iter,
                flat_tgt_sparse=flat_tgt_sparse,
            )
        )

    @staticmethod
    @torch.no_grad()
    def _subsample_actor_aux_batch(
        *,
        train_entities: torch.Tensor,
        train_pads: torch.Tensor | None,
        train_emask: torch.Tensor,
        train_amask: torch.Tensor,
        max_samples: int,
        flat_tgt_sparse: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        """Uniformly subsample transitions into CPU RAM buffer (0 MB extra GPU VRAM)."""
        n_total = int(train_entities.shape[0])
        k = min(int(max_samples), n_total)
        if k < n_total:
            idx = torch.randperm(n_total, device=train_entities.device)[:k]
            ent = train_entities.index_select(0, idx)
            pads = train_pads.index_select(0, idx) if train_pads is not None else None
            emask = train_emask.index_select(0, idx)
            amask = train_amask.index_select(0, idx)
            ret_s = flat_tgt_sparse.index_select(0, idx) if flat_tgt_sparse is not None else None
        else:
            ent = train_entities
            pads = train_pads
            emask = train_emask
            amask = train_amask
            ret_s = flat_tgt_sparse

        return {
            "entities": ent.detach().cpu().contiguous(),
            "pads": pads.detach().cpu().contiguous() if pads is not None else None,
            "emask": emask.detach().cpu().contiguous(),
            "amask": amask.detach().cpu().contiguous(),
            "ret_s": ret_s.detach().float().cpu().contiguous() if ret_s is not None else None,
        }

    @torch.no_grad()
    def _cache_actor_aux_log_probs(
        self,
        *,
        all_ent: torch.Tensor,
        all_pads: torch.Tensor | None,
        all_emask: torch.Tensor,
        all_amask: torch.Tensor,
        mb_size: int,
    ) -> torch.Tensor:
        """Cache pre-aux masked log-probabilities log pi_old(.|s) strictly in FP32 on CPU."""
        n_buf = int(all_ent.shape[0])
        num_actions = int(all_amask.shape[-1])
        all_log_p_old = torch.empty((n_buf, num_actions), dtype=torch.float32)
        self.model.eval()
        for start in range(0, n_buf, mb_size):
            end = min(start + mb_size, n_buf)
            mb_ent = all_ent[start:end].to(self.device, non_blocking=True)
            mb_pads = all_pads[start:end].to(self.device, non_blocking=True) if all_pads is not None else None
            mb_emask = all_emask[start:end].to(self.device, non_blocking=True)
            mb_amask = all_amask[start:end].to(self.device, non_blocking=True)
            with self._autocast():
                logits_old = self.model.actor_logits(mb_ent, mb_emask, mb_amask, pads=mb_pads)
            legal_old = mb_amask > 0
            logits_old_f = logits_old.float().masked_fill(~legal_old, -1e9)
            log_p_old = F.log_softmax(logits_old_f, dim=-1).clamp_min(-100.0)
            all_log_p_old[start:end].copy_(log_p_old.cpu())
        return all_log_p_old

    @staticmethod
    def _masked_forward_clone_kl(
        logits_new: torch.Tensor,
        mb_amask: torch.Tensor,
        mb_log_p_old: torch.Tensor,
        alive: torch.Tensor,
        alive_denom: torch.Tensor,
    ) -> torch.Tensor:
        """FP32 action_mask + actor_alive_mask masked forward KL(pi_old || pi_theta)."""
        legal_f = mb_amask > 0
        logits_new_f = logits_new.float().masked_fill(~legal_f, -1e9)
        log_p_new = F.log_softmax(logits_new_f, dim=-1).clamp_min(-100.0)
        p_old = torch.where(legal_f, mb_log_p_old.exp(), torch.zeros_like(mb_log_p_old))
        kl_per = (p_old * (mb_log_p_old - log_p_new)).sum(dim=-1).clamp_min(0.0)
        return (kl_per * alive).sum() / alive_denom

    def _run_ppg_aux_phase(self, *, cur_actor_lr: float) -> dict[str, float]:
        """Run Cobbe et al. (ICML 2021) Dual-Network PPG Auxiliary Phase on actor_trunk + actor_aux_value_head.

        Optimizes strictly in FP32 with action_mask + actor_alive_mask masking:
            L_joint(theta) = L_HLGauss(V_aux_theta(s), returns_sparse) + beta_clone * KL(pi_old(.|s) || pi_theta(.|s))
        Updates actor_trunk + actor_head in-place (preserving Policy-Phase CUDA-graph tensor pointers)
        and leaves critic_trunk / critic_head / critic_optimizer completely untouched (E_V = 1).
        """
        assert self.ppg_aux_optimizer is not None
        assert self.model.actor_aux_value_head is not None
        t_aux0 = time.perf_counter()

        buf = self._ppg_buffer
        self._ppg_buffer = []
        has_pads = buf[0]["pads"] is not None
        all_ent = torch.cat([b["entities"] for b in buf], dim=0)  # type: ignore[arg-type]
        all_pads = torch.cat([b["pads"] for b in buf], dim=0) if has_pads else None  # type: ignore[arg-type]
        all_emask = torch.cat([b["emask"] for b in buf], dim=0)  # type: ignore[arg-type]
        all_amask = torch.cat([b["amask"] for b in buf], dim=0)  # type: ignore[arg-type]
        all_ret_s = torch.cat([b["ret_s"] for b in buf], dim=0)  # type: ignore[arg-type]
        n_buf = int(all_ent.shape[0])
        mb_size = min(self._ppg_aux_minibatch_size, n_buf)

        # Keep actor_trunk + actor_head at cur_actor_lr; actor_aux_value_head at ppg_aux_head_lr (3e-4)
        self.ppg_aux_optimizer.param_groups[0]["lr"] = float(cur_actor_lr)
        self.ppg_aux_optimizer.param_groups[1]["lr"] = float(self._ppg_aux_head_lr)

        all_log_p_old = self._cache_actor_aux_log_probs(
            all_ent=all_ent,
            all_pads=all_pads,
            all_emask=all_emask,
            all_amask=all_amask,
            mb_size=mb_size,
        )

        # Auxiliary-phase epochs over CPU buffer streamed to GPU
        self.model.train()
        aux_head = self.model.actor_aux_value_head
        beta_clone = self._ppg_beta_clone
        sum_v_loss = 0.0
        sum_clone_kl = 0.0
        n_steps = 0

        for _ in range(self._ppg_e_aux):
            perm = torch.randperm(n_buf)
            for start in range(0, n_buf, mb_size):
                idx = perm[start : start + mb_size]
                mb_ent = all_ent.index_select(0, idx).to(self.device, non_blocking=True)
                mb_pads = (
                    all_pads.index_select(0, idx).to(self.device, non_blocking=True)
                    if all_pads is not None
                    else None
                )
                mb_emask = all_emask.index_select(0, idx).to(self.device, non_blocking=True)
                mb_amask = all_amask.index_select(0, idx).to(self.device, non_blocking=True)
                mb_ret_s = all_ret_s.index_select(0, idx).to(self.device, non_blocking=True)
                mb_log_p_old = all_log_p_old.index_select(0, idx).to(self.device, non_blocking=True)

                with self._autocast():
                    logits_new, aux_v_logits, _ = self.model.actor_logits_and_aux_value(
                        mb_ent, mb_emask, mb_amask, pads=mb_pads
                    )

                with torch.amp.autocast(device_type=self.device.type, enabled=False):
                    alive = actor_alive_mask(mb_ent).float()
                    alive_denom = alive.sum().clamp_min(1.0)

                    tgt_probs = aux_head.target_probs(mb_ret_s)
                    log_q = F.log_softmax(aux_v_logits.float(), dim=-1)
                    v_ce_per = -(tgt_probs * log_q).sum(dim=-1)
                    aux_v_loss = (v_ce_per * alive).sum() / alive_denom
                    clone_kl = self._masked_forward_clone_kl(
                        logits_new, mb_amask, mb_log_p_old, alive, alive_denom
                    )
                    loss = aux_v_loss + beta_clone * clone_kl

                # CRITICAL: set_to_none=False preserves p.grad tensor addresses captured by Policy-Phase CUDA graphs!
                self.ppg_aux_optimizer.zero_grad(set_to_none=False)
                loss.backward()
                if self._ppg_aux_max_grad_norm > 0.0:
                    torch.nn.utils.clip_grad_norm_(
                        self._ppg_all_params, self._ppg_aux_max_grad_norm
                    )
                self.ppg_aux_optimizer.step()

                sum_v_loss += float(aux_v_loss.detach().item())
                sum_clone_kl += float(clone_kl.detach().item())
                n_steps += 1

        self.ppg_aux_optimizer.zero_grad(set_to_none=False)

        ev_n = min(8192, n_buf)
        with torch.no_grad():
            ev_ent = all_ent[:ev_n].to(self.device, non_blocking=True)
            ev_pads = all_pads[:ev_n].to(self.device, non_blocking=True) if all_pads is not None else None
            ev_emask = all_emask[:ev_n].to(self.device, non_blocking=True)
            ev_amask = all_amask[:ev_n].to(self.device, non_blocking=True)
            ev_ret_s = all_ret_s[:ev_n].to(self.device, non_blocking=True)
            with self._autocast():
                _, _, ev_aux_v = self.model.actor_logits_and_aux_value(
                    ev_ent, ev_emask, ev_amask, pads=ev_pads
                )
            ev_alive = actor_alive_mask(ev_ent) > 0.5
            if int(ev_alive.sum().item()) > 1:
                aux_ev = float(
                    _explained_variance_t(ev_aux_v[ev_alive].float(), ev_ret_s[ev_alive].float()).item()
                )
            else:
                aux_ev = 0.0

        self._ppg_phases_completed += 1
        phase_ms = (time.perf_counter() - t_aux0) * 1000.0
        denom = max(1, n_steps)
        return {
            "ppg/aux_v_loss": sum_v_loss / denom,
            "ppg/clone_kl": sum_clone_kl / denom,
            "ppg/aux_ev": aux_ev,
            "ppg/phase_ms": phase_ms,
            "ppg/phases_completed": float(self._ppg_phases_completed),
        }

    def _run_spatial_aux_phase(
        self, *, cur_actor_lr: float, timesteps: int
    ) -> dict[str, float]:
        """Run Safe Eased-On Actor Spatial Physics Auxiliary Phase (Stage 3.3).

        Two-stage easing protects `actor_trunk.pool_norm` from gradient shock:
          1) Head warmup (`elapsed < spatial_aux_head_warmup_steps`): `trunk_grad_scale = 0.0`
             via `features.detach()` AND zero LR on actor params — only `actor_aux_spatial_head` updates.
          2) Ramp (`0.0 -> 1.0` over `spatial_aux_ramp_steps`): gently flows `coef * loss_spatial`
             into `actor_trunk` guarded by `beta_clone * KL(pi_old || pi_theta)`.
        """
        assert self.spatial_aux_optimizer is not None
        assert self.model.actor_aux_spatial_head is not None
        t_aux0 = time.perf_counter()

        buf = self._spatial_aux_buffer
        self._spatial_aux_buffer = []
        has_pads = buf[0]["pads"] is not None
        all_ent = torch.cat([b["entities"] for b in buf], dim=0)  # type: ignore[arg-type]
        all_pads = torch.cat([b["pads"] for b in buf], dim=0) if has_pads else None  # type: ignore[arg-type]
        all_emask = torch.cat([b["emask"] for b in buf], dim=0)  # type: ignore[arg-type]
        all_amask = torch.cat([b["amask"] for b in buf], dim=0)  # type: ignore[arg-type]
        n_buf = int(all_ent.shape[0])
        mb_size = min(self._spatial_aux_minibatch_size, n_buf)

        trunk_scale = self.spatial_aux_trunk_scale_at(timesteps)
        actor_lr_eff = 0.0 if trunk_scale <= 0.0 else float(cur_actor_lr)
        self.spatial_aux_optimizer.param_groups[0]["lr"] = actor_lr_eff
        self.spatial_aux_optimizer.param_groups[1]["lr"] = float(self._spatial_aux_head_lr)

        all_log_p_old = self._cache_actor_aux_log_probs(
            all_ent=all_ent,
            all_pads=all_pads,
            all_emask=all_emask,
            all_amask=all_amask,
            mb_size=mb_size,
        )

        self.model.train()
        coef = self._spatial_aux_coef
        beta_clone = self._spatial_aux_beta_clone
        sum_mse = 0.0
        sum_kl = 0.0
        n_steps = 0

        for _ in range(self._spatial_aux_e_aux):
            perm = torch.randperm(n_buf)
            for start in range(0, n_buf, mb_size):
                idx = perm[start : start + mb_size]
                mb_ent = all_ent.index_select(0, idx).to(self.device, non_blocking=True)
                mb_pads = (
                    all_pads.index_select(0, idx).to(self.device, non_blocking=True)
                    if all_pads is not None
                    else None
                )
                mb_emask = all_emask.index_select(0, idx).to(self.device, non_blocking=True)
                mb_amask = all_amask.index_select(0, idx).to(self.device, non_blocking=True)
                mb_log_p_old = all_log_p_old.index_select(0, idx).to(self.device, non_blocking=True)

                with self._autocast():
                    logits_new, pred_phys = self.model.actor_logits_and_spatial_aux(
                        mb_ent,
                        mb_emask,
                        mb_amask,
                        pads=mb_pads,
                        trunk_grad_scale=trunk_scale,
                    )

                with torch.amp.autocast(device_type=self.device.type, enabled=False):
                    alive = actor_alive_mask(mb_ent).float()
                    alive_denom = alive.sum().clamp_min(1.0)
                    tgt_phys = extract_spatial_physics_targets(mb_ent)
                    mse_per = (pred_phys.float() - tgt_phys).square().mean(dim=-1)
                    spatial_mse = (mse_per * alive).sum() / alive_denom
                    if trunk_scale > 0.0:
                        clone_kl = self._masked_forward_clone_kl(
                            logits_new, mb_amask, mb_log_p_old, alive, alive_denom
                        )
                        loss = (coef * spatial_mse) + (beta_clone * clone_kl)
                    else:
                        clone_kl = torch.zeros((), dtype=torch.float32, device=self.device)
                        loss = spatial_mse

                # CRITICAL: set_to_none=False preserves p.grad tensor addresses captured by Policy-Phase CUDA graphs!
                self.spatial_aux_optimizer.zero_grad(set_to_none=False)
                loss.backward()
                if self._spatial_aux_max_grad_norm > 0.0:
                    clip_params = (
                        self._spatial_aux_head_params
                        if trunk_scale <= 0.0
                        else self._spatial_aux_all_params
                    )
                    torch.nn.utils.clip_grad_norm_(
                        clip_params, self._spatial_aux_max_grad_norm
                    )
                self.spatial_aux_optimizer.step()

                sum_mse += float(spatial_mse.detach().item())
                sum_kl += float(clone_kl.detach().item())
                n_steps += 1

        self.spatial_aux_optimizer.zero_grad(set_to_none=False)

        ev_n = min(4096, n_buf)
        with torch.no_grad():
            ev_ent = all_ent[:ev_n].to(self.device, non_blocking=True)
            ev_pads = all_pads[:ev_n].to(self.device, non_blocking=True) if all_pads is not None else None
            ev_emask = all_emask[:ev_n].to(self.device, non_blocking=True)
            ev_amask = all_amask[:ev_n].to(self.device, non_blocking=True)
            with self._autocast():
                _, ev_pred = self.model.actor_logits_and_spatial_aux(
                    ev_ent, ev_emask, ev_amask, pads=ev_pads, trunk_grad_scale=0.0
                )
            ev_alive = actor_alive_mask(ev_ent) > 0.5
            if int(ev_alive.sum().item()) > 1:
                ev_tgt = extract_spatial_physics_targets(ev_ent)
                spatial_r2 = float(
                    _explained_variance_t(
                        ev_pred[ev_alive].float().reshape(-1),
                        ev_tgt[ev_alive].float().reshape(-1),
                    ).item()
                )
            else:
                spatial_r2 = 0.0

        self._spatial_aux_phases_completed += 1
        phase_ms = (time.perf_counter() - t_aux0) * 1000.0
        denom = max(1, n_steps)
        return {
            "spatial_aux/mse": sum_mse / denom,
            "spatial_aux/clone_kl": sum_kl / denom,
            "spatial_aux/r2": spatial_r2,
            "spatial_aux/trunk_scale": float(trunk_scale),
            "spatial_aux/phase_ms": phase_ms,
            "spatial_aux/phases_completed": float(self._spatial_aux_phases_completed),
        }
