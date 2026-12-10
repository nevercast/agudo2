"""Unified Teacher interface for offline distillation into EntityTx.

Supports:
  - External RocketSim-native teachers: `nexto`, `necto`, `element`, `london`, `chronos`
  - Legacy / native `EntityTx` checkpoint bundles (either `factored8` or `discrete90`)

Provides:
  - `denoised_targets(...)`: fixed-temperature confidence-preserving target probabilities
    (Rusu et al., 2016; in `factored8` [B, 29] or `discrete90` [B, 90]) + teacher argmax
    controls [B, 8] + entropy diagnostics + optional `[B, 90]` masked logits (`return_logits90=True`).
  - `factored29_logits_to_action90_logits(...)`: exact joint log-likelihood projection from
    `factored8` [B, 29] logits onto `Action90V2` [B, 90] masked logits for Stage 2 Gumbel MuZero search.
  - `act_batch_controls(...)` / `act_batch_controls_gpu(...)`: fast batched greedy/sampled
    controls (with CRN `shared_gumbel` support) for rollouts, search, and Stage 3 PPO.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from rl.distill.fast_obs import (
    BatchedGalactusBallPredictor,
    build_chronos_obs_batch,
    build_element_obs_batch,
    build_galactus_obs_batch,
    build_london_obs_batch,
    build_necto_obs_batch,
    build_nexto_obs_batch,
)
from rl.distill.losses import (
    fixed_temperature_target,
    fixed_temperature_target_factored,
    solve_entropy_capped_temperature,
    solve_entropy_capped_temperature_factored,
)
from rl.eval.bots import (
    ACTION90_MIRROR_X_T,
    ACTION_TABLE_90,
    ChronosBot,
    ElementBot,
    GalactusBot,
    LondonBot,
    NectoBot,
    NextoBot,
)
from rl.models import (
    ActorCriticEntityTx,
    FACTORED_OFFSETS,
    FACTORED_TOTAL_LOGITS,
    controls_to_factored_bins,
    factored_active_axis_mask,
    factored_bins_to_controls,
    greedy_factored_controls,
)
from rl.models.heads import NEG_INF_MASK_VALUE, _logits29_to_padded8x5
from rl.zoo.bundle import load_checkpoint_bundle

REPO_ROOT = Path(__file__).resolve().parents[2]
EXTERNAL_TEACHERS = frozenset({"necto", "nexto", "element", "london", "chronos", "galactus"})
MULTIMODE_TEACHERS = frozenset({"necto", "nexto", "chronos", "galactus"})
# Default confidence-preserving constant softmax temperature per teacher.
# GigaLearnCPP teachers (Chronos, GalactusV2) have flat raw logits (H~3.1-4.05 nats at T=1.0),
# so T=0.15 (Chronos) and T=0.10 (Galactus) sharpen decisive states monotonically to H~1.0-1.8 nats
# without inverting confidence across states.
DEFAULT_TEACHER_TEMP: dict[str, float] = {
    "chronos": 0.15,
    "galactus": 0.10,
    "london": 1.0,
    "nexto": 1.0,
    "necto": 1.0,
    "element": 1.0,
}


def build_m90_to_29() -> torch.Tensor:
    """Constant [90, 29] matrix mapping Action90 probs -> exact factored8 marginals."""
    bins90 = controls_to_factored_bins(torch.from_numpy(ACTION_TABLE_90.astype(np.float32)))  # [90, 8]
    m = torch.zeros((90, FACTORED_TOTAL_LOGITS), dtype=torch.float32)
    for a in range(90):
        for k in range(8):
            m[a, FACTORED_OFFSETS[k] + int(bins90[a, k].item())] = 1.0
    return m


M_90_TO_29: torch.Tensor = build_m90_to_29()
BINS_90_TO_8: torch.Tensor = controls_to_factored_bins(
    torch.from_numpy(ACTION_TABLE_90.astype(np.float32))
).long()  # [90, 8]


def _build_action90_phys_proj_table() -> tuple[torch.Tensor, int, int, int]:
    """Build exact [8, 90] physical-equivalence projection table for Action90V2 legal masks.

    Unmasked DefaultAction(90) teachers (Nexto, London, Chronos) frequently place top probability
    mass on physically equivalent duplicate actions outside our Action90V2 mask (~36% of steps for
    Nexto: e.g., air-block `jump=0` actions while grounded, ground-block actions while airborne,
    or `boost=1` actions at 0 boost). Naively masking logits with `-1e9` discards the teacher's
    intended controls and collapses Nexto's own winrate vs unmasked Nexto to ~25%. Instead, we
    marginalize (`scatter_add_`) each masked action's probability mass onto its exact physically
    equivalent legal Action90V2 index across all 8 `(is_on_ground, no_boost, allow_jump)` regimes.
    """
    tbl = ACTION_TABLE_90
    jump_probe_idx = next(
        i for i in range(90)
        if tbl[i, 2] == 0.0 and tbl[i, 3] == 0.0 and tbl[i, 4] == 0.0 and tbl[i, 5] == 1.0 and tbl[i, 6] == 0.0
    )
    ground_probe_idx = 0   # throttle=-1, steer=-1, boost=0, hb=0 -> legal iff is_on_ground
    boost_probe_idx = 18   # throttle=1,  steer=0,  boost=1, hb=0 -> legal iff not no_boost

    proj = torch.zeros((8, 90), dtype=torch.long)
    for g in (0, 1):
        for nb in (0, 1):
            for aj in (0, 1):
                regime = g * 4 + nb * 2 + aj
                mask = []
                for i in range(90):
                    a = tbl[i]
                    base = (i < 24) if g else ((a[5] == 0.0) if i >= 24 else (a[0] == a[6] and a[7] == 0.0))
                    m = base or (bool(aj) and a[5] != 0.0)
                    if nb and a[6] != 0.0:
                        m = False
                    mask.append(m)
                assert mask[ground_probe_idx] == bool(g)
                assert mask[boost_probe_idx] == (not bool(nb))
                assert mask[jump_probe_idx] == bool(aj)
                legal = [j for j, m in enumerate(mask) if m]
                for i in range(90):
                    if mask[i]:
                        proj[regime, i] = i
                        continue
                    c = tbl[i]
                    want_b = 0.0 if nb else float(c[6])
                    want_j = 0.0 if not aj else float(c[5])
                    if g == 1 and want_j < 0.5:
                        best_j = min(
                            legal,
                            key=lambda j: (
                                abs(float(tbl[j, 0]) - float(c[0])) * 4.0
                                + abs(float(tbl[j, 1]) - float(c[1])) * 4.0
                                + abs(float(tbl[j, 5])) * 20.0
                                + abs(float(tbl[j, 6]) - want_b) * 4.0
                                + abs(float(tbl[j, 7]) - float(c[7])) * 2.0
                            ),
                        )
                    else:
                        best_j = min(
                            legal,
                            key=lambda j: (
                                abs(float(tbl[j, 2]) - float(c[2])) * 4.0
                                + abs(float(tbl[j, 3]) - float(c[3])) * 4.0
                                + abs(float(tbl[j, 4]) - float(c[4])) * 4.0
                                + abs(float(tbl[j, 5]) - want_j) * 20.0
                                + abs(float(tbl[j, 6]) - want_b) * 4.0
                            ),
                        )
                    proj[regime, i] = best_j
    return proj, ground_probe_idx, boost_probe_idx, jump_probe_idx


ACTION90_PHYS_PROJ_8x90, _A90_GROUND_PROBE, _A90_BOOST_PROBE, _A90_JUMP_PROBE = _build_action90_phys_proj_table()


def project_probs90_to_legal_mask(probs90: torch.Tensor, action_mask: torch.Tensor) -> torch.Tensor:
    """Marginalize unmasked [B, 90] teacher probabilities onto physically equivalent legal Action90V2 indices."""
    am_bool = action_mask.to(device=probs90.device).bool()
    g = am_bool[:, _A90_GROUND_PROBE].long()
    nb = (~am_bool[:, _A90_BOOST_PROBE]).long()
    aj = am_bool[:, _A90_JUMP_PROBE].long()
    regime = g * 4 + nb * 2 + aj  # [B] in 0..7
    tbl = ACTION90_PHYS_PROJ_8x90.to(device=probs90.device)
    proj_idx = tbl.index_select(0, regime)  # [B, 90]
    p_legal = torch.zeros_like(probs90, dtype=torch.float32)
    p_legal.scatter_add_(1, proj_idx, probs90.float())
    p_legal = p_legal * am_bool.float()
    z = p_legal.sum(dim=-1, keepdim=True)
    # Defensive fallback if an unexpected mask pattern occurs
    bad = z <= 1e-8
    if bad.any():
        uni = am_bool.float() / am_bool.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
        p_legal = torch.where(bad, uni, p_legal / z.clamp_min(1e-8))
    else:
        p_legal = p_legal / z
    return p_legal


def _embed_3_to_5(p3: torch.Tensor) -> torch.Tensor:
    z = torch.zeros_like(p3[:, 0:1])
    return torch.cat([p3[:, 0:1], z, p3[:, 1:2], z, p3[:, 2:3]], dim=-1)


def _probs29_to_pseudo_logits29(probs29: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Convert [B, 29] probabilities into [B, 29] pseudo-logits, masking structurally zero bins.

    Bins with exact zero probability (e.g., the impossible `-0.5`/`+0.5` half-bins created
    by `_embed_3_to_5` for 3-bin teachers like Necto and Element) are set to
    `NEG_INF_MASK_VALUE` rather than `log(eps)` so `fixed_temperature_target_factored`
    with `teacher_temp != 1.0` never leaks probability mass onto impossible bins.
    """
    parts = []
    for k in range(8):
        s, e = FACTORED_OFFSETS[k], FACTORED_OFFSETS[k + 1]
        p = probs29[:, s:e].float()
        pos = p > 0.0
        any_pos = pos.any(dim=-1, keepdim=True)
        pos = torch.where(any_pos, pos, torch.ones_like(pos))
        lp = torch.where(
            pos,
            torch.log(p.clamp_min(eps)),
            torch.full_like(p, NEG_INF_MASK_VALUE),
        )
        parts.append(lp)
    return torch.cat(parts, dim=-1)


def factored29_logits_to_action90_logits(
    logits29: torch.Tensor,
    action_mask90: torch.Tensor,
    active_mask8: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute exact joint log-likelihoods over `Action90V2` directly from `factored8` logits.

    Computes:
        z_90(a) = sum_{k=0}^{7} active_k * log_softmax(z_k)[bin_{a, k}]
    for every legal action `a in {0, ..., 89}`, masking illegal actions (`~action_mask90`)
    with `NEG_INF_MASK_VALUE`.
    """
    device = logits29.device
    z = logits29.float()
    bsz = z.shape[0]
    padded = _logits29_to_padded8x5(z)  # [B, 8, 5]
    legal_bins = padded > -1e8
    any_leg = legal_bins.any(dim=-1, keepdim=True)
    legal_bins = torch.where(any_leg, legal_bins, torch.ones_like(legal_bins))
    lp8x5 = F.log_softmax(padded.masked_fill(~legal_bins, NEG_INF_MASK_VALUE), dim=-1)  # [B, 8, 5]

    bins90 = BINS_90_TO_8.to(device)  # [90, 8]
    idx = bins90.t().unsqueeze(0).expand(bsz, 8, 90)  # [B, 8, 90]
    gathered = lp8x5.gather(2, idx)  # [B, 8, 90]
    if active_mask8 is not None:
        act = active_mask8.to(device=device, dtype=torch.float32).unsqueeze(-1)  # [B, 8, 1]
        gathered = torch.where(act > 0.0, gathered * act, torch.zeros_like(gathered))
    logits90 = gathered.sum(dim=1)  # [B, 90]
    legal90 = action_mask90.to(device).bool()
    return logits90.masked_fill(~legal90, NEG_INF_MASK_VALUE)


def probs29_to_action90_logits(
    probs29: torch.Tensor,
    action_mask90: torch.Tensor,
    active_mask8: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Project factored8 [B, 29] probabilities onto Action90V2 [B, 90] joint log-likelihoods."""
    device = probs29.device
    bins90 = BINS_90_TO_8.to(device)  # [90, 8]
    bsz = probs29.shape[0]
    logits90 = torch.zeros((bsz, 90), dtype=torch.float32, device=device)
    for k in range(8):
        s, e = FACTORED_OFFSETS[k], FACTORED_OFFSETS[k + 1]
        p_k = probs29[:, s:e].float().clamp_min(eps)
        p_k = p_k / p_k.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        lp_k = torch.log(p_k.clamp_min(eps))  # [B, D_k]
        # Gather log prob for each of the 90 actions' bin on axis k -> [B, 90]
        idx_k = bins90[:, k].unsqueeze(0).expand(bsz, 90)
        contrib = lp_k.gather(1, idx_k)
        if active_mask8 is not None:
            contrib = contrib * active_mask8[:, k : k + 1].float().to(device)
        logits90 = logits90 + contrib
    legal = action_mask90.to(device).bool()
    return logits90.masked_fill(~legal, NEG_INF_MASK_VALUE)


@dataclass
class TeacherOutput:
    """Unified batch output from any teacher model."""

    target_probs: torch.Tensor   # [B, 29] for factored8 student OR [B, 90] for discrete90 student
    controls: np.ndarray         # [B, 8]  float32 teacher argmax controls
    temps: torch.Tensor          # [B]     float32 applied target temperatures
    ent_before: torch.Tensor     # [B]     float32 raw teacher entropy (T=1.0)
    ent_after: torch.Tensor      # [B]     float32 target entropy after temperature scaling
    logits90: torch.Tensor | None = None  # [B, 90] optional world-frame masked logits


class DistillTeacher:
    """Wraps any external bot or legacy EntityTx checkpoint bundle as a distillation teacher."""

    def __init__(
        self,
        teacher_spec: str | Path,
        *,
        device: str | torch.device = "cpu",
        repo_root: str | Path = REPO_ROOT,
    ) -> None:
        self.spec = str(teacher_spec)
        self.device = torch.device(device)
        self.repo_root = Path(repo_root)
        key = self.spec.strip().lower()

        if key in EXTERNAL_TEACHERS:
            self.kind = "external"
            self.name = key
            self.supported_modes = [1, 2, 3] if key in MULTIMODE_TEACHERS else [1]
            self.is_action90_native = key in {"nexto", "london", "chronos", "galactus"}
            self.needs_arena_state = True
            tp = self.repo_root / "third_party_bots"
            self._galactus_ball_pred: BatchedGalactusBallPredictor | None = None
            if key == "necto":
                self.bot: Any = NectoBot(tp / "necto" / "necto-model.pt", device=self.device)
            elif key == "nexto":
                self.bot = NextoBot(tp / "nexto" / "nexto-model.pt", device=self.device)
            elif key == "element":
                self.bot = ElementBot(tp / "element" / "model.p", device=self.device)
            elif key == "london":
                self.bot = LondonBot(tp / "redd", device=self.device)
            elif key == "chronos":
                self.bot = ChronosBot(tp / "chronos", device=self.device)
            elif key == "galactus":
                self.bot = GalactusBot(
                    tp / "galactus",
                    device=self.device,
                    collision_meshes_dir=self.repo_root / "assets",
                )
                self._galactus_ball_pred = BatchedGalactusBallPredictor(
                    collision_meshes_dir=self.repo_root / "assets"
                )
            self.entity_model: ActorCriticEntityTx | None = None
        else:
            p = Path(teacher_spec)
            if not p.is_dir():
                raise ValueError(
                    f"Teacher spec {teacher_spec!r} is neither a known external bot "
                    f"({sorted(EXTERNAL_TEACHERS)}) nor an existing EntityTx bundle directory."
                )
            model, meta, _ = load_checkpoint_bundle(p, device=self.device, load_train_state=False)
            model.eval()
            self.kind = "bundle"
            self.name = meta.run_name or p.name
            self.supported_modes = [1, 2, 3]
            self.is_action90_native = not bool(getattr(model, "is_factored", True))
            self.needs_arena_state = False
            self.bot = None
            self._galactus_ball_pred = None
            self.entity_model = model

        self.default_teacher_temp: float = float(DEFAULT_TEACHER_TEMP.get(self.name, 1.0))
        self._m90_to_29 = M_90_TO_29.to(self.device)
        self._action90_mirror_x = ACTION90_MIRROR_X_T.to(self.device)
        self._action_table_90 = torch.from_numpy(ACTION_TABLE_90.astype(np.float32)).to(self.device)

    def reset_caches(self) -> None:
        """Reset any stateful per-arena observation caches (e.g. Galactus ball predictor) between runs/modes."""
        if self._galactus_ball_pred is not None:
            self._galactus_ball_pred.reset()
        if self.bot is not None and hasattr(self.bot, "reset"):
            self.bot.reset()

    @torch.no_grad()
    def _raw_logits90_external_fast(
        self,
        raw_states: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        arena_indices: torch.Tensor,
        player_indices: torch.Tensor,
        action_masks: torch.Tensor,
        *,
        apply_mask: bool = True,
    ) -> torch.Tensor:
        """Zero-dict GPU-vectorized fp32 [B, 90] logits for Chronos, London, or Nexto."""
        ball, cars, pads_cmn = raw_states
        a_idx = arena_indices.to(self.device, dtype=torch.long, non_blocking=True)
        p_idx = player_indices.to(self.device, dtype=torch.long, non_blocking=True)
        am = action_masks.to(self.device, non_blocking=True).bool()

        if self.name == "chronos":
            x, mirror_x = build_chronos_obs_batch(ball, cars, pads_cmn, a_idx, p_idx)
            logits = self.bot.policy(self.bot.shared_head(x)).float()
            # Vectorized GPU un-mirror (replaces Python per-sample loop!)
            logits = torch.where(
                mirror_x.unsqueeze(-1),
                logits.index_select(1, self._action90_mirror_x),
                logits,
            )
            return logits.masked_fill(~am, NEG_INF_MASK_VALUE) if apply_mask else logits

        if self.name == "galactus":
            assert self._galactus_ball_pred is not None
            bp_5x6 = self._galactus_ball_pred.update(ball).to(device=self.device, non_blocking=True)
            x = build_galactus_obs_batch(ball, cars, pads_cmn, bp_5x6, a_idx, p_idx)
            logits = self.bot.policy(self.bot.shared_head(x)).float()
            return logits.masked_fill(~am, NEG_INF_MASK_VALUE) if apply_mask else logits

        if self.name == "london":
            x = build_london_obs_batch(ball, cars, pads_cmn, a_idx, p_idx)
            logits = self.bot.policy(self.bot.shared_head(x)).float()
            return logits.masked_fill(~am, NEG_INF_MASK_VALUE) if apply_mask else logits

        if self.name == "nexto":
            q, kv, m = build_nexto_obs_batch(ball, cars, pads_cmn, a_idx, p_idx)
            bot_dev = self.bot.device
            out, _ = self.bot.actor((q.to(bot_dev), kv.to(bot_dev), m.to(bot_dev)))
            logits = out.reshape(a_idx.shape[0], 90).float().to(self.device)
            return logits.masked_fill(~am, NEG_INF_MASK_VALUE) if apply_mask else logits

        raise RuntimeError(f"_raw_logits90_external_fast called on non-90 teacher {self.name!r}")

    @torch.no_grad()
    def _raw_factored_external_fast(
        self,
        raw_states: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        arena_indices: torch.Tensor,
        player_indices: torch.Tensor,
        entities: torch.Tensor,
        action_masks: torch.Tensor,
        *,
        teacher_temp: float | None = None,
        h_max: float,
        t_min: float,
    ) -> tuple[torch.Tensor, np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Zero-dict GPU-vectorized [B, 29] probs + controls for Necto or Element."""
        ball, cars, pads_cmn = raw_states
        a_idx = arena_indices.to(self.device, dtype=torch.long, non_blocking=True)
        p_idx = player_indices.to(self.device, dtype=torch.long, non_blocking=True)
        bsz = int(a_idx.shape[0])
        active = factored_active_axis_mask(entities.to(self.device), action_masks.to(self.device))
        use_fixed_temp = teacher_temp is not None and float(teacher_temp) > 0.0

        if self.name == "necto":
            q, kv, m = build_necto_obs_batch(ball, cars, pads_cmn, a_idx, p_idx)
            bot_dev = self.bot.device
            out, _ = self.bot.actor((q.to(bot_dev), kv.to(bot_dev), m.to(bot_dev)))
            h0 = out[0].reshape(bsz, 3).float().to(self.device)
            h1 = out[1].reshape(bsz, 3).float().to(self.device)
            h2 = out[2].reshape(bsz, 2).float().to(self.device)
            h3 = out[3].reshape(bsz, 2).float().to(self.device)
            h4 = out[4].reshape(bsz, 2).float().to(self.device)

            p0, p1, p2, p3, p4 = [F.softmax(h, dim=-1) for h in (h0, h1, h2, h3, h4)]
            p_hb0, p_hb1 = p4[:, 0:1], p4[:, 1:2]
            p_yaw3 = torch.cat([p_hb0 * p1[:, 0:1], p_hb1 + p_hb0 * p1[:, 1:2], p_hb0 * p1[:, 2:3]], dim=-1)
            p_rol3 = torch.cat([p_hb1 * p1[:, 0:1], p_hb0 + p_hb1 * p1[:, 1:2], p_hb1 * p1[:, 2:3]], dim=-1)
            raw_p29 = torch.cat(
                [p0, _embed_3_to_5(p1), _embed_3_to_5(p0), _embed_3_to_5(p_yaw3), _embed_3_to_5(p_rol3), p2, p3, p4],
                dim=-1,
            )
            pseudo_z = _probs29_to_pseudo_logits29(raw_p29)
            if use_fixed_temp:
                probs29, temps, ent_b, ent_a = fixed_temperature_target_factored(
                    pseudo_z, active, temperature=float(teacher_temp)
                )
            else:
                probs29, temps, ent_b, ent_a = solve_entropy_capped_temperature_factored(
                    pseudo_z, active, h_max=h_max, t_min=t_min
                )
            a0, a1, a2, a3, a4 = [h.argmax(dim=-1).cpu().numpy() for h in (h0, h1, h2, h3, h4)]
            th = (a0 - 1).astype(np.float32)
            st_v = (a1 - 1).astype(np.float32)
            hb = a4.astype(np.float32)
            ctrls = np.stack(
                [th, st_v, th, st_v * (1.0 - hb), st_v * hb, a2.astype(np.float32), a3.astype(np.float32), hb],
                axis=-1,
            )
            return probs29, ctrls, temps, ent_b, ent_a

        if self.name == "element":
            x = build_element_obs_batch(ball, cars, pads_cmn, a_idx, p_idx)
            cat_logits, ber_logits = self.bot.actor(x)
            cat_logits = cat_logits.float()
            ber_logits = ber_logits.float()
            p_cat = F.softmax(cat_logits, dim=-1)
            p_ber = F.softmax(ber_logits, dim=-1)
            p_j0, p_j1 = p_ber[:, 0, 0:1], p_ber[:, 0, 1:2]
            p_yaw3 = torch.cat(
                [p_j0 * p_cat[:, 3, 0:1], p_j1 + p_j0 * p_cat[:, 3, 1:2], p_j0 * p_cat[:, 3, 2:3]],
                dim=-1,
            )
            raw_p29 = torch.cat(
                [
                    p_cat[:, 0, :],
                    _embed_3_to_5(p_cat[:, 1, :]),
                    _embed_3_to_5(p_cat[:, 2, :]),
                    _embed_3_to_5(p_yaw3),
                    _embed_3_to_5(p_cat[:, 4, :]),
                    p_ber[:, 0, :],
                    p_ber[:, 1, :],
                    p_ber[:, 2, :],
                ],
                dim=-1,
            )
            pseudo_z = _probs29_to_pseudo_logits29(raw_p29)
            if use_fixed_temp:
                probs29, temps, ent_b, ent_a = fixed_temperature_target_factored(
                    pseudo_z, active, temperature=float(teacher_temp)
                )
            else:
                probs29, temps, ent_b, ent_a = solve_entropy_capped_temperature_factored(
                    pseudo_z, active, h_max=h_max, t_min=t_min
                )
            a_cat = cat_logits.argmax(dim=2).cpu().numpy().astype(np.float32)
            a_ber = ber_logits.argmax(dim=2).cpu().numpy().astype(np.float32)
            ctrls = np.concatenate([a_cat, a_ber], axis=1) + self.bot._ACTION_TRANS[None, :]
            ctrls[ctrls[:, 5] > 0.0, 3] = 0.0
            return probs29, ctrls.astype(np.float32), temps, ent_b, ent_a

        raise RuntimeError(f"_raw_factored_external_fast called on unsupported teacher {self.name!r}")

    @torch.no_grad()
    def _raw_logits90_external(
        self,
        arena_states: list[dict[str, Any]],
        player_indices: list[int],
        action_masks: torch.Tensor,
        *,
        apply_mask: bool = True,
    ) -> torch.Tensor:
        """Compute world-frame [B, 90] logits for Nexto, London, or Chronos."""
        bsz = len(arena_states)
        am = action_masks.to(self.device).bool()
        if self.name == "nexto":
            qs, kvs, ms = [], [], []
            for st, pidx in zip(arena_states, player_indices):
                pa = np.asarray(st["cars"][pidx]["last_controls"], dtype=np.float32)
                q, kv, m = self.bot.build_obs(st, pidx, prev_action=pa)
                qs.append(q)
                kvs.append(kv)
                ms.append(m)
            out, _ = self.bot.actor((torch.cat(qs, dim=0), torch.cat(kvs, dim=0), torch.cat(ms, dim=0)))
            logits90 = out.reshape(bsz, 90).float().to(self.device)
            return logits90.masked_fill(~am, NEG_INF_MASK_VALUE) if apply_mask else logits90

        if self.name == "london":
            obs_list = [
                self.bot.build_obs_109(
                    st, pidx, prev_action=np.asarray(st["cars"][pidx]["last_controls"], dtype=np.float32)
                )
                for st, pidx in zip(arena_states, player_indices)
            ]
            x = torch.from_numpy(np.stack(obs_list, axis=0)).to(self.device)
            logits90 = self.bot.policy(self.bot.shared_head(x)).float()
            return logits90.masked_fill(~am, NEG_INF_MASK_VALUE) if apply_mask else logits90

        if self.name == "chronos":
            mask_arg = action_masks if apply_mask else torch.ones_like(action_masks)
            logits90 = self.bot.act_batch_world_logits(arena_states, player_indices, mask_arg).to(self.device).float()
            return logits90.masked_fill(~am, NEG_INF_MASK_VALUE) if apply_mask else logits90

        if self.name == "galactus":
            obs_list = []
            for st, pidx in zip(arena_states, player_indices):
                # Multi-arena dict batch has no persistent arena identity; force exact fresh ball prediction per state
                if bsz > 1:
                    self.bot._last_pred_tick = -10_000
                pa = np.asarray(st["cars"][pidx]["last_controls"], dtype=np.float32)
                obs_list.append(self.bot.build_obs_258(st, pidx, prev_action=pa, shuffle_slots=False))
            x = torch.from_numpy(np.stack(obs_list, axis=0)).to(self.device)
            logits90 = self.bot.policy(self.bot.shared_head(x)).float()
            return logits90.masked_fill(~am, NEG_INF_MASK_VALUE) if apply_mask else logits90

        raise RuntimeError(f"_raw_logits90_external called on non-90 external teacher {self.name!r}")

    @torch.no_grad()
    def _raw_factored_external(
        self,
        arena_states: list[dict[str, Any]],
        player_indices: list[int],
        entities: torch.Tensor,
        action_masks: torch.Tensor,
        *,
        teacher_temp: float | None = None,
        h_max: float,
        t_min: float,
    ) -> tuple[torch.Tensor, np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute [B, 29] probabilities and argmax controls for Necto or Element."""
        bsz = len(arena_states)
        active = factored_active_axis_mask(entities.to(self.device), action_masks.to(self.device))
        use_fixed_temp = teacher_temp is not None and float(teacher_temp) > 0.0

        if self.name == "necto":
            qs, kvs, ms = [], [], []
            for st, pidx in zip(arena_states, player_indices):
                pa = np.asarray(st["cars"][pidx]["last_controls"], dtype=np.float32)
                q, kv, m = self.bot.build_obs(st, pidx, prev_action=pa)
                qs.append(q)
                kvs.append(kv)
                ms.append(m)
            out, _ = self.bot.actor((torch.cat(qs, dim=0), torch.cat(kvs, dim=0), torch.cat(ms, dim=0)))
            h0 = out[0].reshape(bsz, 3).float().to(self.device)
            h1 = out[1].reshape(bsz, 3).float().to(self.device)
            h2 = out[2].reshape(bsz, 2).float().to(self.device)
            h3 = out[3].reshape(bsz, 2).float().to(self.device)
            h4 = out[4].reshape(bsz, 2).float().to(self.device)

            # Build exact [B, 29] marginal probs at T=1.0 first, then apply target temperature law
            p0, p1, p2, p3, p4 = [F.softmax(h, dim=-1) for h in (h0, h1, h2, h3, h4)]
            p_hb0, p_hb1 = p4[:, 0:1], p4[:, 1:2]
            p_yaw3 = torch.cat([p_hb0 * p1[:, 0:1], p_hb1 + p_hb0 * p1[:, 1:2], p_hb0 * p1[:, 2:3]], dim=-1)
            p_rol3 = torch.cat([p_hb1 * p1[:, 0:1], p_hb0 + p_hb1 * p1[:, 1:2], p_hb1 * p1[:, 2:3]], dim=-1)
            raw_p29 = torch.cat(
                [p0, _embed_3_to_5(p1), _embed_3_to_5(p0), _embed_3_to_5(p_yaw3), _embed_3_to_5(p_rol3), p2, p3, p4],
                dim=-1,
            )
            pseudo_z = _probs29_to_pseudo_logits29(raw_p29)
            if use_fixed_temp:
                probs29, temps, ent_b, ent_a = fixed_temperature_target_factored(
                    pseudo_z, active, temperature=float(teacher_temp)
                )
            else:
                probs29, temps, ent_b, ent_a = solve_entropy_capped_temperature_factored(
                    pseudo_z, active, h_max=h_max, t_min=t_min
                )
            a0, a1, a2, a3, a4 = [h.argmax(dim=-1).cpu().numpy() for h in (h0, h1, h2, h3, h4)]
            th = (a0 - 1).astype(np.float32)
            st_v = (a1 - 1).astype(np.float32)
            hb = a4.astype(np.float32)
            ctrls = np.stack(
                [th, st_v, th, st_v * (1.0 - hb), st_v * hb, a2.astype(np.float32), a3.astype(np.float32), hb],
                axis=-1,
            )
            return probs29, ctrls, temps, ent_b, ent_a

        if self.name == "element":
            obs_list = [
                self.bot.build_obs_107(
                    st, pidx, prev_action=np.asarray(st["cars"][pidx]["last_controls"], dtype=np.float32)
                )
                for st, pidx in zip(arena_states, player_indices)
            ]
            x = torch.from_numpy(np.stack(obs_list, axis=0)).to(self.device)
            cat_logits, ber_logits = self.bot.actor(x)
            p_cat = F.softmax(cat_logits.float(), dim=-1)  # [B, 5, 3]
            p_ber = F.softmax(ber_logits.float(), dim=-1)  # [B, 3, 2]
            p_j0, p_j1 = p_ber[:, 0, 0:1], p_ber[:, 0, 1:2]
            p_yaw3 = torch.cat(
                [p_j0 * p_cat[:, 3, 0:1], p_j1 + p_j0 * p_cat[:, 3, 1:2], p_j0 * p_cat[:, 3, 2:3]],
                dim=-1,
            )
            raw_p29 = torch.cat(
                [
                    p_cat[:, 0, :],
                    _embed_3_to_5(p_cat[:, 1, :]),
                    _embed_3_to_5(p_cat[:, 2, :]),
                    _embed_3_to_5(p_yaw3),
                    _embed_3_to_5(p_cat[:, 4, :]),
                    p_ber[:, 0, :],
                    p_ber[:, 1, :],
                    p_ber[:, 2, :],
                ],
                dim=-1,
            )
            pseudo_z = _probs29_to_pseudo_logits29(raw_p29)
            if use_fixed_temp:
                probs29, temps, ent_b, ent_a = fixed_temperature_target_factored(
                    pseudo_z, active, temperature=float(teacher_temp)
                )
            else:
                probs29, temps, ent_b, ent_a = solve_entropy_capped_temperature_factored(
                    pseudo_z, active, h_max=h_max, t_min=t_min
                )
            a_cat = cat_logits.argmax(dim=2).cpu().numpy().astype(np.float32)
            a_ber = ber_logits.argmax(dim=2).cpu().numpy().astype(np.float32)
            ctrls = np.concatenate([a_cat, a_ber], axis=1) + self.bot._ACTION_TRANS[None, :]
            ctrls[ctrls[:, 5] > 0.0, 3] = 0.0
            return probs29, ctrls.astype(np.float32), temps, ent_b, ent_a

        raise RuntimeError(f"_raw_factored_external called on unsupported teacher {self.name!r}")

    @torch.no_grad()
    def denoised_targets(
        self,
        *,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
        arena_states: list[dict[str, Any]] | None = None,
        player_indices: list[int] | torch.Tensor | None = None,
        raw_states: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        arena_indices: torch.Tensor | None = None,
        target_action_space: str = "factored8",
        teacher_temp: float | None = None,
        h_max: float = 0.75,
        t_min: float = 0.02,
        return_logits90: bool = False,
    ) -> TeacherOutput:
        """Compute teacher target distribution and argmax controls.

        When `teacher_temp > 0`, applies a constant confidence-preserving softmax temperature
        (eliminating per-state confidence inversion). When `teacher_temp is None` or `<= 0`,
        falls back to legacy per-state entropy capping (`h_max`, `t_min`).
        """
        want_factored = target_action_space == "factored8"
        use_fixed_temp = teacher_temp is not None and float(teacher_temp) > 0.0
        am_dev = action_mask.to(self.device, non_blocking=True)
        ent_dev = entities.to(self.device, dtype=torch.float32, non_blocking=True)
        em_dev = entity_mask.to(self.device, non_blocking=True)

        if self.kind == "external":
            use_fast = raw_states is not None and arena_indices is not None and player_indices is not None
            if self.is_action90_native:
                if use_fast:
                    assert raw_states is not None and arena_indices is not None and player_indices is not None
                    p_idx_t = (
                        player_indices
                        if isinstance(player_indices, torch.Tensor)
                        else torch.tensor(player_indices, dtype=torch.long, device=self.device)
                    )
                    raw_logits90 = self._raw_logits90_external_fast(
                        raw_states, arena_indices, p_idx_t, am_dev, apply_mask=False
                    )
                else:
                    assert arena_states is not None and player_indices is not None
                    p_list = player_indices.tolist() if isinstance(player_indices, torch.Tensor) else list(player_indices)
                    raw_logits90 = self._raw_logits90_external(arena_states, p_list, am_dev, apply_mask=False)

                # IMPORTANT: Apply temperature scaling to raw unmasked DefaultAction(90) logits BEFORE
                # marginalizing onto physically equivalent legal Action90V2 indices!
                # Marginalizing at T=1.0 first and then scaling by 1/T computes (sum_{i in S_j} exp(z_i))^(1/T),
                # which amplifies equivalence-class cardinality |S_j|^(1/T) (up to 10^10x at T=0.10 for
                # flat-logit GigaLearnCPP teachers like Chronos & GalactusV2!), hijacking airborne actions
                # onto ground-steer action 6. Scaling first computes exact sum_{i in S_j} pi_T(i) with
                # zero bucket-size distortion and preserves bit-identical behavior at T=1.0 (Nexto/London).
                am_bool = am_dev.bool()
                if use_fixed_temp:
                    t_val = float(teacher_temp)
                    p_raw_t1 = F.softmax(raw_logits90, dim=-1)
                    ent_b = -(p_raw_t1 * p_raw_t1.clamp_min(1e-12).log()).sum(dim=-1)
                    p_raw_t = F.softmax(raw_logits90 / t_val, dim=-1)
                    p90 = project_probs90_to_legal_mask(p_raw_t, am_bool)
                    ent_a = -(p90 * p90.clamp_min(1e-12).log()).sum(dim=-1)
                    temps = torch.full((raw_logits90.shape[0],), t_val, dtype=torch.float32, device=self.device)
                    logits90_legal = torch.where(
                        am_bool,
                        p90.clamp_min(1e-12).log() * t_val,
                        torch.full_like(p90, NEG_INF_MASK_VALUE),
                    )
                else:
                    all_legal = torch.ones_like(am_bool)
                    p_raw_t, temps, ent_b, _ = solve_entropy_capped_temperature(
                        raw_logits90, all_legal, h_max=h_max, t_min=t_min
                    )
                    p90 = project_probs90_to_legal_mask(p_raw_t, am_bool)
                    ent_a = -(p90 * p90.clamp_min(1e-12).log()).sum(dim=-1)
                    logits90_legal = torch.where(
                        am_bool,
                        p90.clamp_min(1e-12).log() * temps.unsqueeze(-1),
                        torch.full_like(p90, NEG_INF_MASK_VALUE),
                    )
                idxs = p90.argmax(dim=-1).cpu().numpy().astype(np.int32)
                ctrls = ACTION_TABLE_90[idxs].copy()
                tgt = (p90 @ self._m90_to_29) if want_factored else p90
                return TeacherOutput(
                    target_probs=tgt.cpu(),
                    controls=ctrls,
                    temps=temps.cpu(),
                    ent_before=ent_b.cpu(),
                    ent_after=ent_a.cpu(),
                    logits90=logits90_legal.cpu() if return_logits90 else None,
                )

            # Factored external teacher (Necto / Element)
            if use_fast:
                assert raw_states is not None and arena_indices is not None and player_indices is not None
                p_idx_t = (
                    player_indices
                    if isinstance(player_indices, torch.Tensor)
                    else torch.tensor(player_indices, dtype=torch.long, device=self.device)
                )
                probs29, ctrls, temps, ent_b, ent_a = self._raw_factored_external_fast(
                    raw_states,
                    arena_indices,
                    p_idx_t,
                    ent_dev,
                    am_dev,
                    teacher_temp=teacher_temp,
                    h_max=h_max,
                    t_min=t_min,
                )
            else:
                assert arena_states is not None and player_indices is not None
                p_list = player_indices.tolist() if isinstance(player_indices, torch.Tensor) else list(player_indices)
                probs29, ctrls, temps, ent_b, ent_a = self._raw_factored_external(
                    arena_states,
                    p_list,
                    ent_dev,
                    am_dev,
                    teacher_temp=teacher_temp,
                    h_max=h_max,
                    t_min=t_min,
                )
            logits90_opt: torch.Tensor | None = None
            if (not want_factored) or return_logits90:
                active = factored_active_axis_mask(ent_dev, am_dev)
                logits90_opt = probs29_to_action90_logits(probs29, am_dev, active_mask8=active)
            if want_factored:
                tgt = probs29
            else:
                assert logits90_opt is not None
                if use_fixed_temp:
                    tgt, temps, ent_b, ent_a = fixed_temperature_target(
                        logits90_opt, am_dev.bool(), temperature=float(teacher_temp)
                    )
                else:
                    tgt, temps, ent_b, ent_a = solve_entropy_capped_temperature(
                        logits90_opt, am_dev.bool(), h_max=h_max, t_min=t_min
                    )
            return TeacherOutput(
                target_probs=tgt.cpu(),
                controls=ctrls,
                temps=temps.cpu(),
                ent_before=ent_b.cpu(),
                ent_after=ent_a.cpu(),
                logits90=logits90_opt.cpu() if return_logits90 and logits90_opt is not None else None,
            )

        # Native EntityTx bundle teacher
        assert self.entity_model is not None
        logits = self.entity_model.actor_logits(ent_dev, em_dev, am_dev).float()
        if getattr(self.entity_model, "is_factored", True):
            active = factored_active_axis_mask(ent_dev, am_dev)
            if use_fixed_temp:
                probs29, temps, ent_b, ent_a = fixed_temperature_target_factored(
                    logits, active, temperature=float(teacher_temp)
                )
            else:
                probs29, temps, ent_b, ent_a = solve_entropy_capped_temperature_factored(
                    logits, active, h_max=h_max, t_min=t_min
                )
            _, ctrls_t = greedy_factored_controls(logits)
            ctrls = ctrls_t.cpu().numpy().astype(np.float32)
            logits90_opt = None
            if (not want_factored) or return_logits90:
                logits90_opt = factored29_logits_to_action90_logits(logits, am_dev, active_mask8=active)
            if want_factored:
                tgt = probs29
            else:
                assert logits90_opt is not None
                if use_fixed_temp:
                    tgt, temps, ent_b, ent_a = fixed_temperature_target(
                        logits90_opt, am_dev.bool(), temperature=float(teacher_temp)
                    )
                else:
                    tgt, temps, ent_b, ent_a = solve_entropy_capped_temperature(
                        logits90_opt, am_dev.bool(), h_max=h_max, t_min=t_min
                    )
            return TeacherOutput(
                target_probs=tgt.cpu(),
                controls=ctrls,
                temps=temps.cpu(),
                ent_before=ent_b.cpu(),
                ent_after=ent_a.cpu(),
                logits90=logits90_opt.cpu() if return_logits90 and logits90_opt is not None else None,
            )

        # discrete90 EntityTx bundle teacher
        if use_fixed_temp:
            p90, temps, ent_b, ent_a = fixed_temperature_target(
                logits, am_dev.bool(), temperature=float(teacher_temp)
            )
        else:
            p90, temps, ent_b, ent_a = solve_entropy_capped_temperature(
                logits, am_dev.bool(), h_max=h_max, t_min=t_min
            )
        idxs = logits.argmax(dim=-1).cpu().numpy().astype(np.int32)
        ctrls = ACTION_TABLE_90[idxs].copy()
        tgt = (p90 @ self._m90_to_29) if want_factored else p90
        return TeacherOutput(
            target_probs=tgt.cpu(),
            controls=ctrls,
            temps=temps.cpu(),
            ent_before=ent_b.cpu(),
            ent_after=ent_a.cpu(),
            logits90=logits.cpu() if return_logits90 else None,
        )

    @property
    def sample_logit_dim(self) -> int:
        """Logit dimension used when sampling with `shared_gumbel` in `act_batch_controls`."""
        if self.kind == "external":
            return 90
        assert self.entity_model is not None
        return FACTORED_TOTAL_LOGITS if getattr(self.entity_model, "is_factored", True) else 90

    @torch.no_grad()
    def act_batch_controls(
        self,
        *,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
        arena_states: list[dict[str, Any]] | None = None,
        player_indices: list[int] | torch.Tensor | None = None,
        raw_states: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        arena_indices: torch.Tensor | None = None,
        temperature: float = 0.0,
        shared_gumbel: torch.Tensor | None = None,
    ) -> np.ndarray:
        """Fast batched controls [B, 8] float32 (deterministic when temperature <= 0; CRN-capable via shared_gumbel)."""
        if self.kind == "external":
            use_fast = raw_states is not None and arena_indices is not None and player_indices is not None
            if use_fast:
                assert raw_states is not None and arena_indices is not None and player_indices is not None
                p_idx_t = (
                    player_indices
                    if isinstance(player_indices, torch.Tensor)
                    else torch.tensor(player_indices, dtype=torch.long, device=self.device)
                )
                if self.is_action90_native:
                    logits90 = self._raw_logits90_external_fast(raw_states, arena_indices, p_idx_t, action_mask)
                    if temperature <= 0.0:
                        idxs = logits90.argmax(dim=-1).cpu().numpy().astype(np.int32)
                    elif shared_gumbel is not None:
                        lp = F.log_softmax(logits90 / float(temperature), dim=-1)
                        idxs = (
                            (lp + shared_gumbel.to(device=logits90.device, dtype=torch.float32))
                            .argmax(dim=-1)
                            .cpu()
                            .numpy()
                            .astype(np.int32)
                        )
                    else:
                        probs = F.softmax(logits90 / float(temperature), dim=-1)
                        idxs = torch.multinomial(probs, num_samples=1).squeeze(-1).cpu().numpy().astype(np.int32)
                    return ACTION_TABLE_90[idxs].copy()

                # Factored external teacher (necto / element) fast path
                if temperature <= 0.0:
                    _, ctrls, _, _, _ = self._raw_factored_external_fast(
                        raw_states,
                        arena_indices,
                        p_idx_t,
                        entities,
                        action_mask,
                        teacher_temp=1.0,
                        h_max=10.0,
                        t_min=0.02,
                    )
                    return ctrls
                out = self.denoised_targets(
                    entities=entities,
                    entity_mask=entity_mask,
                    action_mask=action_mask,
                    raw_states=raw_states,
                    arena_indices=arena_indices,
                    player_indices=p_idx_t,
                    target_action_space="discrete90",
                    teacher_temp=1.0,
                    return_logits90=True,
                )
                assert out.logits90 is not None
                if shared_gumbel is not None:
                    lp = F.log_softmax(out.logits90 / float(temperature), dim=-1)
                    idxs = (lp + shared_gumbel.to(device=lp.device, dtype=torch.float32)).argmax(dim=-1).numpy().astype(np.int32)
                else:
                    probs = F.softmax(out.logits90 / float(temperature), dim=-1)
                    idxs = torch.multinomial(probs, num_samples=1).squeeze(-1).numpy().astype(np.int32)
                return ACTION_TABLE_90[idxs].copy()

            assert arena_states is not None and player_indices is not None
            p_list = player_indices.tolist() if isinstance(player_indices, torch.Tensor) else list(player_indices)
            if temperature <= 0.0:
                _, ctrls = self.bot.act_batch_controls(
                    arena_states, p_list, action_mask, need_action90=False
                )
                return np.ascontiguousarray(ctrls, dtype=np.float32)
            # Sampled external actions (used by Stage 2 anti-bias opponent perturbation / ego temp)
            out = self.denoised_targets(
                entities=entities,
                entity_mask=entity_mask,
                action_mask=action_mask,
                arena_states=arena_states,
                player_indices=p_list,
                target_action_space="discrete90",
                teacher_temp=1.0,
                return_logits90=True,
            )
            assert out.logits90 is not None
            if shared_gumbel is not None:
                lp = F.log_softmax(out.logits90 / float(temperature), dim=-1)
                idxs = (lp + shared_gumbel.to(device=lp.device, dtype=torch.float32)).argmax(dim=-1).numpy().astype(np.int32)
            else:
                probs = F.softmax(out.logits90 / float(temperature), dim=-1)
                idxs = torch.multinomial(probs, num_samples=1).squeeze(-1).numpy().astype(np.int32)
            return ACTION_TABLE_90[idxs].copy()

        assert self.entity_model is not None
        ent_dev = entities.to(self.device, dtype=torch.float32)
        em_dev = entity_mask.to(self.device)
        am_dev = action_mask.to(self.device)
        logits = self.entity_model.actor_logits(ent_dev, em_dev, am_dev).float()
        if getattr(self.entity_model, "is_factored", True):
            if temperature <= 0.0:
                _, ctrls_t = greedy_factored_controls(logits)
                return ctrls_t.cpu().numpy().astype(np.float32)
            if shared_gumbel is not None:
                g = shared_gumbel.to(device=self.device, dtype=torch.float32)
                bins = []
                for k in range(8):
                    s, e = FACTORED_OFFSETS[k], FACTORED_OFFSETS[k + 1]
                    lp = F.log_softmax(logits[:, s:e] / float(temperature), dim=-1)
                    bins.append((lp + g[:, s:e]).argmax(dim=-1))
                return factored_bins_to_controls(torch.stack(bins, dim=-1)).cpu().numpy().astype(np.float32)
            bins = []
            for k in range(8):
                s, e = FACTORED_OFFSETS[k], FACTORED_OFFSETS[k + 1]
                p = F.softmax(logits[:, s:e] / float(temperature), dim=-1)
                bins.append(torch.multinomial(p, num_samples=1).squeeze(-1))
            return factored_bins_to_controls(torch.stack(bins, dim=-1)).cpu().numpy().astype(np.float32)

        if temperature <= 0.0:
            idxs = logits.argmax(dim=-1).cpu().numpy().astype(np.int32)
        elif shared_gumbel is not None:
            lp = F.log_softmax(logits / float(temperature), dim=-1)
            idxs = (lp + shared_gumbel.to(device=self.device, dtype=torch.float32)).argmax(dim=-1).cpu().numpy().astype(np.int32)
        else:
            probs = F.softmax(logits / float(temperature), dim=-1)
            idxs = torch.multinomial(probs, num_samples=1).squeeze(-1).cpu().numpy().astype(np.int32)
        return ACTION_TABLE_90[idxs].copy()

    @torch.no_grad()
    def act_batch_controls_gpu(
        self,
        *,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
        arena_states: list[dict[str, Any]] | None = None,
        player_indices: list[int] | torch.Tensor | None = None,
        raw_states: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        arena_indices: torch.Tensor | None = None,
        temperature: float = 0.0,
    ) -> torch.Tensor:
        """Zero-sync device-resident [B, 8] float32 controls on `self.device` for high-SPS Stage 3 rollouts."""
        if self.kind == "external":
            use_fast = raw_states is not None and arena_indices is not None and player_indices is not None
            if use_fast and self.is_action90_native:
                assert raw_states is not None and arena_indices is not None and player_indices is not None
                p_idx_t = (
                    player_indices
                    if isinstance(player_indices, torch.Tensor)
                    else torch.tensor(player_indices, dtype=torch.long, device=self.device)
                )
                logits90 = self._raw_logits90_external_fast(raw_states, arena_indices, p_idx_t, action_mask)
                if temperature <= 0.0:
                    idxs = logits90.argmax(dim=-1)
                else:
                    probs = F.softmax(logits90 / float(temperature), dim=-1)
                    idxs = torch.multinomial(probs, num_samples=1).squeeze(-1)
                return self._action_table_90.index_select(0, idxs)

            ctrls_np = self.act_batch_controls(
                entities=entities,
                entity_mask=entity_mask,
                action_mask=action_mask,
                arena_states=arena_states,
                player_indices=player_indices,
                raw_states=raw_states,
                arena_indices=arena_indices,
                temperature=temperature,
            )
            return torch.from_numpy(ctrls_np).to(device=self.device, dtype=torch.float32)

        assert self.entity_model is not None
        ent_dev = entities.to(self.device, dtype=torch.float32, non_blocking=True)
        em_dev = entity_mask.to(self.device, non_blocking=True)
        am_dev = action_mask.to(self.device, non_blocking=True)
        logits = self.entity_model.actor_logits(ent_dev, em_dev, am_dev).float()
        if getattr(self.entity_model, "is_factored", True):
            if temperature <= 0.0:
                _, ctrls_t = greedy_factored_controls(logits)
                return ctrls_t
            bins = []
            for k in range(8):
                s, e = FACTORED_OFFSETS[k], FACTORED_OFFSETS[k + 1]
                p = F.softmax(logits[:, s:e] / float(temperature), dim=-1)
                bins.append(torch.multinomial(p, num_samples=1).squeeze(-1))
            return factored_bins_to_controls(torch.stack(bins, dim=-1))

        if temperature <= 0.0:
            idxs = logits.argmax(dim=-1)
        else:
            probs = F.softmax(logits / float(temperature), dim=-1)
            idxs = torch.multinomial(probs, num_samples=1).squeeze(-1)
        return self._action_table_90.index_select(0, idxs)
