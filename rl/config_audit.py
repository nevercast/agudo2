"""Automated config & technique audit for agudo2 training configs.

Provides static visibility into:
  1. Mode & player-step shares across arena groups (1v1 / 2v2 / 3v3 / uneven).
  2. Per-group reset breakdowns (kickoff / procedural / snapshot / per-drill est).
  3. Active vs dormant status of all major Gen-5 RL techniques.
  4. Concrete drift / regression warnings (CRITICAL / WARN / INFO).
  5. Field-level diff against a golden baseline YAML.
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

from rl.config import TrainConfig, load_train_config

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASELINE_PATH = "configs/gen5_t2_27_ctrl_16b_to_17b.yaml"

_IDENTITY_DIFF_SKIP = frozenset(
    {
        "run_name",
        "output_dir",
        "experiment_group",
        "tags",
        "seed",
        "periodic_eval_snapshot_out",
    }
)

_NESTED_SECTION_KEYS = frozenset(
    {"sim", "reward", "model", "ppo", "curriculum", "league", "exit"}
)


def _fmt_steps(steps: int) -> str:
    n = int(steps)
    if n >= 1_000_000_000 and n % 100_000_000 == 0:
        g = n / 1_000_000_000.0
        return f"{g:g}B"
    if n >= 1_000_000 and n % 1_000_000 == 0:
        return f"{n // 1_000_000}M"
    if n >= 1_000 and n % 1_000 == 0:
        return f"{n // 1_000}K"
    return str(n)


def _is_drill_bucket(path_str: str) -> bool:
    return Path(path_str).stem.lower().startswith("drill_")


def _resolve_bucket_shares(
    bucket_paths: list[str],
    *,
    explicit_weights: list[float] | None,
    max_drill_fraction: float,
) -> tuple[float, float, float, int, int]:
    """Return `(ssl_weight, drill_weight, per_drill_weight, n_ssl, n_drills)` within snapshot resets."""
    k = len(bucket_paths)
    if k == 0:
        return 0.0, 0.0, 0.0, 0, 0
    drill_flags = [_is_drill_bucket(p) for p in bucket_paths]
    n_drills = sum(1 for f in drill_flags if f)
    n_ssl = k - n_drills

    if explicit_weights is not None and len(explicit_weights) == k:
        total = float(sum(max(0.0, float(w)) for w in explicit_weights))
        if total > 0.0:
            norm = [max(0.0, float(w)) / total for w in explicit_weights]
            ssl_w = sum(w for w, f in zip(norm, drill_flags) if not f)
            drill_w = sum(w for w, f in zip(norm, drill_flags) if f)
            per_drill = (drill_w / n_drills) if n_drills > 0 else 0.0
            return ssl_w, drill_w, per_drill, n_ssl, n_drills

    if n_drills > 0 and n_ssl > 0:
        cap = max(0.0, min(1.0, float(max_drill_fraction)))
        drill_w = min(cap, n_drills / float(k))
        ssl_w = 1.0 - drill_w
        per_drill = drill_w / float(n_drills)
        return ssl_w, drill_w, per_drill, n_ssl, n_drills

    # Homogeneous (all SSL or all drills) -> uniform across buckets
    if n_drills == 0:
        return 1.0, 0.0, 0.0, n_ssl, 0
    return 0.0, 1.0, 1.0 / float(n_drills), 0, n_drills


def _resolve_baseline_cfg(
    baseline_cfg: TrainConfig | None,
    baseline_name: str,
) -> tuple[TrainConfig | None, bool, str]:
    if baseline_cfg is not None:
        return baseline_cfg, True, baseline_name
    if not baseline_name:
        return None, False, ""
    cand = Path(baseline_name)
    if not cand.is_file():
        cand = REPO_ROOT / baseline_name
    if not cand.is_file():
        return None, False, baseline_name
    return load_train_config(cand), True, baseline_name


def _values_equal(a: Any, b: Any) -> bool:
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= 1e-12
    return a == b


def _diff_dicts(
    base_d: dict[str, Any],
    curr_d: dict[str, Any],
    *,
    prefix: str = "",
    out: list[dict[str, Any]],
) -> None:
    keys = sorted(set(base_d.keys()) | set(curr_d.keys()))
    for k in keys:
        if not prefix and k in _IDENTITY_DIFF_SKIP:
            continue
        path = f"{prefix}.{k}" if prefix else k
        if prefix == "sim" and k == "reward":
            pass
        vb = base_d.get(k)
        vc = curr_d.get(k)
        if k in _NESTED_SECTION_KEYS and isinstance(vb, dict) and isinstance(vc, dict):
            _diff_dicts(vb, vc, prefix=path, out=out)
            continue
        if not _values_equal(vb, vc):
            out.append({"path": path, "baseline_val": vb, "current_val": vc})


def _contains_ripple(cfg: TrainConfig) -> list[str]:
    hits: list[str] = []
    checks: list[tuple[str, Any]] = [
        ("ppo.init_from_bundle", cfg.ppo.init_from_bundle),
        ("ppo.init_actor_from_bundle", cfg.ppo.init_actor_from_bundle),
        ("ppo.kl_prior_bundle", cfg.ppo.kl_prior_bundle),
        ("league.seed_bundles", cfg.league.seed_bundles),
        ("league.historical_bundles", cfg.league.historical_bundles),
        ("league.exploiter_bundles", cfg.league.exploiter_bundles),
        ("league.external_opponents", cfg.league.external_opponents),
        ("ppo.kickstart_teachers", cfg.ppo.kickstart_teachers),
        ("exit.eval_external_anchors", cfg.exit.eval_external_anchors),
    ]
    for field_path, val in checks:
        if val is None:
            continue
        if "ripple" in str(val).lower():
            hits.append(field_path)
    return hits


def summarize_config_audit(
    cfg: TrainConfig,
    *,
    baseline_cfg: TrainConfig | None = None,
    baseline_name: str = DEFAULT_BASELINE_PATH,
) -> dict[str, Any]:
    """Compute a structured config audit, toolbox status table, drift warnings, and baseline diff."""
    sim = cfg.sim
    cc = cfg.curriculum
    pc = cfg.ppo
    mc = cfg.model
    lc = cfg.league

    warnings: list[dict[str, str]] = []

    if sim.group_team_sizes is not None:
        blue_sizes = [int(x) for x in sim.group_team_sizes]
        num_groups = len(blue_sizes)
    else:
        num_groups = max(1, int(sim.num_groups))
        blue_sizes = [int(sim.team_size)] * num_groups

    if sim.group_team_sizes is not None and int(sim.num_groups) != len(blue_sizes):
        # Not fatal in runner if group_team_sizes overrides num_groups, unless other group_* fields disagree.
        pass

    if sim.group_orange_team_sizes is not None:
        orange_sizes = [int(x) for x in sim.group_orange_team_sizes]
        if len(orange_sizes) != num_groups:
            warnings.append(
                {
                    "severity": "CRITICAL",
                    "code": "GROUP_LENGTH_MISMATCH",
                    "message": (
                        f"sim.group_orange_team_sizes length ({len(orange_sizes)}) != num_groups ({num_groups})"
                    ),
                }
            )
            orange_sizes = (orange_sizes + blue_sizes)[:num_groups]
    else:
        orange_sizes = list(blue_sizes)

    if sim.group_num_arenas is not None:
        group_arenas = [int(x) for x in sim.group_num_arenas]
        if len(group_arenas) != num_groups:
            warnings.append(
                {
                    "severity": "CRITICAL",
                    "code": "GROUP_LENGTH_MISMATCH",
                    "message": f"sim.group_num_arenas length ({len(group_arenas)}) != num_groups ({num_groups})",
                }
            )
            group_arenas = (group_arenas + [int(sim.num_arenas_per_group)] * num_groups)[:num_groups]
    else:
        group_arenas = [int(sim.num_arenas_per_group)] * num_groups

    def _aligned_group_list(
        val: list[Any] | None, field_name: str
    ) -> list[Any]:
        if val is None:
            return [None] * num_groups
        items = list(val)
        if len(items) != num_groups:
            warnings.append(
                {
                    "severity": "CRITICAL",
                    "code": "GROUP_LENGTH_MISMATCH",
                    "message": f"{field_name} length ({len(items)}) != num_groups ({num_groups})",
                }
            )
            items = (items + [None] * num_groups)[:num_groups]
        return items

    group_banks = (
        _aligned_group_list(cc.group_snapshot_banks, "curriculum.group_snapshot_banks")
        if cc.group_snapshot_banks is not None
        else [cc.snapshot_bank_path] * num_groups
    )
    group_buckets_raw = _aligned_group_list(cc.group_snapshot_buckets, "curriculum.group_snapshot_buckets")
    group_ko = _aligned_group_list(cc.group_kickoff_weights, "curriculum.group_kickoff_weights")
    group_proc = _aligned_group_list(cc.group_procedural_weights, "curriculum.group_procedural_weights")
    group_sub_caps = _aligned_group_list(
        cc.group_subgame_max_episode_seconds, "curriculum.group_subgame_max_episode_seconds"
    )
    group_sfl_weights = _aligned_group_list(cc.sfl_bucket_weights, "curriculum.sfl_bucket_weights")

    # 1. Mode & Player-Step Share + 2. Per-Group Reset Breakdown
    total_arenas = sum(group_arenas)
    raw_total_players = [
        group_arenas[g] * (blue_sizes[g] + orange_sizes[g]) for g in range(num_groups)
    ]
    total_players = sum(raw_total_players)

    mirror_frac = max(0.0, min(1.0, float(lc.mirror_fraction)))
    raw_trained_players: list[float] = []
    for g in range(num_groups):
        na = group_arenas[g]
        b = blue_sizes[g]
        o = orange_sizes[g]
        if not lc.enabled:
            raw_trained_players.append(float(na * (b + o)))
        elif b != o:
            raw_trained_players.append(float(na * b))
        else:
            raw_trained_players.append(float(na) * (mirror_frac * (b + o) + (1.0 - mirror_frac) * b))
    total_trained_players = sum(raw_trained_players)

    mode_buckets: dict[str, dict[str, Any]] = {
        k: {
            "arenas": 0,
            "total_players": 0,
            "player_share": 0.0,
            "trained_players_est": 0.0,
            "trained_player_share": 0.0,
            "active": False,
        }
        for k in ("1v1", "2v2", "3v3", "uneven")
    }

    groups_out: list[dict[str, Any]] = []
    for g in range(num_groups):
        b = blue_sizes[g]
        o = orange_sizes[g]
        na = group_arenas[g]
        is_asym = b != o
        mode_str = f"{b}v{o}"
        mode_cat = mode_str if (not is_asym and mode_str in ("1v1", "2v2", "3v3")) else "uneven"

        p_tot = raw_total_players[g]
        p_trn = raw_trained_players[g]
        p_share = (p_tot / float(total_players)) if total_players > 0 else 0.0
        trn_share = (p_trn / float(total_trained_players)) if total_trained_players > 0 else 0.0

        mb = mode_buckets[mode_cat]
        mb["arenas"] += na
        mb["total_players"] += p_tot
        mb["trained_players_est"] += p_trn
        if na > 0:
            mb["active"] = True

        # Bucket paths for group g
        if cc.group_snapshot_buckets is not None and group_buckets_raw[g] is not None:
            b_paths = [str(p) for p in group_buckets_raw[g]]
        elif group_banks[g]:
            b_paths = [str(group_banks[g])]
        else:
            b_paths = []
        has_snaps = len(b_paths) > 0

        ko_ovr = group_ko[g]
        proc_ovr = group_proc[g]
        if ko_ovr is not None or proc_ovr is not None:
            wk = float(ko_ovr) if ko_ovr is not None else float(cc.kickoff_weight)
            wp = float(proc_ovr) if proc_ovr is not None else float(cc.procedural_weight)
            ws = max(0.0, 1.0 - wk - wp) if has_snaps else 0.0
            raw_w = [wk, wp, ws]
        else:
            raw_w = [float(cc.kickoff_weight), float(cc.procedural_weight), float(cc.snapshot_weight)]

        w_sum = sum(max(0.0, float(x)) for x in raw_w)
        if w_sum > 0.0:
            w_kick, w_proc, w_snap = [max(0.0, float(x)) / w_sum for x in raw_w]
        else:
            w_kick, w_proc, w_snap = 1.0, 0.0, 0.0

        ssl_share_in_snap, drill_share_in_snap, per_drill_in_snap, n_ssl, n_drills = _resolve_bucket_shares(
            b_paths,
            explicit_weights=group_sfl_weights[g],
            max_drill_fraction=float(cc.sfl_max_drill_fraction),
        )
        ssl_reset_share = w_snap * ssl_share_in_snap
        drill_reset_share = w_snap * drill_share_in_snap
        per_drill_est = w_snap * per_drill_in_snap

        mixed_active = (w_proc > 0.0) or (w_snap > 0.0)
        if mixed_active and group_sub_caps[g] is not None:
            sub_s = float(group_sub_caps[g])
        elif mixed_active and cc.subgame_max_episode_seconds is not None:
            sub_s = float(cc.subgame_max_episode_seconds)
        else:
            sub_s = 0.0

        groups_out.append(
            {
                "group_idx": g,
                "mode": mode_str,
                "mode_bucket": mode_cat,
                "blue_team_size": b,
                "orange_team_size": o,
                "is_asymmetric": is_asym,
                "arenas": na,
                "players_per_arena": b + o,
                "total_players": p_tot,
                "player_share": p_share,
                "trained_players_est": p_trn,
                "trained_player_share": trn_share,
                "kickoff_share": w_kick,
                "procedural_share": w_proc,
                "snapshot_share": w_snap,
                "has_snapshot_bank": has_snaps,
                "num_buckets": len(b_paths),
                "num_ssl_buckets": n_ssl,
                "num_drill_buckets": n_drills,
                "ssl_reset_share": ssl_reset_share,
                "drill_reset_share": drill_reset_share,
                "per_drill_est": per_drill_est,
                "subgame_max_seconds": sub_s,
            }
        )

    for mb in mode_buckets.values():
        mb["player_share"] = (mb["total_players"] / float(total_players)) if total_players > 0 else 0.0
        mb["trained_player_share"] = (
            mb["trained_players_est"] / float(total_trained_players)
            if total_trained_players > 0
            else 0.0
        )

    # 3. Active vs Dormant Toolbox Status Table
    ks_teachers = pc.kickstart_teachers or {}
    ks_on = bool(ks_teachers) and max(float(pc.kickstart_coef_start), float(pc.kickstart_coef_end)) > 0.0

    spatial_model_on = bool(mc.actor_spatial_aux_enabled)
    spatial_ppo_on = bool(pc.spatial_aux_enabled)
    spatial_on = spatial_model_on or spatial_ppo_on

    kl_coef_max = max(float(pc.kl_prior_coef_start), float(pc.kl_prior_coef_end))
    rnad_on = kl_coef_max > 0.0 and (bool(pc.kl_prior_init_from_self) or bool(pc.kl_prior_bundle))

    hl_on = (str(mc.critic_type).lower() == "hl_gauss") or bool(mc.aux_critic_enabled)
    eff_critic_wd = float(pc.weight_decay if pc.critic_weight_decay is None else pc.critic_weight_decay)

    sfl_on = bool(cc.sfl_enabled)
    exp_on = bool(lc.enabled) and (float(lc.min_exploiter_fraction) > 0.0 or len(lc.exploiter_bundles) > 0)
    ext_on = bool(lc.enabled) and float(lc.external_arena_fraction) > 0.0 and len(lc.external_opponents) > 0
    opt_init_bundle = pc.init_from_bundle or pc.init_actor_from_bundle
    opt_on = bool(opt_init_bundle)
    equiv_on = bool(mc.equivariant_x_mirror)
    league_on = bool(lc.enabled)
    pbrs_on = (
        max(float(pc.shape_lambda_start), float(pc.shape_lambda_end)) > 0.0
        or float(cc.phi_replay_pbrs_weight) > 0.0
    )

    init_tag = Path(str(opt_init_bundle)).name if opt_init_bundle else "scratch"
    toolbox: list[dict[str, Any]] = [
        {
            "key": "multi_teacher_kickstart",
            "name": "Multi-Teacher Kickstart",
            "active": ks_on,
            "status": "ON" if ks_on else "OFF",
            "summary": (
                f"modes={len(ks_teachers)} coef={pc.kickstart_coef_start:g}->{pc.kickstart_coef_end:g}"
                f"/{_fmt_steps(pc.kickstart_anneal_steps)} T={pc.kickstart_temperature:g}"
                if ks_on
                else f"teachers={len(ks_teachers)} coef={pc.kickstart_coef_start:g}->{pc.kickstart_coef_end:g}"
            ),
        },
        {
            "key": "spatial_physics_actor_aux",
            "name": "Spatial Physics Actor Aux",
            "active": spatial_on,
            "status": "ON" if spatial_on else "OFF",
            "summary": (
                f"warmup={_fmt_steps(pc.spatial_aux_head_warmup_steps)} "
                f"ramp={_fmt_steps(pc.spatial_aux_ramp_steps)} "
                f"coef={pc.spatial_aux_coef:g} beta={pc.spatial_aux_beta_clone:g}"
                if spatial_on
                else "model=False ppo=False"
            ),
        },
        {
            "key": "moving_magnet_rnad",
            "name": "Moving-Magnet R-NaD",
            "active": rnad_on,
            "status": "ON" if rnad_on else "OFF",
            "summary": (
                f"coef={pc.kl_prior_coef_start:g}->{pc.kl_prior_coef_end:g} "
                f"dir={pc.kl_prior_direction} tau={pc.kl_prior_ema_tau:g} "
                f"self_init={pc.kl_prior_init_from_self}"
                if rnad_on
                else f"coef={pc.kl_prior_coef_start:g}->{pc.kl_prior_coef_end:g} dir={pc.kl_prior_direction}"
            ),
        },
        {
            "key": "hl_gauss_katago_aux_critic",
            "name": "HL-Gauss + KataGo Aux Critic",
            "active": hl_on,
            "status": "ON" if hl_on else "OFF",
            "summary": (
                f"type={mc.critic_type}({mc.critic_hl_bins}) "
                f"aux={'ON' if mc.aux_critic_enabled else 'OFF'} wd={eff_critic_wd:g}"
            ),
        },
        {
            "key": "sfl_v2_curriculum_drills",
            "name": "SFL v2 + Curriculum Drills",
            "active": sfl_on,
            "status": "ON" if sfl_on else "OFF",
            "summary": (
                f"drill_cap={cc.sfl_max_drill_fraction:.2f} eval_s={cc.sfl_eval_max_seconds:g} "
                f"iv={cc.sfl_interval_iters}"
                if sfl_on
                else f"static_drills_cap={cc.sfl_max_drill_fraction:.2f}"
            ),
        },
        {
            "key": "pfsp_exploiters",
            "name": "PFSP Exploiters",
            "active": exp_on,
            "status": "ON" if exp_on else "OFF",
            "summary": f"min_frac={lc.min_exploiter_fraction:.2f} bundles={len(lc.exploiter_bundles)}",
        },
        {
            "key": "gpu_external_zpd",
            "name": "GPU External ZPD",
            "active": ext_on,
            "status": "ON" if ext_on else "OFF",
            "summary": (
                f"frac={lc.external_arena_fraction:.3f} opp={len(lc.external_opponents)} "
                f"max_act={lc.max_active_external}"
            ),
        },
        {
            "key": "optimizer_continuity",
            "name": "Optimizer Continuity",
            "active": opt_on,
            "status": "ON" if opt_on else "OFF",
            "summary": (
                f"init={init_tag} opt_state={pc.init_load_train_state} "
                f"c_warm={_fmt_steps(pc.critic_warmup_steps)} a_warm={_fmt_steps(pc.actor_lr_warmup_steps)}"
            ),
        },
        {
            "key": "equivariant_x_mirror_seam",
            "name": "Equivariant X-Mirror & Seam",
            "active": equiv_on,
            "status": "ON" if equiv_on else "OFF",
            "summary": (
                f"equiv={'ON' if mc.equivariant_x_mirror else 'OFF'} "
                f"seam={'ON(' + str(int(mc.x_mirror_seam_uu)) + 'uu)' if mc.smooth_x_mirror_seam else 'OFF'}"
            ),
        },
        {
            "key": "league_pfsp_mirror",
            "name": "League PFSP & Mirror",
            "active": league_on,
            "status": "ON" if league_on else "OFF",
            "summary": (
                f"mirror={lc.mirror_fraction:.2f} seed_min={lc.min_seed_fraction:.2f} "
                f"hist={len(lc.historical_bundles)} seeds={len(lc.seed_bundles)} pfsp={lc.pfsp_mode}"
            ),
        },
        {
            "key": "reward_channel0_pbrs",
            "name": "Reward Channel-0 / PBRS",
            "active": pbrs_on,
            "status": "ON" if pbrs_on else "OFF",
            "summary": (
                f"shape_lam={pc.shape_lambda_start:g}->{pc.shape_lambda_end:g} "
                f"pbrs_w={cc.phi_replay_pbrs_weight:g} goal_w={sim.reward.goal_weight:g}"
            ),
        },
    ]

    # 4. Drift & Integrity Warnings
    for g_info in groups_out:
        if (not g_info["is_asymmetric"]) and g_info["has_snapshot_bank"] and g_info["snapshot_share"] < 0.45:
            warnings.append(
                {
                    "severity": "CRITICAL",
                    "code": "LOW_SNAPSHOT_SHARE",
                    "message": (
                        f"g{g_info['group_idx']} ({g_info['mode']}) has snapshot_share="
                        f"{g_info['snapshot_share']*100:.1f}% < 45.0% "
                        f"(kickoff={g_info['kickoff_share']*100:.1f}%, proc={g_info['procedural_share']*100:.1f}%; "
                        f"check curriculum.group_procedural_weights / procedural_weight)."
                    ),
                }
            )
        mixed = (g_info["procedural_share"] > 0.0) or (g_info["snapshot_share"] > 0.0)
        if mixed and g_info["kickoff_share"] < float(cc.min_kickoff_floor) - 1e-6:
            warnings.append(
                {
                    "severity": "WARN",
                    "code": "MIXED_CURRICULUM_FLOOR",
                    "message": (
                        f"g{g_info['group_idx']} ({g_info['mode']}) kickoff_share={g_info['kickoff_share']:.3f} "
                        f"< min_kickoff_floor={cc.min_kickoff_floor:.2f}"
                    ),
                }
            )

    if mode_buckets["1v1"]["active"] and mode_buckets["1v1"]["player_share"] < 0.25:
        warnings.append(
            {
                "severity": "CRITICAL",
                "code": "LOW_1V1_PLAYER_SHARE",
                "message": (
                    f"1v1 player_share={mode_buckets['1v1']['player_share']*100:.1f}% < 25.0% "
                    f"(trained={mode_buckets['1v1']['trained_player_share']*100:.1f}%)"
                ),
            }
        )

    if float(pc.min_steady_sps) <= 0.0:
        warnings.append(
            {
                "severity": "CRITICAL",
                "code": "LOW_STEADY_SPS_WATCHDOG_DISABLED",
                "message": f"ppo.min_steady_sps={pc.min_steady_sps} <= 0 (low-SPS watchdog disabled)",
            }
        )

    if abs(float(pc.gamma_shape) - float(sim.reward.potential_gamma)) > 1e-6:
        warnings.append(
            {
                "severity": "CRITICAL",
                "code": "PBRS_GAMMA_MISMATCH",
                "message": (
                    f"ppo.gamma_shape ({pc.gamma_shape}) != sim.reward.potential_gamma ({sim.reward.potential_gamma})"
                ),
            }
        )

    ripple_hits = _contains_ripple(cfg)
    if ripple_hits:
        warnings.append(
            {
                "severity": "CRITICAL",
                "code": "HELD_OUT_RIPPLE_CONTAMINATION",
                "message": f"Held-out 'ripple' referenced in: {', '.join(ripple_hits)}",
            }
        )

    if lc.enabled and abs(float(lc.mirror_fraction) - 0.5) > 1e-6:
        warnings.append(
            {
                "severity": "WARN",
                "code": "MIRROR_FRACTION_DRIFT",
                "message": f"league.mirror_fraction={lc.mirror_fraction:.2f} != 0.50",
            }
        )

    if int(pc.epochs) != 1:
        warnings.append(
            {
                "severity": "WARN",
                "code": "PPO_EPOCHS_NOT_ONE",
                "message": f"ppo.epochs={pc.epochs} != 1",
            }
        )

    if spatial_model_on != spatial_ppo_on:
        warnings.append(
            {
                "severity": "WARN",
                "code": "SPATIAL_AUX_MISMATCH",
                "message": (
                    f"model.actor_spatial_aux_enabled={spatial_model_on} != ppo.spatial_aux_enabled={spatial_ppo_on}"
                ),
            }
        )

    # Explicit INFO/DORMANT notices so dormant capabilities never fade silently
    if lc.enabled and not exp_on:
        warnings.append(
            {
                "severity": "INFO",
                "code": "DORMANT_EXPLOITERS",
                "message": "PFSP Exploiters dormant (min_exploiter_fraction=0.0, exploiter_bundles=0)",
            }
        )
    if lc.enabled and not ext_on:
        warnings.append(
            {
                "severity": "INFO",
                "code": "DORMANT_EXTERNAL_ZPD",
                "message": (
                    f"GPU External ZPD dormant (external_arena_fraction={lc.external_arena_fraction:g}, "
                    f"external_opponents={len(lc.external_opponents)})"
                ),
            }
        )
    if not ks_on:
        warnings.append(
            {
                "severity": "INFO",
                "code": "DORMANT_KICKSTART",
                "message": "Multi-Teacher Kickstart dormant",
            }
        )
    if not spatial_on:
        warnings.append(
            {
                "severity": "INFO",
                "code": "DORMANT_SPATIAL_AUX",
                "message": "Spatial Physics Actor Aux dormant",
            }
        )
    if equiv_on and not bool(mc.smooth_x_mirror_seam):
        warnings.append(
            {
                "severity": "INFO",
                "code": "DORMANT_X_MIRROR_SEAM",
                "message": "smooth_x_mirror_seam=False (hard x=0 centerline sign-flip active)",
            }
        )
    if opt_on and not bool(pc.init_load_train_state):
        warnings.append(
            {
                "severity": "INFO",
                "code": "DORMANT_OPT_STATE",
                "message": (
                    f"init_load_train_state=False (fresh Adam moments; "
                    f"critic_warmup={_fmt_steps(pc.critic_warmup_steps)}, "
                    f"actor_lr_warmup={_fmt_steps(pc.actor_lr_warmup_steps)})"
                ),
            }
        )
    if not pbrs_on:
        warnings.append(
            {
                "severity": "INFO",
                "code": "DORMANT_PBRS_SHAPING",
                "message": "Reward Channel-0 / PBRS dormant (pure sparse goal reward)",
            }
        )

    warning_counts = {
        "critical": sum(1 for w in warnings if w["severity"] == "CRITICAL"),
        "warn": sum(1 for w in warnings if w["severity"] == "WARN"),
        "info": sum(1 for w in warnings if w["severity"] == "INFO"),
    }

    # 5. Config Diff vs Golden Baseline
    resolved_base, baseline_loaded, resolved_base_name = _resolve_baseline_cfg(
        baseline_cfg, baseline_name
    )
    baseline_diffs: list[dict[str, Any]] = []
    if resolved_base is not None:
        _diff_dicts(asdict(resolved_base), asdict(cfg), out=baseline_diffs)

    sym_snap_shares = [
        g["snapshot_share"]
        for g in groups_out
        if (not g["is_asymmetric"]) and g["has_snapshot_bank"]
    ]
    min_sym_snap_share = min(sym_snap_shares) if sym_snap_shares else 0.0

    audit_metrics: dict[str, float] = {
        "audit/critical_warnings": float(warning_counts["critical"]),
        "audit/warnings": float(warning_counts["warn"]),
        "audit/dormant_count": float(warning_counts["info"]),
        "audit/total_arenas": float(total_arenas),
        "audit/total_players": float(total_players),
        "audit/trained_players_est": float(total_trained_players),
        "audit/1v1_player_share": float(mode_buckets["1v1"]["player_share"]),
        "audit/2v2_player_share": float(mode_buckets["2v2"]["player_share"]),
        "audit/3v3_player_share": float(mode_buckets["3v3"]["player_share"]),
        "audit/uneven_player_share": float(mode_buckets["uneven"]["player_share"]),
        "audit/min_sym_snapshot_share": float(min_sym_snap_share),
        "audit/baseline_diff_count": float(len(baseline_diffs)),
    }

    return {
        "run_name": str(cfg.run_name),
        "total_timesteps": int(cfg.total_timesteps),
        "total_arenas": int(total_arenas),
        "total_players": int(total_players),
        "trained_players_est": float(total_trained_players),
        "steps_per_iter": int(pc.steps_per_rollout) * int(total_players),
        "trained_steps_per_iter": float(pc.steps_per_rollout) * float(total_trained_players),
        "groups": groups_out,
        "modes": mode_buckets,
        "toolbox": toolbox,
        "warnings": warnings,
        "warning_counts": warning_counts,
        "baseline_name": resolved_base_name,
        "baseline_loaded": baseline_loaded,
        "baseline_diffs": baseline_diffs,
        "audit_metrics": audit_metrics,
    }


def format_config_audit_banner(report: dict[str, Any]) -> str:
    """Format a compact (~25-35 line), scannable startup audit banner."""
    lines: list[str] = []
    lines.append(
        f"=== CONFIG & TECHNIQUE AUDIT | {report['run_name']} | "
        f"{report['total_arenas']} arenas | {report['total_players']:,} players "
        f"({report['trained_players_est']:,.0f} trained) | "
        f"{report['steps_per_iter']:,} steps/iter ==="
    )

    modes = report["modes"]
    mode_parts = [
        f"{m}={modes[m]['player_share']*100:.1f}%({modes[m]['arenas']}a,{modes[m]['trained_player_share']*100:.1f}%trn)"
        for m in ("1v1", "2v2", "3v3", "uneven")
        if modes[m]["arenas"] > 0
    ]
    lines.append(f"Mode Share: {' | '.join(mode_parts) if mode_parts else 'none'}")

    for g in report["groups"]:
        if g["num_buckets"] > 0:
            b_desc = (
                f"[{g['num_buckets']}b: {g['num_ssl_buckets']}ssl+{g['num_drill_buckets']}dr, "
                f"~{g['per_drill_est']*100:.1f}%/drill"
                + (f", sub={g['subgame_max_seconds']:g}s]" if g["subgame_max_seconds"] > 0 else "]")
            )
        else:
            b_desc = "[0b]"
        lines.append(
            f"  g{g['group_idx']} {g['mode']:<3s} ({g['arenas']:>3d}a): "
            f"KO={g['kickoff_share']*100:4.1f}% PROC={g['procedural_share']*100:4.1f}% "
            f"SNAP={g['snapshot_share']*100:4.1f}% {b_desc}"
        )

    lines.append("Toolbox:")
    for item in report["toolbox"]:
        tag = "ON " if item["active"] else "OFF"
        lines.append(f"  [{tag}] {item['name']:<28s}: {item['summary']}")

    wc = report["warning_counts"]
    lines.append(
        f"Audit Status: CRITICAL={wc['critical']} | WARN={wc['warn']} | DORMANT/INFO={wc['info']}"
    )
    for w in report["warnings"]:
        if w["severity"] in ("CRITICAL", "WARN"):
            lines.append(f"  [{w['severity']}] {w['code']}: {w['message']}")
    dormant_codes = [w["code"].replace("DORMANT_", "") for w in report["warnings"] if w["severity"] == "INFO"]
    if dormant_codes:
        lines.append(f"  [DORMANT] {', '.join(dormant_codes)}")

    if report.get("baseline_loaded"):
        diffs = report.get("baseline_diffs", [])
        lines.append(
            f"Baseline Diff vs {Path(report['baseline_name']).name}: {len(diffs)} field(s)"
        )
    else:
        lines.append("Baseline Diff: (baseline YAML not found)")
    return "\n".join(lines)
