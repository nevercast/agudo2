"""Unit tests for `interp.merge_search` (block partitioning, DARE-TIES, CMA-ES, Ripple exclusion, SHA-256 bundles)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from rl.config import ModelConfig
from rl.models import ActorCriticEntityTx
from rl.zoo.bundle import load_checkpoint_bundle, save_checkpoint_bundle

from interp.checkpoints import CheckpointRecord, extract_shared_keys, load_parameter_matrix
from interp.merge_search import (
    CMAES,
    EvalStageSpec,
    FastMultiModeEvaluator,
    FitnessConfig,
    MatchupStats,
    MergeSearchSpace,
    TaskVectorCatalog,
    apply_actor_vector_to_model,
    assert_no_ripple_keys,
    build_bundle_task_catalog,
    build_ripple_free_subspace_vectors,
    compute_manifold_fitness,
    dare_sparsify_vector,
    generate_dare_crn_masks,
    materialize_merged_bundle,
    pareto_nondominated_indices,
    partition_actor_keys,
    run_cmaes_manifold_search,
    strip_ripple_metrics,
    synthesize_actor_vector,
    ties_merge_vectors,
    trim_by_magnitude,
)


def _make_bundle(
    target_dir: Path,
    *,
    seed: int,
    step: int,
    run_name: str,
    n_layers: int = 2,
    d_model: int = 16,
    n_heads: int = 2,
    ffn_dim: int = 32,
    parent_hash: str | None = None,
    metrics: dict[str, float] | None = None,
) -> CheckpointRecord:
    torch.manual_seed(seed)
    cfg = ModelConfig(
        entity_dim=26,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        ffn_dim=ffn_dim,
        num_actions=90,
        action_space="discrete90",
        critic_type="hl_gauss",
        aux_critic_enabled=False,
        ppg_aux_enabled=False,
        equivariant_x_mirror=False,
    )
    model = ActorCriticEntityTx(cfg)
    meta = save_checkpoint_bundle(
        target_dir,
        model,
        step=step,
        iteration=1,
        run_name=run_name,
        parent_policy_hash=parent_hash,
    )
    return CheckpointRecord(
        name=target_dir.name,
        path=target_dir,
        run_name=run_name,
        step=step,
        cumulative_step=step,
        iteration=1,
        action_schema=meta.action_schema,
        obs_schema=meta.obs_schema,
        policy_hash=meta.policy_hash,
        parent_policy_hash=parent_hash,
        parent_name=None,
        category="t2_sprint",
        model_config=dict(meta.model_config),
        elo_1v1=1800.0,
        elo_2v2=2300.0,
        elo_3v3=2200.0,
        metrics=dict(metrics or {}),
    )


def test_entity_tx_v2_block_partition_exact_coverage(tmp_path: Path) -> None:
    # Full EntityTx v2 dimensions (d_model=256, n_heads=4, n_layers=3, ffn_dim=768)
    r_full = _make_bundle(
        tmp_path / "full_v2",
        seed=1,
        step=100,
        run_name="full_v2",
        n_layers=3,
        d_model=256,
        n_heads=4,
        ffn_dim=768,
    )
    keys, _ = extract_shared_keys([r_full], prefixes=("actor_trunk.", "actor_head."))
    _, key_slices = load_parameter_matrix([r_full], keys, dtype=np.dtype(np.float32))

    p10 = partition_actor_keys(key_slices, preset="10block")
    assert p10.total_dim == 2_398_810
    assert p10.num_blocks == 10
    assert sum(b.num_params for b in p10.blocks) == 2_398_810
    all_idx_10 = np.concatenate([b.indices for b in p10.blocks])
    assert np.array_equal(np.sort(all_idx_10), np.arange(p10.total_dim))

    p5 = partition_actor_keys(key_slices, preset="5group")
    assert p5.total_dim == 2_398_810
    assert p5.num_blocks == 5
    assert sum(b.num_params for b in p5.blocks) == 2_398_810
    all_idx_5 = np.concatenate([b.indices for b in p5.blocks])
    assert np.array_equal(np.sort(all_idx_5), np.arange(p5.total_dim))


def test_dare_ties_sign_resolution_and_unbiased_rescaling() -> None:
    # 1. DARE unbiased expectation property E[tilde(tau)] == tau
    rng = np.random.default_rng(123)
    delta = np.array([1.0, -2.5, 0.4, 3.2], dtype=np.float64)
    p = 0.6
    trials = 4000
    acc = np.zeros_like(delta)
    for _ in range(trials):
        u = rng.random(delta.shape)
        acc += dare_sparsify_vector(delta, p, u)
    mean_est = acc / trials
    assert np.allclose(mean_est, delta, atol=0.12)

    # CRN determinism check
    u_fixed = generate_dare_crn_masks(1, delta.size, seed=77)[0]
    assert np.array_equal(
        dare_sparsify_vector(delta, 0.5, u_fixed),
        dare_sparsify_vector(delta, 0.5, u_fixed),
    )

    # 2. TIES trimming keeps exact top-k magnitudes
    v = np.array([0.1, -5.0, 0.3, 2.0, -0.05], dtype=np.float64)
    trimmed = trim_by_magnitude(v, keep_frac=0.4)
    assert np.allclose(trimmed, np.array([0.0, -5.0, 0.0, 2.0, 0.0]))

    # 3. TIES sign election + disjoint merge
    # Coordinate 0: +1.0 (w=0.6) vs -0.2 (w=0.4) -> vote = +0.52 -> +1 wins; only task 0 agrees -> lam * (+0.6*1.0)/0.6 = +1.0
    # Coordinate 1: +0.5 (w=0.6) vs +1.5 (w=0.4) -> both agree -> +0.6*0.5 + 0.4*1.5 = +0.9
    deltas = np.array(
        [
            [1.0, 0.5],
            [-0.2, 1.5],
        ],
        dtype=np.float64,
    )
    weights = np.array([0.6, 0.4], dtype=np.float64)
    merged = ties_merge_vectors(deltas, weights, trim_keep_frac=1.0)
    assert merged[0] == pytest.approx(1.0, abs=1e-12)
    assert merged[1] == pytest.approx(0.9, abs=1e-12)

    # 4. Exact reduction to linear soup when all signs agree & trim=1.0
    agree_deltas = np.array([[1.0, -2.0, 0.5], [3.0, -4.0, 1.5]], dtype=np.float64)
    w_soup = np.array([0.25, 0.75], dtype=np.float64)
    assert np.allclose(
        ties_merge_vectors(agree_deltas, w_soup, trim_keep_frac=1.0),
        w_soup @ agree_deltas,
        atol=1e-12,
    )


def test_cmaes_ask_tell_determinism_and_sphere_convergence() -> None:
    lo = np.full(6, -2.0)
    hi = np.full(6, 2.0)
    target = np.array([0.6, -0.8, 1.1, -0.3, 0.0, 0.9])

    cma_a = CMAES(np.zeros(6), sigma=0.5, pop_size=10, bounds=(lo, hi), seed=999)
    cma_b = CMAES(np.zeros(6), sigma=0.5, pop_size=10, bounds=(lo, hi), seed=999)

    for _ in range(25):
        pop_a = cma_a.ask()
        pop_b = cma_b.ask()
        assert np.array_equal(pop_a, pop_b)
        assert np.all(pop_a >= lo) and np.all(pop_a <= hi)
        fits = -np.sum((pop_a - target[None, :]) ** 2, axis=1)
        st_a = cma_a.tell(pop_a, fits, maximize=True)
        st_b = cma_b.tell(pop_b, fits, maximize=True)
        assert np.array_equal(st_a.mean, st_b.mean)
        assert st_a.sigma == st_b.sigma

    assert np.linalg.norm(cma_a.best_solution - target) < 0.08
    assert cma_a.best_fitness > -0.01


def test_strict_ripple_exclusion_in_basis_fitness_and_evaluator(tmp_path: Path) -> None:
    # 1. Fitness & MatchupStats must raise immediately on any Ripple key or opponent
    with pytest.raises(ValueError, match="Ripple leakage"):
        assert_no_ripple_keys({"1v1_ripple": {"winrate": 1.0}})
    with pytest.raises(ValueError, match="Ripple leakage"):
        MatchupStats.from_eval_dict("1v1_ripple", {"games": 16, "wins": 10})
    with pytest.raises(ValueError, match="Ripple leakage"):
        compute_manifold_fitness(
            {
                "1v1_galactus": {"games": 16, "wins": 8, "ko_for": 10, "ko_against": 10, "op_for": 20, "op_against": 18},
                "custom": {"games": 16, "wins": 8, "opp_spec": "external_ripple"},
            }
        )

    # 2. FastMultiModeEvaluator.eval_spec must forbid ripple
    r0 = _make_bundle(tmp_path / "base", seed=10, step=100, run_name="base")
    ev = FastMultiModeEvaluator(r0.path, device="cpu")
    with pytest.raises(ValueError, match="Ripple leakage"):
        ev.eval_spec(EvalStageSpec("leak_test", "ripple", team_size=1, seed_pairs=1, regulation_seconds=10.0))

    # 3. Subspace builder must be bit-identical regardless of poisoned Ripple / BT-Elo metrics
    recs_clean: list[CheckpointRecord] = []
    recs_poisoned: list[CheckpointRecord] = []
    specs = [
        ("t2_27_ctrl", 1, 0.2, 0.3, 0.9, 0.1, 1000.0),
        ("t2_27_inoc", 6, 0.9, 0.2, 0.5, 0.7, 1800.0),
        ("gs_inoc_contrast", 7, 0.4, 0.9, 0.2, 0.3, 1400.0),
        ("t2_contrast_burnin_300m", 2, 0.6, 0.5, 0.6, 0.9, 2000.0),
        ("gen5_18b", 3, 0.3, 0.7, 0.7, 0.2, 1100.0),
        ("gen5_19b", 4, 0.8, 0.4, 0.4, 0.99, 2500.0),
        ("gen5_20b", 5, 0.5, 0.8, 0.8, 0.4, 1500.0),
    ]
    for nm, sd, c1, c2, c3, rip, elo_poison in specs:
        m_a = {
            "1v1_chronos_wr": c1,
            "2v2_chronos_wr": c2,
            "3v3_chronos_wr": c3,
            "1v1_ripple_wr": rip,
            "1v1_elo": elo_poison,
        }
        m_b = {
            "1v1_chronos_wr": c1,
            "2v2_chronos_wr": c2,
            "3v3_chronos_wr": c3,
            "1v1_ripple_wr": 1.0 - rip,
            "1v1_elo": 5000.0 - elo_poison,
        }
        r_a = _make_bundle(tmp_path / f"a_{nm}", seed=sd, step=sd * 100, run_name=nm, metrics=m_a)
        r_a.name = nm
        r_b = _make_bundle(tmp_path / f"b_{nm}", seed=sd, step=sd * 100, run_name=nm, metrics=m_b)
        r_b.name = nm
        r_b.elo_1v1 = 5000.0 - elo_poison
        recs_clean.append(r_a)
        recs_poisoned.append(r_b)

    stripped = strip_ripple_metrics(recs_poisoned)
    assert all(r.elo_1v1 is None and "1v1_ripple_wr" not in r.metrics and "1v1_elo" not in r.metrics for r in stripped)

    keys, _ = extract_shared_keys(recs_clean, prefixes=("actor_trunk.", "actor_head."))
    mat, slices = load_parameter_matrix(recs_clean, keys, dtype=np.dtype(np.float64))
    sub_a = build_ripple_free_subspace_vectors(recs_clean, mat, slices, k_components=4)
    sub_b = build_ripple_free_subspace_vectors(recs_poisoned, mat, slices, k_components=4)
    for k in sub_a:
        assert np.array_equal(sub_a[k], sub_b[k])


def test_bundle_roundtrip_sha256_and_inference_parity(tmp_path: Path) -> None:
    r_base = _make_bundle(tmp_path / "base", seed=11, step=100, run_name="base")
    r_18 = _make_bundle(tmp_path / "18b", seed=12, step=200, run_name="18b", parent_hash=r_base.policy_hash)
    r_19 = _make_bundle(tmp_path / "19b", seed=13, step=300, run_name="19b", parent_hash=r_base.policy_hash)

    keys, _ = extract_shared_keys([r_base, r_18, r_19], prefixes=("actor_trunk.", "actor_head."))
    mat, key_slices = load_parameter_matrix([r_base, r_18, r_19], keys, dtype=np.dtype(np.float64))
    part = partition_actor_keys(key_slices, preset="5group")

    catalog = TaskVectorCatalog(
        base_name="base",
        base_path=r_base.path,
        base_vector=mat[0],
        task_names=("18b", "19b"),
        task_vectors=np.stack([mat[1] - mat[0], mat[2] - mat[0]], axis=0),
        shared_keys=tuple(keys),
        key_slices=tuple(key_slices),
        partition=part,
    )
    space = MergeSearchSpace("block_dare_ties", num_blocks=part.num_blocks, num_tasks=2)
    genome = space.encode_uniform_soup([0.4, 0.6], dare_drop_rates=[0.2, 0.1], trim_keep_frac=0.8)
    crn = generate_dare_crn_masks(2, catalog.total_dim, seed=55)
    actor_vec = synthesize_actor_vector(catalog, space, genome, dare_crn_uniforms=crn)

    out_dir = tmp_path / "merged_bundle"
    dst, meta = materialize_merged_bundle(
        r_base.path,
        actor_vec,
        key_slices,
        out_dir,
        run_name="merged_test",
        recipe_metadata={"note": "roundtrip"},
    )
    assert not (dst / "train_state.pt").exists()
    assert (dst / "merge_recipe.json").is_file()

    # Load & verify SHA-256 + exact logit parity with in-memory patching
    mdl_disk, meta_disk, ts = load_checkpoint_bundle(dst, device="cpu", load_train_state=False)
    assert meta_disk.policy_hash == meta.policy_hash
    assert ts is None

    mdl_mem, _, _ = load_checkpoint_bundle(r_base.path, device="cpu", load_train_state=False)
    apply_actor_vector_to_model(mdl_mem, actor_vec, key_slices)

    torch.manual_seed(0)
    ent = torch.randn(4, 42, 26)
    emask = torch.ones(4, 42, dtype=torch.uint8)
    amask = torch.ones(4, 90, dtype=torch.uint8)
    with torch.no_grad():
        logits_disk = mdl_disk.actor_logits(ent, emask, amask)
        logits_mem = mdl_mem.actor_logits(ent, emask, amask)
    assert torch.allclose(logits_disk, logits_mem, atol=1e-6)

    # Corrupt meta.json policy_hash -> load_checkpoint_bundle must reject checksum mismatch
    raw_meta = json.loads((dst / "meta.json").read_text(encoding="utf-8"))
    raw_meta["policy_hash"] = "0" * 64
    (dst / "meta.json").write_text(json.dumps(raw_meta), encoding="utf-8")
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_checkpoint_bundle(dst, device="cpu")


def test_end_to_end_cmaes_manifold_search_with_surrogate(tmp_path: Path) -> None:
    r_base = _make_bundle(tmp_path / "base", seed=20, step=100, run_name="t2_contrast_burnin_300m")
    r_18 = _make_bundle(tmp_path / "18b", seed=21, step=200, run_name="gen5_18b")
    r_19 = _make_bundle(tmp_path / "19b", seed=22, step=300, run_name="gen5_19b")
    r_20 = _make_bundle(tmp_path / "20b", seed=23, step=400, run_name="gen5_20b")

    keys, _ = extract_shared_keys([r_base, r_18, r_19, r_20], prefixes=("actor_trunk.", "actor_head."))
    mat, key_slices = load_parameter_matrix([r_base, r_18, r_19, r_20], keys, dtype=np.dtype(np.float64))
    part = partition_actor_keys(key_slices, preset="5group")

    catalog = TaskVectorCatalog(
        base_name="t2_contrast_burnin_300m",
        base_path=r_base.path,
        base_vector=mat[0],
        task_names=("gen5_18b", "gen5_19b", "gen5_20b"),
        task_vectors=np.stack([mat[1] - mat[0], mat[2] - mat[0], mat[3] - mat[0]], axis=0),
        shared_keys=tuple(keys),
        key_slices=tuple(key_slices),
        partition=part,
    )

    # Target actor vector: mix 20b on block0 (kickoff) and 19b on block2+readout (open-play)
    target_vec = mat[0].copy()
    for b_idx, blk in enumerate(part.blocks):
        w = np.array([0.2, 0.2, 0.6]) if b_idx == 0 else np.array([0.1, 0.7, 0.2])
        target_vec[blk.indices] += w @ catalog.task_vectors[:, blk.indices]

    def _surrogate_eval(actor_vec: np.ndarray, gen: int, idx: int) -> dict[str, MatchupStats]:
        del gen, idx
        dist = float(np.linalg.norm(actor_vec - target_vec))
        gal_wr = float(np.clip(0.85 - 0.12 * dist, 0.0, 1.0))
        chr_wr = float(np.clip(0.80 - 0.08 * dist, 0.0, 1.0))
        op_diff = int(round((gal_wr - 0.45) * 32))
        ko_diff = int(round((chr_wr - 0.45) * 20))
        return {
            "1v1_galactus": MatchupStats(
                "1v1_galactus", 8, int(round(gal_wr * 8)), 0, 8 - int(round(gal_wr * 8)),
                gal_wr, 0.1, ko_for=max(0, 10 + ko_diff), ko_against=10, op_for=max(0, 20 + op_diff), op_against=20
            ),
            "1v1_chronos": MatchupStats(
                "1v1_chronos", 8, int(round(chr_wr * 8)), 0, 8 - int(round(chr_wr * 8)),
                chr_wr, 0.1, ko_for=12, ko_against=8, op_for=18, op_against=16
            ),
            "2v2_galactus": MatchupStats(
                "2v2_galactus", 8, 3, 1, 4, 0.4375, 0.12, ko_for=6, ko_against=6, op_for=14, op_against=16
            ),
        }

    out_dir = tmp_path / "search_out"
    summary = run_cmaes_manifold_search(
        catalog,
        recipe_kind="block_dare_ties",
        warm_start="soup_19b_20b_50",
        generations=5,
        pop_size=8,
        sigma=0.25,
        seed=42,
        evaluate_actor_fn=_surrogate_eval,
        output_dir=out_dir,
        top_k_save=2,
    )

    assert len(summary["history"]) == 5
    assert summary["history"][-1]["overall_best_fitness"] >= summary["history"][0]["gen_best_fitness"]
    assert len(summary["pareto_front"]) >= 1
    assert len(summary["top_candidates"]) == 2
    assert (out_dir / "search_summary.json").is_file()
    for cinfo in summary["top_candidates"]:
        mdl, _, _ = load_checkpoint_bundle(cinfo["bundle_dir"], device="cpu")
        assert mdl is not None

    # Verify Pareto helper explicitly
    nd = pareto_nondominated_indices([[1.0, 0.0], [0.5, 0.8], [0.4, 0.7], [1.0, 0.0]])
    assert nd == [0, 1, 3]

    # Verify interior DARE/TIES warm-start & per_block_delta_l2 metadata logging
    summary_json = json.loads((out_dir / "search_summary.json").read_text(encoding="utf-8"))
    assert summary_json["init_dare_p"] == pytest.approx(0.05)
    assert summary_json["init_trim_keep"] == pytest.approx(0.90)
    top0 = summary_json["top_candidates"][0]
    assert "per_block_delta_l2" in top0
    assert "total_actor_l2" in top0["per_block_delta_l2"]
    recipe_json = json.loads((Path(top0["bundle_dir"]) / "merge_recipe.json").read_text(encoding="utf-8"))
    assert set(recipe_json["per_block_delta_l2"].keys()) == set(part.block_names) | {"total_actor_l2"}


def test_stage1b_gating_strict_monotonicity() -> None:
    expected = ["1v1_galactus", "1v1_chronos", "2v2_galactus", "2v2_chronos"]
    stage1a = {
        "1v1_galactus": MatchupStats("1v1_galactus", 8, 2, 0, 6, 0.25, 0.15, ko_for=6, ko_against=14, op_for=12, op_against=20),
        "1v1_chronos": MatchupStats("1v1_chronos", 8, 3, 1, 4, 0.4375, 0.17, ko_for=8, ko_against=4, op_for=14, op_against=18),
    }
    # Gated-out skips Stage-1B
    res_gated_out = compute_manifold_fitness(stage1a, expected_matchup_keys=expected)
    assert res_gated_out["skipped_matchups"] == ["2v2_galactus", "2v2_chronos"]
    assert res_gated_out["gate_skip_penalty"] > 0.0

    # Gated-in evaluates Stage-1B even with poor 0% 2v2 results (still better than gated-out fallback!)
    stage1ab_poor = {
        **stage1a,
        "2v2_galactus": MatchupStats("2v2_galactus", 8, 0, 0, 8, 0.0, 0.0, ko_for=2, ko_against=18, op_for=10, op_against=32),
        "2v2_chronos": MatchupStats("2v2_chronos", 8, 0, 1, 7, 0.0625, 0.08, ko_for=4, ko_against=10, op_for=12, op_against=24),
    }
    res_gated_in = compute_manifold_fitness(stage1ab_poor, expected_matchup_keys=expected)
    assert res_gated_in["skipped_matchups"] == []
    assert res_gated_in["gate_skip_penalty"] == 0.0
    assert res_gated_in["fitness"] > res_gated_out["fitness"]


def test_evaluator_cache_restore_bit_identical_and_close(tmp_path: Path) -> None:
    from rl.eval.fast_batch import BatchedEvalContext

    r_base = _make_bundle(tmp_path / "base_sim", seed=31, step=100, run_name="base_sim")
    spec = EvalStageSpec(
        "1v1_chronos",
        "chronos",
        team_size=1,
        seed_pairs=2,
        regulation_seconds=4.0,
        base_seed=912345,
        kickoff_window_seconds=5.0,
    )
    ref_ctx = BatchedEvalContext(device="cpu", sim_threads=2, repo_root=".")
    ref_raw = ref_ctx.eval_matchup(
        bundle=r_base.path,
        opp_spec="chronos",
        team_size=1,
        seed_pairs=2,
        regulation_seconds=4.0,
        base_seed=912345,
        kickoff_window_seconds=5.0,
    )
    ref_stats = MatchupStats.from_eval_dict(spec.key, ref_raw)

    with FastMultiModeEvaluator(r_base.path, repo_root=".", device="cpu", sim_threads=2, cache_sim_groups=True) as ev:
        res1 = ev.eval_spec(spec)
        assert len(ev._sim_cache) == 1
        assert len(ev._idx_cache) == 1
        assert res1 == ref_stats
        res2 = ev.eval_spec(spec)
        assert len(ev._sim_cache) == 1
        assert res1 == res2
    assert len(ev._sim_cache) == 0
    assert len(ev._idx_cache) == 0
    assert ev._chronos_bot is None


def test_lift_5group_recipe_to_10block_exact_parity(tmp_path: Path) -> None:
    from interp.merge_search.run_search import lift_recipe_to_search_space

    r_base = _make_bundle(tmp_path / "base_l", seed=41, step=100, run_name="base_l")
    r_18 = _make_bundle(tmp_path / "18_l", seed=42, step=200, run_name="18_l", parent_hash=r_base.policy_hash)
    r_19 = _make_bundle(tmp_path / "19_l", seed=43, step=300, run_name="19_l", parent_hash=r_base.policy_hash)
    keys, key_slices = extract_shared_keys([r_base, r_18, r_19], prefixes=("actor_trunk.", "actor_head."))
    mat, key_slices = load_parameter_matrix([r_base, r_18, r_19], keys, dtype=np.dtype(np.float64))

    part5 = partition_actor_keys(key_slices, preset="5group")
    part10 = partition_actor_keys(key_slices, preset="10block")
    tvs = np.stack([mat[1] - mat[0], mat[2] - mat[0]], axis=0)
    cat5 = TaskVectorCatalog("base_l", r_base.path, mat[0], ("18_l", "19_l"), tvs, tuple(keys), tuple(key_slices), part5)
    cat10 = TaskVectorCatalog("base_l", r_base.path, mat[0], ("18_l", "19_l"), tvs, tuple(keys), tuple(key_slices), part10)

    sp5 = MergeSearchSpace("block_linear_soup", num_blocks=part5.num_blocks, num_tasks=2)
    sp10 = MergeSearchSpace("block_linear_soup", num_blocks=part10.num_blocks, num_tasks=2)
    g5 = np.linspace(-0.2, 0.8, part5.num_blocks * 2, dtype=np.float64)
    vec5 = synthesize_actor_vector(cat5, sp5, g5)

    recipe_p = tmp_path / "merge_recipe.json"
    recipe_p.write_text(
        json.dumps(
            {
                "recipe_kind": "block_linear_soup",
                "block_names": list(part5.block_names),
                "task_names": list(cat5.task_names),
                "decoded": {"block_weights": sp5.decode(g5)["block_weights"].tolist()},
            }
        ),
        encoding="utf-8",
    )
    g10 = lift_recipe_to_search_space(recipe_p, cat10, sp10)
    vec10 = synthesize_actor_vector(cat10, sp10, g10)
    assert float(np.max(np.abs(vec5 - vec10))) < 1e-12


def test_build_bundle_task_catalog_and_ripple_guard(tmp_path: Path) -> None:
    r_base = _make_bundle(tmp_path / "base_b", seed=51, step=100, run_name="base_b")
    r_a = _make_bundle(tmp_path / "t3_15b", seed=52, step=200, run_name="t3_15b")
    r_b = _make_bundle(tmp_path / "t3_20b", seed=53, step=300, run_name="t3_20b")

    with pytest.raises(ValueError, match="Ripple"):
        build_bundle_task_catalog(r_base.path, [("bad_ripple_cand", r_a.path)])

    cat = build_bundle_task_catalog(
        r_base.path,
        [("t3_15b", r_a.path), ("t3_20b", r_b.path)],
        partition_preset="10block",
    )
    assert cat.task_names == ("t3_15b", "t3_20b")
    assert cat.task_vectors.shape == (2, cat.total_dim)
    sp = MergeSearchSpace("block_linear_soup", num_blocks=cat.partition.num_blocks, num_tasks=2)
    g = sp.encode_uniform_soup(np.array([0.5, 0.5], dtype=np.float64))
    vec = synthesize_actor_vector(cat, sp, g)
    assert vec.shape == (cat.total_dim,)


def test_build_stage1_specs_with_3v3() -> None:
    from interp.merge_search.run_search import build_stage1_specs

    s1a, s1b_no3 = build_stage1_specs(stage1a_pairs=3, stage1b_pairs=2, include_3v3=False)
    assert [s.key for s in s1a] == ["1v1_galactus", "1v1_chronos"]
    assert [s.key for s in s1b_no3] == ["2v2_galactus", "2v2_chronos"]

    _, s1b_with3 = build_stage1_specs(
        stage1a_pairs=3, stage1b_pairs=2, include_3v3=True, stage1b_3v3_pairs=2, stage1b_3v3_seconds=180.0
    )
    assert [s.key for s in s1b_with3] == [
        "2v2_galactus",
        "2v2_chronos",
        "3v3_galactus",
        "3v3_chronos",
    ]
    assert s1b_with3[2].team_size == 3
    assert s1b_with3[2].seed_pairs == 2



