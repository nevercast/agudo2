"""Tests for external-bot eval optimizations, exact parity, and selective measurement controls."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest
import torch

from rl.config import ModelConfig
from rl.distill.fast_obs import RawStateBuffers
from rl.eval.behavioral_metrics import BehavioralTracker
from rl.eval.bots import EntityTxPolicy, GalactusBot
from rl.eval.domain import Candidate, paired_games
from rl.eval.ledger import GauntletLedger
from rl.models import ActorCriticEntityTx
from rl.zoo import save_checkpoint_bundle
import scripts.eval_gauntlet_8anchor as g8
import scripts.eval_multimode_external_gauntlet as gmm
from sim_core import TERMINAL_NORMAL, make_sim_group

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = REPO_ROOT / "assets"


def _make_tiny_bundle(tmp_path: Path, name: str = "tiny", action_space: str = "discrete90", seed: int = 7) -> Path:
    torch.manual_seed(seed)
    cfg = ModelConfig(
        action_space=action_space,
        num_actions=90 if action_space == "discrete90" else 8,
        d_model=32,
        n_heads=2,
        n_layers=1,
        ffn_dim=64,
        use_bf16=False,
    )
    model = ActorCriticEntityTx(cfg)
    bdir = tmp_path / name
    save_checkpoint_bundle(bdir, model, step=1000, iteration=1, run_name=name)
    return bdir


@pytest.mark.parametrize("team_size", [1, 3])
def test_behavioral_tracker_observe_raw_exact_parity(team_size: int) -> None:
    """Zero-dict `observe_raw()` must match `observe(get_arena_state(0))` bit-for-bit over live RocketSim steps."""
    grp, buf = make_sim_group(
        num_arenas=1,
        team_size=team_size,
        base_seed=901 + team_size,
        num_threads=1,
        tick_skip=8,
        action_delay=7,
        no_touch_seconds=0.0,
        max_episode_seconds=0.0,
        collision_meshes_dir=ASSETS_DIR,
        pin_memory=False,
        use_direct_controls=True,
    )
    raw = RawStateBuffers(grp, pin_memory=False)
    assert raw.supported
    grp.reset_all()

    t_dict = BehavioralTracker(team_size=team_size)
    t_raw = BehavioralTracker(team_size=team_size)
    dt = 8.0 / 120.0
    rng = np.random.default_rng(123 + team_size)

    for _ in range(120):
        st = grp.get_arena_state(0)
        raw.capture(grp)
        t_dict.observe(st, dt)
        t_raw.observe_raw(raw.ball.numpy()[0], raw.cars.numpy()[0], dt)

        # Drive all cars toward ball + boost to trigger touches, shots, boost burn, aerials
        buf.controls.copy_(torch.from_numpy(rng.uniform(-1.0, 1.0, size=(2 * team_size, 8)).astype(np.float32)))
        buf.controls[:, 0] = 1.0
        buf.controls[:, 6] = 1.0
        grp.step_first_half_async()
        grp.sync()
        grp.step_second_half_async()
        grp.sync()

        if int(buf.terminals[0].item()) == TERMINAL_NORMAL:
            rb = float(buf.rewards[0, 0].item())
            if rb > 0.0:
                t_dict.on_goal(0)
                t_raw.on_goal(0)
            elif rb < 0.0:
                t_dict.on_goal(1)
                t_raw.on_goal(1)
            else:
                t_dict.reset_kickoff()
                t_raw.reset_kickoff()

    assert t_raw.export_raw() == t_dict.export_raw()


@pytest.mark.parametrize("action_space", ["discrete90", "factored8"])
def test_entity_tx_batched_controls_exact_parity(tmp_path: Path, action_space: str) -> None:
    """`act_batch_controls` and `act_batch_controls_split` must match single-car `act_controls` exactly."""
    bdir = _make_tiny_bundle(tmp_path, name=f"tiny_{action_space}", action_space=action_space)
    pol = EntityTxPolicy(bdir, device="cpu", deterministic=True)

    grp, buf = make_sim_group(
        num_arenas=2,
        team_size=3,
        base_seed=55,
        num_threads=1,
        tick_skip=8,
        action_delay=7,
        collision_meshes_dir=ASSETS_DIR,
        pin_memory=False,
        use_direct_controls=True,
    )
    grp.reset_all()
    st = grp.get_arena_state(0)
    b = 6
    single = np.stack(
        [pol.act_controls(st, i, buf.entities[i], buf.entity_mask[i], buf.action_mask[i]) for i in range(b)],
        axis=0,
    )
    batched = pol.act_batch_controls(buf.entities[:b], buf.entity_mask[:b], buf.action_mask[:b])
    split = pol.act_batch_controls_split(
        buf.entities[:b, :8, :],
        buf.entities[:b, 8:, : pol._pad_dim],
        buf.entity_mask[:b, :8],
        buf.action_mask[:b],
    )
    assert np.allclose(batched, single, atol=1e-6)
    assert np.allclose(split, single, atol=1e-6)


def test_selective_eval_plan_and_ood_warnings(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Verify `--profile`, `--only-pairs`, `--skip-pairs`, OOD Ripple warning, `<16g` warning, and `--dry-run`."""
    bdir = _make_tiny_bundle(tmp_path, "cand_a")
    out_json = tmp_path / "out.json"

    # 1) fast-gpu profile skips Ripple and emits OOD Ripple warning
    args_fast = gmm.parse_args(
        ["--candidates", f"a={bdir}", "--profile", "fast-gpu", "--json-out", str(out_json), "--dry-run"]
    )
    pairs_fast, warns_fast = gmm._resolve_eval_plan(args_fast)
    assert all(o != "ripple" for _, o in pairs_fast)
    assert any("OOD Ripple" in w for w in warns_fast)

    # 2) skip-pairs excluding 1v1 saves 1v1 while preserving 2v2/3v3 OOD Ripple (no OOD warning!)
    args_skip = gmm.parse_args(
        [
            "--candidates", f"a={bdir}",
            "--skip-pairs", "1v1:ripple", "1v1:galactus", "1v1:chronos",
            "--json-out", str(out_json),
        ]
    )
    pairs_skip, warns_skip = gmm._resolve_eval_plan(args_skip)
    assert (2, "ripple") in pairs_skip and (3, "ripple") in pairs_skip
    assert all(m != 1 for m, _ in pairs_skip)
    assert not any("OOD Ripple" in w for w in warns_skip)

    # 3) only-pairs allowlist + underpowered seed_pairs warning
    args_only = gmm.parse_args(
        [
            "--candidates", f"a={bdir}",
            "--only-pairs", "2v2:chronos", "3v3:chronos",
            "--seed-pairs", "2",
            "--json-out", str(out_json),
            "--dry-run",
        ]
    )
    pairs_only, warns_only = gmm._resolve_eval_plan(args_only)
    assert pairs_only == [(2, "chronos"), (3, "chronos")]
    assert any("AGENTS.md statistical floor" in w for w in warns_only)
    assert any("OOD Ripple" in w for w in warns_only)

    # 4) dry-run exits cleanly without writing output
    gmm.main(
        ["--candidates", f"a={bdir}", "--only-pairs", "2v2:chronos", "--seed-pairs", "8", "--json-out", str(out_json), "--dry-run"]
    )
    captured = capsys.readouterr().out
    assert "est_32vcpu_5080=" in captured
    assert not out_json.exists()

    # 5) h2h-gate-ref preflight runs and skips external eval when gate threshold > 1.0
    bref = _make_tiny_bundle(tmp_path, "cand_ref", seed=99)
    out_gate = tmp_path / "gate.json"
    gmm.main(
        [
            "--candidates", f"a={bdir}",
            "--h2h-gate-ref", f"ref={bref}",
            "--h2h-gate-modes", "1",
            "--h2h-gate-seed-pairs", "1",
            "--h2h-gate-min-wr", "1.01",
            "--only-pairs", "1v1:chronos",
            "--seed-pairs", "1",
            "--regulation-seconds", "3.0",
            "--device", "cpu",
            "--workers", "2",
            "--json-out", str(out_gate),
        ]
    )
    gate_data = json.loads(out_gate.read_text(encoding="utf-8"))
    assert gate_data["total_games"] == 0
    assert gate_data["h2h_preflight"]["a"]["passed"] is False


@pytest.mark.skipif(
    not (REPO_ROOT / "third_party_bots/chronos/policy.lt").is_file()
    or not (REPO_ROOT / "third_party_bots/galactus/POLICY.lt").is_file(),
    reason="External Chronos/Galactus weights not installed locally",
)
def test_multimode_batched_15hz_chronos_and_galactus_smoke(tmp_path: Path) -> None:
    """End-to-end smoke of `_run_15hz_batched_matchups` & `eval_multimode_external_gauntlet.main` on CPU."""
    bdir = _make_tiny_bundle(tmp_path, "cand_mm")
    out_json = tmp_path / "mm_report.json"
    gmm.main(
        [
            "--candidates", f"cand={bdir}",
            "--opponents", "chronos", "galactus",
            "--modes", "1", "2",
            "--seed-pairs", "1",
            "--regulation-seconds", "4.0",
            "--device", "cpu",
            "--workers", "2",
            "--json-out", str(out_json),
        ]
    )
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["total_games"] == 8  # 2 modes x 2 opps x 2 games
    assert set(data["by_mode"].keys()) == {"1v1", "2v2"}
    for mk in ("1v1", "2v2"):
        for opp in ("external_chronos", "external_galactus"):
            m = data["by_mode"][mk]["matchups"][f"cand vs {opp}"]
            assert m["games"] == 2
            assert m["ko_for"] + m["op_for"] == m["goals_for"]
            assert m["ko_against"] + m["op_against"] == m["goals_against"]
            assert "behavioral" in m and "cand" in m["behavioral"]


@pytest.mark.skipif(
    not (REPO_ROOT / "third_party_bots/ripple/ripple-v1.1.onnx").is_file(),
    reason="Ripple ONNX weights not installed locally",
)
def test_ripple_batched_inference_server_matches_worker_game(tmp_path: Path) -> None:
    """Verify `_run_ripple_jobs_batched_server` matches single-worker `_worker_game` bit-for-bit."""
    bdir = _make_tiny_bundle(tmp_path, "cand_rip")
    jobs = [
        {
            "repo_root": str(REPO_ROOT),
            "team_size": 2,
            "a_name": "cand",
            "a_kind": "agudo",
            "a_spec": str(bdir),
            "b_name": "external_ripple",
            "b_kind": "ripple",
            "b_spec": "ripple",
            "pair_idx": 0,
            "seed": 20261210,
            "side": side,
            "regulation_seconds": 3.0,
            "kickoff_window_seconds": 10.0,
        }
        for side in (0, 1)
    ]
    ref_rows = [gmm._worker_game(j) for j in jobs]
    srv_rows = gmm._run_ripple_jobs_batched_server(
        jobs,
        workers=2,
        device=torch.device("cpu"),
        entity_cache={},
        t_start=0.0,
        total_jobs_overall=2,
        done_offset=0,
    )
    ref_by_side = {r["side"]: r for r in ref_rows}
    srv_by_side = {r["side"]: r for r in srv_rows}
    for s in (0, 1):
        for k in ("a_goals", "b_goals", "a_ko", "b_ko", "a_op", "b_op", "a_score"):
            assert srv_by_side[s][k] == ref_by_side[s][k]
        assert srv_by_side[s]["behavioral_raw"] == ref_by_side[s]["behavioral_raw"]


@pytest.mark.skipif(
    not (REPO_ROOT / "third_party_bots/chronos/policy.lt").is_file()
    or not (REPO_ROOT / "third_party_bots/galactus/POLICY.lt").is_file(),
    reason="External Chronos/Galactus weights not installed locally",
)
def test_gauntlet_8anchor_batched_1v1_and_wal_snapshot_hygiene(tmp_path: Path) -> None:
    """Verify `_run_1v1_batched_fixtures` (chronos/galactus/h2h) and WAL-checkpointed ledger snapshot."""
    b_new = _make_tiny_bundle(tmp_path, "cand_new", seed=11)
    b_ref = _make_tiny_bundle(tmp_path, "cand_ref", seed=22)

    c_new = Candidate("hash_new", "cand_new", 1000, "r1", "checkpoint", False)
    c_ref = Candidate("hash_ref", "cand_ref", 900, "r1", "checkpoint", False)
    c_chr = Candidate("hash_chr", "external_chronos", 0, "anchor", "external", True)
    c_gal = Candidate("hash_gal", "external_galactus", 0, "anchor", "external", True)

    for opp_c, opp_kind, opp_bp in ((c_chr, "chronos", None), (c_gal, "galactus", None), (c_ref, "h2h", b_ref)):
        fxs = paired_games(c_new, opp_c, tournament_seed=20260905, seed_pairs=1)
        recs = g8._run_1v1_batched_fixtures(
            b_new, fxs, c_new.policy_hash, 3.0, opp_kind=opp_kind, opp_bundle_path=opp_bp, device=torch.device("cpu")
        )
        assert len(recs) == 2
        for r in recs:
            assert r["left_kickoff_goals"] + r["left_open_play_goals"] == r["left_goals"]
            assert r["right_kickoff_goals"] + r["right_open_play_goals"] == r["right_goals"]
            assert r["behavioral_raw"] is not None

    # Verify WAL checkpoint + snapshot creates self-contained SQLite file readable without -wal
    ledger_dir = tmp_path / "ledger"
    snap_dir = tmp_path / "snap"
    with GauntletLedger(ledger_dir, pool_id="test-wal") as ledger:
        ledger.record_tournament(
            tournament_id="t1",
            ordinal=1,
            candidates=[c_new, c_chr],
            spec={"kind": "smoke"},
            games=[{**paired_games(c_new, c_chr, tournament_seed=1, seed_pairs=1)[0], "left_goals": 1, "right_goals": 0, "left_score": 1.0, "duration_seconds": 3.0}],
            ratings={c_new.policy_hash: {"elo": 1200.0}, c_chr.policy_hash: {"elo": 1100.0}},
            anchor_hash=c_chr.policy_hash,
            wall_seconds=1.0,
        )
        manifest = ledger.export_snapshot(snap_dir)
    # After close(), WAL is truncated so copying ledger.sqlite directly has full rows
    conn = sqlite3.connect(snap_dir / manifest["file"])
    assert conn.execute("SELECT COUNT(*) FROM games").fetchone()[0] == 1
    conn.close()
