"""Periodic in-training Gauntlet + H2H telemetry evaluation hook.

Runs `scripts/eval_gauntlet_8anchor.py` as an isolated, strictly read-only subprocess
between training iterations (e.g. every 500M steps) so:
  - Held-out `Ripple` trajectories NEVER touch the training replay buffer, Zoo, or learner.
  - Cumulative `--display-step` aligns with lineage steps on the telemetry dashboard.
  - `eval/1v1_bt_elo`, `eval/1v1_h2h_wr`, and per-anchor winrates are logged to
    `metrics.jsonl` + telemetry so regression/early-stop alert rules fire immediately.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def resolve_periodic_eval_device(device_spec: str, *, runner_is_cuda: bool) -> str:
    spec = str(device_spec or "auto").strip().lower()
    if spec == "auto":
        return "cuda" if runner_is_cuda else "cpu"
    if spec in ("cuda", "cpu"):
        return spec
    raise ValueError(f"Unsupported periodic_eval_device={device_spec!r}; expected 'auto', 'cuda', or 'cpu'")


def build_periodic_eval_command(
    *,
    repo_root: Path,
    bundle_dir: Path,
    report_out: Path,
    ledger_dir: str | Path,
    display_step: int,
    h2h_bundle: str | Path | None = None,
    seed_pairs: int = 8,
    h2h_pairs: int = 15,
    regulation_seconds: float = 180.0,
    workers: int = 16,
    device: str = "cuda",
    snapshot_out: str | Path | None = None,
    push_telemetry: bool = True,
    python_exe: str | None = None,
) -> list[str]:
    """Build the exact isolated `eval_gauntlet_8anchor.py` subprocess command."""
    exe = python_exe or sys.executable
    script = Path(repo_root) / "scripts" / "eval_gauntlet_8anchor.py"
    cmd: list[str] = [
        exe,
        "-u",
        str(script),
        "--bundle",
        str(bundle_dir),
        "--ledger-dir",
        str(ledger_dir),
        "--report-out",
        str(report_out),
        "--display-step",
        str(int(display_step)),
        "--seed-pairs",
        str(int(seed_pairs)),
        "--regulation-seconds",
        str(float(regulation_seconds)),
        "--workers",
        str(int(workers)),
        "--device",
        str(device),
    ]
    if h2h_bundle and int(h2h_pairs) > 0:
        cmd.extend(["--h2h-bundle", str(h2h_bundle), "--h2h-pairs", str(int(h2h_pairs))])
    if snapshot_out:
        cmd.extend(["--snapshot-out", str(snapshot_out)])
    if push_telemetry:
        cmd.append("--push-telemetry")
    return cmd


def parse_periodic_eval_report(report_path: str | Path) -> dict[str, float]:
    """Parse `eval_gauntlet_8anchor.py` JSON output into flat `eval/*` telemetry metrics."""
    raw: dict[str, Any] = json.loads(Path(report_path).read_text(encoding="utf-8"))
    out: dict[str, float] = {}

    cand = raw.get("candidate") or {}
    cand_name = str(cand.get("name", ""))
    cand_hash = str(cand.get("policy_hash", ""))
    if "cumulative_step" in cand and cand["cumulative_step"] is not None:
        out["eval/display_step"] = float(cand["cumulative_step"])
    if "wall_seconds" in raw and raw["wall_seconds"] is not None:
        out["eval/wall_s"] = float(raw["wall_seconds"])

    # Match candidate in joint_elo leaderboard (prefer policy_hash, fallback to name)
    for entry in raw.get("joint_elo") or []:
        if not isinstance(entry, dict):
            continue
        if (cand_hash and entry.get("policy_hash") == cand_hash) or (
            cand_name and entry.get("name") == cand_name
        ):
            out["eval/1v1_bt_elo"] = float(entry["elo"])
            out["eval/1v1_bt_se"] = float(entry["se"])
            break

    # Extract per-anchor & H2H winrates from matchups dict
    anchor_map = {
        "external_ripple": "eval/1v1_ripple_wr",
        "external_chronos": "eval/1v1_chronos_wr",
        "external_galactus": "eval/1v1_galactus_wr",
    }
    matchups = raw.get("matchups") or {}
    if isinstance(matchups, dict):
        for key, rec in matchups.items():
            if not isinstance(rec, dict):
                continue
            opp = key.split(" vs ", 1)[1].strip() if " vs " in key else key.strip()
            wr = rec.get("winrate", rec.get("win_rate"))
            if wr is None:
                continue
            wr_f = float(wr)
            if opp in anchor_map:
                out[anchor_map[opp]] = wr_f
            elif not opp.startswith("external_") and opp != "cheese_atba_shooter":
                # Non-external matchup is the H2H reference checkpoint
                out["eval/1v1_h2h_wr"] = wr_f
                if "se" in rec and rec["se"] is not None:
                    out["eval/1v1_h2h_se"] = float(rec["se"])
    return out


@dataclass
class EarlyStopDecision:
    alert: bool
    should_stop: bool
    reason: str
    streak: int


class PeriodicEvalEarlyStopTracker:
    """Tracks consecutive periodic eval regressions for alert-only or clean early stopping."""

    def __init__(
        self,
        *,
        min_h2h_wr: float = 0.0,
        min_bt_elo: float = 0.0,
        patience: int = 0,
    ) -> None:
        self.min_h2h_wr = float(min_h2h_wr)
        self.min_bt_elo = float(min_bt_elo)
        self.patience = max(0, int(patience))
        self.streak = 0

    def update(self, metrics: dict[str, float]) -> EarlyStopDecision:
        reasons: list[str] = []
        if self.min_h2h_wr > 0.0 and "eval/1v1_h2h_wr" in metrics:
            wr = float(metrics["eval/1v1_h2h_wr"])
            if wr < self.min_h2h_wr:
                reasons.append(f"1v1_h2h_wr={wr:.3f} < min_h2h_wr={self.min_h2h_wr:.3f}")
        if self.min_bt_elo > 0.0 and "eval/1v1_bt_elo" in metrics:
            elo = float(metrics["eval/1v1_bt_elo"])
            if elo < self.min_bt_elo:
                reasons.append(f"1v1_bt_elo={elo:.1f} < min_bt_elo={self.min_bt_elo:.1f}")

        if not reasons:
            self.streak = 0
            return EarlyStopDecision(alert=False, should_stop=False, reason="", streak=0)

        self.streak += 1
        reason_str = "; ".join(reasons) + f" (streak={self.streak})"
        should_stop = self.patience > 0 and self.streak >= self.patience
        return EarlyStopDecision(
            alert=True,
            should_stop=should_stop,
            reason=reason_str,
            streak=self.streak,
        )


def run_periodic_eval_subprocess(
    cmd: list[str],
    *,
    cwd: Path,
    log_path: Path,
    report_path: Path,
    timeout_s: float = 600.0,
) -> tuple[bool, dict[str, float], str]:
    """Execute the isolated periodic Gauntlet subprocess and parse its JSON report."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    try:
        with log_path.open("w", encoding="utf-8") as fh:
            proc = subprocess.run(
                cmd,
                cwd=str(cwd),
                env=env,
                stdout=fh,
                stderr=subprocess.STDOUT,
                timeout=max(30.0, float(timeout_s)),
                check=False,
            )
    except subprocess.TimeoutExpired:
        return False, {"eval/wall_s": time.perf_counter() - t0}, f"timeout after {timeout_s:.0f}s"
    except Exception as exc:
        return False, {"eval/wall_s": time.perf_counter() - t0}, f"spawn error: {exc}"

    if proc.returncode != 0:
        return (
            False,
            {"eval/wall_s": time.perf_counter() - t0},
            f"exit_code={proc.returncode} (see {log_path.name})",
        )
    if not report_path.is_file():
        return (
            False,
            {"eval/wall_s": time.perf_counter() - t0},
            f"missing report {report_path}",
        )
    metrics = parse_periodic_eval_report(report_path)
    metrics.setdefault("eval/wall_s", time.perf_counter() - t0)
    return True, metrics, ""
