"""Single-writer SQLite Gauntlet ledger with crash-safe online backup snapshots.

Salvaged from agudo/evaluator/repository.py & snapshots.py.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from rl.eval.domain import Candidate, EvaluationError

SCHEMA_VERSION = 1


def _encode(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class GauntletLedger:
    def __init__(self, root: str | Path, pool_id: str = "p1-gauntlet-1v1") -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "ledger.sqlite"
        exists = self.db_path.is_file()

        self.db = sqlite3.connect(self.db_path, timeout=30.0)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA busy_timeout=30000")
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("PRAGMA journal_mode=WAL")

        if not exists:
            self.db.executescript(
                """
                CREATE TABLE metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE candidates (
                    policy_hash TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    step INTEGER NOT NULL,
                    source_run_id TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    anchor INTEGER NOT NULL CHECK(anchor IN (0, 1))
                );
                CREATE TABLE tournaments (
                    id TEXT PRIMARY KEY,
                    ordinal INTEGER NOT NULL,
                    spec TEXT NOT NULL,
                    wall_seconds REAL NOT NULL
                );
                CREATE TABLE games (
                    tournament_id TEXT NOT NULL REFERENCES tournaments(id),
                    ordinal INTEGER NOT NULL,
                    left_policy_hash TEXT NOT NULL REFERENCES candidates(policy_hash),
                    right_policy_hash TEXT NOT NULL REFERENCES candidates(policy_hash),
                    blue_policy_hash TEXT NOT NULL,
                    orange_policy_hash TEXT NOT NULL,
                    seed INTEGER NOT NULL,
                    side INTEGER NOT NULL,
                    left_goals INTEGER NOT NULL,
                    right_goals INTEGER NOT NULL,
                    left_score REAL NOT NULL,
                    duration_seconds REAL NOT NULL,
                    PRIMARY KEY (tournament_id, ordinal)
                );
                CREATE TABLE ratings (
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                    tournament_id TEXT NOT NULL REFERENCES tournaments(id),
                    anchor_hash TEXT NOT NULL,
                    body TEXT NOT NULL
                );
                """
            )
            self.db.executemany(
                "INSERT INTO metadata VALUES (?, ?)",
                [
                    ("schema_version", str(SCHEMA_VERSION)),
                    ("ledger_id", str(uuid.uuid4())),
                    ("pool_id", pool_id),
                ],
            )
            self.db.commit()

    def checkpoint_wal(self) -> None:
        """Flush WAL frames into main ledger.sqlite so R2/file copies capture all committed tournaments."""
        try:
            self.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        except sqlite3.Error:
            pass

    def close(self) -> None:
        self.checkpoint_wal()
        self.db.close()

    def __enter__(self) -> "GauntletLedger":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def next_tournament_ordinal(self) -> int:
        row = self.db.execute("SELECT COALESCE(MAX(ordinal), 0) AS m FROM tournaments").fetchone()
        return int(row["m"]) + 1

    def upsert_candidate(self, candidate: Candidate) -> None:
        self.db.execute(
            """
            INSERT INTO candidates (policy_hash, name, step, source_run_id, kind, anchor)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(policy_hash) DO UPDATE SET
                name = excluded.name,
                step = excluded.step,
                source_run_id = excluded.source_run_id,
                kind = excluded.kind,
                anchor = excluded.anchor
            """,
            (
                candidate.policy_hash,
                candidate.name,
                candidate.step,
                candidate.source_run_id,
                candidate.kind,
                1 if candidate.anchor else 0,
            ),
        )

    def record_tournament(
        self,
        *,
        tournament_id: str,
        ordinal: int,
        candidates: Sequence[Candidate],
        spec: Mapping[str, Any],
        games: Sequence[Mapping[str, Any]],
        ratings: Mapping[str, Mapping[str, float]],
        anchor_hash: str,
        wall_seconds: float,
    ) -> None:
        with self.db:
            for c in candidates:
                self.upsert_candidate(c)
            self.db.execute(
                "INSERT INTO tournaments (id, ordinal, spec, wall_seconds) VALUES (?, ?, ?, ?)",
                (tournament_id, int(ordinal), _encode(spec), float(wall_seconds)),
            )
            self.db.executemany(
                """
                INSERT INTO games (
                    tournament_id, ordinal, left_policy_hash, right_policy_hash,
                    blue_policy_hash, orange_policy_hash, seed, side,
                    left_goals, right_goals, left_score, duration_seconds
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        tournament_id,
                        idx,
                        str(g["left_policy_hash"]),
                        str(g["right_policy_hash"]),
                        str(g["blue_policy_hash"]),
                        str(g["orange_policy_hash"]),
                        int(g["seed"]),
                        int(g["side"]),
                        int(g["left_goals"]),
                        int(g["right_goals"]),
                        float(g["left_score"]),
                        float(g["duration_seconds"]),
                    )
                    for idx, g in enumerate(games)
                ],
            )
            self.db.execute(
                "INSERT INTO ratings (tournament_id, anchor_hash, body) VALUES (?, ?, ?)",
                (tournament_id, anchor_hash, _encode(ratings)),
            )

    def all_candidates(self) -> list[Candidate]:
        rows = self.db.execute("SELECT * FROM candidates ORDER BY policy_hash").fetchall()
        return [
            Candidate(
                policy_hash=r["policy_hash"],
                name=r["name"],
                step=int(r["step"]),
                source_run_id=r["source_run_id"],
                kind=r["kind"],
                anchor=bool(r["anchor"]),
            )
            for r in rows
        ]

    def all_games(self) -> list[dict[str, Any]]:
        rows = self.db.execute("SELECT * FROM games ORDER BY tournament_id, ordinal").fetchall()
        return [dict(r) for r in rows]

    def opponent_winrates(self, candidate_hash: str) -> dict[str, float]:
        """Return per-opponent average score in [0, 1] for `candidate_hash`."""
        totals: dict[str, list[float]] = {}
        rows = self.db.execute(
            """
            SELECT left_policy_hash, right_policy_hash, left_score
            FROM games
            WHERE left_policy_hash = ? OR right_policy_hash = ?
            """,
            (candidate_hash, candidate_hash),
        ).fetchall()
        for r in rows:
            if r["left_policy_hash"] == candidate_hash:
                opp = r["right_policy_hash"]
                score = float(r["left_score"])
            else:
                opp = r["left_policy_hash"]
                score = 1.0 - float(r["left_score"])
            totals.setdefault(opp, []).append(score)
        return {opp: sum(vals) / len(vals) for opp, vals in totals.items()}

    def export_snapshot(self, dst_dir: str | Path) -> dict[str, str]:
        """Crash-safe online SQLite backup snapshot with SHA-256 manifest."""
        out_dir = Path(dst_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        dst_db = out_dir / "ledger.sqlite"
        fd, tmp_name = tempfile.mkstemp(prefix=".snap-", suffix=".sqlite", dir=str(out_dir))
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            backup_conn = sqlite3.connect(tmp_path)
            try:
                self.db.backup(backup_conn)
                backup_conn.commit()
            finally:
                backup_conn.close()
            os.replace(tmp_path, dst_db)
            digest = _sha256_file(dst_db)
            manifest = {"file": dst_db.name, "sha256": digest, "schema_version": str(SCHEMA_VERSION)}
            (out_dir / "snapshot_manifest.json").write_text(
                json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            return manifest
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise EvaluationError("failed to export crash-safe ledger snapshot")
