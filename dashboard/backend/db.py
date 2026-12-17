"""SQLite WAL storage layer for Agudo Telemetry Dashboard v2."""
from __future__ import annotations

import os
import queue
import sqlite3
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS app_settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    experiment_group TEXT NOT NULL DEFAULT '',
    tags_json TEXT NOT NULL DEFAULT '[]',
    is_scratch INTEGER NOT NULL DEFAULT 0,
    archived INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'running',
    started_at TEXT NOT NULL,
    last_heartbeat_at TEXT NOT NULL,
    finished_at TEXT,
    total_timesteps REAL,
    max_wall_seconds REAL,
    git_sha TEXT NOT NULL DEFAULT '',
    gpu_name TEXT NOT NULL DEFAULT '',
    parent_policy_hash TEXT,
    parent_run_id TEXT,
    parent_relation TEXT NOT NULL DEFAULT '',
    config_json TEXT NOT NULL DEFAULT '{}',
    last_notified_status TEXT,
    finish_reason TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS checkpoints (
    policy_hash TEXT PRIMARY KEY,
    run_id TEXT REFERENCES runs(run_id) ON DELETE SET NULL,
    step INTEGER NOT NULL DEFAULT 0,
    iteration INTEGER NOT NULL DEFAULT 0,
    name TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'checkpoint',
    parent_policy_hash TEXT,
    obs_schema TEXT NOT NULL DEFAULT '',
    action_schema TEXT NOT NULL DEFAULT '',
    bundle_uri TEXT NOT NULL DEFAULT '',
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS metric_points (
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    iteration INTEGER NOT NULL,
    timesteps REAL NOT NULL DEFAULT 0,
    wall_s REAL NOT NULL DEFAULT 0,
    recorded_at TEXT NOT NULL,
    overall_sps REAL,
    ev_sparse REAL,
    zoo_winrate REAL,
    approx_kl REAL,
    entropy REAL,
    goals_per_min REAL,
    is_exit_phase INTEGER NOT NULL DEFAULT 0,
    metrics_json TEXT NOT NULL,
    PRIMARY KEY (run_id, iteration)
);

CREATE INDEX IF NOT EXISTS idx_metric_points_run_wall
    ON metric_points(run_id, wall_s);

CREATE TABLE IF NOT EXISTS zoo_snapshots (
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    iteration INTEGER NOT NULL,
    entry_id TEXT NOT NULL,
    step INTEGER NOT NULL DEFAULT 0,
    wall_s REAL NOT NULL DEFAULT 0,
    recorded_at TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'historical',
    opponent_policy_hash TEXT,
    games INTEGER NOT NULL DEFAULT 0,
    wins INTEGER NOT NULL DEFAULT 0,
    losses INTEGER NOT NULL DEFAULT 0,
    draws INTEGER NOT NULL DEFAULT 0,
    goals_for INTEGER NOT NULL DEFAULT 0,
    goals_against INTEGER NOT NULL DEFAULT 0,
    ema_winrate REAL,
    pfsp_weight REAL NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'untested',
    PRIMARY KEY (run_id, iteration, entry_id)
);

CREATE INDEX IF NOT EXISTS idx_zoo_snapshots_run_entry
    ON zoo_snapshots(run_id, entry_id, iteration);

CREATE TABLE IF NOT EXISTS eval_matches (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dedup_key TEXT UNIQUE,
    policy_a_hash TEXT NOT NULL REFERENCES checkpoints(policy_hash),
    policy_b_hash TEXT NOT NULL REFERENCES checkpoints(policy_hash),
    mode TEXT NOT NULL DEFAULT '1v1',
    ruleset TEXT NOT NULL DEFAULT 'regulation_300s',
    suite_id TEXT NOT NULL DEFAULT '',
    eval_kind TEXT NOT NULL DEFAULT 'gauntlet',
    games INTEGER NOT NULL,
    a_points REAL NOT NULL,
    b_points REAL NOT NULL,
    a_goals INTEGER NOT NULL DEFAULT 0,
    b_goals INTEGER NOT NULL DEFAULT 0,
    a_ko_goals INTEGER,
    a_open_goals INTEGER,
    b_ko_goals INTEGER,
    b_open_goals INTEGER,
    wall_seconds REAL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_eval_matches_mode
    ON eval_matches(mode, eval_kind, suite_id);
CREATE INDEX IF NOT EXISTS idx_eval_matches_a
    ON eval_matches(policy_a_hash);
CREATE INDEX IF NOT EXISTS idx_eval_matches_b
    ON eval_matches(policy_b_hash);

CREATE TABLE IF NOT EXISTS diag_probes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dedup_key TEXT UNIQUE,
    policy_hash TEXT NOT NULL REFERENCES checkpoints(policy_hash),
    run_id TEXT,
    mode TEXT NOT NULL DEFAULT '1v1',
    deterministic INTEGER,
    opponent TEXT NOT NULL,
    seconds REAL,
    goals_for INTEGER,
    goals_against INTEGER,
    mean_speed REAL,
    sup_pct REAL,
    bst_pct REAL,
    jump_pct REAL,
    hb_pct REAL,
    air_pct REAL,
    high_air_pct REAL,
    wall_or_high_pct REAL,
    has_flipped_pct REAL,
    aerial_touches_z250 INTEGER,
    approx_touches INTEGER,
    mean_touch_dv REAL,
    action_exact8_pct REAL,
    action_axis_pct REAL,
    action_l1_sim_pct REAL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_diag_probes_policy
    ON diag_probes(policy_hash, mode);

CREATE TABLE IF NOT EXISTS alert_rules (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    enabled INTEGER NOT NULL DEFAULT 1,
    scope_type TEXT NOT NULL DEFAULT 'all',
    scope_value TEXT NOT NULL DEFAULT '',
    metric_key TEXT NOT NULL,
    condition_type TEXT NOT NULL,
    threshold REAL NOT NULL,
    window_seconds REAL NOT NULL DEFAULT 300.0,
    min_elapsed_seconds REAL NOT NULL DEFAULT 60.0,
    min_steps REAL NOT NULL DEFAULT 0.0,
    consecutive_hits INTEGER NOT NULL DEFAULT 1,
    cooldown_seconds REAL NOT NULL DEFAULT 300.0,
    webhook_url TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS alert_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    rule_id INTEGER NOT NULL REFERENCES alert_rules(id) ON DELETE CASCADE,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    metric_key TEXT NOT NULL,
    triggered_at TEXT NOT NULL,
    iteration INTEGER NOT NULL,
    timesteps REAL NOT NULL,
    wall_s REAL NOT NULL,
    observed_value REAL NOT NULL,
    baseline_value REAL,
    message TEXT NOT NULL,
    acknowledged INTEGER NOT NULL DEFAULT 0,
    webhook_status TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_alert_events_run
    ON alert_events(run_id, triggered_at DESC);
CREATE INDEX IF NOT EXISTS idx_alert_events_ack
    ON alert_events(acknowledged, triggered_at DESC);

CREATE TABLE IF NOT EXISTS device_keys (
    device_id TEXT PRIMARY KEY,
    device_name TEXT NOT NULL,
    key_prefix TEXT NOT NULL,
    key_hash TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL,
    last_used_at TEXT,
    revoked_at TEXT
);

CREATE TABLE IF NOT EXISTS board_messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    topic TEXT NOT NULL,
    seq INTEGER NOT NULL,
    device_id TEXT NOT NULL,
    device_name TEXT NOT NULL,
    message TEXT NOT NULL,
    reply_to_id INTEGER,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    UNIQUE(topic, seq)
);

CREATE INDEX IF NOT EXISTS idx_board_messages_topic_seq
    ON board_messages(topic, seq DESC);
CREATE INDEX IF NOT EXISTS idx_board_messages_created
    ON board_messages(created_at DESC);
"""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class TelemetryDB:
    """Thread-safe SQLite WAL store for Agudo telemetry with bounded connection pooling."""

    def __init__(
        self,
        db_path: Path,
        *,
        max_read_conns: int = 2,
        cache_kb: int = 16000,
        counts_ttl_s: float = 600.0,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._write_lock = threading.RLock()
        self._closed = False
        self._cache_kb = max(2000, int(cache_kb))
        self._read_pool: queue.LifoQueue[sqlite3.Connection] = queue.LifoQueue(
            maxsize=max(1, int(max_read_conns))
        )
        self._write_conn: sqlite3.Connection | None = None
        self._counts_ttl_s = max(0.0, float(counts_ttl_s))
        self._counts_cache: tuple[float, dict[str, int]] | None = None
        self._counts_refreshing = False
        self._counts_lock = threading.Lock()
        self._init_schema()

    def _connect(self, *, read_only: bool = False) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=15.0,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        # Safe durability + bounded-RAM PRAGMAs (zero data-loss risk, zero mmap OOM risk on 1 GB RAM)
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA synchronous = NORMAL")
        conn.execute("PRAGMA busy_timeout = 10000")
        conn.execute(f"PRAGMA cache_size = -{self._cache_kb}")
        conn.execute("PRAGMA mmap_size = 0")
        conn.execute("PRAGMA temp_store = MEMORY")
        conn.execute("PRAGMA wal_autocheckpoint = 1000")
        if read_only:
            conn.execute("PRAGMA query_only = ON")
        return conn

    def close(self) -> None:
        """Optimize planner stats and cleanly close all pooled SQLite connections."""
        if self._closed:
            return
        self._closed = True
        with self._write_lock:
            if self._write_conn is not None:
                try:
                    self._write_conn.execute("PRAGMA optimize")
                except sqlite3.Error:
                    pass
                try:
                    self._write_conn.close()
                except sqlite3.Error:
                    pass
                self._write_conn = None
        while True:
            try:
                rconn = self._read_pool.get_nowait()
            except queue.Empty:
                break
            try:
                rconn.close()
            except sqlite3.Error:
                pass

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _init_schema(self) -> None:
        with self.write_conn() as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.executescript(SCHEMA_SQL)
            # Idempotent additive migrations for existing SQLite volumes
            diag_cols = {
                str(r["name"]) for r in conn.execute("PRAGMA table_info(diag_probes)").fetchall()
            }
            for col in ("action_exact8_pct", "action_axis_pct", "action_l1_sim_pct"):
                if col not in diag_cols:
                    conn.execute(f"ALTER TABLE diag_probes ADD COLUMN {col} REAL")
            mp_cols = {
                str(r["name"]) for r in conn.execute("PRAGMA table_info(metric_points)").fetchall()
            }
            if "is_exit_phase" not in mp_cols:
                conn.execute(
                    "ALTER TABLE metric_points ADD COLUMN is_exit_phase INTEGER NOT NULL DEFAULT 0"
                )
                conn.execute(
                    """
                    UPDATE metric_points
                    SET is_exit_phase = 1
                    WHERE metrics_json LIKE '%"exit/round"%'
                       OR metrics_json LIKE '%"event":"exit_phase"%'
                    """
                )
            cp_cols = {
                str(r["name"]) for r in conn.execute("PRAGMA table_info(checkpoints)").fetchall()
            }
            if "metadata_json" not in cp_cols:
                conn.execute(
                    "ALTER TABLE checkpoints ADD COLUMN metadata_json TEXT NOT NULL DEFAULT '{}'"
                )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_metric_points_run_exit
                    ON metric_points(run_id, is_exit_phase, iteration)
                """
            )
            run_cols = {
                str(r["name"]) for r in conn.execute("PRAGMA table_info(runs)").fetchall()
            }
            if "last_notified_status" not in run_cols:
                conn.execute("ALTER TABLE runs ADD COLUMN last_notified_status TEXT")
                # Baseline existing runs cleanly so upgrading never floods historical transition alerts
                now_ts = datetime.now(timezone.utc).timestamp()
                stale_s = float(os.environ.get("AGUDO_STALE_SECONDS", "300") or "300")
                for rr in conn.execute(
                    "SELECT run_id, status, last_heartbeat_at FROM runs"
                ).fetchall():
                    raw_st = str(rr["status"] or "running")
                    eff = raw_st
                    if raw_st == "running":
                        try:
                            hb_ts = datetime.fromisoformat(
                                str(rr["last_heartbeat_at"] or "").replace("Z", "+00:00")
                            ).timestamp()
                            if hb_ts > 0 and (now_ts - hb_ts) > stale_s:
                                eff = "stale"
                        except ValueError:
                            pass
                    conn.execute(
                        "UPDATE runs SET last_notified_status = ? WHERE run_id = ?",
                        (eff, rr["run_id"]),
                    )
            if "finish_reason" not in run_cols:
                conn.execute("ALTER TABLE runs ADD COLUMN finish_reason TEXT NOT NULL DEFAULT ''")
            # Additive covering indexes for hot read-leaning queries
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_metric_points_run_ts
                    ON metric_points(run_id, timesteps, wall_s)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_checkpoints_run_step
                    ON checkpoints(run_id, step DESC, created_at DESC)
                """
            )
            # Populate sqlite_stat1 once if missing so the query planner selects optimal covering indexes
            has_stat1 = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'sqlite_stat1'"
            ).fetchone()
            if not has_stat1:
                conn.execute("ANALYZE")
            conn.execute("PRAGMA optimize")

    @contextmanager
    def read_conn(self) -> Iterator[sqlite3.Connection]:
        if self._closed:
            conn = self._connect(read_only=True)
            try:
                yield conn
            finally:
                conn.close()
            return
        try:
            conn = self._read_pool.get_nowait()
        except queue.Empty:
            conn = self._connect(read_only=True)
        broken = False
        try:
            yield conn
        except Exception:
            broken = True
            raise
        finally:
            if broken or self._closed:
                try:
                    conn.close()
                except sqlite3.Error:
                    pass
            else:
                try:
                    self._read_pool.put_nowait(conn)
                except queue.Full:
                    try:
                        conn.close()
                    except sqlite3.Error:
                        pass

    @contextmanager
    def write_conn(self) -> Iterator[sqlite3.Connection]:
        with self._write_lock:
            if self._closed:
                conn = self._connect(read_only=False)
                try:
                    yield conn
                    conn.commit()
                except Exception:
                    conn.rollback()
                    raise
                finally:
                    conn.close()
                return
            if self._write_conn is None:
                self._write_conn = self._connect(read_only=False)
            conn = self._write_conn
            try:
                yield conn
                conn.commit()
            except Exception:
                try:
                    conn.rollback()
                except sqlite3.Error:
                    try:
                        conn.close()
                    except sqlite3.Error:
                        pass
                    self._write_conn = None
                raise

    def mtime_token(self) -> str:
        """Fast stat()-based fingerprint of DB + WAL files to catch out-of-band SQLite writes."""
        parts: list[str] = []
        for p in (self.db_path, Path(f"{self.db_path}-wal")):
            try:
                st = os.stat(p)
                parts.append(f"{st.st_mtime_ns:x}:{st.st_size:x}")
            except OSError:
                parts.append("0")
        return "-".join(parts)

    def get_setting(self, key: str, default: str = "") -> str:
        with self.read_conn() as conn:
            row = conn.execute(
                "SELECT value FROM app_settings WHERE key = ?", (key,)
            ).fetchone()
            return str(row["value"]) if row else default

    def set_setting(self, key: str, value: str) -> None:
        with self.write_conn() as conn:
            conn.execute(
                """
                INSERT INTO app_settings (key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (key, value),
            )

    def create_online_backup(self) -> Path:
        """Create a consistent SQLite snapshot in a temp file and return its path."""
        fd, tmp_name = tempfile.mkstemp(prefix="agudo_backup_", suffix=".sqlite")
        os.close(fd)
        dst = Path(tmp_name)
        with self._write_lock:
            src_conn = self._connect()
            dst_conn = sqlite3.connect(str(dst))
            try:
                src_conn.backup(dst_conn)
                dst_conn.commit()
            finally:
                dst_conn.close()
                src_conn.close()
        return dst

    def _compute_table_counts_sync(self) -> dict[str, int]:
        tables = (
            "runs",
            "checkpoints",
            "metric_points",
            "zoo_snapshots",
            "eval_matches",
            "diag_probes",
            "alert_rules",
            "alert_events",
            "device_keys",
            "board_messages",
        )
        out: dict[str, int] = {}
        with self.read_conn() as conn:
            for t in tables:
                row = conn.execute(f"SELECT COUNT(*) AS c FROM {t}").fetchone()
                out[t] = int(row["c"]) if row else 0
        if self._counts_ttl_s > 0.0:
            with self._counts_lock:
                self._counts_cache = (time.monotonic(), dict(out))
        return out

    def warm_counts_async(self) -> None:
        """Kick off a single non-blocking background refresh of table_counts()."""
        if self._closed:
            return
        with self._counts_lock:
            if self._counts_refreshing:
                return
            self._counts_refreshing = True

        def _worker() -> None:
            try:
                if not self._closed:
                    self._compute_table_counts_sync()
            except Exception:
                pass
            finally:
                with self._counts_lock:
                    self._counts_refreshing = False

        threading.Thread(target=_worker, daemon=True, name="agudo-counts-refresh").start()

    def table_counts(self, *, force_refresh: bool = False) -> dict[str, int]:
        """Return table counts using stale-while-revalidate so HTTP routes never stall on huge COUNT(*)."""
        now = time.monotonic()
        if not force_refresh and self._counts_ttl_s > 0.0:
            cached_vals: dict[str, int] | None = None
            is_stale = False
            with self._counts_lock:
                if self._counts_cache is not None:
                    cached_at, vals = self._counts_cache
                    cached_vals = dict(vals)
                    is_stale = (now - cached_at) >= self._counts_ttl_s
            if cached_vals is not None and cached_vals.get("metric_points", 0) >= 5000:
                if is_stale:
                    self.warm_counts_async()
                return cached_vals
        return self._compute_table_counts_sync()
