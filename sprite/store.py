"""SQLite-backed hunt state and encounter log."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

__all__ = ["HuntStore"]

_STARTED_AT_KEY = "started_at"


class HuntStore:
    def __init__(self, path: str):
        self.path = str(path)
        if self.path != ":memory:":
            parent = Path(self.path).expanduser().parent
            if str(parent) and not parent.exists():
                parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            self.path, check_same_thread=False, timeout=30.0
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock, self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS encounters (
                    encounter_id TEXT PRIMARY KEY,
                    seq INTEGER NOT NULL,
                    ts REAL NOT NULL,
                    alarm INTEGER NOT NULL,
                    score REAL NOT NULL,
                    verdict TEXT,
                    recorded_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS state (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )

        # Capture the hunt start time once, when the store is first created.
        # Reopening a file-backed store keeps the persisted float unchanged;
        # the value never derives from (replayed) encounter timestamps.
        with self._lock:
            existing = self.get_state(_STARTED_AT_KEY)
            if not (
                isinstance(existing, (int, float))
                and not isinstance(existing, bool)
            ):
                self.set_state(_STARTED_AT_KEY, float(time.time()))

    def record_encounter(
        self,
        encounter_id: str,
        seq: int,
        ts: float,
        alarm: bool,
        score: float,
    ) -> None:
        """Insert an encounter. Repeats are ignored for idempotency."""
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT OR IGNORE INTO encounters
                    (encounter_id, seq, ts, alarm, score, verdict, recorded_at)
                VALUES (?, ?, ?, ?, ?, NULL, ?)
                """,
                (
                    str(encounter_id),
                    int(seq),
                    float(ts),
                    1 if alarm else 0,
                    float(score),
                    time.time(),
                ),
            )

    def seen(self, encounter_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT encounter_id, seq, ts, alarm, score, verdict "
                "FROM encounters WHERE encounter_id = ?",
                (str(encounter_id),),
            ).fetchone()
        if row is None:
            return None
        result = dict(row)
        result["alarm"] = bool(result["alarm"])
        return result

    def set_verdict(self, encounter_id: str, verdict: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE encounters SET verdict = ? WHERE encounter_id = ?",
                (str(verdict), str(encounter_id)),
            )

    def count(self) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS n FROM encounters"
            ).fetchone()
        return int(row["n"])

    def alarms(self) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS n FROM encounters WHERE alarm != 0"
            ).fetchone()
        return int(row["n"])

    def started_at(self) -> float:
        """Return the hunt start time captured by :meth:`__init__`.

        The value is written to the ``state`` kv table when the store is first
        created, so reopening a file-backed store returns the exact same float.
        The fallback only protects against external mutation of the kv table;
        encounter timestamps are replay data and never influence it.
        """
        with self._lock:
            value = self.get_state(_STARTED_AT_KEY)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return float(value)

            started = float(time.time())
            self.set_state(_STARTED_AT_KEY, started)
            return started

    def get_state(self, key: str, default=None):
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM state WHERE key = ?", (str(key),)
            ).fetchone()
        if row is None:
            return default
        raw = row["value"]
        try:
            return json.loads(raw)
        except (TypeError, ValueError):
            return raw

    def set_state(self, key: str, value) -> None:
        try:
            encoded = json.dumps(value)
        except (TypeError, ValueError):
            encoded = json.dumps(str(value))
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO state (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (str(key), encoded),
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> "HuntStore":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
