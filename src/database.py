"""SQLite database layer for PPE violation logging and compliance analytics."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
import sqlite3
from typing import Any, Iterator


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS violations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    date TEXT NOT NULL,
    time TEXT NOT NULL,
    violation_type TEXT NOT NULL,
    confidence REAL NOT NULL,
    camera_id TEXT NOT NULL DEFAULT 'CAM-01',
    zone TEXT NOT NULL DEFAULT 'Main Workshop',
    worker_id TEXT NOT NULL DEFAULT 'Worker-Unknown',
    evidence_image TEXT,
    source_name TEXT,
    status TEXT NOT NULL DEFAULT 'Unreviewed',
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);

CREATE INDEX IF NOT EXISTS idx_violations_date ON violations(date);
CREATE INDEX IF NOT EXISTS idx_violations_type ON violations(violation_type);
CREATE INDEX IF NOT EXISTS idx_violations_camera ON violations(camera_id);

CREATE TABLE IF NOT EXISTS detection_sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_name TEXT NOT NULL,
    source_type TEXT NOT NULL,
    camera_id TEXT NOT NULL DEFAULT 'CAM-01',
    total_frames INTEGER NOT NULL DEFAULT 0,
    total_workers_detected INTEGER NOT NULL DEFAULT 0,
    compliant_detections INTEGER NOT NULL DEFAULT 0,
    violation_events INTEGER NOT NULL DEFAULT 0,
    avg_fps REAL NOT NULL DEFAULT 0.0,
    output_path TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);
"""


class Database:
    """Thread-safe SQLite wrapper for PPE monitoring records."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)

    def log_violation(
        self,
        violation_type: str,
        confidence: float,
        camera_id: str = "CAM-01",
        zone: str = "Main Workshop",
        worker_id: str = "Worker-1",
        evidence_image: str | None = None,
        source_name: str | None = None,
        timestamp: datetime | None = None,
    ) -> int:
        """Insert a confirmed PPE violation record and return its row ID."""
        dt = timestamp or datetime.now()
        iso_ts = dt.strftime("%Y-%m-%d %H:%M:%S")
        date_str = dt.strftime("%Y-%m-%d")
        time_str = dt.strftime("%H:%M:%S")

        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO violations (
                    timestamp, date, time, violation_type, confidence,
                    camera_id, zone, worker_id, evidence_image, source_name
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    iso_ts,
                    date_str,
                    time_str,
                    violation_type,
                    round(float(confidence), 4),
                    camera_id,
                    zone,
                    worker_id,
                    evidence_image,
                    source_name,
                ),
            )
            return int(cur.lastrowid)

    def log_session(
        self,
        source_name: str,
        source_type: str,
        camera_id: str,
        total_frames: int,
        total_workers_detected: int,
        compliant_detections: int,
        violation_events: int,
        avg_fps: float,
        output_path: str | None = None,
    ) -> int:
        """Record a completed video/image processing session."""
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO detection_sessions (
                    source_name, source_type, camera_id, total_frames,
                    total_workers_detected, compliant_detections,
                    violation_events, avg_fps, output_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    source_name,
                    source_type,
                    camera_id,
                    int(total_frames),
                    int(total_workers_detected),
                    int(compliant_detections),
                    int(violation_events),
                    round(float(avg_fps), 2),
                    output_path,
                ),
            )
            return int(cur.lastrowid)

    def get_violations(
        self,
        limit: int = 100,
        offset: int = 0,
        violation_type: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        camera_id: str | None = None,
        status: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query violation records with optional filters."""
        clauses: list[str] = []
        params: list[Any] = []

        if violation_type:
            clauses.append("violation_type = ?")
            params.append(violation_type)
        if date_from:
            clauses.append("date >= ?")
            params.append(date_from)
        if date_to:
            clauses.append("date <= ?")
            params.append(date_to)
        if camera_id:
            clauses.append("camera_id = ?")
            params.append(camera_id)
        if status:
            clauses.append("status = ?")
            params.append(status)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT id, timestamp, date, time, violation_type, confidence,
                   camera_id, zone, worker_id, evidence_image, source_name, status
            FROM violations
            {where_sql}
            ORDER BY id DESC
            LIMIT ? OFFSET ?
        """
        params.extend([limit, offset])

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]

    def update_violation_status(self, violation_id: int, status: str) -> bool:
        """Update review status (e.g. Unreviewed, Reviewed, Resolved)."""
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE violations SET status = ? WHERE id = ?",
                (status, violation_id),
            )
            return cur.rowcount > 0

    def delete_violation(self, violation_id: int) -> bool:
        """Delete a violation record by ID."""
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM violations WHERE id = ?", (violation_id,))
            return cur.rowcount > 0

    def get_sessions(self, limit: int = 20) -> list[dict[str, Any]]:
        """Fetch recent detection sessions."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, source_name, source_type, camera_id, total_frames,
                       total_workers_detected, compliant_detections,
                       violation_events, avg_fps, output_path, created_at
                FROM detection_sessions
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_summary_stats(self) -> dict[str, Any]:
        """Compute aggregate KPIs, PPE-wise breakdown, and daily trends."""
        with self._connect() as conn:
            total_violations = conn.execute(
                "SELECT COUNT(*) FROM violations"
            ).fetchone()[0]

            session_agg = conn.execute(
                """
                SELECT
                    COALESCE(SUM(total_workers_detected), 0) AS total_workers,
                    COALESCE(SUM(compliant_detections), 0) AS compliant_workers
                FROM detection_sessions
                """
            ).fetchone()

            total_workers = int(session_agg["total_workers"])
            compliant_workers = int(session_agg["compliant_workers"])
            if total_workers > 0:
                compliance_rate = round((compliant_workers / total_workers) * 100.0, 1)
            else:
                compliance_rate = 100.0 if total_violations == 0 else 0.0

            by_type_rows = conn.execute(
                """
                SELECT violation_type, COUNT(*) AS count
                FROM violations
                GROUP BY violation_type
                ORDER BY count DESC
                """
            ).fetchall()
            by_type = {r["violation_type"]: int(r["count"]) for r in by_type_rows}

            daily_rows = conn.execute(
                """
                SELECT date, COUNT(*) AS count
                FROM violations
                GROUP BY date
                ORDER BY date DESC
                LIMIT 30
                """
            ).fetchall()
            daily_trend = [
                {"date": r["date"], "count": int(r["count"])}
                for r in reversed(daily_rows)
            ]

            monthly_rows = conn.execute(
                """
                SELECT substr(date, 1, 7) AS month, COUNT(*) AS count
                FROM violations
                GROUP BY month
                ORDER BY month DESC
                LIMIT 12
                """
            ).fetchall()
            monthly_trend = [
                {"month": r["month"], "count": int(r["count"])}
                for r in reversed(monthly_rows)
            ]

            recent_rows = conn.execute(
                """
                SELECT id, timestamp, date, time, violation_type, confidence,
                       camera_id, zone, worker_id, evidence_image, status
                FROM violations
                ORDER BY id DESC
                LIMIT 5
                """
            ).fetchall()

            return {
                "total_violations": int(total_violations),
                "total_workers_detected": total_workers,
                "compliant_detections": compliant_workers,
                "compliance_rate": compliance_rate,
                "by_type": by_type,
                "daily_trend": daily_trend,
                "monthly_trend": monthly_trend,
                "recent_violations": [dict(r) for r in recent_rows],
            }
