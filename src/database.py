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

CREATE TABLE IF NOT EXISTS registered_workers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    worker_code TEXT NOT NULL UNIQUE,
    name TEXT NOT NULL,
    department TEXT NOT NULL DEFAULT 'Operations',
    photo_filename TEXT,
    face_signature TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);

CREATE TABLE IF NOT EXISTS attendance_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    worker_code TEXT NOT NULL,
    worker_name TEXT NOT NULL,
    department TEXT NOT NULL DEFAULT 'Operations',
    timestamp TEXT NOT NULL,
    date TEXT NOT NULL,
    time TEXT NOT NULL,
    camera_id TEXT NOT NULL DEFAULT 'CAM-01',
    zone TEXT NOT NULL DEFAULT 'Main Gate',
    confidence REAL NOT NULL DEFAULT 0.0,
    ppe_status TEXT NOT NULL DEFAULT 'COMPLIANT',
    snapshot_image TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);

CREATE INDEX IF NOT EXISTS idx_attendance_date ON attendance_logs(date);
CREATE INDEX IF NOT EXISTS idx_attendance_worker ON attendance_logs(worker_code);

CREATE TABLE IF NOT EXISTS hardware_devices (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    device_type TEXT NOT NULL,
    endpoint TEXT NOT NULL,
    camera_id TEXT NOT NULL DEFAULT 'CAM-01',
    zone TEXT NOT NULL DEFAULT 'Main Workshop',
    trigger_on_violation INTEGER NOT NULL DEFAULT 1,
    trigger_on_compliant INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'Configured',
    last_checked TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);

CREATE TABLE IF NOT EXISTS hardware_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    device_id INTEGER NOT NULL,
    device_name TEXT NOT NULL,
    event_type TEXT NOT NULL,
    payload TEXT,
    response_status TEXT NOT NULL,
    timestamp TEXT NOT NULL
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

    # --- Worker Registration & Attendance ---

    def register_worker(
        self,
        worker_code: str,
        name: str,
        department: str = "Operations",
        photo_filename: str | None = None,
        face_signature: str | None = None,
    ) -> int:
        """Register or update a worker profile for face-based attendance."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO registered_workers (
                    worker_code, name, department, photo_filename, face_signature
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(worker_code) DO UPDATE SET
                    name = excluded.name,
                    department = excluded.department,
                    photo_filename = COALESCE(excluded.photo_filename, registered_workers.photo_filename),
                    face_signature = COALESCE(excluded.face_signature, registered_workers.face_signature)
                """,
                (worker_code, name, department, photo_filename, face_signature),
            )
            row = conn.execute(
                "SELECT id FROM registered_workers WHERE worker_code = ?",
                (worker_code,),
            ).fetchone()
            return int(row["id"])

    def get_registered_workers(self) -> list[dict[str, Any]]:
        """List all registered workers."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, worker_code, name, department, photo_filename, face_signature, created_at
                FROM registered_workers
                ORDER BY name ASC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def delete_registered_worker(self, worker_id: int) -> bool:
        """Delete a registered worker profile."""
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM registered_workers WHERE id = ?", (worker_id,))
            return cur.rowcount > 0

    def log_attendance(
        self,
        worker_code: str,
        worker_name: str,
        department: str = "Operations",
        camera_id: str = "CAM-01",
        zone: str = "Main Gate",
        confidence: float = 0.0,
        ppe_status: str = "COMPLIANT",
        snapshot_image: str | None = None,
        timestamp: datetime | None = None,
        dedupe_same_day: bool = True,
    ) -> tuple[int, bool]:
        """Log worker attendance. Returns (row_id, is_new_entry)."""
        dt = timestamp or datetime.now()
        iso_ts = dt.strftime("%Y-%m-%d %H:%M:%S")
        date_str = dt.strftime("%Y-%m-%d")
        time_str = dt.strftime("%H:%M:%S")

        with self._connect() as conn:
            if dedupe_same_day and worker_code != "UNKNOWN":
                existing = conn.execute(
                    "SELECT id FROM attendance_logs WHERE worker_code = ? AND date = ? LIMIT 1",
                    (worker_code, date_str),
                ).fetchone()
                if existing:
                    return int(existing["id"]), False

            cur = conn.execute(
                """
                INSERT INTO attendance_logs (
                    worker_code, worker_name, department, timestamp, date, time,
                    camera_id, zone, confidence, ppe_status, snapshot_image
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    worker_code,
                    worker_name,
                    department,
                    iso_ts,
                    date_str,
                    time_str,
                    camera_id,
                    zone,
                    round(float(confidence), 4),
                    ppe_status,
                    snapshot_image,
                ),
            )
            return int(cur.lastrowid), True

    def get_attendance_logs(
        self,
        limit: int = 100,
        date_filter: str | None = None,
        department: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query attendance logs with optional date and department filters."""
        clauses: list[str] = []
        params: list[Any] = []
        if date_filter:
            clauses.append("date = ?")
            params.append(date_filter)
        if department:
            clauses.append("department = ?")
            params.append(department)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT id, worker_code, worker_name, department, timestamp, date, time,
                   camera_id, zone, confidence, ppe_status, snapshot_image
            FROM attendance_logs
            {where_sql}
            ORDER BY id DESC
            LIMIT ?
        """
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]

    # --- Hardware Devices & Trigger Events ---

    def add_hardware_device(
        self,
        name: str,
        device_type: str,
        endpoint: str,
        camera_id: str = "CAM-01",
        zone: str = "Main Workshop",
        trigger_on_violation: bool = True,
        trigger_on_compliant: bool = False,
    ) -> int:
        """Register a camera, edge controller, relay, or access gate device."""
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO hardware_devices (
                    name, device_type, endpoint, camera_id, zone,
                    trigger_on_violation, trigger_on_compliant
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    name,
                    device_type,
                    endpoint,
                    camera_id,
                    zone,
                    1 if trigger_on_violation else 0,
                    1 if trigger_on_compliant else 0,
                ),
            )
            return int(cur.lastrowid)

    def get_hardware_devices(self) -> list[dict[str, Any]]:
        """List all configured hardware devices."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, name, device_type, endpoint, camera_id, zone,
                       trigger_on_violation, trigger_on_compliant, status, last_checked
                FROM hardware_devices
                ORDER BY id DESC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def update_hardware_status(self, device_id: int, status: str) -> bool:
        """Update hardware device connectivity status."""
        now_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE hardware_devices SET status = ?, last_checked = ? WHERE id = ?",
                (status, now_ts, device_id),
            )
            return cur.rowcount > 0

    def delete_hardware_device(self, device_id: int) -> bool:
        """Remove a hardware device."""
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM hardware_devices WHERE id = ?", (device_id,))
            return cur.rowcount > 0

    def log_hardware_event(
        self,
        device_id: int,
        device_name: str,
        event_type: str,
        payload: str,
        response_status: str,
    ) -> int:
        """Record a hardware ping or trigger event."""
        now_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO hardware_events (
                    device_id, device_name, event_type, payload, response_status, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (device_id, device_name, event_type, payload, response_status, now_ts),
            )
            return int(cur.lastrowid)

    def get_hardware_events(self, limit: int = 30) -> list[dict[str, Any]]:
        """Fetch recent hardware trigger/ping events."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, device_id, device_name, event_type, payload, response_status, timestamp
                FROM hardware_events
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]
