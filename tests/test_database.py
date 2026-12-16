"""Tests for SQLite database logging, filtering, and analytics."""

from src.database import Database
from src.reports import ReportGenerator


def test_database_and_reports(tmp_path):
    db = Database(tmp_path / "test.db")
    vid = db.log_violation(
        violation_type="NO-Helmet",
        confidence=0.89,
        camera_id="CAM-01",
        zone="Assembly",
        worker_id="Worker-1",
        evidence_image="ev_1.jpg",
    )
    assert vid > 0

    db.log_session(
        source_name="sample.mp4",
        source_type="video",
        camera_id="CAM-01",
        total_frames=100,
        total_workers_detected=10,
        compliant_detections=8,
        violation_events=1,
        avg_fps=24.5,
    )

    rows = db.get_violations(violation_type="NO-Helmet")
    assert len(rows) == 1
    assert rows[0]["status"] == "Unreviewed"

    assert db.update_violation_status(vid, "Resolved") is True
    assert db.get_violations()[0]["status"] == "Resolved"

    stats = db.get_summary_stats()
    assert stats["total_violations"] == 1
    assert stats["compliance_rate"] == 80.0
    assert stats["by_type"]["NO-Helmet"] == 1

    rep = ReportGenerator(db, tmp_path / "reports")
    csv_path = rep.export_csv()
    xlsx_path = rep.export_excel()
    pdf_path = rep.export_pdf()
    assert csv_path.exists()
    assert xlsx_path.exists()
    assert pdf_path.exists() and pdf_path.stat().st_size > 0
