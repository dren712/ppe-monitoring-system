"""Reports and analytics export (CSV, Excel, and PDF) for PPE compliance records."""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path
from typing import Any

from fpdf import FPDF
from openpyxl import Workbook

from src.database import Database


VIOLATION_COLUMNS = [
    "id",
    "timestamp",
    "date",
    "time",
    "violation_type",
    "confidence",
    "camera_id",
    "zone",
    "worker_id",
    "evidence_image",
    "source_name",
    "status",
]


class ReportGenerator:
    """Builds compliance reports and exports violation logs."""

    def __init__(self, db: Database, reports_dir: str | Path = "outputs/reports") -> None:
        self.db = db
        self.reports_dir = Path(reports_dir)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def get_analytics(self) -> dict[str, Any]:
        """Return summary statistics, PPE-wise counts, and recent sessions."""
        stats = self.db.get_summary_stats()
        stats["recent_sessions"] = self.db.get_sessions(limit=10)
        return stats

    def export_csv(
        self,
        violation_type: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
    ) -> Path:
        """Export filtered violation records to a timestamped CSV file."""
        rows = self.db.get_violations(
            limit=10000,
            violation_type=violation_type or None,
            date_from=date_from or None,
            date_to=date_to or None,
        )
        filename = f"ppe_violations_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        out_path = self.reports_dir / filename
        with out_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=VIOLATION_COLUMNS, extrasaction="ignore")
            writer.writeheader()
            for r in rows:
                writer.writerow(r)
        return out_path

    def export_excel(
        self,
        violation_type: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
    ) -> Path:
        """Export violations and summary breakdown to a multi-sheet Excel workbook."""
        rows = self.db.get_violations(
            limit=10000,
            violation_type=violation_type or None,
            date_from=date_from or None,
            date_to=date_to or None,
        )
        stats = self.db.get_summary_stats()

        wb = Workbook()
        ws_sum = wb.active
        ws_sum.title = "Summary"
        ws_sum.append(["Metric", "Value"])
        ws_sum.append(["Total Violations", stats["total_violations"]])
        ws_sum.append(["Total Worker Detections", stats["total_workers_detected"]])
        ws_sum.append(["Compliant Detections", stats["compliant_detections"]])
        ws_sum.append(["Compliance Rate (%)", stats["compliance_rate"]])
        for v_type, cnt in stats["by_type"].items():
            ws_sum.append([f"Violations ({v_type})", cnt])

        ws_viol = wb.create_sheet("Violations")
        ws_viol.append(VIOLATION_COLUMNS)
        for r in rows:
            ws_viol.append([r.get(col, "") for col in VIOLATION_COLUMNS])

        filename = f"ppe_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
        out_path = self.reports_dir / filename
        wb.save(out_path)
        return out_path

    def export_pdf(
        self,
        violation_type: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
    ) -> Path:
        """Export a formatted PDF safety compliance report."""
        rows = self.db.get_violations(
            limit=50,
            violation_type=violation_type or None,
            date_from=date_from or None,
            date_to=date_to or None,
        )
        stats = self.db.get_summary_stats()

        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()

        pdf.set_font("Helvetica", "B", 16)
        pdf.cell(0, 10, "AI-Based PPE Compliance Monitoring Report", new_x="LMARGIN", new_y="NEXT")

        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(100, 116, 139)
        pdf.cell(
            0,
            6,
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            new_x="LMARGIN",
            new_y="NEXT",
        )
        pdf.ln(4)

        pdf.set_text_color(15, 23, 42)
        pdf.set_font("Helvetica", "B", 11)
        for line in [
            f"Total Worker Detections: {stats['total_workers_detected']}",
            f"Compliant Detections: {stats['compliant_detections']}",
            f"Total Confirmed Violations: {stats['total_violations']}",
            f"Overall Compliance Rate: {stats['compliance_rate']}%",
        ]:
            pdf.cell(0, 7, line, new_x="LMARGIN", new_y="NEXT")

        pdf.ln(4)
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, "PPE-Wise Breakdown", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 10)
        if stats["by_type"]:
            for v_type, cnt in stats["by_type"].items():
                pdf.cell(0, 6, f"  - {v_type}: {cnt}", new_x="LMARGIN", new_y="NEXT")
        else:
            pdf.cell(0, 6, "  - No violations recorded.", new_x="LMARGIN", new_y="NEXT")

        pdf.ln(4)
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, "Recent Violation Records (up to 20)", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Courier", "B", 8.5)
        pdf.cell(
            0,
            6,
            f"{'ID':<5} {'Timestamp':<20} {'Worker':<12} {'Violation':<14} {'Conf':<7} {'Cam'}",
            new_x="LMARGIN",
            new_y="NEXT",
        )
        pdf.set_font("Courier", "", 8)
        if rows:
            for r in rows[:20]:
                row_txt = (
                    f"{str(r['id']):<5} {r['timestamp']:<20} {r['worker_id']:<12} "
                    f"{r['violation_type']:<14} {r['confidence']*100:>5.1f}%  {r['camera_id']}"
                )
                pdf.cell(0, 5.5, row_txt, new_x="LMARGIN", new_y="NEXT")
        else:
            pdf.set_font("Helvetica", "", 10)
            pdf.cell(0, 6, "No violation records found.", new_x="LMARGIN", new_y="NEXT")

        filename = f"ppe_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
        out_path = self.reports_dir / filename
        pdf.output(str(out_path))
        return out_path
