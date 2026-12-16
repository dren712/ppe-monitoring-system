"""PPE Compliance Analysis module: associates PPE items with workers and flags violations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from src.detector import Detection


@dataclass
class WorkerComplianceResult:
    """Compliance evaluation for a single detected/tracked worker."""

    worker_id: str
    bbox: tuple[float, float, float, float]
    confidence: float
    detected_ppe: list[str] = field(default_factory=list)
    missing_ppe: list[str] = field(default_factory=list)
    violation_confidences: dict[str, float] = field(default_factory=dict)

    @property
    def is_compliant(self) -> bool:
        return len(self.missing_ppe) == 0


def _intersection_over_item(
    person_box: tuple[float, float, float, float],
    item_box: tuple[float, float, float, float],
    pad_top_ratio: float = 0.12,
    pad_side_ratio: float = 0.08,
) -> float:
    """Compute fraction of item_box area that falls inside (slightly padded) person_box."""
    px1, py1, px2, py2 = person_box
    pw = px2 - px1
    ph = py2 - py1
    # Allow slight padding above head for hardhats or on sides for gloves
    ex1 = px1 - pw * pad_side_ratio
    ex2 = px2 + pw * pad_side_ratio
    ey1 = py1 - ph * pad_top_ratio
    ey2 = py2

    ix1, iy1, ix2, iy2 = item_box
    inter_x1 = max(ex1, ix1)
    inter_y1 = max(ey1, iy1)
    inter_x2 = min(ex2, ix2)
    inter_y2 = min(ey2, iy2)

    inter_area = max(0.0, inter_x2 - inter_x1) * max(0.0, inter_y2 - inter_y1)
    item_area = max(1e-6, (ix2 - ix1) * (iy2 - iy1))
    return inter_area / item_area


class ComplianceAnalyzer:
    """Evaluates worker detections against configurable required PPE rules."""

    def __init__(
        self,
        required_ppe: Iterable[str] = ("helmet", "vest"),
        overlap_threshold: float = 0.35,
    ) -> None:
        self.required_ppe = [item.strip().lower() for item in required_ppe]
        self.overlap_threshold = overlap_threshold

    def analyze(
        self,
        detections: list[Detection],
        tracked_workers: list[tuple[str, Detection]] | None = None,
    ) -> list[WorkerComplianceResult]:
        """Evaluate each worker against required PPE items.

        Args:
            detections: All detections from the current frame.
            tracked_workers: Optional list of (worker_id, person_detection) from WorkerTracker.
                             If omitted, workers are assigned sequential IDs for the frame.
        """
        if tracked_workers is None:
            person_dets = [d for d in detections if d.label == "person"]
            tracked_workers = [
                (f"Worker-{idx + 1}", det) for idx, det in enumerate(person_dets)
            ]

        ppe_dets = [d for d in detections if d.label != "person"]
        results: list[WorkerComplianceResult] = []

        for worker_id, person in tracked_workers:
            detected_positive: set[str] = set()
            explicit_negative: dict[str, float] = {}

            for item in ppe_dets:
                overlap = _intersection_over_item(person.bbox, item.bbox)
                if overlap < self.overlap_threshold:
                    continue

                if item.label.startswith("no-"):
                    target_ppe = item.label[3:]
                    prev = explicit_negative.get(target_ppe, 0.0)
                    explicit_negative[target_ppe] = max(prev, item.confidence)
                else:
                    detected_positive.add(item.label)

            missing: list[str] = []
            violation_confs: dict[str, float] = {}

            for req in self.required_ppe:
                if req in explicit_negative:
                    missing.append(req)
                    violation_confs[req] = explicit_negative[req]
                elif req not in detected_positive:
                    missing.append(req)
                    violation_confs[req] = person.confidence

            results.append(
                WorkerComplianceResult(
                    worker_id=worker_id,
                    bbox=person.bbox,
                    confidence=person.confidence,
                    detected_ppe=sorted(detected_positive),
                    missing_ppe=missing,
                    violation_confidences=violation_confs,
                )
            )

        return results
