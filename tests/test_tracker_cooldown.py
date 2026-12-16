"""Tests for worker tracking, multi-frame violation confirmation, and cooldown."""

from src.compliance import WorkerComplianceResult
from src.detector import Detection
from src.tracker import ViolationManager, WorkerTracker


def test_worker_tracker_assigns_persistent_ids():
    tracker = WorkerTracker(iou_threshold=0.3, max_disappeared_frames=5)

    frame1 = [Detection("person", 0.9, (100, 100, 200, 300))]
    res1 = tracker.update(frame1)
    assert res1[0][0] == "Worker-1"

    # Slightly shifted box in frame 2 should keep Worker-1
    frame2 = [Detection("person", 0.9, (108, 104, 208, 304))]
    res2 = tracker.update(frame2)
    assert res2[0][0] == "Worker-1"


def test_multiframe_confirmation_and_cooldown():
    fake_time = [0.0]
    mgr = ViolationManager(
        confirmation_frames=3,
        cooldown_seconds=15.0,
        clock=lambda: fake_time[0],
    )

    wr = [
        WorkerComplianceResult(
            worker_id="Worker-1",
            bbox=(0, 0, 100, 200),
            confidence=0.9,
            detected_ppe=["vest"],
            missing_ppe=["helmet"],
            violation_confidences={"helmet": 0.85},
        )
    ]

    # Frames 1 and 2: not yet confirmed
    assert mgr.process_frame(wr) == []
    fake_time[0] += 1.0
    assert mgr.process_frame(wr) == []

    # Frame 3: confirmed!
    fake_time[0] += 1.0
    confirmed = mgr.process_frame(wr)
    assert len(confirmed) == 1
    assert confirmed[0].violation_type == "NO-Helmet"

    # Frame 4 (within 15s cooldown): suppressed
    fake_time[0] += 2.0
    assert mgr.process_frame(wr) == []

    # After cooldown expires: allowed again
    fake_time[0] += 16.0
    confirmed_again = mgr.process_frame(wr)
    assert len(confirmed_again) == 1
