"""Tests for PPE compliance analysis and class normalization."""

from src.compliance import ComplianceAnalyzer
from src.detector import Detection, normalize_class_name


def test_normalize_class_names():
    assert normalize_class_name("Hardhat") == "helmet"
    assert normalize_class_name("Safety Vest") == "vest"
    assert normalize_class_name("NO-Hardhat") == "no-helmet"
    assert normalize_class_name("NO-Safety Vest") == "no-vest"
    assert normalize_class_name("Person") == "person"


def test_compliant_worker():
    analyzer = ComplianceAnalyzer(required_ppe=["helmet", "vest"])
    detections = [
        Detection(label="person", confidence=0.92, bbox=(100, 100, 220, 400)),
        Detection(label="helmet", confidence=0.88, bbox=(125, 95, 195, 155)),
        Detection(label="vest", confidence=0.90, bbox=(115, 180, 205, 300)),
    ]
    results = analyzer.analyze(detections)
    assert len(results) == 1
    assert results[0].is_compliant is True
    assert results[0].missing_ppe == []
    assert set(results[0].detected_ppe) == {"helmet", "vest"}


def test_missing_ppe_and_explicit_negative():
    analyzer = ComplianceAnalyzer(required_ppe=["helmet", "vest"])
    detections = [
        Detection(label="person", confidence=0.91, bbox=(50, 50, 170, 350)),
        Detection(label="no-helmet", confidence=0.84, bbox=(80, 50, 140, 105)),
    ]
    results = analyzer.analyze(detections)
    assert len(results) == 1
    assert results[0].is_compliant is False
    assert results[0].missing_ppe == ["helmet", "vest"]
    assert results[0].violation_confidences["helmet"] == 0.84
