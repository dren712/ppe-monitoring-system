"""Training and evaluation script for YOLOv8 PPE detection model.

Usage:
    python notebooks/train_ppe_yolov8.py --data datasets/ppe/data.yaml --epochs 50
"""

from __future__ import annotations

import argparse
from pathlib import Path
from ultralytics import YOLO


def train_and_evaluate(
    data_yaml: str,
    base_model: str = "yolov8n.pt",
    epochs: int = 50,
    imgsz: int = 640,
    batch: int = 16,
    output_weights: str = "weights/ppe_yolov8n.pt",
) -> None:
    model = YOLO(base_model)
    model.train(data=data_yaml, epochs=epochs, imgsz=imgsz, batch=batch, name="ppe_yolov8")

    metrics = model.val()
    print(
        f"Validation Metrics -> "
        f"Precision: {metrics.box.mp:.4f}, "
        f"Recall: {metrics.box.mr:.4f}, "
        f"mAP@50: {metrics.box.map50:.4f}, "
        f"mAP@50-95: {metrics.box.map:.4f}"
    )

    best_pt = Path("runs/detect/ppe_yolov8/weights/best.pt")
    if best_pt.exists():
        dest = Path(output_weights)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(best_pt.read_bytes())
        print(f"Saved trained weights to {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to YOLO data.yaml")
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    train_and_evaluate(args.data, args.model, args.epochs, args.imgsz, args.batch)
