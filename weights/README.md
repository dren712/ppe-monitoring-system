# Model Weights

Place your trained YOLOv8 PPE weights at `weights/ppe_yolov8n.pt` (configured in `configs/config.yaml`).

If `weights/ppe_yolov8n.pt` is not present, the system automatically falls back to `yolov8n.pt` (COCO person detection + lightweight HSV helmet/vest heuristic) so the application runs out of the box.
