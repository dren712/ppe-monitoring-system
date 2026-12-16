# AI-Based PPE Compliance Detector and Monitoring System

An end-to-end computer vision and web monitoring system that detects workers and Personal Protective Equipment (PPE) from CCTV/webcam streams, uploaded videos, or images, confirms compliance violations across multiple frames, logs evidence to SQLite, and provides a Flask + Chart.js dashboard with CSV/Excel reporting.

## Key Features

- **Real-Time & Recorded Video Analysis**: Supports webcam, RTSP/HTTP IP camera streams, and uploaded video/image files via OpenCV.
- **YOLOv8 Worker & PPE Detection**: Supports custom-trained PPE weights (`weights/ppe_yolov8n.pt`) with automatic fallback to `yolov8n.pt` + HSV helmet/vest heuristic for immediate prototyping.
- **Configurable Compliance Rules**: Evaluates detected workers against `required_ppe` (e.g., `helmet`, `vest`, `goggles`, `gloves`, `mask`) in `configs/config.yaml`.
- **Multi-Frame Confirmation & Cooldown**: Tracks workers across frames (`WorkerTracker`), confirms violations over consecutive frames (`confirmation_frames`), and suppresses duplicate alerts per `(worker_id, violation_type)` using `cooldown_seconds`.
- **SQLite Violation Logging**: Stores timestamp, violation type, confidence score, camera ID, zone, anonymous worker ID, review status, and saved evidence frame.
- **Web Dashboard & Reporting**: Responsive Flask UI with Home KPIs, Upload & Live Stream, Detection Results, filterable Violation History with evidence lightbox, Reports & Analytics (Chart.js + CSV/Excel export), About, and Contact pages.

## Project Structure

```text
ppe-monitoring-system/
├── configs/
│   └── config.yaml
├── datasets/
│   └── README.md
├── notebooks/
│   └── train_ppe_yolov8.py
├── outputs/
│   ├── evidence/
│   ├── processed/
│   └── reports/
├── src/
│   ├── config.py
│   ├── database.py
│   ├── detector.py
│   ├── compliance.py
│   ├── tracker.py
│   ├── video_processor.py
│   ├── reports.py
│   └── web/
│       ├── app.py
│       ├── static/
│       └── templates/
├── tests/
├── weights/
│   └── README.md
├── requirements.txt
├── run.py
└── README.md
```

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Start the web dashboard (http://127.0.0.1:5000)
python run.py web
```

### CLI Video/Image Processing

```bash
python run.py process path/to/video.mp4 --camera-id CAM-01 --zone "Main Workshop"
```

### Training Custom PPE Weights

```bash
python notebooks/train_ppe_yolov8.py --data datasets/ppe/data.yaml --epochs 50
```

### Running Tests

```bash
pytest -v
```
