# AI-Based PPE Compliance Detector and Monitoring System

An end-to-end computer vision and web monitoring system that detects workers and Personal Protective Equipment (PPE) from CCTV/webcam streams, uploaded videos, or images, confirms compliance violations across multiple frames, logs evidence to SQLite, and provides a Flask + Chart.js dashboard with CSV, Excel, and PDF reporting.

- **Repository:** https://github.com/dren712/ppe-monitoring-system
- **Live Vercel Demo:** https://ppe-monitoring-system.vercel.app

---

## Key Features

- **Multi-Source Video & Image Analysis:** Supports webcam, RTSP/HTTP IP camera streams, and uploaded video or image files via [OpenCV](https://opencv.org/).
- **YOLOv8 Worker & PPE Detection:** Powered by [Ultralytics YOLOv8](https://docs.ultralytics.com/) with automatic class normalization (`Hardhat` → `helmet`, `Safety Vest` → `vest`, `NO-Hardhat` → `no-helmet`, etc.) and graceful fallback when custom weights are absent.
- **Configurable Compliance Rules:** Evaluates detected workers against `required_ppe` (`helmet`, `vest`, `goggles`, `gloves`, `mask`) via [`configs/config.yaml`](configs/config.yaml) or the `/settings` web page.
- **Multi-Frame Confirmation & Cooldown:** Tracks workers across frames (`WorkerTracker`), confirms violations over consecutive frames (`confirmation_frames`), and suppresses duplicate alerts per `(worker_id, violation_type)` using `cooldown_seconds`.
- **SQLite Violation Logging:** Records timestamp, violation type, confidence score, camera ID, zone, anonymous worker ID, review status, and saved evidence frames.
- **Web Dashboard & Reporting:** Responsive [Flask](https://flask.palletsprojects.com/) + [Chart.js](https://www.chartjs.org/) interface with Home KPIs, Upload & Live Stream, Detection Results, filterable Violation History with evidence modal, Reports & Analytics (CSV, `.xlsx`, `.pdf` export), Settings, About, and Contact pages.
- **Optional Access Control:** Configurable session authentication (`app.auth.enabled` in [`configs/config.yaml`](configs/config.yaml)).

---

## Technology Stack

| Layer | Technologies |
|---|---|
| **Computer Vision & AI** | [Python](https://www.python.org/), [PyTorch](https://pytorch.org/), [Ultralytics YOLOv8](https://docs.ultralytics.com/), [OpenCV](https://opencv.org/), [Pillow](https://python-pillow.org/), [NumPy](https://numpy.org/) |
| **Backend & Storage** | [Flask](https://flask.palletsprojects.com/), [SQLite](https://www.sqlite.org/), [PyYAML](https://pyyaml.org/) |
| **Frontend & Charts** | HTML5, CSS3, JavaScript, [Chart.js](https://www.chartjs.org/) |
| **Reporting & Export** | [openpyxl](https://openpyxl.readthedocs.io/), [fpdf2](https://py-pdf.github.io/fpdf2/), [Pandas](https://pandas.pydata.org/) (local ML) |
| **Deployment** | [Vercel](https://vercel.com/) (`@vercel/python` serverless demo) |

---

## Project Structure

```text
ppe-monitoring-system/
├── api/
│   └── index.py               # Vercel WSGI entrypoint
├── configs/
│   └── config.yaml            # Safety rules, thresholds, cooldown, auth & storage
├── datasets/
│   └── README.md              # YOLO dataset preparation guide
├── notebooks/
│   └── train_ppe_yolov8.py    # YOLOv8 training & mAP/Precision/Recall evaluation
├── outputs/                   # Generated evidence frames, processed media & reports
├── src/
│   ├── config.py              # YAML config loader (local & Vercel /tmp support)
│   ├── database.py            # SQLite schema & analytics queries
│   ├── detector.py            # YOLOv8 + fallback PPE detector & frame annotation
│   ├── compliance.py          # Worker-to-PPE spatial compliance analyzer
│   ├── tracker.py             # IoU worker tracker, multi-frame confirmation & cooldown
│   ├── video_processor.py     # Image, video & live stream processing pipeline
│   ├── reports.py             # CSV, Excel (.xlsx) & PDF report generator
│   └── web/
│       ├── app.py             # Flask routes, REST API & auth guard
│       ├── static/            # CSS & JS
│       └── templates/         # Jinja2 HTML templates
├── tests/                     # Pytest unit & integration tests
├── weights/
│   └── README.md              # Custom model weights guide
├── requirements.txt           # Lightweight dependencies (Vercel serverless)
├── requirements-ml.txt        # Full local ML dependencies (PyTorch, YOLOv8, OpenCV)
├── run.py                     # CLI entrypoint (web / process)
├── vercel.json                # Vercel routing & bundle exclusions
└── pytest.ini
```

---

## Quick Start (Local Full ML Mode)

```bash
git clone https://github.com/dren712/ppe-monitoring-system
cd ppe-monitoring-system

python3 -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate

pip install -r requirements-ml.txt
python run.py web
```

Open `http://127.0.0.1:5000` in your browser (or run `python run.py web --port 5050` on macOS if AirPlay Receiver uses port `5000`).

### CLI Image / Video Processing

```bash
python run.py process path/to/video.mp4 --camera-id CAM-01 --zone "Main Workshop"
```

### Training & Evaluating Custom PPE Weights

```bash
python notebooks/train_ppe_yolov8.py --data datasets/ppe/data.yaml --epochs 50
```

### Running Tests

```bash
pytest -v
```

---

## Deploying to Vercel

This repository is pre-configured for [Vercel](https://vercel.com/) (`vercel.json`, `api/index.py`, and slim `requirements.txt` under the 250 MB serverless bundle limit):

1. Push or merge the code into your GitHub repository.
2. In the [Vercel Dashboard](https://vercel.com/new), import the repository and click **Deploy**.
3. On Vercel, `VERCEL=1` automatically enables `/tmp` storage, seeded demo analytics, and lightweight Pillow/NumPy image detection.

> For full live webcam/RTSP streaming and YOLOv8 video processing, run locally or deploy with `requirements-ml.txt` on a container host.

---

## References & Resources

- **Ultralytics YOLOv8 Documentation:** https://docs.ultralytics.com/
- **OpenCV Documentation:** https://docs.opencv.org/
- **IEEE Xplore Digital Library:** https://ieeexplore.ieee.org/
- **Roboflow Universe (PPE Datasets):** https://universe.roboflow.com/

---

## Project Team

Developed by **Group No. 37**, Department of Computer Engineering, **Pimpri Chinchwad Polytechnic**, Nigdi, Pune:
- Namrata Thorat
- Shreya Pandit
- Hindavi Patil
- Ankita Thite

*Project Guide:* Mrs. M. T. Sandbhor • *H.O.D.:* Prof. M. S. Malkar
