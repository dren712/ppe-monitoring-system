# PPE Datasets

Place your YOLO-format PPE dataset here (e.g. from Roboflow Universe "Construction Site Safety" or a custom annotated workplace dataset):

```text
datasets/ppe/
├── data.yaml
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

Supported class names (automatically normalized in `src/detector.py`):
- `person` / `worker`
- `helmet` / `hardhat` / `safety-helmet`
- `vest` / `safety-vest` / `reflective-vest`
- `goggles` / `safety-glasses`
- `gloves`
- `mask`
- Negative classes: `no-hardhat`, `no-safety-vest`, `no-mask`
