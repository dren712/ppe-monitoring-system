"""Configuration loader for PPE Monitoring System."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any
import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration and resolve relative storage/model paths."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        cfg: dict[str, Any] = yaml.safe_load(fh) or {}

    is_vercel = bool(os.environ.get("VERCEL"))
    base_storage = Path("/tmp/ppe_outputs") if is_vercel else None

    storage = cfg.setdefault("storage", {})
    for key in (
        "database_path",
        "evidence_dir",
        "processed_dir",
        "reports_dir",
        "uploads_dir",
    ):
        if key in storage:
            p = Path(storage[key])
            if base_storage is not None:
                p = base_storage / p.name
            elif not p.is_absolute():
                p = PROJECT_ROOT / p
            storage[key] = str(p)
            if key != "database_path":
                p.mkdir(parents=True, exist_ok=True)
            else:
                p.parent.mkdir(parents=True, exist_ok=True)

    model_cfg = cfg.setdefault("model", {})
    if "weights_path" in model_cfg:
        wp = Path(model_cfg["weights_path"])
        if not wp.is_absolute():
            model_cfg["weights_path"] = str(PROJECT_ROOT / wp)

    return cfg
