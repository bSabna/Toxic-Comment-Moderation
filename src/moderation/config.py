"""Loads settings from config/settings.yaml so no numbers are hard-coded elsewhere."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = ROOT / "config" / "settings.yaml"


def load_config(path: Path | str = DEFAULT_CONFIG_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    _validate(cfg)
    return cfg


def _validate(cfg: dict) -> None:
    """Fail fast on bad settings (part of structural integrity)."""
    low = cfg["routing"]["low_cutoff"]
    high = cfg["routing"]["high_cutoff"]
    if not (0.0 <= low < high <= 1.0):
        raise ValueError(f"Cutoffs must satisfy 0 <= low < high <= 1, got {low}, {high}")
    if cfg["llm"]["max_retries"] < 0:
        raise ValueError("max_retries cannot be negative")
    if len(cfg["llm"]["backoff_seconds"]) < cfg["llm"]["max_retries"]:
        raise ValueError("Need one backoff value per retry")
    if cfg["circuit_breaker"]["failure_threshold"] < 1:
        raise ValueError("failure_threshold must be at least 1")
