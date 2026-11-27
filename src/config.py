"""Load the shared project settings."""

import os
from pathlib import Path

import yaml

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.yaml"

with CONFIG_PATH.open(encoding="utf-8") as file:
    CONFIG = yaml.safe_load(file)


def tracking_uri():
    """Read the tracking URI, preserving the legacy MLflow environment setting."""
    return (
        os.getenv("MLFLOW_URI")
        or os.getenv("MLFLOW_TRACKING_URI")
        or CONFIG["mlflow"]["tracking_uri"]
    )
