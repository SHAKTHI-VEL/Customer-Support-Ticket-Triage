"""Runtime configuration, read from environment variables (12-factor style)."""
import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    tracking_uri: str
    model_uri: str
    confidence_threshold: float
    load_retry_seconds: float
    log_level: str

    @classmethod
    def from_env(cls) -> "Settings":
        threshold = float(os.environ.get("CONFIDENCE_THRESHOLD", "0.5"))
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"CONFIDENCE_THRESHOLD must be between 0 and 1, got {threshold}")
        return cls(
            tracking_uri=os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"),
            # models:/<name>@<alias> or models:/<name>/<version>. A stable and a canary deployment differ only here.
            model_uri=os.environ.get("MODEL_URI", "models:/ticket-classifier@champion"),
            confidence_threshold=threshold,
            load_retry_seconds=float(os.environ.get("MODEL_LOAD_RETRY_SECONDS", "10")),
            log_level=os.environ.get("LOG_LEVEL", "INFO").upper(),
        )
