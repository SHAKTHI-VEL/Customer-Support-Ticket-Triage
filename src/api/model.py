"""Loads the @champion model from the MLflow registry."""
import logging
import re
from dataclasses import dataclass
from threading import Lock
from typing import Protocol

log = logging.getLogger("api.model")


class Predictor(Protocol):
    def predict(self, texts: list[str]) -> list[tuple[str, float]]:
        """Return (intent, confidence) for each text."""


@dataclass(frozen=True)
class LoadedModel:
    version: str
    predictor: Predictor


class MlflowPredictor:
    """Wraps the pyfunc model. A lock serializes calls: the HF fast tokenizer is not safe to share across threads."""

    def __init__(self, pyfunc_model) -> None:
        self._model = pyfunc_model
        self._lock = Lock()

    def predict(self, texts: list[str]) -> list[tuple[str, float]]:
        import pandas as pd

        with self._lock:
            out = self._model.predict(pd.DataFrame({"text": texts}))
        return list(zip(out["label"].tolist(), out["score"].astype(float).tolist()))


_URI_PATTERN = re.compile(r"^models:/(?P<name>[^/@]+)(?:@(?P<alias>[^/@]+)|/(?P<version>\d+))$")


def parse_model_uri(model_uri: str) -> tuple[str, str | None, str | None]:
    """Return (name, alias, version); exactly one of alias/version is set."""
    match = _URI_PATTERN.match(model_uri)
    if not match:
        raise ValueError(f"MODEL_URI must look like models:/<name>@<alias> or models:/<name>/<version>, got {model_uri!r}")
    return match["name"], match["alias"], match["version"]


def load_model(tracking_uri: str, model_uri: str) -> LoadedModel:
    """Resolve the URI to a concrete version first, then load exactly that version.

    Loading `models:/name/<version>` (not `@alias`) guarantees the version we report is the version we serve,
    even if someone moves the alias between the two calls.
    """
    import mlflow
    from mlflow.tracking import MlflowClient

    name, alias, version = parse_model_uri(model_uri)
    mlflow.set_tracking_uri(tracking_uri)
    if alias:
        version = MlflowClient().get_model_version_by_alias(name, alias).version
    log.info("model uri resolved", extra={"model_version": version})
    model = mlflow.pyfunc.load_model(f"models:/{name}/{version}")
    return LoadedModel(version=str(version), predictor=MlflowPredictor(model))
