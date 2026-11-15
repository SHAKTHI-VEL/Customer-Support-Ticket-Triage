import time

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from api.model import LoadedModel
from api.settings import Settings


class FakePredictor:
    """Returns a scripted (intent, confidence) per text, so no model or MLflow is needed."""

    def __init__(self, scripted: dict[str, tuple[str, float]]):
        self.scripted = scripted
        self.calls: list[list[str]] = []

    def predict(self, texts):
        self.calls.append(texts)
        return [self.scripted.get(t, ("card_arrival", 0.9)) for t in texts]


def make_settings(threshold: float = 0.5) -> Settings:
    return Settings(tracking_uri="http://unused", model_uri="models:/ticket-classifier@champion",
                    confidence_threshold=threshold, load_retry_seconds=0.01, log_level="INFO")


def wait_until_ready(client: TestClient, timeout: float = 2.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if client.get("/ready").status_code == 200:
            return
        time.sleep(0.01)
    raise AssertionError("app never became ready")


@pytest.fixture
def predictor():
    return FakePredictor({
        "where is my card": ("card_arrival", 0.97),
        "asdf qwer zxcv": ("card_arrival", 0.12),
        "borderline": ("top_up_failed", 0.5),
    })


@pytest.fixture
def client(predictor):
    app = create_app(make_settings(), loader=lambda: LoadedModel(version="3", predictor=predictor))
    with TestClient(app) as test_client:
        wait_until_ready(test_client)
        yield test_client
