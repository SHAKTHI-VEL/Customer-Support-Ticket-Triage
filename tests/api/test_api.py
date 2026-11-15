import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from api.model import LoadedModel, parse_model_uri
from api.settings import Settings
from tests.api.conftest import FakePredictor, make_settings, wait_until_ready


def predict(client, texts):
    return client.post("/v1/predict", json={"texts": texts})


def test_response_shape(client):
    body = predict(client, ["where is my card"]).json()
    assert body["model_version"] == "3"
    assert body["predictions"] == [{"text": "where is my card", "intent": "card_arrival",
                                    "confidence": 0.97, "needs_human_review": False}]


def test_batch_keeps_order(client):
    texts = ["where is my card", "asdf qwer zxcv"]
    preds = predict(client, texts).json()["predictions"]
    assert [p["text"] for p in preds] == texts


@pytest.mark.parametrize("confidence,expected", [(0.12, True), (0.5, False), (0.97, False)])
def test_threshold_boundary_is_strictly_below(client, confidence, expected):
    # needs_human_review = confidence < threshold, so exactly 0.5 does NOT need review
    client.app.state.model.predictor.scripted["x"] = ("card_arrival", confidence)
    assert predict(client, ["x"]).json()["predictions"][0]["needs_human_review"] is expected


def test_threshold_comes_from_settings(predictor):
    app = create_app(make_settings(threshold=0.99), loader=lambda: LoadedModel("3", predictor))
    with TestClient(app) as c:
        wait_until_ready(c)
        assert predict(c, ["where is my card"]).json()["predictions"][0]["needs_human_review"] is True


@pytest.mark.parametrize("payload", [
    {},                                  # missing field
    {"texts": []},                       # too few
    {"texts": ["a"] * 65},               # too many
    {"texts": [""]},                     # empty text
    {"texts": ["   "]},                  # blank text
    {"texts": ["a" * 1001]},             # too long
    {"texts": "not a list"},
    {"texts": [123]},
])
def test_validation_errors_return_422(client, payload):
    assert client.post("/v1/predict", json=payload).status_code == 422


def test_limits_are_inclusive(client):
    assert predict(client, ["a" * 1000] * 64).status_code == 200


def test_validation_error_does_not_echo_input(client):
    secret = "my-secret-" + "a" * 1001
    resp = predict(client, [secret])
    assert resp.status_code == 422
    assert "my-secret" not in resp.text


def test_not_ready_until_model_loaded():
    def failing_loader():
        raise RuntimeError("mlflow down")

    app = create_app(make_settings(), loader=failing_loader)
    with TestClient(app) as c:
        assert c.get("/health").status_code == 200       # alive even though the model is missing
        assert c.get("/ready").status_code == 503
        assert predict(c, ["hi"]).status_code == 503


def test_load_is_retried_until_it_succeeds(predictor):
    attempts = {"n": 0}

    def flaky():
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise RuntimeError("not yet")
        return LoadedModel("7", predictor)

    with TestClient(create_app(make_settings(), loader=flaky)) as c:
        wait_until_ready(c)
        assert c.get("/ready").json()["model_version"] == "7"


def test_metrics_exposed(client):
    predict(client, ["where is my card", "asdf qwer zxcv"])
    text = client.get("/metrics").text
    assert 'ticket_api_requests_total{method="POST",path="/v1/predict",status="200"} 1.0' in text
    assert 'ticket_api_predictions_total{intent="card_arrival",model_version="3"} 2.0' in text
    assert 'ticket_api_human_review_total{model_version="3"} 1.0' in text
    assert 'ticket_api_model_version_info{version="3"} 1.0' in text
    assert "ticket_api_request_duration_seconds_bucket" in text


def test_confidence_histogram_records_each_prediction(client):
    predict(client, ["where is my card", "asdf qwer zxcv"])           # confidences 0.97 and 0.12
    text = client.get("/metrics").text
    assert 'ticket_api_prediction_confidence_count{model_version="3"} 2.0' in text
    assert 'ticket_api_prediction_confidence_bucket{le="0.2",model_version="3"} 1.0' in text
    assert 'ticket_api_prediction_confidence_bucket{le="1.0",model_version="3"} 2.0' in text


def test_input_length_histogram_counts_characters(client):
    predict(client, ["where is my card"])                              # 16 characters
    text = client.get("/metrics").text
    assert "ticket_api_input_chars_count 1.0" in text
    assert "ticket_api_input_chars_sum 16.0" in text


def test_series_exist_at_zero_before_any_traffic(client):
    # so human-review rate and confidence queries return 0, not "no data", on an idle service
    text = client.get("/metrics").text
    assert 'ticket_api_human_review_total{model_version="3"} 0.0' in text
    assert 'ticket_api_prediction_confidence_count{model_version="3"} 0.0' in text


def test_metrics_never_contain_message_text(client):
    predict(client, ["super private message 4111"])
    assert "super private" not in client.get("/metrics").text


def test_info_logs_never_contain_message_text(client, caplog):
    import logging
    with caplog.at_level(logging.INFO):
        predict(client, ["super private message 4111"])
    assert "super private" not in caplog.text


def test_invalid_confidence_threshold_rejected(monkeypatch):
    monkeypatch.setenv("CONFIDENCE_THRESHOLD", "1.5")
    with pytest.raises(ValueError):
        Settings.from_env()


@pytest.mark.parametrize("uri,expected", [
    ("models:/ticket-classifier@champion", ("ticket-classifier", "champion", None)),
    ("models:/ticket-classifier@challenger", ("ticket-classifier", "challenger", None)),
    ("models:/ticket-classifier/6", ("ticket-classifier", None, "6")),
])
def test_parse_model_uri(uri, expected):
    assert parse_model_uri(uri) == expected


@pytest.mark.parametrize("uri", ["", "ticket-classifier", "models:/x", "models:/x/latest", "models:/x@a/1", "runs:/abc/model"])
def test_parse_model_uri_rejects_bad_input(uri):
    with pytest.raises(ValueError):
        parse_model_uri(uri)


def test_model_uri_default_and_override(monkeypatch):
    monkeypatch.delenv("MODEL_URI", raising=False)
    assert Settings.from_env().model_uri == "models:/ticket-classifier@champion"
    monkeypatch.setenv("MODEL_URI", "models:/ticket-classifier/6")
    assert Settings.from_env().model_uri == "models:/ticket-classifier/6"
