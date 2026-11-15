"""Prometheus metrics. One registry per app so tests can create many apps without name clashes."""
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram


class Metrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter("ticket_api_requests_total", "HTTP requests",
                                ["method", "path", "status"], registry=self.registry)
        self.latency = Histogram("ticket_api_request_duration_seconds", "HTTP request latency",
                                 ["method", "path"], registry=self.registry,
                                 buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5))
        # Model-health metrics carry `model_version`, so a canary can be compared with stable on one dashboard.
        self.predictions = Counter("ticket_api_predictions_total", "Predictions by predicted intent",
                                   ["intent", "model_version"], registry=self.registry)
        self.human_review = Counter("ticket_api_human_review_total",
                                    "Predictions flagged needs_human_review", ["model_version"], registry=self.registry)
        # Without labels, the confidence distribution is the best signal that inputs or the model have shifted.
        self.confidence = Histogram("ticket_api_prediction_confidence", "Confidence of each prediction",
                                    ["model_version"], registry=self.registry,
                                    buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0))
        # Length only, never the text itself (message text is not logged or exported).
        self.input_chars = Histogram("ticket_api_input_chars", "Characters per input message", registry=self.registry,
                                     buckets=(10, 25, 50, 100, 200, 400, 700, 1000))
        self.model_info = Gauge("ticket_api_model_version_info",
                                "1 for the model version currently loaded", ["version"], registry=self.registry)

    def set_model_version(self, version: str) -> None:
        self.model_info.clear()
        self.model_info.labels(version=version).set(1)
        # Create the series at 0 so rate() and ratios work before the first flagged message ("no data" would hide it).
        self.human_review.labels(model_version=version)
        self.confidence.labels(model_version=version)
