"""Metrics shared by every training step, so all models are compared the same way."""
import time

import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def classification_metrics(y_true, y_pred, prefix: str) -> dict:
    return {
        f"{prefix}_macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        f"{prefix}_weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        f"{prefix}_accuracy": float(accuracy_score(y_true, y_pred)),
    }


def latency_ms(predict_one, texts, n: int = 200, warmup: int = 10) -> dict:
    """Time single-message predictions. `predict_one` takes one string."""
    for t in texts[:warmup]:
        predict_one(t)
    times = []
    for t in texts[:n]:
        start = time.perf_counter()
        predict_one(t)
        times.append((time.perf_counter() - start) * 1000)
    return {
        "latency_p50_ms": float(np.percentile(times, 50)),
        "latency_p95_ms": float(np.percentile(times, 95)),
    }