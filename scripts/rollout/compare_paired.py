"""Paired comparison of two deployed model versions on the SAME labelled messages.

`compare_canary.py` shows what each version does on its own random share of traffic, so a small gap is mostly luck.
This script sends every message to both services and compares the answers one by one, which is far more sensitive:

  - accuracy and macro-F1 for each version
  - the 2x2 table of who was right (both / only stable / only candidate / neither)
  - McNemar's exact test on the disagreements (p-value of "the two are equally accurate")
  - a bootstrap 95% interval for the macro-F1 difference (candidate minus stable)
  - single-request latency p50/p95 for each, measured alternately

Use the VALIDATION set to decide (the project rule is that decisions use validation metrics and test metrics are only
reported); run it on the test set afterwards if you want the numbers for a report.

Example:
    kubectl -n serving port-forward svc/ticket-classifier-predictor 8091:80 &
    kubectl -n serving port-forward svc/ticket-classifier-canary-predictor 8092:80 &
    python scripts/rollout/compare_paired.py --stable-url http://localhost:8091 --candidate-url http://localhost:8092
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score


def mcnemar_exact(only_stable_right: int, only_candidate_right: int) -> float:
    """Two-sided exact p-value. Only the messages the two versions disagree on carry information."""
    disagreements = only_stable_right + only_candidate_right
    if disagreements == 0:
        return 1.0
    return float(binomtest(min(only_stable_right, only_candidate_right), disagreements, 0.5).pvalue)


def bootstrap_f1_difference(truth, stable_pred, candidate_pred, n_boot: int = 1000, seed: int = 42):
    """95% interval for macro-F1(candidate) - macro-F1(stable), resampling messages (pairs stay together)."""
    truth, stable_pred, candidate_pred = map(np.asarray, (truth, stable_pred, candidate_pred))
    rng = np.random.default_rng(seed)
    n = len(truth)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[i] = (f1_score(truth[idx], candidate_pred[idx], average="macro")
                    - f1_score(truth[idx], stable_pred[idx], average="macro"))
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def percentile(values, q):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(q * len(ordered)) - 1)]


def predict_batches(url: str, texts: list[str], batch_size: int, timeout: float):
    session = requests.Session()
    intents, versions = [], set()
    for start in range(0, len(texts), batch_size):
        response = session.post(f"{url}/v1/predict", json={"texts": texts[start:start + batch_size]}, timeout=timeout)
        response.raise_for_status()
        body = response.json()
        versions.add(body["model_version"])
        intents += [p["intent"] for p in body["predictions"]]
    return intents, versions


def single_request_latencies(urls: dict[str, str], texts: list[str], timeout: float) -> dict[str, list[float]]:
    """Alternate between the services message by message so load and caches affect both equally."""
    sessions = {name: requests.Session() for name in urls}
    for name, url in urls.items():                       # warm-up
        for text in texts[:5]:
            sessions[name].post(f"{url}/v1/predict", json={"texts": [text]}, timeout=timeout)
    latencies = {name: [] for name in urls}
    for text in texts:
        for name, url in urls.items():
            started = time.perf_counter()
            sessions[name].post(f"{url}/v1/predict", json={"texts": [text]}, timeout=timeout).raise_for_status()
            latencies[name].append((time.perf_counter() - started) * 1000)
    return latencies


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stable-url", required=True)
    parser.add_argument("--candidate-url", required=True)
    parser.add_argument("--data", type=Path, default=Path("data/processed/val.parquet"))
    parser.add_argument("-n", "--requests", type=int, default=0, help="messages to use (0 = the whole file)")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--latency-samples", type=int, default=200)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()

    frame = pd.read_parquet(args.data)
    if args.requests:
        frame = frame.sample(n=min(args.requests, len(frame)), random_state=args.seed)
    texts, truth = frame["text"].tolist(), frame["intent"].tolist()

    stable_pred, stable_versions = predict_batches(args.stable_url, texts, args.batch_size, args.timeout)
    candidate_pred, candidate_versions = predict_batches(args.candidate_url, texts, args.batch_size, args.timeout)
    if stable_versions == candidate_versions:
        sys.exit(f"both services report model version {sorted(stable_versions)}; nothing to compare")

    stable_right = np.array([p == t for p, t in zip(stable_pred, truth)])
    candidate_right = np.array([p == t for p, t in zip(candidate_pred, truth)])
    both, neither = int((stable_right & candidate_right).sum()), int((~stable_right & ~candidate_right).sum())
    only_stable, only_candidate = int((stable_right & ~candidate_right).sum()), int((~stable_right & candidate_right).sum())

    stable_f1 = f1_score(truth, stable_pred, average="macro")
    candidate_f1 = f1_score(truth, candidate_pred, average="macro")
    low, high = bootstrap_f1_difference(truth, stable_pred, candidate_pred, args.bootstrap, args.seed)
    p_value = mcnemar_exact(only_stable, only_candidate)

    latencies = single_request_latencies({"stable": args.stable_url, "candidate": args.candidate_url},
                                         texts[:args.latency_samples], args.timeout)

    sv, cv = ",".join(sorted(stable_versions)), ",".join(sorted(candidate_versions))
    print(f"{len(texts)} messages from {args.data}, each sent to both versions\n")
    print(f"{'':<12}{'version':>8}{'accuracy':>10}{'macro-F1':>10}{'p50 ms':>9}{'p95 ms':>9}")
    for name, version, pred, f1 in (("stable", sv, stable_pred, stable_f1), ("candidate", cv, candidate_pred, candidate_f1)):
        lat = latencies[name]
        print(f"{name:<12}{'v' + version:>8}{accuracy_score(truth, pred):>10.4f}{f1:>10.4f}"
              f"{percentile(lat, 0.5):>9.1f}{percentile(lat, 0.95):>9.1f}")
    print(f"\nwho was right:  both {both} | only stable {only_stable} | only candidate {only_candidate} | neither {neither}")
    print(f"macro-F1 difference (candidate - stable): {candidate_f1 - stable_f1:+.4f}   95% bootstrap interval [{low:+.4f}, {high:+.4f}]")
    print(f"McNemar exact test on the {only_stable + only_candidate} disagreements: p = {p_value:.3f}")
    verdict = ("the difference is unlikely to be chance (p < 0.05)" if p_value < 0.05
               else "no evidence of a real difference (p >= 0.05)")
    print(f"=> {verdict}")

    if args.json_out:
        args.json_out.write_text(json.dumps({
            "data": str(args.data), "messages": len(texts), "stable_version": sv, "candidate_version": cv,
            "stable_macro_f1": stable_f1, "candidate_macro_f1": candidate_f1,
            "f1_difference": candidate_f1 - stable_f1, "f1_difference_ci95": [low, high],
            "both_right": both, "only_stable_right": only_stable, "only_candidate_right": only_candidate,
            "neither_right": neither, "mcnemar_p": p_value,
            "latency_p95_ms": {k: percentile(v, 0.95) for k, v in latencies.items()}}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
