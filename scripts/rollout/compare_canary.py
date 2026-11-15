"""Compare model versions behind the router using labelled test messages.

Sends N single-text requests (one per request, so the gateway's per-request weighting applies) through the router,
reads `model_version` from each response, and reports per version: requests, accuracy (with a 95% interval),
latency p50/p95 and error rate.

Example:
    kubectl -n envoy-gateway-system port-forward svc/<gateway-svc> 8082:80 &
    python scripts/rollout/compare_canary.py --url http://localhost:8082 -n 1000
"""
import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd
import requests

UNATTRIBUTED = "(error: no version)"   # failed requests carry no model_version


def wilson_interval(correct: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for an accuracy measured on `total` samples; wide when `total` is small."""
    if total == 0:
        return 0.0, 0.0
    p = correct / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def percentile(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(q * len(ordered)) - 1)]


def run(url: str, data_path: Path, n: int, seed: int, timeout: float) -> dict[str, dict]:
    frame = pd.read_parquet(data_path)
    sample = frame.sample(n=min(n, len(frame)), random_state=seed)
    stats: dict[str, dict] = defaultdict(lambda: {"requests": 0, "correct": 0, "errors": 0, "latencies_ms": []})
    session = requests.Session()
    for text, truth in zip(sample["text"], sample["intent"]):
        started = time.perf_counter()
        version = UNATTRIBUTED
        try:
            response = session.post(f"{url}/v1/predict", json={"texts": [text]}, timeout=timeout)
            elapsed_ms = (time.perf_counter() - started) * 1000
            if response.status_code == 200:
                body = response.json()
                version = f"v{body['model_version']}"
                entry = stats[version]
                entry["requests"] += 1
                entry["latencies_ms"].append(elapsed_ms)
                entry["correct"] += int(body["predictions"][0]["intent"] == truth)
                continue
            error = True
        except (requests.RequestException, ValueError, KeyError):
            elapsed_ms = (time.perf_counter() - started) * 1000
            error = True
        entry = stats[version]
        entry["requests"] += 1
        entry["errors"] += int(error)
        entry["latencies_ms"].append(elapsed_ms)
    return dict(stats)


def render(stats: dict[str, dict]) -> str:
    total = sum(s["requests"] for s in stats.values())
    lines = [f"{total} requests through the router", "",
             f"{'version':<20}{'requests':>9}{'share':>8}{'accuracy':>10}{'95% interval':>17}{'p50 ms':>9}{'p95 ms':>9}{'errors':>8}{'error rate':>12}"]
    for version in sorted(stats):
        s = stats[version]
        answered = s["requests"] - s["errors"]
        low, high = wilson_interval(s["correct"], answered)
        accuracy = f"{s['correct'] / answered:.3f}" if answered else "n/a"
        interval = f"[{low:.3f}, {high:.3f}]" if answered else ""
        lines.append(f"{version:<20}{s['requests']:>9}{s['requests'] / total:>8.1%}{accuracy:>10}{interval:>17}"
                     f"{percentile(s['latencies_ms'], 0.5):>9.1f}{percentile(s['latencies_ms'], 0.95):>9.1f}"
                     f"{s['errors']:>8}{s['errors'] / s['requests']:>12.1%}")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://localhost:8082", help="router (gateway) base URL")
    parser.add_argument("--data", type=Path, default=Path("data/processed/test.parquet"))
    parser.add_argument("-n", "--requests", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--json-out", type=Path, help="also write the raw statistics as JSON")
    args = parser.parse_args()

    stats = run(args.url, args.data, args.requests, args.seed, args.timeout)
    print(render(stats))
    print("\nNote: accuracy is measured on whichever requests each version happened to receive, so a small canary share "
          "gives a wide interval. Treat differences inside the interval as noise.")
    if args.json_out:
        args.json_out.write_text(json.dumps({v: {k: val for k, val in s.items() if k != "latencies_ms"} |
                                             {"p95_ms": percentile(s["latencies_ms"], 0.95)}
                                             for v, s in stats.items()}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
