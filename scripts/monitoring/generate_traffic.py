"""Send steady, realistic traffic to the serving API so the dashboards and alerts have something to show.

Messages come from data/processed/test.parquet (real banking questions). `--gibberish-share` replaces that share of
messages with random letter strings, which the model answers with low confidence: use it to push the human-review rate
up and fire the TicketApiHumanReviewSpike alert.

    python scripts/monitoring/generate_traffic.py --url http://localhost:8082 --rate 5 --seconds 300
    python scripts/monitoring/generate_traffic.py --url http://localhost:8082 --rate 5 --seconds 900 --gibberish-share 0.6
"""
import argparse
import random
import string
import sys
import time
from collections import Counter
from pathlib import Path

import pandas as pd
import requests


def gibberish(rng: random.Random) -> str:
    words = ["".join(rng.choices(string.ascii_lowercase, k=rng.randint(3, 8))) for _ in range(rng.randint(2, 5))]
    return " ".join(words)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://localhost:8082")
    parser.add_argument("--rate", type=float, default=5.0, help="requests per second")
    parser.add_argument("--seconds", type=float, default=300.0)
    parser.add_argument("--gibberish-share", type=float, default=0.0, help="0 to 1")
    parser.add_argument("--max-batch", type=int, default=3, help="messages per request, 1 to this")
    parser.add_argument("--data", type=Path, default=Path("data/processed/test.parquet"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    texts = pd.read_parquet(args.data)["text"].tolist()
    session = requests.Session()
    sent, outcomes, versions = 0, Counter(), Counter()
    interval, end = 1.0 / args.rate, time.monotonic() + args.seconds
    next_send = time.monotonic()
    while time.monotonic() < end:
        batch = [gibberish(rng) if rng.random() < args.gibberish_share else rng.choice(texts)
                 for _ in range(rng.randint(1, args.max_batch))]
        try:
            response = session.post(f"{args.url}/v1/predict", json={"texts": batch}, timeout=10)
            outcomes[response.status_code] += 1
            if response.status_code == 200:
                versions["v" + response.json()["model_version"]] += 1
        except requests.RequestException:
            outcomes["connection error"] += 1
        sent += 1
        next_send += interval
        time.sleep(max(0.0, next_send - time.monotonic()))
    print(f"sent {sent} requests: {dict(outcomes)}; answered by {dict(versions)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
