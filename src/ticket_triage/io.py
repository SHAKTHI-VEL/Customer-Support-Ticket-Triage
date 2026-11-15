"""Step outputs: each step writes a small JSON file the next step (or Kubeflow) reads."""
import json
from pathlib import Path


def write_output(path: str, payload: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        json.dump(payload, f, indent=2)


def read_output(path: str) -> dict:
    with open(path) as f:
        return json.load(f)