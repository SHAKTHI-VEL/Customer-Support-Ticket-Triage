"""Loading and saving the train/validation/test splits."""
import hashlib
import json
from pathlib import Path

import pandas as pd

SPLITS = ("train", "val", "test")
COLUMNS = ["text", "label", "intent"]


def save_splits(splits: dict, id2label: dict, output_dir: Path) -> dict:
    """Write each split as parquet plus label_map.json. Returns a manifest of row counts and hashes."""
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name in SPLITS:
        path = output_dir / f"{name}.parquet"
        splits[name][COLUMNS].to_parquet(path, index=False)
        manifest[name] = {"rows": len(splits[name]), "sha256": file_sha256(path)}

    label2id = {v: k for k, v in id2label.items()}
    with open(output_dir / "label_map.json", "w") as f:
        json.dump({"id2label": {str(k): v for k, v in id2label.items()}, "label2id": label2id}, f, indent=2)
    return manifest


def load_splits(data_dir: Path):
    """Return (train_df, val_df, test_df, id2label)."""
    frames = [pd.read_parquet(data_dir / f"{name}.parquet") for name in SPLITS]
    with open(data_dir / "label_map.json") as f:
        id2label = {int(k): v for k, v in json.load(f)["id2label"].items()}
    return (*frames, id2label)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()