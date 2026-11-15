"""Step 1: download Banking77, create a stratified validation split, save all splits.

Example:
    python src/steps/prepare_data.py --output-dir data/processed --output outputs/prepare_data.json
"""
import argparse
from pathlib import Path

import mlflow
from datasets import load_dataset
from sklearn.model_selection import train_test_split

from ticket_triage.config import SEED, TRACKING_URI, setup_logging
from ticket_triage.data import save_splits
from ticket_triage.io import write_output

log = setup_logging("prepare_data")


def load_banking77():
    try:
        return load_dataset("PolyAI/banking77")
    except Exception as e:  # newer `datasets` versions don't run loading scripts
        log.warning("Falling back to the parquet version of the dataset: %s", e)
        return load_dataset("PolyAI/banking77", revision="refs/convert/parquet")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", default="data/processed")
    parser.add_argument("--output", default="outputs/prepare_data.json", help="JSON file describing this step's result")
    parser.add_argument("--val-size", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--experiment", default="banking77-data")
    args = parser.parse_args()

    ds = load_banking77()
    id2label = dict(enumerate(ds["train"].features["label"].names))

    train_full = ds["train"].to_pandas()
    test_df = ds["test"].to_pandas()
    for df in (train_full, test_df):
        df["intent"] = df["label"].map(id2label)

    train_df, val_df = train_test_split(
        train_full, test_size=args.val_size, stratify=train_full["label"], random_state=args.seed
    )
    splits = {"train": train_df, "val": val_df, "test": test_df}
    output_dir = Path(args.output_dir)
    manifest = save_splits(splits, id2label, output_dir)
    log.info("Saved splits to %s: %s", output_dir, {k: v["rows"] for k, v in manifest.items()})

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(args.experiment)
    with mlflow.start_run(run_name="prepare-data") as run:
        mlflow.log_params({"dataset": "PolyAI/banking77", "seed": args.seed, "val_size": args.val_size,
                           "n_classes": len(id2label)})
        mlflow.log_metrics({f"n_{k}": v["rows"] for k, v in manifest.items()})
        mlflow.set_tags({f"sha256_{k}": v["sha256"] for k, v in manifest.items()})
        mlflow.log_artifact(str(output_dir / "label_map.json"))

    write_output(args.output, {"data_dir": str(output_dir), "manifest": manifest, "mlflow_run_id": run.info.run_id})


if __name__ == "__main__":
    main()