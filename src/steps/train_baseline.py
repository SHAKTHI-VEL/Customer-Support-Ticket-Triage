"""Step 2: train TF-IDF + logistic regression configurations, keep the best by validation macro-F1.

Each configuration is one MLflow run. The best run is scored once on the test set.
This step does NOT register or promote; the promote step decides that.

Example:
    python src/steps/train_baseline.py --data-dir data/processed --output outputs/train_baseline.json
"""
import argparse
import json
import time
from pathlib import Path

import mlflow
import pandas as pd
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from ticket_triage.config import SEED, TRACKING_URI, setup_logging
from ticket_triage.data import load_splits
from ticket_triage.io import write_output
from ticket_triage.metrics import classification_metrics, latency_ms

log = setup_logging("train_baseline")

DEFAULT_CONFIGS = [
    {"run_name": "word-unigram", "analyzer": "word", "ngram_range": [1, 1], "min_df": 1, "sublinear_tf": False, "C": 1.0},
    {"run_name": "word-bigram", "analyzer": "word", "ngram_range": [1, 2], "min_df": 1, "sublinear_tf": False, "C": 1.0},
    {"run_name": "word-bigram-C10", "analyzer": "word", "ngram_range": [1, 2], "min_df": 1, "sublinear_tf": True, "C": 10.0},
    {"run_name": "word-bigram-C10-mindf2", "analyzer": "word", "ngram_range": [1, 2], "min_df": 2, "sublinear_tf": True, "C": 10.0},
    {"run_name": "char-2to5-C10", "analyzer": "char_wb", "ngram_range": [2, 5], "min_df": 2, "sublinear_tf": True, "C": 10.0},
]


def build_pipeline(analyzer, ngram_range, min_df, sublinear_tf, C, seed=SEED):
    tfidf = TfidfVectorizer(analyzer=analyzer, ngram_range=tuple(ngram_range), min_df=min_df,
                            sublinear_tf=sublinear_tf, lowercase=True)
    return Pipeline([
        ("features", ColumnTransformer([("tfidf", tfidf, "text")])),
        ("clf", LogisticRegression(C=C, max_iter=2000, random_state=seed)),
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--output", default="outputs/train_baseline.json")
    parser.add_argument("--configs", help="optional JSON file with a list of configurations")
    parser.add_argument("--experiment", default="banking77-baseline")
    args = parser.parse_args()

    configs = json.loads(Path(args.configs).read_text()) if args.configs else DEFAULT_CONFIGS
    train_df, val_df, test_df, _ = load_splits(Path(args.data_dir))
    log.info("Loaded train=%d val=%d test=%d", len(train_df), len(val_df), len(test_df))

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(args.experiment)
    input_example = val_df[["text"]].head(3)
    results = []

    for cfg in configs:
        params = {k: v for k, v in cfg.items() if k != "run_name"}
        with mlflow.start_run(run_name=cfg["run_name"]) as run:
            model = build_pipeline(**params)
            start = time.perf_counter()
            model.fit(train_df[["text"]], train_df["label"])
            train_time = time.perf_counter() - start

            val_metrics = classification_metrics(val_df["label"], model.predict(val_df[["text"]]), "val")
            latency = latency_ms(lambda t: model.predict(pd.DataFrame({"text": [t]})), val_df["text"].tolist())

            mlflow.log_params({**params, "ngram_range": str(params["ngram_range"]), "model_type": "tfidf_logreg"})
            mlflow.log_metrics({**val_metrics, **latency, "train_time_s": train_time})
            mlflow.set_tag("stage", "baseline")
            info = mlflow.sklearn.log_model(
                sk_model=model, name="model",
                signature=infer_signature(input_example, model.predict(input_example)),
                input_example=input_example,
            )
            results.append({"run_name": cfg["run_name"], "run_id": run.info.run_id,
                            "model_uri": info.model_uri, **val_metrics, **latency})
            log.info("%-24s val_macro_f1=%.4f p95=%.2fms", cfg["run_name"],
                     val_metrics["val_macro_f1"], latency["latency_p95_ms"])

    best = max(results, key=lambda r: r["val_macro_f1"])
    best_model = mlflow.sklearn.load_model(best["model_uri"])
    test_metrics = classification_metrics(test_df["label"], best_model.predict(test_df[["text"]]), "test")
    with mlflow.start_run(run_id=best["run_id"]):
        mlflow.log_metrics(test_metrics)
        mlflow.set_tag("selected", "true")
    log.info("Best: %s val_macro_f1=%.4f test_macro_f1=%.4f", best["run_name"],
             best["val_macro_f1"], test_metrics["test_macro_f1"])

    write_output(args.output, {
        "model_type": "tfidf_logreg",
        "run_id": best["run_id"],
        "model_uri": best["model_uri"],
        "val_macro_f1": best["val_macro_f1"],
        "test_macro_f1": test_metrics["test_macro_f1"],
        "latency_p95_ms": best["latency_p95_ms"],
    })


if __name__ == "__main__":
    main()