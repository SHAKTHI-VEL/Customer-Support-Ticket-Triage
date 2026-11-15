"""Step 3: fine-tune MiniLM for intent classification and log it to MLflow.

The best epoch (by validation macro-F1) is kept, scored once on the test set,
and logged as an MLflow Transformers model. This step does NOT register or promote.

Example:
    python src/steps/train_minilm.py --data-dir data/processed --output outputs/train_minilm.json
    # quick check on a small subset:
    python src/steps/train_minilm.py --epochs 1 --max-train-samples 500 --output outputs/train_minilm_smoke.json
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
import mlflow
from datasets import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    pipeline,
)

from ticket_triage.config import SEED, TRACKING_URI, setup_logging
from ticket_triage.data import load_splits
from ticket_triage.io import write_output
from ticket_triage.metrics import classification_metrics, latency_ms

log = setup_logging("train_minilm")


def to_dataset(df, tokenizer, max_length):
    ds = Dataset.from_pandas(df[["text", "label"]], preserve_index=False)
    return ds.map(lambda b: tokenizer(b["text"], truncation=True, max_length=max_length),
                  batched=True, remove_columns=["text"])


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    m = classification_metrics(labels, preds, "x")
    return {"macro_f1": m["x_macro_f1"], "accuracy": m["x_accuracy"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--output", default="outputs/train_minilm.json")
    parser.add_argument("--checkpoint", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-train-samples", type=int, default=None, help="use a subset for quick checks")
    parser.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--work-dir", default="models/checkpoints")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--experiment", default="banking77-minilm")
    parser.add_argument("--tuning", action="store_true",
                        help="hyperparameter-search mode: score on validation only (no test set, latency benchmark "
                             "or model upload) and tag the run as tuning")
    args = parser.parse_args()

    torch.manual_seed(SEED)
    torch.set_num_threads(args.threads)
    run_name = args.run_name or f"minilm-lr{args.lr:g}-ep{args.epochs}"

    train_df, val_df, test_df, id2label = load_splits(Path(args.data_dir))
    if args.max_train_samples:
        train_df = train_df.sample(n=min(args.max_train_samples, len(train_df)), random_state=SEED)
    log.info("train=%d val=%d test=%d labels=%d", len(train_df), len(val_df), len(test_df), len(id2label))

    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    train_ds = to_dataset(train_df, tokenizer, args.max_length)
    val_ds = to_dataset(val_df, tokenizer, args.max_length)
    test_ds = to_dataset(test_df, tokenizer, args.max_length)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.checkpoint, num_labels=len(id2label),
        id2label=id2label, label2id={v: k for k, v in id2label.items()},
    )
    n_params = sum(p.numel() for p in model.parameters())

    total_steps = int(np.ceil(len(train_ds) / args.batch_size)) * args.epochs
    training_args = TrainingArguments(
        output_dir=str(Path(args.work_dir) / run_name),
        run_name=run_name,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=64,
        weight_decay=0.01,
        warmup_steps=int(0.1 * total_steps),
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=1,
        logging_steps=50,
        report_to="mlflow",
        use_cpu=True,
        seed=SEED,
        dataloader_num_workers=0,
    )

    os.environ["MLFLOW_TRACKING_URI"] = TRACKING_URI      # read by the Trainer's MLflow callback
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(args.experiment)

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tag("stage", "tuning" if args.tuning else "challenger")
        mlflow.log_params({"model_type": "minilm_finetune", "checkpoint": args.checkpoint,
                           "max_length": args.max_length, "n_params_m": round(n_params / 1e6, 1),
                           "torch_threads": args.threads, "train_rows": len(train_df),
                           "lr": args.lr, "epochs": args.epochs, "batch_size": args.batch_size})

        trainer = Trainer(
            model=model, args=training_args,
            train_dataset=train_ds, eval_dataset=val_ds,
            data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
            processing_class=tokenizer, compute_metrics=compute_metrics,
        )
        start = time.perf_counter()
        trainer.train()
        train_time = time.perf_counter() - start

        val_out = trainer.evaluate()
        if args.tuning:
            # Validation only: the test set is never used to pick hyperparameters.
            mlflow.log_metrics({"val_macro_f1": val_out["eval_macro_f1"], "val_accuracy": val_out["eval_accuracy"],
                                "train_time_s": train_time})
            info = None
        else:
            test_out = trainer.predict(test_ds)
            test_metrics = classification_metrics(test_df["label"].to_numpy(),
                                                  np.argmax(test_out.predictions, axis=-1), "test")

            clf = pipeline("text-classification", model=trainer.model, tokenizer=tokenizer, device=-1)
            latency = latency_ms(lambda t: clf(t, truncation=True, max_length=args.max_length),
                                 val_df["text"].tolist())

            final_dir = Path(args.work_dir) / f"{run_name}-final"
            trainer.save_model(str(final_dir))
            size_mb = sum(f.stat().st_size for f in final_dir.rglob("*") if f.is_file()) / 1e6

            mlflow.log_metrics({
                "val_macro_f1": val_out["eval_macro_f1"], "val_accuracy": val_out["eval_accuracy"],
                **test_metrics, **latency, "train_time_s": train_time, "model_size_mb": size_mb,
            })
            info = mlflow.transformers.log_model(
                transformers_model=clf, name="model", task="text-classification",
                input_example=["I still haven't received my new card"],
                pip_requirements=["mlflow", "transformers", "torch"],   # avoids the torchvision lookup
            )

    if args.tuning:
        log.info("tuning run done: val_macro_f1=%.4f train=%.1fmin", val_out["eval_macro_f1"], train_time / 60)
        result = {"model_type": "minilm_finetune", "run_id": run.info.run_id, "tuning": True,
                  "val_macro_f1": val_out["eval_macro_f1"], "max_length": args.max_length}
    else:
        log.info("val_macro_f1=%.4f test_macro_f1=%.4f p95=%.1fms train=%.1fmin",
                 val_out["eval_macro_f1"], test_metrics["test_macro_f1"], latency["latency_p95_ms"], train_time / 60)
        result = {
            "model_type": "minilm_finetune",
            "run_id": run.info.run_id,
            "model_uri": info.model_uri,
            "val_macro_f1": val_out["eval_macro_f1"],
            "test_macro_f1": test_metrics["test_macro_f1"],
            "latency_p95_ms": latency["latency_p95_ms"],
            "model_size_mb": size_mb,
            "max_length": args.max_length,
        }

    # Stable contract for Katib's StdOut metrics collector (infra/katib/minilm-hpo.yaml filters on exactly this).
    # Printed to stdout on purpose: Python logging writes to stderr.
    print(f"val_macro_f1={val_out['eval_macro_f1']:.6f}", flush=True)
    write_output(args.output, result)


if __name__ == "__main__":
    main()