"""Submit a run of the training pipeline to the local Kubeflow.

Examples:
    python submit_training.py --smoke
    python submit_training.py --epochs 6 --lr 1e-4 --batch-size 32
    # hyperparameters found by Katib (see scripts/katib/best_params.py):
    python ../scripts/katib/best_params.py | python submit_training.py --params-json -
"""
import argparse
import json
import sys

import kfp

TUNABLE = ("epochs", "lr", "batch_size")

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--host", default="http://localhost:8080")
parser.add_argument("--smoke", action="store_true", help="1 epoch on 500 examples, for a quick check")
parser.add_argument("--epochs", type=int, default=6)
parser.add_argument("--lr", type=float, default=1e-4)
parser.add_argument("--batch-size", type=int, default=32)
parser.add_argument("--dry-run", action="store_true", help="print the pipeline arguments and exit without submitting")
parser.add_argument("--params-json", help="JSON file (or - for stdin) with epochs, lr and/or batch_size; "
                                          "overrides the individual flags")
args = parser.parse_args()

hyperparameters = {"epochs": args.epochs, "lr": args.lr, "batch_size": args.batch_size}
if args.params_json:
    raw = sys.stdin.read() if args.params_json == "-" else open(args.params_json).read()
    supplied = json.loads(raw)
    unknown = set(supplied) - set(TUNABLE)
    if unknown:
        parser.error(f"unknown keys in --params-json: {sorted(unknown)} (allowed: {list(TUNABLE)})")
    hyperparameters.update({"epochs": int(supplied.get("epochs", args.epochs)),
                            "lr": float(supplied.get("lr", args.lr)),
                            "batch_size": int(supplied.get("batch_size", args.batch_size))})

arguments = {**hyperparameters, "max_train_samples": 0}
if args.smoke:
    arguments.update(epochs=1, max_train_samples=500)

if args.dry_run:
    print("Would submit with arguments:", json.dumps(arguments))
    sys.exit(0)

client = kfp.Client(host=args.host)
run = client.create_run_from_pipeline_package(
    "training_pipeline.yaml",
    arguments=arguments,
    experiment_name="ticket-triage-smoke" if args.smoke else "ticket-triage",
    run_name=("smoke" if args.smoke else "full") + f"-ep{arguments['epochs']}-bs{arguments['batch_size']}",
)
print("Hyperparameters:", {k: arguments[k] for k in TUNABLE})
print("Run ID:", run.run_id)
print("Open:   ", f"{args.host}/#/runs/details/{run.run_id}")
