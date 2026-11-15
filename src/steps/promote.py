"""Step 5: decide whether the new serving model replaces the current @champion.

Reads the outputs of train_baseline, train_minilm and optimize_onnx, applies the quality gates,
registers the candidate in the MLflow Model Registry and moves the aliases:
  - passes every gate  -> @champion (the old champion becomes @previous-champion)
  - fails any gate     -> @challenger (the champion is unchanged)
Every decision is logged as an MLflow run, so there is an audit trail.

Example:
    python src/steps/promote.py --output outputs/promote.json
"""
import argparse
import sys

import mlflow
import pandas as pd
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from ticket_triage.config import MODEL_NAME, TRACKING_URI, setup_logging
from ticket_triage.io import read_output, write_output

log = setup_logging("promote")
SERVING_COLUMNS = {"label_id", "label", "score"}


def get_champion(client, name):
    """Return (version, val_macro_f1) of the current champion, or (None, None) if there is none."""
    try:
        mv = client.get_model_version_by_alias(name, "champion")
    except MlflowException:
        return None, None
    val_f1 = client.get_run(mv.run_id).data.metrics.get("val_macro_f1") if mv.run_id else None
    if val_f1 is None and "val_macro_f1" in mv.tags:
        val_f1 = float(mv.tags["val_macro_f1"])
    return mv, val_f1


def check_serving_contract(model_uri):
    """The model must load and return label_id, label and score for a DataFrame with a 'text' column."""
    try:
        out = mlflow.pyfunc.load_model(model_uri).predict(pd.DataFrame({"text": ["Where is my card?"]}))
        missing = SERVING_COLUMNS - set(getattr(out, "columns", []))
        return (not missing), (f"missing columns {sorted(missing)}" if missing else "ok")
    except Exception as e:  # any load/predict failure fails the gate
        return False, f"load/predict failed: {e}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--candidate", default="outputs/optimize_onnx.json", help="serving model to evaluate")
    parser.add_argument("--baseline", default="outputs/train_baseline.json")
    parser.add_argument("--output", default="outputs/promote.json")
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--min-gain-over-baseline", type=float, default=0.01)
    parser.add_argument("--min-gain-over-champion", type=float, default=0.0)
    parser.add_argument("--max-quantization-drop", type=float, default=0.01)
    parser.add_argument("--min-speedup", type=float, default=1.2)
    parser.add_argument("--max-p95-ms", type=float, default=50.0)
    parser.add_argument("--pipeline-run-id", default="local", help="identifier of the pipeline run, for traceability")
    parser.add_argument("--experiment", default="banking77-promotion")
    parser.add_argument("--fail-if-not-promoted", action="store_true", help="exit with code 1 when a gate fails")
    args = parser.parse_args()

    cand = read_output(args.candidate)
    base = read_output(args.baseline)

    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()
    champ_mv, champ_f1 = get_champion(client, args.model_name)

    contract_ok, contract_msg = check_serving_contract(cand["model_uri"])
    gates = {
        "beats_baseline": cand["val_macro_f1"] - base["val_macro_f1"] >= args.min_gain_over_baseline,
        "beats_champion": champ_f1 is None or cand["val_macro_f1"] - champ_f1 >= args.min_gain_over_champion,
        "quantization_ok": cand.get("f1_drop_vs_pytorch", 0.0) <= args.max_quantization_drop
                           and cand.get("speedup_vs_pytorch", float("inf")) >= args.min_speedup,
        "latency_ok": cand["latency_p95_ms"] <= args.max_p95_ms,
        "serving_contract_ok": contract_ok,
    }
    promoted = all(gates.values())

    for name, ok in gates.items():
        log.info("%-20s %s", name, "PASS" if ok else "FAIL")
    log.info("candidate val_macro_f1=%.4f | baseline=%.4f | champion=%s (v%s) | serving contract: %s",
             cand["val_macro_f1"], base["val_macro_f1"],
             f"{champ_f1:.4f}" if champ_f1 is not None else "none",
             champ_mv.version if champ_mv else "-", contract_msg)

    # Register the candidate whatever the outcome, so every pipeline result is versioned
    mv = mlflow.register_model(cand["model_uri"], args.model_name)
    tags = {
        "model_type": cand["model_type"],
        "val_macro_f1": f"{cand['val_macro_f1']:.4f}",
        "test_macro_f1": f"{cand['test_macro_f1']:.4f}",
        "latency_p95_ms": f"{cand['latency_p95_ms']:.2f}",
        "source_model_uri": cand.get("source_model_uri", ""),
        "pipeline_run_id": args.pipeline_run_id,
        "promoted": str(promoted).lower(),
    }
    for k, v in tags.items():
        client.set_model_version_tag(args.model_name, mv.version, k, v)

    if promoted:
        if champ_mv:
            client.set_registered_model_alias(args.model_name, "previous-champion", champ_mv.version)
        client.set_registered_model_alias(args.model_name, "champion", mv.version)
        log.info("PROMOTED: version %s is now @champion", mv.version)
    else:
        client.set_registered_model_alias(args.model_name, "challenger", mv.version)
        log.info("NOT promoted: version %s is @challenger; @champion unchanged", mv.version)

    # Audit trail: one MLflow run per decision
    mlflow.set_experiment(args.experiment)
    with mlflow.start_run(run_name=f"promotion-v{mv.version}"):
        mlflow.log_params({"candidate_model_uri": cand["model_uri"], "candidate_version": mv.version,
                           "previous_champion_version": champ_mv.version if champ_mv else "none",
                           "pipeline_run_id": args.pipeline_run_id,
                           "min_gain_over_baseline": args.min_gain_over_baseline,
                           "min_gain_over_champion": args.min_gain_over_champion,
                           "max_quantization_drop": args.max_quantization_drop,
                           "min_speedup": args.min_speedup, "max_p95_ms": args.max_p95_ms})
        mlflow.log_metrics({"candidate_val_macro_f1": cand["val_macro_f1"],
                            "baseline_val_macro_f1": base["val_macro_f1"],
                            **({"champion_val_macro_f1": champ_f1} if champ_f1 is not None else {}),
                            **{f"gate_{k}": float(v) for k, v in gates.items()},
                            "promoted": float(promoted)})
        mlflow.set_tag("decision", "promoted" if promoted else "rejected")

    write_output(args.output, {
        "promoted": promoted,
        "candidate_version": mv.version,
        "champion_version": mv.version if promoted else (champ_mv.version if champ_mv else None),
        "gates": gates,
        "serving_contract": contract_msg,
    })

    if args.fail_if_not_promoted and not promoted:
        sys.exit(1)


if __name__ == "__main__":
    main()