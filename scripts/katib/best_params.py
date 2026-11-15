"""Print the best trial of a Katib Experiment as JSON for pipelines/submit_training.py.

    python scripts/katib/best_params.py                      # {"lr": ..., "epochs": ..., "batch_size": ...}
    python scripts/katib/best_params.py --table              # also print every trial to stderr
    python scripts/katib/best_params.py | python pipelines/submit_training.py --params-json -

Uses only `kubectl` (no extra Python packages). The best trial is the one with the highest objective value;
it is cross-checked against Katib's own `currentOptimalTrial`.
"""
import argparse
import json
import subprocess
import sys

# Katib parameter name -> argument name used by pipelines/submit_training.py
PARAMETER_MAP = {"learning_rate": "lr", "epochs": "epochs", "batch_size": "batch_size"}
CASTS = {"lr": float, "epochs": int, "batch_size": int}


def kubectl_json(*args: str) -> dict:
    result = subprocess.run(["kubectl", *args, "-o", "json"], capture_output=True, text=True, check=False)
    if result.returncode != 0:
        sys.exit(f"kubectl failed: {result.stderr.strip()}")
    return json.loads(result.stdout)


def objective_value(trial: dict, metric: str) -> float | None:
    for entry in trial.get("status", {}).get("observation", {}).get("metrics", []):
        if entry["name"] == metric:
            # `latest` is what Katib optimizes by default; "unavailable" means the collector found nothing.
            try:
                return float(entry["latest"])
            except (KeyError, ValueError):
                return None
    return None


def trial_state(trial: dict) -> str:
    # Katib keeps the history of conditions; the true one that was added last describes the trial now.
    for condition in reversed(trial.get("status", {}).get("conditions", [])):
        if condition.get("status") == "True":
            return condition["type"]
    return "Unknown"


def assignments(trial: dict) -> dict:
    raw = {a["name"]: a["value"] for a in trial.get("spec", {}).get("parameterAssignments", [])}
    return {PARAMETER_MAP[name]: CASTS[PARAMETER_MAP[name]](value) for name, value in raw.items() if name in PARAMETER_MAP}


def collect(experiment: dict, trials: list[dict]) -> list[dict]:
    metric = experiment["spec"]["objective"]["objectiveMetricName"]
    rows = []
    for trial in trials:
        rows.append({"trial": trial["metadata"]["name"], "state": trial_state(trial),
                     "objective": objective_value(trial, metric), **assignments(trial)})
    return rows


def best_row(rows: list[dict]) -> dict:
    scored = [r for r in rows if r["state"] == "Succeeded" and r["objective"] is not None]
    if not scored:
        sys.exit("no succeeded trial with a metric yet")
    return max(scored, key=lambda r: r["objective"])


def render_table(rows: list[dict], metric: str, best_name: str) -> str:
    header = f"{'trial':<28}{'state':<11}{metric:>14}{'lr':>12}{'epochs':>8}{'batch':>7}"
    lines = [header, "-" * len(header)]
    for r in sorted(rows, key=lambda r: (r["objective"] is None, -(r["objective"] or 0))):
        value = f"{r['objective']:.4f}" if r["objective"] is not None else "n/a"
        mark = "  <- best" if r["trial"] == best_name else ""
        lines.append(f"{r['trial']:<28}{r['state']:<11}{value:>14}{r.get('lr', float('nan')):>12.2e}"
                     f"{r.get('epochs', 0):>8}{r.get('batch_size', 0):>7}{mark}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", default="minilm-hpo")
    parser.add_argument("--namespace", default="kubeflow")
    parser.add_argument("--table", action="store_true", help="print all trials to stderr")
    args = parser.parse_args()

    experiment = kubectl_json("-n", args.namespace, "get", "experiment", args.experiment)
    trials = kubectl_json("-n", args.namespace, "get", "trials", "-l",
                          f"katib.kubeflow.org/experiment={args.experiment}")["items"]
    rows = collect(experiment, trials)
    best = best_row(rows)
    metric = experiment["spec"]["objective"]["objectiveMetricName"]

    katib_best = experiment.get("status", {}).get("currentOptimalTrial", {}).get("bestTrialName")
    if katib_best and katib_best != best["trial"]:
        print(f"warning: Katib reports {katib_best} as optimal but {best['trial']} has the highest {metric}; "
              f"using the highest value", file=sys.stderr)
    if args.table:
        print(render_table(rows, metric, best["trial"]), file=sys.stderr)
    if experiment.get("status", {}).get("completionTime") is None:
        print("note: the experiment is still running; this is the best trial so far", file=sys.stderr)

    print(json.dumps({key: best[key] for key in PARAMETER_MAP.values()}))


if __name__ == "__main__":
    main()
