#!/usr/bin/env bash
# Create the Katib Experiment from infra/katib/minilm-hpo.yaml, optionally overriding the budget.
#   scripts/katib/run_experiment.sh
#   MAX_TRIALS=4 MAX_TRAIN_SAMPLES=1000 scripts/katib/run_experiment.sh
#   NAME=minilm-hpo-2 PARALLEL=2 scripts/katib/run_experiment.sh
# Experiments are immutable: use a new NAME (or delete the old one) to run again.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
NAME="${NAME:-minilm-hpo}"
MAX_TRIALS="${MAX_TRIALS:-}" PARALLEL="${PARALLEL:-}" MAX_TRAIN_SAMPLES="${MAX_TRAIN_SAMPLES:-}" THREADS="${THREADS:-}"
NAMESPACE=kubeflow

if kubectl -n "$NAMESPACE" get experiment "$NAME" >/dev/null 2>&1; then
  echo "ERROR: experiment '$NAME' already exists. Delete it (kubectl -n $NAMESPACE delete experiment $NAME) or set NAME=<new-name>." >&2
  exit 1
fi

python3 - "$REPO_ROOT/infra/katib/minilm-hpo.yaml" "$NAME" "$MAX_TRIALS" "$PARALLEL" "$MAX_TRAIN_SAMPLES" "$THREADS" <<'PY' | kubectl apply -f -
import sys, yaml
path, name, max_trials, parallel, samples, threads = sys.argv[1:7]
exp = yaml.safe_load(open(path))
exp["metadata"]["name"] = name
if max_trials: exp["spec"]["maxTrialCount"] = int(max_trials)
# Katib rejects maxFailedTrialCount > maxTrialCount, so a small budget needs a small failure allowance too.
exp["spec"]["maxFailedTrialCount"] = min(exp["spec"]["maxFailedTrialCount"], exp["spec"]["maxTrialCount"])
if parallel:   exp["spec"]["parallelTrialCount"] = int(parallel)
args = exp["spec"]["trialTemplate"]["trialSpec"]["spec"]["template"]["spec"]["containers"][0]["args"]
def set_flag(flag, value):
    args[args.index(flag) + 1] = str(value)
if samples: set_flag("--max-train-samples", samples)
if threads: set_flag("--threads", threads)
print(yaml.safe_dump(exp, sort_keys=False))
PY
echo "Watch:  kubectl -n $NAMESPACE get trials -l katib.kubeflow.org/experiment=$NAME -w"
echo "Result: python scripts/katib/best_params.py --experiment $NAME --table"
