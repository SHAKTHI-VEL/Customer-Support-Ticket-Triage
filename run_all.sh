#!/usr/bin/env bash
# Run the whole training pipeline locally, step by step.
#   ./run_all.sh            full run
#   SMOKE=1 ./run_all.sh    quick check (1 epoch on 500 examples)
set -euo pipefail

export MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-http://localhost:5000}"
OUT="${OUT:-outputs}"
RUN_ID="local-$(date +%Y%m%d-%H%M%S)"

MINILM_ARGS=()
if [[ "${SMOKE:-0}" == "1" ]]; then
  MINILM_ARGS=(--epochs 1 --max-train-samples 500 --run-name "minilm-smoke-${RUN_ID}")
  OUT="${OUT}/smoke"
  echo "SMOKE mode: quick check only"
fi

echo "==> [1/5] prepare_data"
python src/steps/prepare_data.py --output-dir data/processed --output "$OUT/prepare_data.json"

echo "==> [2/5] train_baseline"
python src/steps/train_baseline.py --output "$OUT/train_baseline.json"

echo "==> [3/5] train_minilm"
python src/steps/train_minilm.py "${MINILM_ARGS[@]}" --output "$OUT/train_minilm.json"

echo "==> [4/5] optimize_onnx"
python src/steps/optimize_onnx.py --source "$OUT/train_minilm.json" --output "$OUT/optimize_onnx.json"

echo "==> [5/5] promote"
python src/steps/promote.py --candidate "$OUT/optimize_onnx.json" --baseline "$OUT/train_baseline.json" \
  --pipeline-run-id "$RUN_ID" --output "$OUT/promote.json"

echo "==> done: $(python -c "import json; d=json.load(open('$OUT/promote.json')); print('PROMOTED' if d['promoted'] else 'not promoted', '-> version', d['candidate_version'])")"