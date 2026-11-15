#!/usr/bin/env bash
# Shared helpers for the rollout scripts. Source this file; do not run it.
set -euo pipefail

NAMESPACE="${NAMESPACE:-serving}"
MODEL_NAME="${MODEL_NAME:-ticket-classifier}"
STABLE_ISVC="ticket-classifier"
CANARY_ISVC="ticket-classifier-canary"
ROUTE="ticket-classifier"
IMAGE="${IMAGE:-ticket-triage-api:0.3.0}"
MLFLOW_PORT_FORWARD_URL="${MLFLOW_PORT_FORWARD_URL:-http://localhost:5000}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="${PYTHON:-$REPO_ROOT/notebooks/.venv/bin/python}"

log() { printf '==> %s\n' "$*"; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

# Turn "6" into models:/ticket-classifier/6 and "challenger" (or "@challenger") into models:/ticket-classifier@challenger
model_uri_for() {
  local ref="${1#@}"
  if [[ "$ref" =~ ^[0-9]+$ ]]; then echo "models:/${MODEL_NAME}/${ref}"; else echo "models:/${MODEL_NAME}@${ref}"; fi
}

# Apply the route with the given weights (stable canary)
set_weights() {
  local stable="$1" canary="$2"
  if [[ "$canary" == "0" ]]; then
    kubectl apply -f "$REPO_ROOT/infra/serving/20-httproute.yaml" >/dev/null
  else
    STABLE_WEIGHT="$stable" CANARY_WEIGHT="$canary" \
      envsubst '${STABLE_WEIGHT} ${CANARY_WEIGHT}' < "$REPO_ROOT/infra/serving/rollout/httproute-canary.yaml.tpl" | kubectl apply -f - >/dev/null
  fi
  log "route weights: stable=${stable} canary=${canary}"
}

canary_exists() { kubectl -n "$NAMESPACE" get isvc "$CANARY_ISVC" >/dev/null 2>&1; }

wait_isvc_ready() {   # <isvc> <timeout-seconds>
  kubectl -n "$NAMESPACE" wait --for=condition=Ready "isvc/$1" --timeout="${2}s" >/dev/null
}

# Version number the alias currently points to, read through the MLflow REST API.
alias_version() {     # <alias>
  "$PYTHON" -I - "$MLFLOW_PORT_FORWARD_URL" "$MODEL_NAME" "$1" <<'PY'
import sys, requests
url, name, alias = sys.argv[1:4]
r = requests.get(f"{url}/api/2.0/mlflow/registered-models/alias", params={"name": name, "alias": alias}, timeout=10)
r.raise_for_status()
print(r.json()["model_version"]["version"])
PY
}

# model_version a service reports on /ready, fetched through the API-server service proxy (no port-forward needed)
service_model_version() {   # <isvc>
  kubectl get --raw "/api/v1/namespaces/${NAMESPACE}/services/$1-predictor:80/proxy/ready" \
    | "$PYTHON" -I -c 'import json,sys; print(json.load(sys.stdin)["model_version"])'
}

set_alias() {         # <alias> <version>
  "$PYTHON" -I - "$MLFLOW_PORT_FORWARD_URL" "$MODEL_NAME" "$1" "$2" <<'PY'
import sys, requests
url, name, alias, version = sys.argv[1:5]
requests.post(f"{url}/api/2.0/mlflow/registered-models/alias",
              json={"name": name, "alias": alias, "version": version}, timeout=10).raise_for_status()
PY
}

require_mlflow() {
  curl -fsS -m 5 "$MLFLOW_PORT_FORWARD_URL/health" >/dev/null 2>&1 \
    || die "MLflow not reachable at $MLFLOW_PORT_FORWARD_URL. Run: kubectl -n mlflow port-forward svc/mlflow-mlflow 5000:5000"
}
