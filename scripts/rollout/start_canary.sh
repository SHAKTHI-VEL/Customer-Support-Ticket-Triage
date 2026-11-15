#!/usr/bin/env bash
# Deploy a canary model next to the stable one and send it a small share of traffic.
#   scripts/rollout/start_canary.sh <version|alias> [percent=10]
#   scripts/rollout/start_canary.sh 6          # explicit version
#   scripts/rollout/start_canary.sh challenger # the @challenger alias
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

[[ $# -ge 1 ]] || die "usage: $0 <version|alias> [percent=10]"
REF="$1"; PERCENT="${2:-10}"
[[ "$PERCENT" =~ ^[0-9]+$ && "$PERCENT" -ge 1 && "$PERCENT" -le 50 ]] || die "percent must be an integer from 1 to 50"
canary_exists && die "a canary already exists. Run scripts/rollout/rollback.sh (or promote_canary.sh) first."
kubectl -n "$NAMESPACE" get httproute "$ROUTE" >/dev/null 2>&1 \
  || die "route '$ROUTE' not found. Apply infra/serving/20-httproute.yaml (and infra/gateway/) first."

MODEL_URI="$(model_uri_for "$REF")"
log "deploying canary ${CANARY_ISVC} with MODEL_URI=${MODEL_URI}, image ${IMAGE}"
MODEL_URI="$MODEL_URI" IMAGE="$IMAGE" envsubst '${MODEL_URI} ${IMAGE}' \
  < "$REPO_ROOT/infra/serving/rollout/canary-inferenceservice.yaml.tpl" | kubectl apply -f - >/dev/null

# Traffic is only shifted once the canary is Ready, so a bad version (wrong number, load error) never sees users.
log "waiting for the canary to become Ready (model download + load)"
if ! wait_isvc_ready "$CANARY_ISVC" 300; then
  kubectl -n "$NAMESPACE" delete isvc "$CANARY_ISVC" --wait=false >/dev/null || true
  die "canary did not become Ready; removed it. Traffic is unchanged (100% stable)."
fi

CANARY_VERSION="$(service_model_version "$CANARY_ISVC")"
STABLE_VERSION="$(service_model_version "$STABLE_ISVC")"
set_weights "$((100 - PERCENT))" "$PERCENT"
log "canary is serving model v${CANARY_VERSION}; stable is serving v${STABLE_VERSION}"
