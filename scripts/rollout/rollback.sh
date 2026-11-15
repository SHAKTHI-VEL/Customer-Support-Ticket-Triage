#!/usr/bin/env bash
# Send 100% of traffic back to stable and remove the canary. MLflow aliases are NOT touched.
#   scripts/rollout/rollback.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

# Route first, then delete, so no request is ever sent to a pod that is going away.
set_weights 100 0
if canary_exists; then
  kubectl -n "$NAMESPACE" delete isvc "$CANARY_ISVC" --wait=true --timeout=120s >/dev/null
  log "canary removed"
else
  log "no canary found (nothing to remove)"
fi
log "stable v$(service_model_version "$STABLE_ISVC") receives 100% of traffic; aliases unchanged"
