#!/usr/bin/env bash
# Make the canary's model version the new @champion, send 100% to it, and remove the canary.
#   scripts/rollout/promote_canary.sh [--yes]
#
# WARNING: this moves the @champion alias directly. It does NOT re-run the promotion gates in
# src/steps/promote.py; only use it for a version that passed them (or that you have compared with compare_canary.py).
#
# Order matters because stable has a single replica: canary takes 100% while stable restarts on the new champion,
# then traffic goes back to stable. No request hits a restarting pod.
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

ASSUME_YES=0; [[ "${1:-}" == "--yes" ]] && ASSUME_YES=1
canary_exists || die "no canary to promote. Run start_canary.sh first."
require_mlflow

CANARY_VERSION="$(service_model_version "$CANARY_ISVC")"
CHAMPION_VERSION="$(alias_version champion)"
STABLE_VERSION="$(service_model_version "$STABLE_ISVC")"
RESUMING=0
if [[ "$CANARY_VERSION" == "$CHAMPION_VERSION" ]]; then
  # Either nothing to do, or a previous promote moved the aliases and then stopped before stable caught up.
  [[ "$STABLE_VERSION" != "$CANARY_VERSION" ]] || die "canary v${CANARY_VERSION} is already @champion and stable serves it; nothing to promote."
  RESUMING=1
  echo "Resuming an interrupted promote: aliases already point at v${CANARY_VERSION}, stable still serves v${STABLE_VERSION}."
else
  echo "Promote: @champion v${CHAMPION_VERSION} -> v${CANARY_VERSION} (v${CHAMPION_VERSION} becomes @previous-champion)"
fi
if [[ "$ASSUME_YES" -ne 1 ]]; then
  read -r -p "Type 'promote' to continue: " answer
  [[ "$answer" == "promote" ]] || die "aborted; nothing changed."
fi

set_weights 0 100                                   # 1. canary serves everything
if [[ "$RESUMING" -eq 0 ]]; then
  set_alias previous-champion "$CHAMPION_VERSION"   # 2. move aliases (previous first, so the rollback target is never lost)
  set_alias champion "$CANARY_VERSION"
  log "aliases: @champion=v${CANARY_VERSION}, @previous-champion=v${CHAMPION_VERSION}"
fi

# 3. Stable reads the alias only at startup, so its pod must be replaced. `kubectl rollout restart` does NOT work here:
#    KServe owns the Deployment and reconciles the restart annotation away, so the pod never restarts.
#    Deleting the pod lets the Deployment recreate it; the canary carries 100% meanwhile.
log "replacing the stable pod so it loads the new @champion"
kubectl -n "$NAMESPACE" delete pod -l "serving.kserve.io/inferenceservice=${STABLE_ISVC}" --wait=true >/dev/null
NEW_STABLE_VERSION=""
for _ in $(seq 1 60); do
  NEW_STABLE_VERSION="$(service_model_version "$STABLE_ISVC" 2>/dev/null || true)"
  [[ -n "$NEW_STABLE_VERSION" ]] && break
  sleep 3
done
if [[ "$NEW_STABLE_VERSION" != "$CANARY_VERSION" ]]; then
  die "stable reports v${NEW_STABLE_VERSION:-nothing}, expected v${CANARY_VERSION}. Traffic stays on the canary; fix, then re-run this script to resume."
fi
wait_isvc_ready "$STABLE_ISVC" 120

set_weights 100 0                                   # 4. back to stable, then drop the canary
kubectl -n "$NAMESPACE" delete isvc "$CANARY_ISVC" --wait=true --timeout=120s >/dev/null
log "promoted: stable now serves v${NEW_STABLE_VERSION}; canary removed"
