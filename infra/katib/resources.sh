#!/usr/bin/env bash
# The upstream Katib v0.19.0 manifest sets no requests/limits. Measured usage: mysql ~400 MiB, controller ~17, ui ~6, db-manager ~3.
# Re-run after re-applying infra/katib/katib-standalone-v0.19.0.yaml (which resets them).
set -euo pipefail
kubectl -n kubeflow set resources deploy/katib-mysql       --requests=cpu=100m,memory=384Mi --limits=cpu=500m,memory=768Mi
kubectl -n kubeflow set resources deploy/katib-controller  --requests=cpu=50m,memory=64Mi   --limits=cpu=500m,memory=256Mi
kubectl -n kubeflow set resources deploy/katib-db-manager  --requests=cpu=20m,memory=32Mi   --limits=cpu=250m,memory=128Mi
kubectl -n kubeflow set resources deploy/katib-ui          --requests=cpu=20m,memory=32Mi   --limits=cpu=250m,memory=128Mi
