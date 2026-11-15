#!/usr/bin/env bash
# Keep MLflow reachable at http://localhost:5000. A bare `kubectl port-forward` dies on long-lived or idle connections
# (it ended a 36-minute training run's metric logging); this restarts it within a second.
#   setsid nohup scripts/mlflow_port_forward.sh >/dev/null 2>&1 &
# Stop it with: kill <pid of this script>, then kill the `kubectl` child.
while true; do
  kubectl -n mlflow port-forward svc/mlflow-mlflow 5000:5000 >/dev/null 2>&1
  sleep 1
done
