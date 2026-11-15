#!/usr/bin/env bash
# Check and unit-test the alert rules with promtool, which ships inside the Prometheus image.
# The rules are read from prometheus-values.yaml, so there is one source of truth.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
POD="$(kubectl -n monitoring get pod -l app.kubernetes.io/name=prometheus,app.kubernetes.io/component=server -o jsonpath='{.items[0].metadata.name}')"
python3 - "$HERE/../prometheus-values.yaml" > /tmp/ticket-rules.yml <<'PY'
import sys, yaml
print(yaml.safe_dump(yaml.safe_load(open(sys.argv[1]))["serverFiles"]["alerting_rules.yml"]))
PY
kubectl -n monitoring exec -i "$POD" -c prometheus-server -- sh -c 'cat > /tmp/rules.yml' < /tmp/ticket-rules.yml
kubectl -n monitoring exec -i "$POD" -c prometheus-server -- sh -c 'cat > /tmp/alerts_test.yml' < "$HERE/alerts_test.yml"
kubectl -n monitoring exec "$POD" -c prometheus-server -- sh -c 'cd /tmp && promtool check rules rules.yml && promtool test rules alerts_test.yml'
