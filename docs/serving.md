# Serving the `@champion` model

An HTTP API (FastAPI) that serves whatever model version the MLflow registry alias
`models:/ticket-classifier@champion` points to. It runs on the kind cluster as a KServe
`InferenceService` in the `serving` namespace.

## Request / response

`POST /v1/predict`

```json
{"texts": ["I still have not received my new card", "asdf qwer zxcv"]}
```

- `texts`: 1 to 64 strings, each 1 to 1000 characters and not blank. Anything else returns **422**.
  The 422 body lists which field failed but never echoes the text back.

```json
{
  "model_version": "3",
  "predictions": [
    {"text": "I still have not received my new card", "intent": "card_arrival", "confidence": 0.838, "needs_human_review": false},
    {"text": "asdf qwer zxcv", "intent": "beneficiary_not_allowed", "confidence": 0.3875, "needs_human_review": true}
  ]
}
```

- `confidence` is the softmax probability of the predicted intent (0 to 1).
- `needs_human_review` is `confidence < CONFIDENCE_THRESHOLD` (default `0.5`, set in the manifest). A confidence
  exactly equal to the threshold does not need review. Low confidence is how the API flags gibberish and
  off-topic messages, since the model has no "none of the above" class.
- Predictions are returned in the same order as `texts`.

| Endpoint | Purpose | Status |
|---|---|---|
| `GET /health` | Liveness: the process is up (independent of MLflow) | always 200 |
| `GET /ready` | Readiness: model loaded | 503 until loaded, then 200 with `model_version` |
| `GET /metrics` | Prometheus metrics | 200 |

Metrics (see `src/api/metrics.py`; scraped by Prometheus, see `docs/monitoring.md`):

| Metric | Labels | Meaning |
|---|---|---|
| `ticket_api_requests_total` | `method, path, status` | HTTP requests (templated path, so bounded) |
| `ticket_api_request_duration_seconds` | `method, path` | whole-request latency histogram |
| `ticket_api_predictions_total` | `intent, model_version` | predictions by predicted intent |
| `ticket_api_human_review_total` | `model_version` | predictions below the confidence threshold |
| `ticket_api_prediction_confidence` | `model_version` | histogram of each prediction's confidence |
| `ticket_api_input_chars` | none | histogram of characters per message (length only, never the text) |
| `ticket_api_model_version_info` | `version` | 1 for the loaded model version; absent while no model is loaded |

The model-health series are created at 0 when a model loads, so rates and ratios work on an idle service.
Since image `0.3.0`, `predictions_total` and `human_review_total` carry `model_version` (a canary and stable can be compared).

## How to call it

```bash
kubectl -n serving port-forward svc/ticket-classifier-predictor 8081:80 &
curl -s localhost:8081/ready
curl -s -X POST localhost:8081/v1/predict -H 'content-type: application/json' \
  -d '{"texts": ["How do I change my PIN?"]}'
```

Inside the cluster: `http://ticket-classifier-predictor.serving.svc.cluster.local/v1/predict`.
No ingress is configured (`disableIngressCreation: true`), so port-forward is the way in from the laptop.

## How the model version is chosen

1. On startup the API asks MLflow which version the `champion` alias points to
   (`get_model_version_by_alias("ticket-classifier", "champion")`).
2. It then loads that **explicit version** (`models:/ticket-classifier/<n>`), not `@champion`. That way the
   version reported in `model_version` and in `/metrics` is always the version actually serving,
   even if the alias moves between the two calls.
3. The alias is read **only at startup**. After `promote.py` moves `@champion` (or you roll back by pointing it
   at `@previous-champion`'s version), restart the pods to pick it up:
   `kubectl -n serving delete pod -l serving.kserve.io/inferenceservice=ticket-classifier` (not `rollout restart`: KServe owns the Deployment and reverts the restart annotation).
4. If MLflow is unreachable at startup, the pod stays alive but not ready, and retries every 10 s.

Logs are JSON, one line per request (method, path, status, duration, batch size). Message text is never logged.

## Configuration (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `MLFLOW_TRACKING_URI` | `http://localhost:5000` | In cluster: `http://mlflow-mlflow.mlflow.svc.cluster.local:5000` |
| `MODEL_URI` | `models:/ticket-classifier@champion` | `models:/<name>@<alias>` or `models:/<name>/<version>` |
| `CONFIDENCE_THRESHOLD` | `0.5` | Below this, `needs_human_review` is true |
| `LOG_LEVEL` | `INFO` | |

## Reproduce from scratch

```bash
# 0. Unit tests (model mocked)
PYTHONPATH=<dir with prometheus-client+pytest> notebooks/.venv/bin/python -m pytest tests/api

# 1. Build the slim image. Wheels are downloaded on the host first because pip cannot resume stalled
#    downloads on a slow link (requirements-serving.txt holds the pins).
notebooks/.venv/bin/pip download --dest wheelhouse --python-version 3.12 --implementation cp --abi cp312 \
  --platform manylinux_2_28_x86_64 --platform manylinux_2_17_x86_64 --platform manylinux2014_x86_64 \
  --platform manylinux_2_24_x86_64 --platform manylinux_2_27_x86_64 --platform manylinux_2_34_x86_64 \
  --platform manylinux_2_35_x86_64 --platform manylinux_2_39_x86_64 --platform any \
  --only-binary=:all: -r requirements-serving.txt
docker build --provenance=false -f Dockerfile.serving -t ticket-triage-api:0.1.1 .
docker save ticket-triage-api:0.1.1 -o api.tar && kind load image-archive api.tar && rm api.tar

# 2. MLflow must accept the in-cluster hostname (see infra/mlflow/mlflow-values.yaml, allowed-hosts)
helm upgrade mlflow oci://ghcr.io/mlflow/charts/mlflow --version 3.18.0 -n mlflow -f infra/mlflow/mlflow-values.yaml

# 3. cert-manager v1.21.3 and KServe v0.21.0 (pre-pull images in infra/kserve/images.txt first, one at a time)
kubectl apply -f infra/kserve/cert-manager-v1.21.3.yaml
kubectl -n cert-manager rollout status deploy --timeout=180s
kubectl create namespace kserve
kubectl apply --server-side -f infra/kserve/kserve-v0.21.0.yaml     # run twice if CRD ordering errors appear
kubectl -n kserve scale deploy/kserve-localmodel-controller-manager deploy/llmisvc-controller-manager --replicas=0
for ds in kserve-kernelcachenode-agent kserve-localmodelnode-agent; do
  kubectl -n kserve patch ds/$ds --type=merge -p '{"spec":{"template":{"spec":{"nodeSelector":{"kserve.io/disabled":"true"}}}}}'; done
kubectl apply --server-side -f infra/kserve/kserve-cluster-resources-v0.21.0.yaml   # the 13 LLM configs are rejected: expected
kubectl -n kserve patch cm inferenceservice-config --type=merge --patch-file infra/kserve/config-patch.json
kubectl -n kserve rollout restart deploy/kserve-controller-manager

# 4. Deploy
kubectl apply -f infra/serving/
kubectl -n serving get isvc          # READY = True
```

## Notes and known limits

- KServe v0.21 renamed "RawDeployment" to **Standard**: a plain Deployment + Service, no Knative or Istio.
- The LLM controller, local-model controller and two node agents are scaled to 0 (not needed for a custom
  container); that is why the 13 `LLMInferenceServiceConfig` objects in the cluster-resources file are rejected.
- Measured memory: API about 274 MiB, KServe controller about 54 MiB, cert-manager about 137 MiB.
- One replica, one ONNX thread per request, and a lock around inference (the HF tokenizer is not thread-safe),
  so scale with replicas, not threads.
