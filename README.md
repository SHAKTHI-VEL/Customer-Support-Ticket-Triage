# Customer-Support Ticket Triage: an end-to-end MLOps project on Kubernetes

Classifies banking customer-support messages into one of **77 intents**, and flags low-confidence messages for a human.
The model is the easy part. This project is about the **lifecycle around it**: training pipeline, quality gates, model registry,
serving, safe rollout of new versions, hyperparameter tuning, and monitoring, all running on a single-node Kubernetes cluster on a laptop (CPU only, no GPU).

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Kubernetes](https://img.shields.io/badge/Kubernetes-kind-326CE5?logo=kubernetes&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-3.18-0194E2?logo=mlflow&logoColor=white)
![KServe](https://img.shields.io/badge/KServe-0.21-5B8DEF)
![Kubeflow](https://img.shields.io/badge/Kubeflow%20Pipelines-2.18-4279F4)
![ONNX](https://img.shields.io/badge/ONNX%20Runtime-INT8-005CED)
![Prometheus](https://img.shields.io/badge/Prometheus-Grafana-E6522C?logo=prometheus&logoColor=white)

## At a glance

| Area | Detail |
|---|---|
| **Task** | 77-way intent classification on [Banking77](https://huggingface.co/datasets/PolyAI/banking77) (public data, not real customer data) |
| **Model served** | MiniLM-L6 fine-tuned, exported to **ONNX INT8**: 23 MB (4x smaller than FP32), **about 21 ms p95** for a single message on CPU |
| **Accuracy** | **0.9074 validation / 0.9185 test macro-F1** for the served model (TF-IDF baseline: 0.882 / 0.907) |
| **Safety net** | A promotion is blocked unless it passes **5 automated gates**; new versions go out as a **10% canary** first |
| **Operations** | Prometheus + Grafana + Alertmanager; **6 alert rules, each unit-tested and proven by a real failure drill** |
| **Quality** | 52 unit tests and `promtool` tests for the alert rules; the numbers below come from runs recorded in MLflow, `docs/` and `docs/rollout-demo/` |

> Everything here runs locally on one machine (13 GB RAM). It is a learning and portfolio project, not a production deployment. [Limitations](#honest-limitations) are listed at the end.

## Architecture

```mermaid
flowchart LR
    subgraph T [Train and register]
        direction TB
        D[Banking77] --> P["Kubeflow pipeline<br/>baseline + MiniLM,<br/>ONNX INT8 export,<br/>5 quality gates"]
        H["Katib<br/>hyperparameter search"] -.-> P
        P --> R[("MLflow registry<br/>@champion<br/>@challenger")]
    end
    subgraph V [Serve and roll out]
        direction TB
        GW["Envoy Gateway<br/>90 / 10 split"] --> S["stable<br/>KServe + FastAPI<br/>+ ONNX Runtime"]
        GW --> C["canary<br/>next version"]
    end
    subgraph O [Observe]
        direction TB
        M[Prometheus] --> G[Grafana]
        M --> A[Alertmanager]
    end
    U([client]) --> GW
    R --> S
    R --> C
    S -- /metrics --> M
    C -- /metrics --> M
```

## Model results

Validation decides, test is only reported (the test set never influences a decision).

| Model | Val macro-F1 | Test macro-F1 | Notes |
|---|---|---|---|
| TF-IDF + logistic regression | 0.882 | 0.907 | baseline, p95 about 5 ms |
| MiniLM-L6 fine-tuned (PyTorch FP32) | 0.913 | 0.918 to 0.922 | two runs of the same setup: val 0.9125 and 0.9139, test 0.9176 and 0.9220 |
| **MiniLM INT8 (ONNX): served, `@champion` v3** | **0.9074** | **0.9185** | 23 MB, p95 about 21 ms per message; the exports I measured were 1.85x to 1.97x faster than PyTorch on one thread |

## What was built

### 1. Training pipeline, quality gates and model registry
A Kubeflow pipeline runs `prepare data → TF-IDF baseline → fine-tune MiniLM → ONNX INT8 export → quality gates → register`.
A candidate becomes `@champion` only if **all five gates pass** (`src/steps/promote.py`):

1. beats the baseline by at least 0.01 validation macro-F1
2. at least as good as the current champion
3. INT8 loses at most 0.01 F1 against FP32 and is at least 1.2x faster
4. p95 latency at most 50 ms
5. the model loads and returns the serving contract (`label_id`, `label`, `score`)

Every decision is logged, so the registry doubles as an audit trail. A retrained model that scored slightly *below* the champion (v6) was correctly **not** promoted.

![MLflow model registry showing versions, aliases and gate metrics](docs/images/mlflow-model-registry.png)

### 2. Serving: a slim inference API on KServe
FastAPI + ONNX Runtime in a **198 MB (compressed) image with no PyTorch**, running non-root with a read-only filesystem, deployed as a KServe `InferenceService`
(Standard mode: plain Deployment and Service, no Knative or Istio). The API loads `models:/ticket-classifier@champion` at startup, resolves the alias to a version number,
and reports that version in every response.

```bash
curl -s -X POST localhost:8091/v1/predict -H 'content-type: application/json' \
  -d '{"texts":["My card has not arrived yet, can you check the delivery?","asdf qwer zxcv"]}'
```
```json
{
  "model_version": "3",
  "predictions": [
    {"text": "My card has not arrived yet, can you check the delivery?", "intent": "card_arrival",
     "confidence": 0.8644, "needs_human_review": false},
    {"text": "asdf qwer zxcv", "intent": "beneficiary_not_allowed",
     "confidence": 0.4002, "needs_human_review": true}
  ]
}
```
The model has no "none of the above" class, so **low confidence is how gibberish and off-topic messages are caught** (`needs_human_review` when confidence is below 0.5).
Input is validated (1 to 64 texts, 1 to 1000 characters each), logs are structured JSON, and message text is never logged or exported as a metric.
Details: [docs/serving.md](docs/serving.md).

![Interactive API documentation](docs/images/api-swagger.png)

### 3. Safe rollout of new model versions (canary)
KServe's built-in canary needs Knative, so the split is done with **Gateway API weights on Envoy Gateway**: a stable service and a canary service differ only in
the `MODEL_URI` they load. Scripts start a 10% canary, compare it, then **promote** or **roll back**.

- Measured split: **900 / 100** of 1000 requests (90 / 10).
- Promote was tested live: **90 requests during the switchover, all HTTP 200**, zero downtime.
- Rollback leaves the registry aliases untouched.
- Comparing by sending different slices of traffic to each version is too noisy. `compare_paired.py` sends the **same messages to both** and applies a McNemar test and a bootstrap interval.

Details: [docs/rollout.md](docs/rollout.md).

### 4. Hyperparameter tuning with Katib
Katib ran 8 trials (random search; learning rate on a log scale, epochs, batch size) of the real training script and picked the best by validation macro-F1. Every trial is also an MLflow run.

![Katib experiment: parallel-coordinates plot and best trial](docs/images/katib-experiment.png)

**What the result does and does not show.** Learning rate dominated (every trial at 1.3e-4 or higher beat every trial below 7e-5). The best settings, trained on all data,
scored **0.9172** validation vs **0.9125** for the old defaults. That gap is about the size of run-to-run noise, so I do **not** call it an improvement.
The resulting model (v7) was then exported to INT8 and tested against the champion with the paired test: **no evidence of a difference** (validation p = 0.53, test p = 1.0).
It was not promoted. Details and the full trial table: [docs/tuning.md](docs/tuning.md).

### 5. Monitoring and alerting
Prometheus scrapes every stable and canary pod; Grafana shows traffic, errors, time per message, CPU and memory, and **model-health signals** (human-review rate, confidence distribution, input length, predicted-intent mix, loaded model version).
The whole stack uses **282 MiB**.

![Grafana dashboard: a gibberish burst pushes the human-review rate up](docs/images/grafana-dashboard.png)

Six alert rules (`TicketApiDown`, `NoHealthyTarget`, `ModelNotLoaded`, `HighErrorRate`, `SlowPredictions`, `HumanReviewSpike`) are unit-tested with `promtool`
(each has a case that must fire and a control that must stay quiet), and three were proven with **real failure drills**:

| Drill | What was broken | Alert | Fired after | Resolved |
|---|---|---|---|---|
| Input shift | 80% of messages replaced by gibberish | `TicketApiHumanReviewSpike` | about 12 min | about 8 min after traffic normalised |
| Pod down | canary image set to a tag that does not exist | `TicketApiDown` | 60 s | 41 s after the fix |
| No model | canary pointed at a model version that does not exist | `TicketApiModelNotLoaded` | 3 min | 41 s after the fix |

Users were never affected in the pod and model drills: the readiness probe kept the broken pod out of traffic.

![Prometheus alerts firing](docs/images/prometheus-alerts.png)

All scrape targets healthy, including both the stable and the canary pod:

![Prometheus targets, all up](docs/images/prometheus-targets.png)

Details, thresholds and what building it taught me: [docs/monitoring.md](docs/monitoring.md).

## Engineering decisions worth discussing

- **INT8 ONNX instead of PyTorch for serving:** 4x smaller, 1.85x to 1.97x faster on CPU in the exports I measured, and the serving image needs no PyTorch. The cost (0.001 to 0.007 F1 in the exports I measured) is capped by a gate.
- **Gateway API instead of KServe's canary:** the built-in canary requires Knative (documented as Serverless-only). Installing it for one feature was not worth the memory on a laptop; ingress-nginx was rejected because it is retired.
- **Paired testing for model comparison:** a 0.003 gap on 1,000 messages is invisible to a traffic-split comparison. Same messages, both models, exact test.
- **Alerts calibrated on measured baselines:** about 10% of real messages are normally flagged for review, so the alert is at 25%; normal server time is 14 ms per message, so the latency alert is at 50 ms.
- **Random search at a small budget:** with 8 trials, Bayesian optimization would still be in its random warm-up.

## Repository layout

```
src/ticket_triage/   shared package: config, data, metrics
src/steps/           pipeline steps: prepare_data, train_baseline, train_minilm, optimize_onnx, promote
src/serving/         MLflow model-from-code (tokenizer + INT8 ONNX)
src/api/             FastAPI inference API (metrics, validation, JSON logs)
pipelines/           Kubeflow pipeline definition and submit script
scripts/rollout/     canary: start, compare, compare_paired, promote, rollback
scripts/katib/       run the tuning experiment, read the best parameters
scripts/monitoring/  traffic generator for dashboards and alert drills
infra/               manifests and Helm values: mlflow, kubeflow, kserve, gateway, serving, katib, monitoring
tests/               unit tests (API, rollout statistics, Katib helpers)
docs/                one document per area, with the measured results
notebooks/           exploration, baseline, MiniLM, ONNX quantization
```

## Run it

This is a cluster project, not a one-command install. You need Docker, `kind`, `kubectl`, Helm and about 13 GB of RAM. The MLflow stack and Kubeflow Pipelines manifests are in `infra/`;
each area then has its own document with the exact, tested commands.

```bash
# unit tests (no cluster needed)
pip install -e .            # plus the packages in requirements-*.txt, pytest and prometheus-client
pytest tests

# the pipeline locally, step by step (needs MLflow at localhost:5000)
./run_all.sh                # SMOKE=1 ./run_all.sh for a 1-epoch check

# on the cluster, see:
#   docs/serving.md     build the slim image, install KServe, deploy the API
#   docs/rollout.md     Envoy Gateway, canary scripts
#   docs/tuning.md      Katib experiment
#   docs/monitoring.md  Prometheus, Grafana, alert tests and drills
```


## Documentation

| Document | Contents |
|---|---|
| [docs/serving.md](docs/serving.md) | API contract, how the model version is chosen, metrics, reproduce steps |
| [docs/rollout.md](docs/rollout.md) | canary flow with diagrams, scripts, demo output, paired comparison |
| [docs/tuning.md](docs/tuning.md) | search space, budget, full trial table, full-data and candidate tests |
| [docs/monitoring.md](docs/monitoring.md) | dashboard, alerts and thresholds, failure drills, known gaps |

## About

**Author:** Shakthivel · [LinkedIn](https://www.linkedin.com/in/shakthivel2802/) · [GitHub](https://github.com/SHAKTHI-VEL) · [Portfolio](https://shakthivel.vercel.app/) · shakthivel28203@gmail.com
