# Safe rollout of new model versions (canary)

A new model version is first served to a small share of traffic (10% by default) next to the current
champion. We compare the two on labelled messages, then either **promote** it or **roll back**.

## Why not `canaryTrafficPercent`?

KServe's built-in canary (`canaryTrafficPercent`) is only supported in Serverless mode, which needs Knative
([KServe canary docs](https://kserve.github.io/website/docs/model-serving/predictive-inference/rollout-strategies/canary)).
We run Standard (RawDeployment) mode without Knative, so the split is done by a Gateway API `HTTPRoute`
with backend weights, served by Envoy Gateway v1.10.0. ingress-nginx was not used: it was
[retired in March 2026](https://www.kubernetes.io/blog/2025/11/11/ingress-nginx-retirement/).

## Architecture

```mermaid
flowchart LR
    client([client / compare_canary.py]) --> gw[Envoy Gateway<br/>ticket-gateway]
    gw -->|"HTTPRoute weight 90"| stable["ticket-classifier<br/>MODEL_URI=@champion<br/>(v3)"]
    gw -->|"HTTPRoute weight 10"| canary["ticket-classifier-canary<br/>MODEL_URI=@challenger or /N<br/>(v6)"]
    stable --> mlflow[(MLflow registry)]
    canary --> mlflow
```

## Flow

```mermaid
flowchart TD
    A[start_canary.sh version] --> B{canary Ready?}
    B -- no --> B1[delete canary, traffic stays 100% stable]
    B -- yes --> C[route 90 / 10]
    C --> D[compare_canary.py]
    D --> E{good enough?}
    E -- no --> R[rollback.sh<br/>route 100 / 0, delete canary<br/>aliases unchanged]
    E -- yes --> P1[promote_canary.sh<br/>route 0 / 100 canary]
    P1 --> P2[alias: previous-champion=old, champion=new]
    P2 --> P3[replace stable pod so it loads the new champion]
    P3 --> P4[route 100 / 0, delete canary]
```

Two Deployments run the same image; the only difference is the `MODEL_URI` env var
(`models:/ticket-classifier@champion` for stable, `@challenger` or `models:/ticket-classifier/<n>` for the canary).

## Commands

```bash
# one-time: port-forwards (MLflow for the scripts, the gateway for traffic)
kubectl -n mlflow port-forward svc/mlflow-mlflow 5000:5000 &
kubectl -n envoy-gateway-system port-forward \
  svc/$(kubectl -n envoy-gateway-system get svc -l gateway.envoyproxy.io/owning-gateway-name=ticket-gateway -o jsonpath='{.items[0].metadata.name}') 8082:80 &

scripts/rollout/start_canary.sh challenger        # or a version number, e.g. 6; optional 2nd arg = percent (1-50)
python scripts/rollout/compare_canary.py --url http://localhost:8082 -n 1000
scripts/rollout/rollback.sh                       # 100% back to stable, canary removed, aliases untouched
scripts/rollout/promote_canary.sh                 # asks you to type 'promote'; --yes skips the prompt
```

| Script | What it does |
|---|---|
| `start_canary.sh <version\|alias> [pct]` | Deploys `ticket-classifier-canary`, waits until it is Ready, **then** shifts traffic. A bad version never receives traffic. |
| `compare_canary.py` | Sends N single-text requests of `data/processed/test.parquet` through the router; per `model_version`: requests, share, accuracy with 95% interval, p50/p95 latency, error rate. |
| `compare_paired.py` | Sends the **same** messages to the stable and the candidate service directly (two port-forwards) and compares answer by answer: accuracy, macro-F1, who was right, McNemar's exact test and a bootstrap interval for the macro-F1 difference. Use the validation set to decide. `compare_canary.py` shows traffic behaviour; this one tells you whether a small gap is real. |
| `rollback.sh` | Route to 100/0 first, then delete the canary. Never touches aliases. Safe to run twice. |
| `promote_canary.sh` | Canary takes 100%, then `@previous-champion` and `@champion` move, the stable pod is replaced so it loads the new champion, the script checks stable really reports the new version, route returns to stable, canary is deleted. Refuses if the canary is already `@champion` and stable serves it. If a previous run stopped half way (aliases moved, stable not yet updated) it resumes. |

**`promote_canary.sh` bypasses the gates in `src/steps/promote.py`.** Use it only for a version that passed them,
or one you have deliberately decided to accept.

## Demonstration (real output)

Canary on `@challenger` (v6) at 10%, stable on `@champion` (v3). Raw files are in `docs/rollout-demo/`.

```
$ scripts/rollout/start_canary.sh challenger 10
==> deploying canary ticket-classifier-canary with MODEL_URI=models:/ticket-classifier@challenger, image ticket-triage-api:0.2.0
==> waiting for the canary to become Ready (model download + load)
==> route weights: stable=90 canary=10
==> canary is serving model v6; stable is serving v3

$ python scripts/rollout/compare_canary.py --url http://localhost:8082 -n 1000
1000 requests through the router

version              requests   share  accuracy     95% interval   p50 ms   p95 ms  errors  error rate
v3                        900   90.0%     0.919   [0.899, 0.935]     18.4     29.0       0        0.0%
v6                        100   10.0%     0.920   [0.850, 0.959]     18.0     29.1       0        0.0%
```

Other runs gave the same shape: 270/30 (n=300), 225/25 (n=250), 195/22 (n=217).

**Reading the result.** v6 matches v3 here: 0.920 vs 0.919 accuracy, the same latency, no errors. The canary's interval
is wide ([0.850, 0.959]) because it only saw 100 requests, so this cannot show v6 is better or worse. It is consistent with the
offline result (v6 scored slightly below v3 on validation macro-F1, which is why `promote.py` kept v3).
Accuracy is on the test set, with labels, so it is only as good as that set; it says nothing about drift in live traffic.

Rollback (aliases are identical before and after):

```
### before rollback
champion=v3 previous-champion=v2 challenger=v6
$ scripts/rollout/rollback.sh
==> route weights: stable=100 canary=0
==> canary removed
==> stable v3 receives 100% of traffic; aliases unchanged
### after rollback
champion=v3 previous-champion=v2 challenger=v6
200 requests after rollback -> 200 x model_version 3
```

Promote (v6 promoted for the test, then everything restored; raw output in `docs/rollout-demo/promote.txt`):

```
$ scripts/rollout/promote_canary.sh --yes
Promote: @champion v3 -> v6 (v3 becomes @previous-champion)
==> route weights: stable=0 canary=100
==> aliases: @champion=v6, @previous-champion=v3
==> replacing the stable pod so it loads the new @champion
==> route weights: stable=100 canary=0
==> promoted: stable now serves v6; canary removed
```

A request was sent every ~0.2 s during the promote: 90 requests, **all HTTP 200** (14 answered by v3, 76 by v6, no gaps).
Afterwards `@champion=v6`, `@previous-champion=v3`, stable serves v6, the canary is gone and the route is 100/0.
The test was then reverted: `@champion=v3`, `@previous-champion=v2` (the original values), and the stable pod was
replaced so it serves v3 again.

Safety checks (see `docs/rollout-demo/guards.txt`): promote with no canary, promote when the canary is already
`@champion`, a second canary, a percent above 50, and a canary for a version that does not exist (v99). The last one timed out
after 5 minutes, removed itself, and left traffic at 100% stable.

## Things to know

- **The split is exact, not random, in practice.** Over every run the share was almost exactly the weight (900/100, 270/30,
  225/25). Do not rely on this: Gateway API only guarantees weights in proportion over many requests.
- **The split is per request, not per user.** One client can see both versions. If you need a user to stick to one version,
  route on a header or cookie instead.
- **Stable has one replica.** `promote_canary.sh` orders its steps (canary takes 100% while stable restarts) so no request
  hits a restarting pod. With more replicas a plain rolling update would also work.
- **Aliases are read at startup.** Moving `@champion` alone changes nothing until the pod is replaced.
- **Do not use `kubectl rollout restart` on a KServe service.** KServe owns the Deployment and removes the restart
  annotation, so nothing restarts. The first version of `promote_canary.sh` used it; its own check ("stable reports v3,
  expected v6") caught that and stopped with traffic safely on the canary. Replace the pod instead:
  `kubectl -n serving delete pod -l serving.kserve.io/inferenceservice=ticket-classifier`.
- **Cost:** Envoy Gateway about 166 MiB (controller 46, proxy 100, shutdown-manager 20); a canary pod about 240 MiB.

## Install notes (Envoy Gateway)

Pinned: Envoy Gateway v1.10.0 (Gateway API CRDs v1.6.1 are bundled), proxy `envoyproxy/envoy:distroless-v1.40.2`
([compatibility matrix](https://gateway.envoyproxy.io/news/releases/matrix/): Kubernetes 1.34 to 1.37).

```bash
# pre-pull one at a time (infra/gateway/images.txt), then:
kubectl apply --server-side -f infra/gateway/envoy-gateway-v1.10.0-install.yaml
kubectl -n envoy-gateway-system rollout status deploy/envoy-gateway
kubectl apply -f infra/gateway/gateway.yaml        # EnvoyProxy (ClusterIP, small), GatewayClass, Gateway
kubectl apply -f infra/serving/10-inferenceservice.yaml infra/serving/20-httproute.yaml
```
