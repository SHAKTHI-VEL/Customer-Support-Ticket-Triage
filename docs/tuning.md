# Hyperparameter tuning with Katib

Katib runs `src/steps/train_minilm.py` many times with different hyperparameters and keeps the one with the
highest **validation macro-F1** (`val_macro_f1`). Every trial is also an MLflow run (experiment `banking77-katib`).

> **Katib is deprecated.** The [Katib docs](https://www.kubeflow.org/docs/components/katib/installation/) say the project is
> deprecated and recommend Kubeflow Trainer's OptimizationJob APIs. v0.19.0 (the latest release) works, which is why it is
> used here, but a new project should evaluate the replacement.

## What is searched

| Parameter | Space | Why |
|---|---|---|
| `learning_rate` | log-uniform, 3e-5 to 2e-4 | Learning rates matter on a multiplicative scale, so sampling on a log scale spends the budget evenly. |
| `epochs` | integer, 3 to 8 | More epochs help until the model overfits; the best epoch is kept (`load_best_model_at_end`). |
| `batch_size` | 16 or 32 | Smaller batches mean more, noisier updates. |

**Algorithm: `random`.** With a budget of 8 trials, Bayesian optimization would still be in its random warm-up
(skopt starts with about 10 random points), so it would behave like random search. Random search is also a strong baseline
when the budget is small. Raise the budget before switching to `bayesianoptimization` (or `tpe`).

**Objective:** maximize `val_macro_f1`. Decisions use validation data only. In tuning mode (`--tuning`) the script
does not touch the test set, so the test set cannot leak into the choice.

## Why the budget is limited

The laptop has no GPU and a trial trains a 22M-parameter model on CPU. A full run (9,002 rows, 6 epochs, 8 threads)
took about 27 minutes, so a trial that is meant to be a *cheap probe* uses a subset:

| Setting | Value | Where |
|---|---|---|
| `maxTrialCount` | 8 | `infra/katib/minilm-hpo.yaml` |
| `parallelTrialCount` | 1 (each trial wants 4 CPUs and 3 to 8 GB RAM) | same |
| `--max-train-samples` | 2000 of 9002 rows | trial template args |
| `--threads` | 4, matching the CPU limit | trial template args |
| resources | CPU 2/4, memory 3G/8G (same as the pipeline's MiniLM step) | trial template |

Consequence: scores from 2,000 rows are **lower than a full-data run and are only comparable with each other**.
The point of the search is to rank settings, then retrain the winner on all the data.

Override the budget without editing the file: `MAX_TRIALS=4 MAX_TRAIN_SAMPLES=1000 scripts/katib/run_experiment.sh`.

## How the metric gets to Katib

`train_minilm.py` prints one line to stdout: `val_macro_f1=0.912345`. The Experiment's StdOut collector uses the
anchored filter `^(val_macro_f1)=([0-9]*\.?[0-9]+)$`. Anchoring matters: Katib's default filter also captures
names such as `train`, `val` and `labels`, and the Hugging Face logs and the final log line contain `eval_macro_f1` and
`test_macro_f1`. A sidecar container tails the output, so `kubectl logs` on the training container is empty; follow
progress in MLflow instead.

## Rerun it

```bash
# one-time prerequisites (see "Install notes" below)
kubectl -n mlflow port-forward svc/mlflow-mlflow 5000:5000 &
scripts/katib/run_experiment.sh                                      # NAME=... to run again; experiments are immutable
kubectl -n kubeflow get trials -l katib.kubeflow.org/experiment=minilm-hpo -w
python scripts/katib/best_params.py --table                          # JSON on stdout, table on stderr
```

Feed the best parameters to the training pipeline (the run also re-trains on **all** data and goes through the
quality gates, so it can move `@champion`, and it takes about 45 minutes):

```bash
cd pipelines && ../.venv-kfp/bin/python training_pipeline.py          # recompile after changes
kubectl -n kubeflow port-forward svc/ml-pipeline-ui 8080:80 &
python ../scripts/katib/best_params.py | ../.venv-kfp/bin/python submit_training.py --params-json -
# add --dry-run to print the arguments without submitting:
#   python ../scripts/katib/best_params.py | ../.venv-kfp/bin/python submit_training.py --params-json - --dry-run
```

## Install notes (Katib)

Pinned: Katib v0.19.0, standalone, namespace `kubeflow`. The rendered manifest is `infra/katib/katib-standalone-v0.19.0.yaml`
(`kubectl kustomize "github.com/kubeflow/katib.git/manifests/v1beta1/installs/katib-standalone?ref=v0.19.0"`).

```bash
# pre-pull one at a time: infra/katib/images.txt
kubectl apply -f infra/katib/katib-standalone-v0.19.0.yaml     # also labels `kubeflow` with the sidecar-injection label
infra/katib/resources.sh                                       # upstream sets no requests/limits
```

Training image `ticket-triage-train:0.1.2` contains `data/processed`, so trials do not re-download Banking77.
Katib itself uses about 426 MiB (MySQL 400, controller 17, UI 6, db-manager 3).

Problems hit on the way, so they are not repeated:

- **inotify limit.** Katib's metrics sidecar needs an inotify instance. The default `fs.inotify.max_user_instances=128`
  was exhausted by the kind node, the sidecar crashed with `FATAL -- failed to create Watcher`, and every trial failed
  even though training finished. Fix on the host: `sudo sysctl -w fs.inotify.max_user_instances=1024 fs.inotify.max_user_watches=524288`
  (persist in `/etc/sysctl.d/`).
- **`runAsNonRoot` at pod level breaks the sidecar** (Katib's image runs as root). Set `runAsNonRoot` and `runAsUser: 1000`
  on the training container only; the image's `USER app` is a name, which Kubernetes cannot verify as non-root.
- **`${trialSpec.Name}` is not substituted unless it is declared** under `trialParameters` with `reference`, and used as
  `${trialParameters.trialName}`; otherwise the shell fails with `Bad substitution`.
- `maxFailedTrialCount` must be less than or equal to `maxTrialCount`.

## Results

Experiment `minilm-hpo`, run 2026-11-15: 8 of 8 trials succeeded, 101 minutes wall-clock (77 minutes of training,
6.8 to 11.8 minutes per trial). Each trial used 2,000 of the 9,002 training rows.

| Rank | Trial | lr | epochs | batch | val macro-F1 | train time |
|---|---|---|---|---|---|---|
| 1 | `minilm-hpo-67q4pdb9` | 1.51e-04 | 7 | 32 | **0.6915** | 11.8 min |
| 2 | `minilm-hpo-5cxcwdsh` | 1.32e-04 | 6 | 32 | 0.5571 | 10.0 min |
| 3 | `minilm-hpo-9gdvngwj` | 6.27e-05 | 5 | 16 | 0.3804 | 7.8 min |
| 4 | `minilm-hpo-kcj84xx9` | 4.61e-05 | 6 | 16 | 0.3385 | 9.4 min |
| 5 | `minilm-hpo-k4j85mmd` | 4.17e-05 | 7 | 32 | 0.3160 | 11.6 min |
| 6 | `minilm-hpo-kv5wfpnc` | 5.68e-05 | 5 | 32 | 0.3051 | 8.3 min |
| 7 | `minilm-hpo-7xvgr6s8` | 3.09e-05 | 7 | 32 | 0.2987 | 11.6 min |
| 8 | `minilm-hpo-dkzv7w7m` | 4.76e-05 | 4 | 32 | 0.2859 | 6.8 min |

All 8 trials are in MLflow experiment `banking77-katib`, with the run name equal to the Katib trial name, tagged
`stage=tuning`, and with `lr`, `epochs` and `batch_size` logged as params. `best_params.py`, Katib's `currentOptimalTrial`
and the top MLflow run agree on the best trial.

**Best parameters:** `{"lr": 0.00015061620284145252, "epochs": 7, "batch_size": 32}`

### What the results do and do not show

- **The learning rate dominates.** The two trials with lr of 1.3e-4 or more scored 0.56 and 0.69; the six trials below 7e-5 scored
  0.29 to 0.38. With only 2,000 rows (about 26 examples per class) the model is undertrained, and a higher learning rate
  gets further in the same number of steps.
- **Epochs and batch size are not separated.** Eight random trials cannot isolate three parameters. Batch size 16 trials
  (0.38 and 0.34) beat the batch size 32 trials with a similar learning rate (0.29 to 0.32), but they also differ in epochs
  and learning rate, so this is a hint, not a finding.
- **The best value sits near the edge of the search range.** 1.5e-4 is close to the upper bound (2e-4), so a wider range might
  find something higher on this subset.
- **These numbers do not transfer directly to the full dataset.** Scores from 2,000 rows (0.29 to 0.69) are far below the
  full-data run (validation macro-F1 0.9125 at lr 1e-4, 6 epochs, batch 32, on 9,002 rows). With 4.5 times more data per epoch
  the best learning rate is usually lower, so the winner here may not beat the current defaults on full data.
  **This was not tested.** The way to check is to train with these parameters on all data and compare validation macro-F1
  with 0.9125 (see "Rerun it").
- Each setting was run once (one seed), so there is no measure of run-to-run noise. Treat small gaps as unproven.

### Full-data check of the best parameters

The best parameters (`lr 1.506e-4, 7 epochs, batch 32`) were then trained on **all 9,002 rows** with `train_minilm.py`
(not the pipeline, so nothing was registered or promoted). MLflow run `minilm-katib-best-lr1.5e-4-ep7-bs32`,
experiment `banking77-minilm`, 36 minutes. Validation macro-F1 per epoch: 0.5504, 0.8300, 0.8885, 0.9116, **0.9172**, 0.9147, 0.9171;
the best epoch (5) is kept.

| Full-data run (PyTorch FP32) | lr | epochs | val macro-F1 | test macro-F1 | p95 latency |
|---|---|---|---|---|---|
| Katib best | 1.51e-04 | 7 | **0.9172** | 0.9199 | 20 ms |
| `minilm-l6-lr1e-4-ep6` | 1.0e-04 | 6 | 0.9139 | 0.9220 | 22 ms |
| `minilm-lr0.0001-ep6` (previous default) | 1.0e-04 | 6 | 0.9125 | 0.9176 | 16 ms |

Reading it: on validation (the metric decisions are based on) the Katib parameters are ahead by +0.0033 and +0.0047. That is
a small gap. The two earlier runs with the *same* hyperparameters differ from each other by 0.0014 (validation) and 0.0044 (test),
validation has only 1,001 rows, and each setting was run once, so **the gap is about the size of the run-to-run noise and is not
evidence of a real improvement.** On the test set (reported only, not used to decide) the result sits between the two earlier runs.
What the search did show is that lr 1.5e-4 with 7 epochs is at least as good as the old default on full data.

This model is the PyTorch FP32 one. It has not been exported to ONNX INT8, run through the gates, registered or promoted, and
`@champion` is unchanged (v3, INT8 validation macro-F1 0.9074).

**This run was recovered after a crash.** Training finished, but the `kubectl port-forward` to MLflow died before the final
metrics were logged, so the script failed. The saved best-epoch model was re-scored with the same helpers and logged into the same MLflow run,
tagged `recovered_after_crash=true`. The recomputed validation F1 (0.9172) matched the training log's epoch-5 value before anything was written.
`scripts/mlflow_port_forward.sh` keeps the forward alive for long runs.

### Is the Katib model better than the champion? (candidate v7)

The full-data model was exported to INT8 ONNX (`optimize_onnx.py`), registered as **v7** with `@challenger`, deployed as a 10% canary
next to the champion (v3), and compared. `@champion` was never moved.

| | v3 (champion) | v7 (candidate) |
|---|---|---|
| INT8 val macro-F1 (offline) | 0.9074 | 0.9162 |
| INT8 test macro-F1 (offline) | 0.9185 | 0.9181 |
| p95 latency (single request) | 20.9 ms | 21.1 ms |
| size | 22.9 MB | 22.9 MB |
| FP32 to INT8 F1 drop / speedup | n/a | 0.0010 / 1.97x |

Gates at the default thresholds: all pass (`beats_baseline`, `beats_champion`, `quantization_ok`, `latency_ok`, `serving_contract_ok`).
`promote.py` would therefore have moved `@champion` by itself, so it was run with `--min-gain-over-champion 0.05` to register v7 as
`@challenger` only. The audit run (`katib-best-local-evaluation`) shows `beats_champion=false` because of that threshold, not because of the scores.

**Paired test** (`scripts/rollout/compare_paired.py`: the same messages sent to both deployed versions, so a small gap is not hidden by random slices of traffic):

| Set | v3 macro-F1 | v7 macro-F1 | difference (95% bootstrap interval) | who was right (only v3 / only v7) | McNemar p |
|---|---|---|---|---|---|
| validation (1,001; used to decide) | 0.9074 | 0.9162 | +0.0088 [-0.0041, +0.0254] | 18 / 23 | 0.53 |
| test (3,080; reported only) | 0.9185 | 0.9181 | -0.0004 [-0.0066, +0.0067] | 55 / 54 | 1.00 |

The served models reproduce their offline scores exactly (0.9074 and 0.9162 on validation), so the comparison measures the real deployments.

**Conclusion: no evidence that v7 is better than v3.** The +0.0088 on validation is inside the interval and not significant; on the test set the two are
the same. Part of the validation edge is probably selection: the hyperparameters were chosen by a search that scored on the validation set.
The Katib search found a setting that is as good as the old default, not a better one. v7 was not promoted; the canary was rolled back.
Router view (1,000 test messages, 90/10 split, `docs/rollout-demo/katib-v7-router.txt`): v3 0.923 vs v7 0.900 accuracy, but v7 saw only 100 requests
on a different slice, with overlapping intervals, which is why the paired test is the one to trust.

Raw outputs: `docs/rollout-demo/katib-v7-*.txt|json`.

### Next steps

1. ~~Re-train on all data with the best parameters~~ and ~~test the candidate against the champion~~ done (above): no evidence of an improvement.
2. If the best learning rate stays near 2e-4, widen the range or use more trials and the `tpe` or `bayesianoptimization` algorithm.
3. Use the same quality gates as always (`promote.py`) before changing `@champion`.
