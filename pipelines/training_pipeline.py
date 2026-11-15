"""Ticket-triage training pipeline: data -> baseline + MiniLM -> ONNX INT8 -> quality gates -> promote.

Compile:  python training_pipeline.py            (writes training_pipeline.yaml)
"""
from kfp import compiler, dsl

IMAGE = "ticket-triage-train:0.1.2"
MLFLOW_URI = "http://mlflow-mlflow.mlflow.svc.cluster.local:5000"   # MLflow's in-cluster address


# ---------- Components: each one runs a script from src/steps/ inside the training image ----------

@dsl.container_component
def prepare_data(data: dsl.Output[dsl.Dataset], result: dsl.Output[dsl.Artifact], seed: int):
    return dsl.ContainerSpec(
        image=IMAGE,
        command=["python", "/app/src/steps/prepare_data.py"],
        args=["--output-dir", data.path, "--output", result.path, "--seed", seed],
    )


@dsl.container_component
def train_baseline(data: dsl.Input[dsl.Dataset], result: dsl.Output[dsl.Artifact]):
    return dsl.ContainerSpec(
        image=IMAGE,
        command=["python", "/app/src/steps/train_baseline.py"],
        args=["--data-dir", data.path, "--output", result.path],
    )


@dsl.container_component
def train_minilm(data: dsl.Input[dsl.Dataset], result: dsl.Output[dsl.Artifact],
                 epochs: int, lr: float, batch_size: int, max_train_samples: int):
    return dsl.ContainerSpec(
        image=IMAGE,
        command=["python", "/app/src/steps/train_minilm.py"],
        args=["--data-dir", data.path, "--output", result.path,
              "--epochs", epochs, "--lr", lr, "--batch-size", batch_size,
              "--max-train-samples", max_train_samples,
              "--work-dir", "/tmp/checkpoints"],
    )


@dsl.container_component
def optimize_onnx(data: dsl.Input[dsl.Dataset], source: dsl.Input[dsl.Artifact], result: dsl.Output[dsl.Artifact]):
    return dsl.ContainerSpec(
        image=IMAGE,
        command=["python", "/app/src/steps/optimize_onnx.py"],
        args=["--data-dir", data.path, "--source", source.path, "--output", result.path,
              "--work-dir", "/tmp/onnx", "--serving-code", "/app/src/serving/onnx_classifier.py"],
    )


@dsl.container_component
def promote(candidate: dsl.Input[dsl.Artifact], baseline: dsl.Input[dsl.Artifact],
            result: dsl.Output[dsl.Artifact], pipeline_run_id: str,
            min_gain_over_baseline: float, max_p95_ms: float):
    return dsl.ContainerSpec(
        image=IMAGE,
        command=["python", "/app/src/steps/promote.py"],
        args=["--candidate", candidate.path, "--baseline", baseline.path, "--output", result.path,
              "--pipeline-run-id", pipeline_run_id,
              "--min-gain-over-baseline", min_gain_over_baseline, "--max-p95-ms", max_p95_ms],
    )


# ---------- Pipeline: wires the components together ----------

@dsl.pipeline(
    name="ticket-triage-training",
    description="Train TF-IDF and MiniLM, quantize MiniLM to ONNX INT8, and promote it if it passes the quality gates",
)
def ticket_triage_pipeline(
    epochs: int = 6,
    lr: float = 1e-4,
    batch_size: int = 32,
    max_train_samples: int = 0,          # 0 = use all training data; e.g. 500 for a quick check
    seed: int = 42,
    min_gain_over_baseline: float = 0.01,
    max_p95_ms: float = 50.0,
):
    data_task = prepare_data(seed=seed)
    data_task.set_display_name("1. prepare data")

    baseline_task = train_baseline(data=data_task.outputs["data"])
    baseline_task.set_display_name("2a. train TF-IDF baseline")

    minilm_task = train_minilm(data=data_task.outputs["data"], epochs=epochs, lr=lr, batch_size=batch_size,
                               max_train_samples=max_train_samples)
    minilm_task.set_display_name("2b. fine-tune MiniLM")

    onnx_task = optimize_onnx(data=data_task.outputs["data"], source=minilm_task.outputs["result"])
    onnx_task.set_display_name("3. ONNX INT8 + package")

    promote_task = promote(candidate=onnx_task.outputs["result"], baseline=baseline_task.outputs["result"],
                           pipeline_run_id=dsl.PIPELINE_JOB_ID_PLACEHOLDER,
                           min_gain_over_baseline=min_gain_over_baseline, max_p95_ms=max_p95_ms)
    promote_task.set_display_name("4. quality gates + promote")

    # Settings shared by every step
    for task in (data_task, baseline_task, minilm_task, onnx_task, promote_task):
        task.set_env_variable("MLFLOW_TRACKING_URI", MLFLOW_URI)
        task.set_env_variable("HF_HOME", "/tmp/hf-cache")
        task.set_cpu_request("500m").set_memory_request("1G").set_memory_limit("4G")

    # Training and optimization need more resources
    for task in (minilm_task, onnx_task):
        task.set_cpu_request("2").set_cpu_limit("4").set_memory_request("3G").set_memory_limit("8G")

    # Re-use the data step when inputs are unchanged; always re-run the rest
    for task in (baseline_task, minilm_task, onnx_task, promote_task):
        task.set_caching_options(False)


if __name__ == "__main__":
    compiler.Compiler().compile(ticket_triage_pipeline, "training_pipeline.yaml")
    print("Compiled to training_pipeline.yaml")