"""Step 4: export the fine-tuned MiniLM to ONNX, quantize it to INT8, compare, and package it for serving.

Reads the model URI from the train_minilm step's output file. This step does NOT register or promote.

Example:
    python src/steps/optimize_onnx.py --source outputs/train_minilm.json --output outputs/optimize_onnx.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
import transformers
import mlflow
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.shape_inference import quant_pre_process

from ticket_triage.config import TRACKING_URI, setup_logging
from ticket_triage.data import load_splits
from ticket_triage.io import read_output, write_output
from ticket_triage.metrics import classification_metrics, latency_ms

log = setup_logging("optimize_onnx")


class LogitsOnly(torch.nn.Module):
    """ONNX needs plain tensors in and out; return just the logits."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def export_onnx(model, tokenizer, path: Path):
    sample = tokenizer(["I still haven't received my new card", "Where is my money?"],
                       padding=True, return_tensors="pt")
    batch, seq = torch.export.Dim("batch"), torch.export.Dim("seq")
    torch.onnx.export(
        LogitsOnly(model).eval(), (sample["input_ids"], sample["attention_mask"]), str(path),
        input_names=["input_ids", "attention_mask"], output_names=["logits"],
        dynamic_shapes={"input_ids": {0: batch, 1: seq}, "attention_mask": {0: batch, 1: seq}},
        opset_version=18, dynamo=True, external_data=False,
    )
    onnx.checker.check_model(str(path))


def make_session(path: Path, threads: int):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default="outputs/train_minilm.json", help="output file of train_minilm")
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--output", default="outputs/optimize_onnx.json")
    parser.add_argument("--work-dir", default="models/onnx")
    parser.add_argument("--serving-code", default="src/serving/onnx_classifier.py")
    parser.add_argument("--threads", type=int, default=1, help="same thread count for every variant")
    parser.add_argument("--experiment", default="banking77-onnx")
    args = parser.parse_args()

    source = read_output(args.source)
    max_length = int(source.get("max_length", 64))
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)

    mlflow.set_tracking_uri(TRACKING_URI)
    components = mlflow.transformers.load_model(source["model_uri"], return_type="components")
    pt_model, tokenizer = components["model"].eval(), components["tokenizer"]
    _, val_df, test_df, _ = load_splits(Path(args.data_dir))

    # 1. Export and check the ONNX model matches PyTorch
    fp32_path, prep_path, int8_path = work_dir / "model-fp32.onnx", work_dir / "model-fp32-prep.onnx", work_dir / "model-int8.onnx"
    export_onnx(pt_model, tokenizer, fp32_path)
    fp32_sess = make_session(fp32_path, args.threads)
    chk = tokenizer(["What exchange rate do you use for euros?"], return_tensors="np")
    onnx_logits = fp32_sess.run(["logits"], {"input_ids": chk["input_ids"].astype(np.int64),
                                             "attention_mask": chk["attention_mask"].astype(np.int64)})[0]
    with torch.no_grad():
        pt_logits = pt_model(input_ids=torch.tensor(chk["input_ids"]),
                             attention_mask=torch.tensor(chk["attention_mask"])).logits.numpy()
    max_diff = float(np.abs(onnx_logits - pt_logits).max())
    if max_diff > 1e-3:
        raise RuntimeError(f"ONNX export does not match PyTorch (max diff {max_diff:.2e})")
    log.info("ONNX FP32 matches PyTorch (max diff %.2e)", max_diff)

    # 2. Quantize to INT8
    quant_pre_process(str(fp32_path), str(prep_path), skip_symbolic_shape=True)
    quantize_dynamic(str(prep_path), str(int8_path), weight_type=QuantType.QInt8)
    int8_sess = make_session(int8_path, args.threads)

    # 3. Compare PyTorch FP32, ONNX FP32 and ONNX INT8
    def predict_pytorch(texts):
        enc = tokenizer(texts, truncation=True, max_length=max_length, padding=True, return_tensors="pt")
        with torch.no_grad():
            return pt_model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits.numpy()

    def onnx_predict(sess):
        def predict(texts):
            enc = tokenizer(texts, truncation=True, max_length=max_length, padding=True, return_tensors="np")
            return sess.run(["logits"], {"input_ids": enc["input_ids"].astype(np.int64),
                                         "attention_mask": enc["attention_mask"].astype(np.int64)})[0]
        return predict

    def predict_labels(fn, df, bs=64):
        texts = df["text"].tolist()
        return np.concatenate([fn(texts[i:i + bs]).argmax(axis=1) for i in range(0, len(texts), bs)])

    variants = {"pytorch_fp32": predict_pytorch, "onnx_fp32": onnx_predict(fp32_sess), "onnx_int8": onnx_predict(int8_sess)}
    sizes = {"pytorch_fp32": source.get("model_size_mb", np.nan),
             "onnx_fp32": fp32_path.stat().st_size / 1e6, "onnx_int8": int8_path.stat().st_size / 1e6}
    rows = []
    for name, fn in variants.items():
        row = {"variant": name,
               **classification_metrics(val_df["label"], predict_labels(fn, val_df), "val"),
               **classification_metrics(test_df["label"], predict_labels(fn, test_df), "test"),
               **latency_ms(lambda t: fn([t]), val_df["text"].tolist()),
               "size_mb": sizes[name]}
        rows.append(row)
        log.info("%-13s val_macro_f1=%.4f p95=%.2fms", name, row["val_macro_f1"], row["latency_p95_ms"])

    results = pd.DataFrame(rows).set_index("variant")
    base = results.loc["pytorch_fp32"]
    results["speedup_vs_pytorch"] = base["latency_p95_ms"] / results["latency_p95_ms"]
    results["f1_drop_vs_pytorch"] = base["val_macro_f1"] - results["val_macro_f1"]
    int8 = results.loc["onnx_int8"]

    # 4. Log the comparison and package the INT8 model for serving
    tokenizer_dir, config_path = work_dir / "tokenizer", work_dir / "serving_config.json"
    tokenizer.save_pretrained(str(tokenizer_dir))
    config_path.write_text(json.dumps({"max_length": max_length}))

    mlflow.set_experiment(args.experiment)
    with mlflow.start_run(run_name="minilm-onnx-int8") as run:
        mlflow.set_tag("stage", "optimization")
        mlflow.log_params({"source_model_uri": source["model_uri"], "source_run_id": source["run_id"],
                           "opset": 18, "quantization": "dynamic_int8_weights",
                           "max_length": max_length, "num_threads": args.threads})
        for variant, r in results.iterrows():
            mlflow.log_metrics({f"{variant}_{k}": float(v) for k, v in r.items() if pd.notna(v)})
        mlflow.log_metrics({"val_macro_f1": float(int8["val_macro_f1"]), "test_macro_f1": float(int8["test_macro_f1"]),
                            "latency_p95_ms": float(int8["latency_p95_ms"]), "model_size_mb": float(int8["size_mb"])})
        mlflow.log_table(results.reset_index(), artifact_file="evaluation/variant_comparison.json")

        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=args.serving_code,
            artifacts={"onnx_model": str(int8_path), "tokenizer_dir": str(tokenizer_dir),
                       "label_map": str(Path(args.data_dir) / "label_map.json"), "config": str(config_path)},
            input_example=pd.DataFrame({"text": ["I still haven't received my new card"]}),
            pip_requirements=[f"mlflow=={mlflow.__version__}", f"onnxruntime=={ort.__version__}",
                              f"transformers=={transformers.__version__}", "pandas", "numpy"],
        )

    # 5. Smoke test the packaged model, exactly as a server would load it
    loaded = mlflow.pyfunc.load_model(info.model_uri)
    sample = loaded.predict(pd.DataFrame({"text": ["Someone stole my card, please block it"]}))
    log.info("Packaged model prediction: %s", sample.to_dict("records"))

    write_output(args.output, {
        "model_type": "minilm_onnx_int8",
        "run_id": run.info.run_id,
        "model_uri": info.model_uri,
        "source_model_uri": source["model_uri"],
        "val_macro_f1": float(int8["val_macro_f1"]),
        "test_macro_f1": float(int8["test_macro_f1"]),
        "latency_p95_ms": float(int8["latency_p95_ms"]),
        "model_size_mb": float(int8["size_mb"]),
        "f1_drop_vs_pytorch": float(int8["f1_drop_vs_pytorch"]),
        "speedup_vs_pytorch": float(int8["speedup_vs_pytorch"]),
    })


if __name__ == "__main__":
    main()