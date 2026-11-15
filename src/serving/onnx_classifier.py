"""MLflow model-from-code: tokenizer + INT8 ONNX MiniLM, returns intent + confidence."""
import json

import numpy as np
import pandas as pd
import mlflow
from mlflow.pyfunc import PythonModel


class OnnxTicketClassifier(PythonModel):
    def load_context(self, context):
        import onnxruntime as ort
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(context.artifacts["tokenizer_dir"])
        with open(context.artifacts["label_map"]) as f:
            self.id2label = {int(k): v for k, v in json.load(f)["id2label"].items()}
        with open(context.artifacts["config"]) as f:
            self.max_length = int(json.load(f)["max_length"])

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1          # one request = one thread; scale with replicas
        self.session = ort.InferenceSession(
            context.artifacts["onnx_model"], sess_options=opts, providers=["CPUExecutionProvider"]
        )

    def predict(self, context, model_input, params=None):
        texts = model_input["text"].astype(str).tolist()

        enc = self.tokenizer(texts, truncation=True, max_length=self.max_length,
                             padding=True, return_tensors="np")
        logits = self.session.run(["logits"], {
            "input_ids": enc["input_ids"].astype(np.int64),
            "attention_mask": enc["attention_mask"].astype(np.int64),
        })[0]

        # softmax turns logits into probabilities
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = exp / exp.sum(axis=1, keepdims=True)
        ids = probs.argmax(axis=1)

        return pd.DataFrame({
            "label_id": ids.astype(int),
            "label": [self.id2label[int(i)] for i in ids],
            "score": probs.max(axis=1).astype(float),
        })


mlflow.models.set_model(OnnxTicketClassifier())
