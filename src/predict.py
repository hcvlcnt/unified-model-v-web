"""Production inference wrapper loading SavedModel (or ONNX), tokenizer, and scaler."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from transformers import AutoTokenizer

from src.config import DEFAULT_ARTIFACTS_DIR, DEFAULT_HF_REPO_ID, ID_TO_LABEL
from src.features import (
    TabularPreprocessor,
    extract_lexical_features,
    format_text_row,
    records_to_numerical_matrix,
)


class UnifiedPredictor:
    """Loads exported artifacts and runs single or batched DNS classification."""

    def __init__(
        self,
        artifacts_dir: str | Path = DEFAULT_ARTIFACTS_DIR,
        use_onnx: bool = False,
        hf_repo_id: str | None = None,
        auto_download: bool = True,
    ) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        metadata_path = self.artifacts_dir / "metadata.json"
        if not metadata_path.exists():
            resolved_repo = (
                hf_repo_id if hf_repo_id is not None else os.environ.get("HF_REPO_ID", DEFAULT_HF_REPO_ID)
            ).strip()
            if auto_download and resolved_repo:
                try:
                    from src.hub import download_artifacts

                    print(
                        f"Local artifacts not found at '{self.artifacts_dir}'. "
                        f"Downloading from Hugging Face Hub '{resolved_repo}'..."
                    )
                    download_artifacts(target_dir=self.artifacts_dir, repo_id=resolved_repo)
                except Exception as exc:
                    raise FileNotFoundError(
                        f"Artifacts not found at '{self.artifacts_dir}' and auto-download from "
                        f"'{resolved_repo}' failed ({exc}). Run `python -m src.hub download` or "
                        "`python -m src.train`."
                    ) from exc

        if not metadata_path.exists():
            raise FileNotFoundError(
                f"Artifacts not found at '{self.artifacts_dir}'. Run `python -m src.hub download` "
                "or `python -m src.train` first."
            )

        self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        self.max_length = int(self.metadata["max_length"])
        self.threshold = float(self.metadata.get("threshold", 0.5))
        self.include_identifiers = bool(self.metadata.get("include_identifiers", False))
        self.feature_names = list(self.metadata["numerical_features"])
        raw_labels = {int(k): str(v) for k, v in self.metadata.get("id_to_label", ID_TO_LABEL).items()}
        self.id_to_label = {
            k: ("MALICIOUS" if v.upper() == "MALIGN" else v.upper()) for k, v in raw_labels.items()
        }

        self.preprocessor = TabularPreprocessor.load(self.artifacts_dir / "scaler.json")
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.artifacts_dir / "tokenizer"))

        onnx_path = self.artifacts_dir / "model.onnx"
        if use_onnx or (onnx_path.exists() and not (self.artifacts_dir / "saved_model").exists()):
            import onnxruntime as ort

            self.backend = "onnx"
            self._ort_session = ort.InferenceSession(str(onnx_path))
            self._serve_fn = None
        else:
            import tensorflow as tf

            self.backend = "tensorflow"
            loaded = tf.saved_model.load(str(self.artifacts_dir / "saved_model"))
            self._serve_fn = loaded.signatures["serving_default"]
            self._ort_session = None

    def _enrich_record(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Populate lexical features from `domain` if provided, without leaking `Domain` downstream."""
        record = dict(payload)
        raw_domain = record.pop("domain", None) or record.pop("Domain", None)
        if raw_domain:
            lexical = extract_lexical_features(str(raw_domain))
            for key, value in lexical.items():
                if record.get(key) is None:
                    record[key] = value
        if self.include_identifiers and raw_domain:
            record.setdefault("Domain", raw_domain)
        return record

    def _infer_probabilities(
        self,
        input_ids: np.ndarray,
        attention_mask: np.ndarray,
        numerical_input: np.ndarray,
    ) -> np.ndarray:
        if self.backend == "onnx":
            outputs = self._ort_session.run(
                None,
                {
                    "input_ids": input_ids.astype(np.int32),
                    "attention_mask": attention_mask.astype(np.int32),
                    "numerical_input": numerical_input.astype(np.float32),
                },
            )
            return np.asarray(outputs[0]).reshape(-1)

        import tensorflow as tf

        outputs = self._serve_fn(
            input_ids=tf.convert_to_tensor(input_ids, dtype=tf.int32),
            attention_mask=tf.convert_to_tensor(attention_mask, dtype=tf.int32),
            numerical_input=tf.convert_to_tensor(numerical_input, dtype=tf.float32),
        )
        probs = next(iter(outputs.values()))
        return probs.numpy().reshape(-1)

    def _prepare_batch_inputs(
        self, payloads: Sequence[Mapping[str, Any]]
    ) -> tuple[list[str], Any, np.ndarray, np.ndarray]:
        enriched = [self._enrich_record(p) for p in payloads]
        texts = [format_text_row(rec, include_identifiers=self.include_identifiers) for rec in enriched]
        encoded = self.tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="np",
        )
        raw_num = records_to_numerical_matrix(enriched, feature_names=self.feature_names)
        scaled_num = self.preprocessor.transform(raw_num)
        return texts, encoded, raw_num, scaled_num

    def predict_batch(self, payloads: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        """Classify a batch of DNS records (pre-extracted features or domain + metadata)."""
        if not payloads:
            return []

        _, encoded, _, scaled_num = self._prepare_batch_inputs(payloads)

        probs = self._infer_probabilities(
            encoded["input_ids"],
            encoded["attention_mask"],
            scaled_num,
        )

        results = []
        for prob in probs.tolist():
            class_id = int(prob >= self.threshold)
            results.append(
                {
                    "class_id": class_id,
                    "label": self.id_to_label[class_id],
                    "probability": round(float(prob), 6),
                }
            )
        return results

    def predict_one(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Classify a single DNS record."""
        return self.predict_batch([payload])[0]

    def trace_one(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Classify a single record and return intermediate tokens and scaled features for visualization."""
        start = time.perf_counter()
        texts, encoded, raw_num, scaled_num = self._prepare_batch_inputs([payload])
        prob = float(
            self._infer_probabilities(
                encoded["input_ids"],
                encoded["attention_mask"],
                scaled_num,
            )[0]
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        class_id = int(prob >= self.threshold)

        ids = encoded["input_ids"][0].tolist()
        mask = encoded["attention_mask"][0].tolist()
        active_ids = [tid for tid, m in zip(ids, mask) if m == 1]
        active_tokens = self.tokenizer.convert_ids_to_tokens(active_ids)

        return {
            "prediction": {
                "class_id": class_id,
                "label": self.id_to_label[class_id],
                "probability": round(prob, 6),
                "threshold": self.threshold,
            },
            "latency_ms": round(elapsed_ms, 2),
            "domain_anonymized": not self.include_identifiers,
            "formatted_text": texts[0],
            "tokens": [{"token": tok, "id": int(tid)} for tok, tid in zip(active_tokens, active_ids)],
            "max_length": self.max_length,
            "raw_numerical": {
                name: round(float(val), 4) for name, val in zip(self.feature_names, raw_num[0].tolist())
            },
            "scaled_numerical": {
                name: round(float(val), 4) for name, val in zip(self.feature_names, scaled_num[0].tolist())
            },
        }
