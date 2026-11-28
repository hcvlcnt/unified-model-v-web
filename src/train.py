"""End-to-end training, evaluation, and artifact export CLI for the unified model."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from transformers import AutoTokenizer

from src.config import (
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_BACKBONE,
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    DEFAULT_MAX_LENGTH,
    DEFAULT_RANDOM_SEED,
    DEFAULT_RAW_DATA_PATH,
    DEFAULT_TEST_SIZE,
    DEFAULT_VAL_FRACTION,
    ID_TO_LABEL,
    NUMERICAL_FEATURES,
)
from src.data import build_tf_dataset, load_raw_dataset, prepare_splits
from src.model import build_unified_model, keras


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and export the unified DNS classifier.")
    parser.add_argument("--data-path", type=Path, default=DEFAULT_RAW_DATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument("--backbone", type=str, default=DEFAULT_BACKBONE)
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--test-size", type=int, default=DEFAULT_TEST_SIZE)
    parser.add_argument("--val-fraction", type=float, default=DEFAULT_VAL_FRACTION)
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED)
    parser.add_argument(
        "--freeze-bert",
        action="store_true",
        help="Freeze DistilBERT weights (much faster on CPU; trains MLP and fusion head).",
    )
    parser.add_argument(
        "--include-identifiers",
        action="store_true",
        help="Include Domain and Ip in text input (off by default to prevent ID leakage).",
    )
    parser.add_argument(
        "--limit-rows",
        type=int,
        default=None,
        help="Optional row cap for quick smoke runs.",
    )
    parser.add_argument(
        "--export-onnx",
        action="store_true",
        help="Also export SavedModel to ONNX format (requires tf2onnx).",
    )
    return parser.parse_args()


def _export_saved_model(model: keras.Model, export_dir: Path, max_length: int) -> None:
    import tensorflow as tf

    @tf.function(
        input_signature=[
            {
                "input_ids": tf.TensorSpec([None, max_length], tf.int32, name="input_ids"),
                "attention_mask": tf.TensorSpec([None, max_length], tf.int32, name="attention_mask"),
                "numerical_input": tf.TensorSpec(
                    [None, len(NUMERICAL_FEATURES)], tf.float32, name="numerical_input"
                ),
            }
        ]
    )
    def serve(inputs):
        return {"malicious_prob": model(inputs, training=False)}

    tf.saved_model.save(model, str(export_dir), signatures={"serving_default": serve})


def _export_onnx(saved_model_dir: Path, onnx_path: Path) -> None:
    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            "-m",
            "tf2onnx.convert",
            "--saved-model",
            str(saved_model_dir),
            "--output",
            str(onnx_path),
            "--opset",
            "17",
        ],
        check=True,
    )


def main() -> None:
    args = parse_args()
    import tensorflow as tf

    tf.keras.utils.set_random_seed(args.seed)

    df = load_raw_dataset(args.data_path)
    if args.limit_rows is not None:
        df = df.sample(n=min(args.limit_rows, len(df)), random_state=args.seed).reset_index(drop=True)
        test_size = max(1, int(len(df) * 0.2))
    else:
        test_size = args.test_size

    splits = prepare_splits(
        df,
        test_size=test_size,
        val_fraction=args.val_fraction,
        random_state=args.seed,
        include_identifiers=args.include_identifiers,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.backbone)
    train_ds = build_tf_dataset(
        splits.train_texts,
        splits.train_num,
        splits.train_labels,
        tokenizer=tokenizer,
        max_length=args.max_length,
        batch_size=args.batch_size,
        shuffle=True,
        seed=args.seed,
    )
    val_ds = build_tf_dataset(
        splits.val_texts,
        splits.val_num,
        splits.val_labels,
        tokenizer=tokenizer,
        max_length=args.max_length,
        batch_size=args.batch_size,
    )
    test_ds = build_tf_dataset(
        splits.test_texts,
        splits.test_num,
        splits.test_labels,
        tokenizer=tokenizer,
        max_length=args.max_length,
        batch_size=args.batch_size,
    )

    model = build_unified_model(
        backbone_name=args.backbone,
        max_length=args.max_length,
        num_numerical_features=len(NUMERICAL_FEATURES),
        trainable_backbone=not args.freeze_bert,
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=args.learning_rate),
        loss="binary_crossentropy",
        metrics=[
            keras.metrics.BinaryAccuracy(name="accuracy"),
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
            keras.metrics.AUC(name="auc"),
        ],
    )

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=2,
            restore_best_weights=True,
        )
    ]

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
    )

    probs = model.predict(test_ds).reshape(-1)
    preds = (probs >= 0.5).astype(int)
    y_true = splits.test_labels

    metrics = {
        "accuracy": float(accuracy_score(y_true, preds)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probs)) if len(np.unique(y_true)) > 1 else None,
        "confusion_matrix": confusion_matrix(y_true, preds).tolist(),
        "test_samples": int(len(y_true)),
    }

    output_dir = args.output_dir
    saved_model_dir = output_dir / "saved_model"
    tokenizer_dir = output_dir / "tokenizer"
    output_dir.mkdir(parents=True, exist_ok=True)

    _export_saved_model(model, saved_model_dir, args.max_length)
    tokenizer.save_pretrained(str(tokenizer_dir))
    splits.preprocessor.save(output_dir / "scaler.json")

    metadata = {
        "backbone": args.backbone,
        "max_length": args.max_length,
        "threshold": 0.5,
        "include_identifiers": args.include_identifiers,
        "numerical_features": NUMERICAL_FEATURES,
        "id_to_label": ID_TO_LABEL,
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    if args.export_onnx:
        _export_onnx(saved_model_dir, output_dir / "model.onnx")

    print(f"Artifacts exported to {output_dir}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
