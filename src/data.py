"""Dataset loading, stratified splitting without leakage, and tf.data pipelines."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    DEFAULT_RANDOM_SEED,
    DEFAULT_TEST_SIZE,
    DEFAULT_VAL_FRACTION,
    TARGET_COLUMN,
)
from src.features import (
    TabularPreprocessor,
    build_text_list,
    prepare_numerical_dataframe,
)


@dataclass
class DatasetSplits:
    """Container holding leak-free train, validation, and test splits."""

    train_texts: list[str]
    train_num: np.ndarray
    train_labels: np.ndarray
    val_texts: list[str]
    val_num: np.ndarray
    val_labels: np.ndarray
    test_texts: list[str]
    test_num: np.ndarray
    test_labels: np.ndarray
    preprocessor: TabularPreprocessor


def load_raw_dataset(path: str | Path) -> pd.DataFrame:
    """Load the raw BenignAndMaliciousDataset CSV."""
    df = pd.read_csv(path)
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Missing target column '{TARGET_COLUMN}' in {path}")
    return df


def prepare_splits(
    df: pd.DataFrame,
    test_size: int | float = DEFAULT_TEST_SIZE,
    val_fraction: float = DEFAULT_VAL_FRACTION,
    random_state: int = DEFAULT_RANDOM_SEED,
    include_identifiers: bool = False,
) -> DatasetSplits:
    """Split dataset into stratified train/val/test sets and fit scaler on train only."""
    labels = df[TARGET_COLUMN].to_numpy(dtype=np.int32)
    indices = np.arange(len(df))

    train_val_idx, test_idx = train_test_split(
        indices,
        test_size=test_size,
        stratify=labels,
        random_state=random_state,
    )
    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=val_fraction,
        stratify=labels[train_val_idx],
        random_state=random_state,
    )

    all_texts = build_text_list(df, include_identifiers=include_identifiers)
    all_num = prepare_numerical_dataframe(df)

    preprocessor = TabularPreprocessor()
    train_num = preprocessor.fit_transform(all_num[train_idx])
    val_num = preprocessor.transform(all_num[val_idx])
    test_num = preprocessor.transform(all_num[test_idx])

    return DatasetSplits(
        train_texts=[all_texts[i] for i in train_idx],
        train_num=train_num,
        train_labels=labels[train_idx],
        val_texts=[all_texts[i] for i in val_idx],
        val_num=val_num,
        val_labels=labels[val_idx],
        test_texts=[all_texts[i] for i in test_idx],
        test_num=test_num,
        test_labels=labels[test_idx],
        preprocessor=preprocessor,
    )


def build_tf_dataset(
    texts: list[str],
    num_features: np.ndarray,
    labels: np.ndarray | None,
    tokenizer: Any,
    max_length: int,
    batch_size: int,
    shuffle: bool = False,
    seed: int = DEFAULT_RANDOM_SEED,
) -> Any:
    """Create a batched tf.data.Dataset with aligned tokenized text and numerical inputs."""
    import tensorflow as tf

    encoded = tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="np",
    )
    inputs = {
        "input_ids": encoded["input_ids"].astype(np.int32),
        "attention_mask": encoded["attention_mask"].astype(np.int32),
        "numerical_input": num_features.astype(np.float32),
    }
    if labels is None:
        ds = tf.data.Dataset.from_tensor_slices(inputs)
    else:
        ds = tf.data.Dataset.from_tensor_slices((inputs, labels.astype(np.float32)))
        if shuffle:
            ds = ds.shuffle(buffer_size=min(len(texts), 10000), seed=seed)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
