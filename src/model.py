"""Serializable multimodal Keras model combining DistilBERT and an MLP."""

from __future__ import annotations

import os

# Required for HuggingFace TFAutoModel compatibility on TensorFlow 2.16+ (Keras 2 legacy API).
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import tensorflow as tf

try:
    import tf_keras as keras
    from tf_keras import layers
except ImportError:  # Fallback for TensorFlow <= 2.15 where tf.keras is already Keras 2.
    keras = tf.keras
    layers = tf.keras.layers

from transformers import AutoConfig, TFAutoModel

from src.config import DEFAULT_BACKBONE, DEFAULT_MAX_LENGTH, NUMERICAL_FEATURES


def _load_tf_backbone(backbone_name: str, config: AutoConfig) -> TFAutoModel:
    """Load a TF backbone, working around safetensors>=0.8 non-iterable safe_open."""
    try:
        return TFAutoModel.from_pretrained(backbone_name, config=config)
    except TypeError as exc:
        if "safe_open" not in str(exc):
            raise
        from safetensors.tensorflow import load_file
        from transformers.modeling_tf_pytorch_utils import load_pytorch_state_dict_in_tf2_model
        from transformers.utils.hub import cached_file

        encoder = TFAutoModel.from_config(config)
        encoder.build_in_name_scope()
        weights_path = cached_file(backbone_name, "model.safetensors")
        state_dict = load_file(weights_path)
        return load_pytorch_state_dict_in_tf2_model(
            encoder,
            state_dict,
            tf_inputs=False,
            allow_missing_keys=True,
        )


class DistilBertClsLayer(layers.Layer):
    """Wraps TFAutoModel so its [CLS] representation runs inside a pure Keras graph."""

    def __init__(self, backbone_name: str = DEFAULT_BACKBONE, trainable_backbone: bool = True, **kwargs):
        super().__init__(**kwargs)
        self.backbone_name = backbone_name
        self.trainable_backbone = trainable_backbone
        config = AutoConfig.from_pretrained(backbone_name)
        self.encoder = _load_tf_backbone(backbone_name, config)
        self.encoder.trainable = trainable_backbone

    def call(self, inputs, training=False):
        input_ids, attention_mask = inputs
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            training=training and self.trainable_backbone,
        )
        return outputs.last_hidden_state[:, 0, :]

    def get_config(self):
        base = super().get_config()
        base.update(
            {
                "backbone_name": self.backbone_name,
                "trainable_backbone": self.trainable_backbone,
            }
        )
        return base


def build_unified_model(
    backbone_name: str = DEFAULT_BACKBONE,
    max_length: int = DEFAULT_MAX_LENGTH,
    num_numerical_features: int = len(NUMERICAL_FEATURES),
    trainable_backbone: bool = True,
    dropout_rate: float = 0.2,
) -> keras.Model:
    """Build an end-to-end trainable and SavedModel-exportable multimodal classifier."""
    input_ids = keras.Input(shape=(max_length,), dtype=tf.int32, name="input_ids")
    attention_mask = keras.Input(shape=(max_length,), dtype=tf.int32, name="attention_mask")
    numerical_input = keras.Input(
        shape=(num_numerical_features,), dtype=tf.float32, name="numerical_input"
    )

    # Textual branch (DistilBERT [CLS] projection)
    cls_embedding = DistilBertClsLayer(
        backbone_name=backbone_name,
        trainable_backbone=trainable_backbone,
        name="distilbert_cls",
    )([input_ids, attention_mask])
    text_branch = layers.Dropout(dropout_rate, name="text_dropout")(cls_embedding)
    text_branch = layers.Dense(64, activation="relu", name="text_proj")(text_branch)

    # Numerical branch (MLP matching the project's tabular architecture)
    num_branch = layers.Dense(64, activation="relu", name="num_dense_1")(numerical_input)
    num_branch = layers.Dense(32, activation="relu", name="num_dense_2")(num_branch)
    num_branch = layers.Dense(16, activation="relu", name="num_dense_3")(num_branch)

    # Trainable fusion head
    fused = layers.Concatenate(name="fusion_concat")([text_branch, num_branch])
    fused = layers.Dense(32, activation="relu", name="fusion_dense")(fused)
    fused = layers.Dropout(dropout_rate, name="fusion_dropout")(fused)
    prob = layers.Dense(1, activation="sigmoid", name="malicious_prob")(fused)

    return keras.Model(
        inputs={
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "numerical_input": numerical_input,
        },
        outputs=prob,
        name="unified_dns_classifier",
    )
