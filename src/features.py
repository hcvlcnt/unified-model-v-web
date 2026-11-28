"""Feature preprocessing, anonymization-safe text formatting, and lexical extraction."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from src.config import (
    BOOLEAN_NUMERICAL_FEATURES,
    NUMERICAL_FEATURES,
    TEXT_IDENTIFIER_FEATURES,
    TEXT_METADATA_FEATURES,
)

_VOWELS = frozenset("aeiou")
_CONSONANTS = frozenset("bcdfghjklmnpqrstvwxyz")
_NULL_TOKENS = frozenset({"", "none", "null", "nan", "na"})


def parse_bool_to_int(value: Any) -> int:
    """Convert boolean, numeric, or string flag representations into 0 or 1."""
    if value is None:
        return 0
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        if math.isnan(float(value)):
            return 0
        return int(float(value) != 0.0)
    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "yes", "y", "sim"}:
        return 1
    return 0


def parse_numeric_value(value: Any, is_boolean: bool = False) -> float:
    """Parse a single numerical or boolean feature value safely."""
    if is_boolean:
        return float(parse_bool_to_int(value))
    if value is None:
        return 0.0
    if isinstance(value, bool):
        return float(int(value))
    if isinstance(value, (int, float, np.integer, np.floating)):
        val = float(value)
        return 0.0 if math.isnan(val) or math.isinf(val) else val
    text = str(value).strip().lower()
    if text in _NULL_TOKENS:
        return 0.0
    try:
        val = float(text)
    except ValueError:
        return 0.0
    return 0.0 if math.isnan(val) or math.isinf(val) else val


def records_to_numerical_matrix(
    records: Sequence[Mapping[str, Any]],
    feature_names: Sequence[str] = NUMERICAL_FEATURES,
) -> np.ndarray:
    """Convert a list of feature dicts/rows into an ordered float32 matrix."""
    bool_set = frozenset(BOOLEAN_NUMERICAL_FEATURES)
    matrix = np.zeros((len(records), len(feature_names)), dtype=np.float32)
    for row_idx, record in enumerate(records):
        for col_idx, name in enumerate(feature_names):
            matrix[row_idx, col_idx] = parse_numeric_value(
                record.get(name),
                is_boolean=(name in bool_set),
            )
    return matrix


def prepare_numerical_dataframe(df: Any) -> np.ndarray:
    """Extract and sanitize the ordered 26-column numerical matrix from a pandas DataFrame."""
    bool_set = frozenset(BOOLEAN_NUMERICAL_FEATURES)
    columns = []
    for name in NUMERICAL_FEATURES:
        if name not in df.columns:
            columns.append(np.zeros(len(df), dtype=np.float32))
            continue
        series = df[name]
        if name in bool_set:
            arr = np.array([parse_bool_to_int(v) for v in series.tolist()], dtype=np.float32)
        else:
            arr = series.fillna(0).to_numpy(dtype=np.float32, copy=True)
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        columns.append(arr)
    return np.column_stack(columns).astype(np.float32)


def _clean_text_token(value: Any) -> str:
    if value is None:
        return "unknown"
    if isinstance(value, float) and math.isnan(value):
        return "unknown"
    text = str(value).strip()
    if text.lower() in _NULL_TOKENS:
        return "unknown"
    return text


def format_text_row(
    record: Mapping[str, Any],
    include_identifiers: bool = False,
) -> str:
    """Format DNS metadata into a structured text string for DistilBERT.

    Excludes Domain and Ip by default so anonymization is preserved and
    dataset row-ID leakage cannot be memorized by the transformer.
    """
    field_labels = {
        "DNSRecordType": "record",
        "CountryCode": "country",
        "RegisteredCountry": "reg_country",
        "RegisteredOrg": "org",
        "TLD": "tld",
        "Domain": "domain",
        "Ip": "ip",
    }
    fields = list(TEXT_METADATA_FEATURES)
    if include_identifiers:
        fields.extend(TEXT_IDENTIFIER_FEATURES)

    parts = [f"{field_labels[col]}: {_clean_text_token(record.get(col))}" for col in fields]
    return " | ".join(parts)


def build_text_list(df: Any, include_identifiers: bool = False) -> list[str]:
    """Convert all rows of a pandas DataFrame into formatted text inputs."""
    fields = list(TEXT_METADATA_FEATURES)
    if include_identifiers:
        fields.extend(TEXT_IDENTIFIER_FEATURES)
    records = df[fields].to_dict(orient="records")
    return [format_text_row(rec, include_identifiers=include_identifiers) for rec in records]


class TabularPreprocessor:
    """Min-max scaler serialized as portable JSON without pickle dependencies."""

    def __init__(
        self,
        feature_names: Sequence[str] = NUMERICAL_FEATURES,
        data_min: np.ndarray | None = None,
        data_max: np.ndarray | None = None,
        clip: bool = True,
    ) -> None:
        self.feature_names = list(feature_names)
        self.data_min = data_min
        self.data_max = data_max
        self.clip = clip

    def fit(self, matrix: np.ndarray) -> "TabularPreprocessor":
        """Compute per-column min and max on the training matrix."""
        if matrix.ndim != 2 or matrix.shape[1] != len(self.feature_names):
            raise ValueError(
                f"Expected matrix with {len(self.feature_names)} columns, got shape {matrix.shape}"
            )
        self.data_min = np.min(matrix, axis=0).astype(np.float32)
        self.data_max = np.max(matrix, axis=0).astype(np.float32)
        return self

    def transform(self, matrix: np.ndarray) -> np.ndarray:
        """Scale a numerical matrix to [0, 1] using fitted training bounds."""
        if self.data_min is None or self.data_max is None:
            raise RuntimeError("TabularPreprocessor must be fitted before calling transform().")
        span = self.data_max - self.data_min
        safe_span = np.where(span == 0.0, 1.0, span)
        scaled = (matrix.astype(np.float32) - self.data_min) / safe_span
        if self.clip:
            scaled = np.clip(scaled, 0.0, 1.0)
        return scaled.astype(np.float32)

    def fit_transform(self, matrix: np.ndarray) -> np.ndarray:
        """Fit on matrix and return the scaled matrix."""
        return self.fit(matrix).transform(matrix)

    def save(self, path: str | Path) -> None:
        """Save scaler bounds and feature order to JSON."""
        if self.data_min is None or self.data_max is None:
            raise RuntimeError("Cannot save an unfitted TabularPreprocessor.")
        payload = {
            "feature_names": self.feature_names,
            "data_min": [float(x) for x in self.data_min.tolist()],
            "data_max": [float(x) for x in self.data_max.tolist()],
            "clip": self.clip,
        }
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "TabularPreprocessor":
        """Load scaler bounds and feature order from JSON."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            feature_names=payload["feature_names"],
            data_min=np.array(payload["data_min"], dtype=np.float32),
            data_max=np.array(payload["data_max"], dtype=np.float32),
            clip=bool(payload.get("clip", True)),
        )


def _shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def _max_consecutive(text: str, predicate) -> int:
    best = 0
    current = 0
    for ch in text:
        if predicate(ch):
            current += 1
            if current > best:
                best = current
        else:
            current = 0
    return best


def extract_lexical_features(domain: str) -> dict[str, Any]:
    """Compute lexical DNS features from a raw domain without retaining the domain string.

    This enables real-time production inference from a domain name while keeping
    the model input anonymous (no raw Domain or IP identifier is passed downstream).
    """
    cleaned = domain.strip().lower().rstrip(".")
    if "://" in cleaned:
        cleaned = cleaned.split("://", 1)[1]
    cleaned = cleaned.split("/", 1)[0].split(":", 1)[0]

    labels = [part for part in cleaned.split(".") if part]
    tld = labels[-1] if len(labels) >= 2 else ""
    subdomain_str = ".".join(labels[:-2]) if len(labels) > 2 else ""
    subdomain_count = max(0, len(labels) - 2)

    # Label separators ('.') are structural, not strange/special characters in the dataset.
    body = "".join(labels)
    length = max(len(body), 1)
    consonants = sum(1 for ch in body if ch in _CONSONANTS)
    vowels = sum(1 for ch in body if ch in _VOWELS)
    digits = sum(1 for ch in body if ch.isdigit())
    specials = sum(1 for ch in body if not ch.isalnum())

    return {
        "SubdomainNumber": subdomain_count,
        "Entropy": round(_shannon_entropy(cleaned), 2),
        "EntropyOfSubDomains": round(_shannon_entropy(subdomain_str), 2),
        "StrangeCharacters": digits + specials,
        "ConsoantRatio": round(consonants / length, 2),
        "NumericRatio": round(digits / length, 2),
        "SpecialCharRatio": round(specials / length, 2),
        "VowelRatio": round(vowels / length, 2),
        "ConsoantSequence": _max_consecutive(body, lambda c: c in _CONSONANTS),
        "VowelSequence": _max_consecutive(body, lambda c: c in _VOWELS),
        "NumericSequence": _max_consecutive(body, str.isdigit),
        "SpecialCharSequence": _max_consecutive(body, lambda c: not c.isalnum()),
        "DomainLength": len(cleaned),
        "TLD": tld or "unknown",
    }
