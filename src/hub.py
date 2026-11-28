"""Hugging Face Hub integration for uploading, downloading, and documenting model artifacts."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Mapping

from src.config import DEFAULT_ARTIFACTS_DIR, DEFAULT_HF_REPO_ID


def build_model_card(
    repo_id: str,
    metadata: Mapping[str, Any],
    metrics: Mapping[str, Any] | None = None,
) -> str:
    """Generate a Hugging Face Hub Model Card (YAML frontmatter + English documentation)."""
    backbone = metadata.get("backbone", "distilbert/distilbert-base-uncased")
    max_len = metadata.get("max_length", 48)
    num_feats = len(metadata.get("numerical_features", []))

    metrics_section = ""
    if metrics:
        acc = metrics.get("accuracy", 0.0) * 100
        prec = metrics.get("precision", 0.0) * 100
        rec = metrics.get("recall", 0.0) * 100
        f1 = metrics.get("f1", 0.0) * 100
        auc = metrics.get("roc_auc")
        samples = metrics.get("test_samples", 20000)
        auc_str = f"{auc:.4f}" if isinstance(auc, (int, float)) else "N/A"
        metrics_section = f"""
## Holdout Evaluation ({samples:,} Stratified Unseen Samples)

| Metric | Score |
| :--- | :---: |
| **Accuracy** | **{acc:.2f}%** |
| **Precision** | **{prec:.2f}%** |
| **Recall** | **{rec:.2f}%** |
| **F1-Score** | **{f1:.2f}%** |
| **ROC-AUC** | **{auc_str}** |
"""

    return f"""---
license: mit
library_name: tensorflow
pipeline_tag: text-classification
base_model: {backbone}
tags:
  - cybersecurity
  - dns
  - threat-detection
  - phishing
  - dga
  - multimodal
  - distilbert
  - tabular-mlp
  - onnx
---

# 🛡️ Unified DNS Classifier (`{repo_id}`)

Privacy-preserving multimodal binary classifier (`BENIGN` vs `MALICIOUS`) for real-time DNS threat detection (Phishing & DGA).

- **Source Code, FastAPI SSE Server & React Console:** [github.com/hcvlcnt/unified-model-v-web](https://github.com/hcvlcnt/unified-model-v-web)
- **Textual Branch:** `{backbone}` (`max_length={max_len}`) over generalized DNS/WHOIS metadata (`DNSRecordType`, `CountryCode`, `RegisteredCountry`, `RegisteredOrg`, `TLD`) → `[CLS]` (768d) → `Dense(64, ReLU)`
- **Numerical Branch:** 3-layer Tabular MLP (`{num_feats} → 64 → 32 → 16`) over MinMax-scaled lexical, Shannon entropy, email-auth (`SPF`/`DKIM`/`DMARC`), and reputation signals
- **Privacy & Anti-Leakage:** Raw `Domain` and `Ip` strings are strictly omitted from the Transformer input; lexical features are computed exclusively in RAM at the edge and discarded prior to inference.
{metrics_section}
## Included Artifacts

- `saved_model/` — TensorFlow SavedModel graph (`serving_default` signature)
- `tokenizer/` — WordPiece tokenizer configuration and vocabulary
- `scaler.json` — Portable JSON MinMax bounds fitted strictly on the training split (zero `pickle` dependencies)
- `metadata.json` & `metrics.json` — Feature schema, label map (`0: BENIGN`, `1: MALICIOUS`), and holdout metrics

## Quickstart

Clone the main repository — `UnifiedPredictor` automatically downloads this artifact bundle on first startup:

```bash
git clone https://github.com/hcvlcnt/unified-model-v-web.git
cd unified-model-v-web
pip install -r requirements.txt
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

Or download the artifacts explicitly via CLI:

```bash
python -m src.hub download --repo-id {repo_id} --artifacts-dir artifacts/v1
```
"""


def download_artifacts(
    target_dir: str | Path = DEFAULT_ARTIFACTS_DIR,
    repo_id: str = DEFAULT_HF_REPO_ID,
    revision: str | None = None,
    token: str | None = None,
) -> Path:
    """Download exported model artifacts from Hugging Face Hub into `target_dir`."""
    from huggingface_hub import snapshot_download

    dest = Path(target_dir)
    dest.mkdir(parents=True, exist_ok=True)
    resolved_token = token or os.environ.get("HF_TOKEN")
    snapshot_download(
        repo_id=repo_id,
        repo_type="model",
        revision=revision,
        local_dir=str(dest),
        token=resolved_token,
    )
    return dest


def upload_artifacts(
    artifacts_dir: str | Path = DEFAULT_ARTIFACTS_DIR,
    repo_id: str = DEFAULT_HF_REPO_ID,
    private: bool = False,
    token: str | None = None,
    commit_message: str = "Upload Unified DNS Classifier v1 artifacts",
) -> str:
    """Validate local artifacts, generate README.md Model Card, and upload folder to Hugging Face Hub."""
    from huggingface_hub import HfApi

    src_dir = Path(artifacts_dir)
    metadata_path = src_dir / "metadata.json"
    scaler_path = src_dir / "scaler.json"
    tokenizer_dir = src_dir / "tokenizer"
    has_model = (src_dir / "saved_model").exists() or (src_dir / "model.onnx").exists()

    if not (metadata_path.exists() and scaler_path.exists() and tokenizer_dir.exists() and has_model):
        raise FileNotFoundError(
            f"Incomplete artifacts in '{src_dir}'. Expected metadata.json, scaler.json, tokenizer/, "
            "and saved_model/ (or model.onnx)."
        )

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metrics_path = src_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else None

    model_card_path = src_dir / "README.md"
    model_card_path.write_text(build_model_card(repo_id, metadata, metrics), encoding="utf-8")

    resolved_token = token or os.environ.get("HF_TOKEN")
    api = HfApi(token=resolved_token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(
        folder_path=str(src_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message=commit_message,
        ignore_patterns=["*.db", "*.pyc", "__pycache__/*", ".DS_Store"],
    )
    return f"https://huggingface.co/{repo_id}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Upload or download model artifacts on Hugging Face Hub.")
    sub = parser.add_subparsers(dest="command", required=True)

    default_repo = os.environ.get("HF_REPO_ID", DEFAULT_HF_REPO_ID)

    up = sub.add_parser("upload", help="Upload local artifacts directory + Model Card to Hugging Face Hub.")
    up.add_argument("--repo-id", type=str, default=default_repo, help="Target HF repo (e.g. user/model).")
    up.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    up.add_argument("--private", action="store_true", help="Create repository as private.")
    up.add_argument("--token", type=str, default=None, help="Optional HF write token (or set HF_TOKEN).")
    up.add_argument("--message", type=str, default="Upload Unified DNS Classifier v1 artifacts")

    dl = sub.add_parser("download", help="Download model artifacts from Hugging Face Hub.")
    dl.add_argument("--repo-id", type=str, default=default_repo, help="Source HF repo (e.g. user/model).")
    dl.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    dl.add_argument("--revision", type=str, default=None, help="Optional git branch, tag, or commit.")
    dl.add_argument("--token", type=str, default=None, help="Optional HF read token (or set HF_TOKEN).")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "upload":
        url = upload_artifacts(
            artifacts_dir=args.artifacts_dir,
            repo_id=args.repo_id,
            private=args.private,
            token=args.token,
            commit_message=args.message,
        )
        print(f"Successfully uploaded artifacts from '{args.artifacts_dir}' to {url}")
    elif args.command == "download":
        dest = download_artifacts(
            target_dir=args.artifacts_dir,
            repo_id=args.repo_id,
            revision=args.revision,
            token=args.token,
        )
        print(f"Successfully downloaded '{args.repo_id}' into {dest}")


if __name__ == "__main__":
    main()
