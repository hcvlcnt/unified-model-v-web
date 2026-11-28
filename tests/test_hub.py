"""Unit tests for Hugging Face Hub Model Card generation, upload validation, and download."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.hub import build_model_card, download_artifacts, upload_artifacts


class TestHuggingFaceHubIntegration(unittest.TestCase):
    def test_build_model_card_includes_yaml_frontmatter_and_metrics(self) -> None:
        metadata = {
            "backbone": "distilbert/distilbert-base-uncased",
            "max_length": 48,
            "numerical_features": ["ASN", "Entropy"],
        }
        metrics = {
            "accuracy": 0.99405,
            "precision": 0.99818,
            "recall": 0.9899,
            "f1": 0.99403,
            "roc_auc": 0.99984,
            "test_samples": 20000,
        }
        card = build_model_card("cavalcant/unified-dns-classifier", metadata, metrics)
        self.assertTrue(card.startswith("---\nlicense: mit"))
        self.assertIn("cavalcant/unified-dns-classifier", card)
        self.assertIn("99.41%", card)
        self.assertIn("0.9998", card)

    @patch("huggingface_hub.snapshot_download")
    def test_download_artifacts_invokes_snapshot_download(self, mock_snapshot: MagicMock) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "v1"
            returned = download_artifacts(target_dir=dest, repo_id="cavalcant/unified-dns-classifier")
            self.assertEqual(returned, dest)
            self.assertTrue(dest.exists())
            mock_snapshot.assert_called_once()
            kwargs = mock_snapshot.call_args.kwargs
            self.assertEqual(kwargs["repo_id"], "cavalcant/unified-dns-classifier")
            self.assertEqual(kwargs["local_dir"], str(dest))

    @patch("huggingface_hub.HfApi")
    def test_upload_artifacts_validates_writes_readme_and_uploads(self, mock_api_cls: MagicMock) -> None:
        mock_api = MagicMock()
        mock_api_cls.return_value = mock_api

        with tempfile.TemporaryDirectory() as tmp:
            art_dir = Path(tmp) / "v1"
            (art_dir / "tokenizer").mkdir(parents=True)
            (art_dir / "saved_model").mkdir(parents=True)
            (art_dir / "metadata.json").write_text(
                json.dumps({"backbone": "distilbert/distilbert-base-uncased", "max_length": 48, "numerical_features": ["ASN"]}),
                encoding="utf-8",
            )
            (art_dir / "scaler.json").write_text("{}", encoding="utf-8")

            url = upload_artifacts(
                artifacts_dir=art_dir,
                repo_id="cavalcant/unified-dns-classifier",
                token="hf_dummy",
            )
            self.assertEqual(url, "https://huggingface.co/cavalcant/unified-dns-classifier")
            self.assertTrue((art_dir / "README.md").exists())
            mock_api.create_repo.assert_called_once_with(
                repo_id="cavalcant/unified-dns-classifier",
                repo_type="model",
                private=False,
                exist_ok=True,
            )
            mock_api.upload_folder.assert_called_once()


if __name__ == "__main__":
    unittest.main()
