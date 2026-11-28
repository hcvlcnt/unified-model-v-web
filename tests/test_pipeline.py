"""Unit tests for feature schema, anonymization-safe formatting, scaling, and lexical extraction."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.config import NUMERICAL_FEATURES
from src.features import (
    TabularPreprocessor,
    extract_lexical_features,
    format_text_row,
    parse_bool_to_int,
    records_to_numerical_matrix,
)


class TestFeaturesAndAnonymization(unittest.TestCase):
    def test_bool_parsing(self) -> None:
        self.assertEqual(parse_bool_to_int(True), 1)
        self.assertEqual(parse_bool_to_int(False), 0)
        self.assertEqual(parse_bool_to_int("True"), 1)
        self.assertEqual(parse_bool_to_int("false"), 0)
        self.assertEqual(parse_bool_to_int(None), 0)

    def test_format_text_row_excludes_identifiers_by_default(self) -> None:
        row = {
            "Domain": "4455",
            "Ip": "16984",
            "DNSRecordType": "A",
            "CountryCode": "null",
            "RegisteredCountry": None,
            "RegisteredOrg": "CLOUDFLARENET",
            "TLD": "online",
        }
        safe_text = format_text_row(row)
        self.assertNotIn("4455", safe_text)
        self.assertNotIn("16984", safe_text)
        self.assertIn("record: A", safe_text)
        self.assertIn("country: unknown", safe_text)
        self.assertIn("org: CLOUDFLARENET", safe_text)
        self.assertIn("tld: online", safe_text)

        with_ids = format_text_row(row, include_identifiers=True)
        self.assertIn("domain: 4455", with_ids)
        self.assertIn("ip: 16984", with_ids)

    def test_lexical_feature_extraction(self) -> None:
        feats = extract_lexical_features("https://sub1.login-verify99.online/auth")
        self.assertEqual(feats["TLD"], "online")
        self.assertEqual(feats["SubdomainNumber"], 1)
        self.assertGreater(feats["Entropy"], 3.0)
        self.assertEqual(feats["NumericSequence"], 2)
        self.assertEqual(feats["DomainLength"], len("sub1.login-verify99.online"))

    def test_numerical_matrix_and_preprocessor_roundtrip(self) -> None:
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed in current python environment")

        records = [
            {
                "ASN": -1,
                "DomainLength": 10,
                "IpReputation": "False",
                "DomainInAlexaDB": True,
            },
            {
                "ASN": 15169,
                "DomainLength": 110,
                "IpReputation": "True",
                "DomainInAlexaDB": 0,
            },
        ]
        matrix = records_to_numerical_matrix(records)
        self.assertEqual(matrix.shape, (2, len(NUMERICAL_FEATURES)))

        prep = TabularPreprocessor()
        scaled = prep.fit_transform(matrix)
        self.assertAlmostEqual(float(scaled.min()), 0.0)
        self.assertAlmostEqual(float(scaled.max()), 1.0)

        with tempfile.TemporaryDirectory() as tmp:
            scaler_path = Path(tmp) / "scaler.json"
            prep.save(scaler_path)
            loaded = TabularPreprocessor.load(scaler_path)
            re_scaled = loaded.transform(matrix)
            self.assertTrue(np.allclose(scaled, re_scaled))


if __name__ == "__main__":
    unittest.main()
