"""Unit tests for SQLite anonymized history persistence."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.history import HistoryStore


class TestHistoryStore(unittest.TestCase):
    def test_record_filter_replay_and_clear(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = HistoryStore(Path(tmp) / "history.db")
            t1 = {
                "prediction": {"class_id": 0, "label": "BENIGN", "probability": 0.001, "threshold": 0.5},
                "latency_ms": 12.4,
                "formatted_text": "record: A | country: US | reg_country: US | org: GOOGLE | tld: com",
                "tokens": [{"token": "[CLS]", "id": 101}],
                "raw_numerical": {"ASN": 15169},
                "scaled_numerical": {"ASN": 0.04},
            }
            t2 = {
                "prediction": {"class_id": 1, "label": "MALICIOUS", "probability": 0.999, "threshold": 0.5},
                "latency_ms": 14.1,
                "formatted_text": "record: A | country: unknown | reg_country: unknown | org: SERVEPATH-BLK2 | tld: online",
                "tokens": [{"token": "[CLS]", "id": 101}],
                "raw_numerical": {"ASN": -1},
                "scaled_numerical": {"ASN": 0.0},
            }

            id1 = store.record_trace(t1, source="single")
            id2 = store.record_trace(t2, source="batch")
            self.assertEqual(len(store.list_entries()), 2)

            malicious_only = store.list_entries(label="MALICIOUS")
            self.assertEqual(len(malicious_only), 1)
            self.assertEqual(malicious_only[0]["id"], id2)
            self.assertEqual(malicious_only[0]["tld"], "online")

            search_org = store.list_entries(search="GOOGLE")
            self.assertEqual(len(search_org), 1)
            self.assertEqual(search_org[0]["id"], id1)

            detail = store.get_entry(id1)
            self.assertIsNotNone(detail)
            self.assertEqual(detail["trace"]["prediction"]["label"], "BENIGN")

            deleted = store.clear()
            self.assertEqual(deleted, 2)
            self.assertEqual(store.list_entries(), [])


if __name__ == "__main__":
    unittest.main()
