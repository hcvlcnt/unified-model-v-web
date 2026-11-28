"""Unit tests for DNS log parsing, TTL caching, top-domain lookup, and edge enrichment."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.collector import CollectorRunner, parse_dns_log_line
from src.enricher import DnsEnricher, EnrichmentConfig, TTLCache, TopDomainsIndex


class TestCollectorAndEnricher(unittest.TestCase):
    def test_parse_zeek_and_dnsmasq_and_ignore_ptr(self) -> None:
        zeek = parse_dns_log_line('{"query": "api.github.com", "qtype_name": "A", "answers": ["140.82.121.6"]}')
        self.assertIsNotNone(zeek)
        self.assertEqual(zeek.domain, "api.github.com")
        self.assertEqual(zeek.record_type, "A")
        self.assertEqual(zeek.resolved_ip, "140.82.121.6")

        pihole = parse_dns_log_line("Nov 22 15:50:01 dnsmasq[99]: query[CNAME] cdn.example.online from 192.168.1.5")
        self.assertIsNotNone(pihole)
        self.assertEqual(pihole.domain, "cdn.example.online")
        self.assertEqual(pihole.record_type, "CNAME")

        self.assertIsNone(parse_dns_log_line("Nov 22 15:50:01 dnsmasq[99]: query[PTR] 1.1.168.192.in-addr.arpa from 192.168.1.5"))
        self.assertIsNone(parse_dns_log_line('{"query": "printer.local", "qtype_name": "A"}'))

    def test_top_domains_index_suffix_match(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            top_file = Path(tmp) / "tranco.csv"
            top_file.write_text("1,google.com\n2,github.com\n", encoding="utf-8")
            idx = TopDomainsIndex.from_file(top_file)

            self.assertTrue(idx.contains("google.com"))
            self.assertTrue(idx.contains("mail.google.com"))
            self.assertFalse(idx.contains("evil-google.com"))

    def test_ttl_cache_and_privacy_preserving_payload(self) -> None:
        cache = TTLCache(maxsize=2, ttl_seconds=60.0)
        cache.set("A:google.com", {"label": "BENIGN"})
        self.assertEqual(cache.get("A:google.com"), {"label": "BENIGN"})
        cache.set("A:a.com", 1)
        cache.set("A:b.com", 2)
        self.assertIsNone(cache.get("A:google.com"))  # evicted by maxsize=2

        enricher = DnsEnricher(
            config=EnrichmentConfig(send_raw_domain=False, active_dns_lookup=False),
            top_domains=TopDomainsIndex({"google.com"}),
        )
        payload = enricher.build_payload("mail.google.com", record_type="A", resolved_ip="142.250.0.1")
        self.assertNotIn("domain", payload)
        self.assertNotIn("Domain", payload)
        self.assertNotIn("ip", payload)
        self.assertEqual(payload["TLD"], "com")
        self.assertEqual(payload["SubdomainNumber"], 1)
        self.assertEqual(payload["DomainInAlexaDB"], 1)

    def test_collector_runner_uses_cache_and_writes_blocklist(self) -> None:
        calls = []

        class StubRunner(CollectorRunner):
            def _classify(self, payload):
                calls.append(payload)
                return {
                    "prediction": {"class_id": 1, "label": "MALICIOUS", "probability": 0.97},
                    "latency_ms": 5.0,
                    "history_id": 1,
                }

        with tempfile.TemporaryDirectory() as tmp:
            blocklist = Path(tmp) / "blocked.hosts"
            enricher = DnsEnricher(config=EnrichmentConfig(cache_ttl_seconds=60.0))
            runner = StubRunner(
                enricher=enricher,
                api_url=None,
                blocklist_out=blocklist,
                blocklist_threshold=0.85,
            )
            ev = parse_dns_log_line('{"query": "bad-domain.online", "qtype_name": "A"}')
            first = runner.process_event(ev)
            second = runner.process_event(ev)

            self.assertFalse(first["cached"])
            self.assertTrue(second["cached"])
            self.assertEqual(len(calls), 1)
            self.assertIn("0.0.0.0 bad-domain.online", blocklist.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
