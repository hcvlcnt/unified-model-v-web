"""DNS log collector that parses resolver/sniffer logs, enriches features, and calls the classifier."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import requests

from src.enricher import DnsEnricher, EnrichmentConfig, OfflineGeoIpEnricher, TopDomainsIndex

_DNSMASQ_QUERY_RE = re.compile(
    r"query\[(?P<qtype>[A-Za-z0-9]+)\]\s+(?P<domain>[^\s]+)\s+from\s+"
)
_IGNORED_SUFFIXES = (".in-addr.arpa", ".ip6.arpa", ".local", ".localhost", ".lan", ".home")


@dataclass
class DnsEvent:
    """Normalized DNS query event parsed from logs or streams."""

    domain: str
    record_type: str = "A"
    resolved_ip: str | None = None
    source_format: str = "unknown"
    metadata: dict[str, Any] = field(default_factory=dict)


def _is_valid_domain(domain: str) -> bool:
    cleaned = domain.strip().lower().rstrip(".")
    if not cleaned or "." not in cleaned or " " in cleaned:
        return False
    return not any(cleaned.endswith(suffix) for suffix in _IGNORED_SUFFIXES)


def _extract_first_ip(answers: Any) -> str | None:
    if isinstance(answers, str):
        return answers
    if isinstance(answers, list):
        for ans in answers:
            text = str(ans).strip()
            if text and (text.count(".") == 3 or ":" in text):
                return text
    return None


def parse_dns_log_line(line: str, fmt: str = "auto") -> DnsEvent | None:
    """Parse a single line from Zeek JSON, Pi-hole/dnsmasq syslog, or generic JSONL."""
    raw = line.strip()
    if not raw or raw.startswith("#"):
        return None

    if fmt in {"auto", "zeek", "jsonl"} and raw.startswith("{"):
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            return None

        domain = str(obj.get("query") or obj.get("domain") or obj.get("name") or "").strip().rstrip(".")
        if not _is_valid_domain(domain):
            return None

        qtype = str(obj.get("qtype_name") or obj.get("DNSRecordType") or obj.get("type") or "A").upper()
        resolved_ip = obj.get("ip") or _extract_first_ip(obj.get("answers"))
        meta = {
            k: obj[k]
            for k in ("CountryCode", "RegisteredCountry", "RegisteredOrg", "ASN", "HttpResponseCode")
            if k in obj
        }
        source_fmt = "zeek" if "qtype_name" in obj or "query" in obj else "jsonl"
        return DnsEvent(
            domain=domain.lower(),
            record_type=qtype,
            resolved_ip=str(resolved_ip) if resolved_ip else None,
            source_format=source_fmt,
            metadata=meta,
        )

    if fmt in {"auto", "dnsmasq", "pihole"}:
        match = _DNSMASQ_QUERY_RE.search(raw)
        if not match:
            return None
        domain = match.group("domain").strip().rstrip(".").lower()
        if not _is_valid_domain(domain):
            return None
        return DnsEvent(
            domain=domain,
            record_type=match.group("qtype").upper(),
            source_format="dnsmasq",
        )

    return None


def iter_log_lines(
    input_path: str,
    follow: bool = False,
    poll_interval: float = 0.25,
) -> Iterator[str]:
    """Yield lines from stdin ('-') or a file, supporting `tail -F` follow mode."""
    if input_path == "-":
        for line in sys.stdin:
            yield line
        return

    path = Path(input_path)
    while follow and not path.exists():
        time.sleep(poll_interval)

    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        inode = path.stat().st_ino
        while True:
            line = handle.readline()
            if line:
                yield line
                continue
            if not follow:
                break
            time.sleep(poll_interval)
            try:
                current_stat = path.stat()
                if current_stat.st_ino != inode or current_stat.st_size < handle.tell():
                    handle.close()
                    handle = path.open("r", encoding="utf-8", errors="ignore")
                    inode = current_stat.st_ino
            except FileNotFoundError:
                pass


class CollectorRunner:
    """Connects log parsing, edge enrichment, caching, API scoring, and optional RPZ blocklist export."""

    def __init__(
        self,
        enricher: DnsEnricher,
        api_url: str | None = "http://localhost:8000",
        local_model_dir: str | Path | None = None,
        blocklist_out: str | Path | None = None,
        blocklist_threshold: float = 0.85,
        timeout_seconds: float = 5.0,
    ) -> None:
        self.enricher = enricher
        self.api_url = api_url.rstrip("/") if api_url else None
        self.timeout_seconds = timeout_seconds
        self.blocklist_path = Path(blocklist_out) if blocklist_out else None
        self.blocklist_threshold = blocklist_threshold
        self._blocked_seen: set[str] = set()
        self._session = requests.Session()
        self._local_predictor = None

        if local_model_dir is not None:
            from src.predict import UnifiedPredictor

            self._local_predictor = UnifiedPredictor(local_model_dir)

    def _classify(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._local_predictor is not None:
            return self._local_predictor.trace_one(payload)
        if not self.api_url:
            raise RuntimeError("Either api_url or local_model_dir must be configured.")
        resp = self._session.post(
            f"{self.api_url}/predict/trace",
            params={"source": "collector"},
            json=payload,
            timeout=self.timeout_seconds,
        )
        resp.raise_for_status()
        return resp.json()

    def _append_blocklist(self, domain: str) -> None:
        if self.blocklist_path is None:
            return
        cleaned = domain.strip().lower().rstrip(".")
        if cleaned in self._blocked_seen:
            return
        self._blocked_seen.add(cleaned)
        self.blocklist_path.parent.mkdir(parents=True, exist_ok=True)
        with self.blocklist_path.open("a", encoding="utf-8") as handle:
            handle.write(f"0.0.0.0 {cleaned}\n")

    def process_event(self, event: DnsEvent) -> dict[str, Any]:
        """Process one DNS event using cache first, falling back to enrichment + classification."""
        cache_key = f"{event.record_type}:{event.domain}"
        cached = self.enricher.cache.get(cache_key)
        if cached is not None:
            return {"cached": True, **cached}

        payload = self.enricher.build_payload(
            domain=event.domain,
            record_type=event.record_type,
            resolved_ip=event.resolved_ip,
            metadata_overrides=event.metadata,
        )
        trace = self._classify(payload)
        pred = trace["prediction"]
        result = {
            "label": pred["label"],
            "class_id": pred["class_id"],
            "probability": pred["probability"],
            "latency_ms": trace.get("latency_ms", 0.0),
            "history_id": trace.get("history_id"),
            "tld": payload.get("TLD", "unknown"),
        }
        self.enricher.cache.set(cache_key, result)

        if pred["class_id"] == 1 and float(pred["probability"]) >= self.blocklist_threshold:
            self._append_blocklist(event.domain)

        return {"cached": False, **result}


def _demo_events() -> list[str]:
    return [
        json.dumps({"query": "google.com", "qtype_name": "A", "RegisteredOrg": "GOOGLE", "CountryCode": "US", "ASN": 15169}),
        "Nov 22 15:50:01 dnsmasq[101]: query[A] x9kqrtplmnbvcxzsdfghjklmnpqrstvwxyz12secureloginverifyaccountportalbillingupdate99confirm.online from 192.168.1.45",
        json.dumps({"query": "github.com", "qtype_name": "A", "RegisteredOrg": "GITHUB", "CountryCode": "US", "ASN": 36459}),
        json.dumps({"query": "xkqrzptlmnvwbcdfghjklmnpqrstvwxyzbcdfghjklmnpqrstvwxyz89a1b2c3d4e5f6g7h8j9k0lmnopqrstuvwxz.top", "qtype_name": "A", "RegisteredOrg": "ALICLOUD-HK", "CountryCode": "CN", "ASN": 45102}),
        "Nov 22 15:50:05 dnsmasq[101]: query[A] google.com from 192.168.1.12",
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DNS log collector and edge enricher.")
    parser.add_argument("--input", type=str, default=None, help="Path to DNS log file or '-' for stdin.")
    parser.add_argument("--format", type=str, default="auto", choices=["auto", "zeek", "dnsmasq", "pihole", "jsonl"])
    parser.add_argument("--follow", action="store_true", help="Keep tailing the log file (like tail -F).")
    parser.add_argument("--demo", action="store_true", help="Emit sample DNS events to test the full pipeline.")
    parser.add_argument("--api-url", type=str, default="http://localhost:8000", help="Unified classifier API base URL.")
    parser.add_argument("--local-model", type=Path, default=None, help="Run inference in-process instead of HTTP.")
    parser.add_argument("--top-domains-file", type=Path, default=None, help="Optional Tranco/Alexa CSV/TXT file.")
    parser.add_argument("--geoip-asn-db", type=Path, default=None, help="Optional MaxMind GeoLite2-ASN.mmdb path.")
    parser.add_argument("--geoip-country-db", type=Path, default=None, help="Optional MaxMind GeoLite2-Country.mmdb path.")
    parser.add_argument("--active-dns", action="store_true", help="Enable live MX/TXT DNS lookups (off by default).")
    parser.add_argument("--cache-ttl", type=float, default=3600.0, help="TTL in seconds for domain cache.")
    parser.add_argument("--blocklist-out", type=Path, default=None, help="Optional hosts-format blocklist output.")
    parser.add_argument("--blocklist-threshold", type=float, default=0.85)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.demo and not args.input:
        raise SystemExit("Specify --input <file|-> or --demo.")

    top_domains = TopDomainsIndex.from_file(args.top_domains_file) if args.top_domains_file else TopDomainsIndex()
    geoip = OfflineGeoIpEnricher(asn_db_path=args.geoip_asn_db, country_db_path=args.geoip_country_db)
    enricher = DnsEnricher(
        config=EnrichmentConfig(
            cache_ttl_seconds=args.cache_ttl,
            active_dns_lookup=args.active_dns,
        ),
        top_domains=top_domains,
        geoip=geoip,
    )
    runner = CollectorRunner(
        enricher=enricher,
        api_url=None if args.local_model else args.api_url,
        local_model_dir=args.local_model,
        blocklist_out=args.blocklist_out,
        blocklist_threshold=args.blocklist_threshold,
    )

    lines = _demo_events() if args.demo else iter_log_lines(args.input, follow=args.follow)
    try:
        for line in lines:
            event = parse_dns_log_line(line, fmt=args.format)
            if event is None:
                continue
            try:
                res = runner.process_event(event)
                tag = "CACHE" if res["cached"] else "LIVE"
                print(
                    f"[{tag}] [{res['label']} {res['probability']*100:.2f}%] "
                    f"type={event.record_type} tld=.{res['tld']} latency={res['latency_ms']}ms"
                )
            except Exception as exc:
                print(f"[ERROR] Failed to classify event ({event.record_type}): {exc}", file=sys.stderr)
    except KeyboardInterrupt:
        pass
    finally:
        geoip.close()


if __name__ == "__main__":
    main()
