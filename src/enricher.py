"""Edge DNS feature enricher with TTL caching, local Top-1M lookup, and offline GeoIP/ASN."""

from __future__ import annotations

import csv
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.features import extract_lexical_features


class TTLCache:
    """Bounded in-memory cache with per-entry expiration based on monotonic time."""

    def __init__(self, maxsize: int = 10000, ttl_seconds: float = 3600.0) -> None:
        self.maxsize = max(1, maxsize)
        self.ttl_seconds = max(0.0, ttl_seconds)
        self._data: OrderedDict[str, tuple[float, Any]] = OrderedDict()

    def get(self, key: str) -> Any | None:
        item = self._data.get(key)
        if item is None:
            return None
        expires_at, value = item
        if time.monotonic() >= expires_at:
            del self._data[key]
            return None
        self._data.move_to_end(key)
        return value

    def set(self, key: str, value: Any) -> None:
        if self.ttl_seconds <= 0:
            return
        expires_at = time.monotonic() + self.ttl_seconds
        self._data[key] = (expires_at, value)
        self._data.move_to_end(key)
        while len(self._data) > self.maxsize:
            self._data.popitem(last=False)

    def __len__(self) -> int:
        return len(self._data)


class TopDomainsIndex:
    """In-memory index of trusted top domains (e.g. Tranco/Alexa CSV or plain list)."""

    def __init__(self, domains: set[str] | None = None) -> None:
        self.domains = domains or set()

    @classmethod
    def from_file(cls, path: str | Path) -> "TopDomainsIndex":
        file_path = Path(path)
        if not file_path.exists():
            raise FileNotFoundError(f"Top domains file not found: {file_path}")

        domains: set[str] = set()
        with file_path.open("r", encoding="utf-8", errors="ignore") as handle:
            reader = csv.reader(handle)
            for row in reader:
                if not row:
                    continue
                candidate = row[-1].strip().lower().rstrip(".")
                if not candidate or candidate.startswith("#") or candidate == "domain":
                    continue
                domains.add(candidate)
        return cls(domains)

    def contains(self, domain: str) -> bool:
        """Check whether domain or any registrable parent suffix is in the index."""
        if not self.domains:
            return False
        cleaned = domain.strip().lower().rstrip(".")
        parts = [p for p in cleaned.split(".") if p]
        for idx in range(len(parts)):
            suffix = ".".join(parts[idx:])
            if suffix in self.domains:
                return True
        return False


class OfflineGeoIpEnricher:
    """Optional MaxMind GeoLite2 (.mmdb) reader for ASN, RegisteredOrg, and CountryCode."""

    def __init__(
        self,
        asn_db_path: str | Path | None = None,
        country_db_path: str | Path | None = None,
    ) -> None:
        self._asn_reader = None
        self._country_reader = None

        if asn_db_path or country_db_path:
            try:
                import geoip2.database
            except ImportError as exc:
                raise ImportError(
                    "geoip2 package is required to read .mmdb databases (`pip install geoip2`)."
                ) from exc

            if asn_db_path:
                self._asn_reader = geoip2.database.Reader(str(asn_db_path))
            if country_db_path:
                self._country_reader = geoip2.database.Reader(str(country_db_path))

    def lookup_ip(self, ip_address: str | None) -> dict[str, Any]:
        """Return ASN, RegisteredOrg, and CountryCode for an IP using local .mmdb files."""
        result: dict[str, Any] = {
            "ASN": -1,
            "RegisteredOrg": "unknown",
            "CountryCode": "unknown",
            "RegisteredCountry": "unknown",
        }
        if not ip_address:
            return result

        if self._asn_reader is not None:
            try:
                asn_resp = self._asn_reader.asn(ip_address)
                if asn_resp.autonomous_system_number is not None:
                    result["ASN"] = int(asn_resp.autonomous_system_number)
                if asn_resp.autonomous_system_organization:
                    result["RegisteredOrg"] = str(asn_resp.autonomous_system_organization)
            except Exception:
                pass

        if self._country_reader is not None:
            try:
                country_resp = self._country_reader.country(ip_address)
                iso = country_resp.country.iso_code
                reg_iso = country_resp.registered_country.iso_code
                if iso:
                    result["CountryCode"] = str(iso)
                if reg_iso:
                    result["RegisteredCountry"] = str(reg_iso)
            except Exception:
                pass

        return result

    def close(self) -> None:
        if self._asn_reader is not None:
            self._asn_reader.close()
        if self._country_reader is not None:
            self._country_reader.close()


@dataclass
class EnrichmentConfig:
    """Controls edge enrichment behavior and privacy defaults."""

    cache_maxsize: int = 10000
    cache_ttl_seconds: float = 3600.0
    active_dns_lookup: bool = False
    dns_timeout_seconds: float = 1.5
    send_raw_domain: bool = False


class DnsEnricher:
    """Transforms raw DNS log events into privacy-preserving feature payloads for the API."""

    def __init__(
        self,
        config: EnrichmentConfig | None = None,
        top_domains: TopDomainsIndex | None = None,
        geoip: OfflineGeoIpEnricher | None = None,
    ) -> None:
        self.config = config or EnrichmentConfig()
        self.top_domains = top_domains or TopDomainsIndex()
        self.geoip = geoip or OfflineGeoIpEnricher()
        self.cache = TTLCache(
            maxsize=self.config.cache_maxsize,
            ttl_seconds=self.config.cache_ttl_seconds,
        )

    def _active_dns_flags(self, domain: str) -> dict[str, Any]:
        """Optional live MX/TXT DNS check (disabled by default for passive safety)."""
        flags = {
            "MXDnsResponse": 0,
            "TXTDnsResponse": 0,
            "HasSPFInfo": 0,
            "HasDmarcInfo": 0,
            "HasDkimInfo": 0,
        }
        if not self.config.active_dns_lookup:
            return flags

        try:
            import dns.resolver
        except ImportError:
            return flags

        resolver = dns.resolver.Resolver()
        resolver.lifetime = self.config.dns_timeout_seconds

        try:
            mx_ans = resolver.resolve(domain, "MX")
            flags["MXDnsResponse"] = int(len(mx_ans) > 0)
        except Exception:
            pass

        try:
            txt_ans = resolver.resolve(domain, "TXT")
            txt_values = [b"".join(r.strings).decode("utf-8", errors="ignore").lower() for r in txt_ans]
            flags["TXTDnsResponse"] = int(len(txt_values) > 0)
            flags["HasSPFInfo"] = int(any("v=spf1" in v for v in txt_values))
        except Exception:
            pass

        try:
            dmarc_ans = resolver.resolve(f"_dmarc.{domain}", "TXT")
            dmarc_vals = [b"".join(r.strings).decode("utf-8", errors="ignore").lower() for r in dmarc_ans]
            flags["HasDmarcInfo"] = int(any("v=dmarc1" in v for v in dmarc_vals))
        except Exception:
            pass

        return flags

    def build_payload(
        self,
        domain: str,
        record_type: str = "A",
        resolved_ip: str | None = None,
        metadata_overrides: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Extract lexical and local infra features without retaining raw Domain or IP."""
        lexical = extract_lexical_features(domain)
        geo = self.geoip.lookup_ip(resolved_ip)
        dns_flags = self._active_dns_flags(domain)

        payload: dict[str, Any] = {
            "DNSRecordType": (record_type or "A").upper(),
            "CountryCode": geo["CountryCode"],
            "RegisteredCountry": geo["RegisteredCountry"],
            "RegisteredOrg": geo["RegisteredOrg"],
            "ASN": geo["ASN"],
            "DomainInAlexaDB": int(self.top_domains.contains(domain)),
            "IpReputation": 0,
            "DomainReputation": 0,
            "CommonPorts": 0,
            "CreationDate": 0,
            "LastUpdateDate": 0,
            "HttpResponseCode": 0,
            **lexical,
            **dns_flags,
        }

        if metadata_overrides:
            for key, value in metadata_overrides.items():
                if value is not None and key not in {"domain", "Domain", "ip", "Ip"}:
                    payload[key] = value

        if self.config.send_raw_domain:
            payload["domain"] = domain

        return payload
