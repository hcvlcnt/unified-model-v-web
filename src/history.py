"""Lightweight SQLite persistence for anonymized classification history and replay traces."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


class HistoryStore:
    """Stores anonymized DNS classification summaries and replayable traces in SQLite."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS classification_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    source TEXT NOT NULL,
                    label TEXT NOT NULL,
                    class_id INTEGER NOT NULL,
                    probability REAL NOT NULL,
                    latency_ms REAL NOT NULL,
                    dns_record_type TEXT NOT NULL,
                    tld TEXT NOT NULL,
                    registered_org TEXT NOT NULL,
                    country_code TEXT NOT NULL,
                    formatted_text TEXT NOT NULL,
                    trace_json TEXT
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_history_created ON classification_history(id DESC)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_history_label ON classification_history(label)"
            )

    @staticmethod
    def _extract_meta(formatted_text: str) -> dict[str, str]:
        meta = {
            "dns_record_type": "unknown",
            "country_code": "unknown",
            "registered_org": "unknown",
            "tld": "unknown",
        }
        mapping = {
            "record:": "dns_record_type",
            "country:": "country_code",
            "org:": "registered_org",
            "tld:": "tld",
        }
        for part in formatted_text.split("|"):
            chunk = part.strip()
            for prefix, key in mapping.items():
                if chunk.startswith(prefix):
                    meta[key] = chunk[len(prefix) :].strip() or "unknown"
        return meta

    @staticmethod
    def _normalize_label(label: str) -> str:
        upper = str(label).strip().upper()
        return "MALICIOUS" if upper == "MALIGN" else upper

    def _insert_trace(
        self,
        conn: sqlite3.Connection,
        created_at: str,
        source: str,
        trace: Mapping[str, Any],
    ) -> int:
        pred = trace["prediction"]
        normalized_label = self._normalize_label(str(pred["label"]))
        trace_copy = dict(trace)
        trace_pred = dict(pred)
        trace_pred["label"] = normalized_label
        trace_copy["prediction"] = trace_pred
        formatted_text = str(trace.get("formatted_text", ""))
        meta = self._extract_meta(formatted_text)
        cursor = conn.execute(
            """
            INSERT INTO classification_history (
                created_at, source, label, class_id, probability, latency_ms,
                dns_record_type, tld, registered_org, country_code, formatted_text, trace_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                created_at,
                source,
                normalized_label,
                int(pred["class_id"]),
                float(pred["probability"]),
                float(trace.get("latency_ms", 0.0)),
                meta["dns_record_type"],
                meta["tld"],
                meta["registered_org"],
                meta["country_code"],
                formatted_text,
                json.dumps(trace_copy),
            ),
        )
        return int(cursor.lastrowid)

    def record_trace(
        self,
        trace: Mapping[str, Any],
        source: str = "single",
    ) -> int:
        """Persist a single anonymized trace and return its history ID."""
        return self.record_batch_traces([trace], source=source)[0]

    def record_batch_traces(self, traces: list[Mapping[str, Any]], source: str = "batch") -> list[int]:
        """Persist multiple anonymized traces in a single transaction."""
        if not traces:
            return []
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            return [self._insert_trace(conn, now, source, trace) for trace in traces]

    def list_entries(
        self,
        label: str | None = None,
        search: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Query recent history entries with optional label and text filtering."""
        clauses: list[str] = []
        params: list[Any] = []

        if label and label.upper() in {"BENIGN", "MALICIOUS", "MALIGN"}:
            upper_label = label.upper()
            if upper_label in {"MALICIOUS", "MALIGN"}:
                clauses.append("label IN ('MALICIOUS', 'MALIGN')")
            else:
                clauses.append("label = ?")
                params.append("BENIGN")

        if search and search.strip():
            like = f"%{search.strip()}%"
            clauses.append(
                "(tld LIKE ? OR registered_org LIKE ? OR country_code LIKE ? OR formatted_text LIKE ?)"
            )
            params.extend([like, like, like, like])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT id, created_at, source, label, class_id, probability, latency_ms,
                   dns_record_type, tld, registered_org, country_code, formatted_text,
                   (trace_json IS NOT NULL) AS has_trace
            FROM classification_history
            {where_sql}
            ORDER BY id DESC
            LIMIT ?
        """
        params.append(max(1, min(limit, 500)))

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        results = []
        for row in rows:
            item = dict(row)
            item["label"] = self._normalize_label(item["label"])
            results.append(item)
        return results

    def get_entry(self, entry_id: int) -> dict[str, Any] | None:
        """Fetch a single history entry including its replay trace."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM classification_history WHERE id = ?",
                (entry_id,),
            ).fetchone()
        if row is None:
            return None
        data = dict(row)
        data["label"] = self._normalize_label(data["label"])
        raw_trace = data.pop("trace_json", None)
        trace_obj = json.loads(raw_trace) if raw_trace else None
        if trace_obj and isinstance(trace_obj.get("prediction"), dict):
            trace_obj["prediction"]["label"] = self._normalize_label(
                trace_obj["prediction"].get("label", "")
            )
        data["trace"] = trace_obj
        return data

    def clear(self) -> int:
        """Delete all history records and return the number of deleted rows."""
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM classification_history")
            return int(cursor.rowcount)
