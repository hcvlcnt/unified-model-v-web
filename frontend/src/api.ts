import type {
  BatchCsvResponse,
  DnsPayload,
  HealthInfo,
  HistoryDetail,
  HistoryItem,
  ModelMetrics,
  TraceResult,
} from "./types";

export async function fetchHealth(): Promise<HealthInfo> {
  const res = await fetch("/health");
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

export async function fetchMetrics(): Promise<ModelMetrics> {
  const res = await fetch("/metrics");
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

export async function runTrace(payload: DnsPayload): Promise<TraceResult> {
  const res = await fetch("/predict/trace", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

export async function uploadCsvBatch(csvText: string): Promise<BatchCsvResponse> {
  const res = await fetch("/predict/batch/csv", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ csv_text: csvText }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
    throw new Error(err.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

export async function fetchHistory(params: {
  label?: string;
  search?: string;
  limit?: number;
}): Promise<HistoryItem[]> {
  const query = new URLSearchParams();
  if (params.label && params.label !== "ALL") query.set("label", params.label);
  if (params.search && params.search.trim()) query.set("search", params.search.trim());
  if (params.limit) query.set("limit", String(params.limit));
  const res = await fetch(`/history?${query.toString()}`);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

export async function fetchHistoryDetail(entryId: number): Promise<HistoryDetail> {
  const res = await fetch(`/history/${entryId}`);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

export async function clearHistory(): Promise<{ deleted: number }> {
  const res = await fetch("/history", { method: "DELETE" });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}
