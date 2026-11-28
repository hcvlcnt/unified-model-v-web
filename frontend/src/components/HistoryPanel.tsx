import { useEffect, useState } from "react";
import { Play, RefreshCw, Search, Trash2 } from "lucide-react";
import { clearHistory, fetchHistory, fetchHistoryDetail } from "../api";
import type { HistoryItem, TraceResult } from "../types";

interface HistoryPanelProps {
  apiOnline: boolean;
  refreshTrigger: number;
  onReplay: (trace: TraceResult, label: string) => void;
}

export function HistoryPanel({ apiOnline, refreshTrigger, onReplay }: HistoryPanelProps) {
  const [items, setItems] = useState<HistoryItem[]>([]);
  const [labelFilter, setLabelFilter] = useState<"ALL" | "BENIGN" | "MALICIOUS">("ALL");
  const [search, setSearch] = useState("");
  const [loading, setLoading] = useState(false);
  const [replayingId, setReplayingId] = useState<number | null>(null);

  const load = async () => {
    if (!apiOnline) return;
    setLoading(true);
    try {
      const data = await fetchHistory({ label: labelFilter, search, limit: 100 });
      setItems(data);
    } catch {
      // Keep previous list on transient errors
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [apiOnline, labelFilter, refreshTrigger]);

  const handleReplay = async (entry: HistoryItem) => {
    setReplayingId(entry.id);
    try {
      const detail = await fetchHistoryDetail(entry.id);
      if (detail.trace) {
        onReplay(detail.trace, `replay #${entry.id} (${entry.tld})`);
      }
    } finally {
      setReplayingId(null);
    }
  };

  const handleClear = async () => {
    await clearHistory();
    setItems([]);
  };

  return (
    <div className="rounded-2xl border border-neutral-800 bg-neutral-950 p-4 shadow-2xl">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-xs font-semibold uppercase tracking-widest text-neutral-400">
            Anonymized History (SQLite)
          </h2>
          <p className="mt-0.5 text-xs text-neutral-500">
            Only generalized metadata and feature vectors are stored — no raw domain or IP is persisted.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {(["ALL", "BENIGN", "MALICIOUS"] as const).map((f) => (
            <button
              key={f}
              type="button"
              onClick={() => setLabelFilter(f)}
              className={`rounded-lg border px-3 py-1.5 text-xs font-semibold transition ${
                labelFilter === f
                  ? "border-white bg-white text-black"
                  : "border-neutral-800 bg-neutral-900 text-neutral-300 hover:border-neutral-600"
              }`}
            >
              {f === "ALL" ? "All" : f}
            </button>
          ))}

          <form
            onSubmit={(e) => {
              e.preventDefault();
              load();
            }}
            className="flex items-center gap-1.5"
          >
            <div className="relative">
              <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-neutral-500" />
              <input
                type="text"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Search TLD, Org, or Country..."
                className="rounded-lg border border-neutral-800 bg-black py-1.5 pl-8 pr-3 text-xs text-white focus:border-white focus:outline-none"
              />
            </div>
            <button
              type="submit"
              className="rounded-lg border border-neutral-800 bg-neutral-900 px-2.5 py-1.5 text-xs text-neutral-200 hover:border-white"
            >
              Filter
            </button>
          </form>

          <button
            type="button"
            onClick={load}
            className="inline-flex items-center gap-1 rounded-lg border border-neutral-800 bg-neutral-900 px-2.5 py-1.5 text-xs text-neutral-200 hover:border-white"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
          </button>

          <button
            type="button"
            onClick={handleClear}
            disabled={items.length === 0}
            className="inline-flex items-center gap-1 rounded-lg border border-neutral-800 bg-neutral-900 px-2.5 py-1.5 text-xs text-neutral-300 hover:border-white disabled:opacity-40"
          >
            <Trash2 className="h-3.5 w-3.5" /> Clear
          </button>
        </div>
      </div>

      {!apiOnline ? (
        <div className="rounded-xl border border-neutral-800 bg-black p-6 text-center text-xs text-neutral-400">
          API offline — start FastAPI (`uvicorn src.api:app`) to query and replay SQLite history.
        </div>
      ) : items.length === 0 ? (
        <div className="rounded-xl border border-neutral-800 bg-black p-6 text-center text-xs text-neutral-400">
          No records found yet. Run a single classification, collector stream, or CSV batch.
        </div>
      ) : (
        <div className="overflow-x-auto rounded-xl border border-neutral-800">
          <table className="w-full border-collapse text-left text-xs">
            <thead className="bg-black text-neutral-400">
              <tr>
                <th className="border-b border-neutral-800 px-3 py-2">#</th>
                <th className="border-b border-neutral-800 px-3 py-2">Verdict</th>
                <th className="border-b border-neutral-800 px-3 py-2">Prob.</th>
                <th className="border-b border-neutral-800 px-3 py-2">Source</th>
                <th className="border-b border-neutral-800 px-3 py-2">Record / TLD</th>
                <th className="border-b border-neutral-800 px-3 py-2">Org</th>
                <th className="border-b border-neutral-800 px-3 py-2">Latency</th>
                <th className="border-b border-neutral-800 px-3 py-2">Timestamp (UTC)</th>
                <th className="border-b border-neutral-800 px-3 py-2 text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-neutral-900 bg-neutral-950">
              {items.map((row) => (
                <tr key={row.id} className="hover:bg-neutral-900/60">
                  <td className="px-3 py-2 font-mono text-neutral-500">{row.id}</td>
                  <td className="px-3 py-2">
                    <span
                      className={`inline-block rounded-full border px-2.5 py-0.5 text-[11px] font-bold ${
                        row.class_id === 0
                          ? "border-white bg-white text-black"
                          : "border-neutral-500 bg-neutral-900 text-white"
                      }`}
                    >
                      {row.label}
                    </span>
                  </td>
                  <td className="px-3 py-2 font-mono text-neutral-200">
                    {(row.probability * 100).toFixed(2)}%
                  </td>
                  <td className="px-3 py-2 text-neutral-400">{row.source}</td>
                  <td className="px-3 py-2 font-mono text-neutral-200">
                    {row.dns_record_type} / .{row.tld}
                  </td>
                  <td className="max-w-[180px] truncate px-3 py-2 text-neutral-300">
                    {row.registered_org}
                  </td>
                  <td className="px-3 py-2 font-mono text-neutral-400">
                    {row.latency_ms.toFixed(1)} ms
                  </td>
                  <td className="px-3 py-2 font-mono text-[11px] text-neutral-500">
                    {row.created_at.slice(0, 19).replace("T", " ")}
                  </td>
                  <td className="px-3 py-2 text-right">
                    <button
                      type="button"
                      disabled={!row.has_trace || replayingId === row.id}
                      onClick={() => handleReplay(row)}
                      className="inline-flex items-center gap-1 rounded-lg border border-neutral-700 bg-black px-2.5 py-1 text-[11px] font-semibold text-white transition hover:border-white disabled:opacity-40"
                    >
                      <Play className="h-3 w-3 fill-current" />
                      {replayingId === row.id ? "..." : "Replay"}
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
