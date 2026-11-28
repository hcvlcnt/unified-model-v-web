import { useEffect, useMemo, useRef, useState } from "react";
import { Pause, Play, Radio, Search, Trash2 } from "lucide-react";
import { clearHistory, fetchHistory, fetchHistoryDetail } from "../api";
import type { HistoryItem, TraceResult } from "../types";
import { NetworkFlow } from "./NetworkFlow";

interface LiveClassificationEvent {
  entry: HistoryItem;
  trace: TraceResult;
}

interface MonitorPanelProps {
  apiOnline: boolean;
}

export function MonitorPanel({ apiOnline }: MonitorPanelProps) {
  const [monitoringActive, setMonitoringActive] = useState(true);
  const [streamConnected, setStreamConnected] = useState(false);

  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [labelFilter, setLabelFilter] = useState<"ALL" | "BENIGN" | "MALICIOUS">("ALL");
  const [search, setSearch] = useState("");
  const [highlightedId, setHighlightedId] = useState<number | null>(null);

  const [activeTrace, setActiveTrace] = useState<TraceResult | null>(null);
  const [activeDomainLabel, setActiveDomainLabel] = useState("standby");
  const [livePhase, setLivePhase] = useState<"idle" | "running" | "result">("idle");
  const [replayNonce, setReplayNonce] = useState(0);

  const decayTimerRef = useRef<number | null>(null);

  const triggerResultPulse = (trace: TraceResult, label: string, entryId: number | null) => {
    if (decayTimerRef.current !== null) {
      window.clearTimeout(decayTimerRef.current);
    }
    setActiveTrace(trace);
    setActiveDomainLabel(label);
    setHighlightedId(entryId);
    setLivePhase("result");
    setReplayNonce((n) => n + 1);

    // Match real inference latency (minimum 50ms = ~3 frames at 60Hz so a ~30ms pulse is visible without queuing).
    const holdMs = Math.max(50, trace.latency_ms);
    decayTimerRef.current = window.setTimeout(() => {
      setLivePhase("idle");
      decayTimerRef.current = null;
    }, holdMs);
  };

  useEffect(() => {
    if (!apiOnline) return;
    fetchHistory({ limit: 80 })
      .then((rows) => setHistory(rows))
      .catch(() => {});
  }, [apiOnline]);

  useEffect(() => {
    if (!apiOnline || !monitoringActive) {
      setStreamConnected(false);
      return;
    }

    const source = new EventSource("/events/stream");
    source.addEventListener("connected", () => {
      setStreamConnected(true);
    });
    source.addEventListener("stage", (event) => {
      try {
        const info = JSON.parse((event as MessageEvent).data) as {
          stage: string;
          record_type?: string;
          tld?: string;
        };
        if (info.stage === "running") {
          if (decayTimerRef.current !== null) {
            window.clearTimeout(decayTimerRef.current);
            decayTimerRef.current = null;
          }
          setLivePhase("running");
          setActiveDomainLabel(`${info.record_type || "A"} .${info.tld || "..."}`);
        }
      } catch {
        // Ignore malformed stage event
      }
    });
    source.addEventListener("classification", (event) => {
      try {
        const parsed = JSON.parse((event as MessageEvent).data) as LiveClassificationEvent;
        setHistory((prev) => {
          const withoutDup = prev.filter((item) => item.id !== parsed.entry.id);
          return [parsed.entry, ...withoutDup].slice(0, 150);
        });
        triggerResultPulse(
          parsed.trace,
          `${parsed.entry.dns_record_type} .${parsed.entry.tld} (#${parsed.entry.id})`,
          parsed.entry.id,
        );
      } catch {
        // Ignore malformed frame
      }
    });
    source.onerror = () => {
      setStreamConnected(false);
    };

    return () => {
      source.close();
      setStreamConnected(false);
      if (decayTimerRef.current !== null) {
        window.clearTimeout(decayTimerRef.current);
      }
    };
  }, [apiOnline, monitoringActive]);

  const stats = useMemo(() => {
    const total = history.length;
    const malicious = history.filter((h) => h.class_id === 1).length;
    const benign = total - malicious;
    const avgLatency =
      total > 0 ? history.reduce((acc, h) => acc + Number(h.latency_ms || 0), 0) / total : 0;
    const lastLatency = total > 0 ? Number(history[0].latency_ms || 0) : 0;
    return {
      total,
      benign,
      malicious,
      maliciousRate: total > 0 ? (malicious / total) * 100 : 0,
      avgLatency,
      lastLatency,
    };
  }, [history]);

  const visibleHistory = useMemo(() => {
    const term = search.trim().toLowerCase();
    return history.filter((row) => {
      if (labelFilter !== "ALL" && row.label !== labelFilter) return false;
      if (!term) return true;
      return (
        row.tld.toLowerCase().includes(term) ||
        row.registered_org.toLowerCase().includes(term) ||
        row.country_code.toLowerCase().includes(term) ||
        row.formatted_text.toLowerCase().includes(term)
      );
    });
  }, [history, labelFilter, search]);

  const handleManualInspect = async (entry: HistoryItem) => {
    const detail = await fetchHistoryDetail(entry.id);
    if (detail.trace) {
      triggerResultPulse(
        detail.trace,
        `${entry.dns_record_type} .${entry.tld} (#${entry.id})`,
        entry.id,
      );
    }
  };

  const handleClear = async () => {
    await clearHistory();
    setHistory([]);
    setHighlightedId(null);
    setLivePhase("idle");
  };

  return (
    <div className="space-y-4">
      <div className="rounded-2xl border border-neutral-800 bg-neutral-950 p-4 shadow-2xl">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <span
              className={`inline-flex items-center gap-2 rounded-full border px-3 py-1 text-xs font-bold ${
                streamConnected
                  ? "border-white bg-white text-black"
                  : "border-neutral-700 bg-neutral-900 text-neutral-300"
              }`}
            >
              <Radio className={`h-3.5 w-3.5 ${streamConnected ? "animate-pulse" : ""}`} />
              {streamConnected
                ? "LIVE STREAM ACTIVE"
                : monitoringActive
                ? "CONNECTING STREAM..."
                : "STREAM PAUSED"}
            </span>
            <span className="text-xs text-neutral-400">
              {livePhase === "running"
                ? "Running model forward pass..."
                : livePhase === "result" && activeTrace
                ? `Classified in ${activeTrace.latency_ms} ms`
                : "Synced 1:1 with real inference latency (no artificial queueing)"}
            </span>
          </div>

          <button
            type="button"
            onClick={() => setMonitoringActive((v) => !v)}
            className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-semibold ${
              monitoringActive
                ? "border-white bg-white text-black"
                : "border-neutral-800 bg-neutral-900 text-neutral-200 hover:border-white"
            }`}
          >
            {monitoringActive ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
            {monitoringActive ? "Pause Stream" : "Resume Stream"}
          </button>
        </div>

        <div className="mt-3 grid grid-cols-2 gap-2.5 sm:grid-cols-5">
          <div className="rounded-xl border border-neutral-800 bg-black px-3 py-2">
            <span className="block text-[11px] text-neutral-400">Panel Events</span>
            <strong className="text-lg font-bold text-white">{stats.total}</strong>
          </div>
          <div className="rounded-xl border border-neutral-800 bg-black px-3 py-2">
            <span className="block text-[11px] text-neutral-400">Benign</span>
            <strong className="text-lg font-bold text-white">{stats.benign}</strong>
          </div>
          <div className="rounded-xl border border-neutral-800 bg-black px-3 py-2">
            <span className="block text-[11px] text-neutral-400">Malicious</span>
            <strong className="text-lg font-bold text-white">{stats.malicious}</strong>
          </div>
          <div className="rounded-xl border border-neutral-800 bg-black px-3 py-2">
            <span className="block text-[11px] text-neutral-400">Last Latency</span>
            <strong className="text-lg font-bold text-white">{stats.lastLatency.toFixed(1)} ms</strong>
          </div>
          <div className="rounded-xl border border-neutral-800 bg-black px-3 py-2">
            <span className="block text-[11px] text-neutral-400">Avg Latency</span>
            <strong className="text-lg font-bold text-white">{stats.avgLatency.toFixed(1)} ms</strong>
          </div>
        </div>
      </div>

      <NetworkFlow
        mode="live"
        livePhase={livePhase}
        trace={activeTrace}
        domainLabel={activeDomainLabel}
        replayNonce={replayNonce}
      />

      <div className="rounded-2xl border border-neutral-800 bg-neutral-950 p-4 shadow-2xl">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-xs font-semibold uppercase tracking-widest text-neutral-400">
              Real-Time Feed — Incoming Classifications
            </h2>
            <p className="mt-0.5 text-xs text-neutral-500">
              Each entry streams immediately upon real inference completion.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {(["ALL", "BENIGN", "MALICIOUS"] as const).map((f) => (
              <button
                key={f}
                type="button"
                onClick={() => setLabelFilter(f)}
                className={`rounded-lg border px-2.5 py-1 text-xs font-semibold transition ${
                  labelFilter === f
                    ? "border-white bg-white text-black"
                    : "border-neutral-800 bg-neutral-900 text-neutral-300 hover:border-neutral-600"
                }`}
              >
                {f === "ALL" ? "All" : f}
              </button>
            ))}

            <div className="relative">
              <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-neutral-500" />
              <input
                type="text"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Filter TLD / Org..."
                className="rounded-lg border border-neutral-800 bg-black py-1 pl-8 pr-3 text-xs text-white focus:border-white focus:outline-none"
              />
            </div>

            <button
              type="button"
              onClick={handleClear}
              disabled={history.length === 0}
              className="inline-flex items-center gap-1 rounded-lg border border-neutral-800 bg-neutral-900 px-2.5 py-1 text-xs text-neutral-300 hover:border-white disabled:opacity-40"
            >
              <Trash2 className="h-3.5 w-3.5" /> Clear
            </button>
          </div>
        </div>

        {!apiOnline ? (
          <div className="rounded-xl border border-neutral-800 bg-black p-6 text-center text-xs text-neutral-400">
            API offline — start `uvicorn src.api:app` and run `python -m src.collector --demo`.
          </div>
        ) : visibleHistory.length === 0 ? (
          <div className="rounded-xl border border-neutral-800 bg-black p-6 text-center text-xs text-neutral-400">
            Waiting for incoming events. Run in another terminal:{" "}
            <code className="rounded bg-neutral-900 px-2 py-0.5 text-neutral-200">
              python -m src.collector --demo --api-url http://localhost:8000
            </code>
          </div>
        ) : (
          <div className="max-h-80 overflow-auto rounded-xl border border-neutral-800">
            <table className="w-full border-collapse text-left text-xs">
              <thead className="sticky top-0 bg-black text-neutral-400">
                <tr>
                  <th className="border-b border-neutral-800 px-3 py-2">#</th>
                  <th className="border-b border-neutral-800 px-3 py-2">Verdict</th>
                  <th className="border-b border-neutral-800 px-3 py-2">Prob.</th>
                  <th className="border-b border-neutral-800 px-3 py-2">Source</th>
                  <th className="border-b border-neutral-800 px-3 py-2">Record / TLD</th>
                  <th className="border-b border-neutral-800 px-3 py-2">Org / Country</th>
                  <th className="border-b border-neutral-800 px-3 py-2">Latency</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-neutral-900 bg-neutral-950">
                {visibleHistory.map((row) => (
                  <tr
                    key={row.id}
                    onClick={() => handleManualInspect(row)}
                    className={`cursor-pointer transition ${
                      row.id === highlightedId ? "bg-neutral-900" : "hover:bg-neutral-900/60"
                    }`}
                  >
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
                    <td className="px-3 py-2 font-mono text-[11px] text-neutral-400">{row.source}</td>
                    <td className="px-3 py-2 font-mono text-neutral-200">
                      {row.dns_record_type} / .{row.tld}
                    </td>
                    <td className="max-w-[200px] truncate px-3 py-2 text-neutral-300">
                      {row.registered_org} ({row.country_code})
                    </td>
                    <td className="px-3 py-2 font-mono text-neutral-400">
                      {row.latency_ms.toFixed(1)} ms
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
