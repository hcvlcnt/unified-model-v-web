import { useEffect, useState } from "react";
import { Activity, History, Radio, Upload } from "lucide-react";
import { fetchHealth, fetchMetrics, runTrace } from "./api";
import { BatchUploader } from "./components/BatchUploader";
import { HistoryPanel } from "./components/HistoryPanel";
import { InputSidebar } from "./components/InputSidebar";
import { MonitorPanel } from "./components/MonitorPanel";
import { NetworkFlow } from "./components/NetworkFlow";
import { TraceInspector } from "./components/TraceInspector";
import { buildOfflineFallbackTrace, PRESETS } from "./presets";
import type { DnsPayload, HealthInfo, ModelMetrics, TraceResult } from "./types";

type Tab = "monitor" | "flow" | "history" | "batch";

export function App() {
  const [activeTab, setActiveTab] = useState<Tab>("monitor");
  const [form, setForm] = useState<DnsPayload>(PRESETS.benign.payload);
  const [trace, setTrace] = useState<TraceResult | null>(null);
  const [domainLabel, setDomainLabel] = useState("google.com");
  const [replayNonce, setReplayNonce] = useState(0);
  const [loading, setLoading] = useState(false);

  const [apiOnline, setApiOnline] = useState(false);
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [metrics, setMetrics] = useState<ModelMetrics | null>(null);
  const [historyRefresh, setHistoryRefresh] = useState(0);

  const classify = async (payload: DnsPayload, labelOverride?: string) => {
    setLoading(true);
    const prepared: DnsPayload = {
      ...payload,
      TLD: payload.domain ? null : payload.TLD || "com",
    };
    try {
      const result = await runTrace(prepared);
      setTrace(result);
      setApiOnline(true);
      setHistoryRefresh((n) => n + 1);
    } catch {
      setApiOnline(false);
      setTrace(buildOfflineFallbackTrace(prepared));
    } finally {
      setLoading(false);
      setDomainLabel(labelOverride ?? (prepared.domain || ""));
      setReplayNonce((n) => n + 1);
    }
  };

  useEffect(() => {
    Promise.all([fetchHealth(), fetchMetrics()])
      .then(([h, m]) => {
        setHealth(h);
        setMetrics(m);
        setApiOnline(true);
      })
      .catch(() => {
        setApiOnline(false);
      });
    classify(PRESETS.benign.payload, PRESETS.benign.payload.domain ?? "");
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const handleSelectPreset = (key: string) => {
    const preset = PRESETS[key];
    if (!preset) return;
    setForm(preset.payload);
    classify(preset.payload, preset.payload.domain ?? "");
  };

  const handleReplay = (replayedTrace: TraceResult, label: string) => {
    setTrace(replayedTrace);
    setDomainLabel(label);
    setReplayNonce((n) => n + 1);
    setActiveTab("flow");
  };

  return (
    <div className="min-h-screen bg-black text-neutral-100">
      <header className="sticky top-0 z-20 border-b border-neutral-800 bg-neutral-950/90 px-6 py-3.5 backdrop-blur">
        <div className="mx-auto flex max-w-[1600px] flex-wrap items-center justify-between gap-3">
          <div>
            <h1 className="text-base font-bold tracking-tight text-white">
              Unified DNS Classifier — Multimodal Console
            </h1>
            <p className="text-xs text-neutral-400">
              Privacy-preserving DNS input, DistilBERT + MLP fusion, SQLite history &amp; CSV batch scoring
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <nav className="flex rounded-xl border border-neutral-800 bg-black p-1">
              <button
                type="button"
                onClick={() => setActiveTab("monitor")}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                  activeTab === "monitor" ? "bg-white text-black" : "text-neutral-400 hover:text-white"
                }`}
              >
                <Radio className="h-3.5 w-3.5" /> Live Monitor
              </button>
              <button
                type="button"
                onClick={() => setActiveTab("flow")}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                  activeTab === "flow" ? "bg-white text-black" : "text-neutral-400 hover:text-white"
                }`}
              >
                <Activity className="h-3.5 w-3.5" /> Simulator
              </button>
              <button
                type="button"
                onClick={() => setActiveTab("history")}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                  activeTab === "history" ? "bg-white text-black" : "text-neutral-400 hover:text-white"
                }`}
              >
                <History className="h-3.5 w-3.5" /> History
              </button>
              <button
                type="button"
                onClick={() => setActiveTab("batch")}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                  activeTab === "batch" ? "bg-white text-black" : "text-neutral-400 hover:text-white"
                }`}
              >
                <Upload className="h-3.5 w-3.5" /> CSV Batch
              </button>
            </nav>

            <span className="inline-flex items-center gap-2 rounded-full border border-neutral-800 bg-neutral-900 px-3 py-1 text-xs">
              <span
                className={`h-2 w-2 rounded-full ${
                  apiOnline ? "bg-white shadow-[0_0_6px_rgba(255,255,255,0.8)]" : "bg-neutral-600"
                }`}
              />
              {apiOnline ? "Live Model Connected" : "Offline Mode (Simulation)"}
            </span>

            <span className="hidden rounded-full border border-neutral-800 bg-neutral-900 px-3 py-1 text-xs text-neutral-300 md:inline-flex">
              {health ? `${health.backbone} (${health.backend})` : "DistilBERT + MLP"}
            </span>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-[1600px] p-4 sm:p-6">
        {activeTab === "monitor" ? (
          <MonitorPanel apiOnline={apiOnline} />
        ) : activeTab === "flow" ? (
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-[350px_1fr]">
            <InputSidebar
              form={form}
              loading={loading}
              onChange={setForm}
              onSelectPreset={handleSelectPreset}
              onSubmit={() => classify(form)}
            />
            <section className="flex flex-col gap-4">
              <NetworkFlow trace={trace} domainLabel={domainLabel} replayNonce={replayNonce} />
              <TraceInspector trace={trace} metrics={metrics} />
            </section>
          </div>
        ) : activeTab === "history" ? (
          <HistoryPanel
            apiOnline={apiOnline}
            refreshTrigger={historyRefresh}
            onReplay={handleReplay}
          />
        ) : (
          <BatchUploader
            apiOnline={apiOnline}
            onBatchCompleted={() => setHistoryRefresh((n) => n + 1)}
            onReplay={handleReplay}
          />
        )}
      </main>
    </div>
  );
}
export default App;
