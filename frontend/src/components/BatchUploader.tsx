import { useState } from "react";
import { Download, FileSpreadsheet, Play, Upload } from "lucide-react";
import { fetchHistoryDetail, uploadCsvBatch } from "../api";
import type { BatchCsvResponse, TraceResult } from "../types";

interface BatchUploaderProps {
  apiOnline: boolean;
  onBatchCompleted: () => void;
  onReplay: (trace: TraceResult, label: string) => void;
}

const SAMPLE_CSV = [
  "domain,DNSRecordType,CountryCode,RegisteredCountry,RegisteredOrg,ASN,DomainInAlexaDB,MXDnsResponse,HasSPFInfo,CreationDate,LastUpdateDate,HttpResponseCode",
  "google.com,A,US,US,GOOGLE,15169,True,True,True,3,2,4",
  "x9kqrtplmnbvcxzsdfghjklmnpqrstvwxyz12secureloginverifyaccountportalbillingupdate99confirm.online,A,unknown,unknown,SERVEPATH-BLK2,-1,False,False,False,0,0,0",
  "xkqrzptlmnvwbcdfghjklmnpqrstvwxyzbcdfghjklmnpqrstvwxyz89a1b2c3d4e5f6g7h8j9k0lmnopqrstuvwxz.top,A,CN,CN,ALICLOUD-HK,45102,False,False,False,0,0,0",
  ",A,BR,BR,CLOUDFLARENET,13335,True,True,True,3,2,4",
].join("\n");

export function BatchUploader({ apiOnline, onBatchCompleted, onReplay }: BatchUploaderProps) {
  const [csvText, setCsvText] = useState(SAMPLE_CSV);
  const [result, setResult] = useState<BatchCsvResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleFile = async (file: File) => {
    const content = await file.text();
    setCsvText(content);
    setError(null);
  };

  const handleRunBatch = async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await uploadCsvBatch(csvText);
      setResult(data);
      onBatchCompleted();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to process CSV batch.");
    } finally {
      setLoading(false);
    }
  };

  const downloadSample = () => {
    const blob = new Blob([SAMPLE_CSV], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "dns_batch_sample.csv";
    a.click();
    URL.revokeObjectURL(url);
  };

  const exportResultsCsv = () => {
    if (!result) return;
    const header = "row_index,history_id,label,probability,latency_ms,formatted_text";
    const lines = result.items.map(
      (item) =>
        `${item.row_index},${item.history_id},${item.label},${item.probability},${item.latency_ms},"${item.formatted_text.replace(/"/g, '""')}"`,
    );
    const blob = new Blob([[header, ...lines].join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "dns_batch_predictions.csv";
    a.click();
    URL.revokeObjectURL(url);
  };

  const replayRow = async (historyId: number, rowIndex: number) => {
    const detail = await fetchHistoryDetail(historyId);
    if (detail.trace) {
      onReplay(detail.trace, `batch row #${rowIndex}`);
    }
  };

  return (
    <div className="space-y-4">
      <div className="rounded-2xl border border-neutral-800 bg-neutral-950 p-4 shadow-2xl">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-xs font-semibold uppercase tracking-widest text-neutral-400">
              CSV Batch Classification
            </h2>
            <p className="mt-0.5 text-xs text-neutral-500">
              Upload up to 500 rows with feature columns or raw <code>domain</code> (parsed in RAM and omitted from history).
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={downloadSample}
              className="inline-flex items-center gap-1.5 rounded-lg border border-neutral-800 bg-neutral-900 px-3 py-1.5 text-xs text-neutral-200 hover:border-white"
            >
              <FileSpreadsheet className="h-3.5 w-3.5" /> Download sample CSV
            </button>
            <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-neutral-800 bg-neutral-900 px-3 py-1.5 text-xs text-neutral-200 hover:border-white">
              <Upload className="h-3.5 w-3.5" /> Choose .csv file
              <input
                type="file"
                accept=".csv,text/csv"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) handleFile(f);
                }}
              />
            </label>
          </div>
        </div>

        <textarea
          value={csvText}
          onChange={(e) => setCsvText(e.target.value)}
          rows={6}
          className="w-full rounded-xl border border-neutral-800 bg-black p-3 font-mono text-xs text-neutral-200 focus:border-white focus:outline-none"
        />

        {error ? (
          <div className="mt-2 rounded-lg border border-neutral-700 bg-neutral-900 px-3 py-2 text-xs text-white">
            {error}
          </div>
        ) : null}

        <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
          <span className="text-xs text-neutral-500">
            {apiOnline ? "All batch predictions are automatically saved to SQLite History." : "API offline — start FastAPI to process CSV batches."}
          </span>
          <button
            type="button"
            disabled={!apiOnline || loading || !csvText.trim()}
            onClick={handleRunBatch}
            className="rounded-xl border border-white bg-white px-4 py-2 text-xs font-bold text-black transition hover:bg-neutral-200 disabled:opacity-40"
          >
            {loading ? "Scoring batch..." : "Run Batch Classification"}
          </button>
        </div>
      </div>

      {result ? (
        <div className="rounded-2xl border border-neutral-800 bg-neutral-950 p-4 shadow-2xl">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap gap-2 text-xs">
              <span className="rounded-full border border-neutral-700 bg-black px-3 py-1 text-neutral-200">
                Total: <strong>{result.summary.total}</strong>
              </span>
              <span className="rounded-full border border-white bg-white px-3 py-1 font-bold text-black">
                BENIGN: {result.summary.benign}
              </span>
              <span className="rounded-full border border-neutral-500 bg-neutral-900 px-3 py-1 font-bold text-white">
                MALICIOUS: {result.summary.malicious}
              </span>
            </div>
            <button
              type="button"
              onClick={exportResultsCsv}
              className="inline-flex items-center gap-1.5 rounded-lg border border-neutral-800 bg-neutral-900 px-3 py-1.5 text-xs text-neutral-200 hover:border-white"
            >
              <Download className="h-3.5 w-3.5" /> Export predictions (.csv)
            </button>
          </div>

          <div className="overflow-x-auto rounded-xl border border-neutral-800">
            <table className="w-full border-collapse text-left text-xs">
              <thead className="bg-black text-neutral-400">
                <tr>
                  <th className="border-b border-neutral-800 px-3 py-2">Row</th>
                  <th className="border-b border-neutral-800 px-3 py-2">Verdict</th>
                  <th className="border-b border-neutral-800 px-3 py-2">Prob.</th>
                  <th className="border-b border-neutral-800 px-3 py-2">Anonymized Text</th>
                  <th className="border-b border-neutral-800 px-3 py-2 text-right">Graph</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-neutral-900">
                {result.items.map((item) => (
                  <tr key={item.row_index} className="hover:bg-neutral-900/60">
                    <td className="px-3 py-2 font-mono text-neutral-500">{item.row_index}</td>
                    <td className="px-3 py-2">
                      <span
                        className={`inline-block rounded-full border px-2.5 py-0.5 text-[11px] font-bold ${
                          item.class_id === 0
                            ? "border-white bg-white text-black"
                            : "border-neutral-500 bg-neutral-900 text-white"
                        }`}
                      >
                        {item.label}
                      </span>
                    </td>
                    <td className="px-3 py-2 font-mono text-neutral-200">
                      {(item.probability * 100).toFixed(2)}%
                    </td>
                    <td className="max-w-md truncate px-3 py-2 font-mono text-[11px] text-neutral-400">
                      {item.formatted_text}
                    </td>
                    <td className="px-3 py-2 text-right">
                      <button
                        type="button"
                        onClick={() => replayRow(item.history_id, item.row_index)}
                        className="inline-flex items-center gap-1 rounded-lg border border-neutral-700 bg-black px-2.5 py-1 text-[11px] font-semibold text-white hover:border-white"
                      >
                        <Play className="h-3 w-3 fill-current" /> Replay
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      ) : null}
    </div>
  );
}
