import type { ModelMetrics, TraceResult } from "../types";

interface TraceInspectorProps {
  trace: TraceResult | null;
  metrics: ModelMetrics | null;
}

export function TraceInspector({ trace, metrics }: TraceInspectorProps) {
  return (
    <div className="grid grid-cols-1 gap-4 xl:grid-cols-3">
      {/* Anonymized text & WordPiece tokens */}
      <div className="rounded-2xl border border-neutral-800 bg-neutral-950 p-4">
        <h2 className="mb-3 text-xs font-semibold uppercase tracking-widest text-neutral-400">
          Anonymized Text &amp; Tokens (DistilBERT)
        </h2>
        <div className="mb-3 rounded-lg border border-neutral-800 bg-black p-2.5 font-mono text-xs text-neutral-200 break-words">
          {trace?.formatted_text ?? "—"}
        </div>
        <div className="flex max-h-48 flex-wrap gap-1.5 overflow-y-auto">
          {(trace?.tokens ?? []).map((item, i) => {
            const isSpecial = item.token.startsWith("[") && item.token.endsWith("]");
            return (
              <span
                key={`${item.id}-${i}`}
                className={`inline-flex items-center gap-1 rounded-md border px-2 py-1 font-mono text-[11px] ${
                  isSpecial
                    ? "border-white bg-white font-bold text-black"
                    : "border-neutral-800 bg-neutral-900 text-neutral-100"
                }`}
              >
                {item.token}
                <small className={isSpecial ? "text-neutral-600" : "text-neutral-500"}>#{item.id}</small>
              </span>
            );
          })}
        </div>
      </div>

      {/* Normalized numerical features */}
      <div className="rounded-2xl border border-neutral-800 bg-neutral-950 p-4">
        <h2 className="mb-3 text-xs font-semibold uppercase tracking-widest text-neutral-400">
          26 Numerical Features (MinMax [0..1])
        </h2>
        <div className="grid max-h-60 grid-cols-2 gap-x-3 gap-y-2 overflow-y-auto pr-1">
          {trace
            ? Object.entries(trace.scaled_numerical).map(([name, scaled]) => {
                const raw = trace.raw_numerical[name];
                return (
                  <div key={name} className="text-[11px]">
                    <div className="mb-0.5 flex justify-between text-neutral-400">
                      <span className="truncate font-medium text-neutral-200">{name}</span>
                      <span>
                        {raw} → {(scaled * 100).toFixed(0)}%
                      </span>
                    </div>
                    <div className="h-1.5 overflow-hidden rounded-full border border-neutral-800 bg-black">
                      <div
                        className="h-full rounded-full bg-white transition-all duration-300"
                        style={{ width: `${Math.max(2, scaled * 100)}%` }}
                      />
                    </div>
                  </div>
                );
              })
            : null}
        </div>
      </div>

      {/* Real test evaluation metrics */}
      <div className="rounded-2xl border border-neutral-800 bg-neutral-950 p-4">
        <h2 className="mb-3 text-xs font-semibold uppercase tracking-widest text-neutral-400">
          Holdout Evaluation ({metrics ? `${metrics.test_samples.toLocaleString()} test` : "artifacts/v1"})
        </h2>
        <div className="mb-3 grid grid-cols-2 gap-2">
          <div className="rounded-lg border border-neutral-800 bg-black px-3 py-2">
            <span className="block text-[11px] text-neutral-400">Accuracy</span>
            <strong className="text-base text-white">
              {metrics ? `${(metrics.accuracy * 100).toFixed(2)}%` : "—"}
            </strong>
          </div>
          <div className="rounded-lg border border-neutral-800 bg-black px-3 py-2">
            <span className="block text-[11px] text-neutral-400">F1-Score</span>
            <strong className="text-base text-white">
              {metrics ? `${(metrics.f1 * 100).toFixed(2)}%` : "—"}
            </strong>
          </div>
          <div className="rounded-lg border border-neutral-800 bg-black px-3 py-2">
            <span className="block text-[11px] text-neutral-400">Precision</span>
            <strong className="text-base text-white">
              {metrics ? `${(metrics.precision * 100).toFixed(2)}%` : "—"}
            </strong>
          </div>
          <div className="rounded-lg border border-neutral-800 bg-black px-3 py-2">
            <span className="block text-[11px] text-neutral-400">ROC-AUC</span>
            <strong className="text-base text-white">
              {metrics?.roc_auc ? metrics.roc_auc.toFixed(4) : "—"}
            </strong>
          </div>
        </div>
        <table className="w-full border-collapse text-center text-xs">
          <thead>
            <tr>
              <th className="border border-neutral-800 bg-black p-1.5 text-neutral-400">Actual \ Pred</th>
              <th className="border border-neutral-800 bg-black p-1.5 text-neutral-400">BENIGN</th>
              <th className="border border-neutral-800 bg-black p-1.5 text-neutral-400">MALICIOUS</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <th className="border border-neutral-800 bg-black p-1.5 text-neutral-400">BENIGN</th>
              <td className="border border-neutral-800 bg-neutral-900 p-1.5 font-bold text-white">
                {metrics?.confusion_matrix?.[0]?.[0] ?? "—"}
              </td>
              <td className="border border-neutral-800 bg-neutral-950 p-1.5 text-neutral-500">
                {metrics?.confusion_matrix?.[0]?.[1] ?? "—"}
              </td>
            </tr>
            <tr>
              <th className="border border-neutral-800 bg-black p-1.5 text-neutral-400">MALICIOUS</th>
              <td className="border border-neutral-800 bg-neutral-950 p-1.5 text-neutral-500">
                {metrics?.confusion_matrix?.[1]?.[0] ?? "—"}
              </td>
              <td className="border border-neutral-800 bg-neutral-900 p-1.5 font-bold text-white">
                {metrics?.confusion_matrix?.[1]?.[1] ?? "—"}
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  );
}
