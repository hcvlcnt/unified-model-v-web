import { Play } from "lucide-react";
import { PRESETS } from "../presets";
import type { DnsPayload } from "../types";

interface InputSidebarProps {
  form: DnsPayload;
  loading: boolean;
  onChange: (next: DnsPayload) => void;
  onSelectPreset: (key: string) => void;
  onSubmit: () => void;
}

const CHECKBOX_FIELDS: Array<keyof DnsPayload> = [
  "DomainInAlexaDB",
  "MXDnsResponse",
  "TXTDnsResponse",
  "HasSPFInfo",
  "HasDkimInfo",
  "HasDmarcInfo",
  "IpReputation",
  "DomainReputation",
  "CommonPorts",
];

export function InputSidebar({
  form,
  loading,
  onChange,
  onSelectPreset,
  onSubmit,
}: InputSidebarProps) {
  const updateField = <K extends keyof DnsPayload>(key: K, value: DnsPayload[K]) => {
    onChange({ ...form, [key]: value });
  };

  return (
    <aside className="rounded-2xl border border-neutral-800 bg-neutral-950 p-4 shadow-2xl">
      <h2 className="mb-3 text-xs font-semibold uppercase tracking-widest text-neutral-400">
        1. Domain / DNS Log Input
      </h2>

      <div className="mb-3.5 grid grid-cols-2 gap-2">
        {Object.entries(PRESETS).map(([key, preset]) => (
          <button
            key={key}
            type="button"
            onClick={() => onSelectPreset(key)}
            className="rounded-lg border border-neutral-800 bg-neutral-900 p-2 text-left transition hover:-translate-y-0.5 hover:border-white"
          >
            <div className="text-xs font-semibold text-white">{preset.title}</div>
            <div className="truncate text-[11px] text-neutral-400">{preset.subtitle}</div>
          </button>
        ))}
      </div>

      <form
        onSubmit={(e) => {
          e.preventDefault();
          onSubmit();
        }}
        className="space-y-2.5"
      >
        <div>
          <label className="mb-1 block text-[11px] text-neutral-400">
            Domain (optional — parsed in RAM only for lexical features)
          </label>
          <input
            type="text"
            value={form.domain ?? ""}
            onChange={(e) => updateField("domain", e.target.value || null)}
            placeholder="e.g., login-verify-99.online"
            className="w-full rounded-lg border border-neutral-800 bg-black px-2.5 py-2 text-xs text-white focus:border-white focus:outline-none"
          />
        </div>

        <div className="grid grid-cols-2 gap-2">
          <div>
            <label className="mb-1 block text-[11px] text-neutral-400">DNSRecordType</label>
            <select
              value={form.DNSRecordType}
              onChange={(e) => updateField("DNSRecordType", e.target.value)}
              className="w-full rounded-lg border border-neutral-800 bg-black px-2.5 py-2 text-xs text-white focus:border-white focus:outline-none"
            >
              <option value="A">A</option>
              <option value="CNAME">CNAME</option>
              <option value="MX">MX</option>
            </select>
          </div>
          <div>
            <label className="mb-1 block text-[11px] text-neutral-400">TLD (fallback if no domain)</label>
            <input
              type="text"
              value={form.TLD ?? ""}
              onChange={(e) => updateField("TLD", e.target.value || null)}
              placeholder="com"
              className="w-full rounded-lg border border-neutral-800 bg-black px-2.5 py-2 text-xs text-white focus:border-white focus:outline-none"
            />
          </div>
          <div>
            <label className="mb-1 block text-[11px] text-neutral-400">CountryCode</label>
            <input
              type="text"
              value={form.CountryCode}
              onChange={(e) => updateField("CountryCode", e.target.value)}
              className="w-full rounded-lg border border-neutral-800 bg-black px-2.5 py-2 text-xs text-white focus:border-white focus:outline-none"
            />
          </div>
          <div>
            <label className="mb-1 block text-[11px] text-neutral-400">RegisteredCountry</label>
            <input
              type="text"
              value={form.RegisteredCountry}
              onChange={(e) => updateField("RegisteredCountry", e.target.value)}
              className="w-full rounded-lg border border-neutral-800 bg-black px-2.5 py-2 text-xs text-white focus:border-white focus:outline-none"
            />
          </div>
        </div>

        <div>
          <label className="mb-1 block text-[11px] text-neutral-400">RegisteredOrg</label>
          <input
            type="text"
            value={form.RegisteredOrg}
            onChange={(e) => updateField("RegisteredOrg", e.target.value)}
            className="w-full rounded-lg border border-neutral-800 bg-black px-2.5 py-2 text-xs text-white focus:border-white focus:outline-none"
          />
        </div>

        <div className="grid grid-cols-2 gap-2">
          <div>
            <label className="mb-1 block text-[11px] text-neutral-400">ASN</label>
            <input
              type="number"
              value={form.ASN}
              onChange={(e) => updateField("ASN", Number(e.target.value))}
              className="w-full rounded-lg border border-neutral-800 bg-black px-2.5 py-2 text-xs text-white focus:border-white focus:outline-none"
            />
          </div>
          <div>
            <label className="mb-1 block text-[11px] text-neutral-400">HttpResponseCode</label>
            <input
              type="number"
              value={form.HttpResponseCode}
              onChange={(e) => updateField("HttpResponseCode", Number(e.target.value))}
              className="w-full rounded-lg border border-neutral-800 bg-black px-2.5 py-2 text-xs text-white focus:border-white focus:outline-none"
            />
          </div>
        </div>

        <div className="grid grid-cols-2 gap-x-2 gap-y-1.5 rounded-xl border border-neutral-800 bg-black p-2.5">
          {CHECKBOX_FIELDS.map((field) => (
            <label key={field} className="flex cursor-pointer items-center gap-1.5 text-[11px] text-neutral-200">
              <input
                type="checkbox"
                checked={Boolean(form[field])}
                onChange={(e) => updateField(field, e.target.checked as DnsPayload[typeof field])}
                className="accent-white"
              />
              {field}
            </label>
          ))}
        </div>

        <details className="rounded-xl border border-neutral-800 bg-black p-2.5">
          <summary className="cursor-pointer text-[11px] font-semibold text-neutral-400">
            Manual lexical overrides (when domain is omitted)
          </summary>
          <div className="mt-2 grid grid-cols-2 gap-2">
            {(
              [
                ["CreationDate", 1],
                ["LastUpdateDate", 1],
                ["DomainLength", 1],
                ["Entropy", 0.1],
                ["ConsoantRatio", 0.05],
                ["VowelRatio", 0.05],
                ["ConsoantSequence", 1],
                ["VowelSequence", 1],
              ] as Array<[keyof DnsPayload, number]>
            ).map(([field, step]) => (
              <div key={field}>
                <label className="mb-0.5 block text-[10px] text-neutral-400">{field}</label>
                <input
                  type="number"
                  step={step}
                  value={Number(form[field] ?? 0)}
                  onChange={(e) => updateField(field, Number(e.target.value) as DnsPayload[typeof field])}
                  className="w-full rounded-md border border-neutral-800 bg-neutral-950 px-2 py-1 text-xs text-white focus:border-white focus:outline-none"
                />
              </div>
            ))}
          </div>
        </details>

        <button
          type="submit"
          disabled={loading}
          className="flex w-full items-center justify-center gap-2 rounded-xl border border-white bg-white px-4 py-2.5 text-sm font-bold text-black transition hover:bg-neutral-200 disabled:opacity-50"
        >
          <Play className="h-4 w-4 fill-current" />
          {loading ? "Running inference..." : "Classify & Animate Graph"}
        </button>
      </form>
    </aside>
  );
}
