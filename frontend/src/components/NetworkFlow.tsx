import { useEffect, useMemo, useRef, useState } from "react";
import { Pause, Play, Repeat, SkipBack, SkipForward } from "lucide-react";
import type { TraceResult } from "../types";

interface NodeSpec {
  x: number;
  y: number;
  r: number;
  branch: "text" | "num" | "fusion" | "output";
  idx: number;
}

interface EdgeSpec {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  stage: number;
  branch: "text" | "num" | "fusion" | "output";
}

interface NetworkFlowProps {
  trace: TraceResult | null;
  domainLabel: string;
  replayNonce: number;
  mode?: "interactive" | "live";
  livePhase?: "idle" | "running" | "result";
}

const STEP_PILLS = [
  { title: "1. Input", sub: "Anonymization" },
  { title: "2. Encoding", sub: "Tokens + MinMax" },
  { title: "3. Branches", sub: "DistilBERT & MLP" },
  { title: "4. Projection", sub: "64d + 16d" },
  { title: "5. Fusion", sub: "Concat 80 → 32" },
  { title: "6. Output", sub: "Sigmoid & Verdict" },
];

const STEP_DESCRIPTIONS = [
  "Step 1 — Edge Anonymization: If a raw domain is provided, lexical metrics are computed in RAM and discarded; Domain and Ip never enter the Transformer.",
  "Step 2 — Tokenization & Scaling: Textual DNS metadata becomes WordPiece tokens (max_length=48) while all 26 numerical features are MinMax-scaled to [0, 1].",
  "Step 3 — Parallel Branches: Above, DistilBERT runs 6 self-attention layers; below, the signal traverses the Tabular MLP (26 → 64 → 32 → 16).",
  "Step 4 — Latent Projections: The 768d [CLS] embedding projects to 64 ReLU units, while the MLP converges to 16 ReLU units.",
  "Step 5 — Multimodal Fusion: Both representations concatenate into 80 dimensions (64 + 16) and pass through Dense(32, ReLU) + Dropout(0.2).",
  "Step 6 — Sigmoid Decision: The final neuron outputs P(MALICIOUS) in [0, 1]; probabilities ≥ 0.50 are classified as MALICIOUS.",
];

function linspace(a: number, b: number, n: number): number[] {
  if (n === 1) return [(a + b) / 2];
  return Array.from({ length: n }, (_, i) => a + (i * (b - a)) / (n - 1));
}

function makeColumn(x: number, ys: number[], r: number, branch: NodeSpec["branch"]): NodeSpec[] {
  return ys.map((y, idx) => ({ x, y, r, branch, idx }));
}

function connectAll(src: Array<{ x: number; y: number }>, dst: NodeSpec[], stage: number, branch: EdgeSpec["branch"]): EdgeSpec[] {
  const out: EdgeSpec[] = [];
  for (const a of src) {
    for (const b of dst) {
      out.push({ x1: a.x, y1: a.y, x2: b.x, y2: b.y, stage, branch });
    }
  }
  return out;
}

export function NetworkFlow({
  trace,
  domainLabel,
  replayNonce,
  mode = "interactive",
  livePhase = "idle",
}: NetworkFlowProps) {
  const [currentStep, setCurrentStep] = useState(0);
  const [stepProgress, setStepProgress] = useState(0);
  const [isPlaying, setIsPlaying] = useState(mode === "interactive");
  const [loopMode, setLoopMode] = useState(mode === "interactive");
  const [speed, setSpeed] = useState(1);

  const animRef = useRef<{ step: number; progress: number; lastTs: number | null }>({
    step: 0,
    progress: 0,
    lastTs: null,
  });

  const graph = useMemo(() => {
    const tokLayer = makeColumn(238, [86, 114, 142, 170, 198], 9, "text");
    const bertLayer = makeColumn(380, [78, 106, 134, 162, 190], 11, "text");
    const clsNode = makeColumn(515, [134], 17, "text");
    const textProj = makeColumn(650, [84, 109, 134, 159, 184], 9, "text");

    const numIn = makeColumn(238, linspace(276, 488, 10), 6.5, "num");
    const numH1 = makeColumn(365, linspace(284, 480, 8), 7.5, "num");
    const numH2 = makeColumn(505, linspace(302, 462, 6), 8.5, "num");
    const numH3 = makeColumn(650, linspace(326, 438, 4), 9.5, "num");

    const fusionConcat = makeColumn(790, linspace(165, 365, 6), 10, "fusion");
    const fusionDense = makeColumn(910, linspace(195, 335, 4), 10.5, "fusion");
    const outputNode = makeColumn(1035, [265], 22, "output");

    const columns = [
      { nodes: tokLayer, label: "WordPiece", sub: "max_len=48", y: 214, stage: 1 },
      { nodes: bertLayer, label: "DistilBERT", sub: "6 layers", y: 214, stage: 2 },
      { nodes: clsNode, label: "[CLS]", sub: "768d", y: 214, stage: 2 },
      { nodes: textProj, label: "text_proj", sub: "64d ReLU", y: 214, stage: 3 },
      { nodes: numIn, label: "MinMax", sub: "26d [0..1]", y: 504, stage: 1 },
      { nodes: numH1, label: "MLP 1", sub: "64d ReLU", y: 504, stage: 2 },
      { nodes: numH2, label: "MLP 2", sub: "32d ReLU", y: 504, stage: 2 },
      { nodes: numH3, label: "MLP 3", sub: "16d ReLU", y: 504, stage: 3 },
      { nodes: fusionConcat, label: "Concat", sub: "80d (64+16)", y: 406, stage: 4 },
      { nodes: fusionDense, label: "Fusion", sub: "32d ReLU", y: 406, stage: 4 },
      { nodes: outputNode, label: "Output", sub: "Sigmoid", y: 318, stage: 5 },
    ];

    const edges = [
      ...connectAll([{ x: 172, y: 222 }], tokLayer, 1, "text"),
      ...connectAll(tokLayer, bertLayer, 2, "text"),
      ...connectAll(bertLayer, clsNode, 2, "text"),
      ...connectAll(clsNode, textProj, 3, "text"),
      ...connectAll([{ x: 172, y: 300 }], numIn, 1, "num"),
      ...connectAll(numIn, numH1, 2, "num"),
      ...connectAll(numH1, numH2, 2, "num"),
      ...connectAll(numH2, numH3, 3, "num"),
      ...connectAll(textProj, fusionConcat.slice(0, 4), 4, "text"),
      ...connectAll(numH3, fusionConcat.slice(2, 6), 4, "num"),
      ...connectAll(fusionConcat, fusionDense, 4, "fusion"),
      ...connectAll(fusionDense, outputNode, 5, "output"),
    ];

    return { columns, edges };
  }, []);

  useEffect(() => {
    if (mode === "live") {
      if (livePhase === "running") {
        setCurrentStep(4);
      } else if (livePhase === "result") {
        setCurrentStep(5);
      } else {
        setCurrentStep(0);
      }
      return;
    }
    animRef.current = { step: 0, progress: 0, lastTs: null };
    setCurrentStep(0);
    setStepProgress(0);
    setIsPlaying(true);
  }, [replayNonce, mode, livePhase]);

  useEffect(() => {
    if (mode === "live") return;
    let rafId = 0;
    const tick = (ts: number) => {
      const state = animRef.current;
      if (state.lastTs === null) state.lastTs = ts;
      const dt = (ts - state.lastTs) / 1000;
      state.lastTs = ts;

      if (isPlaying && trace) {
        state.progress += dt * 0.85 * speed;
        if (state.progress >= 1) {
          state.progress = 0;
          if (state.step < 5) {
            state.step += 1;
            setCurrentStep(state.step);
          } else if (loopMode) {
            state.step = 0;
            setCurrentStep(0);
          } else {
            setIsPlaying(false);
          }
        }
        setStepProgress(state.progress);
      }
      rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [isPlaying, loopMode, speed, trace, mode]);

  const verdictRgb = useMemo(() => {
    if (!trace) return "167, 139, 250";
    return trace.prediction.class_id === 1 ? "244, 63, 94" : "16, 185, 129";
  }, [trace]);

  const branchColor = (branch: EdgeSpec["branch"], alpha = 1) => {
    const rgb = {
      text: "56, 189, 248",
      num: "245, 158, 11",
      fusion: "167, 139, 250",
      output: verdictRgb,
    }[branch];
    return `rgba(${rgb}, ${alpha})`;
  };

  const scaledValues = useMemo(() => (trace ? Object.values(trace.scaled_numerical) : []), [trace]);

  const activeEdges = useMemo(() => {
    if (mode === "live") return [];
    if (currentStep < 1 || currentStep > 5) return [];
    const subset = graph.edges.filter((e) => e.stage === currentStep);
    const stride = Math.max(1, Math.floor(subset.length / 26));
    return subset.filter((_, idx) => idx % stride === 0);
  }, [graph.edges, currentStep, mode]);

  const jumpTo = (step: number) => {
    animRef.current.step = step;
    animRef.current.progress = 0.25;
    setCurrentStep(step);
    setStepProgress(0.25);
  };

  const togglePlay = () => {
    if (!isPlaying && currentStep === 5 && !loopMode) {
      animRef.current.step = 0;
      animRef.current.progress = 0;
      setCurrentStep(0);
      setStepProgress(0);
    }
    animRef.current.lastTs = null;
    setIsPlaying((prev) => !prev);
  };

  const tldDisplay = trace?.formatted_text.split("tld: ")[1]?.split(" ")[0] || "—";
  const recordDisplay =
    trace?.formatted_text.split("record: ")[1]?.split(" |")[0] || "A";
  const shortDomain = domainLabel
    ? domainLabel.length > 21
      ? `${domainLabel.slice(0, 19)}…`
      : domainLabel
    : "(metadata only)";

  return (
    <div className="rounded-2xl border border-neutral-800 bg-neutral-950 p-4 shadow-2xl">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h2 className="text-xs font-semibold uppercase tracking-widest text-neutral-400">
          {mode === "live"
            ? "Live Model State (Synced 1:1 with Inference)"
            : "2. Unified Architecture Propagation"}
        </h2>
        {mode === "live" ? (
          <span className="rounded-full border border-neutral-800 bg-black px-3 py-1 font-mono text-[11px] text-neutral-300">
            {livePhase === "running"
              ? "⚡ RUNNING INFERENCE NOW"
              : livePhase === "result" && trace
              ? `● COMPLETED IN ${trace.latency_ms} ms`
              : trace
              ? `○ LAST: ${trace.prediction.label} (${trace.latency_ms} ms)`
              : "○ STANDBY"}
          </span>
        ) : (
          <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => {
              setIsPlaying(false);
              jumpTo(Math.max(0, currentStep - 1));
            }}
            className="inline-flex items-center gap-1 rounded-lg border border-neutral-800 bg-neutral-900 px-2.5 py-1.5 text-xs text-neutral-200 hover:border-white"
          >
            <SkipBack className="h-3.5 w-3.5" /> Step
          </button>
          <button
            type="button"
            onClick={togglePlay}
            className={`inline-flex items-center gap-1 rounded-lg border px-3 py-1.5 text-xs font-semibold ${
              isPlaying
                ? "border-white bg-white text-black"
                : "border-neutral-800 bg-neutral-900 text-neutral-200 hover:border-white"
            }`}
          >
            {isPlaying ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
            {isPlaying ? "Pause" : "Resume"}
          </button>
          <button
            type="button"
            onClick={() => {
              setIsPlaying(false);
              jumpTo(Math.min(5, currentStep + 1));
            }}
            className="inline-flex items-center gap-1 rounded-lg border border-neutral-800 bg-neutral-900 px-2.5 py-1.5 text-xs text-neutral-200 hover:border-white"
          >
            Step <SkipForward className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={() => setLoopMode((v) => !v)}
            className={`inline-flex items-center gap-1 rounded-lg border px-2.5 py-1.5 text-xs ${
              loopMode
                ? "border-white bg-white font-semibold text-black"
                : "border-neutral-800 bg-neutral-900 text-neutral-300"
            }`}
          >
            <Repeat className="h-3.5 w-3.5" /> GIF Loop: {loopMode ? "ON" : "OFF"}
          </button>
          <select
            value={speed}
            onChange={(e) => setSpeed(Number(e.target.value))}
            className="rounded-lg border border-neutral-800 bg-neutral-900 px-2 py-1.5 text-xs text-neutral-200 focus:border-white focus:outline-none"
          >
            <option value={0.6}>0.6x</option>
            <option value={1}>1.0x</option>
            <option value={1.8}>1.8x</option>
          </select>
          </div>
        )}
      </div>

      <div className="mt-3 grid grid-cols-2 gap-1.5 sm:grid-cols-3 lg:grid-cols-6">
        {STEP_PILLS.map((pill, idx) => {
          const isActive = idx === currentStep;
          const isDone = idx < currentStep;
          return (
            <button
              key={pill.title}
              type="button"
              onClick={() => jumpTo(idx)}
              className={`rounded-lg border px-2.5 py-2 text-left transition ${
                isActive
                  ? "border-white bg-neutral-900 shadow-[0_0_12px_rgba(255,255,255,0.12)]"
                  : isDone
                  ? "border-neutral-700 bg-black"
                  : "border-neutral-800 bg-black hover:border-neutral-600"
              }`}
            >
              <div className="text-xs font-semibold text-white">{pill.title}</div>
              <div className="text-[11px] text-neutral-400">{pill.sub}</div>
            </button>
          );
        })}
      </div>

      <div className="mt-3 overflow-hidden rounded-xl border border-neutral-800 bg-[#030303]">
        <svg viewBox="0 0 1120 530" className="block h-auto w-full">
          <defs>
            <filter id="glowNode" x="-30%" y="-30%" width="160%" height="160%">
              <feGaussianBlur stdDeviation="3.5" result="blur" />
              <feMerge>
                <feMergeNode in="blur" />
                <feMergeNode in="SourceGraphic" />
              </feMerge>
            </filter>
          </defs>

          {/* Monochrome architecture containers */}
          <rect x="195" y="18" width="525" height="196" rx="14" fill="#090909" stroke="#262626" strokeDasharray="5 5" />
          <text x="212" y="40" fill="#a3a3a3" fontSize="12" fontWeight="700" letterSpacing="0.06em">
            TEXTUAL BRANCH (DISTILBERT)
          </text>

          <rect x="195" y="232" width="525" height="278" rx="14" fill="#090909" stroke="#262626" strokeDasharray="5 5" />
          <text x="212" y="254" fill="#a3a3a3" fontSize="12" fontWeight="700" letterSpacing="0.06em">
            NUMERICAL BRANCH (TABULAR MLP)
          </text>

          <rect x="742" y="80" width="360" height="360" rx="14" fill="#090909" stroke="#262626" strokeDasharray="5 5" />
          <text x="760" y="104" fill="#a3a3a3" fontSize="12" fontWeight="700" letterSpacing="0.06em">
            MULTIMODAL FUSION HEAD
          </text>

          {/* Edges: dark gray when idle, colored in real time during running/result */}
          <g>
            {graph.edges.map((e, idx) => {
              const isLiveHot =
                mode === "live" &&
                ((livePhase === "running" && e.stage <= 4) || livePhase === "result");
              const stroke =
                mode === "live"
                  ? isLiveHot
                    ? branchColor(e.branch, livePhase === "running" ? 0.78 : 0.65)
                    : trace && e.stage <= 5 && currentStep >= 5
                    ? branchColor(e.branch, 0.22)
                    : "#242424"
                  : e.stage === currentStep
                  ? branchColor(e.branch, 0.72)
                  : e.stage < currentStep
                  ? branchColor(e.branch, 0.28)
                  : "#242424";
              const width =
                mode === "live"
                  ? isLiveHot
                    ? 1.7
                    : 1.0
                  : e.stage === currentStep
                  ? 1.65
                  : e.stage < currentStep
                  ? 1.2
                  : 1.0;
              return (
                <line
                  key={idx}
                  x1={e.x1}
                  y1={e.y1}
                  x2={e.x2}
                  y2={e.y2}
                  stroke={stroke}
                  strokeWidth={width}
                  opacity={0.85}
                />
              );
            })}
          </g>

          {/* Moving colored information pulses */}
          <g>
            {activeEdges.map((e, i) => {
              const t = (stepProgress + (i % 5) * 0.07) % 1;
              return (
                <circle
                  key={i}
                  cx={e.x1 + (e.x2 - e.x1) * t}
                  cy={e.y1 + (e.y2 - e.y1) * t}
                  r={3.2}
                  fill={branchColor(e.branch, 0.98)}
                />
              );
            })}
          </g>

          {/* Monochrome input box */}
          <g>
            <rect x="20" y="178" width="152" height="164" rx="12" fill="#0d0d0d" stroke="#525252" strokeWidth="1.6" />
            <text x="96" y="202" textAnchor="middle" fill="#ffffff" fontSize="12" fontWeight="700">
              DNS INPUT
            </text>
            <text x="96" y="224" textAnchor="middle" fill="#e5e5e5" fontSize="10.5">
              {shortDomain}
            </text>
            <rect x="32" y="238" width="128" height="24" rx="6" fill="#171717" stroke="#404040" />
            <text x="96" y="254" textAnchor="middle" fill="#d4d4d4" fontSize="9.5" fontWeight="600">
              Domain/IP omitted
            </text>
            <text x="96" y="282" textAnchor="middle" fill="#a3a3a3" fontSize="9.5">
              record: {recordDisplay} | tld: {tldDisplay}
            </text>
            <text x="96" y="302" textAnchor="middle" fill="#d4d4d4" fontSize="9.5">
              + 26 numerical features
            </text>
            <text x="96" y="324" textAnchor="middle" fill="#737373" fontSize="8.5">
              Lexical extracted in RAM
            </text>
          </g>

          {/* Colored neural network nodes */}
          {graph.columns.map((col) => (
            <g key={`${col.label}-${col.y}`}>
              {col.nodes.map((n) => {
                const active = currentStep >= col.stage;
                let intensity = 0.25;
                if (active) {
                  if (n.branch === "num" && col.stage === 1 && scaledValues.length) {
                    const mappedIdx = Math.min(
                      scaledValues.length - 1,
                      Math.floor((n.idx / 10) * scaledValues.length),
                    );
                    intensity = 0.3 + 0.7 * scaledValues[mappedIdx];
                  } else if (n.branch === "output") {
                    intensity = 0.45 + 0.55 * (trace?.prediction.probability ?? 0);
                  } else {
                    intensity = col.stage === currentStep ? 0.95 : 0.55;
                  }
                }
                return (
                  <circle
                    key={n.idx}
                    cx={n.x}
                    cy={n.y}
                    r={n.r}
                    fill={active ? branchColor(n.branch, 0.18 + 0.55 * intensity) : "#0a0a0a"}
                    stroke={branchColor(n.branch, active ? 0.95 : 0.4)}
                    strokeWidth={1.6}
                    filter={col.stage === currentStep ? "url(#glowNode)" : undefined}
                  />
                );
              })}
              <text x={col.nodes[0].x} y={col.y - 11} textAnchor="middle" fill="#d4d4d4" fontSize="10.5" fontWeight="700">
                {col.label}
              </text>
              <text x={col.nodes[0].x} y={col.y + 1} textAnchor="middle" fill="#737373" fontSize="9">
                {col.sub}
              </text>
            </g>
          ))}

          {/* Output node label & probability */}
          <text x="1035" y="269" textAnchor="middle" fill="#ffffff" fontSize="10.5" fontWeight="800">
            {trace
              ? (mode === "live" ? livePhase !== "running" : currentStep >= 5)
                ? `${(trace.prediction.probability * 100).toFixed(1)}%`
                : "..."
              : "—"}
          </text>
          <text
            x="1035"
            y="228"
            textAnchor="middle"
            fill={
              trace && (mode === "live" ? livePhase !== "running" : currentStep >= 5)
                ? trace.prediction.class_id === 1
                  ? "#f43f5e"
                  : "#10b981"
                : "#a3a3a3"
            }
            fontSize="12"
            fontWeight="800"
          >
            {mode === "live"
              ? livePhase === "running"
                ? "INFERRING..."
                : trace
                ? trace.prediction.label
                : "STANDBY"
              : trace
              ? currentStep >= 5
                ? trace.prediction.label
                : "PROCESSING"
              : "WAITING"}
          </text>
        </svg>
      </div>

      <div className="mt-3 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-neutral-800 bg-black px-3.5 py-2.5 text-xs">
        <div className="text-neutral-300">
          {mode === "live"
            ? livePhase === "running"
              ? "Executing real forward pass (DistilBERT + MLP + Fusion)..."
              : trace
              ? `Last event classified in ${trace.latency_ms} ms — awaiting next collector packet.`
              : "Waiting for real-time collector events."
            : STEP_DESCRIPTIONS[currentStep]}
        </div>
        <span
          className={`rounded-full border px-3 py-1 text-xs font-bold tracking-wide ${
            trace && (mode === "live" ? livePhase !== "running" : currentStep >= 5)
              ? trace.prediction.class_id === 0
                ? "border-white bg-white text-black"
                : "border-white bg-neutral-900 text-white"
              : "border-neutral-700 bg-neutral-900 text-neutral-300"
          }`}
        >
          {mode === "live"
            ? livePhase === "running"
              ? "RUNNING..."
              : trace
              ? `${trace.prediction.label} • ${(trace.prediction.probability * 100).toFixed(1)}% (${trace.latency_ms} ms)`
              : "STANDBY"
            : trace
            ? currentStep >= 5
              ? `${trace.prediction.label} • ${(trace.prediction.probability * 100).toFixed(1)}% (${trace.latency_ms} ms)`
              : "PROPAGATING LAYERS..."
            : "WAITING"}
        </span>
      </div>
    </div>
  );
}
