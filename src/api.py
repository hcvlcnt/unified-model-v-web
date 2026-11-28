"""FastAPI serving entrypoint for production DNS classification and UI hosting."""

from __future__ import annotations

import asyncio
import csv
import io
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from src.config import DEFAULT_ARTIFACTS_DIR, PROJECT_ROOT
from src.history import HistoryStore
from src.predict import UnifiedPredictor

_STATIC_DIR = Path(__file__).resolve().parent / "static"
_FRONTEND_DIST_DIR = PROJECT_ROOT / "frontend" / "dist"
_predictor: UnifiedPredictor | None = None
_history_store: HistoryStore | None = None
_event_loop: asyncio.AbstractEventLoop | None = None
_subscribers: set[asyncio.Queue[str]] = set()


class DnsPredictRequest(BaseModel):
    """Input payload accepting anonymous DNS features or an optional raw domain for lexical extraction."""

    model_config = ConfigDict(extra="allow")

    domain: str | None = Field(
        default=None,
        description="Optional raw domain name used only in memory to compute lexical features.",
    )
    DNSRecordType: str = "A"
    CountryCode: str = "unknown"
    RegisteredCountry: str = "unknown"
    RegisteredOrg: str = "unknown"
    TLD: str | None = None

    ASN: float = -1
    SubdomainNumber: float | None = None
    Entropy: float | None = None
    EntropyOfSubDomains: float | None = None
    StrangeCharacters: float | None = None
    ConsoantRatio: float | None = None
    NumericRatio: float | None = None
    SpecialCharRatio: float | None = None
    VowelRatio: float | None = None
    ConsoantSequence: float | None = None
    VowelSequence: float | None = None
    NumericSequence: float | None = None
    SpecialCharSequence: float | None = None
    DomainLength: float | None = None
    IpReputation: bool | int = 0
    DomainReputation: bool | int = 0
    MXDnsResponse: bool | int = 0
    TXTDnsResponse: bool | int = 0
    HasSPFInfo: bool | int = 0
    HasDkimInfo: bool | int = 0
    HasDmarcInfo: bool | int = 0
    DomainInAlexaDB: bool | int = 0
    CommonPorts: bool | int = 0
    CreationDate: float = 0
    LastUpdateDate: float = 0
    HttpResponseCode: float = 0


class BatchPredictRequest(BaseModel):
    items: list[DnsPredictRequest]


class CsvBatchRequest(BaseModel):
    csv_text: str = Field(..., description="CSV content with header matching DNS features or `domain`.")


class PredictionResponse(BaseModel):
    class_id: int
    label: str
    probability: float


@asynccontextmanager
async def lifespan(_: FastAPI):
    global _predictor, _history_store, _event_loop
    _event_loop = asyncio.get_running_loop()
    artifacts_dir = Path(os.environ.get("MODEL_DIR", str(DEFAULT_ARTIFACTS_DIR)))
    use_onnx = os.environ.get("USE_ONNX", "false").lower() == "true"
    history_db_path = os.environ.get("HISTORY_DB_PATH", str(artifacts_dir.parent / "history.db"))
    _predictor = UnifiedPredictor(artifacts_dir=artifacts_dir, use_onnx=use_onnx)
    _history_store = HistoryStore(history_db_path)
    yield
    _predictor = None
    _history_store = None
    _event_loop = None
    _subscribers.clear()


app = FastAPI(
    title="Unified DNS Malicious Classifier API",
    version="1.1.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if (_FRONTEND_DIST_DIR / "assets").exists():
    app.mount(
        "/assets",
        StaticFiles(directory=str(_FRONTEND_DIST_DIR / "assets")),
        name="frontend-assets",
    )


def _get_predictor() -> UnifiedPredictor:
    if _predictor is None:
        raise HTTPException(status_code=503, detail="Model artifacts are not loaded.")
    return _predictor


def _get_history() -> HistoryStore:
    if _history_store is None:
        raise HTTPException(status_code=503, detail="History store is not initialized.")
    return _history_store


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    dist_index = _FRONTEND_DIST_DIR / "index.html"
    if dist_index.exists():
        return FileResponse(dist_index)
    fallback_index = _STATIC_DIR / "index.html"
    if not fallback_index.exists():
        raise HTTPException(status_code=404, detail="Interactive UI not found.")
    return FileResponse(fallback_index)


@app.get("/health")
def health() -> dict[str, Any]:
    predictor = _get_predictor()
    return {
        "status": "ok",
        "backend": predictor.backend,
        "backbone": predictor.metadata.get("backbone"),
        "include_identifiers": predictor.include_identifiers,
    }


@app.get("/metrics")
def model_metrics() -> dict[str, Any]:
    predictor = _get_predictor()
    metrics_path = predictor.artifacts_dir / "metrics.json"
    if not metrics_path.exists():
        raise HTTPException(status_code=404, detail="metrics.json not found in artifacts directory.")
    return json.loads(metrics_path.read_text(encoding="utf-8"))


@app.post("/predict", response_model=PredictionResponse)
def predict(request: DnsPredictRequest) -> PredictionResponse:
    predictor = _get_predictor()
    result = predictor.predict_one(request.model_dump())
    return PredictionResponse(**result)


def _broadcast_sse(event_name: str, data_obj: dict[str, Any]) -> None:
    """Push a named SSE frame to all connected dashboard clients without blocking."""
    if _event_loop is None or not _subscribers:
        return
    frame = f"event: {event_name}\ndata: {json.dumps(data_obj)}\n\n"

    def _dispatch() -> None:
        for queue in list(_subscribers):
            if queue.full():
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                queue.put_nowait(frame)
            except asyncio.QueueFull:
                pass

    _event_loop.call_soon_threadsafe(_dispatch)


def _publish_live_event(history_id: int, trace: dict[str, Any]) -> None:
    """Broadcast a classified trace + summary to all connected SSE dashboard clients."""
    if _event_loop is None or not _subscribers or _history_store is None:
        return
    entry = _history_store.get_entry(history_id)
    if entry is None:
        return
    entry_summary = {k: v for k, v in entry.items() if k != "trace"}
    entry_summary["has_trace"] = 1
    _broadcast_sse("classification", {"entry": entry_summary, "trace": trace})


@app.post("/predict/trace")
def predict_trace(
    request: DnsPredictRequest,
    source: str = Query(default="single"),
) -> dict[str, Any]:
    predictor = _get_predictor()
    _broadcast_sse(
        "stage",
        {
            "stage": "running",
            "source": source,
            "record_type": request.DNSRecordType,
            "tld": request.TLD or "auto",
        },
    )
    trace = predictor.trace_one(request.model_dump())
    history_id = _get_history().record_trace(trace, source=source)
    trace["history_id"] = history_id
    _publish_live_event(history_id, trace)
    return trace


@app.post("/predict/batch", response_model=list[PredictionResponse])
def predict_batch(request: BatchPredictRequest) -> list[PredictionResponse]:
    predictor = _get_predictor()
    results = predictor.predict_batch([item.model_dump() for item in request.items])
    return [PredictionResponse(**item) for item in results]


@app.post("/predict/batch/csv")
def predict_batch_csv(request: CsvBatchRequest) -> dict[str, Any]:
    predictor = _get_predictor()
    reader = csv.DictReader(io.StringIO(request.csv_text.strip()))
    rows = [dict(row) for row in reader if any(str(v or "").strip() for v in row.values())]
    if not rows:
        raise HTTPException(status_code=400, detail="CSV contains no valid data rows.")
    if len(rows) > 500:
        raise HTTPException(status_code=400, detail="Maximum 500 rows per CSV batch upload.")

    # Reuse trace_one so every row is replayable in history and streamed live.
    traces = [predictor.trace_one(row) for row in rows]
    history_ids = _get_history().record_batch_traces(traces, source="batch")

    summary = {"total": len(traces), "benign": 0, "malicious": 0}
    items = []
    for idx, (trace, hid) in enumerate(zip(traces, history_ids)):
        pred = trace["prediction"]
        if pred["class_id"] == 1:
            summary["malicious"] += 1
        else:
            summary["benign"] += 1
        _publish_live_event(hid, trace)
        items.append(
            {
                "row_index": idx + 1,
                "history_id": hid,
                "formatted_text": trace["formatted_text"],
                "latency_ms": trace["latency_ms"],
                **pred,
            }
        )
    return {"summary": summary, "items": items}


@app.get("/events/stream")
async def events_stream(request: Request) -> StreamingResponse:
    """Server-Sent Events endpoint pushing live classifications to the monitoring dashboard."""
    queue: asyncio.Queue[str] = asyncio.Queue(maxsize=200)
    _subscribers.add(queue)

    async def generator():
        try:
            yield "event: connected\ndata: {\"status\": \"listening\"}\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    frame = await asyncio.wait_for(queue.get(), timeout=15.0)
                    yield frame
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            _subscribers.discard(queue)

    return StreamingResponse(
        generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/history")
def list_history(
    label: str | None = Query(default=None),
    search: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
) -> list[dict[str, Any]]:
    return _get_history().list_entries(label=label, search=search, limit=limit)


@app.get("/history/{entry_id}")
def get_history_entry(entry_id: int) -> dict[str, Any]:
    entry = _get_history().get_entry(entry_id)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"History entry {entry_id} not found.")
    return entry


@app.delete("/history")
def clear_history() -> dict[str, int]:
    deleted = _get_history().clear()
    return {"deleted": deleted}
