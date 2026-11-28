<div align="center">

# 🛡️ Unified DNS Classifier (DistilBERT + Tabular MLP)

**Real-time, privacy-preserving multimodal classifier (`BENIGN` vs `MALICIOUS`) for DNS threat detection, fusing DistilBERT metadata embeddings and a 26-feature Tabular MLP into a single deployable TensorFlow / ONNX graph.**

[![CI](https://github.com/hcvlcnt/unified-model-v-web/actions/workflows/ci.yml/badge.svg)](./.github/workflows/ci.yml)
[![HuggingFace Model Hub](https://img.shields.io/badge/%F0%9F%A4%97%20Model%20Hub-cavalcant%2Funified--dns--classifier-FFD21E)](https://huggingface.co/cavalcant/unified-dns-classifier)
[![Python 3.11](https://img.shields.io/badge/Python-3.10%E2%80%933.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow 2.16](https://img.shields.io/badge/TensorFlow-2.16.1-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![HuggingFace Transformers](https://img.shields.io/badge/DistilBERT-Transformers-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/distilbert/distilbert-base-uncased)
[![FastAPI](https://img.shields.io/badge/FastAPI-Serving%20%2B%20SSE-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React + TypeScript](https://img.shields.io/badge/Frontend-React%20%2B%20TypeScript%20%2B%20Tailwind-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![Docker](https://img.shields.io/badge/Docker-Multi--Stage-2496ED?logo=docker&logoColor=white)](./Dockerfile)
[![License: MIT](https://img.shields.io/badge/License-MIT-neutral.svg)](./LICENSE)

🌐 **English** | [Português (BR)](./README.pt-BR.md)

<br />

<img src="docs/images/00-hero-banner.png" alt="Unified DNS Classifier — Multimodal Architecture & Holdout Metrics" width="100%" />

</div>

---

## ✨ Key Highlights

- **End-to-End Multimodal Fusion**: Combines the 768-d `[CLS]` contextual representation from **DistilBERT** (`distilbert/distilbert-base-uncased`) over generalized DNS metadata with a **3-layer Tabular MLP** over 26 lexical and infrastructure signals MinMax-scaled to `[0, 1]`.
- **Privacy & Zero Data Leakage by Design**: Raw `Domain` and `Ip` identifiers are strictly excluded from the Transformer input. When a raw domain is supplied at the edge or API boundary, lexical statistics (Shannon entropy, character ratios, max consecutive runs, subdomain depth, and TLD) are computed **exclusively in RAM** and the raw domain string is discarded prior to inference and persistence.
- **Interactive React + TypeScript Console**:
  - **Live Stream Monitor (SSE)**: Real-time Server-Sent Events (`/events/stream`) synced 1:1 with actual inference latency (zero artificial queueing).
  - **Neural Architecture Simulator**: Step-by-step forward-pass visualization (`WordPiece → DistilBERT → MLP → Fusion → Sigmoid`), live WordPiece token inspection, and normalized feature bars.
  - **Anonymized SQLite History & CSV Batch Scoring**: Persistent trace storage with instant one-click graph replay and CSV batch export.
- **Edge DNS Log Collector (`src.collector`)**: Tails **Zeek JSON**, **Pi-hole / dnsmasq**, and **JSONL** logs (`--follow`), deduplicates queries via an in-memory `TTLCache`, enriches records offline against **Top-1M** lists (Tranco/Alexa) and **MaxMind GeoLite2 (`.mmdb`)**, and auto-generates hosts-format blocklists (`0.0.0.0 ...`).
- **Production-Ready Serving**: Exports to **TensorFlow SavedModel** and **ONNX Runtime** (`--export-onnx`), packaged in a lean multi-stage `Dockerfile` (`train` and `serve` targets) with portable JSON-serialized preprocessing (zero `pickle` dependencies).

---

## 📊 Holdout Evaluation (`artifacts/v1`)

Evaluated on a stratified holdout set of **20,000 unseen samples** (`test_size=20000`, `seed=42`, zero identifier leakage across splits, and `TabularPreprocessor` fitted strictly on the training split):

| Metric | Score |
| :--- | :---: |
| **Accuracy** | **99.41%** (`0.99405`) |
| **Precision** | **99.82%** (`0.99818`) |
| **Recall** | **98.99%** (`0.98990`) |
| **F1-Score** | **99.40%** (`0.99403`) |
| **ROC-AUC** | **0.9998** (`0.99984`) |

<details>
<summary><strong>Confusion Matrix (20,000 holdout test samples)</strong></summary>

| Actual \ Predicted | `BENIGN` | `MALICIOUS` |
| :--- | :---: | :---: |
| **`BENIGN`** | **9,982** (TN) | 18 (FP) |
| **`MALICIOUS`** | 101 (FN) | **9,899** (TP) |

</details>

---

## 🖼️ Multimodal Console Gallery

### 1. Live Stream Monitor (Real-Time SSE + Telemetry Feed)
Continuous monitoring of incoming classifications from the edge collector, single-record API calls, or CSV batches, with live latency KPIs and 1:1 neural graph state synchronization.

![Live Stream Monitor](docs/images/01-live-monitor.png)

### 2. Architecture Simulator — Phishing / High-Entropy DGA (`MALICIOUS`)
Interactive inspection of the multimodal forward pass flagging a high-entropy malicious domain, exposing DistilBERT WordPiece tokens, all 26 MinMax-scaled numerical signals, and holdout evaluation metrics.

![Simulator MALICIOUS](docs/images/02-simulator-malicious.png)

### 3. Architecture Simulator — Corporate Domain (`BENIGN`)
Full propagation trace classifying a benign corporate domain (`google.com`), illustrating how infrastructure and email-authentication signals (`DomainInAlexaDB`, `MXDnsResponse`, `HasSPFInfo`, `HasDkimInfo`, `HasDmarcInfo`) steer the fusion head.

![Simulator BENIGN](docs/images/03-simulator-benign.png)

### 4. CSV Batch Scoring & Anonymized SQLite History

| CSV Batch Classification | Anonymized History with Graph Replay |
| :---: | :---: |
| ![CSV Batch](docs/images/04-csv-batch.png) | ![SQLite History](docs/images/05-history.png) |

---

## 🧠 Architecture & Anti-Data-Leakage Design

In the raw benchmark dataset (`data/raw/BenignAndMaliciousDataset.csv`), the `Domain` (`0`–`89,999`) and `Ip` columns are sequentially assigned integer IDs that carry strong spurious correlation with the target label (e.g., low-range IDs appear exclusively in the malicious split) and do not exist for unseen domains in production.

To guarantee genuine out-of-distribution generalization and user privacy:

1. **Textual Branch — DistilBERT (`src/model.py`)**:
   - Consumes only generalizable resolver/registration metadata formatted as:
     `record: <DNSRecordType> | country: <CountryCode> | reg_country: <RegisteredCountry> | org: <RegisteredOrg> | tld: <TLD>`
   - WordPiece tokenization (`max_length = 48`) → `DistilBERT` (`[CLS]` 768d) → `Dropout(0.2)` → `Dense(64, ReLU)`.
2. **Numerical Branch — Tabular MLP (`src/features.py` & `src/model.py`)**:
   - Consumes **26 numerical & boolean features** scaled to `[0, 1]` via `TabularPreprocessor` (persisted as `scaler.json`, avoiding `pickle`):
     - **Lexical (13)**: `SubdomainNumber`, `Entropy`, `EntropyOfSubDomains`, `StrangeCharacters`, `ConsoantRatio`, `NumericRatio`, `SpecialCharRatio`, `VowelRatio`, `ConsoantSequence`, `VowelSequence`, `NumericSequence`, `SpecialCharSequence`, `DomainLength`.
     - **Infrastructure & Reputation (13)**: `ASN`, `IpReputation`, `DomainReputation`, `MXDnsResponse`, `TXTDnsResponse`, `HasSPFInfo`, `HasDkimInfo`, `HasDmarcInfo`, `DomainInAlexaDB`, `CommonPorts`, `CreationDate`, `LastUpdateDate`, `HttpResponseCode`.
   - Dense projection stack: `26 → Dense(64, ReLU) → Dense(32, ReLU) → Dense(16, ReLU)`.
3. **Multimodal Fusion Head**:
   - `Concatenate([64d, 16d])` (`80d`) → `Dense(32, ReLU)` → `Dropout(0.2)` → `Dense(1, Sigmoid)`.

---

## 🚀 Quickstart

### Prerequisites

**Python 3.10 – 3.12** is recommended (TensorFlow `2.16.1` does not publish wheels for Python 3.13+), along with **Node.js 20+** if you wish to rebuild the frontend from source.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 1. Start the API + Web Console (Auto-Downloads Weights from Hugging Face Hub)

The repository ships with the pre-built React production bundle in `frontend/dist/`. If `artifacts/v1` is not present locally, `UnifiedPredictor` automatically downloads the trained model bundle from **[`cavalcant/unified-dns-classifier`](https://huggingface.co/cavalcant/unified-dns-classifier)** on first startup:

```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

Open **`http://localhost:8000`** in your browser to launch the Multimodal Console.

> **Pre-download or publish artifacts manually via CLI (optional):**
> ```bash
> # Download weights from Hugging Face Hub into artifacts/v1
> python -m src.hub download --repo-id cavalcant/unified-dns-classifier --artifacts-dir artifacts/v1
>
> # Upload newly trained artifacts + auto-generated Model Card to Hugging Face Hub
> python -m src.hub upload --repo-id cavalcant/unified-dns-classifier --artifacts-dir artifacts/v1
> ```

> **Frontend Development (optional):**
> ```bash
> cd frontend && npm install && npm run dev
> ```
> To rebuild the static assets served by FastAPI: `npm run build`.

> **ONNX Runtime Inference (optional):**
> ```bash
> MODEL_DIR=artifacts/v1 USE_ONNX=true uvicorn src.api:app --host 0.0.0.0 --port 8000
> ```

---

### 2. Train & Export Model Artifacts

Full fine-tuning with `distilbert/distilbert-base-uncased` (pass `--freeze-bert` for a quick CPU validation run):

```bash
python -m src.train --epochs 3 --batch-size 32 --output-dir artifacts/v1

# Optional: also export to ONNX (artifacts/v1/model.onnx)
python -m src.train --epochs 3 --batch-size 32 --output-dir artifacts/v1 --export-onnx
```

Exported artifacts under `artifacts/v1/`:
- `saved_model/` — TensorFlow SavedModel graph exposing `serving_default`
- `tokenizer/` — WordPiece vocabulary and tokenizer configuration
- `scaler.json` — Training-split `min/max` bounds for `TabularPreprocessor`
- `metadata.json` & `metrics.json` — Model schema metadata and holdout evaluation metrics

---

### 3. Run with Docker (Multi-Stage)

1. Train inside the Python 3.11 trainer stage (outputs to `artifacts/v1/`):

```bash
docker build --target train -t unified-dns-trainer .
docker run --rm \
  -v "$(pwd)/data:/app/data:ro" \
  -v "$(pwd)/artifacts:/app/artifacts" \
  unified-dns-trainer --epochs 3 --batch-size 32 --output-dir /app/artifacts/v1
```

2. Build and launch the production serving container (builds React UI, pulls model weights from Hugging Face Hub, and serves FastAPI):

```bash
docker build -t unified-dns-classifier:v1 .
docker run -p 8000:8000 unified-dns-classifier:v1
```

---

## 📡 Edge DNS Log Collector & Enricher (`src.collector`)

`src.collector` streams DNS logs in real time (`--follow` like `tail -F` or via `stdin`), deduplicates queries with `TTLCache`, extracts lexical features at the edge without transmitting raw domains, optionally enriches records offline against a local Top-1M list and **MaxMind GeoLite2 (`.mmdb`)** databases, streams live events to the dashboard, and appends high-confidence malicious domains to a hosts blocklist.

```bash
# Demo mode: emit simulated Zeek/dnsmasq queries to the live monitoring dashboard
python -m src.collector --demo --api-url http://localhost:8000

# Tail a real Pi-hole / dnsmasq log and maintain an automated hosts blocklist
python -m src.collector \
  --input /var/log/pihole/pihole.log \
  --format pihole \
  --follow \
  --top-domains-file top-1m.csv \
  --geoip-asn-db GeoLite2-ASN.mmdb \
  --geoip-country-db GeoLite2-Country.mmdb \
  --api-url http://localhost:8000 \
  --blocklist-out artifacts/blocked.hosts
```

---

## 🔌 API Reference (`src/api.py`)

| Method | Endpoint | Description |
| :---: | :--- | :--- |
| `GET` | `/` | Serves the Multimodal Console (React production build or static fallback) |
| `GET` | `/health` | Health status, active inference backend (`tensorflow`/`onnx`), and backbone |
| `GET` | `/metrics` | Returns holdout evaluation metrics from `metrics.json` |
| `POST` | `/predict` | Fast single-record inference (`class_id`, `label`, `probability`) |
| `POST` | `/predict/trace` | Single-record inference + WordPiece tokens, scaled vector, latency, SQLite log & SSE push |
| `POST` | `/predict/batch` | Batched JSON classification |
| `POST` | `/predict/batch/csv` | Batched CSV classification (up to 500 rows) with SQLite persistence & SSE push |
| `GET` | `/events/stream` | Server-Sent Events (SSE) stream for the real-time monitoring dashboard |
| `GET` | `/history` | Lists anonymized SQLite history with `label` and `search` filters |
| `GET` | `/history/{entry_id}` | Full trace lookup for interactive graph replay |
| `DELETE` | `/history` | Clears the SQLite classification history |

Example single-record request:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "domain": "login-verify-991.online",
    "DNSRecordType": "A",
    "CountryCode": "US",
    "RegisteredOrg": "SERVEPATH-BLK2",
    "ASN": 36351,
    "IpReputation": false,
    "DomainReputation": false
  }'
```

---

## 🧪 Automated Tests

Run the unit test suite covering preprocessing, anonymization, lexical extraction, DNS log parsing/enrichment, and SQLite persistence:

```bash
python -m unittest discover -s tests -v
```

---

## 📁 Project Structure

```text
unified-model-v-web/
├── .github/workflows/ci.yml   # Automated backend unit tests & frontend build CI
├── artifacts/v1/              # Exported model artifacts (SavedModel, tokenizer, scaler.json, metrics.json)
├── data/raw/                  # Raw benchmark dataset (BenignAndMaliciousDataset.csv)
├── docs/images/               # Architecture banner and Multimodal Console screenshots
├── frontend/                  # React + TypeScript + Vite + Tailwind CSS web console
│   ├── dist/                  # Pre-built production assets served directly by FastAPI
│   └── src/components/        # MonitorPanel, NetworkFlow, TraceInspector, HistoryPanel, BatchUploader
├── notebooks/                 # Archived exploratory research & baseline benchmark notebooks
├── src/
│   ├── config.py              # Feature schemas (26 numerical + 5 textual) and hyperparameters
│   ├── features.py            # TabularPreprocessor (JSON), format_text_row & extract_lexical_features
│   ├── data.py                # Leak-free stratified splitting and tf.data input pipelines
│   ├── model.py               # build_unified_model (DistilBERT + Tabular MLP + Fusion Head)
│   ├── train.py               # Training, evaluation, and SavedModel / ONNX export CLI
│   ├── hub.py                 # Hugging Face Hub upload/download CLI & Model Card generator
│   ├── predict.py             # UnifiedPredictor (auto-download, single, batch & trace inference)
│   ├── history.py             # HistoryStore (anonymized SQLite persistence)
│   ├── api.py                 # FastAPI REST endpoints + Server-Sent Events (SSE)
│   ├── enricher.py            # TTLCache, TopDomainsIndex, OfflineGeoIpEnricher & DnsEnricher
│   └── collector.py           # Real-time DNS log parser (Zeek / dnsmasq / Pi-hole / JSONL) + blocklist
├── tests/                     # Unit tests for feature pipeline, collector/enricher, and SQLite store
├── Dockerfile                 # Multi-stage Docker build (frontend-build + train + serve)
├── LICENSE                    # MIT License
├── requirements.txt           # Full training + serving dependencies
└── requirements-serve.txt     # Lean production serving dependencies
```

---

## 📄 License

Released under the [MIT License](./LICENSE).
