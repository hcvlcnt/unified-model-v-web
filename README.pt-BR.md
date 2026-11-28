<div align="center">

# 🛡️ Unified DNS Classifier (DistilBERT + Tabular MLP)

**Classificador binário multimodal (`BENIGN` vs `MALICIOUS`) para detecção de domínios maliciosos em tempo real, unindo embeddings de metadados DNS (DistilBERT) e atributos léxicos/infraestruturais (MLP) em um único grafo exportável.**

[![CI](https://github.com/hcvlcnt/unified-model-v-web/actions/workflows/ci.yml/badge.svg)](./.github/workflows/ci.yml)
[![HuggingFace Model Hub](https://img.shields.io/badge/%F0%9F%A4%97%20Model%20Hub-cavalcant%2Funified--dns--classifier-FFD21E)](https://huggingface.co/cavalcant/unified-dns-classifier)
[![Python 3.11](https://img.shields.io/badge/Python-3.10%E2%80%933.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow 2.16](https://img.shields.io/badge/TensorFlow-2.16.1-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![HuggingFace Transformers](https://img.shields.io/badge/DistilBERT-Transformers-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/distilbert/distilbert-base-uncased)
[![FastAPI](https://img.shields.io/badge/FastAPI-Serving%20%2B%20SSE-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React + TypeScript](https://img.shields.io/badge/Frontend-React%20%2B%20TypeScript%20%2B%20Tailwind-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![Docker](https://img.shields.io/badge/Docker-Multi--Stage-2496ED?logo=docker&logoColor=white)](./Dockerfile)
[![License: MIT](https://img.shields.io/badge/License-MIT-neutral.svg)](./LICENSE)

🌐 [English](./README.md) | **Português (BR)**

<br />

<img src="docs/images/00-hero-banner.png" alt="Unified DNS Classifier — Arquitetura Multimodal e Métricas" width="100%" />

</div>

---

## ✨ Destaques do Projeto

- **Arquitetura Multimodal Ponta a Ponta**: combina o vetor `[CLS]` do **DistilBERT** (`distilbert/distilbert-base-uncased`) sobre metadados textuais de DNS com uma **MLP tabular de 3 camadas** sobre 26 features numéricas e booleanas normalizadas em `[0, 1]`.
- **Privacidade & Zero Data Leakage por Design**: `Domain` e `Ip` são omitidos do texto enviado ao Transformer. Quando um domínio bruto é informado na borda ou na API, suas métricas léxicas (entropia de Shannon, sequências, razões de caracteres, subdomínios e TLD) são extraídas **apenas em RAM** e o domínio é descartado antes da inferência e persistência.
- **Console Multimodal em React + TypeScript**:
  - **Monitoramento em Tempo Real (SSE)**: stream Server-Sent Events (`/events/stream`) sincronizado 1:1 com a latência real da inferência.
  - **Simulador Interativo da Rede**: visualização passo a passo da propagação neural (WordPiece → DistilBERT → MLP → Fusão → Sigmoid), inspeção de tokens e barras de features normalizadas.
  - **Histórico Anonimizado (SQLite)** e **Classificação em Lote via CSV** com exportação e replay instantâneo no grafo da rede.
- **Coletor & Enriquecedor de Rede (`src.collector`)**: parser de logs **Zeek JSON**, **Pi-hole / dnsmasq** e **JSONL** com cache TTL em memória, consulta offline a listas **Top-1M** (Tranco/Alexa) e **GeoLite2 (`.mmdb`)**, além de geração automática de *blocklist* no formato hosts (`0.0.0.0 ...`).
- **Pronto para Produção**: exportação para **TensorFlow SavedModel** e **ONNX Runtime** (`--export-onnx`), além de `Dockerfile` multi-stage (`train` e `serve`).

---

## 📊 Resultados de Avaliação (`artifacts/v1`)

Avaliação realizada no conjunto de teste estratificado com **20.000 amostras** inéditas (`test_size=20000`, `seed=42`, sem vazamento entre splits e com `TabularPreprocessor` ajustado exclusivamente no treino):

| Métrica | Resultado |
| :--- | :---: |
| **Accuracy** | **99.41%** (`0.99405`) |
| **Precision** | **99.82%** (`0.99818`) |
| **Recall** | **98.99%** (`0.98990`) |
| **F1-Score** | **99.40%** (`0.99403`) |
| **ROC-AUC** | **0.9998** (`0.99984`) |

<details>
<summary><strong>Matriz de Confusão (20.000 amostras de teste)</strong></summary>

| Real \ Predito | `BENIGN` | `MALICIOUS` |
| :--- | :---: | :---: |
| **`BENIGN`** | **9.982** (VN) | 18 (FP) |
| **`MALICIOUS`** | 101 (FN) | **9.899** (VP) |

</details>

---

## 🖼️ Galeria da Interface (Console Multimodal)

### 1. Monitoramento em Tempo Real (SSE + Feed ao Vivo)
Acompanhamento contínuo de classificações vindas do coletor, API unitária ou lotes CSV, com métricas de latência e estado sincronizado da rede neural.

![Monitoramento em Tempo Real](docs/images/01-live-monitor.png)

### 2. Simulador da Arquitetura — Detecção de Phishing / DGA (`MALICIOUS`)
Inspeção interativa do fluxo multimodal classificando um domínio malicioso de alta entropia, exibindo os tokens WordPiece do DistilBERT, as 26 features normalizadas e a matriz de avaliação real.

![Simulador MALICIOUS](docs/images/02-simulator-malicious.png)

### 3. Simulador da Arquitetura — Domínio Corporativo (`BENIGN`)
Propagação completa no grafo com veredito benigno (`google.com`), destacando o peso dos sinais de reputação/DNS (`DomainInAlexaDB`, `MXDnsResponse`, `HasSPFInfo`, `HasDkimInfo`, `HasDmarcInfo`).

![Simulador BENIGN](docs/images/03-simulator-benign.png)

### 4. Classificação em Lote via CSV & Histórico Anonimizado (SQLite)

| Classificação em Lote via CSV | Histórico Anonimizado com Replay |
| :---: | :---: |
| ![Lote CSV](docs/images/04-csv-batch.png) | ![Histórico SQLite](docs/images/05-history.png) |

---

## 🧠 Arquitetura & Privacidade (Anti-Data-Leakage)

No dataset bruto (`data/raw/BenignAndMaliciousDataset.csv`), as colunas `Domain` (`0` a `89.999`) e `Ip` são IDs numéricos anonimizados que carregam correlação espúria com o rótulo (por exemplo, IDs `< 4500` ocorrem apenas na classe maliciosa) e não existem para domínios inéditos em produção.

Para garantir generalização real e anonimato:

1. **Ramo Textual — DistilBERT (`src/model.py`)**:
   - Recebe apenas metadados generalizáveis formatados como:
     `record: <DNSRecordType> | country: <CountryCode> | reg_country: <RegisteredCountry> | org: <RegisteredOrg> | tld: <TLD>`
   - Tokenização WordPiece com `max_length = 48` → `DistilBERT` (`[CLS]` 768d) → `Dropout(0.2)` → `Dense(64, ReLU)`.
2. **Ramo Numérico — MLP Tabular (`src/features.py` & `src/model.py`)**:
   - Recebe **26 atributos** escalonados para `[0, 1]` via `TabularPreprocessor` (serializado em `scaler.json`, sem `pickle`):
     - **Léxicos (13)**: `SubdomainNumber`, `Entropy`, `EntropyOfSubDomains`, `StrangeCharacters`, `ConsoantRatio`, `NumericRatio`, `SpecialCharRatio`, `VowelRatio`, `ConsoantSequence`, `VowelSequence`, `NumericSequence`, `SpecialCharSequence`, `DomainLength`.
     - **Infraestrutura & Reputação (13)**: `ASN`, `IpReputation`, `DomainReputation`, `MXDnsResponse`, `TXTDnsResponse`, `HasSPFInfo`, `HasDkimInfo`, `HasDmarcInfo`, `DomainInAlexaDB`, `CommonPorts`, `CreationDate`, `LastUpdateDate`, `HttpResponseCode`.
   - Arquitetura densa: `26 → Dense(64, ReLU) → Dense(32, ReLU) → Dense(16, ReLU)`.
3. **Cabeça de Fusão Multimodal**:
   - `Concatenate([64d, 16d])` (`80d`) → `Dense(32, ReLU)` → `Dropout(0.2)` → `Dense(1, Sigmoid)`.

---

## 🚀 Como Executar

### Pré-requisitos

Recomenda-se **Python 3.10 – 3.12** (o TensorFlow `2.16.1` não possui wheels para Python 3.13+) e **Node.js 20+** caso deseje reconstruir o frontend.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 1. Subir a API + Console Web (Auto-Download via Hugging Face Hub)

O repositório já inclui o build de produção do frontend em `frontend/dist/`. Caso `artifacts/v1` não exista localmente, o `UnifiedPredictor` baixa automaticamente os pesos treinados de **[`cavalcant/unified-dns-classifier`](https://huggingface.co/cavalcant/unified-dns-classifier)** na primeira inicialização:

```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

Acesse **`http://localhost:8000`** no navegador para abrir o Console Multimodal.

---

## 🧪 Testes Automatizados

```bash
python -m unittest discover -s tests -v
```

---

## 📄 Licença

Distribuído sob a [Licença MIT](./LICENSE).
