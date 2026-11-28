# Exploratory Research Notebooks

This directory archives the initial exploratory notebooks developed during the early research phase of the project:

- `experiments.ipynb` — Exploratory analysis of lexical and infrastructure DNS features, baseline model comparisons, and early multimodal fusion experiments.
- `kaggle-unified-model-and-individual-models.ipynb` — Benchmark notebook comparing standalone DistilBERT, standalone Tabular MLP, and fused multimodal architectures.

> **Production Pipeline (`src/`)**: All production data splitting, anti-leakage sanitization (omitting raw `Domain` and `Ip` dataset row IDs, fitting `TabularPreprocessor` strictly on the training split), model training, ONNX/SavedModel export, edge log collection, and real-time FastAPI serving live under [`../src/`](../src/).
