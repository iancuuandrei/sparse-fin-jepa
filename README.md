<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme-header-dark.svg">
  <img src="docs/assets/readme-header-light.svg" width="460" height="108" alt="Sparse Fin-JEPA">
</picture>

**Do Sparse JEPAs Simplify Intraday Market Dynamics?**

*Matched dense vs. sparse rectified-Gaussian JEPA representations evaluated through frozen probes, causal LightGBM volume forecasts, and deterministic MPC/TCA replay.*

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch 2.13](https://img.shields.io/badge/PyTorch-2.13-EE4C2C?logo=pytorch&logoColor=white)](pyproject.toml)
[![LightGBM 4.7](https://img.shields.io/badge/LightGBM-4.7-2ea44f)](pyproject.toml)
[![CI](https://github.com/iancuuandrei/sparse-fin-jepa/actions/workflows/ci.yml/badge.svg)](https://github.com/iancuuandrei/sparse-fin-jepa/actions/workflows/ci.yml)
[![Study Status: Frozen](https://img.shields.io/badge/sparse--jepa--v2-Frozen%20Sep%202026-0969da)](docs/EXPERIMENT_RESULTS.md)

<p>
  <a href="#confirmatory-results"><strong>Confirmatory Results</strong></a> &nbsp;&middot;&nbsp;
  <a href="#research-architecture"><strong>Architecture</strong></a> &nbsp;&middot;&nbsp;
  <a href="#quickstart"><strong>Quickstart</strong></a> &nbsp;&middot;&nbsp;
  <a href="docs/EXPERIMENT_RESULTS.md"><strong>Experiment Record</strong></a> &nbsp;&middot;&nbsp;
  <a href="docs/MATHEMATICAL_MODEL.md"><strong>Math Model</strong></a> &nbsp;&middot;&nbsp;
  <a href="docs/README.md"><strong>Documentation</strong></a>
</p>

</div>

---

## Overview

Does forcing a Joint-Embedding Predictive Architecture (JEPA) into a **sparse rectified-Gaussian** bottleneck make intraday equity market dynamics easier to predict — or does sparsity hurt latent accessibility compared to a matched **dense Gaussian** representation?

**Sparse Fin-JEPA** tests that question end-to-end across a strict point-in-time research chain: **18 primary JEPA models** (dense vs. sparse across 3 expanding folds and 3 seeds), **18 frozen embedding exports**, **24 causal LightGBM volume forecasters**, and **250 paired test dates** replayed through a deterministic convex-QP / MPC execution simulator (**ExecSim**, packaged as `execsim`).

The `sparse-jepa-v2` historical experiment completed and froze on **14 September 2026** (`FINAL-RESULTS-FROZEN`). **The headline finding is honest and mixed, not a claim of sparse-JEPA superiority:** sparse representations produce *worse* affine latent-accessibility and remaining-volume errors, alongside a *small improvement* in conditional volume-curve shape error.

> **Research boundary:** This repository is offline execution-research software evaluated on exogenous historical minute bars under assumed spread and impact costs — not a live trading system, broker, order router, or profitability claim.

---

## Research Architecture

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg">
    <img src="docs/assets/architecture-light.svg" alt="Sparse Fin-JEPA research pipeline from point-in-time corpus through dense vs sparse JEPA, probes, LightGBM, and deterministic ExecSim TCA replay" width="100%">
  </picture>
</p>

Every learned model operates strictly behind a **forecast-only boundary**: representations and LightGBM models produce causal `VolumeForecast` inputs, while allocation decisions and fill costs stay inside the deterministic **ExecSim** engine ([`docs/MATHEMATICAL_MODEL.md`](docs/MATHEMATICAL_MODEL.md), [`docs/DATA_LEAKAGE_CONTRACT.md`](docs/DATA_LEAKAGE_CONTRACT.md)).

---

## Confirmatory Results

All five predeclared endpoints were tested over **250 paired dates** using fold-stratified 5-day block bootstraps (10,000 replicates) with Holm family-wise adjustment. Differences are **`sparse − baseline`** on error metrics, so **negative is better for sparse** and **positive is worse**:

| Predeclared Endpoint | Baseline | Mean Difference | 95% Bootstrap CI | Holm-Adjusted *p* | Sparse Direction |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Affine normalized latent error** *(RQ1)* | Dense JEPA | `+0.10236` | `[+0.09459, +0.10936]` | `0.0005` | **Worse** |
| **Log remaining-volume MAE** *(RQ2)* | Dense JEPA | `+0.00071` | `[+0.00025, +0.00117]` | `0.0054` | **Worse** |
| **Conditional-curve error** *(RQ2)* | Dense JEPA | `−0.000032` | `[−0.000048, −0.000015]` | `0.0012` | **Better** |
| **Log remaining-volume MAE** *(RQ2)* | Raw features | `+0.00071` | `[+0.00028, +0.00110]` | `0.0008` | **Worse** |
| **Conditional-curve error** *(RQ2)* | Raw features | `−0.000025` | `[−0.000043, −0.000003]` | `0.0132` | **Better** |

### Locked Walk-Forward Folds

Universe formation (2021) qualified 497 of 505 S&P 500 candidates and froze the top 100 by median daily dollar volume with zero survivor replacement ([`V2_FORMATION_QUALITY_REPORT.md`](V2_FORMATION_QUALITY_REPORT.md)):

| Fold | Train Window | Validation Window | Test Window |
| :--- | :--- | :--- | :--- |
| **`fold-1`** | `2022-01-03` → `2023-12-29` | `2024-01-02` → `2024-03-28` | `2024-04-01` → `2024-06-28` |
| **`fold-2`** | `2022-01-03` → `2024-06-28` | `2024-07-01` → `2024-09-30` | `2024-10-01` → `2024-12-31` |
| **`fold-3`** | `2022-01-03` → `2024-12-31` | `2025-01-02` → `2025-06-30` | `2025-07-01` → `2025-12-31` |

<details>
<summary>Frozen provenance digests &amp; artifact access boundary</summary>

- **Protocol:** `sparse-jepa-v2` (terminal state `FINAL-RESULTS-FROZEN`, completed `2026-09-14T16:58:30Z`)
- **Report/freeze source commit:** `8d83f845a689cf09e04928e41a2c96c2c9926075`
- **Final result freeze SHA-256:** `d8ab5f088e12b746fdc7490e6a5e98a347fc7682d6237d384e6da3339edf5e21`
- **Scientific config SHA-256:** `e0a926869b8882ff3a3f031bda046786ccaf9194ad9a6f1e4a5b7c9846609ed1`
- **Git vs. external artifacts:** Git holds the full code, specs, configs, and 613 tests — not the licensed Alpaca SIP corpus, trained weights, or generated payload bundle. See [`docs/EXPERIMENT_RESULTS.md`](docs/EXPERIMENT_RESULTS.md#artifact-access-and-verification) for full stage receipts and verification rules.

</details>

---

## Quickstart

The Python package and CLI retain the technical name **`execsim`** (the underlying execution-research engine). All offline simulations, dataset checks, and `--dry-run` plans work on a fresh checkout without downloading market data or fitting historical models.

### 1. Install & Verify

```bash
python -m venv .venv
source .venv/bin/activate                  # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

# Verify smoke run, lint, type safety, manifest integrity, and test suite
python -m execsim.cli smoke
ruff check src tests scripts
mypy src
python scripts/repo_context.py --check
pytest -q
```

### 2. Run Offline Execution Simulations & Experiment Grids

Supported deployable policies: `twap`, `vwap`, `pov`, `almgren-chriss`, `optimal`, and `mpc`.

```bash
# Run a single parent-order execution simulation
python -m execsim.cli simulate \
  --strategy optimal --symbol AAPL --trade-date 2026-03-23 \
  --quantity 5000 --start-time 10:00 --end-time 11:00 --json

# Run a reproducible experiment grid (writes Parquet, CSV stats, figures & report under reports/runs/)
python -m execsim.cli experiment run --config configs/experiment.yaml

# Build and validate a point-in-time ML dataset without fitting historical data
python -m execsim.cli ml build-dataset --mode static --bucket-minutes 5 --output-root data/ml
python -m execsim.cli ml validate-dataset --manifest data/ml/<DATASET_ID>/manifest.json
```

### 3. Inspect the Frozen `sparse-jepa-v2` Protocol (Dry-Run Safe)

```bash
# Optional paper dependencies (PyTorch, LightGBM, safetensors)
pip install -e ".[paper]"

# Expand the locked 18-JEPA / 24-LightGBM plan without network downloads or training
python -m execsim.cli ml paper plan --dry-run
```

Network acquisition, historical model fitting, and full evaluation remain disabled by default and require explicit runtime authorization ([`docs/PAPER_RUNTIME_AUTHORIZATION.md`](docs/PAPER_RUNTIME_AUTHORIZATION.md)).

---

## Documentation

Start with the frozen experiment record, then dive into whichever layer you need:

- **[Experiment Results & Provenance](docs/EXPERIMENT_RESULTS.md)** — Completed `sparse-jepa-v2` confirmatory table, SHA-256 stage receipts, and interpretation limits.
- **[Paper Design](docs/PAPER_DESIGN.md)** — Research questions (RQ1/RQ2/TCA), dense vs. sparse models, folds, and predeclared statistical protocol.
- **[Mathematical Model](docs/MATHEMATICAL_MODEL.md)** — Convex QP objective, spread/impact cost equations, units, constraints, and sign conventions.
- **[Data Leakage Contract](docs/DATA_LEAKAGE_CONTRACT.md)** — Three-clock point-in-time rules (`training_cutoff`, `market_information_as_of`, `feature_history_end`).
- **[Documentation Guide](docs/README.md)** & **[Repository Navigation](docs/NAVIGATION.md)** — Curated reader hub, component ownership, and manifest selector (`scripts/repo_context.py`).
- **[Specifications](docs/SPECIFICATIONS.md)**, **[ML Design](docs/ML_DESIGN.md)**, **[Evaluation Implementation](docs/EVALUATION_IMPLEMENTATION.md)**, & **[ADRs](docs/ADRs/README.md)** — Executable contracts and 38 architecture decision records.

---

## Repository Structure

```text
sparse-fin-jepa/
├── configs/                 # Experiment configs & frozen sparse_jepa / sparse_jepa_v2 protocols
├── docs/                    # Experiment record, math model, leakage contract, specs & 38 ADRs
├── scripts/                 # Context selector, benchmarks, profiling & recovery supervisors
├── src/execsim/
│   ├── data/                # Canonical minute bars, cleaning, validation & paper SIP/formation ETL
│   ├── forecasting/         # Causal point-in-time volume forecast providers
│   ├── optimization/        # Convex QP (OSQP), analytical reference & integer rounding
│   ├── policies/ strategies/# TWAP, VWAP, POV, Almgren-Chriss, Optimal & adaptive MPC
│   ├── costs/ simulator/    # Spread/impact cost models, fill orchestration & TCA accounting
│   ├── experiments/ reporting/ # Config-driven grids, paired bootstrap stats, figures & reports
│   └── ml/                  # Sequences, dense/sparse JEPA, frozen probes, LightGBM & paper pipeline
└── tests/                   # 613 unit, causality, contract, optimization & pipeline tests
```
