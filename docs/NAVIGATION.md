# Repository Navigation

**Sparse Fin-JEPA** uses a lightweight manifest-backed navigation tool (`repo_manifest.yaml` + `scripts/repo_context.py`) to map every source directory to its owning specifications, tests, and verification commands. Its execution engine and Python package retain the name **ExecSim** (`execsim`).

---

## Start Here

- **[Documentation Guide](README.md)** — Curated reader index separating research, implementation, and operations.
- **[Experiment Results & Provenance](EXPERIMENT_RESULTS.md)** — Completed `sparse-jepa-v2` results, frozen SHA-256 digests, and limitations.
- **[Paper Design](PAPER_DESIGN.md)** · **[Mathematical Model](MATHEMATICAL_MODEL.md)** · **[Data Leakage Contract](DATA_LEAKAGE_CONTRACT.md)**
- **[Specifications](SPECIFICATIONS.md)** · **[ML Design](ML_DESIGN.md)** · **[Evaluation Implementation](EVALUATION_IMPLEMENTATION.md)**
- **[ADRs Index](ADRs/README.md)** · **[Implementation Standard](standards/implementation.md)** · **[Project Context](PROJECT_CONTEXT.md)**
- **[V2 Formation Quality Report](../V2_FORMATION_QUALITY_REPORT.md)** · **[Paper Implementation Report](PAPER_IMPLEMENTATION_REPORT.md)** · **[Runtime Authorization](PAPER_RUNTIME_AUTHORIZATION.md)**
- **[Research References](RESEARCH_REFERENCES.md)** · **[Implementation Log](IMPLEMENTATION_LOG.md)** · **[Manifest](../repo_manifest.yaml)**

---

## Deterministic Context Selector

Query owning areas, specs, and targeted test commands for any path:

```bash
python scripts/repo_context.py --list
python scripts/repo_context.py --area simulation --json
python scripts/repo_context.py --path src/execsim/simulator/core.py --json
python scripts/repo_context.py --check
```

---

## Top-Level Map

| Path | Role |
| :--- | :--- |
| [`src/execsim/data/`](../src/execsim/data) | Canonical minute bars, loading, cleaning, validation, and deterministic scenarios |
| [`src/execsim/data/paper/`](../src/execsim/data/paper) | V1 evidence, v2 daily formation, resolution-specific quality, SIP acquisition, and corporate actions |
| [`src/execsim/policies/`](../src/execsim/policies) & [`strategies/`](../src/execsim/strategies) | Deployable static and adaptive execution policies (TWAP, VWAP, POV, Almgren-Chriss, Optimal, MPC) |
| [`src/execsim/forecasting/`](../src/execsim/forecasting) | Point-in-time deterministic forecast providers |
| [`src/execsim/optimization/`](../src/execsim/optimization) | Constrained convex QP (OSQP), analytical reference, and integer projection |
| [`src/execsim/costs/`](../src/execsim/costs) | Side-aware realized spread and temporary-impact accounting |
| [`src/execsim/simulator/`](../src/execsim/simulator) | Parent-order planning, fill orchestration, and TCA results |
| [`src/execsim/experiments/`](../src/execsim/experiments) & [`reporting/`](../src/execsim/reporting) | Config-driven grids, paired statistics, figures, and Markdown reports |
| [`src/execsim/ml/`](../src/execsim/ml) | Point-in-time datasets, walk-forward splits, adapters, and local artifacts |
| [`src/execsim/ml/sequences/`](../src/execsim/ml/sequences) | Corpus-wide fold stores, 15-minute session tensors, and train-only normalization |
| [`src/execsim/ml/representations/`](../src/execsim/ml/representations) | Matched dense and rectified-sparse JEPA, frozen probes, embeddings, and safe checkpoints |
| [`src/execsim/ml/paper/`](../src/execsim/ml/paper) | Unified config, parameter freeze, historical orchestration, matched TCA, and reports |
| [`configs/paper/`](../configs/paper) | Frozen v1 evidence (`sparse_jepa/`) and active v2 protocol (`sparse_jepa_v2/`) |
| [`scripts/`](../scripts) | Repository contract checks, benchmarks, profiling, and RunPod/recovery tools |
