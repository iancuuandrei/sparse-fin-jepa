# Sparse Fin-JEPA Documentation Guide

Start with the frozen experiment record to see what the study tested and found, then follow the scientific or engineering references matched to your question.

---

## Project vs. Engine Naming

- **Sparse Fin-JEPA** is the research project and repository.
- **ExecSim** (`execsim`) is the underlying offline execution-research engine. The Python package, CLI (`python -m execsim.cli`), source directory (`src/execsim`), and environment variables (`EXECSIM_*`) intentionally keep the `execsim` name.
- Accepted ADRs and frozen specifications retain their original wording and checksums rather than being renamed retroactively.

---

## Understand the Research

| Document | What You'll Find |
| :--- | :--- |
| **[Experiment Results & Provenance](EXPERIMENT_RESULTS.md)** | Completed `sparse-jepa-v2` confirmatory results (5 Holm-adjusted contrasts), frozen SHA-256 receipts, and interpretation limits. |
| **[Paper Design](PAPER_DESIGN.md)** | Research questions (RQ1/RQ2/TCA), dense vs. sparse rectified-Gaussian models, expanding folds, and predeclared statistical inference. |
| **[Data Leakage Contract](DATA_LEAKAGE_CONTRACT.md)** | Three-clock point-in-time boundary (`training_cutoff`, `market_information_as_of`, `feature_history_end`) and corporate-action availability rules. |
| **[Mathematical Model](MATHEMATICAL_MODEL.md)** | Execution objectives, convex QP formulation, spread/impact cost equations, units, and sign conventions. |
| **[Implementation Report](PAPER_IMPLEMENTATION_REPORT.md)** | Software acceptance gates, dated development snapshots, and empirical limitations. |
| **[Research References](RESEARCH_REFERENCES.md)** | Academic papers and market-data provider references. |

## Understand the Implementation

| Document | What You'll Find |
| :--- | :--- |
| **[Repository Navigation](NAVIGATION.md)** | Component ownership table and `scripts/repo_context.py` context-selector commands. |
| **[Specifications](SPECIFICATIONS.md)** | Normative executable contracts for simulation, optimization, costs, and ML components. |
| **[ML Design](ML_DESIGN.md)** | Point-in-time dataset schemas, walk-forward splits, training plans, and artifact layout. |
| **[Evaluation Implementation](EVALUATION_IMPLEMENTATION.md)** | Artifact validation, stage boundaries, recovery inheritance, and final freeze verification. |
| **[Architecture Decision Records](ADRs/README.md)** | 38 durable engineering and scientific decisions with rationale and rejected alternatives. |
| **[Implementation Standard](standards/implementation.md)** | Code style, testing, and documentation conventions. |

## Operate a Separately Authorized Run

- **[Runtime Authorization](PAPER_RUNTIME_AUTHORIZATION.md)** — Explicit permission gates for network acquisition, historical fitting, and full evaluation.
- **[RunPod Execution](RUNPOD_EXECUTION.md)** — Portable fold-level training and qualification on RunPod GPUs.
- **[Repository README](../README.md)** — Installation, offline simulations, and safe `--dry-run` planning commands.

> **Note:** The frozen historical result bundle is external to Git. Documentation edits never alter producing commits, grant execution authorization, or substitute for checksum verification.
