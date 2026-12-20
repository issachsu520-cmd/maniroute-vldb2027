# ManiRoute (VLDB 2027 / PVLDB Vol. 20 Artifact)

**ManiRoute: Deep Product-Manifold Neural-Index Co-Design for Spatio-Temporal and Multi-Attribute Filtered Vector Search**

Authors: **Cong Xu** (Qingdao Huanghai University), **Xinwei Gao** (China University of Petroleum (East China)), and **Jinglan Hu** (China University of Petroleum (East China))

![ManiRoute Overview](assets/graphical_abstract.png)

## Overview

ManiRoute compiles GPU-trained product-manifold geometric representations into a zero-PyTorch Numba-LLVM/SIMD runtime for compound **Spatio-Temporal and Taxonomy-Filtered Approximate Nearest Neighbor Search (ST-FANN)** across arbitrary selectivities ($\sigma \in [10^{-4}, 0.5]$) and out-of-distribution (OOD) correlation shifts:

1. **Product-Manifold Cross-Modal Encoder** (`src/maniroute/encoders.py`): fuses multi-scale spherical-harmonic spatio-temporal encodings ($\mathbb{S}^{48}$), Poincaré-ball hyperbolic hierarchy cones ($\mathbb{B}_c^{32}$), and 3-block Pre-Norm SwiGLU Transformer fusion ($\mathbb{R}^{64}$).
2. **2-Level Disjoint Optimal-Transport Partitioner (DOT-HP)** (`src/maniroute/partitioner.py`): combines an equal-mass spatial KD-tree with modality-block-centered Log-Sinkhorn OT (cell $\mathrm{CV} = 0.100\text{--}0.409$) and exact 24B MBR + multi-word `uint64` L1/L2/L3 bitmasks.
3. **Conditional OPQ + Rank-$R$ FiLM PC-RVQ** (`src/maniroute/quantizer.py`): selects $Q_{\mathrm{rot}} \in \{I_D, Q_{\mathrm{OPQ}}\}$ by held-out validation MSE and factorizes cell-conditioned affine FiLM scales across $64$\,KB L2-resident shared subspace tables ($\le 6.0\times 10^{-8}$ error).
4. **NSB-GNN & Split-Conformal Runtime Engine** (`src/maniroute/bridge_graph.py`, `src/maniroute/engine.py`): builds dual-source percolation bridge graphs (`EdgeUtilityGAT`), calibrates an 8-rung effort ladder via finite-sample split-conformal coverage (`Theorem 4.3`), and dispatches across Path-0 (exact pruned SIMD), Path-1 (lazy LUT), and Path-2 (2-hop NSB CSR) with dynamic streaming updates ($28\text{K}\text{--}30\text{K}$ inserts/s).

## Repository Structure

```text
├── config.py                     # Portable path & environment configuration
├── requirements.txt              # Python dependencies
├── src/maniroute/
│   ├── encoders.py               # Product-manifold encoder (Spherical + Poincaré + SwiGLU)
│   ├── partitioner.py            # 2-level DOT-HP KD-tree + block-centered Log-Sinkhorn OT
│   ├── quantizer.py              # Conditional OPQ + Rank-R FiLM PC-RVQ
│   ├── bridge_graph.py           # Dual-source candidate generation + EdgeUtilityGAT (NSB-GNN)
│   ├── engine.py                 # Zero-PyTorch Numba-LLVM SIMD engine, CQR router, streaming
│   ├── workloads.py              # ST-FANN workload generator & tie-aware recall evaluator
│   └── baselines.py              # 11 unified ST-FANN baselines (FAISS, HNSW, ACORN, SeRF, iRange, UNG)
├── scripts/
│   ├── 01_prepare_datasets.py    # Public dataset download & schema preparation
│   ├── 02_extract_embeddings.py  # Embedding extraction
│   ├── 03_train_and_eval_main.py # E1-E2 main Pareto & selectivity cliff experiments
│   ├── 04_run_deep_studies.py    # E3-E7 predicates, rate-distortion, CQR, 10M scaling, sensitivity
│   ├── 05_run_reviewer_experiments.py # E8a-E8d storage tiers, stress ablations, 3-seed Wilcoxon, profiling
│   ├── 06_generate_figures_tables.py  # Table LaTeX export from verified JSON logs
│   ├── 07_generate_nature_figures.py  # Publication vector figures (Fig. 1-6)
│   └── 08_generate_graphical_abstract.py # Graphical abstract export
├── tests/
│   └── test_maniroute.py         # Unit test: algebraic identity + 50K sanity benchmark
├── colab/
│   ├── ManiRoute_Colab_A100_Full.ipynb    # A100 multi-seed training & native C++20 verification
│   └── ManiRoute_Scaling_10M_A100.ipynb   # A100 YFCC-10M (100K -> 10M) scaling notebook
└── results/
    ├── dataset_stats.json        # Corpus NMI & structural statistics
    ├── e1_main_pareto.json       # E1: 8-dataset QPS@0.95, recall, RAM, build times
    ├── e2_selectivity.json       # E2: Selectivity spectrum sigma in [1e-4, 0.5]
    ├── e3_predicates.json        # E3: 7 predicate families including OOD shift
    ├── e4_quantization.json      # E4: Rate-distortion MSE & ADC/RR@100
    ├── e5_ablations_conformal.json # E5: Ablations & Split-Conformal empirical coverage
    ├── e6_scaling_dynamic.json   # E6: YFCC-10M scaling & dynamic streaming waves
    ├── e7_sensitivity.json       # E7: Hyperparameter sensitivity (K, M, m_bridge)
    └── e8_reviewer_revision.json # E8a-E8d: Storage tiers, stress ablations, 3-seed stats, stage timings
```

## Quick Verification (Unit Test & Algebraic Identity)

```bash
pip install -r requirements.txt
python tests/test_maniroute.py
```

Running `test_neural_modules_and_algebraic_identity()` inside `tests/test_maniroute.py` verifies:
- Finite spherical / hyperbolic projections (`||z_hyp|| < 1.0`),
- 2-level DOT-HP cell load balance (`CV < 0.6`), and
- Exact Rank-$R$ FiLM Query-Folding algebraic identity (`max_err < 1e-4`, typically $\le 6.0\times 10^{-8}$).

## Reproducing Benchmarks & Datasets

- **Public Benchmarks** (`Overture-2026-1M` S3 `2026-12-16.0`, `GeoNames-2026-1M`, `YFCC-Filtered-1M`, `YFCC-10M`, `SIFT1M-GeoCorr`): automated download and preprocessing scripts are in `scripts/01_prepare_datasets.py`, with end-to-end A100 execution in `colab/ManiRoute_Colab_A100_Full.ipynb` and `colab/ManiRoute_Scaling_10M_A100.ipynb`.
- **Licensed / Institutional Benchmarks** (`ChinaJobs-2026-1M`, `ChinaPatents-2025-1M`, `ChinaCMAB-2025-1M`): due to commercial/licensing redistribution terms on raw Chinese postings, patent filings, and 30-province CMAB building records, raw source files are omitted; schema specifications, preprocessing pipelines in `scripts/01_prepare_datasets.py`, environment-variable hooks in `config.py` (`MANIROUTE_LOCAL_DATA_DIR`), and exact recorded metrics in `results/` are provided alongside the 5 public corpora.

## Running Experimental Suite

```bash
export PYTHONPATH=src:.
python scripts/01_prepare_datasets.py --public-only
python scripts/03_train_and_eval_main.py
python scripts/04_run_deep_studies.py
python scripts/05_run_reviewer_experiments.py
```
