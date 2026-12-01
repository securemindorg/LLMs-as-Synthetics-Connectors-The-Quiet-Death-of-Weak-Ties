# The Quiet Death of Weak Ties

**Enterprise Large Language Models, Synthetic Brokerage, and Organization Design**

This repository contains the complete replication package, agent-based simulation engine (`SyntheticConnectorABM`), network ingestion pipeline, and figure-generation scripts for the manuscript *The Quiet Death of Weak Ties: Enterprise Large Language Models, Synthetic Brokerage, and Organization Design*.

---

## Overview

Enterprise large language models (LLMs) augmented with retrieval-augmented generation (RAG) are widely deployed to accelerate internal knowledge access and bridge organizational silos. However, organizational network theory highlights a structural risk, the **Synthetic Connector Paradox**: when employees substitute zero-social-cost AI queries for high-friction cross-departmental human queries, the LLM acts as a *synthetic connector* that starves the infrequent interpersonal interactions keeping cross-silo weak ties alive.

Using `SyntheticConnectorABM` over a 104-workweek (two-year) horizon across two empirical corporate email networks and three controlled Stochastic Block Models (6,670 total simulation runs), this repository quantifies:

1. **Speed–Cohesion Trade-offs:** Standard enterprise LLM rollouts boost explicit knowledge velocity while eroding 11–32 percentage points of cross-silo weak-tie survival and increasing relative network modularity.
2. **Informal Role Destabilization:** High LLM adoption degrades the rank stability of human Connectors, most severely in flat, cross-functional architectures (Spearman `rho` dropping to `0.465` in `sbm_flat`).
3. **Socio-Technical Design Interventions:** Embedding **AI-to-Human Referral** (`referral`) or **Peer Verification** (`verify`) directly into AI workflows restores or exceeds pre-AI cross-silo tie survival and Connector stability across all five network topologies while preserving most explicit velocity gains.
4. **Robustness & Phased Rollouts:** Sensitivity checks across linear vs. exponential tie decay, phased adoption order (`periphery_first` vs. `random` vs. `connectors_first`), exogenous background tie formation (`rewire_eps`), and explicit-to-tacit query mix (`q_exp`).

---

## Key Results Summary (`alpha = 0.00` vs. `alpha = 0.75`)

Values report mean (SD) at Week 104 across simulation seeds (`table1_summary.csv`):

| Network | Condition (`alpha`, mode) | Runs | Explicit Velocity | Cross-Silo Survival | Modularity Shift (`Delta Q`) | Tacit Reach | Connector Stability (`rho`) |
| :--- | :--- | ---: | :---: | :---: | :---: | :---: | :---: |
| `eu_core` | `0.00` standard (Control) | 40 | 0.526 (0.008) | 0.539 (0.002) | +0.092 (0.001) | 0.956 (0.052) | 0.886 (0.004) |
| `eu_core` | `0.75` standard (LLM) | 80 | 0.749 (0.030) | 0.429 (0.008) | +0.167 (0.008) | 0.932 (0.058) | 0.834 (0.010) |
| `eu_core` | `0.75` referral | 20 | 0.694 (0.014) | 0.614 (0.003) | +0.065 (0.002) | 0.965 (0.040) | 0.887 (0.006) |
| `eu_core` | `0.75` verify | 20 | 0.697 (0.011) | 0.624 (0.003) | +0.058 (0.002) | 0.964 (0.035) | 0.888 (0.004) |
| `enron_core` | `0.00` standard (Control) | 40 | 0.799 (0.007) | 0.520 (0.002) | -0.091 (0.001) | 1.000 (0.000) | 0.910 (0.003) |
| `enron_core` | `0.75` standard (LLM) | 80 | 0.845 (0.025) | 0.415 (0.014) | -0.048 (0.005) | 1.000 (0.000) | 0.836 (0.015) |
| `enron_core` | `0.75` referral | 20 | 0.806 (0.009) | 0.574 (0.002) | -0.128 (0.001) | 1.000 (0.000) | 0.913 (0.008) |
| `enron_core` | `0.75` verify | 20 | 0.804 (0.011) | 0.581 (0.002) | -0.133 (0.001) | 1.000 (0.000) | 0.912 (0.005) |
| `sbm_siloed` | `0.00` standard (Control) | 40 | 0.667 (0.012) | 0.983 (0.005) | -0.138 (0.001) | 1.000 (0.000) | 0.807 (0.007) |
| `sbm_siloed` | `0.75` standard (LLM) | 80 | 0.786 (0.028) | 0.689 (0.051) | -0.061 (0.012) | 1.000 (0.000) | 0.591 (0.047) |
| `sbm_siloed` | `0.75` referral | 20 | 0.743 (0.016) | 0.995 (0.002) | -0.156 (0.001) | 1.000 (0.000) | 0.798 (0.008) |
| `sbm_siloed` | `0.75` verify | 20 | 0.745 (0.012) | 0.996 (0.002) | -0.158 (0.001) | 1.000 (0.000) | 0.799 (0.008) |
| `sbm_corporate` | `0.00` standard (Control) | 40 | 0.708 (0.013) | 0.918 (0.006) | -0.185 (0.001) | 1.000 (0.000) | 0.765 (0.009) |
| `sbm_corporate` | `0.75` standard (LLM) | 80 | 0.809 (0.023) | 0.600 (0.041) | -0.072 (0.013) | 1.000 (0.000) | 0.486 (0.041) |
| `sbm_corporate` | `0.75` referral | 20 | 0.761 (0.013) | 0.969 (0.004) | -0.201 (0.002) | 1.000 (0.000) | 0.764 (0.012) |
| `sbm_corporate` | `0.75` verify | 20 | 0.763 (0.016) | 0.972 (0.003) | -0.206 (0.001) | 1.000 (0.000) | 0.767 (0.012) |
| `sbm_flat` | `0.00` standard (Control) | 40 | 0.802 (0.016) | 0.771 (0.004) | -0.060 (0.001) | 1.000 (0.000) | 0.686 (0.014) |
| `sbm_flat` | `0.75` standard (LLM) | 80 | 0.843 (0.027) | 0.521 (0.021) | +0.068 (0.009) | 1.000 (0.000) | 0.465 (0.036) |
| `sbm_flat` | `0.75` referral | 20 | 0.814 (0.012) | 0.858 (0.005) | -0.062 (0.002) | 1.000 (0.000) | 0.693 (0.017) |
| `sbm_flat` | `0.75` verify | 20 | 0.815 (0.018) | 0.869 (0.003) | -0.069 (0.001) | 1.000 (0.000) | 0.711 (0.017) |

---

## Network Topologies

All graphs are initialized with a matched tie-weight distribution (mean initial weight `0.2095`) to isolate topological structure from starting tie strength:

| Graph | Type / Source | Nodes (`N`) | Directed Ties (`E`) | Units / Depts | Cross-Silo Edges | Baseline Modularity (`Q_0`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `eu_core` | Empirical (SNAP `email-Eu-core`) | 986 | 24,929 | 42 | 65.3% | 0.4173 |
| `enron_core` | Empirical (SNAP `email-Enron` k-core) | 1,469 | 99,592 | 5 (Leiden) | 36.6% | 0.5476 |
| `sbm_siloed` | Synthetic SBM (`p_out/p_in = 0.02`) | 500 | 5,175 | 10 | 16.0% | 0.8272 |
| `sbm_corporate` | Synthetic SBM (`p_out/p_in = 0.05`) | 500 | 6,467 | 10 | 30.7% | 0.7541 |
| `sbm_flat` | Synthetic SBM (`p_out/p_in = 0.15`) | 500 | 10,504 | 10 | 57.7% | 0.5132 |

Empirical datasets are publicly available from the [Stanford Network Analysis Project (SNAP)](https://snap.stanford.edu/data/) and fetched automatically by `download_data.py`.

---

## Installation

Python 3.10+ is recommended. Install core dependencies in a virtual environment:

```bash
git clone https://github.com/securemindorg/-LLMs-as-Synthetics-Connectors---The-Quiet-Death-of-Weak-Ties.git
cd -LLMs-as-Synthetics-Connectors---The-Quiet-Death-of-Weak-Ties

python3 -m venv .venv
source .venv/bin/activate
pip install numpy pandas scipy networkx igraph leidenalg joblib matplotlib seaborn tqdm
```

---

## Reproducing the Study

### 1. Download and Build Network Topologies

```bash
python download_data.py
python ingest.py
```

This downloads the SNAP datasets, extracts the largest weakly connected component of `eu_core` and the internal k-core of `enron_core`, generates the three synthetic SBMs (`sbm_siloed`, `sbm_corporate`, `sbm_flat`), and calibrates baseline tie weights.

### 2. Run a Fast Smoke Test (`quick` preset)

Verify the full pipeline end-to-end (50 runs across `eu_core` and `sbm_corporate`, ~11 minutes on 4 workers):

```bash
python sweep.py --preset quick --workers 4
```

### 3. Run the Full Experimental Sweeps

The manuscript analyzes **6,670 simulation runs** across three presets (20 random seeds per condition):

- **`main` preset** (37 conditions × 20 seeds = 740 runs/graph across all 5 graphs): Sweeps LLM adoption rate (`alpha`), RAG explicit coverage (`gamma`), and adoption order.
- **`interventions` preset** (13 conditions × 20 seeds = 260 runs/graph across all 5 graphs): Compares `standard`, `referral`, and `verify` modes across `alpha in {0.00, 0.25, 0.50, 0.75, 1.00}`.
- **`robustness` preset** (27 conditions × 20 seeds = 540 runs/graph across `eu_core`, `sbm_corporate`, and `enron_core`): Tests linear vs. exponential decay, heterogeneous adoption order (`periphery_first`, `random`, `connectors_first`), background rewiring (`rewire_eps in {0.00, 0.02, 0.05}`), and explicit query share (`q_exp in {0.50, 0.70, 0.85}`).

```bash
# Main parameter sweeps across all 5 topologies
python sweep.py --preset main --workers 4

# Socio-technical intervention sweeps across all 5 topologies
python sweep.py --preset interventions --workers 4

# Robustness sweeps (eu_core, sbm_corporate, enron_core)
python sweep.py --preset robustness --workers 4
```

> **Runtime note:** On 4 CPU workers, `sbm_*` sweeps complete in 0.5–1.5 hours each, `eu_core` sweeps in 2–3 hours, and `enron_core` (`N = 1,469`, `E = 99,592`) takes ~3–8 hours per preset. Adjust `--workers` to match your available CPU cores.

### 4. Generate Figures and Summary Tables

```bash
python figures.py
```

Outputs include:
- `fig1_network_erosion.png` — Visual network erosion of cross-silo bridges (`sbm_corporate`, Week 0 vs. Week 104 Control vs. LLM Rollout)
- `fig2_speed_cohesion_paradox.png` — Speed–Cohesion Paradox, Tacit Diffusion Phase Space, and Modularity Shift across topologies
- `fig3_role_vulnerability.png` — Informal role stability (Connectors, Mavens, Salesmen) and structural displacement at `alpha = 0.75`
- `fig4_intervention_frontier.png` — Speed–Cohesion Pareto Frontier and longitudinal weak-tie survival under `standard`, `referral`, and `verify`
- `fig5_robustness_checks.png` — Robustness across decay form, adoption order, background rewiring, and query mix
- `table1_summary.csv` — Aggregated summary table across all five graphs

---

## Core Model Parameters (`SyntheticConnectorABM`)

| Parameter | Symbol | Default | Description |
| :--- | :---: | :---: | :--- |
| Simulation horizon | `T` | `104` | Discrete weekly time steps (2 years) |
| Queries per agent-week | `queries_per_step` | `2` | Weekly knowledge queries generated per active agent |
| Explicit query share | `q_exp` | `0.70` | Probability a query is explicit (vs. tacit `0.30`); varied `{0.50, 0.70, 0.85}` |
| Cross-silo query share | `p_cross` | `0.35` | Probability a query requires expertise outside home department |
| Softmax inverse temperature | `lambda` | `4.0` | Channel selection sensitivity |
| Social-cost weight | `beta` | `1.0` | Weight on interpersonal friction in channel utility |
| Channel social costs | `c_llm`, `c_human_base`, `c_human_weak` | `0.02`, `0.12`, `0.58` | Friction for LLM, strong intra-unit ties, and cross-silo weak ties |
| RAG explicit coverage | `gamma` | `0.70` | LLM resolution quality on explicit queries; swept `[0.30, 0.90]` |
| LLM tacit fidelity | `phi` | `0.20` | LLM resolution quality on tacit queries |
| Learning rate | `rl_lr` | `0.15` | Agent utility update rate across interactions |
| Tie reinforcement | `eta` | `0.16` | Multiplicative tie strengthening upon human interaction |
| Weekly tie decay | `delta` | `0.012` | Exponential weekly decay of unused ties |
| Pruning threshold | `w_min` | `0.05` | Tie weight below which an edge is severed |

---

## Citation

If you use this code or simulation data in your research, please cite:

```bibtex
@article{white2026quiet,
  author  = {White, Joshua},
  title   = {The Quiet Death of Weak Ties: Enterprise Large Language Models, Synthetic Brokerage, and Organization Design},
  url     = {https://github.com/securemindorg/-LLMs-as-Synthetics-Connectors---The-Quiet-Death-of-Weak-Ties}
}
```

---

## Author & License

- **Author:** Joshua White
- **Data Sources:** Empirical email graphs (`email-Eu-core`, `email-Enron`) are redistributed by [SNAP](https://snap.stanford.edu/data/) under their original academic terms.

