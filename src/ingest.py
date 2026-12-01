#!/usr/bin/env python3
"""
Ingest raw SNAP datasets and generate synthetic SBM benchmark graphs
for the "LLMs as Synthetic Connectors" study (Proposal 02).

Outputs saved to `data/processed/` (default):
  - eu_core.graphml          (SNAP email-Eu-core LWCC + 42 ground-truth depts + calibrated weights)
  - enron_core.graphml       (SNAP email-Enron k-core internal corporate subgraph + Leiden depts)
  - sbm_siloed.graphml       (Synthetic 500-node, 10-dept SBM, p_out/p_in = 0.02)
  - sbm_corporate.graphml    (Synthetic 500-node, 10-dept SBM, p_out/p_in = 0.05)
  - sbm_flat.graphml         (Synthetic 500-node, 10-dept SBM, p_out/p_in = 0.15)
  - graph_summary.csv        (Baseline structural diagnostics across all graphs)

Usage:
  python ingest.py --raw-dir data/raw --out-dir data/processed --seed 42
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import igraph as ig
import numpy as np
import pandas as pd


def load_temporal_weight_distribution(raw_dir: Path) -> Optional[np.ndarray]:
    """
    Extract empirical log-normalized tie weights from email-Eu-core-temporal.txt
    so static graphs can be calibrated to a realistic corporate email weight distribution.
    """
    temporal_path = raw_dir / "email-Eu-core-temporal.txt"
    if not temporal_path.exists():
        return None

    counts: Counter[Tuple[int, int]] = Counter()
    with temporal_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            u, v = int(parts[0]), int(parts[1])
            if u != v:
                counts[(u, v)] += 1

    if not counts:
        return None

    raw_counts = np.fromiter(counts.values(), dtype=np.float64)
    log_w = np.log1p(raw_counts)
    norm_w = log_w / log_w.max()
    # Floor slightly above typical prune threshold so initial ties are active
    return np.clip(norm_w, 0.08, 1.0)


def assign_structural_weights(
    g: ig.Graph,
    empirical_weights: Optional[np.ndarray],
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Assign realistic initial tie strengths in (0.08, 1.0].
    Edges embedded in more common neighbors (stronger triadic closure) receive
    higher quantiles of the empirical weight distribution (Granovetter, 1973).
    """
    m = g.ecount()
    if m == 0:
        return np.array([], dtype=np.float64)

    # Undirected neighborhood sets for fast Jaccard/triadic overlap scoring
    g_und = g.as_undirected(mode="collapse")
    adj = [set(g_und.neighbors(v)) for v in range(g.vcount())]

    overlap = np.empty(m, dtype=np.float64)
    for idx, e in enumerate(g.es):
        u, v = e.tuple
        nu, nv = adj[u], adj[v]
        union_sz = len(nu | nv)
        jacc = (len(nu & nv) / union_sz) if union_sz > 0 else 0.0
        # Add small noise to break ties smoothly
        overlap[idx] = jacc + rng.uniform(0.0, 0.05)

    # Quantile-match overlap scores onto empirical temporal weights (or Beta fallback)
    if empirical_weights is not None and len(empirical_weights) >= 10:
        sorted_emp = np.sort(empirical_weights)
        ranks = np.argsort(np.argsort(overlap))
        q_idx = np.clip(
            (ranks / max(m - 1, 1) * (len(sorted_emp) - 1)).astype(int),
            0,
            len(sorted_emp) - 1,
        )
        weights = sorted_emp[q_idx]
    else:
        sorted_beta = np.sort(np.clip(rng.beta(1.6, 3.2, size=m), 0.08, 1.0))
        ranks = np.argsort(np.argsort(overlap))
        weights = sorted_beta[ranks]

    return weights.astype(np.float64)


def finalize_graph(
    g: ig.Graph,
    empirical_weights: Optional[np.ndarray],
    rng: np.random.Generator,
) -> ig.Graph:
    """Extract LWCC, remove self-loops/multi-edges, attach weights and cross-silo flags."""
    g = g.simplify(multiple=True, loops=True)
    comps = g.connected_components(mode="weak")
    g = comps.giant().copy()

    weights = assign_structural_weights(g, empirical_weights, rng)
    g.es["weight"] = weights.tolist()

    depts = g.vs["dept"]
    cross_flags = [1 if depts[e.source] != depts[e.target] else 0 for e in g.es]
    g.es["is_cross_silo"] = cross_flags
    return g


def build_eu_core(
    raw_dir: Path,
    empirical_weights: Optional[np.ndarray],
    rng: np.random.Generator,
) -> ig.Graph:
    """Load SNAP email-Eu-core directed graph with 42 ground-truth departments."""
    edges_path = raw_dir / "email-Eu-core.txt"
    labels_path = raw_dir / "email-Eu-core-department-labels.txt"
    if not edges_path.exists() or not labels_path.exists():
        raise FileNotFoundError(
            f"Missing email-Eu-core files in {raw_dir}. Run download_data.py first."
        )

    dept_map: Dict[int, int] = {}
    with labels_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            node_id, dept_id = map(int, line.split()[:2])
            dept_map[node_id] = dept_id

    raw_edges: List[Tuple[int, int]] = []
    nodes_set = set(dept_map.keys())
    with edges_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            u, v = map(int, line.split()[:2])
            if u != v:
                raw_edges.append((u, v))
                nodes_set.add(u)
                nodes_set.add(v)

    sorted_nodes = sorted(nodes_set)
    id_to_idx = {nid: idx for idx, nid in enumerate(sorted_nodes)}

    g = ig.Graph(n=len(sorted_nodes), directed=True)
    g.vs["orig_id"] = [str(nid) for nid in sorted_nodes]
    g.vs["dept"] = [int(dept_map.get(nid, -1)) for nid in sorted_nodes]
    g.add_edges([(id_to_idx[u], id_to_idx[v]) for u, v in raw_edges])

    return finalize_graph(g, empirical_weights, rng)


def build_enron_core(
    raw_dir: Path,
    empirical_weights: Optional[np.ndarray],
    rng: np.random.Generator,
    min_kcore: int = 12,
    max_nodes: int = 1500,
) -> ig.Graph:
    """
    Load SNAP email-Enron graph, extract its dense internal k-core to remove external
    sinks/sources, convert to directed edges, and assign Leiden proxy departments.
    """
    enron_path = raw_dir / "email-Enron.txt"
    if not enron_path.exists():
        raise FileNotFoundError(
            f"Missing {enron_path}. Run download_data.py first."
        )

    edges: List[Tuple[int, int]] = []
    node_ids: set[int] = set()
    with enron_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            u, v = map(int, line.split()[:2])
            if u != v:
                edges.append((u, v))
                node_ids.add(u)
                node_ids.add(v)

    sorted_nodes = sorted(node_ids)
    id_to_idx = {nid: idx for idx, nid in enumerate(sorted_nodes)}

    g_und = ig.Graph(n=len(sorted_nodes), directed=False)
    g_und.vs["orig_id"] = [str(nid) for nid in sorted_nodes]
    g_und.add_edges([(id_to_idx[u], id_to_idx[v]) for u, v in edges])
    g_und = g_und.simplify(multiple=True, loops=True)

    # Progressively filter via k-core to isolate internal corporate core
    coreness = np.asarray(g_und.coreness())
    k = min_kcore
    keep = np.where(coreness >= k)[0]
    while len(keep) > max_nodes and k < int(coreness.max()):
        k += 1
        keep = np.where(coreness >= k)[0]

    g_sub = g_und.subgraph(keep.tolist())
    g_sub = g_sub.connected_components().giant().copy()

    # Detect proxy departments via Louvain/Leiden community detection
    communities = g_sub.community_multilevel()
    g_sub.vs["dept"] = [int(c) for c in communities.membership]

    # Convert undirected corporate graph to bidirectional directed graph for uniform ABM handling
    g_dir = ig.Graph(n=g_sub.vcount(), directed=True)
    g_dir.vs["orig_id"] = g_sub.vs["orig_id"]
    g_dir.vs["dept"] = g_sub.vs["dept"]
    dir_edges = []
    for e in g_sub.es:
        u, v = e.tuple
        dir_edges.append((u, v))
        dir_edges.append((v, u))
    g_dir.add_edges(dir_edges)

    return finalize_graph(g_dir, empirical_weights, rng)


def generate_sbm_org(
    n_depts: int,
    dept_size: int,
    p_in: float,
    p_out_ratio: float,
    empirical_weights: Optional[np.ndarray],
    rng: np.random.Generator,
) -> ig.Graph:
    """
    Generate a directed Stochastic Block Model (SBM) organization with K departments.
    `p_out_ratio` = p_out / p_in controls cross-silo connectivity.
    """
    n_total = n_depts * dept_size
    p_out = p_in * p_out_ratio
    depts = np.repeat(np.arange(n_depts, dtype=int), dept_size)

    edges: List[Tuple[int, int]] = []
    for u in range(n_total):
        probs = np.where(depts == depts[u], p_in, p_out)
        probs[u] = 0.0
        draws = rng.random(n_total) < probs
        targets = np.nonzero(draws)[0]
        for v in targets:
            edges.append((u, int(v)))

    g = ig.Graph(n=n_total, directed=True)
    g.vs["orig_id"] = [str(i) for i in range(n_total)]
    g.vs["dept"] = depts.tolist()
    g.add_edges(edges)

    return finalize_graph(g, empirical_weights, rng)


def summarize_graph(name: str, g: ig.Graph) -> Dict[str, object]:
    """Compute key baseline diagnostics for the ingested graph."""
    depts = g.vs["dept"]
    weights = np.asarray(g.es["weight"], dtype=np.float64)
    cross_share = float(np.mean(g.es["is_cross_silo"])) if g.ecount() > 0 else 0.0
    g_und = g.as_undirected(mode="collapse", combine_edges={"weight": "mean"})
    modularity = g_und.modularity(depts, weights=g_und.es["weight"])
    return {
        "graph": name,
        "nodes": g.vcount(),
        "directed_edges": g.ecount(),
        "departments": len(set(depts)),
        "mean_out_degree": round(g.ecount() / max(g.vcount(), 1), 2),
        "cross_silo_edge_share": round(cross_share, 4),
        "mean_weight": round(float(weights.mean()), 4),
        "dept_modularity_Q": round(float(modularity), 4),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest SNAP datasets & generate SBM benchmarks.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--enron-kcore", type=int, default=12)
    parser.add_argument("--enron-max-nodes", type=int, default=1500)
    parser.add_argument("--sbm-depts", type=int, default=10)
    parser.add_argument("--sbm-dept-size", type=int, default=50)
    parser.add_argument("--sbm-pin", type=float, default=0.18)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    emp_weights = load_temporal_weight_distribution(args.raw_dir)
    if emp_weights is not None:
        print(f"Loaded {len(emp_weights):,} temporal edge weights for calibration.")
    else:
        print("Temporal file not found; falling back to Beta(1.6, 3.2) weight calibration.")

    graphs: Dict[str, ig.Graph] = {}

    # 1. SNAP email-Eu-core
    if (args.raw_dir / "email-Eu-core.txt").exists():
        graphs["eu_core"] = build_eu_core(args.raw_dir, emp_weights, rng)
    else:
        print("Skipping eu_core (raw file not found).")

    # 2. SNAP email-Enron core
    if (args.raw_dir / "email-Enron.txt").exists():
        graphs["enron_core"] = build_enron_core(
            args.raw_dir,
            emp_weights,
            rng,
            min_kcore=args.enron_kcore,
            max_nodes=args.enron_max_nodes,
        )
    else:
        print("Skipping enron_core (raw file not found).")

    # 3. Synthetic SBM organizations (siloed, corporate, flat)
    for label, ratio in [("sbm_siloed", 0.02), ("sbm_corporate", 0.05), ("sbm_flat", 0.15)]:
        graphs[label] = generate_sbm_org(
            n_depts=args.sbm_depts,
            dept_size=args.sbm_dept_size,
            p_in=args.sbm_pin,
            p_out_ratio=ratio,
            empirical_weights=emp_weights,
            rng=rng,
        )

    summaries = []
    for name, g in graphs.items():
        out_path = args.out_dir / f"{name}.graphml"
        g.write_graphml(str(out_path))
        row = summarize_graph(name, g)
        summaries.append(row)
        print(f"Saved {out_path} | {row}")

    summary_df = pd.DataFrame(summaries)
    summary_path = args.out_dir / "graph_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"\nWrote baseline graph summary -> {summary_path}")


if __name__ == "__main__":
    main()
