#!/usr/bin/env python3
"""
Baseline & longitudinal quantification of organizational network roles:
  - Connectors (cross-silo brokerage, betweenness, inverse Burt's constraint)
  - Mavens     (advice/authority target: in-strength, PageRank, local clustering)
  - Salesmen   (broadcast/persuasive reach: out-strength, harmonic & eigenvector centrality)

Note: You can swap or augment the composite formulas in `compute_role_scores()`
with your own previously published Connector/Maven/Salesman equations while
keeping all downstream ABM & metric interfaces unchanged.

Usage:
  python roles.py --graph data/processed/eu_core.graphml
  python roles.py --all-in data/processed
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import igraph as ig
import numpy as np
import pandas as pd


def _zscore(arr: np.ndarray) -> np.ndarray:
    """Safe z-score returning zeros for constant arrays."""
    arr = np.asarray(arr, dtype=np.float64)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    std = float(np.std(arr))
    if std < 1e-12:
        return np.zeros_like(arr)
    return (arr - float(np.mean(arr))) / std


def compute_burts_constraint(g: ig.Graph, weight_attr: str = "weight") -> np.ndarray:
    """
    Compute exact Burt (1992) dyadic network constraint for every vertex i:
        C_i = sum_{j in N(i)} (p_ij + sum_{q != i,j} p_iq * p_qj)^2
    evaluated on the symmetrized weighted communication matrix.
    Isolates receive constraint = 1.0 (zero brokerage opportunity).
    """
    n = g.vcount()
    if n == 0:
        return np.array([], dtype=np.float64)

    A = np.zeros((n, n), dtype=np.float64)
    has_w = weight_attr in g.es.attributes()
    for e in g.es:
        u, v = e.tuple
        if u == v:
            continue
        w = float(e[weight_attr]) if has_w else 1.0
        if w <= 0.0:
            continue
        A[u, v] += w
        A[v, u] += w

    row_sums = A.sum(axis=1)
    P = np.zeros_like(A)
    nonzero = row_sums > 0
    P[nonzero] = A[nonzero] / row_sums[nonzero, None]

    # Indirect path matrix P^2; zero diagonal because q != i
    P2 = P @ P
    np.fill_diagonal(P2, 0.0)

    # Dyadic constraint only over existing ties (A > 0)
    tie_mask = A > 0
    dyadic = np.where(tie_mask, (P + P2) ** 2, 0.0)
    constraint = dyadic.sum(axis=1)

    # Isolates have no brokerage leverage -> set to max constraint (1.0)
    constraint[~nonzero] = 1.0
    return np.clip(constraint, 0.0, 2.0)


def compute_cross_dept_ratio(g: ig.Graph, dept_attr: str = "dept") -> np.ndarray:
    """Fraction of each node's incident ties that span across department boundaries."""
    n = g.vcount()
    if n == 0 or dept_attr not in g.vs.attributes():
        return np.zeros(n, dtype=np.float64)

    depts = np.asarray(g.vs[dept_attr], dtype=int)
    total_deg = np.zeros(n, dtype=np.float64)
    cross_deg = np.zeros(n, dtype=np.float64)

    for e in g.es:
        u, v = e.tuple
        if u == v:
            continue
        total_deg[u] += 1.0
        total_deg[v] += 1.0
        if depts[u] != depts[v]:
            cross_deg[u] += 1.0
            cross_deg[v] += 1.0

    ratio = np.zeros(n, dtype=np.float64)
    mask = total_deg > 0
    ratio[mask] = cross_deg[mask] / total_deg[mask]
    return ratio


def compute_role_scores(
    g: ig.Graph,
    weight_attr: str = "weight",
    dept_attr: str = "dept",
    top_quantile: float = 0.90,
) -> pd.DataFrame:
    """
    Compute node-level Connector, Maven, and Salesman continuous scores and
    top-decile role classifications on a directed weighted organizational graph.
    """
    n = g.vcount()
    has_w = weight_attr in g.es.attributes() and g.ecount() > 0
    weights = (
        np.clip(np.asarray(g.es[weight_attr], dtype=np.float64), 1e-6, None)
        if has_w
        else np.ones(g.ecount(), dtype=np.float64)
    )
    # Shortest-path distance is inverse tie strength (stronger ties = closer)
    distances = (1.0 / weights).tolist() if g.ecount() > 0 else None

    # --- Connector components ---
    betweenness = np.asarray(
        g.betweenness(directed=True, weights=distances) if g.ecount() > 0 else np.zeros(n),
        dtype=np.float64,
    )
    # Normalize betweenness by (n-1)(n-2)
    denom = max((n - 1) * (n - 2), 1)
    betweenness_norm = betweenness / denom
    burt_constraint = compute_burts_constraint(g, weight_attr=weight_attr)
    cross_ratio = compute_cross_dept_ratio(g, dept_attr=dept_attr)

    connector_score = (
        _zscore(betweenness_norm)
        + _zscore(1.0 - burt_constraint)
        + _zscore(cross_ratio)
    ) / 3.0

    # --- Maven components ---
    in_strength = np.asarray(
        g.strength(mode="in", weights=weights.tolist() if has_w else None),
        dtype=np.float64,
    )
    pagerank = np.asarray(
        g.pagerank(directed=True, weights=weights.tolist() if has_w else None)
        if g.ecount() > 0
        else np.zeros(n),
        dtype=np.float64,
    )
    g_und = g.as_undirected(mode="collapse")
    local_clust = np.nan_to_num(
        np.asarray(g_und.transitivity_local_undirected(mode="zero"), dtype=np.float64),
        nan=0.0,
    )

    maven_score = (
        _zscore(in_strength)
        + _zscore(pagerank)
        + _zscore(local_clust)
    ) / 3.0

    # --- Salesman components ---
    out_strength = np.asarray(
        g.strength(mode="out", weights=weights.tolist() if has_w else None),
        dtype=np.float64,
    )
    harmonic = np.asarray(
        g.harmonic_centrality(mode="out", weights=distances)
        if g.ecount() > 0
        else np.zeros(n),
        dtype=np.float64,
    )
    try:
        eigen = np.asarray(
            g_und.eigenvector_centrality(directed=False, scale=True)
            if g_und.ecount() > 0
            else np.zeros(n),
            dtype=np.float64,
        )
    except ig.InternalError:
        eigen = np.zeros(n, dtype=np.float64)

    salesman_score = (
        _zscore(out_strength)
        + _zscore(harmonic)
        + _zscore(eigen)
    ) / 3.0

    # Role flags (top quantile)
    c_cut = float(np.quantile(connector_score, top_quantile)) if n > 0 else 0.0
    m_cut = float(np.quantile(maven_score, top_quantile)) if n > 0 else 0.0
    s_cut = float(np.quantile(salesman_score, top_quantile)) if n > 0 else 0.0

    orig_ids = g.vs["orig_id"] if "orig_id" in g.vs.attributes() else [str(i) for i in range(n)]
    depts = g.vs[dept_attr] if dept_attr in g.vs.attributes() else [-1] * n

    df = pd.DataFrame(
        {
            "node_idx": np.arange(n, dtype=int),
            "orig_id": orig_ids,
            "dept": np.asarray(depts, dtype=int),
            "betweenness": betweenness_norm,
            "burt_constraint": burt_constraint,
            "cross_dept_ratio": cross_ratio,
            "in_strength": in_strength,
            "out_strength": out_strength,
            "pagerank": pagerank,
            "local_clustering": local_clust,
            "harmonic_centrality": harmonic,
            "eigenvector_centrality": eigen,
            "connector_score": connector_score,
            "maven_score": maven_score,
            "salesman_score": salesman_score,
            "is_connector": (connector_score >= c_cut).astype(int),
            "is_maven": (maven_score >= m_cut).astype(int),
            "is_salesman": (salesman_score >= s_cut).astype(int),
        }
    )
    return df


def save_table(df: pd.DataFrame, out_path: Path) -> Path:
    """Save DataFrame as Parquet (with automatic CSV fallback if pyarrow is absent)."""
    if out_path.suffix == ".parquet":
        try:
            df.to_parquet(out_path, index=False)
            return out_path
        except ImportError:
            csv_path = out_path.with_suffix(".csv")
            df.to_csv(csv_path, index=False)
            return csv_path
    df.to_csv(out_path, index=False)
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Quantify Connectors, Mavens, and Salesmen.")
    parser.add_argument("--graph", type=Path, default=None, help="Single .graphml file")
    parser.add_argument("--all-in", type=Path, default=None, help="Process all .graphml in dir")
    parser.add_argument("--top-quantile", type=float, default=0.90)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    targets: list[Path] = []
    if args.graph is not None:
        targets.append(args.graph)
    if args.all_in is not None:
        targets.extend(sorted(args.all_in.glob("*.graphml")))
    if not targets:
        default_dir = Path("data/processed")
        targets.extend(sorted(default_dir.glob("*.graphml")))

    if not targets:
        raise FileNotFoundError("No .graphml files found. Run ingest.py first.")

    for path in targets:
        g = ig.Graph.Read_GraphML(str(path))
        # GraphML stores integer attributes as floats sometimes; normalize dept to int
        if "dept" in g.vs.attributes():
            g.vs["dept"] = [int(float(d)) for d in g.vs["dept"]]
        df = compute_role_scores(g, top_quantile=args.top_quantile)
        out_file = save_table(df, path.with_name(f"{path.stem}_roles.parquet"))
        print(
            f"[{path.stem}] nodes={len(df)} | Connectors={df['is_connector'].sum()} "
            f"| Mavens={df['is_maven'].sum()} | Salesmen={df['is_salesman'].sum()} "
            f"-> {out_file}"
        )


if __name__ == "__main__":
    main()
