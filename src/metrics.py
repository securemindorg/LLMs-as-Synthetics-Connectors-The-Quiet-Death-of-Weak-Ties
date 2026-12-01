#!/usr/bin/env python3
"""
Network topology, tacit cultural diffusion probe, and role-displacement metrics
for the "LLMs as Synthetic Connectors" study (Proposal 02).

Separates System-Level outcomes (Explicit Velocity) from Human-Subgraph-Only
outcomes (Weak-Tie Survival, Human Modularity Q, Disconnected Silos, Tacit
Cascade Reach, and Connector/Maven/Salesman Centrality Displacement).
"""

from __future__ import annotations

from typing import Dict, List

import igraph as ig
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

try:
    from .roles import compute_role_scores
except ImportError:
    from roles import compute_role_scores


def build_active_human_graph(
    n_nodes: int,
    src: np.ndarray,
    dst: np.ndarray,
    weights: np.ndarray,
    depts: np.ndarray,
    prune_threshold: float,
) -> ig.Graph:
    """Construct the active human-only directed subgraph G_human(t)."""
    active = weights >= prune_threshold
    active_edges = list(zip(src[active].tolist(), dst[active].tolist()))
    active_weights = weights[active].tolist()

    g = ig.Graph(n=n_nodes, directed=True)
    g.vs["dept"] = depts.tolist()
    if active_edges:
        g.add_edges(active_edges)
        g.es["weight"] = active_weights
    return g


def compute_human_modularity(g_human: ig.Graph, depts: np.ndarray) -> float:
    """
    Compute weighted modularity Q of the human-only subgraph with respect to
    ground-truth organizational departments. Higher Q indicates greater siloing.
    """
    if g_human.ecount() == 0:
        return 1.0

    # Map arbitrary department IDs to contiguous 0..K-1 integers for igraph.modularity
    _, inv = np.unique(depts, return_inverse=True)
    g_und = g_human.as_undirected(mode="collapse", combine_edges={"weight": "mean"})
    if g_und.ecount() == 0:
        return 1.0
    return float(g_und.modularity(inv.tolist(), weights=g_und.es["weight"]))


def compute_cross_silo_survival(
    is_cross_silo: np.ndarray,
    init_active_mask: np.ndarray,
    weights: np.ndarray,
    prune_threshold: float,
) -> float:
    """Fraction of initially active cross-departmental human ties still >= prune_threshold."""
    denom_mask = (is_cross_silo == 1) & init_active_mask
    denom = int(denom_mask.sum())
    if denom == 0:
        return 0.0
    alive = int((denom_mask & (weights >= prune_threshold)).sum())
    return alive / denom


def compute_disconnected_depts(g_human: ig.Graph, depts: np.ndarray) -> int:
    """Count departments that have zero active human ties crossing to any other department."""
    unique_depts = set(int(d) for d in np.unique(depts))
    connected_depts: set[int] = set()
    for e in g_human.es:
        du = int(depts[e.source])
        dv = int(depts[e.target])
        if du != dv:
            connected_depts.add(du)
            connected_depts.add(dv)
    return len(unique_depts - connected_depts)


def run_tacit_cultural_probe(
    n_nodes: int,
    src: np.ndarray,
    dst: np.ndarray,
    weights: np.ndarray,
    depts: np.ndarray,
    prune_threshold: float,
    rng: np.random.Generator,
    n_trials: int = 8,
    max_hops: int = 8,
    strength_exponent: float = 1.5,
) -> float:
    """
    Simulate human-only diffusion of an unwritten tacit norm / crisis signal on G_human(t).
    Transmission across an active human tie (u -> v) succeeds with probability w^kappa
    (Hansen, 1999: tacit knowledge requires stronger ties).
    Returns mean fraction of organizational departments reached across `n_trials`.
    """
    unique_depts = np.unique(depts)
    n_depts = len(unique_depts)
    if n_depts == 0:
        return 0.0

    # Build fast adjacency list of active human ties (undirected communication for norm spread)
    active_idx = np.nonzero(weights >= prune_threshold)[0]
    adj: List[List[tuple[int, float]]] = [[] for _ in range(n_nodes)]
    for e_idx in active_idx:
        u = int(src[e_idx])
        v = int(dst[e_idx])
        w = float(weights[e_idx])
        p_tx = float(np.clip(w ** strength_exponent, 0.0, 1.0))
        adj[u].append((v, p_tx))
        adj[v].append((u, p_tx))

    dept_members = {int(d): np.nonzero(depts == d)[0] for d in unique_depts}
    reaches: List[float] = []

    for _ in range(n_trials):
        seed_dept = int(rng.choice(unique_depts))
        members = dept_members[seed_dept]
        # Seed 3 initial holders inside the originating department
        k_seed = min(3, len(members))
        frontier = set(rng.choice(members, size=k_seed, replace=False).tolist())
        informed = set(frontier)

        for _hop in range(max_hops):
            if not frontier:
                break
            next_frontier: set[int] = set()
            for u in frontier:
                for v, p_tx in adj[u]:
                    if v not in informed and rng.random() < p_tx:
                        informed.add(v)
                        next_frontier.add(v)
            frontier = next_frontier

        reached_depts = len({int(depts[u]) for u in informed})
        reaches.append(reached_depts / n_depts)

    return float(np.mean(reaches))


def compute_step_snapshot(
    step: int,
    n_nodes: int,
    src: np.ndarray,
    dst: np.ndarray,
    weights: np.ndarray,
    depts: np.ndarray,
    is_cross_silo: np.ndarray,
    init_active_mask: np.ndarray,
    prune_threshold: float,
    rng: np.random.Generator,
    explicit_resolution_rate: float,
    explicit_mean_hops: float,
    tacit_accuracy: float,
    llm_query_share: float,
) -> Dict[str, float]:
    """Assemble full snapshot of system-level and human-subgraph metrics at step t."""
    g_human = build_active_human_graph(n_nodes, src, dst, weights, depts, prune_threshold)
    active_count = int((weights >= prune_threshold).sum())
    init_count = int(init_active_mask.sum())

    # Giant component ratio on surviving human subgraph
    if g_human.vcount() > 0:
        giant_sz = max(g_human.connected_components(mode="weak").sizes(), default=0)
        giant_ratio = giant_sz / g_human.vcount()
    else:
        giant_ratio = 0.0

    mod_q = compute_human_modularity(g_human, depts)
    cross_surv = compute_cross_silo_survival(
        is_cross_silo, init_active_mask, weights, prune_threshold
    )
    disc_depts = compute_disconnected_depts(g_human, depts)
    tacit_reach = run_tacit_cultural_probe(
        n_nodes, src, dst, weights, depts, prune_threshold, rng
    )

    return {
        "step": float(step),
        "active_edge_ratio": active_count / max(init_count, 1),
        "mean_active_weight": float(weights[weights >= prune_threshold].mean())
        if active_count > 0
        else 0.0,
        "cross_silo_survival": float(cross_surv),
        "human_modularity_Q": float(mod_q),
        "human_giant_ratio": float(giant_ratio),
        "disconnected_depts": float(disc_depts),
        "tacit_cascade_reach": float(tacit_reach),
        "explicit_resolution_rate": float(explicit_resolution_rate),
        "explicit_mean_hops": float(explicit_mean_hops),
        "tacit_query_accuracy": float(tacit_accuracy),
        "llm_query_share": float(llm_query_share),
    }


def _safe_spearman(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    corr, _ = spearmanr(a, b)
    return float(0.0 if np.isnan(corr) else corr)


def compute_role_displacement(
    baseline_roles: pd.DataFrame,
    g_human_final: ig.Graph,
    top_quantile: float = 0.90,
) -> Dict[str, float]:
    """
    Compare baseline (t=0) vs final (t=T) human-subgraph roles to quantify
    how the Synthetic Connector displaces Connectors, Mavens, and Salesmen.
    """
    final_roles = compute_role_scores(g_human_final, top_quantile=top_quantile)

    c_corr = _safe_spearman(
        baseline_roles["connector_score"].to_numpy(),
        final_roles["connector_score"].to_numpy(),
    )
    m_corr = _safe_spearman(
        baseline_roles["maven_score"].to_numpy(),
        final_roles["maven_score"].to_numpy(),
    )
    s_corr = _safe_spearman(
        baseline_roles["salesman_score"].to_numpy(),
        final_roles["salesman_score"].to_numpy(),
    )

    # Track relative structural shifts for baseline top-decile cohorts
    c_mask = baseline_roles["is_connector"].to_numpy() == 1
    m_mask = baseline_roles["is_maven"].to_numpy() == 1
    s_mask = baseline_roles["is_salesman"].to_numpy() == 1

    base_c_betw = float(baseline_roles.loc[c_mask, "betweenness"].mean())
    final_c_betw = float(final_roles.loc[c_mask, "betweenness"].mean())
    connector_betw_rel_change = (
        (final_c_betw - base_c_betw) / base_c_betw if base_c_betw > 1e-9 else 0.0
    )

    base_c_const = float(baseline_roles.loc[c_mask, "burt_constraint"].mean())
    final_c_const = float(final_roles.loc[c_mask, "burt_constraint"].mean())
    connector_constraint_delta = final_c_const - base_c_const

    base_m_in = float(baseline_roles.loc[m_mask, "in_strength"].mean())
    final_m_in = float(final_roles.loc[m_mask, "in_strength"].mean())
    maven_instrength_rel_change = (
        (final_m_in - base_m_in) / base_m_in if base_m_in > 1e-9 else 0.0
    )

    base_s_out = float(baseline_roles.loc[s_mask, "out_strength"].mean())
    final_s_out = float(final_roles.loc[s_mask, "out_strength"].mean())
    salesman_outstrength_rel_change = (
        (final_s_out - base_s_out) / base_s_out if base_s_out > 1e-9 else 0.0
    )

    # Overlap (retention) of top-decile Connectors
    c_retain = float(
        (c_mask & (final_roles["is_connector"].to_numpy() == 1)).sum()
        / max(int(c_mask.sum()), 1)
    )

    return {
        "connector_rank_corr": c_corr,
        "maven_rank_corr": m_corr,
        "salesman_rank_corr": s_corr,
        "connector_top10_retention": c_retain,
        "connector_betw_rel_change": connector_betw_rel_change,
        "connector_constraint_delta": connector_constraint_delta,
        "maven_instrength_rel_change": maven_instrength_rel_change,
        "salesman_outstrength_rel_change": salesman_outstrength_rel_change,
    }
