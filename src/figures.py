#!/usr/bin/env python3
"""
Generate publication-grade manuscript figures (300 DPI PNG + vector PDF) and
LaTeX/CSV summary tables from Proposal 02 simulation outputs.

Generates (whenever the corresponding sweep files exist under --runs-dir):
  - fig1_network_erosion.{pdf,png}         : Pre/post network topology (alpha=0 vs 0.75)
  - fig2_speed_cohesion_paradox.{pdf,png}  : Speed vs. weak-tie survival, modularity & tacit reach
  - fig3_role_vulnerability.{pdf,png}      : Connector vs. Maven vs. Salesman displacement
  - fig4_intervention_frontier.{pdf,png}   : Pareto frontier & trajectories (standard/referral/verify)
  - fig5_robustness_checks.{pdf,png}       : Sensitivity across decay, adoption order, rewire & q_exp
  - fig6_adoption_rollout.{pdf,png}        : Cross-graph phased rollout (Connectors vs Random vs Periphery)
  - table1_summary.{csv,tex}               : Matched-parameter Mean (SD) summary table across graphs and regimes

Usage:
  python src/figures.py --runs-dir results/runs --data-dir data/processed --out-dir results/figures
  python src/figures.py --focal-graph eu_core --skip-fig1
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from .abm import SimConfig, SyntheticConnectorABM, load_processed_graph
except ImportError:
    from abm import SimConfig, SyntheticConnectorABM, load_processed_graph


# Colorblind-safe Okabe-Ito palette for publication clarity
PALETTE = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "bluish_green": "#009E73",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "grey": "#666666",
    "black": "#222222",
}

GRAPH_LABELS = {
    "eu_core": "EU-Core (Empirical, 42 depts)",
    "enron_core": "Enron Core (Empirical)",
    "sbm_siloed": "SBM Siloed (p_out/p_in=0.02)",
    "sbm_corporate": "SBM Corporate (p_out/p_in=0.05)",
    "sbm_flat": "SBM Flat (p_out/p_in=0.15)",
}


def configure_style() -> None:
    """Apply crisp academic journal typography and clean spines."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.frameon": False,
            "legend.fontsize": 8.5,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,  # Editable TrueType text in vector PDFs
            "ps.fonttype": 42,
        }
    )


def load_preset_tables(runs_dir: Path, preset: str, kind: str = "summary") -> Optional[pd.DataFrame]:
    """
    Recursively discover and concatenate all `{preset}_{kind}.{parquet,csv}` files
    under `runs_dir` (works with both per-graph subfolders and flat directories).
    """
    files = sorted(runs_dir.rglob(f"{preset}_{kind}.parquet"))
    if not files:
        files = sorted(runs_dir.rglob(f"{preset}_{kind}.csv"))
    if not files:
        return None

    frames = []
    for f in files:
        df = pd.read_parquet(f) if f.suffix == ".parquet" else pd.read_csv(f)
        frames.append(df)
    combined = pd.concat(frames, ignore_index=True)

    # Derive explicit velocity = resolution_rate / mean_hops where hops > 0
    if "final_explicit_resolution_rate" in combined.columns and "final_explicit_mean_hops" in combined.columns:
        hops = combined["final_explicit_mean_hops"].replace(0, np.nan)
        combined["final_explicit_velocity"] = (combined["final_explicit_resolution_rate"] / hops).fillna(0.0)
    if "explicit_resolution_rate" in combined.columns and "explicit_mean_hops" in combined.columns:
        hops = combined["explicit_mean_hops"].replace(0, np.nan)
        combined["explicit_velocity"] = (combined["explicit_resolution_rate"] / hops).fillna(0.0)
    return combined


def save_figure(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    """Save figure as both 300 DPI PNG and editable vector PDF."""
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    pdf_path = out_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"  Saved {png_path} & {pdf_path.name}")


def _ci95(series: pd.Series) -> float:
    n = len(series.dropna())
    if n <= 1:
        return 0.0
    return 1.96 * float(series.std(ddof=1)) / np.sqrt(n)


def _compute_clustered_layout(
    n_nodes: int, depts: np.ndarray, seed: int = 42
) -> np.ndarray:
    """
    Place departments evenly around a circle so cross-silo bridges stand out
    clearly across the interior while intra-silo ties stay clustered locally.
    """
    rng = np.random.default_rng(seed)
    unique_depts, counts = np.unique(depts, return_counts=True)
    # Order departments by size for visual balance
    order = unique_depts[np.argsort(-counts)]
    n_depts = len(order)
    coords = np.zeros((n_nodes, 2), dtype=np.float64)

    ring_radius = 10.0
    for idx, d in enumerate(order):
        angle = 2.0 * np.pi * idx / max(n_depts, 1)
        cx = ring_radius * np.cos(angle)
        cy = ring_radius * np.sin(angle)
        members = np.nonzero(depts == d)[0]
        local_r = np.sqrt(rng.uniform(0.0, 1.0, size=len(members))) * 1.35
        local_theta = rng.uniform(0.0, 2.0 * np.pi, size=len(members))
        coords[members, 0] = cx + local_r * np.cos(local_theta)
        coords[members, 1] = cy + local_r * np.sin(local_theta)
    return coords


def _build_in_memory_sbm(
    n_depts: int = 10,
    dept_size: int = 50,
    p_in: float = 0.18,
    p_out_ratio: float = 0.05,
    seed: int = 42,
):
    """
    Generate the canonical `sbm_corporate` organization in memory so Figure 1 can
    render even when no `.graphml` files are present in `--data-dir`.
    """
    rng = np.random.default_rng(seed)
    try:
        try:
            from .ingest import generate_sbm_org
        except ImportError:
            from ingest import generate_sbm_org
        return generate_sbm_org(n_depts, dept_size, p_in, p_out_ratio, None, rng)
    except ImportError:
        import igraph as ig

        n_total = n_depts * dept_size
        p_out = p_in * p_out_ratio
        depts = np.repeat(np.arange(n_depts, dtype=int), dept_size)
        edges = []
        for u in range(n_total):
            probs = np.where(depts == depts[u], p_in, p_out)
            probs[u] = 0.0
            for v in np.nonzero(rng.random(n_total) < probs)[0]:
                edges.append((u, int(v)))
        g = ig.Graph(n=n_total, directed=True)
        g.vs["orig_id"] = [str(i) for i in range(n_total)]
        g.vs["dept"] = depts.tolist()
        g.add_edges(edges)
        g = g.simplify(multiple=True, loops=True).connected_components(mode="weak").giant().copy()
        m = g.ecount()
        g.es["weight"] = np.clip(rng.beta(1.6, 3.2, size=m), 0.08, 1.0).tolist()
        d = g.vs["dept"]
        g.es["is_cross_silo"] = [1 if d[e.source] != d[e.target] else 0 for e in g.es]
        return g


def plot_fig1_network_erosion(
    data_dir: Path,
    out_dir: Path,
    focal_graph: str = "sbm_corporate",
    steps: int = 104,
    seed: int = 42,
) -> None:
    """
    Figure 1: Visual comparison of the surviving human communication network
    at t=0 vs. t=T under Control (alpha=0) vs. High LLM Adoption (alpha=0.75, gamma=0.80).
    Uses a clustered department-ring layout so thinning cross-silo bridges are immediately visible.
    Falls back to an in-memory `sbm_corporate` graph if no `.graphml` files are found.
    """
    g_path = data_dir / f"{focal_graph}.graphml"
    if g_path.exists():
        base_g = load_processed_graph(g_path)
    else:
        avail = sorted(data_dir.glob("*.graphml")) if data_dir.exists() else []
        if avail:
            g_path = avail[0]
            focal_graph = g_path.stem
            base_g = load_processed_graph(g_path)
        else:
            print("  No .graphml files found in data_dir; generating sbm_corporate in memory for Fig 1.")
            focal_graph = "sbm_corporate"
            base_g = _build_in_memory_sbm(seed=seed)
    depts = np.asarray(base_g.vs["dept"], dtype=int)
    n_nodes = base_g.vcount()

    # Keep visual readable on large graphs: if >12 depts, show top 10 largest departments
    unique_d, counts_d = np.unique(depts, return_counts=True)
    if len(unique_d) > 12:
        top_depts = set(unique_d[np.argsort(-counts_d)[:10]].tolist())
        keep_nodes = [i for i in range(n_nodes) if int(depts[i]) in top_depts]
        base_g = base_g.subgraph(keep_nodes).copy()
        depts = np.asarray(base_g.vs["dept"], dtype=int)
        n_nodes = base_g.vcount()

    # Run two paired trajectories from identical baseline
    abm_ctrl = SyntheticConnectorABM(
        base_g, SimConfig(steps=steps, alpha=0.0, gamma=0.80, phi=0.20, log_every=steps, seed=seed)
    )
    init_weights = abm_ctrl.weights.copy()
    abm_ctrl.run()
    ctrl_weights = abm_ctrl.weights.copy()

    abm_llm = SyntheticConnectorABM(
        base_g, SimConfig(steps=steps, alpha=0.75, gamma=0.80, phi=0.20, log_every=steps, seed=seed)
    )
    abm_llm.run()
    llm_weights = abm_llm.weights.copy()

    coords = _compute_clustered_layout(n_nodes, depts, seed=seed)
    src = abm_ctrl.src
    dst = abm_ctrl.dst
    cross = abm_ctrl.is_cross_silo == 1
    prune = abm_ctrl.cfg.prune_threshold

    panels = [
        ("A. Baseline Human Network (t = 0)", init_weights),
        ("B. Control: No LLM (t = 104, alpha = 0.0)", ctrl_weights),
        ("C. Enterprise LLM Rollout (t = 104, alpha = 0.75)", llm_weights),
    ]

    fig, axes = plt.subplots(3, 1, figsize=(4.6, 10.2))
    cmap = plt.get_cmap("tab20")
    _, dept_idx = np.unique(depts, return_inverse=True)
    node_colors = [cmap(i % 20) for i in dept_idx]

    for ax, (title, w_arr) in zip(axes, panels):
        active = w_arr >= prune
        intra_idx = np.nonzero(active & (~cross))[0]
        cross_idx = np.nonzero(active & cross)[0]

        # Draw intra-silo ties faintly in grey
        for e_i in intra_idx:
            u, v = src[e_i], dst[e_i]
            ax.plot(
                [coords[u, 0], coords[v, 0]],
                [coords[u, 1], coords[v, 1]],
                color="#B0B0B0",
                alpha=0.14,
                linewidth=0.45,
                zorder=1,
            )
        # Highlight cross-silo weak-tie bridges in vermilion with uniform opacity
        # so visual density directly reflects surviving bridge count across A, B, and C
        for e_i in cross_idx:
            u, v = src[e_i], dst[e_i]
            ax.plot(
                [coords[u, 0], coords[v, 0]],
                [coords[u, 1], coords[v, 1]],
                color=PALETTE["vermilion"],
                alpha=0.22,
                linewidth=0.70,
                zorder=2,
            )

        ax.scatter(
            coords[:, 0],
            coords[:, 1],
            c=node_colors,
            s=14,
            edgecolors="white",
            linewidths=0.3,
            zorder=3,
        )
        cross_surv = len(cross_idx) / max(int((init_weights >= prune)[cross].sum()), 1)
        ax.set_title(title, pad=8)
        ax.text(
            0.5,
            -0.07,
            f"Active cross-silo bridges: {len(cross_idx):,} ({cross_surv:.0%} of baseline)",
            transform=ax.transAxes,
            ha="center",
            fontsize=8.5,
            color=PALETTE["black"],
        )
        ax.set_aspect("equal")
        ax.axis("off")

    fig.suptitle(
        f"Quiet Erosion of Cross-Silo Weak Ties\n({GRAPH_LABELS.get(focal_graph, focal_graph)})",
        fontsize=11.0,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.945], h_pad=2.2)
    save_figure(fig, out_dir, "fig1_network_erosion")

def plot_fig2_speed_cohesion_paradox(
    main_df: pd.DataFrame,
    out_dir: Path,
    focal_graph: str = "eu_core",
) -> None:
    """
    Figure 2: The Speed-Cohesion Paradox.
      - Panel A: Explicit Information Velocity (rising) vs. Cross-Silo Weak-Tie Survival &
                 Tacit Cascade Reach (falling) across LLM adoption alpha (all graphs or focal).
      - Panel B: 2D Phase Heatmap (alpha x gamma) of Tacit Cultural Cascade Reach on focal graph.
      - Panel C: Multi-graph comparison of Human-Subgraph Modularity shift (Delta Q_human).
    """
    if focal_graph not in set(main_df["graph"]):
        focal_graph = str(main_df["graph"].iloc[0])

    fig, axes = plt.subplots(3, 1, figsize=(5.4, 8.8))

    # --- Panel A: Focal graph dual-metric Speed vs Cohesion curve ---
    ax = axes[0]
    sub_focal = main_df[main_df["graph"] == focal_graph].copy()
    # Filter to standard intervention & mid/high gamma if multiple gammas exist
    if "intervention" in sub_focal.columns:
        sub_focal = sub_focal[sub_focal["intervention"] == "standard"]
    gammas = sorted(sub_focal["gamma"].unique())
    target_g = gammas[-1] if len(gammas) > 1 else gammas[0]
    # Keep alpha=0 row regardless of gamma tag
    panel_a_df = sub_focal[(sub_focal["alpha"] == 0.0) | (sub_focal["gamma"] == target_g)]

    alphas = sorted(panel_a_df["alpha"].unique())
    metrics_a = [
        ("final_explicit_velocity", "Explicit Velocity (Res./Hop)", PALETTE["blue"], "o", "-"),
        ("final_cross_silo_survival", "Cross-Silo Weak-Tie Survival", PALETTE["vermilion"], "s", "-"),
        ("final_tacit_cascade_reach", "Tacit Cultural Cascade Reach", PALETTE["bluish_green"], "^", "--"),
    ]
    for col, label, color, marker, ls in metrics_a:
        if col not in panel_a_df.columns:
            continue
        means = [panel_a_df.loc[panel_a_df["alpha"] == a, col].mean() for a in alphas]
        cis = [_ci95(panel_a_df.loc[panel_a_df["alpha"] == a, col]) for a in alphas]
        ax.errorbar(
            alphas,
            means,
            yerr=cis,
            label=label,
            color=color,
            marker=marker,
            linestyle=ls,
            linewidth=2.0,
            capsize=3,
        )
    ax.set_xlabel("LLM Adoption Rate ($\\alpha$)")
    ax.set_ylabel("Metric Value (0 to 1 Scale)")
    ax.set_title(f"A. Speed-Cohesion Paradox ({focal_graph}, $\\gamma$={target_g:.2f})")
    ax.set_ylim(-0.02, 1.05)
    ax.legend(loc="best")

    # --- Panel B: 2D Phase Heatmap (alpha x gamma) of Cross-Silo Weak-Tie Survival ---
    ax = axes[1]
    if len(gammas) >= 2 and len(alphas) >= 2:
        # Duplicate alpha=0 across gamma rows so heatmap has complete baseline column
        heat_rows = []
        heat_metric = "final_cross_silo_survival"
        base_val = sub_focal.loc[sub_focal["alpha"] == 0.0, heat_metric].mean()
        for g_val in gammas:
            for a_val in alphas:
                if a_val == 0.0:
                    val = base_val
                else:
                    val = sub_focal.loc[
                        (sub_focal["alpha"] == a_val) & (sub_focal["gamma"] == g_val),
                        heat_metric,
                    ].mean()
                heat_rows.append({"gamma": g_val, "alpha": a_val, "val": val})
        piv = pd.DataFrame(heat_rows).pivot(index="gamma", columns="alpha", values="val")
        arr = piv.to_numpy()
        vmin = max(0.0, float(np.nanmin(arr)) - 0.02)
        vmax = min(1.0, float(np.nanmax(arr)) + 0.02)
        im = ax.imshow(arr, aspect="auto", origin="lower", cmap="viridis", vmin=vmin, vmax=vmax)
        ax.set_xticks(range(len(piv.columns)))
        ax.set_xticklabels([f"{a:.2f}" for a in piv.columns])
        ax.set_yticks(range(len(piv.index)))
        ax.set_yticklabels([f"{g:.2f}" for g in piv.index])
        span = max(vmax - vmin, 1e-6)
        for i in range(len(piv.index)):
            for j in range(len(piv.columns)):
                val = arr[i, j]
                if not np.isnan(val):
                    norm_v = (val - vmin) / span
                    ax.text(
                        j,
                        i,
                        f"{val:.3f}",
                        ha="center",
                        va="center",
                        color="white" if norm_v < 0.55 else "black",
                        fontsize=8.0,
                        fontweight="bold",
                    )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Cross-Silo Weak-Tie Survival")
        ax.set_xlabel("LLM Adoption Rate ($\\alpha$)")
        ax.set_ylabel("RAG Cross-Silo Coverage ($\\gamma$)")
        ax.set_title(f"B. Weak-Tie Erosion Phase Space ({focal_graph})")
        ax.grid(False)
    else:
        ax.text(0.5, 0.5, "Run `--preset main` for full\nalpha x gamma phase heatmap", ha="center", va="center")
        ax.axis("off")

    # --- Panel C: Human-Subgraph Modularity Shift across all topologies ---
    ax = axes[2]
    colors_cycle = [
        PALETTE["blue"],
        PALETTE["vermilion"],
        PALETTE["bluish_green"],
        PALETTE["orange"],
        PALETTE["purple"],
    ]
    std_df = main_df[main_df["intervention"] == "standard"] if "intervention" in main_df.columns else main_df
    for idx, g_name in enumerate(sorted(std_df["graph"].unique())):
        gdf = std_df[std_df["graph"] == g_name]
        g_alphas = sorted(gdf["alpha"].unique())
        means = [gdf.loc[gdf["alpha"] == a, "delta_modularity_Q"].mean() for a in g_alphas]
        cis = [_ci95(gdf.loc[gdf["alpha"] == a, "delta_modularity_Q"]) for a in g_alphas]
        ax.errorbar(
            g_alphas,
            means,
            yerr=cis,
            label=GRAPH_LABELS.get(g_name, g_name),
            color=colors_cycle[idx % len(colors_cycle)],
            marker="o",
            linewidth=1.8,
            capsize=2.5,
        )
    ax.axhline(0.0, color=PALETTE["grey"], linestyle=":", linewidth=1.0)
    ax.set_xlabel("LLM Adoption Rate ($\\alpha$)")
    ax.set_ylabel("Human Modularity Shift ($\\Delta Q_{\\mathrm{human}}$)")
    ax.set_title("C. Human Silo Fragmentation Across Topologies")
    ax.legend(loc="best", fontsize=7.5)

    fig.tight_layout(h_pad=1.6)
    save_figure(fig, out_dir, "fig2_speed_cohesion_paradox")

def plot_fig3_role_vulnerability(
    main_df: pd.DataFrame,
    out_dir: Path,
    focal_graph: str = "eu_core",
) -> None:
    """
    Figure 3: Role Vulnerability Comparison (Connectors vs. Mavens vs. Salesmen).
      - Panel A: Spearman rank-order stability of each role across LLM adoption alpha.
      - Panel B: Control-adjusted AI displacement in rank stability
                 (Delta rho = rho(alpha=0.75) - rho(alpha=0.00)) across all topologies,
                 isolating pure LLM treatment effects from baseline t=104 weight drift.
    """
    std_df = main_df[main_df["intervention"] == "standard"] if "intervention" in main_df.columns else main_df
    if focal_graph not in set(std_df["graph"]):
        focal_graph = str(std_df["graph"].iloc[0])

    fig, axes = plt.subplots(2, 1, figsize=(5.4, 7.0))

    # --- Panel A: Rank Stability vs alpha on focal graph ---
    ax = axes[0]
    f_df = std_df[std_df["graph"] == focal_graph]
    alphas = sorted(f_df["alpha"].unique())
    role_specs = [
        ("connector_rank_corr", "Connectors (Brokerage)", PALETTE["vermilion"], "s"),
        ("maven_rank_corr", "Mavens (Domain Advice)", PALETTE["blue"], "o"),
        ("salesman_rank_corr", "Salesmen (Persuasive Reach)", PALETTE["bluish_green"], "^"),
    ]
    all_vals_a: List[float] = []
    for col, label, color, marker in role_specs:
        if col not in f_df.columns:
            continue
        means = [f_df.loc[f_df["alpha"] == a, col].mean() for a in alphas]
        cis = [_ci95(f_df.loc[f_df["alpha"] == a, col]) for a in alphas]
        all_vals_a.extend([m - c for m, c in zip(means, cis)])
        ax.errorbar(
            alphas,
            means,
            yerr=cis,
            label=label,
            color=color,
            marker=marker,
            linewidth=2.0,
            capsize=3,
        )
    y_min_a = max(0.0, min(all_vals_a) - 0.08) if all_vals_a else 0.0
    ax.set_xlabel("LLM Adoption Rate ($\\alpha$)")
    ax.set_ylabel("Pre/Post Rank Correlation (Spearman $\\rho$)")
    ax.set_title(f"A. Informal Role Stability ({focal_graph})")
    ax.set_ylim(y_min_a, 1.02)
    ax.legend(loc="best")

    # --- Panel B: Control-Adjusted Role Stability Shift at High Adoption ---
    ax = axes[1]
    avail_alphas = sorted(std_df["alpha"].unique())
    target_alpha = 0.75 if 0.75 in avail_alphas else max(avail_alphas)
    ctrl_df = std_df[std_df["alpha"] == 0.0]
    hi_df = std_df[std_df["alpha"] == target_alpha]

    graphs = sorted(hi_df["graph"].unique())
    x = np.arange(len(graphs))
    width = 0.25

    bar_specs = [
        ("connector_rank_corr", "Connectors ($\\Delta \\rho$ Brokerage)", PALETTE["vermilion"], -width),
        ("maven_rank_corr", "Mavens ($\\Delta \\rho$ Domain Advice)", PALETTE["blue"], 0.0),
        ("salesman_rank_corr", "Salesmen ($\\Delta \\rho$ Persuasive Reach)", PALETTE["bluish_green"], width),
    ]
    for col, label, color, offset in bar_specs:
        if col not in hi_df.columns:
            continue
        diffs: List[float] = []
        cis: List[float] = []
        for g in graphs:
            hi_s = hi_df.loc[hi_df["graph"] == g, col].dropna()
            ctrl_s = ctrl_df.loc[ctrl_df["graph"] == g, col].dropna()
            diff = float(hi_s.mean() - ctrl_s.mean()) if (len(hi_s) and len(ctrl_s)) else np.nan
            se_hi = float(hi_s.std(ddof=1) ** 2 / len(hi_s)) if len(hi_s) > 1 else 0.0
            se_ctrl = float(ctrl_s.std(ddof=1) ** 2 / len(ctrl_s)) if len(ctrl_s) > 1 else 0.0
            diffs.append(diff)
            cis.append(1.96 * np.sqrt(se_hi + se_ctrl))
        ax.bar(x + offset, diffs, width, yerr=cis, label=label, color=color, alpha=0.9, capsize=3)

    ax.axhline(0.0, color=PALETTE["black"], linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([g.replace("_", "\n") for g in graphs], fontsize=8.5)
    ax.set_ylabel("Control-Adjusted Stability Shift ($\\Delta \\rho$ vs. $\\alpha$=0)")
    ax.set_title(f"B. AI-Induced Role Displacement ($\\alpha$={target_alpha:.2f} vs. Control)")
    ax.legend(loc="best", fontsize=8.0)

    fig.tight_layout(h_pad=1.6)
    save_figure(fig, out_dir, "fig3_role_vulnerability")


def plot_fig4_intervention_frontier(
    int_df: pd.DataFrame,
    ts_df: Optional[pd.DataFrame],
    out_dir: Path,
    focal_graph: str = "eu_core",
) -> None:
    """
    Figure 4: Managerial Design Intervention Frontier (Standard vs. Referral AI vs. Verify).
      - Panel A: Pareto curve — Explicit Velocity (x) vs. Tacit Cultural Cohesion (y).
      - Panel B: Longitudinal trajectory of Cross-Silo Weak-Tie Survival over 104 weeks.
    """
    if focal_graph not in set(int_df["graph"]):
        focal_graph = str(int_df["graph"].iloc[0])

    f_df = int_df[int_df["graph"] == focal_graph].copy()
    modes = [
        ("standard", "Standard Enterprise LLM", PALETTE["vermilion"], "o", "-"),
        ("referral", "Connector-Referring AI", PALETTE["bluish_green"], "s", "-"),
        ("verify", "Human-in-Loop Verification", PALETTE["blue"], "^", "--"),
    ]

    fig, axes = plt.subplots(2, 1, figsize=(5.4, 7.0))

    # --- Panel A: Speed-Cohesion Pareto Frontier ---
    ax = axes[0]
    for mode, label, color, marker, ls in modes:
        mdf = f_df[f_df["intervention"] == mode]
        if mdf.empty:
            continue
        # Include alpha=0 baseline point from standard so every curve starts at the same origin
        if mode != "standard" and (f_df["alpha"] == 0.0).any():
            base_rows = f_df[(f_df["alpha"] == 0.0) & (f_df["intervention"] == "standard")]
            mdf = pd.concat([base_rows, mdf], ignore_index=True)

        grouped = (
            mdf.groupby("alpha")[["final_explicit_velocity", "final_tacit_cascade_reach"]]
            .mean()
            .reset_index()
            .sort_values("alpha")
        )
        ax.plot(
            grouped["final_explicit_velocity"],
            grouped["final_tacit_cascade_reach"],
            label=label,
            color=color,
            marker=marker,
            linestyle=ls,
            linewidth=2.2,
            markersize=6.5,
        )
        # Annotate endpoint adoption level
        last = grouped.iloc[-1]
        ax.annotate(
            f"$\\alpha$={last['alpha']:.2f}",
            (last["final_explicit_velocity"], last["final_tacit_cascade_reach"]),
            textcoords="offset points",
            xytext=(6, 3),
            fontsize=8,
            color=color,
        )

    ax.set_xlabel("Explicit Information Velocity (Resolution Rate / Mean Hops)")
    ax.set_ylabel("Tacit Cultural Cascade Reach (Dept. Fraction)")
    ax.set_title(f"A. Speed-Cohesion Pareto Frontier ({focal_graph})")
    ax.legend(loc="best")

    # --- Panel B: Longitudinal Weak-Tie Trajectory over 104 weeks ---
    ax = axes[1]
    if ts_df is not None and not ts_df.empty:
        ts_f = ts_df[ts_df["graph"] == focal_graph].copy()
        avail_alphas = sorted(ts_f["alpha"].unique())
        hi_a = 0.75 if 0.75 in avail_alphas else max(avail_alphas)

        # Plot alpha=0 control trajectory first
        if 0.0 in avail_alphas:
            ctrl_ts = ts_f[(ts_f["alpha"] == 0.0) & (ts_f["intervention"] == "standard")]
            grp = ctrl_ts.groupby("step")["cross_silo_survival"].agg(["mean", _ci95]).reset_index()
            ax.plot(grp["step"], grp["mean"], label="Control ($\\alpha$=0.0)", color=PALETTE["grey"], linestyle=":", linewidth=2.0)

        for mode, label, color, _, ls in modes:
            sub_ts = ts_f[(ts_f["alpha"] == hi_a) & (ts_f["intervention"] == mode)]
            if sub_ts.empty:
                continue
            grp = sub_ts.groupby("step")["cross_silo_survival"].agg(["mean", _ci95]).reset_index()
            ax.plot(grp["step"], grp["mean"], label=f"{label} ($\\alpha$={hi_a:.2f})", color=color, linestyle=ls, linewidth=2.0)
            ax.fill_between(
                grp["step"],
                grp["mean"] - grp["_ci95"],
                grp["mean"] + grp["_ci95"],
                color=color,
                alpha=0.14,
            )
        ax.set_xlabel("Simulated Workweek ($t$)")
        ax.set_ylabel("Cross-Silo Weak-Tie Survival Rate")
        ax.set_title(f"B. Longitudinal Weak-Tie Erosion ({focal_graph})")
        ax.set_ylim(0.0, 1.05)
        ax.legend(loc="best", fontsize=8.0)
    else:
        ax.text(0.5, 0.5, "Timeseries parquet not found", ha="center", va="center")
        ax.axis("off")

    fig.tight_layout(h_pad=1.6)
    save_figure(fig, out_dir, "fig4_intervention_frontier")

def _format_rob_label(group_col: str, val: object) -> str:
    """Human-readable legend labels for Figure 5 robustness panels."""
    label_map = {
        "exponential": "Exponential decay (baseline)",
        "linear": "Linear decay",
        "connectors_first": "Connectors first",
        "random": "Random adoption",
        "periphery_first": "Periphery first",
    }
    if str(val) in label_map:
        return label_map[str(val)]
    if group_col == "rewire_eps":
        return f"$\\epsilon$ = {float(val):.2f}"
    if group_col == "q_exp":
        return f"$q_{{\\mathrm{{exp}}}}$ = {float(val):.2f}"
    return f"{group_col}={val}"


def plot_fig5_robustness(rob_df: pd.DataFrame, out_dir: Path, focal_graph: str = "eu_core") -> None:
    """
    Figure 5: Robustness checks across 4 reviewer-defense dimensions:
      1. Decay function (exponential vs. linear) — weak-tie survival
      2. Heterogeneous adoption order (connectors_first vs. random vs. periphery_first) — weak-tie survival
      3. Background serendipitous tie re-formation (rewire_eps) — weak-tie survival
      4. Explicit-to-tacit query ratio (q_exp) — human modularity shift (Delta Q_human),
         capturing weighted silo intensification even where binary survival is invariant.
    """
    if focal_graph not in set(rob_df["graph"]):
        focal_graph = str(rob_df["graph"].iloc[0])
    df = rob_df[rob_df["graph"] == focal_graph].copy()

    fig, axes = plt.subplots(4, 1, figsize=(5.4, 10.8))
    panels = [
        (
            axes[0],
            "decay_",
            "decay_mode",
            "final_cross_silo_survival",
            "Cross-Silo Weak-Tie Survival",
            "A. Tie-Decay Functional Form",
            (0.0, 0.85),
        ),
        (
            axes[1],
            "adopt_",
            "adoption_mode",
            "final_cross_silo_survival",
            "Cross-Silo Weak-Tie Survival",
            "B. Heterogeneous Adoption Order",
            (0.0, 0.85),
        ),
        (
            axes[2],
            "rewire_",
            "rewire_eps",
            "final_cross_silo_survival",
            "Cross-Silo Weak-Tie Survival",
            "C. Background Tie Formation ($\\epsilon$)",
            (0.0, 0.85),
        ),
        (
            axes[3],
            "qexp_",
            "q_exp",
            "delta_modularity_Q",
            "Human Modularity Shift ($\\Delta Q_{\\mathrm{human}}$)",
            "D. Query Mix ($q_{\\mathrm{exp}}$): Silo Fragmentation",
            None,
        ),
    ]
    colors = [PALETTE["blue"], PALETTE["vermilion"], PALETTE["bluish_green"], PALETTE["orange"]]
    markers = ["o", "s", "^", "D"]
    order_pref = {
        "adoption_mode": ["connectors_first", "random", "periphery_first"],
        "decay_mode": ["exponential", "linear"],
    }

    for ax, prefix, group_col, y_col, y_label, title, ylim in panels:
        sub = df[df["condition"].str.startswith(prefix)]
        if sub.empty or group_col not in sub.columns or y_col not in sub.columns:
            ax.text(0.5, 0.5, f"No data for {title}", ha="center", va="center")
            ax.axis("off")
            continue

        grouped_items = list(sub.groupby(group_col))
        if group_col in order_pref:
            pref = order_pref[group_col]
            grouped_items.sort(key=lambda kv: pref.index(str(kv[0])) if str(kv[0]) in pref else 99)

        for idx, (val, gdf) in enumerate(grouped_items):
            alphas = sorted(gdf["alpha"].unique())
            means = [gdf.loc[gdf["alpha"] == a, y_col].mean() for a in alphas]
            cis = [_ci95(gdf.loc[gdf["alpha"] == a, y_col]) for a in alphas]
            ax.errorbar(
                alphas,
                means,
                yerr=cis,
                label=_format_rob_label(group_col, val),
                color=colors[idx % len(colors)],
                marker=markers[idx % len(markers)],
                linewidth=2.0,
                capsize=3,
            )
        ax.set_xlabel("LLM Adoption Rate ($\\alpha$)")
        ax.set_ylabel(y_label)
        ax.set_title(title)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.legend(loc="best", fontsize=8.0)

    fig.suptitle(
        f"Robustness of Weak-Tie Erosion Across Model Specifications\n({focal_graph})",
        fontsize=10.5,
        fontweight="bold",
        y=0.992,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96], h_pad=1.4)
    save_figure(fig, out_dir, "fig5_robustness_checks")


def plot_fig6_adoption_rollout(rob_df: pd.DataFrame, out_dir: Path) -> None:
    """
    Figure 6: Cross-topology managerial comparison of phased LLM rollout order
    (Connectors First vs. Random vs. Periphery First) at alpha=0.50 across all
    graphs present in the robustness sweep.
    """
    sub = rob_df[rob_df["condition"].str.startswith("adopt_")].copy()
    if sub.empty or "adoption_mode" not in sub.columns:
        return

    avail_alphas = sorted(sub["alpha"].unique())
    target_a = 0.50 if 0.50 in avail_alphas else avail_alphas[len(avail_alphas) // 2]
    sub = sub[sub["alpha"] == target_a]
    graphs = sorted(sub["graph"].unique())
    if len(graphs) < 2:
        return

    modes = [
        ("connectors_first", "Connectors First", PALETTE["vermilion"]),
        ("random", "Random Rollout", PALETTE["blue"]),
        ("periphery_first", "Periphery First", PALETTE["bluish_green"]),
    ]

    fig, axes = plt.subplots(2, 1, figsize=(5.4, 7.2))
    panel_specs = [
        (axes[0], "final_cross_silo_survival", "Cross-Silo Weak-Tie Survival", f"A. Weak-Tie Survival ($\\alpha$={target_a:.2f})"),
        (axes[1], "connector_rank_corr", "Connector Rank Stability (Spearman $\\rho$)", f"B. Connector Brokerage Stability ($\\alpha$={target_a:.2f})"),
    ]

    x = np.arange(len(graphs))
    width = 0.25
    offsets = [-width, 0.0, width]

    for ax, col, ylabel, title in panel_specs:
        if col not in sub.columns:
            continue
        for (mode, label, color), offset in zip(modes, offsets):
            means = [sub.loc[(sub["graph"] == g) & (sub["adoption_mode"] == mode), col].mean() for g in graphs]
            cis = [_ci95(sub.loc[(sub["graph"] == g) & (sub["adoption_mode"] == mode), col]) for g in graphs]
            ax.bar(x + offset, means, width, yerr=cis, label=label, color=color, alpha=0.9, capsize=3)
        ax.set_xticks(x)
        ax.set_xticklabels([g.replace("_", "\n") for g in graphs], fontsize=8.5)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_ylim(0.0, 1.08)
        ax.legend(loc="best", fontsize=8.0)

    fig.suptitle(
        "Phased Rollout Strategy:\nPeriphery-First Adoption Preserves Brokers and Weak Ties",
        fontsize=10.5,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93], h_pad=1.6)
    save_figure(fig, out_dir, "fig6_adoption_rollout")


def export_summary_table(
    main_df: Optional[pd.DataFrame],
    int_df: Optional[pd.DataFrame],
    out_dir: Path,
) -> None:
    """
    Export publication-ready CSV and LaTeX summary tables comparing baseline (alpha=0)
    vs. high-LLM regimes (standard, referral, verify) under strictly matched parameters.
    Uses `int_df` exclusively when available so all rows share identical (gamma, phi) and N_runs.
    """
    if int_df is not None and not int_df.empty:
        source_df = int_df.copy()
    elif main_df is not None and not main_df.empty:
        source_df = main_df.copy()
        max_g = source_df["gamma"].max()
        source_df = source_df[(source_df["alpha"] == 0.0) | (source_df["gamma"] == max_g)]
    else:
        return

    hi_a = 0.75 if 0.75 in set(source_df["alpha"].unique()) else float(source_df["alpha"].max())
    sel = source_df[
        ((source_df["alpha"] == 0.0) & (source_df["intervention"] == "standard"))
        | ((source_df["alpha"] == hi_a) & (source_df["intervention"].isin(["standard", "referral", "verify"])))
    ].copy()

    cols = [
        "final_explicit_resolution_rate",
        "final_explicit_velocity",
        "final_cross_silo_survival",
        "delta_modularity_Q",
        "final_tacit_cascade_reach",
        "connector_rank_corr",
    ]
    avail_cols = [c for c in cols if c in sel.columns]

    mode_order = {"standard": 0, "referral": 1, "verify": 2}
    rows: List[Dict[str, object]] = []
    for g_name in sorted(sel["graph"].unique()):
        gdf = sel[sel["graph"] == g_name]
        combos = sorted(
            gdf[["alpha", "intervention"]].drop_duplicates().itertuples(index=False, name=None),
            key=lambda pair: (float(pair[0]), mode_order.get(str(pair[1]), 99)),
        )
        for alpha, mode in combos:
            grp = gdf[(gdf["alpha"] == alpha) & (gdf["intervention"] == mode)]
            row: Dict[str, object] = {
                "Graph": g_name,
                "Alpha": f"{alpha:.2f}",
                "Mode": mode,
                "N_runs": len(grp),
            }
            for c in avail_cols:
                m = grp[c].mean()
                s = grp[c].std(ddof=1) if len(grp) > 1 else 0.0
                row[c] = f"{m:.3f} ({s:.3f})"
            rows.append(row)

    table_df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "table1_summary.csv"
    tex_path = out_dir / "table1_summary.tex"
    table_df.to_csv(csv_path, index=False)
    tex_path.write_text(
        table_df.to_latex(
            index=False,
            escape=True,
            caption="Matched-Parameter Summary of Speed-Cohesion and Role Stability Metrics (Mean and SD, gamma=0.80, phi=0.20).",
        ),
        encoding="utf-8",
    )
    print(f"  Saved {csv_path} & {tex_path.name}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate publication figures & tables for Proposal 02.")
    parser.add_argument("--runs-dir", type=Path, default=Path("results/runs"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/figures"))
    parser.add_argument("--focal-graph", type=str, default="eu_core")
    parser.add_argument("--fig1-graph", type=str, default="sbm_corporate")
    parser.add_argument("--skip-fig1", action="store_true", help="Skip network layout panel")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_style()
    print(f"Generating figures from {args.runs_dir} -> {args.out_dir}\n")

    # Figure 1: Visual network erosion panel
    if not args.skip_fig1:
        print("[1/6] Building Figure 1 (Network Erosion Panel)...")
        plot_fig1_network_erosion(args.data_dir, args.out_dir, focal_graph=args.fig1_graph)

    # Load sweep outputs (falling back to `quick` if full `main` hasn't been run yet)
    main_df = load_preset_tables(args.runs_dir, "main", "summary")
    if main_df is None:
        main_df = load_preset_tables(args.runs_dir, "quick", "summary")
        if main_df is not None:
            print("  Note: `main` preset not found; using `quick` preset outputs for Figs 2-3.")

    int_df = load_preset_tables(args.runs_dir, "interventions", "summary")
    int_ts = load_preset_tables(args.runs_dir, "interventions", "timeseries")
    if int_df is None:
        int_df = load_preset_tables(args.runs_dir, "quick", "summary")
        int_ts = load_preset_tables(args.runs_dir, "quick", "timeseries")

    rob_df = load_preset_tables(args.runs_dir, "robustness", "summary")

    # Figure 2 & Figure 3
    if main_df is not None and not main_df.empty:
        print("[2/6] Building Figure 2 (Speed-Cohesion Paradox)...")
        plot_fig2_speed_cohesion_paradox(main_df, args.out_dir, focal_graph=args.focal_graph)
        print("[3/6] Building Figure 3 (Role Vulnerability: Connectors vs Mavens vs Salesmen)...")
        plot_fig3_role_vulnerability(main_df, args.out_dir, focal_graph=args.focal_graph)
    else:
        print("  Skipping Figs 2-3 (no main/quick summary files found).")

    # Figure 4: Intervention Pareto Frontier & Longitudinal Curves
    if int_df is not None and not int_df.empty:
        print("[4/6] Building Figure 4 (Managerial Intervention Frontier)...")
        plot_fig4_intervention_frontier(int_df, int_ts, args.out_dir, focal_graph=args.focal_graph)
    else:
        print("  Skipping Fig 4 (no interventions/quick files found).")

    # Figure 5 & Figure 6: Robustness Checks & Multi-Graph Adoption Rollout
    if rob_df is not None and not rob_df.empty:
        print("[5/6] Building Figure 5 (Robustness Checks)...")
        plot_fig5_robustness(rob_df, args.out_dir, focal_graph=args.focal_graph)
        print("[6/6] Building Figure 6 (Cross-Graph Phased Adoption Rollout)...")
        plot_fig6_adoption_rollout(rob_df, args.out_dir)
    else:
        print("  Skipping Figs 5-6 (no robustness files found yet).")

    # Summary Table (CSV + LaTeX)
    print("\nExporting Table 1 (CSV + LaTeX)...")
    export_summary_table(main_df, int_df, args.out_dir)
    print("\nDone.")


if __name__ == "__main__":
    main()

