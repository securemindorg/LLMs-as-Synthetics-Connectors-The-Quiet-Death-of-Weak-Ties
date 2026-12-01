#!/usr/bin/env python3
"""
Parallel Monte Carlo parameter sweep runner for the "LLMs as Synthetic Connectors" study.

Presets:
  - quick         : Fast smoke test (~20–40 seconds) to verify the full pipeline end-to-end
  - main          : Core factorial grid across graphs x alpha x gamma x phi
  - interventions : Compares `standard`, `referral`, and `verify` modes across adoption levels
  - robustness    : Sensitivity checks (linear decay, adoption order, rewire noise, q_exp)

Outputs saved to `results/runs/<preset>_summary.parquet` and `<preset>_timeseries.parquet`
(with automatic CSV fallback if pyarrow is unavailable).

Usage:
  python sweep.py --preset quick --n-jobs -1
  python sweep.py --preset main --seeds 30 --n-jobs -1
  python sweep.py --preset interventions --graphs eu_core sbm_corporate --seeds 30
"""

from __future__ import annotations

import argparse
import itertools
import time
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
from joblib import Parallel, delayed

try:
    from .abm import SimConfig, SyntheticConnectorABM, load_processed_graph
    from .roles import compute_role_scores, save_table
except ImportError:
    from abm import SimConfig, SyntheticConnectorABM, load_processed_graph
    from roles import compute_role_scores, save_table


def build_grid(preset: str, base_cfg: SimConfig) -> List[Tuple[str, SimConfig]]:
    """Return list of (condition_tag, SimConfig) combinations for the chosen preset."""
    grid: List[Tuple[str, SimConfig]] = []

    if preset == "quick":
        for alpha, gamma, intervention in itertools.product(
            [0.0, 0.5, 0.9], [0.7], ["standard", "referral"]
        ):
            if alpha == 0.0 and intervention != "standard":
                continue
            tag = f"a{alpha:.2f}_g{gamma:.2f}_{intervention}"
            grid.append((tag, replace(base_cfg, alpha=alpha, gamma=gamma, intervention=intervention)))

    elif preset == "main":
        for alpha, gamma, phi in itertools.product(
            [0.0, 0.25, 0.50, 0.75, 1.0],
            [0.30, 0.60, 0.90],
            [0.10, 0.25, 0.40],
        ):
            # When alpha == 0, gamma and phi have no effect -> run once per graph
            if alpha == 0.0 and not (gamma == 0.60 and phi == 0.25):
                continue
            tag = f"a{alpha:.2f}_g{gamma:.2f}_p{phi:.2f}"
            grid.append((tag, replace(base_cfg, alpha=alpha, gamma=gamma, phi=phi)))

    elif preset == "interventions":
        for alpha, intervention in itertools.product(
            [0.0, 0.25, 0.50, 0.75, 1.0],
            ["standard", "referral", "verify"],
        ):
            if alpha == 0.0 and intervention != "standard":
                continue
            tag = f"a{alpha:.2f}_{intervention}"
            grid.append(
                (
                    tag,
                    replace(
                        base_cfg,
                        alpha=alpha,
                        gamma=0.80,
                        phi=0.20,
                        intervention=intervention,
                    ),
                )
            )

    elif preset == "robustness":
        # 1. Alternative decay mode
        for decay_mode in ["exponential", "linear"]:
            for alpha in [0.0, 0.50, 0.90]:
                tag = f"decay_{decay_mode}_a{alpha:.2f}"
                grid.append((tag, replace(base_cfg, alpha=alpha, decay_mode=decay_mode)))
        # 2. Heterogeneous adoption order
        for adopt in ["random", "connectors_first", "periphery_first"]:
            for alpha in [0.25, 0.50, 0.75]:
                tag = f"adopt_{adopt}_a{alpha:.2f}"
                grid.append((tag, replace(base_cfg, alpha=alpha, adoption_mode=adopt)))
        # 3. Background serendipitous tie re-formation
        for eps in [0.0, 0.02, 0.05]:
            for alpha in [0.0, 0.75]:
                tag = f"rewire_{eps:.2f}_a{alpha:.2f}"
                grid.append((tag, replace(base_cfg, alpha=alpha, rewire_eps=eps)))
        # 4. Explicit-to-tacit query mix
        for q_exp in [0.50, 0.70, 0.85]:
            for alpha in [0.0, 0.75]:
                tag = f"qexp_{q_exp:.2f}_a{alpha:.2f}"
                grid.append((tag, replace(base_cfg, alpha=alpha, q_exp=q_exp)))

    else:
        raise ValueError(f"Unknown preset: {preset}")

    return grid


def _run_single_task(
    graph_name: str,
    graph_path: Path,
    baseline_roles: pd.DataFrame,
    condition_tag: str,
    cfg: SimConfig,
    rep_idx: int,
) -> Tuple[Dict[str, object], pd.DataFrame]:
    """Worker entrypoint executed in parallel by joblib."""
    g = load_processed_graph(graph_path)
    summary, ts_df = SyntheticConnectorABM(g, cfg, baseline_roles=baseline_roles).run()
    summary["graph"] = graph_name
    summary["condition"] = condition_tag
    summary["rep"] = rep_idx

    ts_df["graph"] = graph_name
    ts_df["condition"] = condition_tag
    ts_df["rep"] = rep_idx
    ts_df["alpha"] = cfg.alpha
    ts_df["gamma"] = cfg.gamma
    ts_df["intervention"] = cfg.intervention
    return summary, ts_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Monte Carlo parameter sweeps for Proposal 02.")
    parser.add_argument(
        "--preset",
        choices=["quick", "main", "interventions", "robustness"],
        default="quick",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("../data/processed"))
    parser.add_argument("--out-dir", type=Path, default=Path("../results/runs"))
    parser.add_argument(
        "--graphs",
        nargs="+",
        default=None,
        help="Graph stems to include (e.g., eu_core enron_core sbm_corporate). Default: all found.",
    )
    parser.add_argument("--seeds", type=int, default=None, help="Monte Carlo replications per cell")
    parser.add_argument("--steps", type=int, default=104)
    parser.add_argument("--eta", type=float, default=0.16)
    parser.add_argument("--delta", type=float, default=0.012)
    parser.add_argument("--base-seed", type=int, default=1000)
    parser.add_argument("--n-jobs", type=int, default=-1, help="Parallel CPU workers (-1 = all cores)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Discover target graphs
    all_graph_files = sorted(args.data_dir.glob("*.graphml"))
    if args.graphs:
        wanted = set(args.graphs)
        graph_files = [p for p in all_graph_files if p.stem in wanted]
    else:
        graph_files = (
            [p for p in all_graph_files if p.stem in ("eu_core", "sbm_corporate")]
            if args.preset == "quick"
            else all_graph_files
        )
        if not graph_files:
            graph_files = all_graph_files

    if not graph_files:
        raise FileNotFoundError(f"No .graphml files found in {args.data_dir}. Run ingest.py first.")

    n_seeds = args.seeds if args.seeds is not None else (5 if args.preset == "quick" else 30)
    base_cfg = SimConfig(steps=args.steps, eta=args.eta, delta=args.delta)
    cond_grid = build_grid(args.preset, base_cfg)

    # Precompute baseline roles once per graph (avoids redundant O(VE) betweenness per worker)
    baseline_cache: Dict[str, pd.DataFrame] = {}
    for gpath in graph_files:
        g = load_processed_graph(gpath)
        baseline_cache[gpath.stem] = compute_role_scores(g)

    # Build deterministic job queue
    tasks = []
    job_counter = 0
    for gpath in graph_files:
        gname = gpath.stem
        for cond_tag, cfg in cond_grid:
            for rep in range(n_seeds):
                run_cfg = replace(cfg, seed=args.base_seed + job_counter)
                tasks.append((gname, gpath, baseline_cache[gname], cond_tag, run_cfg, rep))
                job_counter += 1

    print(
        f"Launching preset='{args.preset}' | graphs={[p.stem for p in graph_files]} "
        f"| conditions={len(cond_grid)} | seeds={n_seeds} | total runs={len(tasks)} "
        f"| workers={args.n_jobs}"
    )
    t0 = time.perf_counter()

    results = Parallel(n_jobs=args.n_jobs, verbose=5)(
        delayed(_run_single_task)(*task) for task in tasks
    )

    elapsed = time.perf_counter() - t0
    summaries = [r[0] for r in results]
    ts_frames = [r[1] for r in results]

    summary_df = pd.DataFrame(summaries)
    ts_df = pd.concat(ts_frames, ignore_index=True)

    sum_path = save_table(summary_df, args.out_dir / f"{args.preset}_summary.parquet")
    ts_path = save_table(ts_df, args.out_dir / f"{args.preset}_timeseries.parquet")

    print(f"\nFinished {len(tasks)} runs in {elapsed:.1f}s ({elapsed / max(len(tasks), 1):.2f}s/run).")
    print(f"Saved summary    -> {sum_path}")
    print(f"Saved timeseries -> {ts_path}\n")

    # Compact headline table for immediate inspection
    headline_cols = [
        "final_explicit_resolution_rate",
        "final_cross_silo_survival",
        "delta_modularity_Q",
        "final_tacit_cascade_reach",
        "connector_rank_corr",
    ]
    grouped = (
        summary_df.groupby(["graph", "condition"])[headline_cols]
        .mean()
        .round(3)
        .reset_index()
    )
    print(grouped.to_string(index=False))


if __name__ == "__main__":
    main()
