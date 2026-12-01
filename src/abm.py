#!/usr/bin/env python3
"""
Agent-Based Model (ABM) for "LLMs as Synthetic Connectors and the Quiet Death of Weak Ties".

Simulates employees seeking explicit vs. tacit knowledge across organizational silos
while choosing between human contacts (with tie-dependent social friction and tie
reinforcement/decay) and an enterprise LLM "Synthetic Connector" node (with cross-silo
RAG coverage gamma, tacit fidelity phi, and near-zero social friction).

Supports three governance modes:
  - standard : Pure LLM Q&A substitution
  - referral : LLM answers explicit queries AND recommends the target dept's human Connector
  - verify   : Cross-silo AI outputs require peer verification with probability p_verify

Usage:
  python abm.py --graph data/processed/eu_core.graphml --alpha 0.75 --gamma 0.8
  python abm.py --graph data/processed/eu_core.graphml --calibrate
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import igraph as ig
import numpy as np
import pandas as pd

try:
    from .metrics import (
        build_active_human_graph,
        compute_role_displacement,
        compute_step_snapshot,
    )
    from .roles import compute_role_scores
except ImportError:
    from metrics import (
        build_active_human_graph,
        compute_role_displacement,
        compute_step_snapshot,
    )
    from roles import compute_role_scores


@dataclass
class SimConfig:
    steps: int = 104                # 104 weeks (~2 simulated years)
    alpha: float = 0.50             # Fraction of employees adopting enterprise LLM
    gamma: float = 0.70             # Enterprise RAG cross-silo explicit coverage
    phi: float = 0.20               # LLM tacit knowledge fidelity
    beta: float = 1.00              # Sensitivity to social access cost
    lam: float = 4.00               # Softmax inverse temperature
    p_cross: float = 0.35           # Probability a query targets another department
    q_exp: float = 0.70             # Probability a query is explicit (vs. tacit)
    queries_per_step: int = 2       # Knowledge queries generated per employee per week
    c_llm: float = 0.02             # Access cost of prompting LLM
    c_human_base: float = 0.12      # Baseline social cost of asking a strong human tie
    c_human_weak: float = 0.58      # Extra social friction for weak ties: c0 + c1*(1 - w)
    eta: float = 0.16               # Tie reinforcement rate when human tie is used
    delta: float = 0.012            # Natural weekly tie decay rate when unused
    decay_mode: str = "exponential" # "exponential" or "linear"
    prune_threshold: float = 0.05   # Weight below which a tie becomes dormant
    rl_lr: float = 0.15             # EMA learning rate for perceived LLM accuracy
    adoption_mode: str = "random"   # "random", "connectors_first", "periphery_first"
    intervention: str = "standard"  # "standard", "referral", "verify"
    p_referral: float = 0.45        # Human follow-up probability under "referral" mode
    p_verify: float = 0.50          # Peer sign-off probability under "verify" mode
    rewire_eps: float = 0.0         # Optional background tie-reformation probability/node/step
    log_every: int = 4              # Compute full network snapshot every N steps
    seed: int = 42


def load_processed_graph(path: Path) -> ig.Graph:
    """Load a preprocessed .graphml file and enforce clean numeric vertex/edge attributes."""
    g = ig.Graph.Read_GraphML(str(path))
    g.vs["dept"] = [int(float(d)) for d in g.vs["dept"]]
    g.es["weight"] = [float(w) for w in g.es["weight"]]
    g.es["is_cross_silo"] = [int(float(c)) for c in g.es["is_cross_silo"]]
    return g


class SyntheticConnectorABM:
    """Fast NumPy + igraph agent-based simulation of enterprise LLM network rewiring."""

    def __init__(
        self,
        graph: ig.Graph,
        config: SimConfig,
        baseline_roles: Optional[pd.DataFrame] = None,
    ) -> None:
        self.graph = graph
        self.cfg = config
        self.rng = np.random.default_rng(config.seed)

        self.n_nodes = graph.vcount()
        self.depts = np.asarray(graph.vs["dept"], dtype=int)
        self.unique_depts = np.unique(self.depts)

        # Edge arrays (mutable weights array)
        edges = graph.get_edgelist()
        self.n_edges = len(edges)
        self.src = np.asarray([e[0] for e in edges], dtype=np.int32)
        self.dst = np.asarray([e[1] for e in edges], dtype=np.int32)
        self.weights = np.asarray(graph.es["weight"], dtype=np.float64).copy()
        self.is_cross_silo = np.asarray(graph.es["is_cross_silo"], dtype=np.int8)
        self.init_active_mask = self.weights >= config.prune_threshold

        # Precompute baseline roles if not provided externally (saves time during sweeps)
        self.baseline_roles = (
            baseline_roles if baseline_roles is not None else compute_role_scores(graph)
        )

        # Fast per-node outgoing adjacency structures: node -> list of (edge_idx, target_node, target_dept)
        self.out_edges: List[List[Tuple[int, int, int]]] = [[] for _ in range(self.n_nodes)]
        self.out_by_dept: List[Dict[int, List[Tuple[int, int]]]] = [
            {} for _ in range(self.n_nodes)
        ]
        for e_idx in range(self.n_edges):
            u = int(self.src[e_idx])
            v = int(self.dst[e_idx])
            dv = int(self.depts[v])
            self.out_edges[u].append((e_idx, v, dv))
            self.out_by_dept[u].setdefault(dv, []).append((e_idx, v))

        # Precompute top human Connector per department (for referral intervention)
        self.dept_connectors: Dict[int, int] = {}
        for d in self.unique_depts:
            sub = self.baseline_roles[self.baseline_roles["dept"] == int(d)]
            best_idx = int(sub.sort_values("connector_score", ascending=False).iloc[0]["node_idx"])
            self.dept_connectors[int(d)] = best_idx

        # Assign LLM adoption mask
        self.adopters = self._assign_adopters()

        # Perceived LLM quality per agent (explicit, tacit), initialized slightly optimistic
        self.qhat_exp = np.full(self.n_nodes, min(0.95, config.gamma + 0.10), dtype=np.float64)
        self.qhat_tac = np.full(self.n_nodes, min(0.85, config.phi + 0.25), dtype=np.float64)

        # Lookup map for fast tie lookup when referral/rewire hits an existing edge
        self.edge_lookup: Dict[Tuple[int, int], int] = {
            (int(self.src[i]), int(self.dst[i])): i for i in range(self.n_edges)
        }

    def _assign_adopters(self) -> np.ndarray:
        n_adopt = int(round(self.cfg.alpha * self.n_nodes))
        mask = np.zeros(self.n_nodes, dtype=bool)
        if n_adopt <= 0:
            return mask
        if n_adopt >= self.n_nodes:
            mask[:] = True
            return mask

        if self.cfg.adoption_mode == "connectors_first":
            order = np.argsort(-self.baseline_roles["connector_score"].to_numpy())
            mask[order[:n_adopt]] = True
        elif self.cfg.adoption_mode == "periphery_first":
            order = np.argsort(self.baseline_roles["connector_score"].to_numpy())
            mask[order[:n_adopt]] = True
        else:
            chosen = self.rng.choice(self.n_nodes, size=n_adopt, replace=False)
            mask[chosen] = True
        return mask

    def _pick_human_candidates(
        self, u: int, target_dept: int, max_candidates: int = 5
    ) -> Tuple[List[Tuple[int, int]], int]:
        """
        Return active outgoing human candidates for node u targeting `target_dept`,
        along with hop distance (1 if direct neighbor in target_dept, 2 if brokered).
        """
        direct = [
            (e_idx, v)
            for e_idx, v in self.out_by_dept[u].get(target_dept, [])
            if self.weights[e_idx] >= self.cfg.prune_threshold
        ]
        if direct:
            if len(direct) > max_candidates:
                idx = self.rng.choice(len(direct), size=max_candidates, replace=False)
                direct = [direct[i] for i in idx]
            return direct, 1

        # No direct contact in target_dept -> fall back to strongest active cross-silo contacts (2-hop brokerage)
        brokers = [
            (e_idx, v)
            for e_idx, v, dv in self.out_edges[u]
            if self.weights[e_idx] >= self.cfg.prune_threshold and dv != int(self.depts[u])
        ]
        if not brokers:
            brokers = [
                (e_idx, v)
                for e_idx, v, _ in self.out_edges[u]
                if self.weights[e_idx] >= self.cfg.prune_threshold
            ]
        if len(brokers) > max_candidates:
            brokers.sort(key=lambda pair: self.weights[pair[0]], reverse=True)
            brokers = brokers[:max_candidates]
        return brokers, 2

    def _trigger_human_followup(
        self, u: int, target_dept: int, used_edges: np.ndarray, is_explicit: bool
    ) -> bool:
        """
        Used by `referral` and `verify` interventions: reinforce an existing tie
        into target_dept (or highest-weight cross-silo tie) to model AI-prompted human follow-up.
        """
        # Prefer direct tie to the target department's Connector if it exists
        conn_id = self.dept_connectors.get(target_dept)
        if conn_id is not None and (u, conn_id) in self.edge_lookup:
            e_idx = self.edge_lookup[(u, conn_id)]
            used_edges[e_idx] = True
            return True

        # Otherwise reinforce an existing tie into target_dept (even if weakened, reviving it!)
        dept_ties = self.out_by_dept[u].get(target_dept, [])
        if dept_ties:
            e_idx, _ = dept_ties[int(self.rng.integers(len(dept_ties)))]
            used_edges[e_idx] = True
            return True

        # Fall back to reinforcing an existing cross-silo tie (referral through a bridge)
        cross_ties = [
            e_idx for e_idx, _, dv in self.out_edges[u] if dv != int(self.depts[u])
        ]
        if cross_ties:
            e_idx = cross_ties[int(self.rng.integers(len(cross_ties)))]
            used_edges[e_idx] = True
            return True

        return False

    def _step(self) -> Tuple[float, float, float, float]:
        """Execute one simulated workweek. Returns (exp_res_rate, exp_hops, tacit_acc, llm_share)."""
        cfg = self.cfg
        used_edges = np.zeros(self.n_edges, dtype=bool)

        exp_total = 0
        exp_resolved = 0
        exp_hops_sum = 0.0
        tac_total = 0
        tac_success = 0
        total_queries = 0
        llm_queries = 0

        for u in range(self.n_nodes):
            u_dept = int(self.depts[u])
            is_adopter = bool(self.adopters[u])

            for _ in range(cfg.queries_per_step):
                total_queries += 1
                is_cross = self.rng.random() < cfg.p_cross
                if is_cross and len(self.unique_depts) > 1:
                    target_dept = int(self.rng.choice(self.unique_depts))
                    while target_dept == u_dept:
                        target_dept = int(self.rng.choice(self.unique_depts))
                else:
                    target_dept = u_dept

                is_explicit = self.rng.random() < cfg.q_exp
                candidates, hops = self._pick_human_candidates(u, target_dept)

                # Evaluate utilities for softmax channel choice
                choose_llm = False
                chosen_edge_idx = -1

                if is_adopter:
                    q_llm = self.qhat_exp[u] if is_explicit else self.qhat_tac[u]
                    u_llm = q_llm - cfg.beta * cfg.c_llm

                    if not candidates:
                        choose_llm = True
                    else:
                        u_humans = np.empty(len(candidates), dtype=np.float64)
                        for idx, (e_idx, _) in enumerate(candidates):
                            w = self.weights[e_idx]
                            # Explicit human quality is high via direct/brokered peer;
                            # tacit human quality scales with tie strength (Hansen 1999)
                            q_h = (0.85 if hops == 1 else 0.70) if is_explicit else (0.25 + 0.70 * w)
                            c_h = cfg.c_human_base + cfg.c_human_weak * (1.0 - w) + (0.15 if hops == 2 else 0.0)
                            u_humans[idx] = q_h - cfg.beta * c_h

                        all_u = np.concatenate(([u_llm], u_humans))
                        scaled = cfg.lam * (all_u - all_u.max())
                        probs = np.exp(scaled)
                        probs /= probs.sum()
                        choice = int(self.rng.choice(len(all_u), p=probs))
                        if choice == 0:
                            choose_llm = True
                        else:
                            chosen_edge_idx = candidates[choice - 1][0]
                elif candidates:
                    # Non-adopter selects among human candidates weighted by strength
                    w_cand = np.asarray([self.weights[e_idx] for e_idx, _ in candidates])
                    probs = w_cand / w_cand.sum()
                    chosen_edge_idx = candidates[int(self.rng.choice(len(candidates), p=probs))][0]

                # Resolve query outcome and reinforce used human ties
                if choose_llm:
                    llm_queries += 1
                    if is_explicit:
                        exp_total += 1
                        ok = self.rng.random() < cfg.gamma
                        # Update agent's perceived explicit LLM quality
                        self.qhat_exp[u] += cfg.rl_lr * ((1.0 if ok else 0.0) - self.qhat_exp[u])
                        if ok:
                            exp_resolved += 1
                            exp_hops_sum += 1.0  # Instant 1-hop synthetic Connector access
                        # Apply managerial interventions on cross-silo AI usage
                        if is_cross and cfg.intervention == "referral" and self.rng.random() < cfg.p_referral:
                            self._trigger_human_followup(u, target_dept, used_edges, is_explicit=True)
                        elif is_cross and cfg.intervention == "verify" and self.rng.random() < cfg.p_verify:
                            self._trigger_human_followup(u, target_dept, used_edges, is_explicit=True)
                    else:
                        tac_total += 1
                        ok = self.rng.random() < cfg.phi
                        self.qhat_tac[u] += cfg.rl_lr * ((1.0 if ok else 0.0) - self.qhat_tac[u])
                        # Referral/verify can rescue tacit queries via human verification
                        if is_cross and cfg.intervention == "referral" and self.rng.random() < cfg.p_referral:
                            if self._trigger_human_followup(u, target_dept, used_edges, is_explicit=False):
                                ok = ok or (self.rng.random() < 0.70)
                        elif is_cross and cfg.intervention == "verify" and self.rng.random() < cfg.p_verify:
                            if self._trigger_human_followup(u, target_dept, used_edges, is_explicit=False):
                                ok = ok or (self.rng.random() < 0.75)
                        if ok:
                            tac_success += 1
                elif chosen_edge_idx >= 0:
                    used_edges[chosen_edge_idx] = True
                    w = self.weights[chosen_edge_idx]
                    if is_explicit:
                        exp_total += 1
                        p_ok = 0.88 if hops == 1 else 0.72
                        if self.rng.random() < p_ok:
                            exp_resolved += 1
                            exp_hops_sum += float(hops)
                    else:
                        tac_total += 1
                        p_ok = float(np.clip(0.20 + 0.75 * w, 0.0, 0.98))
                        if self.rng.random() < p_ok:
                            tac_success += 1
                else:
                    # Query went unresolved (no active human path and non-adopter)
                    if is_explicit:
                        exp_total += 1
                    else:
                        tac_total += 1

        # Optional background tie revival (robustness check for serendipitous meetings/onboarding)
        if cfg.rewire_eps > 0.0:
            dormant = np.nonzero(self.weights < cfg.prune_threshold)[0]
            if len(dormant) > 0:
                n_revive = int(self.rng.binomial(self.n_nodes, min(cfg.rewire_eps, 1.0)))
                if n_revive > 0:
                    chosen = self.rng.choice(dormant, size=min(n_revive, len(dormant)), replace=False)
                    self.weights[chosen] = np.maximum(self.weights[chosen], cfg.prune_threshold + 0.15)
                    used_edges[chosen] = True

        # Vectorized tie reinforcement and natural decay
        self.weights[used_edges] = np.minimum(
            1.0,
            self.weights[used_edges] + cfg.eta * (1.0 - self.weights[used_edges]),
        )
        unused = ~used_edges
        if cfg.decay_mode == "linear":
            self.weights[unused] = np.maximum(0.0, self.weights[unused] - cfg.delta * 0.5)
        else:
            self.weights[unused] *= 1.0 - cfg.delta

        exp_res_rate = exp_resolved / max(exp_total, 1)
        exp_mean_hops = exp_hops_sum / max(exp_resolved, 1)
        tacit_acc = tac_success / max(tac_total, 1)
        llm_share = llm_queries / max(total_queries, 1)
        return exp_res_rate, exp_mean_hops, tacit_acc, llm_share

    def run(self) -> Tuple[Dict[str, object], pd.DataFrame]:
        """Run full T-step simulation. Returns (final_summary_dict, timeseries_df)."""
        cfg = self.cfg
        history: List[Dict[str, float]] = []

        # Step 0 baseline snapshot
        snap0 = compute_step_snapshot(
            step=0,
            n_nodes=self.n_nodes,
            src=self.src,
            dst=self.dst,
            weights=self.weights,
            depts=self.depts,
            is_cross_silo=self.is_cross_silo,
            init_active_mask=self.init_active_mask,
            prune_threshold=cfg.prune_threshold,
            rng=self.rng,
            explicit_resolution_rate=0.0,
            explicit_mean_hops=0.0,
            tacit_accuracy=0.0,
            llm_query_share=0.0,
        )
        history.append(snap0)

        exp_res_rate = exp_mean_hops = tacit_acc = llm_share = 0.0
        for step in range(1, cfg.steps + 1):
            exp_res_rate, exp_mean_hops, tacit_acc, llm_share = self._step()
            if step % cfg.log_every == 0 or step == cfg.steps:
                snap = compute_step_snapshot(
                    step=step,
                    n_nodes=self.n_nodes,
                    src=self.src,
                    dst=self.dst,
                    weights=self.weights,
                    depts=self.depts,
                    is_cross_silo=self.is_cross_silo,
                    init_active_mask=self.init_active_mask,
                    prune_threshold=cfg.prune_threshold,
                    rng=self.rng,
                    explicit_resolution_rate=exp_res_rate,
                    explicit_mean_hops=exp_mean_hops,
                    tacit_accuracy=tacit_acc,
                    llm_query_share=llm_share,
                )
                history.append(snap)

        ts_df = pd.DataFrame(history)

        # Compute baseline-to-final role displacement on surviving human subgraph
        g_final = build_active_human_graph(
            self.n_nodes, self.src, self.dst, self.weights, self.depts, cfg.prune_threshold
        )
        role_disp = compute_role_displacement(self.baseline_roles, g_final)

        final_snap = history[-1]
        summary: Dict[str, object] = {
            **asdict(cfg),
            **{f"t0_{k}": v for k, v in snap0.items() if k in ("human_modularity_Q", "tacit_cascade_reach", "mean_active_weight")},
            **{f"final_{k}": v for k, v in final_snap.items() if k != "step"},
            "delta_modularity_Q": final_snap["human_modularity_Q"] - snap0["human_modularity_Q"],
            "delta_tacit_reach": final_snap["tacit_cascade_reach"] - snap0["tacit_cascade_reach"],
            **role_disp,
        }
        return summary, ts_df


def calibrate_null_model(graph: ig.Graph, steps: int = 104, seed: int = 42) -> pd.DataFrame:
    """
    Grid-search (eta, delta) under alpha = 0.0 (no LLM) to verify dynamic steady state
    where active_edge_ratio stays near 1.0 and modularity stays within +-5% of t=0.
    """
    baseline_roles = compute_role_scores(graph)
    rows = []
    for eta in (0.10, 0.16, 0.22):
        for delta in (0.005, 0.010, 0.015, 0.020):
            cfg = SimConfig(steps=steps, alpha=0.0, eta=eta, delta=delta, seed=seed, log_every=steps)
            summary, _ = SyntheticConnectorABM(graph, cfg, baseline_roles=baseline_roles).run()
            rows.append(
                {
                    "eta": eta,
                    "delta": delta,
                    "final_active_edge_ratio": round(float(summary["final_active_edge_ratio"]), 4),
                    "final_cross_silo_survival": round(float(summary["final_cross_silo_survival"]), 4),
                    "delta_modularity_Q": round(float(summary["delta_modularity_Q"]), 4),
                    "delta_tacit_reach": round(float(summary["delta_tacit_reach"]), 4),
                }
            )
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a single Synthetic Connector ABM simulation.")
    parser.add_argument("--graph", type=Path, default=Path("data/processed/eu_core.graphml"))
    parser.add_argument("--steps", type=int, default=104)
    parser.add_argument("--alpha", type=float, default=0.75)
    parser.add_argument("--gamma", type=float, default=0.80)
    parser.add_argument("--phi", type=float, default=0.20)
    parser.add_argument("--beta", type=float, default=1.00)
    parser.add_argument("--eta", type=float, default=0.16)
    parser.add_argument("--delta", type=float, default=0.012)
    parser.add_argument("--intervention", choices=["standard", "referral", "verify"], default="standard")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--calibrate", action="store_true", help="Run alpha=0 steady-state calibration grid")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    g = load_processed_graph(args.graph)

    if args.calibrate:
        print(f"Calibrating null model (alpha=0) on {args.graph.name} for {args.steps} steps...")
        cal_df = calibrate_null_model(g, steps=args.steps, seed=args.seed)
        print(cal_df.to_string(index=False))
        return

    cfg = SimConfig(
        steps=args.steps,
        alpha=args.alpha,
        gamma=args.gamma,
        phi=args.phi,
        beta=args.beta,
        eta=args.eta,
        delta=args.delta,
        intervention=args.intervention,
        seed=args.seed,
    )
    summary, ts_df = SyntheticConnectorABM(g, cfg).run()
    print(f"\nCompleted {args.steps}-step run on {args.graph.name} ({args.intervention}, alpha={args.alpha}, gamma={args.gamma}):")
    keys = [
        "final_explicit_resolution_rate",
        "final_explicit_mean_hops",
        "final_llm_query_share",
        "final_cross_silo_survival",
        "final_human_modularity_Q",
        "delta_modularity_Q",
        "final_tacit_cascade_reach",
        "delta_tacit_reach",
        "connector_rank_corr",
        "connector_top10_retention",
        "connector_betw_rel_change",
        "connector_constraint_delta",
    ]
    for k in keys:
        print(f"  {k:32s}: {float(summary[k]):+.4f}")
    print(f"\nLogged {len(ts_df)} time-series snapshots.")


if __name__ == "__main__":
    main()
