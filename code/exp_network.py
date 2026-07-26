#!/usr/bin/env python3
"""PharmaMI Network Analysis v3 — Extended experiments.

Covers: P0#2 (bridge contestability index), P1#1 (density sweep),
        P2#2 (multi-centrality bootstrap), P3#1 (bootstrap sensitivity).

v3 corrections (external review):
1. Bootstrap MI uses the SAME estimator as the submitted network — one batch
   mean per sensor, exactly as sensor_mi_network.py computes the submitted
   top-33 edge table. Previously a 6-statistic 72-D feature MI was used, so
   the reported bootstrap stability did not describe the submitted network.
2. Edges carry separate ``strength`` (MI) and ``distance`` (1/(MI+eps))
   attributes. Weighted degree, eigenvector centrality, and PageRank use
   ``strength``; betweenness uses ``distance``. Previously inverse-MI
   distance fed all four centrality measures, inverting the meaning of
   "strong" edges for three of them.
3. Networks with all-zero betweenness (e.g. N=1) report bridge "none"; the
   emergence of the first non-degenerate bridge is not counted as an
   identity switch.
4. Bootstrap resampling is seeded per replicate; runs are exactly
   reproducible.

Outputs: results/network_analysis.json

Usage:
    python code/exp_network.py [--jobs N] [--stages exp1,exp2,exp3,exp4]
"""
from __future__ import annotations

import os

# Limit BLAS threads inside workers; parallelism comes from multiprocessing.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import json
import logging
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import entropy
from sklearn.feature_selection import mutual_info_regression

from config import K_NEIGHBORS_MI, RANDOM_SEED, SENSOR_NAMES, load_krka_process

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results"
OUT_DIR.mkdir(exist_ok=True)
OUT_JSON = OUT_DIR / "network_analysis.json"
CKPT_DIR = OUT_DIR / ".ckpt_network"
N_SENSORS = 12
MAX_EDGES = N_SENSORS * (N_SENSORS - 1) // 2  # 66
EPS = 1e-6
SEED_BASE = 20260723

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def mi_to_distance(mi: float) -> float:
    """Convert MI (similarity) to distance for shortest-path betweenness."""
    return 1.0 / (mi + EPS)


def build_graph(edge_list, nodes=None):
    """Build graph with separate strength (MI) and distance (1/(MI+eps)).

    ``nodes`` controls the node set. Krka analyses pass SENSOR_NAMES so that
    isolated sensors count toward density; cross-dataset analyses must pass the
    dataset's OWN node set (derived from edge endpoints) so that normalized
    entropy and normalized betweenness are computed on the correct graph size.
    """
    G = nx.Graph()
    if nodes is not None:
        G.add_nodes_from(nodes)
    for s1, s2, mi in edge_list:
        G.add_edge(s1, s2, strength=mi, distance=mi_to_distance(mi))
    return G


def top_node(scores: dict):
    """Node with the highest score; deterministic alphabetical tie-break."""
    if not scores:
        return None
    max_score = max(scores.values())
    if max_score <= 1e-12:
        return None  # degenerate (all-zero) network: no identifiable leader
    candidates = sorted(n for n, v in scores.items() if abs(v - max_score) < 1e-12)
    return candidates[0]


def hub_of(G):
    return top_node(dict(G.degree(weight="strength")))


def bridge_of(G):
    return top_node(nx.betweenness_centrality(G, weight="distance"))


def log(msg: str, *args) -> None:
    logger.info("[%s] " + msg, time.strftime("%H:%M:%S"), *args)
    sys.stdout.flush()


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_unique_edges():
    df = pd.read_csv(ROOT / "tables" / "table_main01_mi_edges_complete.csv")
    edges_raw = [(r["source"], r["target"], float(r["MI"])) for _, r in df.iterrows()]
    edges_raw.sort(key=lambda x: x[2], reverse=True)
    seen, uniq = set(), []
    for s1, s2, mi in edges_raw:
        p = tuple(sorted([s1, s2]))
        if p not in seen:
            seen.add(p)
            uniq.append((p[0], p[1], mi))
    return uniq


def load_edge_csv_as_unique(path: Path):
    df = pd.read_csv(path)
    edges = [(r["source"], r["target"], float(r["MI"])) for _, r in df.iterrows()]
    edges.sort(key=lambda x: x[2], reverse=True)
    seen, uniq = set(), []
    for s1, s2, mi in edges:
        p = tuple(sorted([s1, s2]))
        if p not in seen:
            seen.add(p)
            uniq.append((p[0], p[1], mi))
    return uniq


_BATCH_MEANS: np.ndarray | None = None


def load_batch_means() -> np.ndarray:
    """Per-batch sensor means — identical to sensor_mi_network.py."""
    global _BATCH_MEANS
    if _BATCH_MEANS is None:
        process = load_krka_process()
        bm = process.groupby("batch")[SENSOR_NAMES].mean()
        _BATCH_MEANS = bm.values.astype(np.float64)
    return _BATCH_MEANS


def _init_worker(means: np.ndarray) -> None:
    global _BATCH_MEANS
    _BATCH_MEANS = means


def compute_mi_batch(row_idx: np.ndarray) -> dict:
    """Batch-mean MI for all 66 sensor pairs (submitted-network estimator)."""
    X = _BATCH_MEANS[row_idx]
    mi_vals = {}
    for ki in range(N_SENSORS):
        x = X[:, ki]
        for kj in range(ki + 1, N_SENSORS):
            m = mutual_info_regression(
                x.reshape(-1, 1), X[:, kj],
                n_neighbors=K_NEIGHBORS_MI, random_state=RANDOM_SEED,
            )
            mi_vals[(SENSOR_NAMES[ki], SENSOR_NAMES[kj])] = float(m[0])
    return mi_vals


def top_n_graph(mi_vals: dict, n: int) -> nx.Graph:
    top = sorted(mi_vals.items(), key=lambda x: x[1], reverse=True)[:n]
    return build_graph([(s1, s2, mi) for (s1, s2), mi in top], nodes=SENSOR_NAMES)


# ---------------------------------------------------------------------------
# EXPERIMENT 1 (P0#2): Bridge contestability across datasets
# ---------------------------------------------------------------------------

def bridge_entropy_at_n(n, mi_edges_ranked, nodes=None):
    G = build_graph(mi_edges_ranked[: min(n, len(mi_edges_ranked))], nodes=nodes)
    if G.number_of_edges() == 0:
        return 0.0, {}
    bt = nx.betweenness_centrality(G, weight="distance")
    vals = np.array(list(bt.values()))
    if vals.sum() == 0:
        return 0.0, bt
    probs = vals / vals.sum()
    H = entropy(probs, base=2)
    H_max = np.log2(len(vals))
    H_norm = H / H_max if H_max > 0 else 0
    return float(H_norm), {k: round(v, 4) for k, v in bt.items()}


def run_experiment_1(uniq) -> dict:
    log("[EXP 1] Bridge contestability across datasets")
    datasets = {"Krka": uniq}
    comp_path = ROOT / "analysis_output" / "D_P0_mi_compression_edges.csv"
    ferm_path = ROOT / "analysis_output" / "D_P0_mi_fermentation_edges.csv"
    secom_path = ROOT / "secom_mi_edges.csv"
    if comp_path.exists():
        datasets["CompressionSim"] = load_edge_csv_as_unique(comp_path)
    if ferm_path.exists():
        datasets["FermentationSim"] = load_edge_csv_as_unique(ferm_path)
    datasets["SECOM"] = load_edge_csv_as_unique(secom_path) if secom_path.exists() else []

    results = {}
    for ds_name, ds_edges in datasets.items():
        nodes = set()
        for s1, s2, _ in ds_edges:
            nodes.update((s1, s2))
        n_nodes = len(nodes)
        max_ed = n_nodes * (n_nodes - 1) // 2
        n_ed = len(ds_edges)
        density = n_ed / max_ed if max_ed > 0 else 0
        thresholds = sorted({min(t, n_ed) for t in [10, 20, 30, 40, 50, n_ed] if min(t, n_ed) > 0})
        entries = []
        for T in thresholds:
            H, bt = bridge_entropy_at_n(T, ds_edges, nodes=nodes)
            top_b = top_node(bt) if bt else None
            entries.append({
                "threshold": T, "density": round(T / max_ed, 4) if max_ed else 0,
                "bridge_entropy_norm": round(H, 4),
                "top_bridge": top_b if top_b else "none",
                "top_bt": round(bt[top_b], 4) if top_b else 0,
            })
            log("  %-18s N=%4d density=%.4f H_norm=%.4f bridge=%s(%.3f)",
                ds_name, T, T / max_ed if max_ed else 0, H, top_b, bt.get(top_b, 0) if bt else 0)
        results[ds_name] = {
            "n_nodes": n_nodes, "n_edges": n_ed,
            "max_edges": max_ed, "density": round(density, 4),
            "entropy_across_thresholds": entries,
        }
    return results


# ---------------------------------------------------------------------------
# EXPERIMENT 2 (P1#1): Density sweep + bridge-switch trajectory
# ---------------------------------------------------------------------------

def run_experiment_2(uniq) -> tuple[dict, dict]:
    log("[EXP 2] Density sweep (13 levels) + bridge-switch trajectory")
    density_targets = np.arange(0.50, 1.01, 0.04)
    unique_edge_counts = sorted({max(1, int(d * MAX_EDGES)) for d in density_targets})

    density_sweep = {}
    for n_edges in unique_edge_counts:
        G = build_graph(uniq[: min(n_edges, len(uniq))], nodes=SENSOR_NAMES)
        bt = nx.betweenness_centrality(G, weight="distance")
        bt_sorted = sorted(bt.items(), key=lambda x: x[1], reverse=True)
        top3 = [(s, round(v, 4)) for s, v in bt_sorted[:3]]
        vals = np.array(list(bt.values()))
        probs = vals / vals.sum() if vals.sum() > 0 else vals
        H = entropy(probs, base=2)
        H_max = np.log2(len(vals))
        H_norm = float(H / H_max) if H_max > 0 else 0
        sorted_vals = np.sort(vals)
        n_v = len(sorted_vals)
        gini = (float((2 * np.sum(np.arange(1, n_v + 1) * sorted_vals)
                      - (n_v + 1) * np.sum(sorted_vals))
                      / (n_v * np.sum(sorted_vals)))
                if np.sum(sorted_vals) > 0 else 0)
        density_sweep[f"N{n_edges}"] = {
            "edges": n_edges, "density": round(n_edges / MAX_EDGES, 4),
            "bridge_entropy_norm": round(H_norm, 4),
            "bridge_gini": round(gini, 4),
            "top3_bridges": top3,
            "top_bridge": top3[0][0] if top3 and top3[0][1] > 0 else "none",
            "top_bridge_bt": top3[0][1] if top3 else 0,
        }

    # Trajectory N=1..66 with degenerate-network handling.
    trajectory = []
    prev_bridge = None
    switch_count = 0
    for n_edges in range(1, MAX_EDGES + 1):
        G = build_graph(uniq[: min(n_edges, len(uniq))], nodes=SENSOR_NAMES)
        curr = bridge_of(G)  # None when betweenness is all-zero (e.g. N=1)
        trajectory.append({"N": n_edges, "bridge": curr if curr else "none"})
        if curr is not None and prev_bridge is not None and curr != prev_bridge:
            switch_count += 1
        if curr is not None:
            prev_bridge = curr
    log("  genuine bridge identity switches (all-zero networks excluded): %d", switch_count)
    return density_sweep, {"total_switches": switch_count, "trajectory": trajectory}


# ---------------------------------------------------------------------------
# EXPERIMENT 3 (P3#1): Bootstrap sensitivity
# ---------------------------------------------------------------------------

def _boot_sensitivity_one(args):
    ratio, b, n_batches, n_sample = args
    rng = np.random.default_rng(SEED_BASE + 1000 * int(round(ratio * 1000)) + b)
    idx = rng.choice(n_batches, size=n_sample, replace=(ratio < 1.0))
    mi_boot = compute_mi_batch(idx)
    G = top_n_graph(mi_boot, 33)
    return hub_of(G), bridge_of(G)


def run_experiment_3(jobs: int, ratios: list[float]) -> dict:
    log("[EXP 3] Bootstrap sensitivity (500 resamples per ratio)")
    means = load_batch_means()
    n_batches = means.shape[0]
    N_BASE = 500
    sensitivity = _load_ckpt("exp3") or {}
    for ratio in ratios:
        t0 = time.time()
        n_sample = max(30, int(n_batches * ratio))
        hub_counts = {s: 0 for s in SENSOR_NAMES}
        bridge_counts = {s: 0 for s in SENSOR_NAMES}
        if ratio >= 1.0:
            # Full data without replacement: deterministic single evaluation.
            mi_full = compute_mi_batch(np.arange(n_batches))
            G = top_n_graph(mi_full, 33)
            hub_counts[hub_of(G)] = N_BASE
            bridge_counts[bridge_of(G)] = N_BASE
        else:
            tasks = [(ratio, b, n_batches, n_sample) for b in range(N_BASE)]
            if jobs > 1:
                with Pool(jobs, initializer=_init_worker, initargs=(means,)) as pool:
                    results = pool.map(_boot_sensitivity_one, tasks, chunksize=8)
            else:
                _init_worker(means)
                results = [_boot_sensitivity_one(t) for t in tasks]
            for hub, bridge in results:
                if hub:
                    hub_counts[hub] += 1
                if bridge:
                    bridge_counts[bridge] += 1
        hub_sorted = sorted(hub_counts.items(), key=lambda x: x[1], reverse=True)
        bridge_sorted = sorted(bridge_counts.items(), key=lambda x: x[1], reverse=True)
        sensitivity[f"ratio_{ratio:.3f}"] = {
            "n_sample": n_sample, "n_bootstrap": N_BASE,
            "tbl_fill_hub_stability": round(hub_counts.get("tbl_fill", 0) / N_BASE, 4),
            "tbl_fill_bridge_stability": round(bridge_counts.get("tbl_fill", 0) / N_BASE, 4),
            "top3_hubs": [(s, round(c / N_BASE, 4)) for s, c in hub_sorted[:3] if c > 0],
            "top3_bridges": [(s, round(c / N_BASE, 4)) for s, c in bridge_sorted[:3] if c > 0],
        }
        _save_ckpt("exp3", sensitivity)  # persist after each ratio
        log("  ratio=%.3f n=%d tbl_fill hub=%.1f%% bridge=%.1f%% (%.0fs)",
            ratio, n_sample,
            hub_counts.get("tbl_fill", 0) / N_BASE * 100,
            bridge_counts.get("tbl_fill", 0) / N_BASE * 100,
            time.time() - t0)
    return sensitivity


# ---------------------------------------------------------------------------
# EXPERIMENT 4 (P2#2): Multi-centrality bootstrap
# ---------------------------------------------------------------------------

def _boot_centrality_one(b):
    rng = np.random.default_rng(SEED_BASE + 500_000 + b)
    n_batches = _BATCH_MEANS.shape[0]
    idx = rng.choice(n_batches, size=n_batches, replace=True)
    mi_boot = compute_mi_batch(idx)
    G = top_n_graph(mi_boot, 33)
    if G.number_of_edges() < 2:
        return None
    out = {}
    out["degree_weighted"] = top_node(dict(G.degree(weight="strength")))
    out["betweenness"] = top_node(nx.betweenness_centrality(G, weight="distance"))
    try:
        out["eigenvector"] = top_node(nx.eigenvector_centrality(G, weight="strength", max_iter=500, tol=1e-5))
    except Exception:
        out["eigenvector"] = None
    try:
        out["pagerank"] = top_node(nx.pagerank(G, weight="strength", alpha=0.85))
    except Exception:
        out["pagerank"] = None
    return out


def run_experiment_4(jobs: int) -> dict:
    log("[EXP 4] Multi-centrality bootstrap (200 resamples)")
    means = load_batch_means()
    N_MC = 200
    measures = ["degree_weighted", "betweenness", "eigenvector", "pagerank"]
    counts = {m: {s: 0 for s in SENSOR_NAMES} for m in measures}
    if jobs > 1:
        with Pool(jobs, initializer=_init_worker, initargs=(means,)) as pool:
            results = pool.map(_boot_centrality_one, range(N_MC), chunksize=4)
    else:
        _init_worker(means)
        results = [_boot_centrality_one(b) for b in range(N_MC)]
    valid = 0
    for res in results:
        if res is None:
            continue
        valid += 1
        for m in measures:
            if res[m]:
                counts[m][res[m]] += 1
    multi = {}
    for m in measures:
        ranked = sorted(counts[m].items(), key=lambda x: x[1], reverse=True)
        multi[m] = {
            "valid_samples": valid,
            "top5_stability": [(s, round(c / valid, 4)) for s, c in ranked[:5] if c > 0],
            "tbl_fill_stability": round(counts[m].get("tbl_fill", 0) / valid, 4),
            "produced_stability": round(counts[m].get("produced", 0) / valid, 4),
        }
        log("  %-16s top=%s(%.1f%%) tbl_fill=%.1f%% produced=%.1f%%", m,
            ranked[0][0], ranked[0][1] / valid * 100,
            counts[m].get("tbl_fill", 0) / valid * 100,
            counts[m].get("produced", 0) / valid * 100)
    return multi


# ---------------------------------------------------------------------------
# Driver with per-stage checkpoints
# ---------------------------------------------------------------------------

def _save_ckpt(name: str, data) -> None:
    CKPT_DIR.mkdir(exist_ok=True)
    (CKPT_DIR / f"{name}.json").write_text(json.dumps(data, indent=2), encoding="utf-8")


def _load_ckpt(name: str):
    p = CKPT_DIR / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=1, help="worker processes for bootstrap stages")
    parser.add_argument("--stages", default="exp1,exp2,exp3,exp4")
    parser.add_argument("--ratios", default="0.5,0.632,0.8,0.9,1.0",
                        help="comma-separated exp3 ratios to (re)run; completed ratios load from checkpoint")
    args = parser.parse_args()
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    ratios = [float(x) for x in args.ratios.split(",") if x.strip()]

    log("=" * 60)
    log("PharmaMI Network Analysis v3 (unified MI estimator, strength/distance separation)")
    log("=" * 60)
    uniq = load_unique_edges()
    log("Loaded %d unique undirected edges", len(uniq))

    if "exp1" in stages:
        _save_ckpt("exp1", run_experiment_1(uniq))
    if "exp2" in stages:
        sweep, switches = run_experiment_2(uniq)
        _save_ckpt("exp2", {"density_sweep": sweep, "bridge_switches": switches})
    if "exp3" in stages:
        _save_ckpt("exp3", run_experiment_3(args.jobs, ratios))
    if "exp4" in stages:
        _save_ckpt("exp4", run_experiment_4(args.jobs))

    # Merge all available checkpoints into the final JSON.
    exp1 = _load_ckpt("exp1")
    exp2 = _load_ckpt("exp2")
    exp3 = _load_ckpt("exp3")
    exp4 = _load_ckpt("exp4")
    if all(x is not None for x in (exp1, exp2, exp3, exp4)):
        output = {
            "experiment_1_bridge_contestability": exp1,
            "experiment_2_density_sweep": exp2["density_sweep"],
            "experiment_2_bridge_switches": exp2["bridge_switches"],
            "experiment_3_bootstrap_sensitivity": exp3,
            "experiment_4_multi_centrality": exp4,
        }
        OUT_JSON.write_text(json.dumps(output, indent=2), encoding="utf-8")
        log("Results saved to: %s", OUT_JSON)
    else:
        missing = [n for n, x in [("exp1", exp1), ("exp2", exp2), ("exp3", exp3), ("exp4", exp4)] if x is None]
        log("Checkpoints incomplete (%s missing); final JSON not written", ", ".join(missing))
    log("DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
