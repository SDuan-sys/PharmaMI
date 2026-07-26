#!/usr/bin/env python3
"""Reviewer Response R2: Supplementary statistical analyses — v3.

1. ADF stationarity test for Granger causality
2. MI k-neighbor sensitivity (k=3,5,10)
3. Bhattacharyya coefficient for domain overlap (requires external sim data)
4. Bridge switch permutation test

v3 corrections (external review):
- k-sensitivity overlap now compares EDGE SETS; previously (edge, MI) tuples
  were intersected, so identical edges with changed MI counted as disjoint
  and the overlap was spuriously 0. k-sensitivity MI also uses the same
  pooled batch-mean estimator as the submitted network.
- Bridge-switch counting treats all-zero betweenness networks (N=1) as
  having no bridge; the first emergence is not counted as a switch. The same
  rule is applied to the permutation null.
- ADF uses all process segments of each batch (not only the first file) and
  skips zero-variance series explicitly.
- JSON output is strict-JSON safe (no NaN literals).

Outputs: results/statistics.json

Usage: python code/exp_statistics.py [--max-batches N]
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import logging
import math
import sys
import time
import zipfile
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.feature_selection import mutual_info_regression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_network import (  # noqa: E402
    K_NEIGHBORS_MI,
    RANDOM_SEED,
    bridge_of,
    build_graph,
    load_batch_means,
)
from config import SENSOR_NAMES  # noqa: E402

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results"
OUT_DIR.mkdir(exist_ok=True)
OUT_JSON = OUT_DIR / "statistics.json"
N_SENSORS = 12


def log(msg: str, *args) -> None:
    logger.info("[%s] " + msg, time.strftime("%H:%M:%S"), *args)
    sys.stdout.flush()


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_batch_sequences() -> dict:
    """All process segments per batch: {batch_id: [array(rows, 12), ...]}."""
    sequences = {}
    with zipfile.ZipFile(ROOT / "data" / "krka" / "Process.zip") as zf:
        for name in sorted(x for x in zf.namelist() if "Process/" in x and x.endswith(".csv")):
            dfp = pd.read_csv(zf.open(name), sep=";")
            for bid in sorted(dfp["batch"].unique()):
                bdf = dfp[dfp["batch"] == bid][SENSOR_NAMES].values.astype(np.float32)
                sequences.setdefault(bid, []).append(bdf)
    return sequences


# ---------------------------------------------------------------------------
# 1. ADF stationarity
# ---------------------------------------------------------------------------

def run_adf(sequences, max_batches: int | None) -> tuple[dict, float, str]:
    from statsmodels.tsa.stattools import adfuller

    all_bids = sorted(sequences.keys())
    if max_batches and len(all_bids) > max_batches:
        # Evenly spaced subsample spanning the full production period.
        sel = np.linspace(0, len(all_bids) - 1, max_batches).round().astype(int)
        bids = [all_bids[i] for i in sorted(set(sel))]
        sampling = f"evenly spaced {len(bids)} of {len(all_bids)} batches"
    else:
        bids = all_bids
        sampling = f"all {len(all_bids)} batches"
    log("[1/4] ADF stationarity (maxlag=2) on %s", sampling)

    adf_results = {}
    for si, sname in enumerate(SENSOR_NAMES):
        pvals = []
        stationary = 0
        for bid in bids:
            ts = np.vstack(sequences[bid])[:, si].astype(np.float64)
            ts = ts[~np.isnan(ts)]
            if ts.size < 20 or np.std(ts) < 1e-9:
                continue  # zero-variance or too-short series: ADF undefined
            try:
                pv = float(adfuller(ts, maxlag=2, autolag=None)[1])
            except Exception:
                continue
            if math.isnan(pv):
                continue
            pvals.append(pv)
            if pv < 0.05:
                stationary += 1
        if pvals:
            adf_results[sname] = {
                "n_tested": len(pvals),
                "pct_stationary": round(stationary / len(pvals) * 100, 1),
                "median_p": round(float(np.median(pvals)), 4),
            }
            log("  %-12s %d/%d stationary (%.0f%%) median p=%.4f",
                sname, stationary, len(pvals),
                stationary / len(pvals) * 100, np.median(pvals))

    total_tested = sum(v["n_tested"] for v in adf_results.values())
    overall = (sum(v["pct_stationary"] * v["n_tested"] for v in adf_results.values()) / total_tested
               if total_tested else 0.0)
    overall = round(overall, 1)
    log("  Overall stationary: %.1f%% (n=%d)", overall, total_tested)
    return adf_results, overall, sampling


# ---------------------------------------------------------------------------
# 2. MI k-neighbor sensitivity (edge-SET overlap, pooled batch means)
# ---------------------------------------------------------------------------

def run_k_sensitivity() -> dict:
    log("[2/4] MI k-neighbor sensitivity (edge-set overlap, batch-mean estimator)")
    bm = load_batch_means()

    def mi_pairs(k):
        vals = {}
        for ki in range(N_SENSORS):
            x = bm[:, ki]
            for kj in range(ki + 1, N_SENSORS):
                m = mutual_info_regression(x.reshape(-1, 1), bm[:, kj],
                                           n_neighbors=k, random_state=RANDOM_SEED)
                vals[(SENSOR_NAMES[ki], SENSOR_NAMES[kj])] = float(m[0])
        return vals

    k_results = {}
    k3_edges = None
    k3_vec = None
    for kval in [3, 5, 10]:
        mi_all = mi_pairs(kval)
        top33 = sorted(mi_all.items(), key=lambda x: x[1], reverse=True)[:33]
        edge_set = {tuple(sorted(e)) for e, _ in top33}
        top_edge, top_mi = top33[0]
        entry = {
            "top_edge": f"{top_edge[0]}--{top_edge[1]}",
            "top_MI": round(top_mi, 4),
            "cutoff_MI": round(top33[-1][1], 4),
        }
        if kval == 3:
            k3_edges = edge_set
            k3_vec = mi_all
        else:
            entry["overlap_with_k3"] = round(len(edge_set & k3_edges) / 33, 4)
            keys = sorted(k3_vec)
            a3 = [k3_vec[k] for k in keys]
            ak = [mi_all[k] for k in keys]
            entry["pearson_r_with_k3"] = round(float(pearsonr(ak, a3)[0]), 4)
            entry["spearman_r_with_k3"] = round(float(spearmanr(ak, a3)[0]), 4)
            log("  k=%d: top=%s(%.4f) edge-set overlap with k=3: %.0f%%; Pearson r=%.4f, Spearman r=%.4f",
                kval, entry["top_edge"], top_mi, entry["overlap_with_k3"] * 100,
                entry["pearson_r_with_k3"], entry["spearman_r_with_k3"])
        k_results[f"k{kval}"] = entry
    return k_results


# ---------------------------------------------------------------------------
# 3. Bhattacharyya (requires external simulation raw data)
# ---------------------------------------------------------------------------

def run_bhattacharyya(sequences) -> tuple[dict, float | None, str]:
    sim_dir = ROOT / "data" / "simulation"
    sim_batches = []
    for i in range(1, 26):
        path = sim_dir / f"{i}.csv"
        if not path.exists():
            break
        df = pd.read_csv(path, sep=";")
        arr = np.nan_to_num(df[SENSOR_NAMES].values.astype(np.float32), nan=0.0)
        sim_batches.append(arr.mean(0))
    if not sim_batches:
        status = ("not computed: simulation raw data are not redistributed in this package; "
                  "Table S18 values originate from the original analysis run with the external dataset")
        log("[3/4] Bhattacharyya: %s", status)
        return {}, None, status

    all_bids = sorted(sequences.keys())
    X_sim = np.array(sim_batches)
    X_real = np.array([np.nan_to_num(np.vstack(sequences[b]).mean(0), nan=0.0) for b in all_bids])
    X_all = np.vstack([X_sim, X_real])
    mu, std = X_all.mean(0), X_all.std(0) + 1e-8
    X_sim_s = (X_sim - mu) / std
    X_real_s = (X_real - mu) / std

    results, bc_values = {}, []
    for si, sname in enumerate(SENSOR_NAMES):
        mu_s, mu_r = X_sim_s[:, si].mean(), X_real_s[:, si].mean()
        var_s, var_r = X_sim_s[:, si].var(), X_real_s[:, si].var()
        bc = (0.25 * np.log(0.25 * (var_s / var_r + var_r / var_s + 2))
              + 0.25 * ((mu_s - mu_r) ** 2) / (var_s + var_r))
        coeff = float(np.exp(-bc))
        bc_values.append(coeff)
        results[sname] = round(coeff, 4)
    return results, round(float(np.mean(bc_values)), 4), "computed"


# ---------------------------------------------------------------------------
# 4. Bridge-switch permutation test (degenerate-aware counting)
# ---------------------------------------------------------------------------

def count_switches(mi_list) -> int:
    """Count genuine bridge identity switches across N=1..66.

    Networks with all-zero betweenness have no bridge; emergence of the
    first non-degenerate bridge is not counted as a switch.
    """
    prev = None
    switches = 0
    for N in range(1, min(67, len(mi_list) + 1)):
        G = build_graph(mi_list[:N])
        curr = bridge_of(G)
        if curr is not None and prev is not None and curr != prev:
            switches += 1
        if curr is not None:
            prev = curr
    return switches


def run_switch_permutation() -> dict:
    log("[4/4] Bridge switch permutation test (1,000 iterations, edge-weight shuffling)")
    df = pd.read_csv(ROOT / "tables" / "table_main01_mi_edges_complete.csv")
    edges_raw = [(r["source"], r["target"], float(r["MI"])) for _, r in df.iterrows()]
    edges_raw.sort(key=lambda x: x[2], reverse=True)
    seen, uniq = set(), []
    for s1, s2, mi in edges_raw:
        p = tuple(sorted([s1, s2]))
        if p not in seen:
            seen.add(p)
            uniq.append((p[0], p[1], mi))

    observed = count_switches(uniq)
    log("  Observed genuine switches: %d", observed)

    np.random.seed(RANDOM_SEED)
    perm_switches = []
    t0 = time.time()
    for p in range(1000):
        shuffled_mi = np.random.permutation([e[2] for e in uniq])
        shuffled_edges = [(uniq[i][0], uniq[i][1], shuffled_mi[i]) for i in range(len(uniq))]
        shuffled_edges.sort(key=lambda x: x[2], reverse=True)
        perm_switches.append(count_switches(shuffled_edges))
        if (p + 1) % 250 == 0:
            log("    perm %d/1000 (%.0fs)", p + 1, time.time() - t0)

    perm_switches = np.array(perm_switches)
    p_upper = float((perm_switches >= observed).mean())
    p_lower = float((perm_switches <= observed).mean())
    result = {
        "observed_switches": int(observed),
        "n_permutations": 1000,
        "perm_mean": round(float(perm_switches.mean()), 1),
        "perm_95ci": [int(np.percentile(perm_switches, 2.5)), int(np.percentile(perm_switches, 97.5))],
        "p_value_upper": round(p_upper, 4),
        "p_value_lower": round(p_lower, 4),
        "p_value": round(p_lower, 4),
        "tie_rule": "all-zero betweenness networks have no bridge; emergence is not a switch",
    }
    log("  Null mean=%.1f CI=%s lower-tail p=%.4f upper-tail p=%.4f",
        result["perm_mean"], result["perm_95ci"], p_lower, p_upper)
    return result


# ---------------------------------------------------------------------------
# JSON-safe serializer
# ---------------------------------------------------------------------------

def make_json_safe(obj):
    if isinstance(obj, dict):
        return {k: make_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [make_json_safe(v) for v in obj]
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    if isinstance(obj, np.floating):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-batches", type=int, default=200,
                        help="batches for the ADF scan (default: 200 evenly spaced; 0 = all 1,005)")
    args = parser.parse_args()

    log("=" * 60)
    log("R2 Reviewer Response: Supplementary Statistical Analyses v3")
    log("=" * 60)

    sequences = load_batch_sequences()
    log("%d batches loaded", len(sequences))

    adf_results, overall_stationary, adf_sampling = run_adf(sequences, args.max_batches)
    k_results = run_k_sensitivity()
    bhatt_results, mean_bc, bhatt_status = run_bhattacharyya(sequences)
    switch_result = run_switch_permutation()

    output = {
        "1_adf_stationarity": adf_results,
        "1_overall_stationary_pct": overall_stationary,
        "1_method": f"adfuller(maxlag=2) on all process segments per batch; zero-variance/short series skipped; sampling: {adf_sampling}",
        "2_mi_k_sensitivity": k_results,
        "2_method": "batch-mean MI identical to the submitted network; overlap = top-33 EDGE-SET intersection with k=3",
        "3_bhattacharyya": bhatt_results,
        "3_mean_bc": mean_bc,
        "3_status": bhatt_status,
        "4_bridge_permutation": switch_result,
        "4_interpretation": "lower-tail p<0.05 would indicate fewer switches than random edge-weight noise (unusual stability); p>0.05 means the switch count is consistent with noise",
    }
    OUT_JSON.write_text(json.dumps(make_json_safe(output), indent=2), encoding="utf-8")
    log("Results saved to: %s", OUT_JSON)
    log("DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
