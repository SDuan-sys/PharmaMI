#!/usr/bin/env python3
"""MI threshold bootstrap sensitivity (Reviewer Major 4) — v3.

Bootstrap hub/bridge stability at MI thresholds N=25,30,33,36,40,45,50.

v3 corrections (external review):
1. Bootstrap MI uses the SAME estimator as the submitted network (one batch
   mean per sensor, shared with exp_network.py / sensor_mi_network.py).
2. Hub uses weighted degree on MI ``strength``; bridge uses betweenness on
   inverse-MI ``distance``. Previously raw MI fed betweenness, which treats
   strong edges as long paths and produced the spurious `ejection` bridge at
   N=45–50.
3. Resampling is seeded per replicate; runs are exactly reproducible.
4. Reads the submitted top-33 edge table from ``tables/``.

Outputs: results/threshold_bootstrap.json

Usage: python code/exp_threshold_bootstrap.py [--jobs N]
"""
from __future__ import annotations

import os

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

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_network import (  # noqa: E402
    SEED_BASE,
    _init_worker,
    bridge_of,
    compute_mi_batch,
    hub_of,
    load_batch_means,
    top_n_graph,
)
from config import SENSOR_NAMES  # noqa: E402

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "results" / "threshold_bootstrap.json"
THRESHOLDS = [25, 30, 33, 36, 40, 45, 50]
N_BOOT = 200


def log(msg: str, *args) -> None:
    logger.info("[%s] " + msg, time.strftime("%H:%M:%S"), *args)
    sys.stdout.flush()


def _boot_threshold_one(args):
    T, b, n_batches = args
    rng = np.random.default_rng(SEED_BASE + 700_000 + T * 1000 + b)
    idx = rng.choice(n_batches, size=n_batches, replace=True)
    mi_boot = compute_mi_batch(idx)
    G = top_n_graph(mi_boot, T)
    if G.number_of_edges() == 0:
        return None
    return hub_of(G), bridge_of(G)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()

    log("=" * 60)
    log("MI Threshold Bootstrap Sensitivity v3 (unified estimator, inverse-MI distance)")
    log("=" * 60)
    means = load_batch_means()
    n_batches = means.shape[0]
    log("%d batches loaded", n_batches)

    results = {}
    pool = None
    if args.jobs > 1:
        pool = Pool(args.jobs, initializer=_init_worker, initargs=(means,))
    else:
        _init_worker(means)
    try:
        for T in THRESHOLDS:
            t0 = time.time()
            tasks = [(T, b, n_batches) for b in range(N_BOOT)]
            if pool is not None:
                boot = pool.map(_boot_threshold_one, tasks, chunksize=4)
            else:
                boot = [_boot_threshold_one(t) for t in tasks]

            hub_counts = {s: 0 for s in SENSOR_NAMES}
            bridge_counts = {s: 0 for s in SENSOR_NAMES}
            valid = 0
            for res in boot:
                if res is None:
                    continue
                valid += 1
                hub, bridge = res
                if hub:
                    hub_counts[hub] += 1
                if bridge:
                    bridge_counts[bridge] += 1

            hub_sorted = sorted(hub_counts.items(), key=lambda x: x[1], reverse=True)[:3]
            bridge_sorted = sorted(bridge_counts.items(), key=lambda x: x[1], reverse=True)[:3]
            results[f"N{T}"] = {
                "threshold": T,
                "density": round(T / 66, 4),
                "n_bootstrap": N_BOOT,
                "tbl_fill_hub_pct": round(hub_counts.get("tbl_fill", 0) / N_BOOT, 4),
                "tbl_fill_bridge_pct": round(bridge_counts.get("tbl_fill", 0) / N_BOOT, 4),
                "top_hubs": [(s, round(c / N_BOOT, 4)) for s, c in hub_sorted if c > 0],
                "top_bridges": [(s, round(c / N_BOOT, 4)) for s, c in bridge_sorted if c > 0],
            }
            log("N=%d: tbl_fill hub=%.1f%% bridge=%.1f%% top_bridge=%s (%.0fs)",
                T, hub_counts.get("tbl_fill", 0) / N_BOOT * 100,
                bridge_counts.get("tbl_fill", 0) / N_BOOT * 100,
                bridge_sorted[0] if bridge_sorted else None, time.time() - t0)
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    output = {
        "mi_threshold_sensitivity": results,
        "n_bootstraps_per_threshold": N_BOOT,
        "estimator": "batch-mean MI (identical to sensor_mi_network.py); hub=weighted degree on MI strength; bridge=betweenness on inverse-MI distance",
        "interpretation": "tbl_fill hub stability should be robust across thresholds 25-50 if the finding is independent of the empirical N=33 choice",
    }
    OUT_JSON.parent.mkdir(exist_ok=True)
    OUT_JSON.write_text(json.dumps(output, indent=2), encoding="utf-8")
    log("Results saved to: %s", OUT_JSON)
    return 0


if __name__ == "__main__":
    sys.exit(main())
