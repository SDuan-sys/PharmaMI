#!/usr/bin/env python3
"""Cpk bootstrap stability analysis for sensor aging vulnerability.

Analyzes how many batches are needed for Cpk estimates to converge,
providing minimum batch count recommendations for process capability
monitoring in pharmaceutical manufacturing.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import (
    DATA_SIM,
    OUTPUT_ROOT,
    SENSOR_NAMES,
    ensure_output_dir,
    logger,
)

N_BOOTSTRAP = 500
USL_FACTOR = 1.5
LSL_FACTOR = 0.5
N_SENSORS = len(SENSOR_NAMES)

def _load_sensor_data(
    sim_dir: str = str(DATA_SIM),
    n_files: int = 25,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Load all sensor data from simulation files.

    Args:
        sim_dir: Path to sensor data directory.
        n_files: Number of files to load (1..n_files).

    Returns:
        Dict mapping filename to dict of sensor_name -> array.
    """
    import pathlib

    all_data: Dict[str, Dict[str, np.ndarray]] = {}
    for i in range(1, n_files + 1):
        fpath = pathlib.Path(sim_dir) / f"{i}.csv"
        if fpath.exists():
            df = pd.read_csv(fpath, sep=";")
            all_data[f"{i}.csv"] = {
                s: df[s].values.astype(float) for s in SENSOR_NAMES
            }
    return all_data

def _compute_per_batch_cpk(
    all_data: Dict[str, Dict[str, np.ndarray]],
) -> Dict[str, Dict[str, float]]:
    """Compute per-batch per-sensor Cpk values.

    Removes first 20% as warm-up. Cpk = min(CPU, CPL) where
    USL = mean * USL_FACTOR, LSL = mean * LSL_FACTOR.

    Args:
        all_data: Dict of filename -> {sensor: values}.

    Returns:
        Dict of filename -> {sensor: cpk}.
    """
    batch_cpk: Dict[str, Dict[str, float]] = {}
    for fname in sorted(all_data.keys()):
        batch_cpk[fname] = {}
        for s in SENSOR_NAMES:
            vals = all_data[fname][s].copy()
            warmup = len(vals) // 5
            vals = vals[warmup:]
            if len(vals) < 10:
                batch_cpk[fname][s] = float("nan")
                continue
            mean = np.mean(vals)
            std = np.std(vals, ddof=1)
            if std == 0:
                batch_cpk[fname][s] = float("inf")
                continue
            usl = mean * USL_FACTOR
            lsl = mean * LSL_FACTOR
            cpu = (usl - mean) / (3 * std)
            cpl = (mean - lsl) / (3 * std)
            batch_cpk[fname][s] = min(cpu, cpl)
    return batch_cpk

def _run_global_bootstrap(
    batch_cpk: Dict[str, Dict[str, float]],
    file_list: List[str],
) -> pd.DataFrame:
    """Bootstrap Cpk pass rates across varying batch sizes.

    Args:
        batch_cpk: Per-batch per-sensor Cpk values.
        file_list: Ordered list of filenames.

    Returns:
        DataFrame with per batch-size bootstrap statistics.
    """
    batch_sizes = list(range(2, len(file_list) + 1))
    results: List[Dict[str, object]] = []

    for n_batches in batch_sizes:
        pass_rates: List[float] = []
        for _ in range(N_BOOTSTRAP):
            sampled = np.random.choice(file_list, size=n_batches, replace=True)
            n_pass = 0
            n_total = 0
            for fname in sampled:
                for s in SENSOR_NAMES:
                    cpk = batch_cpk[fname].get(s, float("nan"))
                    if not np.isnan(cpk) and not np.isinf(cpk):
                        n_total += 1
                        if cpk >= 1.33:
                            n_pass += 1
            pass_rates.append(n_pass / n_total if n_total > 0 else 0)

        pass_arr = np.array(pass_rates)
        results.append({
            "n_batches": n_batches,
            "mean_pass_rate": round(float(pass_arr.mean()), 4),
            "ci_2_5": round(float(np.percentile(pass_arr, 2.5)), 4),
            "ci_97_5": round(float(np.percentile(pass_arr, 97.5)), 4),
            "std": round(float(pass_arr.std()), 4),
        })
        if n_batches % 5 == 0 or n_batches == 2:
            logger.info(
                "  n=%2d: pass_rate=%.3f [%.3f, %.3f]",
                n_batches,
                results[-1]["mean_pass_rate"],
                results[-1]["ci_2_5"],
                results[-1]["ci_97_5"],
            )

    return pd.DataFrame(results)

def _run_per_sensor_bootstrap(
    batch_cpk: Dict[str, Dict[str, float]],
    file_list: List[str],
) -> pd.DataFrame:
    """Bootstrap Cpk pass rates per individual sensor.

    Args:
        batch_cpk: Per-batch per-sensor Cpk values.
        file_list: Ordered list of filenames.

    Returns:
        DataFrame with per-sensor per batch-size statistics.
    """
    sensor_results: List[Dict[str, object]] = []
    for s in SENSOR_NAMES:
        for n_batches in [5, 10, 15, 20, 25]:
            pass_rates: List[float] = []
            for _ in range(N_BOOTSTRAP):
                sampled = np.random.choice(file_list, size=n_batches, replace=True)
                cpks: List[float] = []
                for fname in sampled:
                    cpk = batch_cpk[fname].get(s, float("nan"))
                    if not np.isnan(cpk) and not np.isinf(cpk):
                        cpks.append(cpk)
                if cpks:
                    pass_rates.append(sum(1 for c in cpks if c >= 1.33) / len(cpks))
                else:
                    pass_rates.append(0.0)
            pass_arr = np.array(pass_rates)
            sensor_results.append({
                "sensor": s,
                "n_batches": n_batches,
                "mean_pass_rate": round(float(pass_arr.mean()), 4),
                "ci_low": round(float(np.percentile(pass_arr, 2.5)), 4),
                "ci_high": round(float(np.percentile(pass_arr, 97.5)), 4),
                "stability": round(1.0 - float(pass_arr.std()), 4),
            })
    return pd.DataFrame(sensor_results)

def _find_convergence_batches(df_results: pd.DataFrame) -> int:
    """Find minimum batch count where CI width < 0.05.

    Args:
        df_results: Global bootstrap results.

    Returns:
        Minimum batch count for convergence.
    """
    for _, row in df_results.iterrows():
        ci_width = row["ci_97_5"] - row["ci_2_5"]
        if ci_width < 0.05:
            logger.info(
                "Cpk estimation stabilizes at n>=%d (CI width=%.4f)",
                int(row["n_batches"]),
                ci_width,
            )
            return int(row["n_batches"])
    return len(df_results)

def main() -> None:
    """Run Cpk bootstrap stability analysis across batch sizes."""
    logger.info("=" * 70)
    logger.info("Cpk Bootstrap Stability Analysis")
    logger.info("=" * 70)

    # 1. Load data
    logger.info("[1/5] Loading sensor data...")
    all_data = _load_sensor_data()
    logger.info("Loaded %d files", len(all_data))

    # 2. Compute per-batch Cpk
    logger.info("[2/5] Computing per-batch Cpk...")
    batch_cpk = _compute_per_batch_cpk(all_data)

    # 3. Global bootstrap
    logger.info("[3/5] Running bootstrap across 2-25 batches...")
    file_list = sorted(all_data.keys())
    df_global = _run_global_bootstrap(batch_cpk, file_list)

    # 4. Per-sensor bootstrap
    logger.info("[4/5] Running per-sensor bootstrap...")
    df_sensor = _run_per_sensor_bootstrap(batch_cpk, file_list)

    # 5. Find convergence
    logger.info("[5/5] Finding minimum batch count for convergence...")
    _find_convergence_batches(df_global)

    # Save
    out_dir = ensure_output_dir()
    df_global.to_csv(out_dir / "D_FIX1_cpk_bootstrap.csv", index=False)
    df_sensor.to_csv(out_dir / "D_FIX1_cpk_sensor_bootstrap.csv", index=False)
    logger.info("Results saved to %s", out_dir)

if __name__ == "__main__":
    main()
