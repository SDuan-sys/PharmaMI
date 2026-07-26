#!/usr/bin/env python3
"""MMD Domain Gap Quantification (P2#1).
Computes Maximum Mean Discrepancy between simulation and Krka real data,
using both linear (Gaussian RBF) and polynomial kernels.
Also computes per-sensor Wasserstein distance and KL divergence.
Outputs: domain_gap.json
"""
import sys, os, time, zipfile, json
import numpy as np, pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import wasserstein_distance, entropy

from config import SENSOR_NAMES

# Project-root relative paths
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent

SIM_DIR     = ROOT / "data" / "simulation"
PROCESS_ZIP = ROOT / "data" / "krka" / "Process.zip"
OUT_JSON    = os.path.join(os.path.dirname(__file__), "..", "results", "domain_gap.json")
N_SENSORS   = 12

def log(msg):
    t = time.strftime("%H:%M:%S")
    print(f"[{t}] {msg}"); sys.stdout.flush()

log("=" * 60)
log("MMD Domain Gap Quantification")
log("=" * 60)

# ===== LOAD SIMULATION DATA =====
log("Loading simulation data...")
sim_batches = []
for i in range(1, 26):
    path = os.path.join(SIM_DIR, f"{i}.csv")
    if not os.path.exists(path):
        break
    df = pd.read_csv(path, sep=";")
    arr = np.nan_to_num(df[SENSOR_NAMES].values.astype(np.float32), nan=0.0)
    sim_batches.append(arr)
sim_all = np.vstack(sim_batches)
sim_n = len(sim_all)
log(f"  Sim: {sim_n} time points, {len(sim_batches)} batches")
# Batch-mean features for simulation
sim_batch_means = np.array([b.mean(0) for b in sim_batches])

# ===== LOAD REAL DATA =====
log("Loading Krka real data...")
batch_sequences = {}
with zipfile.ZipFile(PROCESS_ZIP) as zf:
    for n in sorted(x for x in zf.namelist() if x.endswith(".csv") and "Process/" in x):
        df = pd.read_csv(zf.open(n), sep=";")
        for bid in sorted(df["batch"].unique()):
            bdf = df[df["batch"] == bid][SENSOR_NAMES].values.astype(np.float32)
            if bid not in batch_sequences:
                batch_sequences[bid] = []
            batch_sequences[bid].append(bdf)
batch_data = {int(bid): np.nan_to_num(np.vstack(seqs), nan=0.0) for bid, seqs in batch_sequences.items()}
batch_ids  = sorted(batch_data.keys())
real_n = sum(len(batch_data[bid]) for bid in batch_ids)
log(f"  Krka: {real_n} time points, {len(batch_ids)} batches")
real_batch_means = np.array([np.nan_to_num(batch_data[bid].mean(0), nan=0.0) for bid in batch_ids])

# ===== FEATURE ALIGNMENT =====
# Use batch-mean features (both have same dimensionality)
X_sim = sim_batch_means  # (25, 12)
X_real = real_batch_means  # (1005, 12)

# Standardize to zero mean, unit variance (per-feature, pooled)
X_all = np.vstack([X_sim, X_real])
mean_all = X_all.mean(0); std_all = X_all.std(0) + 1e-8
X_sim_std = (X_sim - mean_all) / std_all
X_real_std = (X_real - mean_all) / std_all

log(f"\n  Standardized: Sim ({X_sim_std.shape[0]}, {X_sim_std.shape[1]}), Real ({X_real_std.shape[0]}, {X_real_std.shape[1]})")

# ===== MMD COMPUTATION =====
def mmd_rbf(X, Y, sigma=1.0):
    """Linear-time MMD with RBF kernel."""
    gamma = 1.0 / (2 * sigma**2)
    # Compute kernel matrices
    K_XX = np.exp(-gamma * cdist(X, X, 'sqeuclidean'))
    K_YY = np.exp(-gamma * cdist(Y, Y, 'sqeuclidean'))
    K_XY = np.exp(-gamma * cdist(X, Y, 'sqeuclidean'))
    # MMD^2 = E[K(x,x')] + E[K(y,y')] - 2E[K(x,y)]
    mmd2 = K_XX.mean() + K_YY.mean() - 2 * K_XY.mean()
    return np.sqrt(max(0, mmd2))

def mmd_linear(X, Y):
    """MMD with linear kernel."""
    K_XX = X @ X.T
    K_YY = Y @ Y.T
    K_XY = X @ Y.T
    mmd2 = K_XX.mean() + K_YY.mean() - 2 * K_XY.mean()
    return np.sqrt(max(0, mmd2))

log("\n--- MMD: RBF Kernel ---")
sigma_values = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
mmd_rbf_results = {}
for sigma in sigma_values:
    # Bootstrap to get confidence intervals
    n_boot = 100
    mmd_vals = []
    n_sim, n_real = len(X_sim_std), len(X_real_std)
    for b in range(n_boot):
        idx_sim = np.random.choice(n_sim, size=n_sim, replace=True)
        idx_real = np.random.choice(n_real, size=n_real, replace=True)
        val = mmd_rbf(X_sim_std[idx_sim], X_real_std[idx_real], sigma)
        mmd_vals.append(val)
    mu, sig = np.mean(mmd_vals), np.std(mmd_vals, ddof=1)
    mmd_rbf_results[f"sigma_{sigma}"] = {"mmd": round(mu, 6), "std": round(sig, 6), "ci_low": round(mu - 1.96*sig, 6), "ci_high": round(mu + 1.96*sig, 6)}
    log(f"  sigma={sigma:4.1f}: MMD={mu:.6f} +/- {sig:.6f}")

log("\n--- MMD: Linear Kernel ---")
mmd_lin_vals = []
for b in range(100):
    idx_sim = np.random.choice(len(X_sim_std), size=len(X_sim_std), replace=True)
    idx_real = np.random.choice(len(X_real_std), size=len(X_real_std), replace=True)
    mmd_lin_vals.append(mmd_linear(X_sim_std[idx_sim], X_real_std[idx_real]))
mmd_lin_mu = np.mean(mmd_lin_vals); mmd_lin_sig = np.std(mmd_lin_vals, ddof=1)
log(f"  Linear MMD: {mmd_lin_mu:.6f} +/- {mmd_lin_sig:.6f}")

# ===== PER-SENSOR ANALYSIS =====
log("\n--- Per-Sensor Distribution Distance ---")
per_sensor = {}
for si, sname in enumerate(SENSOR_NAMES):
    sim_s = X_sim_std[:, si]
    real_s = X_real_std[:, si]
    
    # Wasserstein distance
    w_dist = wasserstein_distance(sim_s, real_s)
    
    # KL divergence (requires histogram)
    hist_range = (min(sim_s.min(), real_s.min()), max(sim_s.max(), real_s.max()))
    sim_hist, _ = np.histogram(sim_s, bins=20, range=hist_range, density=True)
    real_hist, _ = np.histogram(real_s, bins=20, range=hist_range, density=True)
    sim_hist = sim_hist + 1e-10; real_hist = real_hist + 1e-10
    sim_hist /= sim_hist.sum(); real_hist /= real_hist.sum()
    kl_div = entropy(sim_hist, real_hist)
    
    # Jensen-Shannon divergence
    M = (sim_hist + real_hist) / 2
    js_div = (entropy(sim_hist, M) + entropy(real_hist, M)) / 2
    
    # Cohen's d effect size
    pooled_sd = np.sqrt((sim_s.var() + real_s.var()) / 2)
    cohens_d = abs(sim_s.mean() - real_s.mean()) / (pooled_sd + 1e-8)
    
    per_sensor[sname] = {
        "wasserstein": round(w_dist, 4),
        "kl_divergence": round(kl_div, 4),
        "js_divergence": round(js_div, 4),
        "cohens_d": round(cohens_d, 4),
    }
    log(f"  {sname:12s}: W={w_dist:.4f}  KL={kl_div:.4f}  JS={js_div:.4f}  d={cohens_d:.4f}")

# ===== DOMAIN OVERLAP METRIC =====
log("\n--- Domain Overlap Analysis ---")
# For each sensor, compute the overlap coefficient of the two distributions
overlap_scores = {}
for si, sname in enumerate(SENSOR_NAMES):
    sim_s = X_sim_std[:, si]
    real_s = X_real_std[:, si]
    # Overlap: fraction of real samples that fall within sim's min-max range
    sim_min, sim_max = sim_s.min(), sim_s.max()
    in_range = ((real_s >= sim_min) & (real_s <= sim_max)).mean()
    overlap_scores[sname] = float(round(float(in_range), 4))

mean_overlap = np.mean(list(overlap_scores.values()))
log(f"  Mean domain overlap: {mean_overlap:.4f}")
log(f"  Sensor overlap range: [{min(overlap_scores.values()):.4f}, {max(overlap_scores.values()):.4f}]")

# ===== SAVE =====
output = {
    "data_summary": {
        "sim_timepoints": sim_n, "sim_batches": len(sim_batches),
        "real_timepoints": real_n, "real_batches": len(batch_ids),
        "feature_dim": N_SENSORS,
    },
    "mmd_rbf": mmd_rbf_results,
    "mmd_linear": {"mmd": round(mmd_lin_mu, 6), "std": round(mmd_lin_sig, 6)},
    "per_sensor_distance": per_sensor,
    "domain_overlap": overlap_scores,
    "mean_domain_overlap": round(mean_overlap, 4),
    "interpretation": {
        "mmd_note": "MMD > 0 indicates distributional difference. Larger MMD = larger domain gap.",
        "kl_note": "KL and JS divergence measure distribution mismatch per sensor.",
        "overlap_note": "Overlap = fraction of real samples within simulation support range.",
    }
}

def convert_floats(obj):
    """Recursively convert numpy floats to Python floats."""
    if isinstance(obj, dict):
        return {k: convert_floats(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_floats(v) for v in obj]
    elif isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    elif isinstance(obj, (np.integer,)):
        return int(obj)
    return obj

output = convert_floats(output)

with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(output, f, indent=2)

log(f"\nResults saved to: {OUT_JSON}")
log("=" * 60)
log("DOMAIN GAP ANALYSIS COMPLETE")
log("=" * 60)
