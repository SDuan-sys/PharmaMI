#!/usr/bin/env python3
"""Domain Randomization: Multiple independent runs for stability.

Runs N independent trials of the full domain-randomization pipeline,
each with different master seeds, then reports aggregate statistics.

Outputs: results/domain_rand_multi.json
"""
import sys, os, time, zipfile, json
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.optim as optim
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from torch.utils.data import DataLoader, TensorDataset
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
CODE_PRO_DIR = ROOT / "code"
SIM_DIR     = ROOT / "data" / "simulation"
PROCESS_ZIP = ROOT / "data" / "krka" / "Process.zip"
LAB_CSV     = ROOT / "data" / "krka" / "Laboratory.csv"
OUT_JSON    = ROOT / "results" / "domain_rand_multi.json"

sys.path.insert(0, str(CODE_PRO_DIR))
from config import SENSOR_NAMES, AE_LEARNING_RATE

N_SENSORS = 12
SIM_EPOCH = 40
FT_EPOCH  = 30
DEVICE = torch.device("cpu")
N_RUNS = 20  # Number of independent runs


class AE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder    = nn.Sequential(nn.Linear(N_SENSORS, 8), nn.ReLU(), nn.Linear(8, 4))
        self.decoder    = nn.Sequential(nn.Linear(4, 8),      nn.ReLU(), nn.Linear(8, N_SENSORS))
        self.classifier = nn.Sequential(nn.Linear(4, 4),      nn.ReLU(), nn.Linear(4, 1))
    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z), z, self.classifier(z)
    def encode(self, x):
        return self.encoder(x)


def load_simulation(max_windows=400):
    windows = []
    for i in range(1, 26):
        path = os.path.join(SIM_DIR, f"{i}.csv")
        if not os.path.exists(path):
            break
        df = pd.read_csv(path, sep=";")
        arr = np.nan_to_num(df[SENSOR_NAMES].values.astype(np.float32), nan=0.0)
        for j in range(0, len(arr) - 100, 50):
            if len(arr[j:j+100]) == 100:
                windows.append(arr[j:j+100])
        if len(windows) >= max_windows:
            break
    return windows


def load_real():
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
    bf = np.nan_to_num(np.array([np.nan_to_num(batch_data[bid].mean(0), nan=0.0) for bid in batch_ids]), nan=0.0).astype(np.float32)
    return batch_ids, bf


def load_labels(batch_ids):
    lab = pd.read_csv(LAB_CSV, sep=";")
    lab_dict = {int(row["batch"]): int(float(row["impurities_total"]) > 0.15) for _, row in lab.iterrows()}
    return np.array([lab_dict.get(b, 0) for b in batch_ids])


def augment_windows(windows, sim_std, seed):
    """Full domain randomization: noise + bias + stretch."""
    np.random.seed(seed)
    aug = []
    for win in windows:
        w = win.copy().astype(np.float32)
        # noise 15%
        noise_scale = sim_std * 0.15
        w += np.random.randn(*w.shape) * noise_scale
        # bias 10%
        bias = np.random.uniform(-0.10, 0.10, N_SENSORS) * sim_std
        w += bias
        # stretch
        stretch = np.random.uniform(0.8, 1.2)
        n_orig = len(w)
        n_new  = int(n_orig * stretch)
        if stretch != 1.0 and n_new >= 2:
            idx_old, idx_new = np.linspace(0, n_orig-1, n_orig), np.linspace(0, n_orig-1, n_new)
            ws = np.zeros((n_new, N_SENSORS), dtype=np.float32)
            for c in range(N_SENSORS):
                ws[:, c] = np.interp(idx_new, idx_old, w[:, c])
            if n_new >= 100:
                step = n_new / 100.0
                w = np.zeros((100, N_SENSORS), dtype=np.float32)
                for c in range(N_SENSORS):
                    for k in range(100):
                        w[k, c] = ws[min(int(k * step), n_new - 1), c]
            elif n_new >= 50:
                wp = np.zeros((100, N_SENSORS), dtype=np.float32)
                wp[:n_new] = ws; wp[n_new:] = ws[-1]
                w = wp
        aug.append(w)
    return aug


def train_fold(model, X_sim, X_real_tr, y_tr, X_real_te, y_te, seed):
    """Train one fold with fixed random seed for reproducibility."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    opt = optim.Adam(model.parameters(), lr=AE_LEARNING_RATE)
    loader = DataLoader(TensorDataset(X_sim), batch_size=64, shuffle=True)
    for _ in range(SIM_EPOCH):
        for (b,) in loader:
            opt.zero_grad()
            r, _, _ = model(b)
            nn.MSELoss()(r, b).backward()
            opt.step()

    for p in model.encoder.parameters():
        p.requires_grad = False
    opt_ft = optim.Adam(model.classifier.parameters(), lr=AE_LEARNING_RATE)
    ft_loader = DataLoader(TensorDataset(X_real_tr, torch.FloatTensor(y_tr)), batch_size=32, shuffle=True)
    for _ in range(FT_EPOCH):
        for bx, by in ft_loader:
            opt_ft.zero_grad()
            z = model.encode(bx)
            p = model.classifier(z).squeeze()
            nn.BCEWithLogitsLoss()(p, by).backward()
            torch.nn.utils.clip_grad_norm_(model.classifier.parameters(), 1.0)
            opt_ft.step()

    with torch.no_grad():
        logits = model.classifier(model.encode(X_real_te)).squeeze().cpu().numpy()
        proba  = 1.0 / (1.0 + np.exp(-np.clip(logits, -50, 50)))
    return roc_auc_score(y_te, proba)


def run_one_trial(sim_windows, sim_flat, sim_mean, sim_std, X_real, y_labels, splits, master_seed):
    """Run one complete trial (baseline + 3 DR seeds) with a given master seed."""
    torch.manual_seed(master_seed)
    np.random.seed(master_seed)
    
    X_sim_base = torch.FloatTensor((sim_flat - sim_mean) / sim_std)
    
    # Baseline (no DR)
    baseline_folds = []
    for fi, (tr_idx, te_idx) in enumerate(splits):
        model = AE().to(DEVICE)
        auc = train_fold(model, X_sim_base,
                         X_real[tr_idx], y_labels[tr_idx],
                         X_real[te_idx], y_labels[te_idx], 
                         seed=master_seed * 1000 + 100 + fi)
        baseline_folds.append(round(auc, 4))
    
    baseline_mean = np.mean(baseline_folds)
    
    # DR runs (3 seeds)
    dr_means = []
    for dr_i in range(3):
        dr_seed = master_seed * 1000 + 500 + dr_i
        aug_windows = augment_windows(sim_windows, sim_std, dr_seed)
        aug_flat = np.vstack(aug_windows)
        X_sim_aug = torch.FloatTensor((aug_flat - sim_mean) / sim_std)
        
        fold_aucs = []
        for fi, (tr_idx, te_idx) in enumerate(splits):
            model = AE().to(DEVICE)
            auc = train_fold(model, X_sim_aug,
                             X_real[tr_idx], y_labels[tr_idx],
                             X_real[te_idx], y_labels[te_idx], 
                             seed=master_seed * 1000 + 200 + dr_i * 10 + fi)
            fold_aucs.append(round(auc, 4))
        
        dr_means.append(np.mean(fold_aucs))
    
    dr_overall_mean = np.mean(dr_means)
    dr_delta = dr_overall_mean - baseline_mean
    
    return baseline_mean, dr_overall_mean, dr_delta, baseline_folds


# ===== MAIN =====
logger.info("=" * 60)
logger.info(f"Domain Randomization: {N_RUNS} Independent Runs")
logger.info("=" * 60)

sim_windows = load_simulation()
sim_flat    = np.vstack(sim_windows)
sim_mean    = sim_flat.mean(0)
sim_std     = sim_flat.std(0) + 1e-6
logger.info(f"Sim: {len(sim_windows)} windows, std range [{sim_std.min():.4f}, {sim_std.max():.4f}]")

batch_ids, bf = load_real()
y_labels = load_labels(batch_ids)
X_real   = torch.FloatTensor((bf - sim_mean) / sim_std)
logger.info(f"Krka: {len(batch_ids)} batches, pos_rate={y_labels.mean():.3f}")

tscv   = TimeSeriesSplit(n_splits=5)
splits = list(tscv.split(np.arange(len(batch_ids))))

all_baselines = []
all_dr_overalls = []
all_dr_deltas = []
all_baseline_folds = []

for run in range(1, N_RUNS + 1):
    logger.info(f"\n--- Run {run}/{N_RUNS} (master_seed={run}) ---")
    baseline, dr, delta, bl_folds = run_one_trial(
        sim_windows, sim_flat, sim_mean, sim_std, X_real, y_labels, splits, master_seed=run
    )
    
    all_baselines.append(baseline)
    all_dr_overalls.append(dr)
    all_dr_deltas.append(delta)
    all_baseline_folds.append(bl_folds)
    
    logger.info(f"  Baseline: {baseline:.4f} (folds: {bl_folds})")
    logger.info(f"  DR overall: {dr:.4f}")
    logger.info(f"  Delta: {delta:+.4f}")

# Summary statistics
bl_arr = np.array(all_baselines)
dr_arr = np.array(all_dr_overalls)
delta_arr = np.array(all_dr_deltas)

logger.info(f"\n{'='*60}")
logger.info("FINAL SUMMARY ACROSS ALL RUNS")
logger.info(f"{'='*60}")

logger.info(f"\nBaseline (no DR):")
logger.info(f"  Values: {[round(v, 4) for v in all_baselines]}")
logger.info(f"  Mean: {bl_arr.mean():.4f} ± {bl_arr.std(ddof=1):.4f}")
logger.info(f"  Range: [{bl_arr.min():.4f}, {bl_arr.max():.4f}]")

logger.info(f"\nDR overall:")
logger.info(f"  Values: {[round(v, 4) for v in all_dr_overalls]}")
logger.info(f"  Mean: {dr_arr.mean():.4f} ± {dr_arr.std(ddof=1):.4f}")
logger.info(f"  Range: [{dr_arr.min():.4f}, {dr_arr.max():.4f}]")

logger.info(f"\nDelta (DR - Baseline):")
logger.info(f"  Values: {[round(v, 4) for v in all_dr_deltas]}")
logger.info(f"  Mean: {delta_arr.mean():+.4f} ± {delta_arr.std(ddof=1):.4f}")
logger.info(f"  Range: [{delta_arr.min():+.4f}, {delta_arr.max():+.4f}]")

# Per-fold statistics across runs
fold_arr = np.array(all_baseline_folds)
logger.info(f"\nPer-fold baseline statistics across {N_RUNS} runs:")
for fi in range(5):
    fold_vals = fold_arr[:, fi]
    logger.info(f"  Fold {fi+1}: {fold_vals.mean():.4f} ± {fold_vals.std(ddof=1):.4f}  range=[{fold_vals.min():.4f}, {fold_vals.max():.4f}]")

# Save summary
summary = {
    "n_runs": N_RUNS,
    "baseline": {
        "values": [round(v, 4) for v in all_baselines],
        "per_fold": [[round(v, 4) for v in folds] for folds in all_baseline_folds],
        "mean": round(float(bl_arr.mean()), 4),
        "std": round(float(bl_arr.std(ddof=1)), 4),
        "min": round(float(bl_arr.min()), 4),
        "max": round(float(bl_arr.max()), 4)
    },
    "dr_overall": {
        "values": [round(v, 4) for v in all_dr_overalls],
        "mean": round(float(dr_arr.mean()), 4),
        "std": round(float(dr_arr.std(ddof=1)), 4),
        "min": round(float(dr_arr.min()), 4),
        "max": round(float(dr_arr.max()), 4)
    },
    "delta": {
        "values": [round(v, 4) for v in all_dr_deltas],
        "mean": round(float(delta_arr.mean()), 4),
        "std": round(float(delta_arr.std(ddof=1)), 4),
        "min": round(float(delta_arr.min()), 4),
        "max": round(float(delta_arr.max()), 4)
    }
}

with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

logger.info(f"\nResults saved to: {OUT_JSON}")
