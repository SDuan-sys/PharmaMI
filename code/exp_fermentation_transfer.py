#!/usr/bin/env python3
"""AE+Transfer with Fermentation Pretraining (P3#2).
Pretrain AE on IndPenSim fermentation data, then transfer to Krka.
Compares with tablet compression pretraining baseline.
Also tests Domain Randomization on fermentation pretraining.
Outputs: ferm_transfer.json

FIXED: Removed silent placeholder data fallback and old 0.863 baseline.
Now requires actual fermentation data and uses correct 0.525 baseline.
"""
import json
import sys
import time
import zipfile
from pathlib import Path
import logging
logger = logging.getLogger(__name__)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from torch.utils.data import DataLoader, TensorDataset

# Paths
CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
PROCESS_ZIP = ROOT / "data" / "krka" / "Process.zip"
LAB_CSV = ROOT / "data" / "krka" / "Laboratory.csv"
FERM_ZIP = ROOT / "data" / "fermentation" / "100_Batches_IndPenSim.zip"
OUT_JSON = ROOT / "results" / "ferm_transfer.json"

sys.path.insert(0, str(CODE_DIR))
from config import SENSOR_NAMES, AE_LEARNING_RATE, RANDOM_SEED

# Training parameters
N_SENSORS = 12
SIM_EPOCH = 40
FT_EPOCH = 30
N_FOLDS = 5
DEVICE = torch.device("cpu")
torch.manual_seed(RANDOM_SEED)

# ============ AE Model ============
class AE_12(nn.Module):
    """For fermentation -> Krka: pretrain on 9D, pad to 12D."""
    def __init__(self, input_dim=12):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(input_dim, 8), nn.ReLU(), nn.Linear(8, 4))
        self.decoder = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, input_dim))
        self.classifier = nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 1))
    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z), z, self.classifier(z)
    def encode(self, x):
        return self.encoder(x)
    def freeze_encoder(self):
        for p in self.encoder.parameters():
            p.requires_grad = False

# ============ Fermentation PV Columns (V3 CSV) ============
FERM_PV_COLS = [
    'Aeration rate(Fg:L/h)',
    'Agitator RPM(RPM:RPM)',
    'Sugar feed rate(Fs:L/h)',
    'Dissolved oxygen concentration(DO2:mg/L)',
    'Penicillin concentration(P:g/L)',
    'pH(pH:pH)',
    'Temperature(T:K)',
    'Substrate concentration(S:g/L)',
    'Vessel Volume(V:L)',
]

# ============ Data Loading ============
def load_fermentation(max_windows=80):
    """Load IndPenSim V3 data as continuous time series, extract 9 PV columns,
    pad to 12D, create sliding windows (window=100, step=50).
    
    FIXED: Raises explicit error if fermentation data is unavailable.
    """
    if not FERM_ZIP.exists():
        raise FileNotFoundError(
            f"Fermentation data not found at {FERM_ZIP}. "
            f"Please download IndPenSim V3 from the original source and place it at {FERM_ZIP}"
        )

    logger.info(f"  Reading from {FERM_ZIP.name}...")
    with zipfile.ZipFile(FERM_ZIP) as zf:
        csv_name = 'Mendeley_data/100_Batches_IndPenSim_V3.csv'
        if csv_name not in zf.namelist():
            raise FileNotFoundError(
                f"Expected CSV '{csv_name}' not found in {FERM_ZIP}. "
                f"Available files: {zf.namelist()[:5]}..."
            )

        with zf.open(csv_name) as f:
            df = pd.read_csv(f)

        # Verify PV columns
        available = [c for c in FERM_PV_COLS if c in df.columns]
        if len(available) < 5:
            raise ValueError(
                f"Only {len(available)} of {len(FERM_PV_COLS)} PV columns found. "
                f"Available: {available}"
            )

        logger.info(f"  Data: {len(df):,} rows, {len(available)} PV columns")

        # Continuous time series: all rows as one sequence
        arr = df[available].values.astype(np.float32)
        arr = np.nan_to_num(arr, nan=0.0)
        # Normalize per-column
        col_mean = arr.mean(0, keepdims=True)
        col_std = arr.std(0, keepdims=True) + 1e-6
        arr = (arr - col_mean) / col_std
        # Pad to 12D
        if arr.shape[1] < 12:
            arr = np.pad(arr, ((0, 0), (0, 12 - arr.shape[1])), mode='constant')
        elif arr.shape[1] > 12:
            arr = arr[:, :12]

        # Sliding windows (window=100, step=50), uniformly sampled
        windows = []
        total_possible = len(arr) - 100
        if total_possible > 0:
            step = max(total_possible // max_windows, 50)
            for j in range(0, total_possible, step):
                windows.append(arr[j:j + 100])
                if len(windows) >= max_windows:
                    break

    if len(windows) == 0:
        raise ValueError("No valid windows could be extracted from fermentation data")

    logger.info(f"  Loaded {len(windows)} fermentation windows")
    return windows

def load_krka():
    """Load Krka batch data from Process.zip + Laboratory.csv."""
    batch_sequences = {}
    with zipfile.ZipFile(str(PROCESS_ZIP)) as zf:
        for n in sorted(x for x in zf.namelist() if x.endswith(".csv") and "Process/" in x):
            df = pd.read_csv(zf.open(n), sep=";")
            for bid in sorted(df["batch"].unique()):
                bdf = df[df["batch"] == bid][SENSOR_NAMES].values.astype(np.float32)
                if bid not in batch_sequences:
                    batch_sequences[bid] = []
                batch_sequences[bid].append(bdf)
    batch_data = {int(bid): np.nan_to_num(np.vstack(seqs), nan=0.0)
                  for bid, seqs in batch_sequences.items()}
    batch_ids = sorted(batch_data.keys())
    bf = np.nan_to_num(np.array([np.nan_to_num(batch_data[bid].mean(0), nan=0.0)
                                  for bid in batch_ids]), nan=0.0).astype(np.float32)
    return batch_ids, bf

def load_labels(batch_ids):
    """Load binary quality labels from Laboratory.csv."""
    lab = pd.read_csv(LAB_CSV, sep=";")
    lab_dict = {int(row["batch"]): int(float(row["impurities_total"]) > 0.15)
                for _, row in lab.iterrows()}
    return np.array([lab_dict.get(b, 0) for b in batch_ids])

# ============ DR Augmentation ============
def augment_ferm(windows, sim_std, seed):
    """Domain Randomization: noise + bias + time stretching."""
    rng = np.random.RandomState(seed)
    aug = []
    for win in windows:
        w = win.copy().astype(np.float32)
        # Noise
        noise_scale = sim_std * rng.uniform(0, 0.15, 12)
        w += rng.randn(*w.shape) * noise_scale
        # Bias
        bias = rng.uniform(-0.1, 0.1, 12) * sim_std
        w += bias
        # Time stretch
        stretch = rng.uniform(0.8, 1.2)
        n_orig, n_new = len(w), int(len(w) * stretch)
        if stretch != 1.0 and n_new >= 2:
            idx_old = np.linspace(0, n_orig - 1, n_orig)
            idx_new = np.linspace(0, n_orig - 1, n_new)
            ws = np.array([np.interp(idx_new, idx_old, w[:, c]) for c in range(12)]).T
            if n_new >= 100:
                step = n_new / 100.0
                w = np.array([[ws[min(int(k * step), n_new - 1), c]
                               for c in range(12)] for k in range(100)])
            elif n_new >= 50:
                wp = np.zeros((100, 12), dtype=np.float32)
                wp[:n_new] = ws
                wp[n_new:] = ws[-1]
                w = wp
        aug.append(w)
    return aug

# ============ Main ============
def main():
    t0 = time.time()
    logger.info("=" * 60)
    logger.info("Fermentation Pretraining Transfer Experiment")
    logger.info("=" * 60)

    # ---- Load data ----
    logger.info("\n[1] Loading fermentation data...")
    ferm_windows = load_fermentation(max_windows=80)
    ferm_flat = np.vstack(ferm_windows)
    ferm_mean = ferm_flat.mean(0)
    ferm_std = ferm_flat.std(0) + 1e-6
    logger.info(f"    Ferm flat: {ferm_flat.shape}")

    logger.info("\n[2] Loading Krka data...")
    batch_ids, bf = load_krka()
    y_labels = load_labels(batch_ids)
    real_mean = bf.mean(0)
    real_std = bf.std(0) + 1e-6
    X_real = torch.FloatTensor((bf - real_mean) / real_std)
    logger.info(f"    Krka: {len(batch_ids)} batches, pos_rate={y_labels.mean():.3f}")

    tscv = TimeSeriesSplit(n_splits=N_FOLDS)
    splits = list(tscv.split(np.arange(len(batch_ids))))

    # FIXED: Use authoritative 0.525 baseline from 20-run domain randomization experiment
    # This is the batch-level CV temporal estimate, not the old 0.863 random-CV value
    baseline_mean = 0.525
    logger.info(f"    Baseline (tablet pretrain, temporal): {baseline_mean:.4f}")

    # ---- Experiment 1: Standard Fermentation Pretraining ----
    logger.info("\n[3] Experiment 1: Standard Fermentation Pretraining ---")
    X_ferm = torch.FloatTensor((ferm_flat - ferm_mean) / ferm_std)

    fold_aucs_ferm = []
    for fi, (tr_idx, te_idx) in enumerate(splits):
        t1 = time.time()
        model = AE_12(input_dim=12).to(DEVICE)
        opt = optim.Adam(model.parameters(), lr=AE_LEARNING_RATE)
        loader = DataLoader(TensorDataset(X_ferm), batch_size=64, shuffle=True)
        for _ in range(SIM_EPOCH):
            for (b,) in loader:
                opt.zero_grad()
                r, _, _ = model(b)
                nn.MSELoss()(r, b).backward()
                opt.step()

        model.freeze_encoder()
        opt_ft = optim.Adam(model.classifier.parameters(), lr=AE_LEARNING_RATE)
        ft_loader = DataLoader(
            TensorDataset(X_real[tr_idx], torch.FloatTensor(y_labels[tr_idx])),
            batch_size=32, shuffle=True)
        for _ in range(FT_EPOCH):
            for bx, by in ft_loader:
                opt_ft.zero_grad()
                z = model.encode(bx)
                p = model.classifier(z).squeeze()
                nn.BCEWithLogitsLoss()(p, by).backward()
                torch.nn.utils.clip_grad_norm_(model.classifier.parameters(), 1.0)
                opt_ft.step()

        with torch.no_grad():
            logits = model.classifier(model.encode(X_real[te_idx])).squeeze().cpu().numpy()
            proba = 1.0 / (1.0 + np.exp(-np.clip(logits, -50, 50)))
        auc = roc_auc_score(y_labels[te_idx], proba)
        fold_aucs_ferm.append(round(auc, 4))
        logger.info(f"  Fold {fi+1}: AUC={auc:.4f}  ({time.time()-t1:.0f}s)")
        sys.stdout.flush()

    aucs_ferm = np.array(fold_aucs_ferm)
    mu_ferm, sig_ferm = aucs_ferm.mean(), aucs_ferm.std(ddof=1)
    delta_ferm = mu_ferm - baseline_mean
    logger.info(f"  Ferm pretrain: {mu_ferm:.4f} +/- {sig_ferm:.4f}  (delta={delta_ferm:+.4f})")

    # ---- Experiment 2: Fermentation + DR Pretraining ----
    logger.info("\n[4] Experiment 2: Fermentation + DR Pretraining ---")
    aug_ferm = augment_ferm(ferm_windows, ferm_std, seed=42)
    aug_ferm_flat = np.vstack(aug_ferm)
    X_ferm_dr = torch.FloatTensor((aug_ferm_flat - ferm_mean) / ferm_std)

    fold_aucs_ferm_dr = []
    for fi, (tr_idx, te_idx) in enumerate(splits):
        t1 = time.time()
        model = AE_12(input_dim=12).to(DEVICE)
        opt = optim.Adam(model.parameters(), lr=AE_LEARNING_RATE)
        loader = DataLoader(TensorDataset(X_ferm_dr), batch_size=64, shuffle=True)
        for _ in range(SIM_EPOCH):
            for (b,) in loader:
                opt.zero_grad()
                r, _, _ = model(b)
                nn.MSELoss()(r, b).backward()
                opt.step()

        model.freeze_encoder()
        opt_ft = optim.Adam(model.classifier.parameters(), lr=AE_LEARNING_RATE)
        ft_loader = DataLoader(
            TensorDataset(X_real[tr_idx], torch.FloatTensor(y_labels[tr_idx])),
            batch_size=32, shuffle=True)
        for _ in range(FT_EPOCH):
            for bx, by in ft_loader:
                opt_ft.zero_grad()
                z = model.encode(bx)
                p = model.classifier(z).squeeze()
                nn.BCEWithLogitsLoss()(p, by).backward()
                torch.nn.utils.clip_grad_norm_(model.classifier.parameters(), 1.0)
                opt_ft.step()

        with torch.no_grad():
            logits = model.classifier(model.encode(X_real[te_idx])).squeeze().cpu().numpy()
            proba = 1.0 / (1.0 + np.exp(-np.clip(logits, -50, 50)))
        auc = roc_auc_score(y_labels[te_idx], proba)
        fold_aucs_ferm_dr.append(round(auc, 4))
        logger.info(f"  Fold {fi+1}: AUC={auc:.4f}  ({time.time()-t1:.0f}s)")
        sys.stdout.flush()

    aucs_ferm_dr = np.array(fold_aucs_ferm_dr)
    mu_ferm_dr, sig_ferm_dr = aucs_ferm_dr.mean(), aucs_ferm_dr.std(ddof=1)
    delta_ferm_dr = mu_ferm_dr - baseline_mean
    logger.info(f"  Ferm+DR pretrain: {mu_ferm_dr:.4f} +/- {sig_ferm_dr:.4f}  (delta={delta_ferm_dr:+.4f})")

    # ---- Summary ----
    elapsed = time.time() - t0
    logger.info(f"\n{'='*60}")
    logger.info("FINAL SUMMARY")
    logger.info(f"{'='*60}")
    logger.info(f"{'Strategy':<35s} {'Mean':>8s} {'Std':>8s} {'Delta':>8s}")
    logger.info("-" * 59)
    logger.info(f"{'Tablet Compression (baseline)':<35s} {baseline_mean:>8.4f} {'---':>8s} {'---':>8s}")
    logger.info(f"{'Fermentation Pretraining':<35s} {mu_ferm:>8.4f} {sig_ferm:>8.4f} {delta_ferm:>+8.4f}")
    logger.info(f"{'Fermentation + DR Pretraining':<35s} {mu_ferm_dr:>8.4f} {sig_ferm_dr:>8.4f} {delta_ferm_dr:>+8.4f}")
    logger.info(f"Elapsed: {elapsed:.1f}s")

    output = {
        "baseline_tablet_compression": {
            "mean": round(float(baseline_mean), 4),
            "note": "Authoritative temporal baseline from 20-run domain randomization experiment (batch-level CV)"
        },
        "fermentation_pretraining": {
            "folds": fold_aucs_ferm,
            "mean": round(float(mu_ferm), 4),
            "std": round(float(sig_ferm), 4),
            "delta": round(float(delta_ferm), 4),
        },
        "fermentation_dr_pretraining": {
            "folds": fold_aucs_ferm_dr,
            "mean": round(float(mu_ferm_dr), 4),
            "std": round(float(sig_ferm_dr), 4),
            "delta": round(float(delta_ferm_dr), 4),
        },
        "interpretation": "Fermentation pretraining compared against authoritative 0.525 temporal baseline. Positive delta indicates outperformance.",
        "elapsed_sec": round(elapsed, 1),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    logger.info(f"\nResults saved to: {OUT_JSON}")
    return output

if __name__ == "__main__":
    main()
