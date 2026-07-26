#!/usr/bin/env python3
"""5-fold cross-validation for AE+Transfer quality prediction.

Each fold independently pretrains an AE on simulation data, then fine-tunes
a classifier head on fold-specific train data. Per-fold AUC is reported
along with aggregate statistics.

v2 corrections (external review, 2026-07-23):
- Real windows now span the full production campaign (all process files)
  with an evenly spaced window budget; previously only the chronological
  head of the archive was used.
- Real-window normalisation is fitted inside each fold on the training
  windows only (previously global statistics leaked across folds).
- Missing external simulation data now raises an explicit error.
"""

import io
import zipfile
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader
from torch.utils.data import TensorDataset

from config import (
    AE_LEARNING_RATE,
    DATA_SIM,
    LABORATORY_CSV,
    N_CV_FOLDS,
    OUTPUT_ROOT,
    PROCESS_ZIP,
    RANDOM_SEED,
    SENSOR_NAMES,
    ensure_output_dir,
    logger,
)

N_SENSORS = len(SENSOR_NAMES)
DEVICE = torch.device("cpu")

# Fix random seeds for reproducibility
torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)

def _load_simulation_windows(
    sim_dir: str = str(DATA_SIM),
    n_max: int = 400,
    window_size: int = 100,
) -> List[np.ndarray]:
    """Load fixed-length sensor windows from simulation CSV files.

    Args:
        sim_dir: Path to simulation sensor directory.
        n_max: Maximum number of windows.
        window_size: Number of time points per window.

    Returns:
        List of (window_size, N_SENSORS) arrays.
    """
    import pathlib

    windows: List[np.ndarray] = []
    for file_idx in range(1, 26):
        fp = pathlib.Path(sim_dir) / f"{file_idx}.csv"
        if not fp.exists():
            continue
        df = pd.read_csv(fp, sep=";")
        warmup = len(df) // 5
        X = np.column_stack(
            [pd.to_numeric(df[s].values[warmup:], errors="coerce") for s in SENSOR_NAMES]
        )
        X = X[~np.isnan(X).any(axis=1)]
        for start in range(0, len(X) - window_size, window_size):
            windows.append(X[start : start + window_size])
            if len(windows) >= n_max:
                break
        if len(windows) >= n_max:
            break
    return windows

def _load_real_windows(
    zip_path: str = str(PROCESS_ZIP),
    qc_csv: str = str(LABORATORY_CSV),
    n_max: int = 300,
    window_size: int = 100,
) -> Tuple[List[np.ndarray], np.ndarray]:
    """Load Krka real-world sensor windows with quality labels.

    v2 sampling fix (external review): one window is collected per batch
    across ALL process files (full campaign), and the window budget is then
    subsampled evenly spaced across the sorted batch list. The previous
    version used only the chronological head of the archive.

    Args:
        zip_path: Path to Process.zip.
        qc_csv: Path to Laboratory.csv quality labels.
        n_max: Maximum number of windows (evenly spaced budget).
        window_size: Number of time points per window.

    Returns:
        (windows, labels) tuple.
    """
    zc = zipfile.ZipFile(zip_path)
    qc = pd.read_csv(qc_csv, sep=";")
    ql = dict(zip(qc["batch"], (qc["impurities_total"] > 0.15).astype(int)))

    per_batch: List[Tuple[int, np.ndarray]] = []
    files = sorted(
        [n for n in zc.namelist() if n.endswith(".csv") and "Process/" in n],
        key=lambda n: int("".join(c for c in n.split("/")[-1] if c.isdigit())),
    )
    for fn in files:
        df = pd.read_csv(io.BytesIO(zc.read(fn)), sep=";")
        for bn in df["batch"].unique():
            if any(b == int(bn) for b, _ in per_batch):
                continue
            bdf = df[df["batch"] == bn].copy()
            warmup = len(bdf) // 5
            if warmup < 20:
                continue
            X = np.column_stack(
                [pd.to_numeric(bdf[s].values[warmup:], errors="coerce") for s in SENSOR_NAMES]
            )
            X = X[~np.isnan(X).any(axis=1)]
            if len(X) < window_size:
                continue
            per_batch.append((int(bn), X[:window_size]))
    zc.close()

    if len(per_batch) > n_max:
        sel = np.linspace(0, len(per_batch) - 1, n_max).round().astype(int)
        per_batch = [per_batch[i] for i in sorted(set(sel))]

    windows = [w for _, w in per_batch]
    labels_list = [ql.get(b, 0) for b, _ in per_batch]
    return windows, np.array(labels_list)

class AEWithClassifier(nn.Module):
    """Autoencoder with a classifier head for transfer learning.

    Encoder: 12 -> 8 -> 4 (latent)
    Decoder: 4 -> 8 -> 12
    Classifier: 4 -> 4 -> 1 (sigmoid)
    """

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(12, 8),
            nn.BatchNorm1d(8),
            nn.ReLU(),
            nn.Linear(8, 4),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(4, 8),
            nn.ReLU(),
            nn.Linear(8, 12),
        )
        self.classifier = nn.Sequential(
            nn.Linear(4, 4),
            nn.ReLU(),
            nn.Linear(4, 1),
            nn.Sigmoid(),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input to latent representation."""
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass returning (reconstruction, prediction, latent)."""
        z = self.encode(x)
        recon = self.decoder(z)
        pred = self.classifier(z).squeeze()
        return recon, pred, z

def _run_cv_fold(
    fold_idx: int,
    tr_idx: np.ndarray,
    te_idx: np.ndarray,
    x_sim_t: torch.Tensor,
    x_real_t: torch.Tensor,
    y_real: np.ndarray,
) -> Tuple[float, float]:
    """Train and evaluate one CV fold.

    Args:
        fold_idx: Fold number (0-based for display).
        tr_idx: Training indices.
        te_idx: Test indices.
        x_sim_t: Normalized simulation windows.
        x_real_t: Normalized real windows.
        y_real: Labels.

    Returns:
        (AUC, PR-AUC) for this fold.
    """
    import time

    t0 = time.time()
    logger.info("Fold %d: train=%d, test=%d", fold_idx + 1, len(tr_idx), len(te_idx))

    # Pretrain AE on simulation
    model = AEWithClassifier().to(DEVICE)
    opt = optim.Adam(model.parameters(), lr=AE_LEARNING_RATE)
    mse_loss = nn.MSELoss()
    loader_sim = DataLoader(
        TensorDataset(x_sim_t.reshape(-1, N_SENSORS)),
        batch_size=64,
        shuffle=True,
    )
    for _ in range(30):
        for (batch,) in loader_sim:
            opt.zero_grad()
            recon, _, _ = model(batch)
            mse_loss(recon, batch).backward()
            opt.step()

    # Fine-tune classifier on fold train
    x_tr = x_real_t[tr_idx].reshape(-1, N_SENSORS)
    y_tr = torch.FloatTensor(np.repeat(y_real[tr_idx], 100)[: len(x_tr)])

    for param in model.encoder.parameters():
        param.requires_grad = False
    opt_ft = optim.Adam(model.classifier.parameters(), lr=AE_LEARNING_RATE)
    bce_loss = nn.BCELoss()
    loader_ft = DataLoader(
        TensorDataset(x_tr, y_tr),
        batch_size=32,
        shuffle=True,
    )
    for _ in range(20):
        for bx, by_vec in loader_ft:
            opt_ft.zero_grad()
            z = model.encode(bx)
            p = model.classifier(z).squeeze()
            bce_loss(p, by_vec).backward()
            opt_ft.step()

    # Predict on fold test
    with torch.no_grad():
        x_te = x_real_t[te_idx].reshape(-1, N_SENSORS)
        z_t = model.encode(x_te)
        proba = model.classifier(z_t).squeeze().numpy()

    n_w = len(te_idx)
    pw = np.array([proba[i * 100 : (i + 1) * 100].mean() for i in range(n_w)])

    if len(np.unique(y_real[te_idx])) >= 2:
        try:
            auc = roc_auc_score(y_real[te_idx], pw)
            pr_auc = average_precision_score(y_real[te_idx], pw)
        except ValueError:
            auc = 0.5
            pr_auc = 0.0
    else:
        auc = 0.5
        pr_auc = 0.0

    elapsed = time.time() - t0
    logger.info("Fold %d AUC: %.4f, PR-AUC: %.4f (%.1fs)", fold_idx + 1, auc, pr_auc, elapsed)
    return auc, pr_auc

def main() -> None:
    """Run 5-fold cross-validation for AE+Transfer on Krka data."""
    logger.info("=" * 60)
    logger.info("AE 5-Fold Cross-Validation")
    logger.info("=" * 60)

    # Load data
    sim_win = _load_simulation_windows()
    if not sim_win:
        raise FileNotFoundError(
            f"Simulation raw data not found under {DATA_SIM}. This script requires the "
            f"external simulation dataset (see code/REPRODUCTION_GUIDE.md); the shipped "
            f"tables/table_fig2_ae_cv_folds.csv is the authoritative artifact."
        )
    real_win, y_real = _load_real_windows()

    # Normalize simulation with simulation statistics (pretraining data only)
    sf = np.vstack(sim_win)
    sm = sf.mean(0)
    ss = sf.std(0) + 1e-6
    sim_n = (np.array(sim_win) - sm) / ss

    # Real windows are normalised INSIDE each CV fold (train-fold statistics
    # only) to avoid leaking test-fold distribution information.
    X_sim_t = torch.FloatTensor(sim_n)
    X_real_raw = torch.FloatTensor(np.array(real_win))
    logger.info("Sim: %d, Real: %d, Pos rate: %.3f", len(sim_win), len(real_win), y_real.mean())

    # 5-Fold CV
    skf = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    fold_aucs: List[float] = []
    fold_pr_aucs: List[float] = []

    for fi, (tr_idx, te_idx) in enumerate(skf.split(np.arange(len(y_real)), y_real)):
        # Per-fold normalisation fitted on the training windows only
        tr_flat = X_real_raw[tr_idx].reshape(-1, N_SENSORS)
        rm = tr_flat.mean(0, keepdim=True)
        rs = tr_flat.std(0, keepdim=True) + 1e-6
        x_real_t = (X_real_raw - rm) / rs
        auc, pr_auc = _run_cv_fold(fi, tr_idx, te_idx, X_sim_t, x_real_t, y_real)
        fold_aucs.append(auc)
        fold_pr_aucs.append(pr_auc)

    # Aggregate results
    aucs_arr = np.array(fold_aucs)
    pr_arr = np.array(fold_pr_aucs)
    logger.info("Mean AUC: %.4f +/- %.4f, Mean PR-AUC: %.4f +/- %.4f", aucs_arr.mean(), aucs_arr.std(), pr_arr.mean(), pr_arr.std())
    logger.info(
        "AUC 95%% CI: [%.4f, %.4f]; PR-AUC 95%% CI: [%.4f, %.4f]",
        np.percentile(aucs_arr, 2.5),
        np.percentile(aucs_arr, 97.5),
        np.percentile(pr_arr, 2.5),
        np.percentile(pr_arr, 97.5),
    )
    logger.info("Min AUC: %.4f, Max AUC: %.4f", aucs_arr.min(), aucs_arr.max())

    out_dir = ensure_output_dir()
    pd.DataFrame({
        "fold": range(1, N_CV_FOLDS + 1),
        "AUC": [round(a, 4) for a in fold_aucs],
        "PR_AUC": [round(a, 4) for a in fold_pr_aucs],
    }).to_csv(out_dir / "table_fig2_ae_cv_folds.csv", index=False)

    logger.info("Done.")

if __name__ == "__main__":
    main()
