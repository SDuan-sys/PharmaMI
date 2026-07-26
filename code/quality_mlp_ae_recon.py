#!/usr/bin/env python3
"""MLP Autoencoder reconstruction baseline for Krka quality prediction.

Trains a fully-connected Autoencoder (12 -> 8 -> 4 -> 8 -> 12, ReLU) on
normal (impurity <= threshold) Krka sensor windows and evaluates whether
per-window reconstruction MSE discriminates failed batches.

Outputs:
    analysis_output/table_mlp_ae_recon.csv
    analysis_output/figure_mlp_ae_recon_auc.csv
"""

import io
import zipfile
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from torch.utils.data import DataLoader
from torch.utils.data import TensorDataset

from config import (
    HOLDOUT_FRACTION,
    ICH_IMPURITY_THRESHOLD,
    LABORATORY_CSV,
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


def _load_real_windows(
    zip_path: str = str(PROCESS_ZIP),
    qc_csv: str = str(LABORATORY_CSV),
    n_max: int = 300,
    window_size: int = 100,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load Krka real-world sensor windows with quality labels.

    Args:
        zip_path: Path to Process.zip.
        qc_csv: Path to Laboratory.csv.
        n_max: Maximum number of windows.
        window_size: Number of time points per window.

    Returns:
        (windows, labels) as numpy arrays. windows shape (N, window_size, 12).
    """
    zc = zipfile.ZipFile(zip_path)
    qc = pd.read_csv(qc_csv, sep=";")
    ql = dict(zip(qc["batch"], (qc["impurities_total"] > ICH_IMPURITY_THRESHOLD).astype(int)))

    windows: List[np.ndarray] = []
    labels_list: List[int] = []
    # v2 sampling fix (external review): one window per batch across ALL
    # process files (full campaign); the budget is subsampled evenly spaced.
    # Previously only the chronological head of the archive was used.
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
    return np.array(windows), np.array(labels_list)


class MLPAE(nn.Module):
    """Fully-connected MLP Autoencoder: 12 -> 8 -> 4 -> 8 -> 12.

    Matches the encoder/decoder architecture used in AE+Transfer,
    but without batch norm or classifier head.
    """

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(N_SENSORS, 8),
            nn.ReLU(),
            nn.Linear(8, 4),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(4, 8),
            nn.ReLU(),
            nn.Linear(8, N_SENSORS),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning reconstruction."""
        z = self.encoder(x)
        return self.decoder(z)


def _reconstruction_score(model: nn.Module, x: torch.Tensor) -> np.ndarray:
    """Compute per-window reconstruction MSE.

    Args:
        model: Trained MLPAE.
        x: Normalized windows tensor (N, window_size, N_SENSORS).

    Returns:
        1-D array of per-window MSE scores.
    """
    model.eval()
    with torch.no_grad():
        recon = model(x.reshape(-1, N_SENSORS))
        recon = recon.view(x.shape[0], x.shape[1], N_SENSORS)
        mse = torch.mean((x - recon) ** 2, dim=(1, 2)).numpy()
    return mse


def _train_mlp_ae(
    model: nn.Module,
    x_train: torch.Tensor,
    epochs: int = 40,
    batch_size: int = 64,
    lr: float = 0.001,
) -> None:
    """Train MLP-AE on normal training windows only.

    Args:
        model: MLPAE instance.
        x_train: Training windows tensor (N, window_size, N_SENSORS).
        epochs: Number of epochs.
        batch_size: Batch size.
        lr: Learning rate.
    """
    optimizer = optim.Adam(model.parameters(), lr=lr)
    mse_loss = nn.MSELoss()
    loader = DataLoader(
        TensorDataset(x_train.reshape(-1, N_SENSORS)),
        batch_size=batch_size,
        shuffle=True,
    )
    for epoch in range(epochs):
        epoch_loss = 0.0
        for (batch,) in loader:
            optimizer.zero_grad()
            recon = model(batch)
            loss = mse_loss(recon, batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        if epoch % 10 == 0 or epoch == epochs - 1:
            logger.info("Epoch %3d: MSE=%.6f", epoch, epoch_loss / len(loader))


def _load_batch_mean_features(
    zip_path: str = str(PROCESS_ZIP),
    qc_csv: str = str(LABORATORY_CSV),
) -> Tuple[np.ndarray, np.ndarray]:
    """Load chronologically ordered batch-mean 12D sensor features.

    Args:
        zip_path: Path to Process.zip.
        qc_csv: Path to Laboratory.csv.

    Returns:
        (X, y) where X has shape (n_batches, N_SENSORS) and y is binary labels.
    """
    qc = pd.read_csv(qc_csv, sep=";")
    qc = qc.sort_values("batch").reset_index(drop=True)
    batch_order = qc["batch"].tolist()
    ql = dict(zip(qc["batch"], (qc["impurities_total"] > ICH_IMPURITY_THRESHOLD).astype(int)))

    # Load all batch data from zip once, then compute means.
    batch_means: Dict[int, np.ndarray] = {}
    with zipfile.ZipFile(zip_path) as zc:
        for fn in sorted(n for n in zc.namelist() if n.endswith(".csv")):
            df = pd.read_csv(io.BytesIO(zc.read(fn)), sep=";")
            for bn in df["batch"].unique():
                bdf = df[df["batch"] == bn]
                X = np.column_stack(
                    [pd.to_numeric(bdf[s].values, errors="coerce") for s in SENSOR_NAMES]
                )
                X = X[~np.isnan(X).any(axis=1)]
                if len(X) > 0:
                    batch_means[bn] = X.mean(axis=0)

    means: List[np.ndarray] = []
    labels: List[int] = []
    for bn in batch_order:
        if bn in batch_means:
            means.append(batch_means[bn])
            labels.append(ql.get(bn, 0))
        else:
            logger.warning("Batch %d not found in Process.zip; skipping.", bn)
    return np.array(means), np.array(labels)


def _temporal_validation_batchmean(
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
    epochs: int = 40,
    batch_size: int = 64,
    lr: float = 0.001,
    random_state: int = RANDOM_SEED,
) -> Tuple[List[float], List[float], List[float], List[float]]:
    """Run MLP-AE temporal validation on batch-mean features.

    Trains an MLP-AE on normal training batches for each TimeSeriesSplit fold
    and evaluates reconstruction MSE as an anomaly score. This is a fair
    chronological-deployment comparison with XGBoost raw12D temporal.

    Args:
        X: Batch-mean feature matrix (n_batches, N_SENSORS).
        y: Binary labels.
        n_splits: Number of time-series splits.
        epochs: Training epochs.
        batch_size: Batch size.
        lr: Learning rate.
        random_state: Random seed.

    Returns:
        Tuple of (auc_per_fold, pr_auc_per_fold, n_train_per_fold, n_test_per_fold).
    """
    tscv = TimeSeriesSplit(n_splits=n_splits)
    aucs, pr_aucs, n_trains, n_tests = [], [], [], []
    for fold, (tr_idx, te_idx) in enumerate(tscv.split(X)):
        # Normalize using training statistics only
        x_mean = X[tr_idx].mean(axis=0)
        x_std = X[tr_idx].std(axis=0) + 1e-6
        x_train = (X[tr_idx] - x_mean) / x_std
        x_test = (X[te_idx] - x_mean) / x_std
        y_train = y[tr_idx]
        y_test = y[te_idx]

        normal_mask = y_train == 0
        if normal_mask.sum() == 0:
            logger.warning("Temporal split %d: no normal training batches; using all.", fold + 1)
            x_train_norm = x_train
        else:
            x_train_norm = x_train[normal_mask]

        model = MLPAE().to(DEVICE)
        torch.manual_seed(random_state + fold)
        np.random.seed(random_state + fold)
        _train_mlp_ae(
            model, torch.FloatTensor(x_train_norm).reshape(-1, N_SENSORS, 1),
            epochs=epochs, batch_size=min(batch_size, len(x_train_norm)), lr=lr,
        )

        x_test_t = torch.FloatTensor(x_test).reshape(-1, N_SENSORS)
        model.eval()
        with torch.no_grad():
            recon = model(x_test_t)
            scores = torch.mean((x_test_t - recon) ** 2, dim=1).numpy()

        if len(np.unique(y_test)) >= 2:
            auc = roc_auc_score(y_test, scores)
            pr_auc = average_precision_score(y_test, scores)
        else:
            auc = 0.5
            pr_auc = 0.0
        aucs.append(auc)
        pr_aucs.append(pr_auc)
        n_trains.append(len(x_train_norm))
        n_tests.append(len(x_test))
        logger.info(
            "  Temporal split %d: AUC=%.4f, PR-AUC=%.4f (train=%d, test=%d)",
            fold + 1, auc, pr_auc, len(x_train_norm), len(x_test),
        )
    return aucs, pr_aucs, n_trains, n_tests


def main() -> None:
    """Run MLP-AE reconstruction baseline on Krka data."""
    logger.info("=" * 60)
    logger.info("MLP-AE Reconstruction Baseline")
    logger.info("=" * 60)

    # Load data
    data, y = _load_real_windows()
    logger.info("Loaded %d windows, positive rate=%.3f", len(y), y.mean())

    # Normalize using training statistics only (simulated with a fixed split)
    n = len(y)
    n_tr = int(n * (1.0 - HOLDOUT_FRACTION))
    rng = np.random.RandomState(RANDOM_SEED)
    idx = rng.permutation(n)
    tr_idx, te_idx = idx[:n_tr], idx[n_tr:]

    d_mean = data[tr_idx].reshape(-1, N_SENSORS).mean(0)
    d_std = data[tr_idx].reshape(-1, N_SENSORS).std(0) + 1e-6
    data_n = (data - d_mean) / d_std

    X_t = torch.FloatTensor(data_n)
    X_tr = X_t[tr_idx]
    X_te = X_t[te_idx]
    y_te = y[te_idx]

    # Train only on normal training windows (reconstruction-based anomaly detection)
    normal_mask = y[tr_idx] == 0
    if normal_mask.sum() == 0:
        logger.warning("No normal training windows; training on all training windows.")
        X_train = X_tr
    else:
        X_train = X_tr[normal_mask]
        logger.info("Training on %d normal windows (excluded %d failed)", int(normal_mask.sum()), int((~normal_mask).sum()))

    model = MLPAE().to(DEVICE)
    _train_mlp_ae(model, X_train, epochs=40, batch_size=64, lr=0.001)

    # Evaluate
    scores_te = _reconstruction_score(model, X_te)
    if len(np.unique(y_te)) >= 2:
        auc = roc_auc_score(y_te, scores_te)
        pr_auc = average_precision_score(y_te, scores_te)
    else:
        auc = 0.5
        pr_auc = 0.0
        logger.warning("Test set has only one class; AUC undefined, returning 0.5")

    logger.info("MLP-AE reconstruction AUC (single split 70/30): %.4f, PR-AUC: %.4f", auc, pr_auc)

    out_dir = ensure_output_dir()

    # Per-window detail
    pd.DataFrame({
        "window_idx": te_idx,
        "label": y_te,
        "recon_mse": scores_te,
    }).to_csv(out_dir / "table_mlp_ae_recon_detail.csv", index=False)

    # Summary
    summary = pd.DataFrame({
        "method": ["MLP-AE (reconstruction)"],
        "AUC_single": [round(auc, 4)],
        "PR_AUC_single": [round(pr_auc, 4)],
        "eval": ["Single split 70/30"],
        "n_train": [len(X_train)],
        "n_test": [len(X_te)],
        "pos_test": [int(y_te.sum())],
    })
    summary.to_csv(out_dir / "table_mlp_ae_recon.csv", index=False)

    logger.info("Saved: %s", out_dir / "table_mlp_ae_recon.csv")
    logger.info("Done with single-split evaluation.")

    # Temporal validation on batch-mean features (for fair comparison with XGBoost raw12D)
    logger.info("\n" + "=" * 60)
    logger.info("MLP-AE Temporal Validation (12D batch-mean features)")
    logger.info("=" * 60)
    logger.info("[1/2] Loading chronologically ordered batch-mean features...")
    X_bm, y_bm = _load_batch_mean_features()
    logger.info("Loaded %d batches, positive rate=%.3f", len(y_bm), y_bm.mean())

    logger.info("[2/2] Running TimeSeriesSplit (5 splits)...")
    temp_aucs, temp_pr_aucs, temp_n_trains, temp_n_tests = _temporal_validation_batchmean(X_bm, y_bm, n_splits=5)
    temp_mean = float(np.mean(temp_aucs))
    temp_pr_mean = float(np.mean(temp_pr_aucs))
    logger.info("MLP-AE temporal mean AUC: %.4f +/- %.4f, PR-AUC: %.4f +/- %.4f",
                temp_mean, float(np.std(temp_aucs, ddof=1)),
                temp_pr_mean, float(np.std(temp_pr_aucs, ddof=1)))

    pd.DataFrame({
        "split": list(range(1, 6)),
        "AUC": temp_aucs,
        "PR_AUC": temp_pr_aucs,
        "n_train": temp_n_trains,
        "n_test": temp_n_tests,
    }).to_csv(out_dir / "table_mlp_ae_recon_temporal.csv", index=False)
    logger.info("Saved: %s", out_dir / "table_mlp_ae_recon_temporal.csv")


if __name__ == "__main__":
    main()
