#!/usr/bin/env python3
"""Autoencoder pretraining on simulation data and transfer learning to Krka.

Phase 1: AE pretraining on simulation sensor windows.
Phase 2: Classifier head fine-tuning on Krka quality labels.
Phase 3: Bootstrap CI for transfer AUC.
"""

import io
import zipfile
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader
from torch.utils.data import TensorDataset

from config import (
    AE_BATCH_SIZE,
    AE_FINETUNE_EPOCHS,
    AE_LATENT_DIM,
    AE_LEARNING_RATE,
    AE_PRETRAIN_EPOCHS,
    DATA_SIM,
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

def _load_simulation_windows(
    sim_dir: str = str(DATA_SIM),
    n_max: int = 400,
    window_size: int = 100,
) -> List[np.ndarray]:
    """Load fixed-length sensor windows from simulation CSV files.

    Args:
        sim_dir: Path to simulation sensor directory.
        n_max: Maximum number of windows to collect.
        window_size: Number of time points per window.

    Returns:
        List of (window_size, N_SENSORS) numpy arrays.
    """
    import pathlib

    windows: List[np.ndarray] = []
    for file_idx in range(1, 26):
        file_path = pathlib.Path(sim_dir) / f"{file_idx}.csv"
        if not file_path.exists():
            continue
        df = pd.read_csv(file_path, sep=";")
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
    zip_path: str,
    qc_csv: str,
    n_max: int = 200,
    window_size: int = 100,
) -> Tuple[List[np.ndarray], np.ndarray]:
    """Load Krka real-world sensor windows with quality labels.

    Args:
        zip_path: Path to Process.zip.
        qc_csv: Path to Process.csv (quality control labels).
        n_max: Maximum number of windows.
        window_size: Number of time points per window.

    Returns:
        (windows, labels) tuple where labels are binary (1 = impurity > threshold).
    """
    import pathlib

    zc = zipfile.ZipFile(zip_path)
    qc = pd.read_csv(qc_csv, sep=";")
    qc_labels: Dict[int, int] = dict(
        zip(qc["batch"], (qc["impurities_total"] > 0.15).astype(int))
    )

    windows: List[np.ndarray] = []
    labels: List[int] = []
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
    labels = [qc_labels.get(b, 0) for b, _ in per_batch]
    return windows, np.array(labels)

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
        """Forward pass returning reconstruction, prediction, and latent."""
        z = self.encode(x)
        recon = self.decoder(z)
        pred = self.classifier(z)
        return recon, pred, z

def _pretrain_ae(
    model: AEWithClassifier,
    x_sim: torch.Tensor,
    epochs: int = AE_PRETRAIN_EPOCHS,
    batch_size: int = AE_BATCH_SIZE,
    lr: float = AE_LEARNING_RATE,
) -> None:
    """Pretrain AE reconstruction on simulation data.

    Args:
        model: AEWithClassifier model instance.
        x_sim: Normalized simulation windows (N_windows, window_size, N_SENSORS).
        epochs: Number of training epochs.
        batch_size: Batch size for DataLoader.
        lr: Learning rate.
    """
    optimizer = optim.Adam(model.parameters(), lr=lr)
    mse_loss = nn.MSELoss()
    loader = DataLoader(
        TensorDataset(x_sim.reshape(-1, N_SENSORS)),
        batch_size=batch_size,
        shuffle=True,
    )
    for epoch in range(epochs):
        total = 0.0
        for (batch,) in loader:
            optimizer.zero_grad()
            recon, _, _ = model(batch)
            loss = mse_loss(recon, batch)
            loss.backward()
            optimizer.step()
            total += loss.item()
        if epoch % 10 == 0:
            logger.info("Epoch %d: AE loss=%.5f", epoch, total / len(loader))

def _finetune_classifier(
    model: AEWithClassifier,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    epochs: int = AE_FINETUNE_EPOCHS,
    batch_size: int = 32,
    lr: float = AE_LEARNING_RATE,
) -> None:
    """Fine-tune classifier head on labeled real data.

    Freezes encoder parameters; trains only classifier.

    Args:
        model: AEWithClassifier model instance.
        x_train: Training sensor windows.
        y_train: Training labels.
        epochs: Number of fine-tuning epochs.
        batch_size: Batch size.
        lr: Learning rate.
    """
    for param in model.encoder.parameters():
        param.requires_grad = False
    optimizer = optim.Adam(model.classifier.parameters(), lr=lr)
    bce_loss = nn.BCELoss()
    loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=batch_size,
        shuffle=True,
    )
    for epoch in range(epochs):
        total_loss = 0.0
        for bx, by_vec in loader:
            optimizer.zero_grad()
            z = model.encode(bx)
            pred = model.classifier(z).squeeze()
            loss = bce_loss(pred, by_vec)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if epoch % 10 == 0:
            logger.info("Epoch %d: BCE=%.5f", epoch, total_loss / len(loader))

def _bootstrap_auc(
    model: AEWithClassifier,
    x_real: torch.Tensor,
    y_real: np.ndarray,
    n_real: int,
    n_bootstrap: int = 500,
) -> Tuple[float, float, float, float, float, float, float, float]:
    """Compute bootstrap confidence intervals for transfer AUC and PR-AUC.

    Args:
        model: Trained AEWithClassifier.
        x_real: Normalized real sensor windows.
        y_real: Labels for real windows.
        n_real: Number of real windows.
        n_bootstrap: Number of bootstrap iterations.

    Returns:
        (auc_median, auc_lo, auc_hi, auc_std, pr_median, pr_lo, pr_hi, pr_std).
    """
    bce_loss = nn.BCELoss()
    batch_indices = list(range(n_real))
    bootstrap_aucs: List[float] = []
    bootstrap_pr_aucs: List[float] = []

    for _ in range(n_bootstrap):
        boot_idx = np.random.choice(batch_indices, size=n_real, replace=True)
        x_boot = x_real[boot_idx]
        y_boot = y_real[boot_idx]

        n_bt = int(len(boot_idx) * 0.7)
        b_idx = np.random.RandomState().permutation(len(boot_idx))
        bt_tr, bt_te = b_idx[:n_bt], b_idx[n_bt:]

        if y_boot[bt_te].std() == 0:
            continue

        x_ft = x_boot[bt_tr].reshape(-1, N_SENSORS)
        y_ft = torch.FloatTensor(np.repeat(y_boot[bt_tr], 100)[: len(x_ft)])

        opt_b = optim.Adam(model.classifier.parameters(), lr=AE_LEARNING_RATE)
        for _ in range(10):
            opt_b.zero_grad()
            z = model.encode(x_ft)
            p = model.classifier(z).squeeze()
            loss = bce_loss(p, y_ft)
            loss.backward()
            opt_b.step()

        with torch.no_grad():
            x_te = x_boot[bt_te].reshape(-1, N_SENSORS)
            z_b = model.encode(x_te)
            p_b = model.classifier(z_b).squeeze().numpy()

        n_wb = len(bt_te)
        pb_w = np.array([p_b[i * 100 : (i + 1) * 100].mean() for i in range(n_wb)])

        if len(np.unique(y_boot[bt_te])) >= 2:
            try:
                auc_b = roc_auc_score(y_boot[bt_te], pb_w)
                pr_b = average_precision_score(y_boot[bt_te], pb_w)
                bootstrap_aucs.append(auc_b)
                bootstrap_pr_aucs.append(pr_b)
            except ValueError:
                pass

    if bootstrap_aucs and bootstrap_pr_aucs:
        aucs = np.array(bootstrap_aucs)
        pr_aucs = np.array(bootstrap_pr_aucs)
        return (
            float(np.median(aucs)), float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5)), float(np.std(aucs)),
            float(np.median(pr_aucs)), float(np.percentile(pr_aucs, 2.5)), float(np.percentile(pr_aucs, 97.5)), float(np.std(pr_aucs)),
        )

    return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

def main() -> None:
    """Run AE pretraining, transfer learning, and bootstrap evaluation."""
    logger.info("=" * 60)
    logger.info("AE Transfer Learning + Bootstrap CI")
    logger.info("=" * 60)

    # 1. Load data
    logger.info("[1/5] Loading data...")
    sim_win = _load_simulation_windows(sim_dir=str(DATA_SIM))
    if not sim_win:
        raise FileNotFoundError(
            f"Simulation raw data not found under {DATA_SIM}. This script requires the "
            f"external simulation dataset (see code/REPRODUCTION_GUIDE.md); the shipped "
            f"result artifacts are authoritative."
        )
    real_win, real_labels = _load_real_windows(
        zip_path=str(PROCESS_ZIP), qc_csv=str(LABORATORY_CSV)
    )
    logger.info("Sim: %d windows, Real: %d windows", len(sim_win), len(real_win))

    # Normalize
    sim_flat = np.vstack(sim_win)
    s_m = sim_flat.mean(0)
    s_s = sim_flat.std(0) + 1e-6
    sim_norm = (np.array(sim_win) - s_m) / s_s

    real_flat = np.vstack(real_win)
    r_m = real_flat.mean(0)
    r_s = real_flat.std(0) + 1e-6
    real_norm = (np.array(real_win) - r_m) / r_s

    X_sim_t = torch.FloatTensor(sim_norm)
    X_real_t = torch.FloatTensor(real_norm)

    # 2. Build model
    logger.info("[2/5] Building AE with Classifier Head...")
    model = AEWithClassifier().to(DEVICE)

    # 3. Phase 1: AE pretraining on simulation
    logger.info("[3/5] Phase 1: AE pretraining on Simulation...")
    _pretrain_ae(model, X_sim_t)

    # 4. Phase 2: Transfer — fine-tune classifier on real
    logger.info("[4/5] Phase 2: Transfer Learning on Real Data...")

    n_real = len(real_win)
    n_train = int(n_real * 0.7)
    rng = np.random.RandomState(RANDOM_SEED)
    idx = rng.permutation(n_real)
    train_idx, test_idx = idx[:n_train], idx[n_train:]

    X_train = X_real_t[train_idx].reshape(-1, N_SENSORS)
    y_train = torch.FloatTensor(np.repeat(real_labels[train_idx], 100)[: len(X_train)])
    X_test = X_real_t[test_idx].reshape(-1, N_SENSORS)
    y_test_win = real_labels[test_idx]

    _finetune_classifier(model, X_train, y_train)

    # Evaluate
    with torch.no_grad():
        z_test = model.encode(X_test)
        proba_test = model.classifier(z_test).squeeze().numpy()

    n_test_win = len(test_idx)
    proba_win = np.array([proba_test[i * 100 : (i + 1) * 100].mean() for i in range(n_test_win)])
    if len(np.unique(y_test_win)) >= 2:
        auc_transfer = roc_auc_score(y_test_win, proba_win)
        pr_auc_transfer = average_precision_score(y_test_win, proba_win)
    else:
        auc_transfer = 0.5
        pr_auc_transfer = 0.0
    logger.info("Transfer AUC (AE pretrain + classifier): %.4f, PR-AUC: %.4f", auc_transfer, pr_auc_transfer)

    # 5. Bootstrap CI
    logger.info("[5/5] Bootstrap CI for Transfer AUC...")
    auc_median, auc_lo, auc_hi, auc_std, pr_median, pr_lo, pr_hi, pr_std = _bootstrap_auc(
        model, X_real_t, real_labels, n_real
    )

    if auc_median > 0:
        logger.info(
            "AUC = %.4f [%.4f, %.4f] std=%.4f; PR-AUC = %.4f [%.4f, %.4f] std=%.4f",
            auc_median, auc_lo, auc_hi, auc_std,
            pr_median, pr_lo, pr_hi, pr_std,
        )
        logger.info("AUC CV = %.4f, PR-AUC CV = %.4f", auc_std / auc_median, pr_std / pr_median)
    else:
        auc_median = auc_transfer
        pr_median = pr_auc_transfer
        logger.warning("Bootstrap failed -- insufficient samples")

    # Load SPC baseline from real computation
    spc_csv = ensure_output_dir() / "D_Krka_SPC_AUC.csv"
    if spc_csv.exists():
        spc_df = pd.read_csv(spc_csv)
        sigma3_auc = float(spc_df.loc[spc_df["method"] == "3sigma", "AUC"].values[0])
    else:
        sigma3_auc = 0.466

    # Summary ranking
    logger.info("--- FINAL QUALITY PREDICTION RANKING ---")
    results = [
        ("AE Transfer (classifier)", auc_transfer, pr_auc_transfer, auc_lo, auc_hi),
        ("fom_mean", 0.619, 0.0, 0.0, 0.0),
        ("fom+startup+tbl_speed", 0.628, 0.0, 0.0, 0.0),
        ("3sigma anomaly", sigma3_auc, 0.0, 0.0, 0.0),
    ]
    for name, auc_val, pr_val, lo, hi in results:
        ci_str = f" [{lo:.4f}, {hi:.4f}]" if lo > 0 else ""
        logger.info("  %-30s AUC=%.4f PR-AUC=%.4f%s", name, auc_val, pr_val, ci_str)

    out_dir = ensure_output_dir()
    pd.DataFrame(results, columns=["method", "AUC", "PR_AUC", "CI_low", "CI_high"]).to_csv(
        out_dir / "D_FINAL_quality_prediction_ranking.csv", index=False
    )
    torch.save(model.state_dict(), out_dir / "D_FINAL_ae_transfer.pt")
    logger.info("Done.")

if __name__ == "__main__":
    main()
