#!/usr/bin/env python3
"""Literature LSTM-AE benchmark on Krka data.

Implements three LSTM-AE variants from the literature:
  - Variant A: Antonucci et al. (2025) — Single-layer LSTM-AE
  - Variant B: Aghaee et al. (2023) — Deep 3-layer LSTM-AE with dropout
  - Variant C: Physics-informed LSTM-AE with weighted sensor coupling

Evaluates each via single 70/30 split and 5-fold CV.
"""

import io
import zipfile
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader
from torch.utils.data import TensorDataset

from config import (
    HOLDOUT_FRACTION,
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

def _load_real_windows(
    zip_path: str = str(PROCESS_ZIP),
    qc_csv: str = str(LABORATORY_CSV),
    n_max: int = 300,
    window_size: int = 100,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load Krka real-world sensor windows with quality labels.

    Args:
        zip_path: Path to Process.zip.
        qc_csv: Path to Process.csv.
        n_max: Maximum number of windows.
        window_size: Number of time points per window.

    Returns:
        (data, labels) as numpy arrays.
    """
    zc = zipfile.ZipFile(zip_path)
    qc = pd.read_csv(qc_csv, sep=";")
    ql = dict(zip(qc["batch"], (qc["impurities_total"] > 0.15).astype(int)))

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

# ---- LSTM-AE Model Variants ----

class AntonucciAE(nn.Module):
    """Single-layer LSTM-AE from Antonucci et al. (2025).

    Architecture: LSTM(12→8) encoder → Linear(8→4) latent → LSTM(8→12) decoder.
    """

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.LSTM(12, 8, batch_first=True)
        self.latent = nn.Linear(8, 4)
        self.dec_lin = nn.Linear(4, 8)
        self.decoder = nn.LSTM(8, 12, batch_first=True)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning (reconstruction, latent)."""
        out, (h, _) = self.encoder(x)
        z = self.latent(h[-1])
        z_exp = self.dec_lin(z).unsqueeze(1).repeat(1, x.shape[1], 1)
        recon, _ = self.decoder(z_exp)
        return recon, z

class DeepLSTMAE(nn.Module):
    """Deep 3-layer LSTM-AE from Aghaee et al. (2023).

    Architecture: 3-layer LSTM(12→16) encoder → Linear(16→4) latent
                  → 3-layer LSTM(16→12) decoder, with dropout=0.1.
    """

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.LSTM(12, 16, batch_first=True, num_layers=3, dropout=0.1)
        self.latent = nn.Linear(16, 4)
        self.dec_lin = nn.Linear(4, 16)
        self.decoder = nn.LSTM(16, 12, batch_first=True, num_layers=3, dropout=0.1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning (reconstruction, latent)."""
        out, (h, _) = self.encoder(x)
        z = self.latent(h[-1])
        z_exp = self.dec_lin(z).unsqueeze(1).repeat(1, x.shape[1], 1)
        recon, _ = self.decoder(z_exp)
        return recon, z

class PhysicsLSTMAE(nn.Module):
    """Physics-informed LSTM-AE with weighted sensor coupling.

    Up-weights 'produced', 'waste', and 'cyl_main' sensors (physics coupling).
    """

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.LSTM(12, 16, batch_first=True)
        self.latent = nn.Linear(16, 4)
        self.dec_lin = nn.Linear(4, 16)
        self.decoder = nn.LSTM(16, 12, batch_first=True)
        self.phys_mask = torch.ones(12)
        for idx in [
            SENSOR_NAMES.index("produced"),
            SENSOR_NAMES.index("waste"),
            SENSOR_NAMES.index("cyl_main"),
        ]:
            self.phys_mask[idx] = 2.0

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning (reconstruction, latent)."""
        out, (h, _) = self.encoder(x)
        z = self.latent(h[-1])
        z_exp = self.dec_lin(z).unsqueeze(1).repeat(1, x.shape[1], 1)
        recon, _ = self.decoder(z_exp)
        return recon, z

def _anomaly_score_lstm(
    model: nn.Module,
    x: torch.Tensor,
) -> np.ndarray:
    """Compute per-sample anomaly score as reconstruction MSE.

    Args:
        model: LSTM-AE model.
        x: Sensor windows tensor.

    Returns:
        1-D numpy array of anomaly scores.
    """
    recon, _ = model(x)
    return torch.mean((x - recon) ** 2, dim=(1, 2)).numpy()

def _train_model(
    model: nn.Module,
    x_train: torch.Tensor,
    epochs: int = 40,
    batch_size: int = 16,
    lr: float = 0.001,
    is_physics: bool = False,
) -> None:
    """Train an LSTM-AE model on input windows.

    Args:
        model: LSTM-AE model instance.
        x_train: Training data tensor.
        epochs: Number of epochs.
        batch_size: Batch size.
        lr: Learning rate.
        is_physics: Whether to apply physics mask scaling.
    """
    opt = optim.Adam(model.parameters(), lr=lr)
    mse_loss = nn.MSELoss()
    loader = DataLoader(
        TensorDataset(x_train),
        batch_size=batch_size,
        shuffle=True,
    )
    for _ in range(epochs):
        for (batch,) in loader:
            opt.zero_grad()
            recon, _ = model(batch)
            loss = mse_loss(recon, batch)
            if is_physics and hasattr(model, "phys_mask"):
                loss = loss * (model.phys_mask.sum() / 12.0)  # type: ignore[attr-defined]
            loss.backward()
            opt.step()

def _single_split_evaluation(
    x_train: torch.Tensor,
    x_test: torch.Tensor,
    y_test: np.ndarray,
    model_cls: type,
    name: str,
    epochs: int = 40,
) -> Dict[str, object]:
    """Evaluate a model variant on a single 70/30 train/test split.

    Args:
        x_train: Training windows.
        x_test: Test windows.
        y_test: Test labels.
        model_cls: Model class to instantiate.
        name: Model name for display.
        epochs: Training epochs.

    Returns:
        Dict with method, AUC_single, and Eval keys.
    """
    model = model_cls().to(DEVICE)
    is_physics = "Physics" in name
    _train_model(model, x_train, epochs=epochs, is_physics=is_physics)

    with torch.no_grad():
        as_te = _anomaly_score_lstm(model, x_test)

    if y_test.std() > 0 and len(np.unique(y_test)) >= 2:
        try:
            auc = roc_auc_score(y_test, as_te)
        except ValueError:
            auc = 0.5
    else:
        auc = 0.5

    logger.info("  %-30s AUC=%.4f", name, auc)
    return {"method": name, "AUC_single": round(auc, 4), "Eval": "Single 70/30"}

def _cv_evaluation(
    x_all: torch.Tensor,
    y_all: np.ndarray,
    model_cls: type,
    name: str,
    n_splits: int = N_CV_FOLDS,
    epochs: int = 30,
) -> Dict[str, object]:
    """Evaluate a model variant using stratified K-fold CV.

    Args:
        x_all: All sensor windows.
        y_all: All labels.
        model_cls: Model class to instantiate.
        name: Model name.
        n_splits: Number of CV folds.
        epochs: Training epochs per fold.

    Returns:
        Dict with method, AUC_mean, AUC_std, CI_low, CI_high, eval.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
    fold_aucs: List[float] = []

    for ftr, fte in skf.split(np.arange(len(y_all)), y_all):
        x_cv_tr = x_all[ftr]
        x_cv_te = x_all[fte]
        y_cv_te = y_all[fte]

        model = model_cls().to(DEVICE)
        is_physics = "Physics" in name
        _train_model(model, x_cv_tr, epochs=epochs, is_physics=is_physics)

        with torch.no_grad():
            as_cv = _anomaly_score_lstm(model, x_cv_te)

        if len(np.unique(y_cv_te)) >= 2:
            try:
                auc = roc_auc_score(y_cv_te, as_cv)
            except ValueError:
                auc = 0.5
        else:
            auc = 0.5
        fold_aucs.append(auc)

    aucs = np.array(fold_aucs)
    mu = float(aucs.mean())
    sd = float(aucs.std())
    return {
        "method": name,
        "AUC_mean": round(mu, 4),
        "AUC_std": round(sd, 4),
        "CI_low": round(float(np.percentile(aucs, 2.5)), 4),
        "CI_high": round(float(np.percentile(aucs, 97.5)), 4),
        "eval": "5-fold CV",
    }

def main() -> None:
    """Run LSTM-AE literature benchmark on Krka data."""
    logger.info("=" * 60)
    logger.info("Literature LSTM-AE Head-to-Head on Krka")
    logger.info("=" * 60)

    # 1. Load data
    logger.info("[1] Loading Krka %d windows...", 300)
    data, y = _load_real_windows(n_max=300)

    d_mean = data.reshape(-1, N_SENSORS).mean(0)
    d_std = data.reshape(-1, N_SENSORS).std(0) + 1e-6
    data_n = (data - d_mean) / d_std
    X_t = torch.FloatTensor(data_n)
    logger.info("%s, pos=%.3f", data_n.shape, y.mean())

    # Fixed single split
    n = len(y)
    n_tr = int(n * (1.0 - HOLDOUT_FRACTION))
    rng = np.random.RandomState(RANDOM_SEED)
    idx = rng.permutation(n)
    tr_idx, te_idx = idx[:n_tr], idx[n_tr:]

    X_tr = X_t[tr_idx]
    X_te = X_t[te_idx]
    y_te = y[te_idx]

    # 2. Model definitions
    models_lit: List[Tuple[str, type]] = [
        ("Antonucci2025 (1L LSTM-AE)", AntonucciAE),
        ("Aghaee2023 (3L LSTM-AE)", DeepLSTMAE),
        ("Physics LSTM-AE", PhysicsLSTMAE),
    ]

    # 3. Single split evaluation
    logger.info("[2] Single Split (70/30, seed=42)...")
    single_results: List[Dict[str, object]] = []
    for name, model_cls in models_lit:
        result = _single_split_evaluation(X_tr, X_te, y_te, model_cls, name)
        single_results.append(result)

    # 4. 5-Fold CV
    logger.info("[3] 5-Fold CV...")
    cv_results: List[Dict[str, object]] = []
    for name, model_cls in models_lit:
        result = _cv_evaluation(X_t, y, model_cls, name)
        logger.info(
            "  %-30s AUC=%.4f +/- %.4f [%.4f, %.4f]",
            name,
            result["AUC_mean"],
            result["AUC_std"],
            result["CI_low"],
            result["CI_high"],
        )
        cv_results.append(result)

    # 5. Save
    out_dir = ensure_output_dir()
    pd.DataFrame(single_results).to_csv(
        out_dir / "D_LITERATURE_single_split.csv", index=False
    )
    pd.DataFrame(cv_results).to_csv(
        out_dir / "table_fig2_lstm_benchmark.csv", index=False
    )

    logger.info("--- HEAD-TO-HEAD RESULTS ---")
    header = f"{'Method':<35} {'Single AUC':>10} {'5-fold AUC':>20}"
    logger.info(header)
    logger.info("-" * 65)
    for sr, cr in zip(single_results, cv_results):
        logger.info(
            "%-35s %10.4f %10s",
            sr["method"],
            sr["AUC_single"],
            f"{cr['AUC_mean']:.4f}+-{cr['AUC_std']:.4f}",
        )

    logger.info("Done.")

if __name__ == "__main__":
    main()
