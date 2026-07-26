#!/usr/bin/env python3
"""AE+Transfer: Multiple runs with proper batch-level CV (no leakage).

Ensures all windows from same batch are in same fold.

v2 sampling fix (external review, 2026-07-23): the real-data budget of
N_MAX_WINDOWS batch windows is now sampled EVENLY SPACED across the full
production campaign (all CSV files), instead of the chronological head of the
archive. NOTE: the submitted artifacts (results/ae_transfer_multi_v2.json)
were produced with the original chronological-head budget; rerunning this
packaged version yields the same pipeline with improved campaign coverage.

Outputs: results/ae_transfer_multi_v2.json
"""
import sys, os, zipfile, json, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.optim as optim
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, TensorDataset
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
CODE_PRO_DIR = ROOT / "code"
SIM_DIR = ROOT / "data" / "simulation"
PROCESS_ZIP = ROOT / "data" / "krka" / "Process.zip"
LAB_CSV = ROOT / "data" / "krka" / "Laboratory.csv"
OUT_JSON = ROOT / "results" / "ae_transfer_multi_v2.json"

sys.path.insert(0, str(CODE_PRO_DIR))
from config import SENSOR_NAMES, AE_LEARNING_RATE

N_SENSORS = 12
SIM_EPOCH = 40
FT_EPOCH = 30
DEVICE = torch.device("cpu")
N_RUNS = 10
N_CV_FOLDS = 5
WINDOW_SIZE = 100
N_MAX_WINDOWS = 200  # computational budget (evenly spaced across the campaign)


class AE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(N_SENSORS, 8),
            nn.BatchNorm1d(8),
            nn.ReLU(),
            nn.Linear(8, 4),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(4, 8),
            nn.ReLU(),
            nn.Linear(8, N_SENSORS),
        )
        self.classifier = nn.Sequential(
            nn.Linear(4, 4),
            nn.ReLU(),
            nn.Linear(4, 1),
            nn.Sigmoid(),
        )
    def encode(self, x):
        return self.encoder(x)
    def forward(self, x):
        z = self.encode(x)
        return self.decoder(z), self.classifier(z), z


def load_simulation(max_windows=400):
    windows = []
    for i in range(1, 26):
        path = os.path.join(SIM_DIR, f"{i}.csv")
        if not os.path.exists(path):
            break
        df = pd.read_csv(path, sep=";")
        warmup = len(df) // 5
        X = np.column_stack(
            [pd.to_numeric(df[s].values[warmup:], errors="coerce") for s in SENSOR_NAMES]
        )
        X = X[~np.isnan(X).any(axis=1)]
        for start in range(0, len(X) - WINDOW_SIZE, WINDOW_SIZE):
            windows.append(X[start : start + WINDOW_SIZE])
            if len(windows) >= max_windows:
                break
        if len(windows) >= max_windows:
            break
    return windows


def load_real_batches():
    """Load one window per batch across the FULL campaign, then subsample.

    All process CSVs are parsed in numeric order; the first valid window of
    every labelled batch is collected, and N_MAX_WINDOWS batches are selected
    evenly spaced across the sorted batch list (deterministic).
    """
    logger.info("[Data] Loading Laboratory labels...")
    lab = pd.read_csv(LAB_CSV, sep=";")
    batch_labels = {int(row["batch"]): int(float(row["impurities_total"]) > 0.15)
                    for _, row in lab.iterrows()}
    logger.info(f"[Data] Loaded {len(batch_labels)} batch labels")

    batch_data = {}

    logger.info("[Data] Loading Process.zip batches (all files, full campaign)...")
    with zipfile.ZipFile(PROCESS_ZIP) as zf:
        csv_files = sorted(
            [n for n in zf.namelist() if n.endswith(".csv") and "Process/" in n],
            key=lambda n: int("".join(c for c in Path(n).stem if c.isdigit())),
        )
        logger.info(f"[Data] Processing {len(csv_files)} CSV files")

        for fn in csv_files:
            df = pd.read_csv(zf.open(fn), sep=";")
            for bid in df["batch"].unique():
                batch_id = int(bid)
                if batch_id in batch_data or batch_id not in batch_labels:
                    continue
                bdf = df[df["batch"] == bid].copy()
                warmup = len(bdf) // 5
                if warmup < 20:
                    continue
                X = np.column_stack(
                    [pd.to_numeric(bdf[s].values[warmup:], errors="coerce") for s in SENSOR_NAMES]
                )
                X = X[~np.isnan(X).any(axis=1)]
                if len(X) < WINDOW_SIZE:
                    continue
                batch_data[batch_id] = [X[:WINDOW_SIZE]]

    # Deterministic even-spaced subsample of the window budget
    all_ids = sorted(batch_data.keys())
    if len(all_ids) > N_MAX_WINDOWS:
        sel = np.linspace(0, len(all_ids) - 1, N_MAX_WINDOWS).round().astype(int)
        keep = {all_ids[i] for i in sorted(set(sel))}
        batch_data = {b: w for b, w in batch_data.items() if b in keep}

    logger.info(f"[Data] Loaded {len(batch_data)} batches (budget {N_MAX_WINDOWS}, evenly spaced over {len(all_ids)})")
    return batch_data, batch_labels


def prepare_batch_tensors(batch_data, batch_labels, sim_mean, sim_std):
    """Prepare tensors for all batches."""
    X_batches = []
    y_batches = []
    batch_ids = []
    
    for bid in sorted(batch_data.keys()):
        windows = batch_data[bid]
        if bid not in batch_labels:
            continue
        
        arr = np.array(windows)  # (n_windows, WINDOW_SIZE, N_SENSORS)
        arr_norm = (arr - sim_mean) / sim_std
        X_batches.append(torch.FloatTensor(arr_norm))
        y_batches.append(batch_labels[bid])
        batch_ids.append(bid)
    
    return X_batches, np.array(y_batches), batch_ids


def train_model(X_sim, X_train_batches, y_train, seed):
    """Train AE on sim, then fine-tune classifier on real batches."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    model = AE().to(DEVICE)
    
    # Phase 1: Pretrain on simulation
    logger.info("    [Train] Phase 1: AE pretraining...")
    opt = optim.Adam(model.parameters(), lr=AE_LEARNING_RATE)
    loader = DataLoader(TensorDataset(X_sim.reshape(-1, N_SENSORS)), batch_size=64, shuffle=True)
    for epoch in range(SIM_EPOCH):
        for (b,) in loader:
            opt.zero_grad()
            recon, _, _ = model(b)
            nn.MSELoss()(recon, b).backward()
            opt.step()
        if epoch % 10 == 0:
            logger.info(f"    [Train] AE epoch {epoch}/{SIM_EPOCH}")
    
    # Phase 2: Fine-tune classifier on real batches
    logger.info("    [Train] Phase 2: Fine-tuning classifier...")
    for p in model.encoder.parameters():
        p.requires_grad = False
    
    # Build training dataset
    X_list = []
    y_list = []
    for i, xb in enumerate(X_train_batches):
        x_flat = xb.reshape(-1, N_SENSORS)  # (n_windows * WINDOW_SIZE, N_SENSORS)
        X_list.append(x_flat)
        y_list.append(torch.full((len(x_flat),), float(y_train[i])))
    
    X_train_flat = torch.cat(X_list)
    y_train_flat = torch.cat(y_list)
    
    logger.info(f"    [Train] Training samples: {len(X_train_flat)}")
    
    opt_ft = optim.Adam(model.classifier.parameters(), lr=AE_LEARNING_RATE)
    loader_ft = DataLoader(TensorDataset(X_train_flat, y_train_flat), batch_size=64, shuffle=True)
    for epoch in range(FT_EPOCH):
        for bx, by in loader_ft:
            opt_ft.zero_grad()
            z = model.encode(bx)
            p = model.classifier(z).squeeze()
            loss = nn.BCELoss()(p, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.classifier.parameters(), 1.0)
            opt_ft.step()
        if epoch % 10 == 0:
            logger.info(f"    [Train] FT epoch {epoch}/{FT_EPOCH}")
    
    return model


def evaluate_model(model, X_test_batches):
    """Evaluate model on test batches."""
    model.eval()
    batch_probas = []
    
    with torch.no_grad():
        for xb in X_test_batches:
            x_flat = xb.reshape(-1, N_SENSORS)
            z = model.encode(x_flat)
            p = model.classifier(z).squeeze().numpy()
            batch_probas.append(float(p.mean()))
    
    return np.array(batch_probas)


def run_cv_once(X_sim, X_batches, y_batches, master_seed):
    """Run one complete 5-fold CV with batch-level split (no leakage)."""
    n_batches = len(y_batches)
    skf = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=master_seed)
    
    fold_aucs = []
    
    for fi, (tr_idx, te_idx) in enumerate(skf.split(np.arange(n_batches), y_batches)):
        logger.info(f"  Fold {fi+1}/{N_CV_FOLDS}")
        X_tr = [X_batches[i] for i in tr_idx]
        y_tr = y_batches[tr_idx]
        X_te = [X_batches[i] for i in te_idx]
        y_te = y_batches[te_idx]
        
        model = train_model(X_sim, X_tr, y_tr, seed=master_seed * 1000 + 100 + fi)
        proba_te = evaluate_model(model, X_te)
        
        if len(np.unique(y_te)) >= 2:
            auc = roc_auc_score(y_te, proba_te)
            fold_aucs.append(round(auc, 4))
            logger.info(f"    AUC={auc:.4f}")
        else:
            logger.warning(f"    Skipped (only one class)")
    
    return fold_aucs


# ===== MAIN =====
logger.info("=" * 60)
logger.info(f"AE+Transfer (No Leakage): {N_RUNS} Runs")
logger.info("=" * 60)

start_time = time.time()

# Load simulation
logger.info("[Setup] Loading simulation data...")
sim_windows = load_simulation()
if not sim_windows:
    raise FileNotFoundError(
        f"Simulation raw data not found under {SIM_DIR}. This script requires the "
        f"external simulation dataset (see code/REPRODUCTION_GUIDE.md); the shipped "
        f"results/ae_transfer_multi_v2.json is the authoritative artifact."
    )
sim_flat = np.vstack(sim_windows)
sim_mean = sim_flat.mean(0)
sim_std = sim_flat.std(0) + 1e-6
X_sim = torch.FloatTensor((sim_flat - sim_mean) / sim_std)
logger.info(f"[Setup] Sim: {len(sim_windows)} windows")

# Load real batches
logger.info("[Setup] Loading real batches...")
batch_data, batch_labels = load_real_batches()
X_batches, y_batches, batch_ids = prepare_batch_tensors(batch_data, batch_labels, sim_mean, sim_std)
logger.info(f"[Setup] Krka: {len(batch_ids)} batches, pos_rate={y_batches.mean():.3f}")

# Run multiple times
all_fold_results = []
all_means = []

for run in range(1, N_RUNS + 1):
    run_start = time.time()
    logger.info(f"\n--- Run {run}/{N_RUNS} (master_seed={run}) ---")
    fold_aucs = run_cv_once(X_sim, X_batches, y_batches, master_seed=run)
    
    all_fold_results.append(fold_aucs)
    mean_auc = np.mean(fold_aucs)
    all_means.append(mean_auc)
    
    run_time = time.time() - run_start
    logger.info(f"  Run {run} complete: {mean_auc:.4f} (time: {run_time/60:.1f} min)")

# Summary
total_time = time.time() - start_time
means_arr = np.array(all_means)
folds_arr = np.array(all_fold_results)

logger.info(f"\n{'='*60}")
logger.info("FINAL SUMMARY (NO LEAKAGE)")
logger.info(f"{'='*60}")

logger.info(f"\n5-fold CV Mean AUC across {N_RUNS} runs:")
logger.info(f"  Values: {[round(v, 4) for v in all_means]}")
logger.info(f"  Overall Mean: {means_arr.mean():.4f} ± {means_arr.std(ddof=1):.4f}")
logger.info(f"  Range: [{means_arr.min():.4f}, {means_arr.max():.4f}]")

logger.info(f"\nPer-fold statistics:")
for fi in range(N_CV_FOLDS):
    fold_vals = folds_arr[:, fi]
    logger.info(f"  Fold {fi+1}: {fold_vals.mean():.4f} ± {fold_vals.std(ddof=1):.4f}")

logger.info(f"\nTotal time: {total_time/3600:.1f} hours")

# Save
summary = {
    "n_runs": N_RUNS,
    "n_folds": N_CV_FOLDS,
    "method": "batch_level_cv_no_leakage",
    "total_time_hours": round(total_time/3600, 2),
    "fold_results": all_fold_results,
    "means": {
        "values": [round(v, 4) for v in all_means],
        "mean": round(float(means_arr.mean()), 4),
        "std": round(float(means_arr.std(ddof=1)), 4),
        "min": round(float(means_arr.min()), 4),
        "max": round(float(means_arr.max()), 4)
    }
}

with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

logger.info(f"\nResults saved to: {OUT_JSON}")
