#!/usr/bin/env python3
"""Reviewer Response: MLP from-scratch baseline (no transfer learning).
Trains MLP classifier directly on Krka raw 12D data, evaluates under TimeSeriesSplit.
Compares against AE+Transfer baseline to quantify transfer learning gain.
Outputs: mlp_baseline.json
"""
import sys, os, time, zipfile, json
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.optim as optim
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from torch.utils.data import DataLoader, TensorDataset
import logging
logger = logging.getLogger(__name__)

# Project-root relative paths
ROOT = Path(__file__).resolve().parent.parent
CODE_PRO_DIR = ROOT / "code"
PROCESS_ZIP = ROOT / "data" / "krka" / "Process.zip"
LAB_CSV     = ROOT / "data" / "krka" / "Laboratory.csv"
OUT_JSON    = os.path.join(os.path.dirname(__file__), "..", "results", "mlp_baseline.json")

sys.path.insert(0, str(CODE_PRO_DIR))
from config import SENSOR_NAMES

N_SENSORS = 12
N_EPOCHS  = 70  # Same total training as AE+Transfer (40 pretrain + 30 finetune)
DEVICE = torch.device("cpu")
torch.manual_seed(42)
np.random.seed(42)

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(N_SENSORS, 8), nn.ReLU(),
            nn.Linear(8, 4), nn.ReLU(),
            nn.Linear(4, 4), nn.ReLU(),
            nn.Linear(4, 1)
        )
    def forward(self, x):
        return self.net(x)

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
    bf = np.nan_to_num(np.array([batch_data[bid].mean(0) for bid in batch_ids]), nan=0.0).astype(np.float32)
    return batch_ids, bf

def load_labels(batch_ids):
    lab = pd.read_csv(LAB_CSV, sep=";")
    lab_dict = {int(row["batch"]): int(float(row["impurities_total"]) > 0.15) for _, row in lab.iterrows()}
    return np.array([lab_dict.get(b, 0) for b in batch_ids])

# ===== MAIN =====
logger.info("=" * 60)
logger.info("MLP From-Scratch Baseline (No Transfer)")
logger.info("=" * 60)

batch_ids, bf = load_real()
y_labels = load_labels(batch_ids)
mu, std = bf.mean(0), bf.std(0) + 1e-8
X_real = torch.FloatTensor((bf - mu) / std)
logger.info(f"Krka: {len(batch_ids)} batches, pos_rate={y_labels.mean():.3f}")

tscv   = TimeSeriesSplit(n_splits=5)
splits = list(tscv.split(np.arange(len(batch_ids))))

# Load AE+Transfer random 5-fold CV baseline from the repository CSV (not fold-matched, used as overall reference)
ae_baseline = []
ae_mean = None
try:
    ae_df = pd.read_csv(ROOT / "analysis_output" / "table_fig2_ae_cv_folds.csv")
    ae_baseline = ae_df["AUC"].round(4).tolist()
    ae_mean = float(ae_df["AUC"].mean())
except Exception as e:
    logger.warning("Could not load AE+Transfer CV baseline: %s", e)
    ae_baseline = [0.0] * 5
    ae_mean = 0.0
logger.info(f"AE+Transfer baseline (random 5-fold CV): {ae_mean:.4f}")

fold_aucs = []
for fi, (tr_idx, te_idx) in enumerate(splits):
    t0 = time.time()
    model = MLP().to(DEVICE)
    X_tr = X_real[tr_idx]; y_tr = torch.FloatTensor(y_labels[tr_idx])
    X_te = X_real[te_idx]; y_te = y_labels[te_idx]
    
    opt = optim.Adam(model.parameters(), lr=0.001)
    loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=32, shuffle=True)
    loss_fn = nn.BCEWithLogitsLoss()
    
    for ep in range(N_EPOCHS):
        for bx, by in loader:
            opt.zero_grad()
            loss = loss_fn(model(bx).squeeze(), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if (ep+1) % 20 == 0:
            with torch.no_grad():
                logits = model(X_te).squeeze().numpy()
                proba  = 1.0 / (1.0 + np.exp(-np.clip(logits, -50, 50)))
                auc = roc_auc_score(y_te, proba)
            logger.info(f"  Fold {fi+1}, epoch {ep+1}: AUC={auc:.4f}")
            sys.stdout.flush()
    
    with torch.no_grad():
        logits = model(X_te).squeeze().numpy()
        proba  = 1.0 / (1.0 + np.exp(-np.clip(logits, -50, 50)))
        final_auc = roc_auc_score(y_te, proba)
    fold_aucs.append(round(final_auc, 4))
    elapsed = time.time() - t0
    logger.info(f"  Fold {fi+1} final: AUC={final_auc:.4f}  ({elapsed:.0f}s) vs AE pretrained mean={ae_mean:.4f}")
    sys.stdout.flush()

aucs = np.array(fold_aucs)
mu_mlp, sig_mlp = aucs.mean(), aucs.std(ddof=1)
delta = mu_mlp - ae_mean

logger.info(f"\n{'='*60}")
logger.info(f"FINAL SUMMARY")
logger.info(f"{'='*60}")
logger.info(f"{'Strategy':<30s} {'Mean':>8s} {'Std':>8s} {'Delta':>8s}")
logger.info(f"{'AE+Transfer (baseline)':<30s} {ae_mean:>8.4f} {'---':>8s} {'---':>8s}")
logger.info(f"{'MLP from-scratch':<30s} {mu_mlp:>8.4f} {sig_mlp:>8.4f} {delta:>+8.4f}")
if delta > 0.05:
    logger.info(">>> MLP from-scratch OUTPERFORMS AE+Transfer: simulation pretraining is harmful")
elif delta < -0.05:
    logger.info(">>> AE+Transfer OUTPERFORMS MLP: transfer learning provides gain despite instability")
else:
    logger.info(">>> ~Equivalent: transfer learning provides negligible temporal gain")

output = {
    "ae_transfer_baseline": {"folds": ae_baseline, "mean": round(ae_mean, 4)},
    "mlp_from_scratch": {"folds": fold_aucs, "mean": round(mu_mlp, 4), "std": round(sig_mlp, 4), "delta": round(delta, 4)},
    "config": {"n_epochs": N_EPOCHS, "architecture": "12->8->4->4->1 ReLU", "lr": 0.001, "optimizer": "Adam"},
}
with open(OUT_JSON, "w") as f:
    json.dump(output, f, indent=2)
logger.info(f"\nResults saved to: {OUT_JSON}")
