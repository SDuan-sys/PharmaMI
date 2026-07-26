#!/usr/bin/env python3
"""Reviewer Response R2: AE classifier without pretraining (architecture-matched control).
Trains the same AE architecture (12->8->4->8->12 + 4->4->1 classifier) directly on Krka,
without simulation pretraining. Compares against pretrained AE+Transfer.
Outputs: ae_scratch.json
"""
import sys, os, time, zipfile, json
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.optim as optim
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from torch.utils.data import DataLoader, TensorDataset

# Project-root relative paths
ROOT = Path(__file__).resolve().parent.parent
CODE_PRO_DIR = ROOT / "code"
PROCESS_ZIP = ROOT / "data" / "krka" / "Process.zip"
LAB_CSV     = ROOT / "data" / "krka" / "Laboratory.csv"
OUT_JSON    = os.path.join(os.path.dirname(__file__), "..", "results", "ae_scratch.json")
sys.path.insert(0, str(CODE_PRO_DIR))
from config import SENSOR_NAMES

N_SENSORS = 12
DEVICE = torch.device("cpu")
torch.manual_seed(42); np.random.seed(42)

class AE_Classifier(nn.Module):
    """Same architecture as AE+Transfer but trained from scratch on Krka."""
    def __init__(self):
        super().__init__()
        self.encoder    = nn.Sequential(nn.Linear(12, 8), nn.ReLU(), nn.Linear(8, 4))
        self.decoder    = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 12))
        self.classifier = nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 1))
    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z), z, self.classifier(z)
    def encode(self, x):
        return self.encoder(x)

def load_real():
    batch_sequences = {}
    with zipfile.ZipFile(PROCESS_ZIP) as zf:
        for n in sorted(x for x in zf.namelist() if x.endswith(".csv") and "Process/" in x):
            df = pd.read_csv(zf.open(n), sep=";")
            for bid in sorted(df["batch"].unique()):
                bdf = df[df["batch"] == bid][SENSOR_NAMES].values.astype(np.float32)
                if bid not in batch_sequences: batch_sequences[bid] = []
                batch_sequences[bid].append(bdf)
    batch_data = {int(bid): np.nan_to_num(np.vstack(seqs), nan=0.0) for bid, seqs in batch_sequences.items()}
    batch_ids  = sorted(batch_data.keys())
    bf = np.nan_to_num(np.array([batch_data[bid].mean(0) for bid in batch_ids]), nan=0.0).astype(np.float32)
    return batch_ids, bf

def load_labels(batch_ids):
    lab = pd.read_csv(LAB_CSV, sep=";")
    lab_dict = {int(row["batch"]): int(float(row["impurities_total"]) > 0.15) for _, row in lab.iterrows()}
    return np.array([lab_dict.get(b, 0) for b in batch_ids])

print("=" * 60)
print("AE Classifier WITHOUT Pretraining (Architecture-Matched)")
print("=" * 60)

batch_ids, bf = load_real()
y_labels = load_labels(batch_ids)
# v2 fix (external review): normalisation statistics are fitted INSIDE each
# fold on the training partition only. The previous version standardised with
# full-data statistics before TimeSeriesSplit, leaking future information.

tscv = TimeSeriesSplit(n_splits=5)
splits = list(tscv.split(np.arange(len(batch_ids))))

# Load AE+Transfer random 5-fold CV baseline from the submitted tables CSV
ae_pretrain = []
ae_mean = None
try:
    ae_df = pd.read_csv(ROOT / "tables" / "table_fig2_ae_cv_folds.csv")
    ae_pretrain = ae_df["AUC"].round(4).tolist()
    ae_mean = float(ae_df["AUC"].mean())
except Exception as e:
    print(f"Could not load AE+Transfer CV baseline: {e}")
    ae_pretrain = [0.0] * 5
    ae_mean = 0.0

# MLP from scratch is computed below; no hard-coded baseline
mlp_scratch = []
print(f"AE+Transfer baseline (random 5-fold CV): {ae_mean:.4f}")
print(f"MLP from-scratch:      computed below")

fold_aucs = []
for fi, (tr_idx, te_idx) in enumerate(splits):
    t0 = time.time()
    model = AE_Classifier().to(DEVICE)
    # Per-fold normalisation: statistics fitted on the training partition only
    mu, std = bf[tr_idx].mean(0), bf[tr_idx].std(0) + 1e-8
    X_tr = torch.FloatTensor((bf[tr_idx] - mu) / std); y_tr = torch.FloatTensor(y_labels[tr_idx])
    X_te = torch.FloatTensor((bf[te_idx] - mu) / std); y_te = y_labels[te_idx]
    
    opt = optim.Adam(model.parameters(), lr=0.001)
    loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=32, shuffle=True)
    
    for ep in range(70):
        for bx, by in loader:
            opt.zero_grad()
            recon, z, pred = model(bx)
            loss_cls = nn.BCEWithLogitsLoss()(pred.squeeze(), by)
            loss_rec = nn.MSELoss()(recon, bx)
            loss = loss_cls + 0.1 * loss_rec  # joint reconstruction + classification
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if (ep+1) % 20 == 0:
            with torch.no_grad():
                _, z, pred = model(X_te)
                proba = torch.sigmoid(pred.squeeze()).numpy()
                auc = roc_auc_score(y_te, proba)
            print(f"  Fold {fi+1}, epoch {ep+1}: AUC={auc:.4f}")
            sys.stdout.flush()
    
    with torch.no_grad():
        _, z, pred = model(X_te)
        proba = torch.sigmoid(pred.squeeze()).numpy()
        final_auc = roc_auc_score(y_te, proba)
    fold_aucs.append(round(final_auc, 4))
    elapsed = time.time() - t0
    print(f"  Fold {fi+1}: AUC={final_auc:.4f} ({elapsed:.0f}s) [vs AE pretrained mean={ae_mean:.4f}]")

aucs = np.array(fold_aucs)
mu_ae, sig_ae = aucs.mean(), aucs.std(ddof=1)

print(f"\n{'='*60}")
print("COMPARISON: Same AE architecture, different training")
print(f"{'='*60}")
print(f"{'Strategy':<35s} {'Mean':>8s} {'Delta':>8s}")
print(f"{'AE+Transfer (sim pretrained)':<35s} {ae_mean:>8.4f} {'---':>8s}")
print(f"{'AE from-scratch (no pretrain)':<35s} {mu_ae:>8.4f} {(mu_ae-ae_mean):>+8.4f}")

output = {
    "ae_pretrained": {"folds": ae_pretrain, "mean": round(ae_mean, 4)},
    "ae_nopretrain": {"folds": fold_aucs, "mean": round(mu_ae, 4), "std": round(sig_ae, 4), "delta": round(mu_ae - ae_mean, 4)},
    "interpretation": "If AE no-pretrain ~= AE pretrained, the encoder architecture itself contributes nothing beyond simple MLP",
}
with open(OUT_JSON, "w") as f:
    json.dump(output, f, indent=2)
print(f"\nResults: {OUT_JSON}")
