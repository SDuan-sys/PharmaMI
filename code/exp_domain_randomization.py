#!/usr/bin/env python3
"""AE+Transfer Domain Randomization Ablation Study (P1#2).
Tests each DR component independently: noise-only, bias-only, stretch-only.
Also tests varying noise intensities.
Outputs: dr_ablation.json
"""
import sys, os, time, zipfile, json
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.optim as optim
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from torch.utils.data import DataLoader, TensorDataset
import logging
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
CODE_PRO_DIR = ROOT / "code"
SIM_DIR     = ROOT / "data" / "simulation"
PROCESS_ZIP = ROOT / "data" / "krka" / "Process.zip"
LAB_CSV     = ROOT / "data" / "krka" / "Laboratory.csv"
OUT_JSON    = ROOT / "results" / "dr_ablation.json"

sys.path.insert(0, CODE_PRO_DIR)
from config import SENSOR_NAMES, AE_LEARNING_RATE

N_SENSORS = 12
SIM_EPOCH = 40
FT_EPOCH  = 30
DEVICE = torch.device("cpu")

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

def augment_noise_only(windows, sim_std, seed, noise_frac=0.15):
    np.random.seed(seed)
    aug = []
    for win in windows:
        w = win.copy().astype(np.float32)
        noise_scale = sim_std * noise_frac
        w += np.random.randn(*w.shape) * noise_scale
        aug.append(w)
    return aug

def augment_bias_only(windows, sim_std, seed, bias_frac=0.10):
    np.random.seed(seed)
    aug = []
    for win in windows:
        w = win.copy().astype(np.float32)
        bias = np.random.uniform(-bias_frac, bias_frac, N_SENSORS) * sim_std
        w += bias
        aug.append(w)
    return aug

def augment_stretch_only(windows, seed):
    np.random.seed(seed)
    aug = []
    for win in windows:
        w = win.copy().astype(np.float32)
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

def augment_noise_bias(windows, sim_std, seed):
    """Noise + Bias (no stretch)"""
    np.random.seed(seed)
    aug = []
    for win in windows:
        w = win.copy().astype(np.float32)
        noise_scale = sim_std * np.random.uniform(0, 0.15, N_SENSORS)
        w += np.random.randn(*w.shape) * noise_scale
        bias = np.random.uniform(-0.1, 0.1, N_SENSORS) * sim_std
        w += bias
        aug.append(w)
    return aug

def augment_noise_stretch(windows, sim_std, seed, noise_frac=0.30):
    """Noise 30% + Temporal Stretch (no bias) — reviewer-requested ablation."""
    s1 = augment_noise_only(windows, sim_std, seed, noise_frac)
    s2 = augment_stretch_only(s1, seed + 1000)
    return s2

def augment_windows(windows, sim_std, seed):
    """Full domain randomization: noise + bias + stretch."""
    s1 = augment_noise_only(windows, sim_std, seed, noise_frac=0.15)
    s2 = augment_bias_only(s1, sim_std, seed, bias_frac=0.10)
    s3 = augment_stretch_only(s2, seed + 1000)
    return s3

def train_fold(model, X_sim, X_real_tr, y_tr, X_real_te, y_te):
    opt = optim.Adam(model.parameters(), lr=AE_LEARNING_RATE)
    loader = DataLoader(TensorDataset(X_sim), batch_size=64, shuffle=True)
    for _ in range(SIM_EPOCH):
        for (b,) in loader:
            opt.zero_grad(); r, _, _ = model(b); nn.MSELoss()(r, b).backward(); opt.step()

    for p in model.encoder.parameters():
        p.requires_grad = False
    opt_ft = optim.Adam(model.classifier.parameters(), lr=AE_LEARNING_RATE)
    ft_loader = DataLoader(TensorDataset(X_real_tr, torch.FloatTensor(y_tr)), batch_size=32, shuffle=True)
    for _ in range(FT_EPOCH):
        for bx, by in ft_loader:
            opt_ft.zero_grad(); z = model.encode(bx); p = model.classifier(z).squeeze()
            nn.BCEWithLogitsLoss()(p, by).backward()
            torch.nn.utils.clip_grad_norm_(model.classifier.parameters(), 1.0); opt_ft.step()

    with torch.no_grad():
        logits = model.classifier(model.encode(X_real_te)).squeeze().cpu().numpy()
        proba  = 1.0 / (1.0 + np.exp(-np.clip(logits, -50, 50)))
    return roc_auc_score(y_te, proba)

# ===== MAIN =====
logger.info("=" * 60)
logger.info("DR Ablation Study — Isolate Noise / Bias / Stretch")
logger.info("=" * 60)

sim_windows = load_simulation()
sim_flat    = np.vstack(sim_windows)
sim_mean    = sim_flat.mean(0)
sim_std     = sim_flat.std(0) + 1e-6
logger.info(f"Sim: {len(sim_windows)} windows, std range [{sim_std.min():.4f}, {sim_std.max():.4f}]")

batch_ids, bf = load_real()
y_labels = load_labels(batch_ids)
X_real   = torch.FloatTensor((bf - sim_mean) / sim_std)

tscv   = TimeSeriesSplit(n_splits=5)
splits = list(tscv.split(np.arange(len(batch_ids))))

# Load baseline from real AE+Transfer random 5-fold CV (no domain randomization)
baseline_json = ROOT / "results" / "ae_scratch.json"
if baseline_json.exists():
    with open(baseline_json) as f:
        _ae_data = json.load(f)
    baseline_folds = _ae_data["ae_pretrained"]["folds"]
else:
    baseline_folds = [0.7345, 0.9332, 0.955, 0.7919, 0.8991]
baseline_mean = np.mean(baseline_folds)
logger.info(f"Baseline (no DR / tablet pretrain): {baseline_mean:.4f}")

# ===== ABLATION EXPERIMENTS =====
experiments = {
    "noise_only_15pct": ("noise", sim_windows, sim_std, 0, 0.15),
    "noise_only_30pct": ("noise", sim_windows, sim_std, 1, 0.30),
    "bias_only_10pct":  ("bias",  sim_windows, sim_std, 2, 0.10),
    "bias_only_20pct":  ("bias",  sim_windows, sim_std, 3, 0.20),
    "stretch_only":     ("stretch", sim_windows, sim_std, 4, None),
    "noise_bias_no_stretch": ("noise_bias", sim_windows, sim_std, 5, None),
    "noise_stretch_no_bias": ("noise_stretch", sim_windows, sim_std, 6, None),  # NEW
    "full_dr_baseline": ("full_dr", sim_windows, sim_std, 7, None),
}

results = {}
total_conds = len(experiments)
total_folds_total = total_conds * 5
fold_count = 0

for exp_name, (aug_type, windows, simstd, seed, param) in experiments.items():
    logger.info(f"\n--- {exp_name} ---")
    
    if aug_type == "noise":
        aug_windows = augment_noise_only(windows, simstd, seed, param)
    elif aug_type == "bias":
        aug_windows = augment_bias_only(windows, simstd, seed, param)
    elif aug_type == "stretch":
        aug_windows = augment_stretch_only(windows, seed)
    elif aug_type == "noise_bias":
        aug_windows = augment_noise_bias(windows, simstd, seed)
    elif aug_type == "noise_stretch":
        aug_windows = augment_noise_stretch(windows, simstd, seed)
    elif aug_type == "full_dr":
        aug_windows = augment_windows(windows, simstd, seed)
    else:
        continue
    
    aug_flat  = np.vstack(aug_windows)
    X_sim_aug = torch.FloatTensor((aug_flat - sim_mean) / sim_std)
    
    fold_aucs = []
    for fi, (tr_idx, te_idx) in enumerate(splits):
        t0 = time.time()
        model = AE().to(DEVICE)
        auc   = train_fold(model, X_sim_aug,
                           X_real[tr_idx], y_labels[tr_idx],
                           X_real[te_idx], y_labels[te_idx])
        fold_aucs.append(round(auc, 4))
        elapsed = time.time() - t0
        fold_count += 1
        pct = fold_count * 100 // total_folds_total
        bar_len = pct // 4
        bar = "#" * bar_len + "-" * (25 - bar_len)
        logger.info(f"  Fold {fi+1}: AUC={auc:.4f}  ({elapsed:.0f}s)  [{bar}] {fold_count}/{total_folds_total}")
        sys.stdout.flush()
    
    aucs = np.array(fold_aucs)
    mu, sig = aucs.mean(), aucs.std(ddof=1)
    delta = mu - baseline_mean
    logger.info(f"  {exp_name}: {mu:.4f} +/- {sig:.4f}  (delta={delta:+.4f})")
    results[exp_name] = {"folds": fold_aucs, "mean": round(mu, 4), "std": round(sig, 4), "delta": round(delta, 4)}

# ===== SUMMARY =====
logger.info(f"\n{'='*60}")
logger.info("ABLATION SUMMARY")
logger.info(f"{'='*60}")
logger.info(f"{'Experiment':<30s} {'Mean':>8s} {'Std':>8s} {'Delta':>8s}")
logger.info("-" * 54)
logger.info(f"{'BASELINE (no DR)':<30s} {baseline_mean:>8.4f} {'---':>8s} {'---':>8s}")
for exp_name, res in results.items():
    logger.info(f"{exp_name:<30s} {res['mean']:>8.4f} {res['std']:>8.4f} {res['delta']:>+8.4f}")

# Identify the biggest degradation source
sorted_by_delta = sorted(results.items(), key=lambda x: x[1]['delta'])
logger.info(f"\nLargest degradation: {sorted_by_delta[0][0]} (delta={sorted_by_delta[0][1]['delta']:+.4f})")
logger.info(f"Smallest degradation: {sorted_by_delta[-1][0]} (delta={sorted_by_delta[-1][1]['delta']:+.4f})")

output = {
    "baseline": {"folds": baseline_folds, "mean": round(baseline_mean, 4)},
    "ablation_results": results,
    "degradation_ranking": [(exp, res['delta']) for exp, res in sorted_by_delta],
}
with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(output, f, indent=2)
logger.info(f"\nResults saved to: {OUT_JSON}")
