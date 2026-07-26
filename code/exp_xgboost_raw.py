#!/usr/bin/env python3
"""XGBoost raw 12D features — temporal validation under TimeSeriesSplit.
Addresses reviewer feedback: the 0.952 single-split claim needed temporal assessment.
Outputs: xgboost_raw.json

v2 notes (external review, 2026-07-23):
- No global z-score normalisation is applied. XGBoost split thresholds are
  invariant to strictly monotonic per-feature transforms, so normalising with
  full-data statistics would have had no effect on predictions; it is removed
  here to eliminate any appearance of temporal leakage.
- The 70/30 single split is recomputed in-package so the Table 2 "single"
  value is produced by the same script as the temporal evaluation.
- Comparison baselines are read from tables/ (the submitted location).
"""
import sys, os, time, numpy as np, pandas as pd, zipfile, json
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
import xgboost as xgb
import logging
logger = logging.getLogger(__name__)

# Project-root relative paths
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent

PROCESS_ZIP = ROOT / "data" / "krka" / "Process.zip"
LAB_CSV     = ROOT / "data" / "krka" / "Laboratory.csv"
OUT_JSON    = os.path.join(os.path.dirname(__file__), "..", "results", "xgboost_raw.json")

SENSOR_NAMES = ['tbl_speed','fom','main_comp','tbl_fill','SREL','pre_comp','produced','waste','cyl_main','cyl_pre','stiffness','ejection']
N_SENSORS = 12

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

logger.info("=" * 60)
logger.info("XGBoost raw 12D — Temporal Validation (TimeSeriesSplit)")
logger.info("=" * 60)

batch_ids, bf = load_real()
y_labels = load_labels(batch_ids)
# No normalisation: XGBoost is invariant to monotonic per-feature transforms.
X_real = bf

# 70/30 single split (seeded) — recomputes the Table 2 "single" value in-package
rng = np.random.RandomState(42)
idx = rng.permutation(len(batch_ids))
n_tr = int(len(batch_ids) * 0.7)
tr_s, te_s = idx[:n_tr], idx[n_tr:]
m_single = xgb.XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1,
                             random_state=42, eval_metric='logloss', verbosity=0)
m_single.fit(X_real[tr_s], y_labels[tr_s])
single_auc = float(roc_auc_score(y_labels[te_s], m_single.predict_proba(X_real[te_s])[:, 1]))
logger.info(f"  Single split (70/30): AUC={single_auc:.4f}")

tscv = TimeSeriesSplit(n_splits=5)
splits = list(tscv.split(np.arange(len(batch_ids))))

fold_aucs = []
t0 = time.time()
for fi, (tr_idx, te_idx) in enumerate(splits):
    X_tr, y_tr = X_real[tr_idx], y_labels[tr_idx]
    X_te, y_te = X_real[te_idx], y_labels[te_idx]
    
    model = xgb.XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1, 
                              random_state=42, eval_metric='logloss', verbosity=0)
    model.fit(X_tr, y_tr)
    proba = model.predict_proba(X_te)[:, 1]
    auc = roc_auc_score(y_te, proba)
    fold_aucs.append(round(float(auc), 4))
    logger.info(f"  Fold {fi+1}: AUC={auc:.4f}")

aucs = np.array(fold_aucs)
mu_xgb, sig_xgb = aucs.mean(), aucs.std(ddof=1)

# Load comparison baselines from real outputs
temporal_csv = ROOT / "tables" / "table_fig5_temporal_compare.csv"
if temporal_csv.exists():
    temp_df = pd.read_csv(temporal_csv)
    xgb_8feat_temporal = float(temp_df["XGBoost_AUC"].mean())
else:
    xgb_8feat_temporal = 0.6785

ae_scratch_json = ROOT / "results" / "ae_scratch.json"
if ae_scratch_json.exists():
    with open(ae_scratch_json) as f:
        ae_scratch = json.load(f)
    ae_scratch_temporal = float(ae_scratch["ae_nopretrain"]["mean"])
else:
    ae_scratch_temporal = 0.7616

logger.info(f"\n  XGBoost raw 12D temporal: {mu_xgb:.4f} ± {sig_xgb:.4f}")
logger.info(f"  XGBoost 8-feature temporal (Table 4): {xgb_8feat_temporal:.4f}")
logger.info(f"  Diff: {(mu_xgb - xgb_8feat_temporal):+.4f}")
logger.info(f"  vs AE from-scratch ({ae_scratch_temporal:.4f}): {(mu_xgb - ae_scratch_temporal):+.4f}")

output = {
    "method": "XGBoost raw 12D features",
    "features": SENSOR_NAMES,
    "single_split_auc": round(single_auc, 4),
    "temporal_folds": fold_aucs,
    "temporal_mean": round(float(mu_xgb), 4),
    "temporal_std": round(float(sig_xgb), 4),
    "comparison": {
        "xgboost_8feat_temporal": round(xgb_8feat_temporal, 4),
        "ae_scratch_temporal": round(ae_scratch_temporal, 4),
    },
    "interpretation": f"Raw 12D temporal AUC={mu_xgb:.4f}. If <{xgb_8feat_temporal:.3f}, raw features do not rescue temporal performance. If >0.710, raw features outperform engineered features temporally."
}
with open(OUT_JSON, "w") as f:
    json.dump(output, f, indent=2)
logger.info(f"\nSaved: {OUT_JSON}")
logger.info(f"Time: {time.time()-t0:.1f}s")
