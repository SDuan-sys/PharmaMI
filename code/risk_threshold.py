#!/usr/bin/env python3
"""Economic optimal threshold analysis with proper train/val/test split.

Computes F1, FNR, FPR at multiple cost ratios (FN/FP).
Generates a single canonical output: table_s05_economic_threshold.csv
"""

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import f1_score, roc_auc_score

from config import (
    DATA_KRIKA,
    N_XGBOOST_ESTIMATORS,
    PROCESS_ZIP,
    RANDOM_SEED,
    SENSOR_NAMES,
    XGB_LEARNING_RATE,
    XGB_MAX_DEPTH,
    ensure_output_dir,
    logger,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quality_xgboost import _build_features

COST_RATIOS = [0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]


def _find_optimal_threshold(y_val, proba_val, cost_ratio):
    """Find threshold minimizing cost = FN * cost_ratio + FP."""
    thresholds = np.linspace(0.01, 0.99, 100)
    costs = []
    for t in thresholds:
        pred = (proba_val >= t).astype(int)
        fn = np.sum((pred == 0) & (y_val == 1))
        fp = np.sum((pred == 1) & (y_val == 0))
        costs.append(fn * cost_ratio + fp)
    return thresholds[int(np.argmin(costs))]


def _evaluate_at_threshold(y_test, proba_test, threshold):
    """Compute F1, FNR, FPR at a given threshold."""
    pred = (proba_test >= threshold).astype(int)
    f1 = f1_score(y_test, pred, zero_division=0)
    fn = np.sum((pred == 0) & (y_test == 1))
    fp = np.sum((pred == 1) & (y_test == 0))
    tp = np.sum((pred == 1) & (y_test == 1))
    tn = np.sum((pred == 0) & (y_test == 0))
    fnr = fn / max(fn + tp, 1) * 100
    fpr = fp / max(fp + tn, 1) * 100
    return f1, fnr, fpr


def main() -> int:
    logging.getLogger("pharmami").setLevel(logging.INFO)
    out = ensure_output_dir()

    process_csv = DATA_KRIKA / "Process.csv"
    X, y, _ = _build_features(process_csv, PROCESS_ZIP, SENSOR_NAMES)

    rng = np.random.RandomState(RANDOM_SEED)
    n = len(y)
    idx = rng.permutation(n)
    n_tr = int(n * 0.6)
    n_val = int(n * 0.2)
    tr_idx = idx[:n_tr]
    val_idx = idx[n_tr : n_tr + n_val]
    te_idx = idx[n_tr + n_val :]

    model = xgb.XGBClassifier(
        n_estimators=N_XGBOOST_ESTIMATORS,
        max_depth=XGB_MAX_DEPTH,
        learning_rate=XGB_LEARNING_RATE,
        random_state=RANDOM_SEED,
        eval_metric="logloss",
    )
    model.fit(X[tr_idx], y[tr_idx])
    proba_val = model.predict_proba(X[val_idx])[:, 1]
    proba_te = model.predict_proba(X[te_idx])[:, 1]

    test_auc = roc_auc_score(y[te_idx], proba_te)
    logger.info("Test AUC: %.4f", test_auc)

    records = []
    for ratio in COST_RATIOS:
        thr = _find_optimal_threshold(y[val_idx], proba_val, ratio)
        f1, fnr, fpr = _evaluate_at_threshold(y[te_idx], proba_te, thr)
        records.append({
            "FN_FP_Ratio": ratio,
            "Threshold_Val": round(thr, 4),
            "Test_F1": round(f1, 4),
            "Test_FNR": round(fnr, 1),
            "Test_FPR": round(fpr, 1),
        })
        logger.info(
            "  Ratio %.1f: threshold=%.3f F1=%.4f FNR=%.1f FPR=%.1f",
            ratio, thr, f1, fnr, fpr,
        )

    thresholds = pd.DataFrame(records)
    path = out / "table_s05_economic_threshold.csv"
    thresholds.to_csv(path, index=False)
    logger.info("Saved: %s (%d cost ratios)", path, len(thresholds))

    # Remove legacy duplicate if present
    legacy = out / "table_s06_economic_threshold.csv"
    if legacy.exists():
        legacy.unlink()
        logger.info("Removed legacy duplicate: %s", legacy)

    return 0


if __name__ == "__main__":
    sys.exit(main())
