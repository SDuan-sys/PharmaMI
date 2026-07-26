#!/usr/bin/env python3
"""FDA quality labels, engineered-feature baseline, and 5-fold CV benchmark.

Computes real ROC-AUC values for:
    - FDA_Threshold: ICH Q3B >0.15% impurity threshold as a binary classifier
    - Control_Features: 8 engineered features with XGBoost single split
    - Aggregation: 8 engineered features with 5-fold CV XGBoost

Generates: D_FIX1_fda_thresholds_roc.csv
"""

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from config import (
    DATA_KRIKA,
    ICH_IMPURITY_THRESHOLD,
    N_CV_FOLDS,
    N_XGBOOST_ESTIMATORS,
    PROCESS_ZIP,
    RANDOM_SEED,
    SENSOR_NAMES,
    XGB_LEARNING_RATE,
    XGB_MAX_DEPTH,
    ensure_output_dir,
    load_krka_laboratory,
    logger,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quality_xgboost import _build_features


def _fda_threshold_auc():
    """Use the ICH impurity threshold as a binary classifier."""
    lab = load_krka_laboratory()
    y_true = (lab["impurities_total"] > ICH_IMPURITY_THRESHOLD).astype(int).values
    y_score = lab["impurities_total"].values
    if len(np.unique(y_true)) < 2:
        return 0.5
    return roc_auc_score(y_true, y_score)


def _control_features_auc():
    """XGBoost on 8 engineered features, single 70/30 split."""
    process_csv = DATA_KRIKA / "Process.csv"
    X, y, _ = _build_features(process_csv, PROCESS_ZIP, SENSOR_NAMES)

    rng = np.random.RandomState(RANDOM_SEED)
    n = len(y)
    n_tr = int(n * 0.7)
    idx = rng.permutation(n)
    tr_idx, te_idx = idx[:n_tr], idx[n_tr:]

    model = xgb.XGBClassifier(
        n_estimators=N_XGBOOST_ESTIMATORS,
        max_depth=XGB_MAX_DEPTH,
        learning_rate=XGB_LEARNING_RATE,
        random_state=RANDOM_SEED,
        eval_metric="logloss",
    )
    model.fit(X[tr_idx], y[tr_idx])
    proba = model.predict_proba(X[te_idx])[:, 1]
    return roc_auc_score(y[te_idx], proba)


def _aggregation_cv_auc():
    """XGBoost 5-fold CV on 8 engineered features."""
    process_csv = DATA_KRIKA / "Process.csv"
    X, y, _ = _build_features(process_csv, PROCESS_ZIP, SENSOR_NAMES)

    skf = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    aucs = []
    for tr_idx, te_idx in skf.split(X, y):
        model = xgb.XGBClassifier(
            n_estimators=N_XGBOOST_ESTIMATORS,
            max_depth=XGB_MAX_DEPTH,
            learning_rate=XGB_LEARNING_RATE,
            random_state=RANDOM_SEED,
            eval_metric="logloss",
        )
        model.fit(X[tr_idx], y[tr_idx])
        proba = model.predict_proba(X[te_idx])[:, 1]
        aucs.append(roc_auc_score(y[te_idx], proba))
    return float(np.mean(aucs))


def main() -> int:
    logging.getLogger("pharmami").setLevel(logging.INFO)
    out = ensure_output_dir()

    logger.info("Computing FDA threshold AUC...")
    fda_auc = _fda_threshold_auc()
    logger.info("  FDA_Threshold AUC: %.4f", fda_auc)

    logger.info("Computing 8-feature XGBoost single-split AUC...")
    control_auc = _control_features_auc()
    logger.info("  Control_Features AUC: %.4f", control_auc)

    logger.info("Computing 8-feature XGBoost 5-fold CV AUC...")
    agg_auc = _aggregation_cv_auc()
    logger.info("  Aggregation (5-fold CV) AUC: %.4f", agg_auc)

    results = pd.DataFrame([
        {"Method": "FDA_Threshold", "ROC_AUC": round(fda_auc, 4),
         "Notes": "ICH Q3B >0.15% threshold"},
        {"Method": "Control_Features", "ROC_AUC": round(control_auc, 4),
         "Notes": "8 engineered features (70/30 split)"},
        {"Method": "Aggregation", "ROC_AUC": round(agg_auc, 4),
         "Notes": "8 engineered features (5-fold CV)"},
    ])
    results.to_csv(out / "D_FIX1_fda_thresholds_roc.csv", index=False)
    logger.info("Saved: %s", out / "D_FIX1_fda_thresholds_roc.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
