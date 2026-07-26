#!/usr/bin/env python3
"""Greedy sensor selection for Krka manufacturing.

Adds sensors one by one, each step picking the sensor that maximizes
5-fold XGBoost AUC. Reports cumulative AUC (normalized to final AUC)
and average pairwise correlation of the selected set.

Generates: D_FIX2_sensor_selection.csv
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
    LABORATORY_CSV,
    N_CV_FOLDS,
    N_XGBOOST_ESTIMATORS,
    PROCESS_ZIP,
    RANDOM_SEED,
    SENSOR_NAMES,
    XGB_LEARNING_RATE,
    XGB_MAX_DEPTH,
    ensure_output_dir,
    logger,
)


def _load_batch_sensor_matrix():
    """Load per-batch mean sensor values and labels."""
    import io, zipfile
    lab = pd.read_csv(LABORATORY_CSV, sep=";")
    ql = dict(zip(lab["batch"], (lab["impurities_total"] > 0.15).astype(int)))

    batch_means = {}
    with zipfile.ZipFile(PROCESS_ZIP) as zf:
        for fn in sorted(n for n in zf.namelist() if n.endswith(".csv")):
            df = pd.read_csv(io.BytesIO(zf.read(fn)), sep=";")
            for bn, bdf in df.groupby("batch"):
                if bn not in batch_means:
                    batch_means[bn] = []
                vals = bdf[SENSOR_NAMES].mean().values
                batch_means[bn].append(vals)

    batch_ids = sorted(batch_means.keys())
    X = np.array([np.vstack(batch_means[b]).mean(axis=0) for b in batch_ids])
    y = np.array([ql.get(b, 0) for b in batch_ids])
    # Drop any NaN rows
    mask = ~np.isnan(X).any(axis=1)
    return X[mask], y[mask]


def _cv_auc(X, y):
    """5-fold CV AUC with XGBoost on the given sensor subset."""
    if X.shape[1] == 0:
        return 0.5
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
    logger.info("Greedy Sensor Selection")
    logger.info("=" * 50)

    out = ensure_output_dir()
    X, y = _load_batch_sensor_matrix()
    logger.info("Data: %s, pos rate: %.3f", X.shape, y.mean())

    remaining = set(range(len(SENSOR_NAMES)))
    selected = []
    records = []

    while remaining:
        best_j = None
        best_auc = -1
        for j in remaining:
            cols = selected + [j]
            auc = _cv_auc(X[:, cols], y)
            if auc > best_auc:
                best_auc = auc
                best_j = j

        selected.append(best_j)
        remaining.remove(best_j)

        sel_names = [SENSOR_NAMES[j] for j in selected]
        # avg pairwise correlation
        if len(selected) < 2:
            avg_corr = 0.0
        else:
            sel_corr = np.corrcoef(X[:, selected], rowvar=False)
            triu = sel_corr[np.triu_indices_from(sel_corr, k=1)]
            avg_corr = float(np.mean(np.abs(triu))) if len(triu) else 0.0

        records.append({
            "step": len(selected),
            "sensor": SENSOR_NAMES[best_j],
            "auc": round(best_auc, 4),
            "avg_corr": round(avg_corr, 4),
            "set": ",".join(sel_names),
        })
        logger.info(
            "  Step %2d: add %-10s AUC=%.4f avg|corr|=%.4f",
            len(selected), SENSOR_NAMES[best_j], best_auc, avg_corr,
        )

    df = pd.DataFrame(records)
    max_auc = df["auc"].max()
    df["info_frac"] = (df["auc"] / max_auc).round(4)
    df = df[["step", "sensor", "info_frac", "avg_corr", "set"]]
    df.to_csv(out / "D_FIX2_sensor_selection.csv", index=False)

    logger.info("Top 3 sensors selected: %s", ", ".join(df["sensor"].head(3).tolist()))
    logger.info("Done: %s", out / "D_FIX2_sensor_selection.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
