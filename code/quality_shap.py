#!/usr/bin/env python3
"""SHAP feature importance, decision curve analysis, and risk calibration.

Analyses:
  - Permutation feature importance (sklearn built-in)
  - Decision curve analysis (net benefit vs threshold)
  - Probability calibration (reliability diagram)
  - Risk score binning (low to high)
  - Cross-product generalization (if product codes available)
"""

import io
import zipfile
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.metrics import roc_auc_score

from config import (
    DATA_KRIKA,
    FEATURE_NAMES,
    ICH_IMPURITY_THRESHOLD,
    N_PERMUTATION_REPEATS_IMP,
    N_XGBOOST_ESTIMATORS,
    OUTPUT_ROOT,
    PROCESS_ZIP,
    RANDOM_SEED,
    SENSOR_NAMES,
    XGB_MAX_DEPTH,
    ensure_output_dir,
    logger,
)

N_SENSORS = len(SENSOR_NAMES)

def _load_features() -> Tuple[np.ndarray, np.ndarray, List[str], pd.DataFrame]:
    """Load feature matrix, labels, and QC DataFrame.

    Returns:
        (X, y, feature_names, qc_df) tuple.
    """
    qc = pd.read_csv(str(DATA_KRIKA / "Process.csv"), sep=";")
    feat_names = list(FEATURE_NAMES[:6])
    X_feats = qc[feat_names].fillna(0).values
    y_fda = (qc["Total impurities"] > ICH_IMPURITY_THRESHOLD).astype(int).values

    weekend = (qc["weekend"].str.lower().str.strip() == "yes").astype(int).values
    X_feats = np.column_stack([X_feats, weekend])
    feat_names.append("weekend")

    # Batch anomaly scores
    z = zipfile.ZipFile(str(PROCESS_ZIP))
    batch_zscores: List[float] = []
    for fn in sorted([n for n in z.namelist() if n.endswith(".csv")])[:5]:
        df = pd.read_csv(io.BytesIO(z.read(fn)), sep=";")
        for bn in df["batch"].unique()[:50]:
            bdf = df[df["batch"] == bn].copy()
            warmup = len(bdf) // 5
            if warmup < 10:
                continue
            Xs = np.column_stack(
                [pd.to_numeric(bdf[s].values[warmup:], errors="coerce") for s in SENSOR_NAMES]
            )
            Xs = Xs[~np.isnan(Xs).any(axis=1)]
            if len(Xs) < 50:
                continue
            if len(Xs) > 500:
                Xs = Xs[:500]
            zs_arr = np.zeros((len(Xs), N_SENSORS))
            for j in range(N_SENSORS):
                m = np.mean(Xs[:, j])
                s = max(1e-6, np.std(Xs[:, j]))
                zs_arr[:, j] = np.abs(Xs[:, j] - m) / s
            max_z = np.max(zs_arr, axis=1)
            t95 = np.percentile(max_z, 95)
            if np.sum(max_z > t95) > 0:
                batch_zscores.append(float(np.mean(max_z[max_z > t95])))
            else:
                batch_zscores.append(float(t95))
    z.close()

    while len(batch_zscores) < len(X_feats):
        batch_zscores.append(float(np.mean(batch_zscores)) if batch_zscores else 0.0)
    X_feats = np.column_stack([X_feats, np.array(batch_zscores[: len(X_feats)])])
    feat_names.append("anomaly_score")

    return X_feats, y_fda, feat_names, qc

def _net_benefit(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> float:
    """Compute decision curve net benefit.

    Net benefit = TP_rate - FP_rate * (threshold / (1 - threshold))

    Args:
        y_true: True binary labels.
        y_prob: Predicted probabilities.
        threshold: Decision threshold.

    Returns:
        Net benefit value.
    """
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    n = len(y_true)
    nb = tp / n - fp / n * (threshold / (1 - threshold))
    return nb

def _run_shap_importance(
    X: np.ndarray,
    y: np.ndarray,
    feat_names: List[str],
    rf: RandomForestClassifier,
    out_dir: str,
) -> pd.DataFrame:
    """Compute permutation feature importance.

    Args:
        X: Feature matrix.
        y: Labels.
        feat_names: Feature names.
        rf: Trained RandomForest model.
        out_dir: Output directory.

    Returns:
        DataFrame with importance scores.
    """
    pi = permutation_importance(
        rf,
        X,
        y,
        n_repeats=N_PERMUTATION_REPEATS_IMP,
        random_state=RANDOM_SEED,
        scoring="roc_auc",
    )
    imp_df = pd.DataFrame({
        "feature": feat_names,
        "importance_mean": pi.importances_mean,
        "importance_std": pi.importances_std,
        "rank": np.argsort(np.argsort(pi.importances_mean))[::-1] + 1,
    }).sort_values("importance_mean", ascending=False)

    logger.info("Permutation Feature Importance (RF):")
    for _, r in imp_df.iterrows():
        logger.info(
            "  %-25s importance=%.4f +/- %.4f",
            r["feature"],
            r["importance_mean"],
            r["importance_std"],
        )

    # Top-3 features simple model
    top3 = imp_df.iloc[:3]["feature"].tolist()
    top3_idx = [feat_names.index(f) for f in top3]
    lr_top3 = LogisticRegression(max_iter=1000).fit(X[:, top3_idx], y)
    proba_top3 = lr_top3.predict_proba(X[:, top3_idx])[:, 1]
    auc_top3 = roc_auc_score(y, proba_top3)
    logger.info("Top-3 feature AUC: %.4f (vs all features: --)", auc_top3)

    imp_df.to_csv(out_dir + "/D_FINAL_shap_importance.csv", index=False)
    return imp_df

def _run_decision_curve(
    y: np.ndarray,
    proba_rf: np.ndarray,
    out_dir: str,
) -> pd.DataFrame:
    """Run decision curve analysis.

    Args:
        y: True labels.
        proba_rf: RF predicted probabilities.
        out_dir: Output directory.

    Returns:
        DataFrame with net benefit per threshold.
    """
    thresholds = np.linspace(0.01, 0.99, 50)
    dca_results: List[Dict[str, object]] = []

    for t in thresholds:
        nb = _net_benefit(y, proba_rf, t)
        dca_results.append({"threshold": round(t, 3), "net_benefit": round(nb, 4), "model": "RF"})

    for t in thresholds:
        nb_all = _net_benefit(y, np.ones(len(y)), t)
        dca_results.append({
            "threshold": round(t, 3),
            "net_benefit": round(nb_all, 4),
            "model": "Treat All",
        })

    for t in thresholds:
        dca_results.append({
            "threshold": round(t, 3),
            "net_benefit": 0.0,
            "model": "Treat None",
        })

    dca_df = pd.DataFrame(dca_results)

    rf_nb = dca_df[dca_df["model"] == "RF"].set_index("threshold")["net_benefit"]
    all_nb = dca_df[dca_df["model"] == "Treat All"].set_index("threshold")["net_benefit"]
    advantage = (rf_nb - all_nb).dropna()
    if len(advantage) > 0:
        best_t = advantage.idxmax()
        best_v = advantage.max()
        logger.info(
            "Best clinical threshold: %.3f (NB advantage: %.4f)",
            best_t,
            best_v,
        )
        logger.info("Above treat-all for %d/%d thresholds", int(sum(advantage > 0)), len(advantage))

    dca_df.to_csv(out_dir + "/D_FINAL_decision_curve.csv", index=False)
    return dca_df

def _run_calibration(
    y: np.ndarray,
    proba_rf: np.ndarray,
    out_dir: str,
) -> None:
    """Run probability calibration and risk score binning.

    Args:
        y: True labels.
        proba_rf: RF predicted probabilities.
        out_dir: Output directory.
    """
    prob_true, prob_pred = calibration_curve(y, proba_rf, n_bins=10)
    cal_df = pd.DataFrame({"predicted_prob": prob_pred, "observed_freq": prob_true})
    cal_df.to_csv(out_dir + "/D_FINAL_calibration.csv", index=False)

    for i, (p, t) in enumerate(zip(prob_pred, prob_true)):
        logger.info("Bin %d: predicted=%.3f, observed=%.3f", i + 1, p, t)

    # Risk score mapping: 0-100
    risk_score = (proba_rf * 100).astype(int)
    risk_bins = pd.cut(
        risk_score,
        bins=[0, 20, 40, 60, 80, 100],
        labels=["Low", "Low-Med", "Medium", "Med-High", "High"],
    )
    risk_summary = pd.Series(risk_bins).value_counts().sort_index()
    logger.info("Risk score distribution:")
    for k, v in risk_summary.items():
        fail_rate = y[risk_bins == k].mean() if v > 0 else 0
        logger.info(
            "  %s: %d batches (%.1f%%), fail rate=%.3f",
            k,
            v,
            v / len(y) * 100,
            fail_rate,
        )

    pd.DataFrame({
        "risk_score": risk_score,
        "risk_category": risk_bins,
        "true_label": y,
    }).to_csv(out_dir + "/D_FINAL_risk_scores.csv", index=False)

def _run_cross_product(
    qc: pd.DataFrame,
    y: np.ndarray,
    proba_rf: np.ndarray,
) -> None:
    """Check cross-product generalization if multiple product codes exist.

    Args:
        qc: Process.csv DataFrame.
        y: Labels.
        proba_rf: RF predictions.
    """
    if "code" in qc.columns and qc["code"].nunique() > 1:
        codes = qc["code"].unique()
        logger.info("Product codes: %d", len(codes))
        for code in codes[:4]:
            code_mask = (qc["code"] == code).values
            n_code = int(code_mask.sum())
            fail_rate_code = y[code_mask].mean()
            if n_code > 10 and y[code_mask].std() > 0:
                auc_code = roc_auc_score(y[code_mask], proba_rf[code_mask])
            else:
                auc_code = 0.5
            logger.info(
                "  Code %s: n=%d, fail=%.3f, AUC=%.4f",
                code,
                n_code,
                fail_rate_code,
                auc_code,
            )
    else:
        logger.info("Product code column not available or single product")

def main() -> None:
    """Run SHAP importance, decision curve, calibration, and cross-product analysis."""
    logger.info("=" * 60)
    logger.info("SHAP + DCA + Risk Calibration + Cross-Product")
    logger.info("=" * 60)

    # Load data
    X, y, feat_names, qc = _load_features()
    logger.info("Data: %s, pos rate: %.3f", X.shape, y.mean())
    logger.info("Features: %s", feat_names)

    # Train RF
    rf = RandomForestClassifier(
        n_estimators=N_XGBOOST_ESTIMATORS,
        max_depth=XGB_MAX_DEPTH,
        random_state=RANDOM_SEED,
    )
    rf.fit(X, y)
    proba_rf = rf.predict_proba(X)[:, 1]
    auc_rf = roc_auc_score(y, proba_rf)
    logger.info("RF AUC: %.4f", auc_rf)

    out_dir = str(ensure_output_dir())

    # 1. SHAP / Permutation importance
    logger.info("[#1] SHAP Feature Importance")
    _run_shap_importance(X, y, feat_names, rf, out_dir)

    # 2. Decision curve analysis
    logger.info("[#2] Decision Curve Analysis")
    _run_decision_curve(y, proba_rf, out_dir)

    # 3. Risk calibration
    logger.info("[#3] Risk Score Calibration")
    _run_calibration(y, proba_rf, out_dir)

    # 4. Cross-product generalization
    logger.info("[#4] Cross-Product Generalization")
    _run_cross_product(qc, y, proba_rf)

    logger.info("Done.")

if __name__ == "__main__":
    main()
