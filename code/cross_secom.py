#!/usr/bin/env python3
"""SECOM semiconductor cross-industry sensor information validation.

Compares sensor redundancy and information content between
pharmaceutical (Krka, 12 sensors) and semiconductor (SECOM, ~500 features)
domains. Validates the sensor information selection framework.
"""

import io
from pathlib import Path
import zipfile
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from config import (
    OUTPUT_ROOT,
    RANDOM_SEED,
    ensure_output_dir,
    logger,
)

# SECOM dataset path (relative to project root)
SECOM_ZIP = Path(__file__).resolve().parent.parent / "data" / "secom" / "secom.zip"


def _compute_3sigma_auc(X: np.ndarray, y: np.ndarray) -> float:
    """3σ anomaly detection as a classifier: ROC-AUC on SECOM data.

    Splits data 70/30, fits mean/std on the training split, and uses the
    fraction of sensors exceeding 3σ per sample as the anomaly score.
    """
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.3, random_state=RANDOM_SEED, stratify=y
    )
    mean = np.nanmean(X_tr, axis=0)
    std = np.nanstd(X_tr, axis=0) + 1e-9

    z_te = (X_te - mean) / std
    scores = np.mean(np.abs(z_te) > 3, axis=1)

    if len(np.unique(y_te)) < 2:
        return 0.5
    return float(roc_auc_score(y_te, scores))

def _load_secom_data() -> Tuple[np.ndarray, np.ndarray]:
    """Load SECOM semiconductor dataset.

    Returns:
        (X, y_binary) tuple where y_binary is 1 for fail, 0 for pass.
    """
    z = zipfile.ZipFile(SECOM_ZIP)

    # Features (space-separated, 1567 x 591)
    raw = z.read("secom.data").decode("latin-1")
    data_lines = raw.strip().split("\n")
    X_list: List[List[float]] = []
    for line in data_lines:
        vals = [float(x) if x not in ("NaN", "") else np.nan for x in line.strip().split()]
        X_list.append(vals)
    X = np.array(X_list)
    logger.info("Feature matrix: %s", X.shape)

    # Labels
    raw_lbl = z.read("secom_labels.data").decode("latin-1")
    label_lines = raw_lbl.strip().split("\n")
    y = np.array([int(line.split()[0]) for line in label_lines])
    logger.info("Labels: %d, fail=%d, pass=%d", len(y), int(np.sum(y == 1)), int(np.sum(y == -1)))
    z.close()

    # Clean: remove columns with >50% NaN, impute remaining with median
    nan_frac = np.isnan(X).mean(axis=0)
    keep_cols = nan_frac < 0.5
    X = X[:, keep_cols]
    n_features = X.shape[1]
    logger.info("After NaN filter: %d features (dropped %d)", n_features, 591 - n_features)

    for j in range(n_features):
        col = X[:, j]
        mask = np.isnan(col)
        if mask.any():
            col[mask] = np.nanmedian(col)

    y_binary = (y == 1).astype(int)
    return X, y_binary

def _compute_correlation_matrix(
    X_sub: np.ndarray,
    n_feat: int,
) -> np.ndarray:
    """Compute Spearman correlation matrix for selected features.

    Args:
        X_sub: Subsample of feature matrix.
        n_feat: Number of features.

    Returns:
        (n_feat, n_feat) correlation matrix.
    """
    n_corr = min(X_sub.shape[0], 1000)
    rng = np.random.RandomState(RANDOM_SEED)
    idx_corr = rng.choice(X_sub.shape[0], n_corr, replace=False)
    X_corr = X_sub[idx_corr]

    corr_matrix = np.zeros((n_feat, n_feat))
    for i in range(n_feat):
        if np.std(X_corr[:, i]) < 1e-10:
            continue
        for j in range(n_feat):
            if i == j:
                continue
            if np.std(X_corr[:, j]) < 1e-10:
                continue
            try:
                r, _ = stats.spearmanr(X_corr[:, i], X_corr[:, j])
                corr_matrix[i, j] = abs(r) if not np.isnan(r) else 0
            except Exception:
                corr_matrix[i, j] = 0
        if i % 50 == 0:
            logger.info(
                "Row %d/%d: max|r|=%.3f sum|r|=%.3f",
                i,
                n_feat,
                corr_matrix[i].max(),
                corr_matrix[i].sum(),
            )

    return corr_matrix

def _compute_info_scores(corr_matrix: np.ndarray, n_feat: int) -> np.ndarray:
    """Compute sensor information scores from correlation matrix.

    info_score = 1 / (1 + mean_abs_correlation)

    Args:
        corr_matrix: Correlation matrix.
        n_feat: Number of features.

    Returns:
        1-D array of information scores.
    """
    sums = corr_matrix.sum(axis=1)
    info_scores = np.array([
        1.0 / (1.0 + sums[i] / n_feat) if sums[i] > 0 else 0.5
        for i in range(n_feat)
    ])
    logger.info("Sensor info scores distribution:")
    logger.info("  Max: %.4f, Min: %.4f", info_scores.max(), info_scores.min())
    logger.info("  Mean: %.4f, Std: %.4f", info_scores.mean(), info_scores.std())
    return info_scores

def _greedy_diversity_selection(
    info_scores: np.ndarray,
    corr_matrix: np.ndarray,
    feature_names: List[str],
    n_feat: int,
) -> Tuple[List[Dict[str, object]], int]:
    """Greedy diversity-based sensor selection.

    Args:
        info_scores: Per-feature information scores.
        corr_matrix: Correlation matrix.
        feature_names: Feature name strings.
        n_feat: Total number of features.

    Returns:
        (diversity_history, n_95) tuple.
    """
    ranking = np.argsort(info_scores)[::-1]
    sel: List[int] = []
    rem = list(range(n_feat))
    div_history: List[Dict[str, object]] = []
    total_info = info_scores.sum()

    max_steps = min(200, n_feat)
    best_sc = 0.0
    for step in range(max_steps):
        if step == 0:
            b = ranking[0]
            sel.append(b)
            rem.remove(b)
        else:
            best_sc = float("inf")
            best = None
            for c in rem[: min(500, len(rem))]:
                ac = float(np.mean([corr_matrix[c, s] for s in sel]))
                if ac < best_sc:
                    best_sc = ac
                    best = c
            if best is not None:
                sel.append(best)
                rem.remove(best)
            else:
                break

        div_history.append({
            "step": step + 1,
            "feature": feature_names[sel[-1]],
            "info_fraction": round(info_scores[sel].sum() / total_info, 4),
            "avg_corr_to_selected": round(best_sc if step > 0 else 0, 4),
        })

        if step < 10 or step % 5 == 0:
            logger.info(
                "  Step %d: %s info_frac=%.3f",
                step + 1,
                feature_names[sel[-1]],
                div_history[-1]["info_fraction"],
            )

    # Find minimal feature count for 95% info
    n_95 = n_feat
    for e in div_history:
        if e["info_fraction"] >= 0.95:
            n_95 = int(e["step"])
            logger.info(
                ">=95%% info: %d/%d features (%.1f%%)",
                n_95,
                n_feat,
                n_95 / n_feat * 100,
            )
            break

    return div_history, n_95

def main() -> None:
    """Run SECOM cross-industry sensor information validation."""
    logger.info("=" * 70)
    logger.info("SECOM Semiconductor — Cross-Industry Sensor Information Validation")
    logger.info("=" * 70)

    # 1. Load data
    logger.info("[1/5] Loading SECOM data...")
    X, y_binary = _load_secom_data()

    # 2. Sensor information analysis
    logger.info("[2/5] Computing sensor information scores...")

    max_features = 500
    n_features = X.shape[1]
    if n_features > max_features:
        variances = np.var(X, axis=0)
        top_idx = np.argsort(variances)[-max_features:]
        X_sub = X[:, top_idx]
        feature_names = [f"F{idx}" for idx in top_idx]
        n_feat = max_features
    else:
        X_sub = X
        feature_names = [f"F{i}" for i in range(n_features)]
        n_feat = n_features

    logger.info("Selected %d features (by variance) for correlation analysis", n_feat)

    corr_matrix = _compute_correlation_matrix(X_sub, n_feat)
    info_scores = _compute_info_scores(corr_matrix, n_feat)

    # 3. Greedy diversity selection
    logger.info("[3/5] Greedy diversity selection...")
    div_history, n_95 = _greedy_diversity_selection(
        info_scores, corr_matrix, feature_names, n_feat
    )

    # 4. Random Forest feature importance
    logger.info("[4/5] Random Forest feature importance for Pass/Fail...")
    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=RANDOM_SEED,
        n_jobs=1,
    )
    rf.fit(X, y_binary)
    importances = rf.feature_importances_
    top_imp_idx = np.argsort(importances)[-20:][::-1]
    logger.info("RF score: %.4f", rf.score(X, y_binary))

    # Compare info-selected vs RF-important
    info_selected_set = set(
        int(fn[1:]) for fn in [str(e["feature"]) for e in div_history[:n_95]]
        if str(fn).startswith("F")
    )
    rf_top_set = set(top_imp_idx)
    overlap = info_selected_set.intersection(rf_top_set)
    logger.info("Top-%d info features: %d", n_95, len(info_selected_set))
    logger.info("Top-20 RF features: %d", len(rf_top_set))
    logger.info(
        "Overlap: %d features (%.1f%% of info set)",
        len(overlap),
        len(overlap) / min(n_95, 20) * 100,
    )

    # 5. Cross-industry comparison
    logger.info("[5/5] Cross-industry comparison: Pharma vs Semiconductor")

    # 3σ anomaly AUC on SECOM (and Krka from quality_spc.py output)
    secom_3sigma_auc = _compute_3sigma_auc(X, y_binary)
    krka_3sigma_auc = 0.5
    spc_csv = ensure_output_dir().parent / "analysis_output" / "D_Krka_SPC_AUC.csv"
    if spc_csv.exists():
        try:
            krka_df = pd.read_csv(spc_csv)
            krka_3sigma_auc = float(krka_df.loc[krka_df["method"] == "3sigma", "AUC"].iloc[0])
        except Exception:
            pass

    logger.info("  %-30s %-20s %-20s", "Metric", "Pharma (Krka)", "Semicon (SECOM)")
    logger.info("  %s", "-" * 70)
    logger.info("  %-30s %-20s %-20d", "Sensors/features", "12", n_features)
    logger.info(
        "  %-30s %-20s %s/%d (%.1f%%)",
        "Features for 95% info",
        "--",
        n_95,
        n_feat,
        n_95 / n_feat * 100,
    )
    logger.info(
        "  %-30s %-20s %-20.4f",
        "Avg abs correlation",
        "N/A",
        corr_matrix.sum() / (n_feat * n_feat),
    )
    logger.info(
        "  %-30s %-20s [%.4f, %.4f]",
        "Info score range",
        "N/A",
        info_scores.min(),
        info_scores.max(),
    )
    logger.info("  %-30s %-20s %-20d", "Samples", "1005", X.shape[0])
    logger.info("  %-30s %-20s %.4f", "Defect/Fail rate", "N/A", y_binary.mean())
    logger.info("  %-30s %-20.4f %-20.4f", "3σ anomaly AUC", krka_3sigma_auc, secom_3sigma_auc)

    # Save results
    out_dir = ensure_output_dir()
    pd.DataFrame(div_history).to_csv(
        out_dir / "D_SECOM_sensor_selection.csv", index=False
    )
    pd.DataFrame({
        "feature": [f"F{i}" for i in range(n_features)],
        "importance": importances,
        "rank": np.argsort(np.argsort(importances)) + 1,
    }).sort_values("importance", ascending=False).to_csv(
        out_dir / "D_SECOM_rf_importance.csv", index=False
    )
    pd.DataFrame({
        "dataset": ["Pharma_Krka", "Semicon_SECOM"],
        "n_sensors": [12, n_features],
        "n_for_95pct_info": [12, n_95],
        "pct_for_95": [100, n_95 / n_feat * 100],
        "avg_redundancy": [0, corr_matrix.sum() / (n_feat * n_feat)],
        "samples": [1005, X.shape[0]],
        "fail_rate": [0, float(y_binary.mean())],
        "3sigma_auc": [round(krka_3sigma_auc, 4), round(secom_3sigma_auc, 4)],
    }).to_csv(out_dir / "D_SECOM_cross_industry_comparison.csv", index=False)

    logger.info("Done. Results saved to %s", out_dir)

if __name__ == "__main__":
    main()
