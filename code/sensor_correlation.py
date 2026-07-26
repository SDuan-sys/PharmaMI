#!/usr/bin/env python3
"""Control experiment: MI vs Partial Correlation vs LASSO on Krka sensor data.

Compares three network discovery methods on the same 1,005 batches.
All three methods are evaluated on the SAME sensor-level representation
(the 12 ``{sensor}_mean`` batch aggregates), so their edge sets live in the
same space and can be compared with a TRUE set-based Jaccard index:

    Jaccard(A, B) = |A ∩ B| / |A ∪ B|

Outputs:
    - Spearman/Partial Correlation: edges with |partial r| > 0.1
    - Mutual Information: top 33 edges by MI magnitude (manuscript Table 1)
    - LASSO: top 28 edges by |coefficient| magnitude (manuscript Table 1)
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_regression
from sklearn.linear_model import LassoCV

from config import (
    OUTPUT_ROOT,
    SENSOR_NAMES,
    K_NEIGHBORS_MI,
    RANDOM_SEED,
    ensure_output_dir,
    load_krka_process,
)

logger = logging.getLogger(__name__)

TARGET_MI_EDGES = 33
TARGET_LASSO_EDGES = 28
PC_THRESHOLD = 0.1


def _partial_corr_edges(data: pd.DataFrame, cols: list, threshold: float = PC_THRESHOLD) -> set:
    """Partial-correlation edge set on the given columns (sensor-level)."""
    sub = data[cols]
    corr = sub.corr(method="pearson").values
    try:
        prec = np.linalg.inv(corr)
        diag = np.sqrt(np.diag(prec))
        pcorr = -prec / np.outer(diag, diag)
        np.fill_diagonal(pcorr, 0)
    except np.linalg.LinAlgError:
        logger.warning("  Partial correlation: singular matrix, returning empty edge set")
        return set()
    names = list(sub.columns)
    edges = set()
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if abs(pcorr[i, j]) > threshold:
                edges.add(tuple(sorted((names[i], names[j]))))
    return edges


def _compute_mi_edges(data: pd.DataFrame, cols: list, target_edges: int = TARGET_MI_EDGES) -> set:
    """MI for all sensor pairs; return the top-K edge set."""
    pairs = []
    for i, s1 in enumerate(cols):
        for s2 in cols[i + 1:]:
            x = data[s1].values
            y = data[s2].values
            if np.std(x) < 1e-6 or np.std(y) < 1e-6:
                continue
            try:
                mi = mutual_info_regression(
                    x.reshape(-1, 1), y,
                    n_neighbors=K_NEIGHBORS_MI,
                    random_state=RANDOM_SEED,
                )[0]
                pairs.append((tuple(sorted((s1, s2))), mi))
            except Exception:
                pass

    pairs.sort(key=lambda t: t[1], reverse=True)
    top = pairs[:target_edges]
    logger.info("  MI: top %d edges selected from %d pairs", len(top), len(pairs))
    for (s1, s2), mi in top[:5]:
        logger.info("    %s - %s: MI=%.4f", s1, s2, mi)
    return {e for e, _ in top}


def _compute_lasso_edges(data: pd.DataFrame, cols: list, target_edges: int = TARGET_LASSO_EDGES) -> set:
    """LASSO edge set: non-zero coefficients, trimmed to top-K by |coef|."""
    pair_scores = {}
    for target in cols:
        feature_cols = [c for c in cols if c != target]
        model = LassoCV(cv=3, random_state=RANDOM_SEED, max_iter=5000)
        model.fit(data[feature_cols].values, data[target].values)
        for i, coef in enumerate(model.coef_):
            if abs(coef) > 1e-6:
                pair = tuple(sorted((target, feature_cols[i])))
                pair_scores[pair] = pair_scores.get(pair, 0.0) + abs(coef)

    if len(pair_scores) > target_edges:
        sorted_pairs = sorted(pair_scores.items(), key=lambda kv: kv[1], reverse=True)
        selected = sorted_pairs[:target_edges]
        logger.info(
            "  LASSO: %d non-zero edges, top %d selected by |coef| magnitude",
            len(pair_scores), target_edges,
        )
    else:
        selected = list(pair_scores.items())
        logger.info("  LASSO: %d non-zero edges", len(pair_scores))
    for pair, score in selected[:5]:
        logger.info("    %s - %s: |coef| sum=%.4f", pair[0], pair[1], score)
    return {p for p, _ in selected}


def _jaccard(a: set, b: set) -> float:
    """True set-based Jaccard index |A ∩ B| / |A ∪ B|."""
    union = a | b
    if not union:
        return 0.0
    return round(len(a & b) / len(union), 4)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logger.info("=" * 60)
    logger.info("Control Experiment: MI vs Partial Correlation vs LASSO")
    logger.info("=" * 60)

    out = ensure_output_dir()

    # Sensor-level representation: one column per sensor (batch mean)
    process = load_krka_process()
    data = process.groupby("batch")[SENSOR_NAMES].mean()
    cols = [s for s in SENSOR_NAMES if s in data.columns]
    logger.info("Sensor-level matrix: %d batches x %d sensors", *data.shape)

    # MI network — top 33 by magnitude
    logger.info("\n[1/3] Building MI Network (top %d edges)...", TARGET_MI_EDGES)
    mi_edges = _compute_mi_edges(data, cols, TARGET_MI_EDGES)

    # Partial correlation — |r| > threshold on the same sensor-level matrix
    logger.info("\n[2/3] Building Partial Correlation Network (|r| > %.2f)...", PC_THRESHOLD)
    pc_edges = _partial_corr_edges(data, cols, PC_THRESHOLD)
    logger.info("  Partial Correlation: %d edges", len(pc_edges))

    # LASSO — top 28 by |coef| magnitude
    logger.info("\n[3/3] LASSO edge discovery (top %d edges)...", TARGET_LASSO_EDGES)
    lasso_edges = _compute_lasso_edges(data, cols, TARGET_LASSO_EDGES)

    # True set-based Jaccard overlaps
    sets = {"MI": mi_edges, "PartialCorr": pc_edges, "LASSO": lasso_edges}
    rows = []
    for name, edges in sets.items():
        row = {"method": name, "n_edges": len(edges)}
        for other_name, other_edges in sets.items():
            row[f"Jaccard_vs_{other_name}"] = None if other_name == name else _jaccard(edges, other_edges)
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "D_FINAL_control_experiment.csv", index=False)
    logger.info("\n%s", summary.to_string(index=False))
    logger.info("\nDone. Output: %s", out / "D_FINAL_control_experiment.csv")
    return 0


if __name__ == "__main__":
    import sys; sys.exit(main())
