#!/usr/bin/env python3
"""Residualized lagged-mutual-information and candidate-mediation screens.

Implements two exploratory diagnostics for pharmaceutical compression sensors:
    1. Residualized lagged MI (RMI), reported as a signed asymmetry screen.
    2. Linear-residualization MI reduction for candidate mediators.

EXPLORATORY SUBSET: the analysis uses a 55-batch subset (27,500 time points)
selected as the first three lexicographically sorted CSV members of
Process.zip (1.csv, 10.csv, 11.csv), up to 20 batches per file, 500 time
points per batch. RMI is computed at lag 1 on within-batch time-series
observations (NOT batch means). It is not conditional transfer entropy and
does not establish direction. A first-difference sensitivity analysis is
exported alongside the raw screen.

Outputs:
    tables/table_s02_residualized_lagged_mi.csv — raw RMI screen.
    tables/table_s02b_first_difference_sensitivity.csv — raw-versus-
        first-differenced RMI sensitivity results.
    tables/table_s02c_batch_bootstrap.csv — equal-batch percentile-
        bootstrap intervals and sign proportions for raw/differenced nets.
    analysis_output/D_N6_conditional_mi.csv — candidate mediation screen
        (linear-residualization MI reduction per candidate mediator).
    analysis_output/D_N6_candidate_unmediated_edges.csv — edges for which no
        tested candidate mediator exceeded the 50% reduction threshold
        (screening result only; NOT evidence of a truly direct edge).
"""

import io
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_regression
from sklearn.linear_model import LinearRegression

from config import (
    K_NEIGHBORS_MI,
    PROCESS_ZIP,
    PROJECT_ROOT,
    RANDOM_SEED,
    SENSOR_NAMES,
    ensure_output_dir,
    logger,
)

_TABLES_DIR = PROJECT_ROOT / "tables"

def _mi_score(x: np.ndarray, y: np.ndarray) -> float:
    """Compute mutual information between two 1-D arrays.

    Args:
        x: First variable, shape (n_samples,).
        y: Second variable, shape (n_samples,).

    Returns:
        Non-negative MI score (clamped at zero).
    """
    try:
        mi = mutual_info_regression(
            x.reshape(-1, 1), y,
            n_neighbors=K_NEIGHBORS_MI,
            random_state=RANDOM_SEED,
        )
        return float(max(0, mi[0]))
    except (ValueError, np.linalg.LinAlgError):
        return 0.0

def _load_batch_data(
    zip_path: Path,
    max_files: int = 3,
    max_batches_per_file: int = 20,
) -> Dict[int, np.ndarray]:
    """Load sensor time-series from Krka process zip, binned by batch.

    Args:
        zip_path: Path to Process.zip.
        max_files: Maximum CSV files to process.
        max_batches_per_file: Maximum batches per CSV.

    Returns:
        Dict mapping batch number to (timesteps, 12) sensor array.
    """
    all_data: Dict[int, np.ndarray] = {}
    with zipfile.ZipFile(zip_path) as zf:
        csv_names = sorted(n for n in zf.namelist() if n.endswith(".csv"))
        for fn in csv_names[:max_files]:
            df = pd.read_csv(io.BytesIO(zf.read(fn)), sep=";")
            for bn in df["batch"].unique()[:max_batches_per_file]:
                bdf = df[df["batch"] == bn].copy()
                wu = len(bdf) // 5
                if wu < 10:
                    continue
                X = np.column_stack([
                    pd.to_numeric(bdf[s].values[wu:], errors="coerce")
                    for s in SENSOR_NAMES
                ])
                X = X[~np.isnan(X).any(axis=1)]
                if len(X) < 50:
                    continue
                if len(X) > 500:
                    X = X[:: max(1, len(X) // 500)][:500]
                all_data[bn] = X
    return all_data

def _bootstrap_net_summary(
    net_by_batch: np.ndarray,
    n_bootstrap: int = 10_000,
) -> Tuple[float, float, float]:
    """Return percentile CI and same-sign bootstrap proportion for mean net RMI.

    Batches are resampled with replacement and weighted equally. The sign
    proportion is descriptive and is not a p-value or directional test.
    """
    rng = np.random.default_rng(RANDOM_SEED)
    indices = rng.integers(
        0, len(net_by_batch), size=(n_bootstrap, len(net_by_batch))
    )
    means = net_by_batch[indices].mean(axis=1)
    lower, upper = np.quantile(means, [0.025, 0.975])
    observed = float(net_by_batch.mean())
    same_sign = float(np.mean(means > 0) if observed > 0 else np.mean(means < 0))
    return float(lower), float(upper), same_sign


def _compute_residualized_lagged_mi(
    all_data: Dict[int, np.ndarray],
    test_pairs: List[Tuple[str, str]],
) -> pd.DataFrame:
    """Compute residualized lagged MI for prespecified sensor pairs.

    Forward RMI is MI(X_lag, residual(Y_curr | Y_lag)); reverse RMI is
    MI(Y_lag, residual(X_curr | X_lag)). This is not conditional MI or
    transfer entropy. The sign-implied ordering is descriptive only.

    Args:
        all_data: Batch-keyed sensor arrays.
        test_pairs: List of (source, target) sensor name pairs.

    Returns:
        DataFrame with forward, reverse, net, and sign-implied ordering.
    """
    rmi_results: List[dict] = []
    for src, tgt in test_pairs:
        si = SENSOR_NAMES.index(src)
        ti = SENSOR_NAMES.index(tgt)

        rmi_fwd: List[float] = []
        rmi_rev: List[float] = []

        for X in all_data.values():
            x_curr = X[1:, si]
            y_curr = X[1:, ti]
            x_lag = X[:-1, si]
            y_lag = X[:-1, ti]

            try:
                # Forward: does lagged X predict Y beyond lagged Y?
                lr = LinearRegression()
                lr.fit(y_lag.reshape(-1, 1), y_curr)
                y_resid = y_curr - lr.predict(y_lag.reshape(-1, 1))
                rmi_fwd.append(_mi_score(x_lag, y_resid))

                # Reverse: does lagged Y predict X beyond lagged X?
                lr2 = LinearRegression()
                lr2.fit(x_lag.reshape(-1, 1), x_curr)
                x_resid = x_curr - lr2.predict(x_lag.reshape(-1, 1))
                rmi_rev.append(_mi_score(y_lag, x_resid))
            except (ValueError, np.linalg.LinAlgError):
                continue

        if rmi_fwd and rmi_rev:
            mean_fwd = np.mean(rmi_fwd)
            mean_rev = np.mean(rmi_rev)
            net_by_batch = np.asarray(rmi_fwd) - np.asarray(rmi_rev)
            net = float(net_by_batch.mean())
            ci_lower, ci_upper, same_sign = _bootstrap_net_summary(net_by_batch)
            if net > 0:
                ordering = f"{src}->{tgt}"
            elif net < 0:
                ordering = f"{tgt}->{src}"
            else:
                ordering = "equal"

            asym = (
                abs(net) / max(mean_fwd, mean_rev)
                if max(mean_fwd, mean_rev) > 0 else 0
            )
            rmi_results.append({
                "pair": f"{src}-{tgt}",
                "RMI_fwd": mean_fwd,
                "RMI_rev": mean_rev,
                "net_RMI": net,
                "sign_implied_ordering": ordering,
                "asymmetry_ratio": asym,
                "net_ci_lower": ci_lower,
                "net_ci_upper": ci_upper,
                "bootstrap_same_sign": same_sign,
            })
            logger.info(
                "  %s-%s: fwd=%.4f, rev=%.4f, net=%+.4f -> %s",
                src, tgt, mean_fwd, mean_rev, net, ordering,
            )

    return pd.DataFrame(rmi_results)

def _compute_conditional_mi(
    all_data: Dict[int, np.ndarray],
    edges_to_test: List[Tuple[str, str]],
    potential_mediators: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Candidate mediation screen via linear-residualization MI reduction.

    For each pair (X, Y) and candidate mediator Z, compares
    MI(X, Y) with MI(resid_X, resid_Y) after regressing out Z. This is a
    screening heuristic only: it tests six prespecified candidate mediators,
    uses linear residualization rather than a general conditional-MI
    estimator, applies arbitrary 20%/50% reduction thresholds, and has no
    uncertainty or null test.

    Args:
        all_data: Batch-keyed sensor arrays.
        edges_to_test: List of (source, target) pairs.
        potential_mediators: List of candidate mediator sensor names.

    Returns:
        Tuple of (cmi_results_df, candidate_unmediated_df).
    """
    cmi_results: List[dict] = []

    for src, tgt in edges_to_test:
        si = SENSOR_NAMES.index(src)
        ti = SENSOR_NAMES.index(tgt)

        # Baseline MI
        base_mi: List[float] = []
        for X in all_data.values():
            base_mi.append(_mi_score(X[:, si], X[:, ti]))
        mean_base = np.mean(base_mi) if base_mi else 0.0

        for med in potential_mediators:
            if med in (src, tgt):
                continue
            mi = SENSOR_NAMES.index(med)
            cmi_vals: List[float] = []

            for X in all_data.values():
                z = X[:, mi]
                x_val = X[:, si]
                y_val = X[:, ti]
                try:
                    lr_x = LinearRegression().fit(z.reshape(-1, 1), x_val)
                    lr_y = LinearRegression().fit(z.reshape(-1, 1), y_val)
                    x_resid = x_val - lr_x.predict(z.reshape(-1, 1))
                    y_resid = y_val - lr_y.predict(z.reshape(-1, 1))
                    cmi_vals.append(_mi_score(x_resid, y_resid))
                except (ValueError, np.linalg.LinAlgError):
                    continue

            if cmi_vals:
                mean_cmi = np.mean(cmi_vals)
                reduction = (
                    (mean_base - mean_cmi) / mean_base if mean_base > 0 else 0
                )
                if reduction > 0.2:
                    cmi_results.append({
                        "edge": f"{src}-{tgt}",
                        "mediator": med,
                        "baseline_MI": round(mean_base, 4),
                        "conditional_MI": round(mean_cmi, 4),
                        "MI_reduction_pct": round(reduction * 100, 1),
                        "is_mediated": reduction > 0.5,
                    })

    cmi_results.sort(key=lambda x: x["MI_reduction_pct"], reverse=True)
    logger.info("  Top candidate-mediated edges:")
    for r in cmi_results[:10]:
        mark = " MEDIATED(>50%)" if r["is_mediated"] else ""
        logger.info(
            "    %s |%s: %.3f->%.3f (%.0f%%)%s",
            r["edge"], r["mediator"], r["baseline_MI"],
            r["conditional_MI"], r["MI_reduction_pct"], mark,
        )

    # Candidate mediation screen: edges for which no tested candidate mediator
    # exceeded the 50% MI-reduction threshold (screening result only; not
    # evidence of a truly direct, unmediated relationship).
    unmediated: list = []
    for src, tgt in edges_to_test:
        edge_str = f"{src}-{tgt}"
        max_reduction = max(
            [r["MI_reduction_pct"] for r in cmi_results if r["edge"] == edge_str],
            default=0,
        )
        if max_reduction < 50:
            unmediated.append(edge_str)
            logger.info(
                "    %s: no candidate mediator above 50%% (max reduction=%.0f%%)",
                edge_str, max_reduction,
            )

    cmi_df = pd.DataFrame(cmi_results)
    # Deterministic row order (screening output; not a "truly direct" claim).
    direct_df = pd.DataFrame({"candidate_unmediated_edge": sorted(unmediated)})
    return cmi_df, direct_df

def main() -> None:
    """Run the residualized lagged-MI and candidate-mediation screens.

    Writes raw and first-difference sensitivity tables to ``tables/`` and the
    candidate-mediation screening CSVs to ``analysis_output/``.
    """
    logger.info("=" * 60)
    logger.info("#3 Residualized lagged MI + #6 Candidate mediation screen")
    logger.info("=" * 60)

    out_dir = ensure_output_dir()
    _TABLES_DIR.mkdir(parents=True, exist_ok=True)

    # ---- Load data ----
    all_data = _load_batch_data(PROCESS_ZIP)
    logger.info(
        "Exploratory subset: %d batches, %d time points (first three "
        "lexicographically sorted CSV members, <=20 batches/file, "
        "<=500 time points/batch)",
        len(all_data), sum(len(X) for X in all_data.values()),
    )

    # ---- #3: Residualized lagged MI sensitivity screen ----
    logger.info("\n#3: Residualized lagged MI (descriptive sensitivity screen)")
    test_pairs = [
        ("produced", "waste"),
        ("produced", "cyl_main"),
        ("produced", "main_comp"),
        ("fom", "main_comp"),
        ("main_comp", "stiffness"),
        ("pre_comp", "main_comp"),
    ]
    raw_df = _compute_residualized_lagged_mi(all_data, test_pairs)
    differenced_data = {bn: np.diff(X, axis=0) for bn, X in all_data.items()}
    diff_df = _compute_residualized_lagged_mi(differenced_data, test_pairs)

    # Emit fixed four-decimal values. Net RMI and asymmetry are computed from
    # unrounded estimates. Arrow strings denote sign-implied ordering only.
    def _fmt(v: float) -> str:
        s = f"{v:.4f}"
        return "0.0000" if s in ("-0.0000", "") else s

    out_rows = []
    for _, r in raw_df.iterrows():
        out_rows.append({
            "Sensor Pair": r["pair"],
            "RMI (fwd)": _fmt(r["RMI_fwd"]),
            "RMI (rev)": _fmt(r["RMI_rev"]),
            "Net RMI": _fmt(r["net_RMI"]),
            "Sign-implied ordering": r["sign_implied_ordering"].replace("->", " -> "),
            "Asym. Ratio": _fmt(r["asymmetry_ratio"]),
        })
    out_df = pd.DataFrame(out_rows)
    out_df["_k"] = out_df["RMI (fwd)"].astype(float)
    out_df = out_df.sort_values("_k", ascending=False).drop(columns="_k")
    out_df.to_csv(_TABLES_DIR / "table_s02_residualized_lagged_mi.csv", index=False)

    diff_by_pair = diff_df.set_index("pair")
    sensitivity_rows = []
    for _, r in raw_df.iterrows():
        d = diff_by_pair.loc[r["pair"]]
        sensitivity_rows.append({
            "Sensor Pair": r["pair"],
            "Raw Net RMI": _fmt(r["net_RMI"]),
            "Differenced RMI (fwd)": _fmt(d["RMI_fwd"]),
            "Differenced RMI (rev)": _fmt(d["RMI_rev"]),
            "Differenced Net RMI": _fmt(d["net_RMI"]),
            "Raw sign-implied ordering": r["sign_implied_ordering"].replace("->", " -> "),
            "Differenced sign-implied ordering": d["sign_implied_ordering"].replace("->", " -> "),
        })
    pd.DataFrame(sensitivity_rows).to_csv(
        _TABLES_DIR / "table_s02b_first_difference_sensitivity.csv",
        index=False,
    )

    bootstrap_rows = []
    for _, r in raw_df.iterrows():
        d = diff_by_pair.loc[r["pair"]]
        bootstrap_rows.append({
            "Sensor Pair": r["pair"],
            "Raw Net RMI": _fmt(r["net_RMI"]),
            "Raw 95% batch-bootstrap CI": (
                f"[{_fmt(r['net_ci_lower'])}, {_fmt(r['net_ci_upper'])}]"
            ),
            "Raw same-sign proportion": f"{r['bootstrap_same_sign']:.3f}",
            "Differenced Net RMI": _fmt(d["net_RMI"]),
            "Differenced 95% batch-bootstrap CI": (
                f"[{_fmt(d['net_ci_lower'])}, {_fmt(d['net_ci_upper'])}]"
            ),
            "Differenced same-sign proportion": f"{d['bootstrap_same_sign']:.3f}",
        })
    pd.DataFrame(bootstrap_rows).to_csv(
        _TABLES_DIR / "table_s02c_batch_bootstrap.csv",
        index=False,
    )

    # ---- #6: Candidate mediation screen ----
    logger.info("\n#6: Candidate mediation screen (exploratory)")
    edges_to_test = [
        ("produced", "waste"),
        ("produced", "cyl_main"),
        ("produced", "tbl_fill"),
        ("produced", "ejection"),
        ("fom", "main_comp"),
    ]
    potential_mediators = [
        "cyl_main", "main_comp", "tbl_fill", "waste", "fom", "pre_comp",
    ]
    cmi_df, direct_df = _compute_conditional_mi(
        all_data, edges_to_test, potential_mediators,
    )
    cmi_df.to_csv(out_dir / "D_N6_conditional_mi.csv", index=False)
    direct_df.to_csv(out_dir / "D_N6_candidate_unmediated_edges.csv", index=False)

    logger.info("\n#3+#6 done.")

if __name__ == "__main__":
    main()
