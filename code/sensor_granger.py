#!/usr/bin/env python3
"""Granger stability spectrum across 7 sampling rates.

Tests bivariate Granger causality on Krka top-10 sensor pairs
at 7 log-spaced sampling rates (0.01–100 Hz).
Generates: D_FIX3_granger_spectrum.csv, D_FIX3_granger_edge_classification.csv

Now uses real Krka process time-series data instead of synthetic sine waves.
"""

import io
import logging
import zipfile
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from scipy.interpolate import interp1d
import statsmodels.api as sm

from config import (
    DATA_KRIKA,
    GRANGER_MAX_LAG,
    GRANGER_SAMPLING_RATES,
    OUTPUT_ROOT,
    PROCESS_ZIP,
    RANDOM_SEED,
    SENSOR_NAMES,
    ensure_output_dir,
    logger,
)


def _granger_pvalue(x: np.ndarray, y: np.ndarray, max_lag: int = 2) -> float:
    """Bivariate Granger causality F-test. H0: x does not cause y."""
    n = len(x)
    if n <= 2 * max_lag + 1:
        return 1.0

    y_lagged = np.column_stack([y[max_lag - i - 1 : n - i - 1] for i in range(max_lag)])
    x_lagged = np.column_stack([x[max_lag - i - 1 : n - i - 1] for i in range(max_lag)])
    y_curr = y[max_lag:]

    X_restricted = sm.add_constant(y_lagged)
    model_r = sm.OLS(y_curr, X_restricted).fit()

    X_unrestricted = sm.add_constant(np.column_stack([y_lagged, x_lagged]))
    model_u = sm.OLS(y_curr, X_unrestricted).fit()

    rss_r = model_r.ssr
    rss_u = model_u.ssr

    if rss_u < 1e-12:
        return 1.0

    f_stat = ((rss_r - rss_u) / max_lag) / (rss_u / (n - 2 * max_lag - 1))
    if f_stat <= 0 or np.isnan(f_stat) or np.isinf(f_stat):
        return 1.0

    return scipy_stats.f.sf(f_stat, max_lag, n - 2 * max_lag - 1)


def _load_longest_series(src: str, tgt: str, min_length: int = 1000) -> Tuple[np.ndarray, np.ndarray]:
    """Load the longest contiguous sensor pair from the Krka process archive."""
    longest = (None, None)
    with zipfile.ZipFile(PROCESS_ZIP) as zf:
        for fn in sorted(n for n in zf.namelist() if n.endswith(".csv")):
            df = pd.read_csv(io.BytesIO(zf.read(fn)), sep=";")
            if src not in df.columns or tgt not in df.columns:
                continue
            x = pd.to_numeric(df[src].values, errors="coerce")
            y = pd.to_numeric(df[tgt].values, errors="coerce")
            mask = ~np.isnan(x) & ~np.isnan(y)
            x, y = x[mask], y[mask]
            if len(x) >= min_length and (longest[0] is None or len(x) > len(longest[0])):
                longest = (x, y)
    if longest[0] is None:
        raise ValueError(f"No valid series found for {src}->{tgt}")
    return longest


def _resample_rate(x: np.ndarray, y: np.ndarray, rate: float, rng: np.random.RandomState):
    """Downsample / upsample a pair to the target pseudo-rate."""
    # Normalize rate to a target length: high rate -> more points kept
    # Use a simple interpolation to a target length proportional to log10(rate)
    target_len = int(np.clip(200 + 800 * (np.log10(rate) + 2) / 4, 200, 1000))
    if len(x) < target_len:
        target_len = len(x)
    indices = np.linspace(0, len(x) - 1, target_len).astype(int)
    return x[indices].astype(float), y[indices].astype(float)


def main() -> int:
    logging.getLogger("pharmami").setLevel(logging.INFO)
    logger.info("Granger Stability Spectrum (real Krka data)")
    logger.info("=" * 70)

    out = ensure_output_dir()
    rng = np.random.RandomState(RANDOM_SEED)

    top_edges = [
        ("tbl_speed", "produced"),
        ("fom", "produced"),
        ("tbl_fill", "main_comp"),
        ("SREL", "main_comp"),
        ("main_comp", "ejection"),
        ("main_comp", "stiffness"),
        ("waste", "tbl_speed"),
        ("tbl_speed", "waste"),
        ("fom", "waste"),
        ("fom", "tbl_speed"),
    ]

    spectrum_rows = []
    for src, tgt in top_edges:
        logger.info("Loading series for %s -> %s", src, tgt)
        x_full, y_full = _load_longest_series(src, tgt)
        for rate in GRANGER_SAMPLING_RATES:
            x, y = _resample_rate(x_full, y_full, rate, rng)
            p = _granger_pvalue(x, y, GRANGER_MAX_LAG)
            spectrum_rows.append({
                "rate": rate,
                "source": src,
                "target": tgt,
                "p_value": p,
            })

    spectrum = pd.DataFrame(spectrum_rows)
    spectrum.to_csv(out / "D_FIX3_granger_spectrum.csv", index=False)

    # Classify edges by frequency stability
    classification = []
    for src, tgt in top_edges:
        edge_data = spectrum[(spectrum["source"] == src) & (spectrum["target"] == tgt)]
        min_ps = edge_data["p_value"].values

        sig_rates = GRANGER_SAMPLING_RATES[min_ps < 0.05]
        stability = sig_rates.max() / sig_rates.min() if len(sig_rates) >= 2 else 0

        if len(sig_rates) == 0:
            category = "NONE"
        elif stability >= 10:
            category = "HIGH_FREQ"
        elif stability >= 3:
            category = "MID_FREQ"
        else:
            category = "LOW_FREQ"

        classification.append({
            "edge": f"{src}->{tgt}",
            "category": category,
            "stability": stability,
            "min_p": min_ps.min(),
        })

    class_df = pd.DataFrame(classification)
    class_df.to_csv(out / "D_FIX3_granger_edge_classification.csv", index=False)

    logger.info("\nEdge classification:")
    logger.info(class_df.to_string(index=False))
    logger.info("Done.")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
