#!/usr/bin/env python3
"""PharmaMI: Shared configuration and utilities for all analysis scripts.

Constants, paths, and reusable functions used across the benchmark pipeline.
"""

import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# --- Logging ---
logger = logging.getLogger("pharmami")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stdout,
)

# --- Paths ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent   # project root
_OUTPUT_OVERRIDE = os.environ.get("PHARMAMI_OUTPUT", "")
OUTPUT_ROOT = Path(_OUTPUT_OVERRIDE) if _OUTPUT_OVERRIDE else (PROJECT_ROOT / "analysis_output")
DATA_KRIKA = PROJECT_ROOT / "data" / "krka"
DATA_SIM   = PROJECT_ROOT / "data" / "simulation"
DATA_SECIM = PROJECT_ROOT / "data" / "secom"
DATA_FERM  = PROJECT_ROOT / "data" / "fermentation"
PROCESS_ZIP = DATA_KRIKA / "Process.zip"
LABORATORY_CSV = DATA_KRIKA / "Laboratory.csv"

# --- Krka dataset constants ---
# 12 compression sensors from Zagar & Mihelic (2022), Scientific Data 9, 99
SENSOR_NAMES: List[str] = [
    "tbl_speed", "fom", "main_comp", "tbl_fill",
    "SREL", "pre_comp", "produced", "waste",
    "cyl_main", "cyl_pre", "stiffness", "ejection",
]
# Same 12 sensors in simulation data (quality_spc.py)
DATA_SENSORS: List[str] = SENSOR_NAMES

# 8 engineered features for XGBoost/RF quality prediction
FEATURE_NAMES: List[str] = [
    "fom_mean", "startup_waste", "tbl_speed_mean",
    "SREL_production_mean", "tbl_speed_0_duration",
    "total_waste", "weekend", "anomaly_score",
]

# 10 fermentation process variables from IndPenSim V3
FERMENT_SENSORS: List[str] = [
    "Penicillin", "CER", "SugarFeed", "OUR", "DO2",
    "Substrate", "Aeration", "Temp", "pH",
    # 10th variable (e.g. CO2 or Biomass) may not appear in MI edges
]

# --- Analysis constants ---
BONFERRONI_ALPHA = 7.58e-4  # 0.05 / 66 pairwise tests
K_NEIGHBORS_MI = 3
N_PERMUTATIONS = 2000  # Authoritative value for this submission.
# Minimum empirical p-value = 1/(2000+1) = 0.00049975, below Bonferroni threshold
# (0.05/66 = 0.000758), so significance is attainable. A 10,000-permutation rerun
# was attempted but abandoned after 6 days; the 2,000-permutation results are
# retained as authoritative. 61/66 edges survive Bonferroni (p < 7.58e-4).
GRANGER_MAX_LAG = 2
GRANGER_SAMPLING_RATES = np.logspace(np.log10(0.01), np.log10(100), 7)
RANDOM_SEED = 42
N_XGBOOST_ESTIMATORS = 200
XGB_MAX_DEPTH = 5
XGB_LEARNING_RATE = 0.1
HOLDOUT_FRACTION = 0.30
N_CV_FOLDS = 5
N_PERMUTATION_REPEATS_IMP = 50

# ICH Q3B impurity threshold for >2g/day daily dose
ICH_IMPURITY_THRESHOLD = 0.15  # percent

# AE+Transfer hyperparameters
AE_PRETRAIN_EPOCHS = 40
AE_FINETUNE_EPOCHS = 30
AE_BATCH_SIZE = 64
AE_LEARNING_RATE = 0.001
AE_LATENT_DIM = 4

# --- Color palette (ColorBrewer Set2 -- colorblind-friendly) ---
COLORS: Dict[str, str] = {
    "blue":   "#8da0cb",
    "orange": "#fc8d62",
    "green":  "#66c2a5",
    "pink":   "#e78ac3",
    "lime":   "#a6d854",
    "yellow": "#ffd92f",
    "beige":  "#e5c494",
    "gray":   "#b3b3b3",
}

def load_krka_laboratory(
    path: Optional[Path] = None,
) -> pd.DataFrame:
    """Load Krka laboratory quality metrics (55 columns, 1,005 batches).

    Returns:
        DataFrame with batch-level laboratory test results.
    """
    src = Path(path) if path else LABORATORY_CSV
    if not src.exists():
        raise FileNotFoundError(f"Laboratory data not found: {src}")
    return pd.read_csv(src, sep=";")

def load_krka_process(
    path: Optional[Path] = None,
) -> pd.DataFrame:
    """Load Krka process time-series data from zip archive.

    Returns:
        DataFrame with columns: timestamp, campaign, batch, code, + 12 sensor columns.
    """
    import io
    import zipfile

    src = Path(path) if path else PROCESS_ZIP
    if not src.exists():
        raise FileNotFoundError(f"Process zip not found: {src}")

    frames = []
    with zipfile.ZipFile(src) as zf:
        for name in sorted(n for n in zf.namelist() if n.endswith(".csv")):
            df = pd.read_csv(io.BytesIO(zf.read(name)), sep=";")
            frames.append(df)
    return pd.concat(frames, ignore_index=True)

def compute_fold_statistics(
    fold_aucs: List[float],
    ddof: int = 1,
) -> Tuple[float, float]:
    """Compute mean and sample standard deviation of fold AUCs.

    Args:
        fold_aucs: List of per-fold AUC values.
        ddof: Delta degrees of freedom (1 for sample std, 0 for population).

    Returns:
        (mean_auc, std_auc) tuple.
    """
    arr = np.array(fold_aucs)
    return float(arr.mean()), float(arr.std(ddof=ddof))

def ensure_output_dir() -> Path:
    """Create and return the analysis output directory."""
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    return OUTPUT_ROOT
