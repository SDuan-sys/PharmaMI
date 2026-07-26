#!/usr/bin/env python3
"""Run the PharmaMI analysis scripts in dependency order.

This is the complete analysis pipeline for the study: Krka-only stages plus the
corrected network/statistics experiments (exp_network.py,
exp_threshold_bootstrap.py, exp_statistics.py), the AE-from-scratch and raw-XGBoost
benchmarks, and figure regeneration. Stages that require external inputs
(tablet-compression simulation CSVs under ``data/simulation/``, IndPenSim V3
fermentation under ``data/fermentation/``, SECOM under ``data/secom/``) fail with
an explicit error when those inputs are absent; see REPRODUCTION_GUIDE.md for the
required layout.

NON-BITWISE LEGACY STAGES (excluded from the default pipeline): the
AE/transfer/domain-randomization family (see ``LEGACY_RERUN`` below) now samples
the real-data window budget evenly spaced across the campaign, so these scripts
reproduce the PIPELINE, not the submitted artifacts bit-for-bit. Running them
overwrites pinned submission artifacts (e.g. ``results/ae_transfer_multi_v2.json``,
``results/domain_rand_multi.json``, ``results/domain_gap.json`` and the
``analysis_output/`` CSVs that feed the figures) with intentionally different
values, after which ``verify_reproducibility.py`` and the manuscript numbers will
disagree until the pinned artifacts are restored. They are therefore skipped by
default; run them separately with::

    python code/main.py --overwrite-authoritative

or invoke the individual scripts directly (see REPRODUCTION_GUIDE.md, step 5b).
The submitted legacy artifacts remain pinned in ``results/`` and are validated by
``verify_reproducibility.py``.

Use ``--dry-run`` to inspect the stages without executing them.
"""
from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CODE = Path(__file__).resolve().parent

# Default authoritative-value rerun stages: rerunning them regenerates the
# submission artifacts whose headline pins are validated by
# verify_reproducibility.py (see that script for coverage scope). Note these
# stages still WRITE their output files; the guarantee is value-identity of
# the pinned values, and only the TE table writer has been byte-for-byte
# compared against the submitted artifact.
PIPELINE = [
    ("sensor_correlation.py", "Sensor relationship benchmarks"),
    ("sensor_mi_network.py", "MI network"),
    ("sensor_granger.py", "Granger analysis"),
    ("cross_topology.py", "Cross-dataset topology"),
    ("sensor_residualized_lagged_mi.py", "Residualized lagged-MI sensitivity"),
    ("sensor_redundancy.py", "Sensor redundancy"),
    ("quality_spc.py", "SPC benchmarks"),
    ("quality_labels.py", "Quality labels"),
    ("exp_ae_scratch.py", "AE from scratch, temporal"),
    ("quality_xgboost.py", "XGBoost/RF benchmark and temporal validation"),
    ("exp_xgboost_raw.py", "XGBoost raw 12D temporal"),
    ("quality_shap.py", "SHAP and calibration"),
    ("sensor_permutation.py", "Permutation tests"),
    ("risk_threshold.py", "Risk thresholds"),
    ("risk_drift.py", "Sensor drift"),
    ("cross_secom.py", "SECOM validation (external input)"),
    ("cross_fermentation.py", "Fermentation validation (external input)"),
    ("exp_network.py", "Network density sweep + bootstrap + cross-dataset entropy"),
    ("exp_threshold_bootstrap.py", "Threshold bootstrap sensitivity"),
    ("exp_statistics.py", "ADF / k-sensitivity / switch permutation"),
    ("regenerate_figure2.py", "Corrected Figure 2"),
    ("plotting.py", "All manuscript figures"),
]

# Non-bitwise legacy stages (AE / transfer / domain-randomization family):
# revised evenly-spaced sampling means reruns intentionally do NOT reproduce the
# pinned submission artifacts. Excluded from the default pipeline; see docstring.
LEGACY_RERUN = [
    ("quality_ae_transfer.py", "AE transfer learning (external sim input; non-bitwise rerun)"),
    ("quality_ae_crossval.py", "AE cross-validation (external sim input; non-bitwise rerun)"),
    ("exp_ae_transfer_multi_v2.py", "AE+Transfer multi-run CV (external sim input; non-bitwise rerun)"),
    ("exp_domain_rand_multi.py", "Domain randomization multi-run (external sim input; non-bitwise rerun)"),
    ("exp_domain_randomization.py", "Domain randomization single run (external sim input; non-bitwise rerun)"),
    ("exp_dr_statistics.py", "Domain randomization statistics (non-bitwise rerun)"),
    ("exp_domain_gap.py", "Domain gap analysis (external sim input; non-bitwise rerun)"),
    ("quality_lstm.py", "LSTM benchmarks (external sim input; non-bitwise rerun)"),
    ("quality_mlp_ae_recon.py", "MLP-AE benchmark (non-bitwise rerun)"),
    ("exp_mlp_baseline.py", "MLP baseline temporal (non-bitwise rerun)"),
    ("exp_fermentation_transfer.py", "Fermentation transfer (external input; non-bitwise rerun)"),
]


def run_stages(stages, dry_run: bool, tag: str = "") -> int:
    failures = 0
    for script, label in stages:
        path = CODE / script
        if dry_run:
            logging.info("DRY-RUN%s [%s] %s", tag, label, script)
            continue
        if not path.is_file():
            logging.error("MISSING%s [%s] %s", tag, label, script)
            failures += 1
            continue
        result = subprocess.run([sys.executable, str(path)], cwd=ROOT)
        if result.returncode:
            logging.error("FAILED%s [%s] exit %d", tag, label, result.returncode)
            failures += 1
    return failures


def main(dry_run: bool, overwrite_authoritative: bool) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    failures = run_stages(PIPELINE, dry_run)
    if overwrite_authoritative:
        logging.warning(
            "--overwrite-authoritative: running non-bitwise legacy stages that "
            "OVERWRITE pinned submission artifacts with intentionally different "
            "values; verify_reproducibility.py and manuscript numbers will "
            "disagree until the pinned artifacts are restored."
        )
        failures += run_stages(LEGACY_RERUN, dry_run, tag=" LEGACY")
    else:
        for script, label in LEGACY_RERUN:
            logging.info(
                "SKIPPED (non-bitwise legacy; use --overwrite-authoritative to run) [%s] %s",
                label, script,
            )
    return 1 if failures else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--overwrite-authoritative",
        action="store_true",
        help="also run the non-bitwise legacy AE/DR stages that overwrite pinned "
             "submission artifacts (default: skip them)",
    )
    args = parser.parse_args()
    sys.exit(main(args.dry_run, args.overwrite_authoritative))
