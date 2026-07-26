#!/usr/bin/env python3
"""Validate package integrity and selected reported values without recomputation."""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "analysis_output/reproducibility_check_report.md"


def main(repository: bool = False) -> int:
    checks: list[tuple[str, bool, str]] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append((name, bool(ok), detail))

    required = [
        "tables/table_main_methods_summary.csv", "tables/table_s09_bridge_contestability.csv",
        "tables/table_s21_pr_auc.csv", "results/ae_transfer_multi_v2.json",
    ]
    if not repository:
        required = [
            "data/krka/Process.zip", "data/krka/Laboratory.csv",
            "manuscript/PharmaMI_manuscript.docx",
            "supplementary/supplementary.docx",
            "cover_letter.docx",
        ] + required
    else:
        add("repository mode", True, "submission-only documents and Krka data are not required")
    for rel in required:
        path = ROOT / rel
        add(rel, path.is_file() and path.stat().st_size > 0, "present" if path.is_file() else "missing")

    if not repository:
        try:
            with zipfile.ZipFile(ROOT / "data/krka/Process.zip") as archive:
                bad = archive.testzip()
            add("Process.zip integrity", bad is None, "all members readable" if bad is None else f"bad member: {bad}")
        except Exception as exc:
            add("Process.zip integrity", False, str(exc))

    for name in ["main.py", "regenerate_figure2.py", "sensor_mi_network.py", "sensor_granger.py",
                 "quality_xgboost.py", "quality_ae_crossval.py", "quality_lstm.py", "plotting.py",
                 "regenerate_figures56.py"]:
        add(f"code/{name}", (ROOT / "code" / name).is_file(), "present")

    for name in ["Fig1_mi_network.png", "Fig2_auc_barchart.png", "Fig3_risk_stratification.png",
                 "Fig4_ae_architecture.png", "Fig5_temporal_panorama.png", "Fig6_bootstrap_stability.png",
                 "Fig7_density_phase.png", "Fig8_sensor_mmd.png",
                 "FigS1_mi_heatmaps.png", "FigS2_network_analytics.png"]:
        path = ROOT / "figures" / name
        add(f"figures/{name}", path.is_file() and path.stat().st_size > 10_000,
            f"{path.stat().st_size:,} bytes" if path.is_file() else "missing")

    try:
        transfer = json.loads((ROOT / "results/ae_transfer_multi_v2.json").read_text(encoding="utf-8"))
        mean, std = float(transfer["means"]["mean"]), float(transfer["means"]["std"])
        add("AE+Transfer AUC", abs(mean - 0.9187) < 0.0001 and abs(std - 0.0259) < 0.0001,
            f"{mean:.4f}±{std:.4f} from 10 run means")
    except Exception as exc:
        add("AE+Transfer AUC", False, str(exc))

    try:
        expected_raw = [
            ["produced-waste", "1.0639", "1.5234", "-0.4595", "waste -> produced", "0.3016"],
            ["produced-cyl_main", "0.4932", "0.5007", "-0.0075", "cyl_main -> produced", "0.0150"],
            ["produced-main_comp", "0.0919", "0.0621", "0.0297", "produced -> main_comp", "0.3237"],
            ["fom-main_comp", "0.0752", "0.0382", "0.0370", "fom -> main_comp", "0.4918"],
            ["pre_comp-main_comp", "0.0451", "0.0319", "0.0133", "pre_comp -> main_comp", "0.2944"],
            ["main_comp-stiffness", "0.0392", "0.0366", "0.0027", "main_comp -> stiffness", "0.0676"],
        ]
        path = ROOT / "tables/table_s02_residualized_lagged_mi.csv"
        with path.open(newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.reader(handle))
        expected_header = [
            "Sensor Pair", "RMI (fwd)", "RMI (rev)", "Net RMI",
            "Sign-implied ordering", "Asym. Ratio",
        ]
        add("Table S2 residualized lagged MI",
            rows == [expected_header] + expected_raw,
            f"{max(0, len(rows) - 1)} pairs; all fields checked")
    except Exception as exc:
        add("Table S2 residualized lagged MI", False, str(exc))

    try:
        expected_diff = [
            ["produced-waste", "-0.4595", "0.0226", "0.0280", "-0.0054", "waste -> produced", "waste -> produced"],
            ["produced-cyl_main", "-0.0075", "0.0235", "0.0216", "0.0019", "cyl_main -> produced", "produced -> cyl_main"],
            ["produced-main_comp", "0.0297", "0.0365", "0.0363", "0.0002", "produced -> main_comp", "produced -> main_comp"],
            ["fom-main_comp", "0.0370", "0.0116", "0.0130", "-0.0014", "fom -> main_comp", "main_comp -> fom"],
            ["main_comp-stiffness", "0.0027", "0.0255", "0.0267", "-0.0012", "main_comp -> stiffness", "stiffness -> main_comp"],
            ["pre_comp-main_comp", "0.0133", "0.0265", "0.0255", "0.0010", "pre_comp -> main_comp", "pre_comp -> main_comp"],
        ]
        path = ROOT / "tables/table_s02b_first_difference_sensitivity.csv"
        with path.open(newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.reader(handle))
        expected_header = [
            "Sensor Pair", "Raw Net RMI", "Differenced RMI (fwd)",
            "Differenced RMI (rev)", "Differenced Net RMI",
            "Raw sign-implied ordering", "Differenced sign-implied ordering",
        ]
        add("Table S2B first-difference sensitivity",
            rows == [expected_header] + expected_diff,
            f"{max(0, len(rows) - 1)} pairs; all fields checked")
    except Exception as exc:
        add("Table S2B first-difference sensitivity", False, str(exc))

    try:
        expected_bootstrap = [
            ["produced-waste", "-0.4595", "[-0.6636, -0.2656]", "1.000", "-0.0054", "[-0.0131, 0.0023]", "0.910"],
            ["produced-cyl_main", "-0.0075", "[-0.0301, 0.0091]", "0.756", "0.0019", "[-0.0044, 0.0079]", "0.733"],
            ["produced-main_comp", "0.0297", "[0.0172, 0.0425]", "1.000", "0.0002", "[-0.0109, 0.0106]", "0.512"],
            ["fom-main_comp", "0.0370", "[0.0227, 0.0526]", "1.000", "-0.0014", "[-0.0070, 0.0042]", "0.694"],
            ["main_comp-stiffness", "0.0027", "[-0.0069, 0.0126]", "0.703", "-0.0012", "[-0.0097, 0.0072]", "0.617"],
            ["pre_comp-main_comp", "0.0133", "[0.0058, 0.0205]", "1.000", "0.0010", "[-0.0042, 0.0063]", "0.645"],
        ]
        path = ROOT / "tables/table_s02c_batch_bootstrap.csv"
        with path.open(newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.reader(handle))
        expected_header = [
            "Sensor Pair", "Raw Net RMI", "Raw 95% batch-bootstrap CI",
            "Raw same-sign proportion", "Differenced Net RMI",
            "Differenced 95% batch-bootstrap CI",
            "Differenced same-sign proportion",
        ]
        add("Table S2C batch-bootstrap uncertainty",
            rows == [expected_header] + expected_bootstrap,
            f"{max(0, len(rows) - 1)} pairs; all fields checked")
    except Exception as exc:
        add("Table S2C batch-bootstrap uncertainty", False, str(exc))

    try:
        expected_cmi = [
            {"edge": "produced-waste", "mediator": "tbl_fill", "baseline_MI": "2.0622",
             "conditional_MI": "1.5791", "MI_reduction_pct": "23.4", "is_mediated": "False"},
            {"edge": "produced-ejection", "mediator": "tbl_fill", "baseline_MI": "0.4506",
             "conditional_MI": "0.3548", "MI_reduction_pct": "21.2", "is_mediated": "False"},
        ]
        path = ROOT / "analysis_output/D_N6_conditional_mi.csv"
        with path.open(newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
        add("candidate-mediation values", rows == expected_cmi,
            f"{len(rows)} rows; all fields checked")
    except Exception as exc:
        add("candidate-mediation values", False, str(exc))

    try:
        expected_edges = [
            "fom-main_comp", "produced-cyl_main", "produced-ejection",
            "produced-tbl_fill", "produced-waste",
        ]
        path = ROOT / "analysis_output/D_N6_candidate_unmediated_edges.csv"
        with path.open(newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
        found = [row["candidate_unmediated_edge"] for row in rows]
        add("candidate-unmediated ordering", found == expected_edges,
            f"{len(found)} deterministic rows")
    except Exception as exc:
        add("candidate-unmediated ordering", False, str(exc))

    summary_a = ROOT / "tables/table_main_methods_summary.csv"
    try:
        nw = json.loads((ROOT / "results/network_analysis.json").read_text(encoding="utf-8"))
        n33 = nw["experiment_2_density_sweep"]["N33"]
        bs80 = nw["experiment_3_bootstrap_sensitivity"]["ratio_0.800"]
        bs100 = nw["experiment_3_bootstrap_sensitivity"]["ratio_1.000"]
        add("density sweep N33 (v3)",
            abs(n33["bridge_entropy_norm"] - 0.4342) < 1e-4
            and abs(n33["bridge_gini"] - 0.7738) < 1e-4
            and n33["top3_bridges"][0][0] == "fom",
            f"H={n33['bridge_entropy_norm']}, G={n33['bridge_gini']}, bridge={n33['top3_bridges'][0][0]}")
        add("bootstrap 80% (v3)",
            abs(bs80["tbl_fill_hub_stability"] - 0.814) < 1e-3
            and abs(bs80["tbl_fill_bridge_stability"] - 0.792) < 1e-3,
            f"hub={bs80['tbl_fill_hub_stability']}, bridge={bs80['tbl_fill_bridge_stability']}")
        add("bootstrap 100% deterministic (v3)",
            bs100["tbl_fill_hub_stability"] == 1.0
            and bs100["top3_bridges"][0] == ["fom", 1.0],
            f"hub tbl_fill={bs100['tbl_fill_hub_stability']}, bridge={bs100['top3_bridges'][0][0]} 100%")
        add("bridge switches (v3)", nw["experiment_2_bridge_switches"]["total_switches"] == 5,
            f"{nw['experiment_2_bridge_switches']['total_switches']} switches")
        eig = nw["experiment_4_multi_centrality"]["eigenvector"]
        add("eigenvector centrality (v3)",
            abs(eig["top5_stability"][0][1] - 0.70) < 1e-3
            and eig["top5_stability"][0][0] == "fom",
            f"top1={eig['top5_stability'][0][0]} {eig['top5_stability'][0][1]}, tbl_fill={eig['tbl_fill_stability']}")
    except Exception as exc:
        add("network analysis v3", False, str(exc))
    try:
        st = json.loads((ROOT / "results/statistics.json").read_text(encoding="utf-8"))
        perm = st["4_bridge_permutation"]
        add("switch permutation test (v3)",
            perm["observed_switches"] == 5
            and abs(perm["perm_mean"] - 6.1) < 0.05
            and abs(perm["p_value"] - 0.463) < 1e-3,
            f"obs={perm['observed_switches']}, null={perm['perm_mean']}, p={perm['p_value']}")
        add("ADF stationarity (v3)",
            abs(st["1_overall_stationary_pct"] - 76.4) < 0.05,
            f"overall={st['1_overall_stationary_pct']}%")
    except Exception as exc:
        add("statistics v3", False, str(exc))
    try:
        tb = json.loads((ROOT / "results/threshold_bootstrap.json").read_text(encoding="utf-8"))
        txt = json.dumps(tb)
        add("threshold bootstrap bridge", "ejection" not in txt and "tbl_fill" in txt,
            "bridge=tbl_fill across thresholds N=25-50, no ejection artefact")
    except Exception as exc:
        add("threshold bootstrap", False, str(exc))
    try:
        with summary_a.open(newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
        xgb = next(row for row in rows if row["method"] == "XGBoost (8 features)")
        add("XGBoost AUC", xgb["AUC_CV"] == "0.763" and xgb["AUC_std"] == "0.032"
            and xgb["AUC_Temporal"] == "0.692",
            f"CV={xgb['AUC_CV']}±{xgb['AUC_std']}, temporal={xgb['AUC_Temporal']}")
        add("summary placeholders", "TBD" not in summary_a.read_text(encoding="utf-8-sig"), "no TBD values")
    except Exception as exc:
        add("methods summary", False, str(exc))

    manuscript = (ROOT / "manuscript/PharmaMI_manuscript.md").read_text(encoding="utf-8")
    add("manuscript AUC wording", "0.919±0.026" in manuscript, "matches between-run SD")
    add(
        "control-experiment manuscript consistency",
        "partial correlation identified 34 edges" in manuscript
        and "| Partial correlation | 34 | Absolute partial r > 0.1 |" in manuscript,
        "34 partial-correlation edges at absolute partial r > 0.1",
    )
    try:
        with (ROOT / "analysis_output/D_FINAL_control_experiment.csv").open(
            newline="", encoding="utf-8-sig"
        ) as handle:
            control_rows = {row["method"]: row for row in csv.DictReader(handle)}
        control_ok = (
            control_rows["MI"]["n_edges"] == "33"
            and control_rows["PartialCorr"]["n_edges"] == "34"
            and control_rows["LASSO"]["n_edges"] == "28"
            and control_rows["PartialCorr"]["Jaccard_vs_MI"] == "0.34"
            and control_rows["LASSO"]["Jaccard_vs_MI"] == "0.3261"
        )
        add("control-experiment CSV values", control_ok, "33/34/28 edges; overlaps checked")
    except Exception as exc:
        add("control-experiment CSV values", False, str(exc))
    if not repository:
        for rel in [
            "submission_files/Manuscript_JPI.docx",
            "submission_files/Cover_Letter_JPI.docx",
            "submission_files/Online_Resource_1_JPI.pdf",
        ]:
            path = ROOT / rel
            add(rel, path.is_file() and path.stat().st_size > 0, "present" if path.is_file() else "missing")
        for index in range(1, 9):
            path = ROOT / f"submission_files/Fig{index}.tif"
            add(
                f"submission_files/Fig{index}.tif",
                path.is_file() and path.stat().st_size > 10_000,
                f"{path.stat().st_size:,} bytes" if path.is_file() else "missing",
            )
    add("manuscript stale values", not re.search(r"0\.638|0\.863|0\.919±0\.073|98\.4%|99\.8%|55\.2%|0\.816|0\.984|0\.991|0\.762|0\.679|0\.784|0\.676|Figure 6[a-c]", manuscript),
        "no known superseded values or stale figure references")

    deprecated = [
        ROOT / "code/sensor_transfer_entropy.py",
        ROOT / "tables/table_s02_transfer_entropy.csv",
    ]
    add("deprecated TE artifacts absent", not any(path.exists() for path in deprecated),
        "old script and table removed")

    method_text = (ROOT / "tables/table_s07_method_reference.csv").read_text(
        encoding="utf-8-sig"
    )
    terminology_ok = (
        "Residualized lagged MI,Schreiber [1],Exploratory screen" in method_text
        and "Transfer entropy,Schreiber [1]" not in method_text
        and "direction screen" not in (
            ROOT / "supplementary/supplementary.md"
        ).read_text(encoding="utf-8")
        and "supplementary directional measure" not in manuscript
    )
    add("RMI terminology synchronized", terminology_ok,
        "method reference and prose use non-directional RMI terminology")

    text_suffixes = {".py", ".md", ".txt", ".csv", ".json"}
    all_text = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in ROOT.rglob("*")
                         if p.is_file() and p.suffix.lower() in text_suffixes)
    patterns = [r"sk-[A-Za-z0-9_-]{20,}", r"ghp_[A-Za-z0-9]{20,}", r"github_pat_[A-Za-z0-9_]{20,}"]
    add("credential scan", not any(re.search(pattern, all_text) for pattern in patterns), "no token-shaped literals")

    lines = ["# Reproducibility and integrity check", "",
             f"Generated: {datetime.now(timezone.utc).isoformat(timespec='seconds')}", "",
             "This validates included artifacts and selected reported values. It does not claim to rerun analyses whose external IndPenSim or SECOM inputs are not redistributed.", "",
             "| Check | Status | Detail |", "|---|:---:|---|"]
    lines.extend(f"| {name} | {'PASS' if ok else 'FAIL'} | {detail} |" for name, ok, detail in checks)
    passed = sum(ok for _, ok, _ in checks)
    lines.extend(["", f"Result: **{passed}/{len(checks)} checks passed**."])
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(REPORT)
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repository", action="store_true", help="Skip submission-only documents and Krka data")
    args = parser.parse_args()
    sys.exit(main(repository=args.repository))
