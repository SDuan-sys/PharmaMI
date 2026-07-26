# Reproducibility and integrity check

Generated: 2026-07-26T09:14:57+00:00

This validates included artifacts and selected reported values. It does not claim to rerun analyses whose external IndPenSim or SECOM inputs are not redistributed.

| Check | Status | Detail |
|---|:---:|---|
| repository mode | PASS | submission-only documents and Krka data are not required |
| tables/table_main_methods_summary.csv | PASS | present |
| tables/table_s09_bridge_contestability.csv | PASS | present |
| tables/table_s21_pr_auc.csv | PASS | present |
| results/ae_transfer_multi_v2.json | PASS | present |
| code/main.py | PASS | present |
| code/regenerate_figure2.py | PASS | present |
| code/sensor_mi_network.py | PASS | present |
| code/sensor_granger.py | PASS | present |
| code/quality_xgboost.py | PASS | present |
| code/quality_ae_crossval.py | PASS | present |
| code/quality_lstm.py | PASS | present |
| code/plotting.py | PASS | present |
| code/regenerate_figures56.py | PASS | present |
| figures/Fig1_mi_network.png | PASS | 506,728 bytes |
| figures/Fig2_auc_barchart.png | PASS | 161,671 bytes |
| figures/Fig3_risk_stratification.png | PASS | 67,110 bytes |
| figures/Fig4_ae_architecture.png | PASS | 98,043 bytes |
| figures/Fig5_temporal_panorama.png | PASS | 151,680 bytes |
| figures/Fig6_bootstrap_stability.png | PASS | 108,938 bytes |
| figures/Fig7_density_phase.png | PASS | 114,879 bytes |
| figures/Fig8_sensor_mmd.png | PASS | 66,094 bytes |
| figures/FigS1_mi_heatmaps.png | PASS | 367,124 bytes |
| figures/FigS2_network_analytics.png | PASS | 149,392 bytes |
| AE+Transfer AUC | PASS | 0.9187±0.0259 from 10 run means |
| Table S2 residualized lagged MI | PASS | 6 pairs; all fields checked |
| Table S2B first-difference sensitivity | PASS | 6 pairs; all fields checked |
| Table S2C batch-bootstrap uncertainty | PASS | 6 pairs; all fields checked |
| candidate-mediation values | PASS | 2 rows; all fields checked |
| candidate-unmediated ordering | PASS | 5 deterministic rows |
| density sweep N33 (v3) | PASS | H=0.4342, G=0.7738, bridge=fom |
| bootstrap 80% (v3) | PASS | hub=0.814, bridge=0.792 |
| bootstrap 100% deterministic (v3) | PASS | hub tbl_fill=1.0, bridge=fom 100% |
| bridge switches (v3) | PASS | 5 switches |
| eigenvector centrality (v3) | PASS | top1=fom 0.7, tbl_fill=0.085 |
| switch permutation test (v3) | PASS | obs=5, null=6.1, p=0.463 |
| ADF stationarity (v3) | PASS | overall=76.4% |
| threshold bootstrap bridge | PASS | bridge=tbl_fill across thresholds N=25-50, no ejection artefact |
| XGBoost AUC | PASS | CV=0.763±0.032, temporal=0.692 |
| summary placeholders | PASS | no TBD values |
| manuscript AUC wording | PASS | matches between-run SD |
| control-experiment manuscript consistency | PASS | 34 partial-correlation edges at absolute partial r > 0.1 |
| control-experiment CSV values | PASS | 33/34/28 edges; overlaps checked |
| manuscript stale values | PASS | no known superseded values or stale figure references |
| deprecated TE artifacts absent | PASS | old script and table removed |
| RMI terminology synchronized | PASS | method reference and prose use non-directional RMI terminology |
| credential scan | PASS | no token-shaped literals |

Result: **47/47 checks passed**.
