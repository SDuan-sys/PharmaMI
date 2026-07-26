# Supplementary Information

## Supplementary Materials

**Table S1. Soft sensor cross-prediction (11→1 OLS R²).**

| Target Sensor | R² (OLS) | ± | Redundancy |
|------|:---:|:---:|:---:|
| tbl_speed | 0.999 | 0.002 | HIGH |
| fom | 0.998 | 0.003 | HIGH |
| cyl_pre | 0.585 | 0.509 | MEDIUM |
| SREL | 0.012 | 0.118 | LOW |
| stiffness | −0.493 | 0.487 | LOW |
| produced | −1.000 | 0.806 | LOW |
| tbl_fill | −1.790 | 2.288 | LOW |
| main_comp | −3.934 | 5.232 | LOW |
| ejection | −4.231 | 5.806 | LOW |
| cyl_main | −6.509 | 8.376 | LOW |
| waste | −11.144 | 12.202 | LOW |
| pre_comp | −34.167 | 63.376 | LOW |

*Each sensor is predicted from the remaining 11 sensors using ordinary least squares regression. Negative R² indicates that the 11-predictor mean is a worse predictor than the target's own mean—i.e., the sensor carries information not recoverable from the other 11. The extreme pre_comp value (R²=−34.167) arises from near-singular collinearity among the 11 predictor sensors; Ridge regression (α=1.0) yields R²=0.996, confirming the negative OLS R² is a collinearity artifact. Redundancy classification: HIGH (R²>0.95), MEDIUM (0.50<R²≤0.95), LOW (R²≤0.50).*

**Table S2. Exploratory residualized lagged-MI asymmetry screen (preliminary sensitivity analysis; 55-batch subset; see footnote) for six prespecified sensor pairs chosen as exploratory examples.**

| Sensor Pair | RMI (fwd) | RMI (rev) | Net RMI | Sign-implied ordering | Asym. Ratio |
|------|:---:|:---:|:---:|------|:---:|
| produced–waste | 1.0639 | 1.5234 | −0.4595 | waste → produced | 0.3016 |
| produced–cyl_main | 0.4932 | 0.5007 | −0.0075 | cyl_main → produced | 0.0150 |
| produced–main_comp | 0.0919 | 0.0621 | +0.0297 | produced → main_comp | 0.3237 |
| fom–main_comp | 0.0752 | 0.0382 | +0.0370 | fom → main_comp | 0.4918 |
| pre_comp–main_comp | 0.0451 | 0.0319 | +0.0133 | pre_comp → main_comp | 0.2944 |
| main_comp–stiffness | 0.0392 | 0.0366 | +0.0027 | main_comp → stiffness | 0.0676 |

*Net RMI = RMI_fwd − RMI_rev, computed from unrounded estimates (displayed values rounded to four decimals). The arrow reports only the sign-implied ordering and is not an inferred causal or predictive direction. Asymmetry ratio = |net RMI| / max(RMI_fwd, RMI_rev). This table is a PRELIMINARY SENSITIVITY ANALYSIS for four reasons. (1) Subset: an exploratory 55-batch subset (27,500 time points)—the first three lexicographically sorted CSV members of Process.zip, up to 20 batches per file, 500 time points per batch; batch-dependent downsampling strides make "lag 1" span roughly 10–330 s (median ≈30 s) rather than a consistent physical lag. (2) Estimator: the quantity is MI between the lagged source and the target residual after linear regression on the lagged target, using the Kraskov-Stögbauer-Grassberger kNN estimator (k=3); it is not conditional transfer entropy because the source is not conditioned on target history. (3) Trend sensitivity: the analyzed series are strongly trending or cumulative. RMI was calculated separately within each batch and averaged with equal batch weight; first-difference results are reported in Table S2B and equal-batch bootstrap uncertainty in Table S2C. (4) Pair selection: the six pairs are prespecified exploratory examples; no complete time-series-MI ranking, selection rule, or multiplicity treatment is provided.*

**Table S2B. First-difference sensitivity of the residualized lagged-MI screen.**

| Sensor Pair | Raw Net RMI | Differenced RMI (fwd) | Differenced RMI (rev) | Differenced Net RMI | Raw sign-implied ordering | Differenced sign-implied ordering |
|------|:---:|:---:|:---:|:---:|------|------|
| produced–waste | −0.4595 | 0.0226 | 0.0280 | −0.0054 | waste → produced | waste → produced |
| produced–cyl_main | −0.0075 | 0.0235 | 0.0216 | +0.0019 | cyl_main → produced | produced → cyl_main |
| produced–main_comp | +0.0297 | 0.0365 | 0.0363 | +0.0002 | produced → main_comp | produced → main_comp |
| fom–main_comp | +0.0370 | 0.0116 | 0.0130 | −0.0014 | fom → main_comp | main_comp → fom |
| main_comp–stiffness | +0.0027 | 0.0255 | 0.0267 | −0.0012 | main_comp → stiffness | stiffness → main_comp |
| pre_comp–main_comp | +0.0133 | 0.0265 | 0.0255 | +0.0010 | pre_comp → main_comp | pre_comp → main_comp |

*First differencing attenuated the produced–waste net magnitude by 98.8% and changed the net sign for three of six pairs. Equal-batch bootstrap results are reported in Table S2C; these remain descriptive sign changes, not evidence of directional reversal.*

**Table S2C. Equal-batch bootstrap uncertainty for raw and first-differenced net RMI (10,000 resamples).**

| Sensor Pair | Raw Net RMI | Raw 95% CI | Raw same-sign proportion | Differenced Net RMI | Differenced 95% CI | Differenced same-sign proportion |
|------|:---:|:---:|:---:|:---:|:---:|:---:|
| produced–waste | −0.4595 | [−0.6636, −0.2656] | 1.000 | −0.0054 | [−0.0131, 0.0023] | 0.910 |
| produced–cyl_main | −0.0075 | [−0.0301, 0.0091] | 0.756 | +0.0019 | [−0.0044, 0.0079] | 0.733 |
| produced–main_comp | +0.0297 | [0.0172, 0.0425] | 1.000 | +0.0002 | [−0.0109, 0.0106] | 0.512 |
| fom–main_comp | +0.0370 | [0.0227, 0.0526] | 1.000 | −0.0014 | [−0.0070, 0.0042] | 0.694 |
| main_comp–stiffness | +0.0027 | [−0.0069, 0.0126] | 0.703 | −0.0012 | [−0.0097, 0.0072] | 0.617 |
| pre_comp–main_comp | +0.0133 | [0.0058, 0.0205] | 1.000 | +0.0010 | [−0.0042, 0.0063] | 0.645 |

*Percentile intervals resample the 55 batches with replacement and weight batches equally. The same-sign proportion is the fraction of bootstrap mean nets with the observed sign; it is descriptive, not a p-value or a test of causal/predictive direction. Four raw intervals, but no first-differenced interval, exclude zero.*

**Table S3. Sensor aging vulnerability analysis under 0-50% linear drift.**

| Feature | Max AUC Drop | Drift Level | Vulnerability |
|------|:---:|:---:|:---:|
| anomaly_score | 0.208 | 2% | Critical |
| fom_mean | 0.059 | 50% | Moderate |
| tbl_speed_mean | 0.040 | 10% | Moderate |
| SREL_production_mean | 0.026 | 1% | Moderate |
| total_waste | 0.026 | 50% | Moderate |
| startup_waste | 0.000 | — | Robust |
| tbl_speed_0_duration | 0.000 | — | Robust |
| weekend | 0.000 | — | Robust |

**Table S4. Cross-industry validation — 3σ anomaly detection on SECOM vs. Krka.**

| Dataset | Domain | N | Features | 3σ AUC |
|------|------|:---:|:---:|:---:|
| Krka | Pharmaceutical | 1,005 | 12 | 0.466 |
| SECOM | Semiconductor | 1,567 | 591 | 0.585 |

*3σ anomaly score is computed as the fraction of sensor readings exceeding μ±3σ per batch. Both datasets produce AUC near 0.5 (random chance), indicating that statistical process anomalies alone are insufficient for quality prediction across manufacturing domains. SECOM features were selected as the 591 sensors with <10% missing data; an additional 330,720 original covariance estimates (600×591) were excluded for computational tractability. SECOM source: UCI Machine Learning Repository [2].*

**Table S5. Economic optimal threshold analysis with proper train/val/test split.**

| FN/FP Cost Ratio | Threshold (Val) | Test F1 | Test FNR | Test FPR |
|:---:|:---:|:---:|:---:|:---:|
| 0.2 | 0.574 | 0.673 | 49.3% | 0.0% |
| 1.0 | 0.495 | 0.736 | 38.7% | 3.2% |
| 5.0 | 0.228 | 0.694 | 9.3% | 42.1% |
| 10.0 | 0.109 | 0.584 | 0.0% | 84.9% |

**Table S6. XGBoost feature importance (permutation importance, 50 repeats, AUC scoring).**

| Feature | Importance | ± |
|------|:---:|:---:|
| fom_mean | 0.129 | ±0.018 |
| tbl_speed_mean | 0.113 | ±0.017 |
| SREL_production_mean | 0.082 | ±0.018 |
| total_waste | 0.005 | ±0.015 |
| tbl_speed_0_duration | 0.002 | ±0.013 |
| weekend | −0.000 | ±0.001 |
| anomaly_score | −0.012 | ±0.008 |
| startup_waste | −0.031 | ±0.010 |

**Table S7. Relationship between methods evaluated in this study and their original publications.** "Adapted" indicates architectural reuse with modified evaluation; "Extended" indicates novel components added beyond the original method.

| Method | Reference | Role in This Study | Modification |
|------|------|------|------|
| MI (kNN estimator) | Kraskov et al. [3]; Cover & Thomas [4] | Core analysis | Extended: 2,000 permutation tests (empirical p-value, min p=0.0005) + Bonferroni correction (α=7.58×10⁻⁴) |
| Granger causality | Granger [5] | Core analysis | Standard bivariate OLS implementation |
| Residualized lagged MI | Schreiber [1] | Exploratory screen | Not conditional transfer entropy; raw, first-difference, and equal-batch bootstrap sensitivity reported in Tables S2–S2C |
| 3σ Anomaly Detection | — | Baseline | Standard implementation |
| CUSUM | Page [6] | Benchmark | Standard implementation |
| EWMA | Roberts [7] | Benchmark | Standard implementation |
| Hotelling's T² | Hotelling [8] | Benchmark | Standard implementation |
| PCA-SPE | Jackson & Mudholkar [9] | Benchmark | Standard implementation |
| One-Class SVM | Schölkopf et al. [10] | Benchmark | Standard implementation, contamination=0.05 |
| Local Outlier Factor | Breunig et al. [11] | Benchmark | Standard implementation, contamination=0.05 |
| Isolation Forest | Liu et al. [12] | Benchmark | Standard implementation, contamination=0.05 |
| XGBoost | — | Quality prediction | 8 engineered features + 5-fold CV + permutation importance |
| Random Forest | — | Risk stratification | Same 8-feature set |
| LSTM-AE (1L) | Antonucci et al. [13] | Literature comparison | Different task: reconstruction-based fault detection → AUC-based quality prediction. Original paper evaluates fault detection via rolling threshold on reconstruction error; lower AUC reflects the normality-vs-quality gap rather than architectural deficiency. |
| LSTM-AE (3L) | Aghaee et al. [14] | Literature comparison | Different task: reconstruction + SPE/T² → AUC-based quality prediction. Original paper evaluates fault detection rate on simulated faults; AUC-based quality assessment represents a different use case. |
| Physics LSTM-AE | This study | Novel | 2× weighted reconstruction loss on produced, waste, and cyl_main sensors |
| MLP-AE | This study | Baseline | 12→8→4→8→12 architecture |
| AE+Transfer | Pan & Yang [15] | Novel application | Simulation pretraining + Krka fine-tuning + classifier head (4→4→1) |
| Quality labels | ICH Q3B(R2) [16] | Label definition | Total impurities > 0.15% (exploratory ICH-derived proxy; product dose and impurity composition not disclosed) |
| Tablet compression simulation | This study | Data generation | PharmaMI simulation framework mirroring Krka sensor schema |

**Table S8. Domain Randomization and incremental fine-tuning results under temporal validation.**

| Strategy | Temporal Mean | Std | Δ vs. Baseline | Folds |
|------|:---:|:---:|:---:|------|
| Standard pretraining (baseline) | 0.678 | ±0.134 | — | [0.772, 0.631, 0.550, 0.576, 0.861] |
| Incremental fine-tuning (encoder unfrozen) | 0.556 | — | −0.122 | [0.799, 0.320]† |
| Domain Randomization (seed 0) | 0.499 | ±0.072 | −0.179 | [0.417, 0.426, 0.535, 0.571, 0.543] |
| Domain Randomization (seed 1) | 0.465 | ±0.192 | −0.213 | [0.264, 0.264, 0.602, 0.515, 0.680] |
| Domain Randomization (seed 2) | 0.511 | ±0.112 | −0.166 | [0.326, 0.504, 0.604, 0.530, 0.593] |

*Panel B: 20-run aggregate (independent seeds, encoder frozen, classifier retrained)*

| Strategy | Temporal Mean | Std | Δ vs. Baseline | n |
|------|:---:|:---:|:---:|------|
| Standard pretraining (baseline) | 0.525 | ±0.060 | — | 20 |
| Domain Randomization (aggregate) | 0.557 | ±0.039 | +0.032 ±0.069 | 20 |

*†Incremental fine-tuning terminated at 2/5 folds due to evident degradation. Panel A shows a single representative temporal run; Panel B aggregates 20 independent runs with different random seeds. The 0.525 baseline (Panel B) is the authoritative temporal estimate used for cross-method comparisons in Tables S11, S16, and S19. NOTE: DR performance SD=0.039; paired delta SD=0.069 shown separately. DR augmentations: per-sensor Gaussian noise (0–15% σ), systematic bias (±10% σ), temporal stretch (0.8–1.2×).*

**Table S9. Bridge contestability index (normalized betweenness entropy H_norm) across network densities and datasets.**

*Panel A: Krka density sweep (single-sample network)*

| Edges | Density | H_norm | Gini | Top Bridge (bt) |
|------|:---:|:---:|:---:|------|
| 33 | 0.500 | 0.4342 | 0.7738 | fom (0.109) |
| 35 | 0.530 | 0.5316 | 0.7292 | produced (0.164) |
| 38 | 0.576 | 0.5130 | 0.7500 | produced (0.164) |
| 40 | 0.606 | 0.5130 | 0.7500 | produced (0.164) |
| 43 | 0.652 | 0.4703 | 0.7854 | tbl_fill (0.291) |
| 46 | 0.697 | 0.4757 | 0.7812 | tbl_fill (0.273) |
| 48–64 | 0.727–0.970 | 0.4971–0.5011 | 0.7557–0.7611 | tbl_fill (0.200) |

*Structural transition at d≈0.65 (N=43): H_norm drops from 0.51→0.47, Gini rises from 0.75→0.79, bridge shifts from produced to tbl_fill and remains invariant through N=66. Five genuine bridge identity switches occurred across N=1–66: the degenerate single-edge network (N=1) has no bridge; the trajectory then runs tbl_speed→produced→tbl_fill→fom→produced→tbl_fill (Supplementary Table S20).*

*Panel B: Cross-dataset bridge entropy at representative thresholds*

| Dataset | Max Edges | Density | Thresholds Tested | H_norm Range | Bridge Identity |
|------|:---:|:---:|------|:---:|------|
| Krka | 66 | 0.152–1.000 | 10, 20, 30, 40, 50, 66 | 0.359–0.513 | tbl_fill→produced→tbl_fill |
| Compression Sim | 47 | 0.712 | 10, 20, 30, 40, 47 | 0.248–0.610 | waste→tbl_fill |
| Fermentation Sim | 36 | 1.000 | 10, 20, 30, 36 | 0.362–0.636 | Agitator→CO2 |

*The SECOM topology row was withdrawn: the legacy values originated from a pre-revision graph implementation whose cross-dataset graphs included foreign nodes, and the SECOM edge list is not redistributed, so the values could not be recomputed with the corrected code (see code/REPRODUCTION_GUIDE.md). For Krka network topology, H_norm≈0.47 near the 43-edge threshold marks the density-sweep regime in which the full-sample bridge is tbl_fill (N≥42); separately, m-out-of-n resampling of the fixed top-33 network identified tbl_fill as the modal bridge in 79.2% of replicates at m = 0.8n. Higher H_norm (≥0.75) indicates diffuse betweenness—no single node dominates the network structurally. The cross-dataset MI structure underlying this comparison is shown as heatmaps in Supplementary Figure S1, and a combined three-panel view of the Krka bootstrap sensitivity, density sweep, and per-sensor domain gap (main-text Figures 6–8) is provided in Supplementary Figure S2.*

**Table S10. Multi-centrality bootstrap stability and resample sensitivity on Krka MI network (top-33 edges).**

*Panel A: Bootstrap stability of top hub across centrality measures (200 resamples)*

| Centrality | tbl_fill Stability | produced Stability | Next Competitor |
|------|:---:|:---:|------|
| Weighted Degree | 79.0% | 7.5% | fom (10.5%) |
| Betweenness | 84.0% | 14.0% | produced (14.0%) |
| Eigenvector | 8.5% | 0.0% | fom (70.0%, dominant) |
| PageRank | 78.5% | 14.5% | produced (14.5%) |

*Degree, eigenvector, and PageRank centralities use MI strength as edge weight; betweenness uses the inverse-MI distance (shorter = stronger). Under eigenvector centrality fom—not tbl_fill—is the dominant hub (70.0% stability), reflecting fom's strong connections to other high-MI nodes; tbl_fill dominates the three remaining measures.*

*Panel B: Bootstrap sensitivity — hub and bridge stability at varying resample ratios (500 m-out-of-n bootstrap replicates for m<n, plus a single deterministic full-data evaluation at m = n)*

| Resample Ratio | m | tbl_fill Hub | tbl_fill Bridge | Dominant Bridge |
|:---:|:---:|:---:|:---:|------|
| 50% | 502 | 79.2% | 60.0% | tbl_fill (60.0%) vs produced (20.0%) |
| 63.2% | 635 | 80.8% | 73.2% | tbl_fill (73.2%) |
| 80% | 804 | 81.4% | 79.2% | tbl_fill (79.2%) |
| 90% | 904 | 84.4% | 84.2% | tbl_fill (84.2%) |
| 100% | 1,005 | 100.0% | 0.0% | fom (100.0%) |

*At m = n the full dataset was evaluated once as a deterministic reference: hub = tbl_fill and bridge = fom (the full-sample betweenness leader)—this row is a sanity check, not a stability estimate. Under m < n resampling (m/n = 0.5–0.9, sampling with replacement), tbl_fill is the modal hub (79.2–84.4%) and the modal bridge (60.0–84.2%), with stability increasing with sample size.*

**Table S11. Domain Randomization ablation study — isolated augmentation components under temporal validation.**

| Augmentation Strategy | Temporal Mean | Std | Δ vs. Baseline | Interpretation |
|------|:---:|:---:|:---:|------|
| Standard pretraining (baseline) | 0.525 | — | — | — |
| Systematic bias 10% σ | 0.514 | ±0.107 | −0.011 | Mild degradation |
| Full DR (noise 0–15% + bias ±10% + stretch 0.8–1.2×) | 0.536 | ±0.186 | +0.011 | — |
| Temporal stretch only (0.8–1.2×) | 0.555 | ±0.163 | +0.030 | — |
| Gaussian noise 15% σ | 0.557 | ±0.064 | +0.032 | — |
| Noise+bias (no stretch) | 0.558 | ±0.105 | +0.033 | — |
| Gaussian noise 30% σ | 0.580 | ±0.153 | +0.055 | — |
| Systematic bias 20% σ | 0.609 | ±0.144 | +0.084 | — |
| **Noise 30% + stretch (no bias)** | **0.623** | **±0.135** | **+0.098** | **Best performance; suggestive of diversity–noise trade-off (see Discussion)** |

*Noise+stretch without bias achieves the best performance of all tested conditions (Δ=+0.098), consistent with a diversity–noise trade-off hypothesis (see Discussion).*

**Table S12. Maximum Mean Discrepancy (MMD) and per-sensor distributional distance between compression simulation and Krka real data.**

*Panel A: MMD with RBF and linear kernels (100 bootstrap estimates each)*

| Kernel | MMD | ± | CI [2.5%, 97.5%] |
|------|:---:|:---:|------|
| Linear | 1.717 | 0.360 | [1.01, 2.42] |
| RBF (σ=0.5) | 0.290 | 0.017 | [0.257, 0.324] |
| RBF (σ=1.0) | 0.306 | 0.020 | [0.267, 0.344] |
| RBF (σ=2.0) | 0.364 | 0.042 | [0.282, 0.445] |

*Panel B: Per-sensor distributional distance and domain overlap*

| Sensor | Wasserstein | JS Divergence | Cohen's d | Domain Overlap |
|------|:---:|:---:|:---:|:---:|
| tbl_speed | 0.863 | 0.239 | 0.96 | 51.7% |
| fom | 0.748 | 0.278 | 0.91 | 47.4% |
| cyl_main | 0.801 | 0.172 | 0.52 | 96.3% |
| produced | 0.572 | 0.085 | 0.40 | 96.0% |
| waste | 0.473 | 0.119 | 0.41 | 88.2% |
| cyl_pre | 0.414 | 0.158 | 0.40 | 93.7% |
| SREL | 0.382 | 0.053 | 0.36 | 76.8% |
| tbl_fill | 0.561 | 0.168 | 0.27 | 96.2% |
| main_comp | 0.337 | 0.043 | 0.29 | 95.5% |
| pre_comp | 0.249 | 0.076 | 0.18 | 43.4% |
| ejection | 0.246 | 0.019 | 0.06 | 81.7% |
| stiffness | 0.248 | 0.095 | 0.02 | 89.7% |

*Speed-related sensors (tbl_speed, fom, cyl_main) show the largest simulation-real domain gap. Mechanical sensors (stiffness, ejection, pre_comp) are well-matched. Mean domain overlap across all sensors: 79.7%. Domain overlap is the fraction of Krka batch-mean features falling within the simulation feature range.*

**Table S13. Fermentation pretraining transfer experiment — alternative pretraining source under temporal validation.**

| Pretraining Strategy | Temporal Mean | Std | Δ vs. Baseline |
|------|:---:|:---:|:---:|
| Tablet Compression (baseline) | 0.525 | — | — |
| Fermentation (IndPenSim) | 0.632 | ±0.176 | +0.107 |
| Fermentation + DR | 0.552 | ±0.194 | +0.027 |

*Fermentation pretraining outperforms the tablet-compression baseline (+0.107 AUC: 0.632 vs 0.525), but adding domain randomization eliminates this gain (+0.027). These values were generated by `code/exp_fermentation_transfer.py` using `data/fermentation/100_Batches_IndPenSim.zip`.*

**Table S14. DR ablation component comparison under temporal validation.**

| Condition | Temporal Mean | Std | Δ vs. 0.525 Baseline |
|------|:---:|:---:|:---:|
| Standard pretraining (baseline) | 0.525 | — | — |
| Bias 10% σ | 0.514 | ±0.107 | −0.011 |
| Full DR (noise+bias+stretch) | 0.536 | ±0.186 | +0.011 |
| Stretch only (0.8–1.2×) | 0.555 | ±0.163 | +0.030 |
| Noise 15% σ | 0.557 | ±0.064 | +0.032 |
| Noise + Bias (no stretch) | 0.558 | ±0.105 | +0.033 |
| Noise 30% σ | 0.580 | ±0.153 | +0.055 |
| Bias 20% σ | 0.609 | ±0.144 | +0.084 |
| **Noise 30% + stretch (no bias)** | **0.623** | **±0.135** | **+0.098** |

*These are single-run, fivefold temporal estimates compared against the 20-run aggregate baseline (0.525). Because the baseline and conditions were not run under the same paired design, formal paired t-tests are not appropriate. The directional pattern (noise+stretch performing best) is suggestive but requires validation with a paired experimental design. All conditions use the same AE architecture and 40+30 epoch training budget.*

**Table S15. MI threshold bootstrap sensitivity — tbl_fill hub and bridge stability at varying edge-count thresholds (200 resamples per threshold).**

| N Edges | Density | tbl_fill Hub | tbl_fill Bridge | Dominant Bridge |
|:---:|:---:|:---:|:---:|------|
| 25 | 0.379 | 70.0% | 67.5% | tbl_fill (67.5%) vs produced (25.0%) |
| 30 | 0.455 | 83.5% | 74.5% | tbl_fill (74.5%) vs produced (22.0%) |
| 33 | 0.500 | 78.0% | 82.5% | tbl_fill (82.5%) |
| 36 | 0.545 | 69.0% | 88.0% | tbl_fill (88.0%) |
| 40 | 0.606 | 83.5% | 92.5% | tbl_fill (92.5%) |
| 45 | 0.682 | 83.5% | 83.5% | tbl_fill (83.5%) |
| 50 | 0.758 | 92.0% | 90.0% | tbl_fill (90.0%) |

*tbl_fill is the modal hub (69.0–92.0%) and the modal bridge (67.5–92.5%) at every tested threshold N=25–50; the N=33 threshold used throughout this study lies well inside this stable regime. Betweenness is computed on inverse-MI distance, so the bridge analysis is directionally consistent with the hub analysis (MI strength). The bootstrap variability across thresholds reflects genuine sampling noise rather than a structural identity shift.*

**Table S16. Supervised classifiers from-scratch — no transfer learning, trained directly on Krka batch-mean features under TimeSeriesSplit.**

| Strategy | Temporal Mean | Std | Δ vs. AE+Transfer |
|------|:---:|:---:|:---:|
| AE+Transfer (simulation pretrained) | 0.525 | — | — |
| MLP from-scratch (no pretraining) | 0.710 | ±0.155 | +0.185 |
| AE from-scratch (no pretraining) | 0.745 | ±0.089 | +0.220 |

*MLP architecture: 12→8→4→4→1 (ReLU), AE architecture: 12→8→4→8→12 with 4→4→1 classifier (ReLU), both trained 70 epochs (Adam, lr=0.001). AE from-scratch uses joint reconstruction+classification loss and per-fold normalisation fitted on the training partition only. Folds (AE): [0.826, 0.665, 0.635, 0.784, 0.814]. Pretrained AE+Transfer achieved 0.525; training the same architecture directly on Krka achieved 0.745 (Δ=+0.220).*

**Table S17. Augmented Dickey-Fuller (ADF) stationarity test on 200 representative Krka batches per sensor.**

| Sensor | N Tested | % Stationary (p<0.05) | Median ADF p |
|------|:---:|:---:|:---:|
| SREL | 200 | 99.0% | <0.001 |
| main_comp | 200 | 98.5% | <0.001 |
| stiffness | 197 | 97.5% | <0.001 |
| ejection | 200 | 97.5% | <0.001 |
| pre_comp | 106 | 94.3% | <0.001 |
| cyl_pre | 30 | 90.0% | <0.001 |
| tbl_speed | 200 | 88.5% | <0.001 |
| fom | 200 | 87.5% | <0.001 |
| tbl_fill | 200 | 63.0% | <0.001 |
| waste | 200 | 63.0% | <0.001 |
| cyl_main | 190 | 51.6% | 0.029 |
| produced | 200 | 5.5% | 1.0 |
| **Overall** | 2,123 | **76.4%** | — |

*ADF test with maxlag=2 on all process segments per batch (200 evenly spaced batches spanning the full production period); zero-variance and too-short series are skipped, so pre_comp, cyl_main, cyl_pre and stiffness have fewer than 200 tested series. produced—the primary output variable—is stationary in only 5.5% of batches (a cumulative counter, as expected physically), limiting the interpretability of bivariate Granger results involving this sensor; SREL, by contrast, is stationary in 99.0% of batches.*

**Table S18. Bhattacharyya coefficient — per-sensor distributional overlap between simulation and Krka real data (complement to domain overlap in Table S12B).**

| Sensor | Bhattacharyya Coeff. | Interpretation |
|------|:---:|------|
| tbl_fill | 0.997 | Near-perfect overlap |
| pre_comp | 0.993 | Near-perfect |
| cyl_main | 0.990 | Near-perfect |
| main_comp | 0.977 | Near-perfect |
| cyl_pre | 0.961 | Near-perfect |
| waste | 0.959 | Near-perfect |
| SREL | 0.930 | Near-perfect |
| produced | 0.898 | Good |
| stiffness | 0.881 | Good |
| tbl_speed | 0.875 | Good |
| ejection | 0.859 | Good |
| fom | 0.846 | Good |
| **Mean** | **0.930** | — |

*Bhattacharyya coefficient (BC) ranges from 0 (no overlap) to 1 (identical distributions). BC ≥0.93 for 7/12 sensors, consistent with the 79.7% domain overlap in Table S12B. fom (0.846) and ejection (0.859) show the lowest BC values, complementing the Wasserstein-based finding that speed-related sensors are the most mismatched. These BC values originate from the original analysis run with the external simulation dataset; the packaged `code/exp_statistics.py` recomputes them only when the external simulation raw data are provided and otherwise records the provenance status explicitly.*

**Table S19. XGBoost on raw 12-dimensional sensor features — temporal validation under TimeSeriesSplit (same folds as Figure 5).**

| Method | Random Split AUC | Temporal Mean | Std | Folds |
|------|:---:|:---:|:---:|------|
| XGBoost raw 12D (single) | 0.954 | — | — | 70/30 split only |
| XGBoost raw 12D (temporal) | — | 0.754 | ±0.092 | [0.8547, 0.7113, 0.6180, 0.7867, 0.7993] |
| XGBoost 8-feature (temporal) | 0.763 | 0.692 | ±0.098 | [0.8159, 0.7061, 0.5614, 0.7416, 0.6365] |
| AE from-scratch (temporal) | — | 0.745 | ±0.089 | Table S16 |
| AE+Transfer (temporal) | 0.919 | 0.525 | ±0.060 | Figure 5 |

*Raw 12D features achieve 0.754 temporal AUC—comparable to AE from-scratch (0.745) and above XGBoost with engineered features (0.692). This confirms that raw sensor-mean features contain temporally predictive signal beyond the 8 engineered features, and that a simple tree-based model matches the best deep-learning method under temporal deployment. The wide fold range [0.618–0.855] mirrors the temporal instability observed across all methods.*

**Table S20. Bridge switch permutation test — Krka density sweep (N=1–66 edges).**

| Density regime | Edge range (N) | Dominant bridge(s) | Switches | Regime |
|:---|:--:|:---|:--:|:---|
| Sparse (d<0.50) | 1–32 | none (N=1), tbl_speed (N=2), produced (N=3–6), tbl_fill (N=7–30), fom (N=31–32) | 3 | Multi-bridge competition |
| Intermediate (d≈0.50–0.65) | 33–42 | fom (N=33–34), produced (N=35–41), tbl_fill (N=42) | 2 | Transition zone |
| Dense (d>0.65) | 43–66 | tbl_fill (N=43–66) | 0 | tbl_fill monopoly |

Summary statistics: observed switches = 5 (counting only transitions between distinct bridge identities; the degenerate single-edge network at N=1 has all-zero betweenness and therefore no bridge, and the first emergence of a non-degenerate bridge at N=2 is not counted as a switch). Permutation null (1,000 iterations, edge-weight shuffling with inverse-MI distance): mean = 6.1, 95% CI = [0, 13], lower-tail p = 0.463. Data correspond to the density sweep in Supplementary Table S9A. At N=3, tbl_speed and produced are exactly tied in betweenness (bt=0.036); produced is shown by tie-breaking.

**Table S21. PR-AUC summary for key supervised methods (complement to ROC-AUC in main text).**

| Method | Evaluation | AUC | PR-AUC | AUC ± Std | PR-AUC ± Std |
|------|------|:---:|:---:|:---:|:---:|
| XGBoost (8 features) | 5-fold CV | 0.7632 | 0.6526 | ±0.0325 | ±0.0369 |
| XGBoost (8 features) | Single split 70/30 | 0.7228 | 0.6842 | — | — |
| Random Forest (8 features) | Single split 70/30 | 0.7371 | 0.6849 | — | — |
| XGBoost (8 features) | TimeSeriesSplit | 0.6923 | 0.5455 | ±0.0977 | ±0.1345 |
| Random Forest (8 features) | TimeSeriesSplit | 0.6916 | 0.5325 | ±0.0454 | ±0.1165 |
| MLP-AE (reconstruction) | Single split 70/30 (window-level) | 0.9288 | 0.7000 | — | — |
| MLP-AE (reconstruction) | TimeSeriesSplit (12D batch-mean) | 0.5194 | 0.4185 | ±0.1360 | ±0.1635 |
| AE+Transfer (this study) | Single split 70/30 | 0.8755 | 0.7880 | — | — |
| AE+Transfer (this study) | 5-fold CV | 0.9190 | 0.7344 | ±0.0260 | ±0.1845 |

*PR-AUC computed with `sklearn.metrics.average_precision_score`. Because the positive class is 37.4% of batches, PR-AUC is more sensitive to class imbalance than ROC-AUC. The MLP-AE single-split AUC (0.9288) drops to 0.5194 under temporal validation on batch-mean features, confirming the single-split result is unreliable for deployment estimates. The AE+Transfer rows (0.9190 5-fold CV; 0.8755 single split; 0.525 temporal) are the authoritative artifacts of the original external run with the external simulation dataset (not redistributed; see `code/REPRODUCTION_GUIDE.md`). The two estimates are NOT like-for-like: the random-CV estimate used a computational budget of 200 real batch windows drawn from the initial production segment, whereas the temporal estimate used all 1,005 batches represented by 12-dimensional batch means under TimeSeriesSplit; the −0.394 difference therefore combines validation-protocol, cohort, and input-representation changes. The packaged scripts `quality_ae_crossval.py` and `exp_ae_transfer_multi_v2.py` reproduce the full pipeline once the simulation data are provided, and now sample the window budget evenly spaced across the entire production campaign for improved coverage (they do not reproduce the submitted artifacts bit-for-bit).*

---

## Data Quality and Preprocessing Notes

**Missing values.** The Krka Laboratory.csv contains 1,005 batches × 55 columns. Missing values are encoded as blank strings and are present in nine columns: `api_l_impurity` (370 missing), `api_total_impurities` (67), `api_water` (26), `api_ps01`, `api_ps05`, `api_ps09` (26 each), `tbl_min_weight` (10), `tbl_max_weight` (10), and `api_content` (2). The label-defining column `impurities_total` has no missing values, and the 12 process-sensor streams used for the network and quality-prediction analyses are complete. Batches with missing `api_total_impurities` were excluded from analyses using that variable; supervised analyses use `impurities_total`, which is complete for all 1,005 batches. Other missing values were handled by listwise deletion per analysis. The original dataset publication (Žagar & Mihelič, 2022) documents these characteristics.

**Spelling.** The column `resodual_solvent` reflects the spelling in the original release; we retain it unmodified.

**Hardness ranges.** In 479 batches, `tbl_av_hardness` falls outside the reported `tbl_min_hardness`–`tbl_max_hardness` interval; in 337 batches, `fct_av_hardness` falls outside its interval. These likely reflect field semantics (e.g., average of subsamples vs. per-tablet min/max) rather than data errors. Our analyses use `tbl_av_hardness` as a batch-level summary and do not rely on the min–max bounds.

**MI permutation p-values.** The `table_main01_mi_edges_complete.csv` reports empirical p-values from 2,000 label permutations per sensor pair. The top-ranking edges all share the minimum possible empirical p-value of 1/2001 ≈ 0.0005 (no null exceedances), producing a cluster of identical p-values for the significant edges. Lower-ranked edges show progressively higher p-values (0.001, 0.02, 0.1) as the exceedance count increases. This discrete distribution is an inherent property of empirical permutation testing with finite iterations; the exact exceedance counts are retained in the analysis output for auditability.

---

## Supplementary Figures

![Supplementary Figure S1](../figures/FigS1_mi_heatmaps.png)

**Figure S1. Cross-dataset mutual-information heatmaps.** Pairwise MI matrices for (a) the tablet-compression simulation and (b) the IndPenSim fermentation simulation, corresponding to the cross-dataset networks summarized in Table S9B and main-text Table 1 (Panel B). Sensor ordering is shared within each dataset; colour scale encodes MI magnitude.

![Supplementary Figure S2](../figures/FigS2_network_analytics.png)

**Figure S2. Combined network analytics for the Krka dataset.** Three-panel view of (a) bootstrap hub/bridge stability (main-text Figure 6), (b) density-dependent bridge contestability (main-text Figure 7), and (c) the per-sensor simulation–real domain gap (main-text Figure 8), for side-by-side comparison.

---

## References

1. Schreiber, T. Measuring information transfer. *Phys. Rev. Lett.* **85**, 461–464 (2000). https://doi.org/10.1103/PhysRevLett.85.461

2. McCann, M. & Johnston, A. SECOM dataset. *UCI Machine Learning Repository* (2008). https://doi.org/10.24432/C54305

3. Kraskov, A., Stögbauer, H. & Grassberger, P. Estimating mutual information. *Phys. Rev. E* **69**, 066138 (2004). https://doi.org/10.1103/PhysRevE.69.066138

4. Cover, T. M. & Thomas, J. A. *Elements of Information Theory* 2nd edn (Wiley-Interscience, 2006).

5. Granger, C. W. J. Investigating causal relations by econometric models and cross-spectral methods. *Econometrica* **37**, 424-438 (1969). https://doi.org/10.2307/1912791

6. Page, E. S. Continuous inspection schemes. *Biometrika* **41**, 100-115 (1954). https://doi.org/10.1093/biomet/41.1-2.100

7. Roberts, S. W. Control chart tests based on geometric moving averages. *Technometrics* **1**, 239-250 (1959). https://doi.org/10.1080/00401706.1959.10489860

8. Hotelling, H. Multivariate quality control. In *Techniques of Statistical Analysis* (eds Eisenhart, C., Hastay, M. W. & Wallis, W. A.) 111-184 (McGraw-Hill, 1947).

9. Jackson, J. E. & Mudholkar, G. S. Control procedures for residuals associated with principal component analysis. *Technometrics* **21**, 341-349 (1979). https://doi.org/10.1080/00401706.1979.10489779

10. Schölkopf, B. *et al.* Estimating the support of a high-dimensional distribution. *Neural Comput.* **13**, 1443-1471 (2001). https://doi.org/10.1162/089976601750264965

11. Breunig, M. M., Kriegel, H.-P., Ng, R. T. & Sander, J. LOF: identifying density-based local outliers. In *Proc. 2000 ACM SIGMOD Int. Conf. Management of Data* 93-104 (2000). https://doi.org/10.1145/342009.335388

12. Liu, F. T., Ting, K. M. & Zhou, Z.-H. Isolation forest. In *Proc. 8th IEEE Int. Conf. Data Mining* 413-422 (2008). https://doi.org/10.1109/ICDM.2008.17

13. Antonucci, D. *et al.* Enhancing pharmaceutical batch processes monitoring with predictive LSTM-based framework. In *Proc. 22nd ICINCO* 15–24 (2025). https://doi.org/10.5220/0013665500003982

14. Aghaee, M., Krau, S., Tamer, M. & Budman, H. Unsupervised fault detection of pharmaceutical processes using long short-term memory autoencoders. *Ind. Eng. Chem. Res.* **62**, 9773–9786 (2023). https://doi.org/10.1021/acs.iecr.3c00995

15. Pan, S. J. & Yang, Q. A survey on transfer learning. *IEEE Trans. Knowl. Data Eng.* **22**, 1345-1359 (2010). https://doi.org/10.1109/TKDE.2009.191

16. ICH Harmonised Guideline. Impurities in new drug products Q3B(R2). International Council for Harmonisation (2006).
