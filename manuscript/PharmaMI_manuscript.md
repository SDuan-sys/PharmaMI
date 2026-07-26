# Protocol-aware benchmarking of simulation-to-real models for tablet quality prediction

**Author**: Shiwei Duan<sup>1*</sup>

**Affiliation**: <sup>1</sup> School of Medicine, Hangzhou City University (HZCU), Hangzhou 310015, China

**Correspondence**: duansw@hzcu.edu.cn

**ORCID**: 0000-0001-7682-2877

**Article type**: Research Article

---

## Summary

This study benchmarks sensor-network analysis and tablet-quality prediction under validation designs that better approximate deployment. In 1,005 manufacturing batches, mutual information produced a bootstrap-stable network hub, but predictive rankings changed substantially when random splitting was replaced by chronological evaluation. A simulation-pretrained autoencoder performed strongly under its random-cross-validation protocol yet poorly on later batches; because those two estimates used different cohorts and representations, the contrast is descriptive rather than a pure temporal effect. On matched temporal folds, training from scratch outperformed pretraining. The findings support protocol-aware model selection, explicit domain-gap analysis, and cautious use of risk strata for process monitoring rather than batch release.

**Teaser**: Random-split rankings overstated deployment performance; on matched chronological folds, target-domain training outperformed the tested simulation-pretraining strategy, underscoring robust protocol-aware tablet-quality model selection in pharmaceutical manufacturing.

## Abstract

**Purpose:** To determine whether model rankings obtained with random data splitting generalize to chronologically later tablet-manufacturing batches, and to assess the stability of sensor-network findings.

**Methods:** Sensor-relationship and quality-prediction methods were benchmarked using 1,005 batches from the Krka tablet-manufacturing dataset. Mutual-information networks were evaluated by permutation testing and 500 m-out-of-n bootstrap replicates per sampling ratio. Quality models were assessed by random splitting and fivefold expanding-window TimeSeriesSplit. Simulation-pretrained and target-domain-trained autoencoders were compared on common temporal folds, while differences in optimization budgets were retained as an explicit limitation.

**Results:** Sixty-one of 66 sensor pairs survived Bonferroni correction; the 33 highest-ranked edges were retained for topology analysis. tbl_fill was the stable hub at m/n=0.8-0.9 (81.4%-84.4%). The simulation-pretrained model achieved AUC 0.919±0.026 under its random-cross-validation protocol and 0.525±0.060 under a separate chronological protocol; this cross-protocol contrast is not like-for-like. On common chronological folds, the target-domain autoencoder achieved 0.745±0.089 versus 0.525±0.060 for the pretrained model. Domain randomization was method-sensitive (t-test p=0.0498; Wilcoxon p=0.076).

**Conclusion:** Random-split performance did not reliably predict chronological performance. Under the tested design, simulation pretraining did not improve temporal generalization over target-domain training. These models require prospective validation and are not suitable for batch-release decisions.

**Keywords:** pharmaceutical manufacturing; process analytical technology; temporal validation; transfer learning; mutual information; tablet quality

## Introduction

The Krka tablet-manufacturing dataset, published by Žagar and Mihelič (2022) in *Scientific Data* [1], provides a rare basis for benchmarking analytical methods on real production data. It comprises 1,005 batches of a cholesterol-lowering drug collected over approximately 2.5 years, with 12 compression-sensor variables, 55 laboratory quality metrics, and process metadata.

This study addresses three questions. First, how much does predictive performance decline when evaluation shifts from random cross-validation to chronological deployment, and does transfer learning reduce this decline? Second, which methods recover interpretable sensor relationships from noisy manufacturing data? MI offers a non-parametric alternative to linear approaches, but its practical value has not been established on real manufacturing data. Third, what network structure does bootstrap stability analysis reveal that a single-sample MI network obscures? We evaluated sensor-discovery methods (MI, Granger causality, and correlation-based approaches) and quality-prediction methods (classical statistical process control [SPC], gradient boosting, random forests, reconstruction-based autoencoders, and transfer learning) across simulated tablet compression, simulated fermentation, real tablet manufacturing, and semiconductor manufacturing datasets. All analyses were verified against repository CSV files and are reproducible using the open-source PharmaMI codebase.

---

## Methods

### Datasets

The PharmaMI framework generated 25 simulated tablet-compression batches using a physics-based reciprocating tablet press. Its independently specified mechanical parameters—including punch-displacement kinematics, compression profiles, and ejection dynamics—were not derived from the Krka dataset. The simulator reproduced the Krka production line's 12-sensor configuration at 0.1 Hz and generated 500–800 time points per batch.

The IndPenSim V3 simulator [2] provided 100 penicillin-fermentation batches; we analyzed 50 segments containing nine process variables.

The Krka dataset [1] contains 1,005 production batches of a cholesterol-lowering drug collected over 2.5 years. Each batch includes 12 compression-sensor variables—including produced (tablet output count), SREL (specific relative energy loss), tbl_fill (fill depth), and main_comp (main compression force)—together with 55 laboratory quality metrics and process metadata (product code, weekend status, and startup waste). The data are publicly available at DOI:10.1038/s41597-022-01203-x.

For cross-industry validation, the SECOM dataset [3] from the UCI Machine Learning Repository provided 1,567 wafers, 591 sensor features, and pass/fail yield labels.

### Mutual Information Framework

We estimated MI with a k-nearest-neighbor (kNN) estimator [4,5]. For each of the 66 sensor pairs, MI was calculated across 1,005 batches from batch-level mean values using pairwise `mutual_info_regression` in scikit-learn with k=3. Sensitivity analyses at k=5 and k=10 produced top-33 edge sets overlapping the k=3 set by 93.9% and 87.9%, respectively, with edge-wise Pearson correlations of r=0.995 (k=5) and r=0.976 (k=10) with k=3. We ranked edges by MI magnitude using a 2,000-iteration permutation test: observed MI for each pair was compared against its empirical null distribution. The minimum attainable empirical p-value with 2,000 permutations is 0.0005 (1/2001), below the Bonferroni-adjusted threshold (α=0.05/66=7.58×10⁻⁴); significance is therefore attainable, though marginal, because zero versus one exceedance determines the outcome. All 33 top-ranked edges and 61 of 66 total edges survived Bonferroni correction. We retained the 33 highest-ranked edges as a prespecified rank cutoff consistent with the 0.50 target density for all network-topology, betweenness, and hub-centrality analyses. Bootstrap stability was assessed with an m-out-of-n bootstrap: for m/n ∈ {0.5, 0.632, 0.8, 0.9}, m batches were drawn WITH replacement in 500 bootstrap replicates, the top-33 network was rebuilt, and the frequency of each hub and bridge identity was recorded. At m = n the full dataset was evaluated once without replacement as a deterministic reference, not as a bootstrap stability estimate.

### Granger Causality

Within each batch, we tested bivariate Granger causality at the native 0.1-Hz sampling rate (10-s intervals in the released CSV files) and lag 2 using ordinary least squares [6]. We combined batch-level p values across all 1,005 batches with Stouffer's weighted Z method (weighted by batch-level degrees of freedom), thereby preserving within-batch temporal continuity and the equal-interval assumption. F tests assessed whether a source variable improved prediction of a target beyond the target's autoregressive structure; aggregated p<0.05 defined an edge. Augmented Dickey–Fuller tests on 200 representative batches showed that 76.4% of tested sensor series rejected the unit-root null at p<0.05, but produced was stationary in only 5.5% of batches (Supplementary Table S17). Granger results involving this output are therefore difficult to interpret, and the absence of significant edges should not be taken as evidence of absent causal structure. Future work should consider non-stationarity-robust methods such as Toda–Yamamoto. F-statistic distributions are reported in the PharmaMI repository, and an exploratory residualized lagged-MI screen—a rough approximation to transfer entropy [18], not a genuine conditional-TE estimator—provides a supplementary descriptive asymmetry measure on within-batch time-series observations in a 55-batch subset. RMI was calculated separately within each batch and averaged with equal batch weight; 10,000 equal-batch bootstrap resamples quantified uncertainty in the mean net asymmetry (Supplementary Tables S2–S2C, a preliminary sensitivity analysis).

### Transfer-Learning Baseline: AE+Transfer

AE+Transfer [16] comprised three stages. First, an autoencoder (12→8→4→8→12; ReLU except at the output) was pretrained for 40 epochs on simulated tablet-compression data (25 batches × 500 points; 12,500 samples) using mean squared reconstruction error, Adam (learning rate 0.001), and a batch size of 64. Second, the encoder was frozen and a classifier head (4→4→1; sigmoid output) was added. Third, the classifier was trained for 30 epochs on Krka quality labels using Adam (learning rate 0.001) and a batch size of 32. Fivefold stratified cross-validation on a computational budget of 200 batch windows drawn from the initial production segment yielded an AUC of 0.919±0.026 (n=10 independent runs; 95% CI, 0.900–0.937); the chronological TimeSeriesSplit estimate (0.525±0.060, 20 runs) was computed separately on all 1,005 batches represented by 12-dimensional batch means. Unlike reconstruction-based autoencoders, which quantify deviation from normality, AE+Transfer used supervised classification to model the association between sensor features and quality labels.

### Benchmark Methods

We compared AE+Transfer with classical SPC, conventional machine-learning, gradient-boosted-tree, and deep-learning baselines.

SPC methods included untuned 3σ anomaly detection; CUSUM [7] with decision interval h=5 and reference value k=0.5; EWMA [8] with λ=0.2; Hotelling's T² [9] with a 95% control limit; and PCA-SPE [10] with a 95% confidence threshold for the SPE statistic.

Conventional machine-learning methods included one-class SVM [11] with an RBF kernel (ν=0.05), Local Outlier Factor [12] with 20 neighbors and contamination=0.05, and Isolation Forest [13] with contamination=0.05.

Tree-based models comprised XGBoost (200 estimators, maximum depth 5, learning rate 0.1) and random forest (200 estimators, maximum depth 5, random state 42). Both used eight engineered features (fom_mean, startup_waste, tbl_speed_mean, SREL_production_mean, tbl_speed_0_duration, total_waste, weekend, and anomaly_score); XGBoost was evaluated with fivefold stratified cross-validation, a single 70/30 split, and TimeSeriesSplit, and random forest with a single 70/30 split and TimeSeriesSplit. anomaly_score summarised within-batch extreme behaviour: for each batch, the 12 sensor channels were z-standardised within the batch (post-warm-up rows, capped at 500 rows), the row-wise maximum |z| across channels was taken, and the mean of the values above the batch-level 95th percentile was recorded. The random-forest risk model used the same features. XGBoost feature importance was evaluated by 50-repeat permutation importance with AUC scoring.

Reconstruction-based deep-learning baselines were evaluated separately from the classifier-based AE+Transfer model. A multilayer-perceptron autoencoder (12→8→4→8→12; ReLU) was trained only on normal batches (impurity ≤0.15%); batch-level reconstruction MSE served as the anomaly score. We also tested three LSTM autoencoders: a single-layer encoder–decoder (hidden dimension 8, latent dimension 4) based on Antonucci et al. [14]; a three-layer encoder–decoder (hidden dimension 16 per layer, latent dimension 4, dropout 0.1) based on Aghaee et al. [15]; and a physics-informed variant with twofold reconstruction-loss weights for produced, waste, and cyl_main. All LSTM models used Adam (learning rate 0.001), a batch size of 32, and 30 epochs, and were evaluated using a 70/30 split and fivefold cross-validation.

### Quality Label Definition

Quality labels were defined as total impurities >0.15%, an exploratory proxy derived from ICH Q3B(R2) [17]. The Krka publication describes an anonymized cholesterol-lowering product without disclosing dose or impurity composition. We therefore applied the 0.15% threshold as an exploratory ICH-derived proxy rather than a regulatory failure criterion. Applying the threshold yielded 376 positive labels among 1,005 batches (37.4%). Other formulations would require toxicological assessment or regulatory confirmation.

### Hold-Out and Temporal Validation

Risk stratification was assessed in a 30% hold-out set (n=301) excluded from training. Temporal performance of XGBoost, random forest, and AE+Transfer was evaluated with five-split TimeSeriesSplit and expanding training windows. For AE+Transfer, the pretrained encoder remained frozen; the classifier head (4→4→1; sigmoid) was retrained on each expanding fold and evaluated on the immediately subsequent period. This design approximates deployment in which a fixed encoder is paired with a periodically updated classifier. The first fold contained approximately 20% of the production history, and each later fold added the next chronological block to training.

### Implementation

Analyses used Python 3.12 (pinned environment in `requirements.txt`; Python ≥3.11 required) and the open-source PharmaMI toolkit. Fixed seeds supported reproducibility (`random_state=42` for scikit-learn, `torch.manual_seed(42)` for PyTorch, and `np.random.seed(42)` for NumPy). The repository's `requirements.txt` specifies hyperparameters and library versions; Supplementary Table S7 links each method to its original publication.

---

## Results

### Sensor Relationship Discovery: Method Comparison

MI ranking retained the 33 highest-ranked sensor edges in the Krka dataset for topology analysis at the prespecified density of 0.50; 61 of all 66 pairs survived Bonferroni correction (Table 1, Panel A; Figure 1). Across 500 replicates at each bootstrapped ratio, tbl_fill was the most stable hub (highest weighted degree; 81.4%–84.4% stability at m/n = 0.8–0.9) and the most frequent bridge (highest betweenness centrality on inverse-MI distance; 79.2%–84.2%); produced (12.2%) and cyl_pre (7.4%) were secondary bridge candidates. At m = n the full dataset was evaluated once as a deterministic reference (hub tbl_fill, bridge fom), not as a stability estimate. A 200-resample, multi-centrality analysis confirmed tbl_fill as the leading node by betweenness (84.0%), weighted degree (79.0%), and PageRank (78.5%), whereas fom led eigenvector centrality (70.0%; tbl_fill 8.5%) (Supplementary Table S10A). By contrast, bivariate Granger analysis of all 132 directed pairs detected no significant edges at 0.1 Hz and p<0.05. In a descriptive 55-batch sensitivity screen, the produced–waste pair had the largest raw residualized lagged-MI asymmetry (net −0.4595); first differencing attenuated its magnitude by 98.8% to −0.0054, and three of six net signs changed. Equal-batch bootstrap intervals excluded zero for four of six raw nets but for none of the six first-differenced nets; the differenced produced–waste interval was [−0.0131, 0.0023]. Thus, the sign-implied orderings are not interpreted mechanically or predictively (Supplementary Tables S2–S2C). At a common absolute-effect threshold of 0.1, partial correlation identified 34 edges; LASSO identified 28 non-zero edges, and Spearman correlation produced a fully connected 66-edge network with |ρ| ranging from 0.08 to 0.68. The set-based Jaccard overlap with the top-33 MI network was 0.340 for partial correlation and 0.326 for LASSO, showing method dependence. Unlike the uniformly dense Spearman network, the top-33 MI network imposed a prespecified sparse topology for stability analysis.

Bootstrap sensitivity analysis (500 bootstrap replicates for each of the four m<n ratios) showed that hub identity was stable at m/n ≥ 0.8 (tbl_fill, 81.4% at m = 0.8n and 84.4% at m = 0.9n), and that bridge identity reached 79.2% stability at m = 0.8n and 84.2% at m = 0.9n (Supplementary Table S10B). At m = n the full dataset was evaluated once as a deterministic reference (hub tbl_fill, bridge fom)—a sanity check rather than a stability estimate. A 13-level density sweep (33–64 edges; density 0.50–0.97) revealed that bridge identity was density-dependent: at N=33 (density 0.50), the bridge was fom (H_norm=0.43; Gini=0.77) under inverse-MI distance weighting, shifting to produced at N=35–41 and tbl_fill at N≥42 (Supplementary Table S9A). Five genuine bridge switches occurred across N=1–66 (the degenerate single-edge network at N=1 has all-zero betweenness and therefore no bridge); this count was consistent with random edge-weight noise in a 1,000-iteration permutation test (null mean 6.1; 95% CI, 0–13; lower-tail p=0.463; Supplementary Table S20). Virtual knockout did not fragment the network, although removing tbl_fill caused the largest redistribution of betweenness. Louvain analysis identified three modules: speed/force control (tbl_speed, fom, SREL, ejection, stiffness, tbl_fill), core compression (produced, waste, cyl_main, main_comp, pre_comp), and an isolated pre-compression subsystem (cyl_pre).

In the fixed top-33 Krka network, m-out-of-n resampling identified tbl_fill as the modal bridge in 79.2% of replicates at m = 0.8n (84.2% at m = 0.9n; Supplementary Table S10B). Separately, the full-sample density sweep showed a bridge transition from fom at N=33–34 to produced at N=35–41 and tbl_fill at N≥42 (Supplementary Table S9A), and threshold bootstrapping identified tbl_fill as the modal bridge across all tested thresholds N=25–50 (densities 0.379–0.758; Supplementary Table S15), so reproducible bridging was not specific to intermediate densities. Across datasets (Supplementary Table S9B), the compression-simulation network (47/66 edges; density 0.71) stabilized on tbl_fill as bridge from N≥20 (H_norm=0.25–0.61), whereas the fully connected fermentation network (36/36 edges among nine sensors; density 1.00) drifted from Agitator to CO2 with diffuse betweenness (H_norm=0.36–0.64). SECOM bridge topology is not reported here: the legacy values predated the corrected graph implementation, and the SECOM edge list is not redistributed, so they could not be recomputed. Threshold sensitivity analysis further showed that tbl_fill was the modal hub (69.0–92.0%) at every tested threshold N=25–50. Thus, N=33 lies within a broad, stable hub regime rather than representing a finely tuned cutoff.

### Quality Prediction: Method Comparison

Using the 0.15% total-impurities proxy, AE+Transfer achieved an AUC of 0.919 (fivefold cross-validation; σ=0.026; 95% CI, 0.900–0.937; Figure 2). XGBoost with eight engineered features achieved 0.763 (σ=0.032), and random forest achieved 0.737 in a single split. A reconstruction-based MLP autoencoder trained only on normal batches achieved a single-split AUC of 0.929; LSTM-autoencoder variants achieved 0.714–0.731. On 12 raw batch-mean features, logistic regression and linear SVM achieved cross-validated AUCs of 0.730 and 0.724, respectively, whereas XGBoost achieved 0.954 in a single random split (Supplementary Table S19). Because each batch's features were computed independently and no cross-batch preprocessing leakage was identified, the decline from 0.954 to a temporal mean of 0.754 (Figure 5) is consistent with optimistic random-split evaluation under temporal drift. We therefore treat 0.754 as the more deployment-relevant estimate for this dataset, while recognizing that it is not prospective external validation. The 3σ anomaly score was non-discriminative (AUC=0.466). Other SPC and conventional anomaly-detection methods were not benchmarked on the simulation datasets: IndPenSim provides no ground-truth anomaly labels, and these methods produce time-point anomaly signals rather than batch-level quality predictions.

In XGBoost permutation analysis, anomaly_score ranked seventh of eight features (importance=−0.012±0.008; Supplementary Table S6), indicating no marginal value after accounting for the other predictors. Its standalone discrimination was likewise null (AUC 0.507±0.053, fivefold CV). The contrast between this null average contribution and its high drift sensitivity (AUC loss of 0.208 under a 2% systematic shift; Supplementary Table S3) may reflect its influence on rare boundary cases. Because anomaly_score is a heavy-tailed magnitude (mean 4.16; range 0–15.4 across batches), occasional extreme values may anchor tree decisions for high-risk batches and therefore become disproportionately damaging when shifted.

### Industrial Impact: Hold-Out Validated Risk Stratification

In the 30% random-forest hold-out set (n=301; Figure 3), 37 batches (12.3%) were classified as low risk, with an 8.1% failure rate—too high to support automated release without laboratory testing. Conversely, 7 batches (2.3%) were classified as medium-high risk, of which 100% failed the impurity criterion.

### Statistical Verification and Temporal Stability

Across five stratified folds, AE+Transfer AUC ranged from 0.871 to 0.986 (Figure 4); fold-level stability was high (CV=2.8% across 10 independent runs).

Chronological evaluation exposed substantial instability (Figure 5). XGBoost fell from 0.763±0.032 in random cross-validation to a temporal mean of 0.692 (Δ=−0.071), and random forest fell from 0.737 in a single split to 0.692 (Δ=−0.045). An autoencoder trained from scratch achieved 0.745±0.089, similar to raw-feature XGBoost (0.754±0.092). With its encoder frozen and classifier retrained on each expanding fold, AE+Transfer achieved 0.525 (Δ=−0.394; Supplementary Table S19). Thus, representations that performed well under random cross-validation did not generalize to chronologically unseen batches.

A 200-iteration label-permutation test confirmed that the classifier exceeded chance (fivefold XGBoost AUC=0.755; maximum permuted AUC=0.587; empirical p=0.005). However, this estimate exceeded both the hold-out AUC (0.736) and temporal mean (0.692), further demonstrating the gap between random cross-validation and deployment-like evaluation.

As a target-domain comparator, we trained the same MLP classifier (12→8→4→4→1; ReLU) and full autoencoder-plus-classifier architecture directly on Krka data using identical temporal folds. The from-scratch MLP achieved 0.710±0.155, and the from-scratch autoencoder achieved 0.745±0.089 (Supplementary Table S16), both above pretrained AE+Transfer (0.525). This comparison does not causally isolate pretraining because the optimization budgets differed: AE+Transfer used 40 simulation-pretraining epochs plus 30 Krka fine-tuning epochs, whereas the from-scratch model used 70 Krka epochs. The observed 0.220 advantage therefore shows that the tested pretraining strategy did not improve performance under the evaluated training allocation; it does not establish that simulation exposure itself was harmful.

### Sensor Optimization

Greedy MI selection identified stiffness, ejection, and tbl_speed as the three most informative sensors. Cross-prediction suggested substantial redundancy for tbl_speed (R²=0.999) and fom (R²=0.998), whereas main_comp contributed information not recovered from other sensors (R²=−3.934; Supplementary Table S1). The extreme value for pre_comp (R²=−34.167) likely reflects numerical instability rather than unique information. In sensor-aging simulations, anomaly_score was highly sensitive to calibration drift (AUC loss of 0.208 at 2% systematic drift), whereas startup_waste, tbl_speed_0_duration, and weekend were unaffected (Supplementary Table S3).

On SECOM, 3σ anomaly-based yield prediction achieved an AUC of 0.585, similar to the weak Krka baseline of 0.466 (Supplementary Table S4). Across both domains, process anomalies alone were insufficient for quality prediction.

---

## Discussion

### Sensor Relationship Discovery on Manufacturing Data

Sixty-one of 66 MI relationships survived Bonferroni correction; the 33 highest-ranked pairs were retained separately for topology analysis at the prespecified density of 0.50. Bivariate Granger causality detected no edges at the native sampling rate. The widespread MI significance reflects consistent batch-mean associations, not proof of mechanical coupling.

Bootstrap analysis revealed structure that dense Spearman correlation obscured. tbl_fill ranked first by betweenness in 84.0% of resamples, by weighted degree in 79.0%, and by PageRank in 78.5%, whereas fom led eigenvector centrality (70.0% vs. 8.5%) (Supplementary Table S10; Figure 6), showing that its hub status was consistent across path- and degree-based definitions but was not universal across all centrality measures. tbl_fill was the modal bridge at every bootstrapped (m<n) ratio, with stability rising from 60.0% at m = 0.5n to 84.2% at m = 0.9n; hub stability reached 81.4% at m = 0.8n and 84.4% at m = 0.9n. At m = n the full dataset was evaluated once as a deterministic reference (hub tbl_fill, bridge fom), underscoring that stability claims require m < n resampling.

The tbl_fill result is mechanically plausible. In reciprocating tablet presses, fill depth controls powder volume, which contributes to tablet weight and compact density [19]. Greater fill depth can require greater compression force to achieve a fixed thickness. This qualitative process sequence makes the observed centrality of tbl_fill consistent with press mechanics. However, the MI network is undirected and based on batch means; it does not establish that tbl_fill is causally upstream of produced, main_comp, or ejection.

Network density primarily affected bridge, not hub, identity. Across 13 density levels, bridge identity was density-dependent, shifting from fom at N=33–34 through produced to tbl_fill at N≥42 as the network densified under inverse-MI distance weighting (Supplementary Table S9; Figure 7). Five genuine bridge switches occurred across N=1–66, a count consistent with random edge-weight noise (lower-tail p=0.463; Supplementary Table S20). The compression simulation likewise converged (to tbl_fill from N≥20), whereas the fully connected fermentation network drifted between Agitator and CO2. In Krka, tbl_fill was the modal hub (69.0–92.0%) and the modal bridge (67.5–92.5%) at every threshold from N=25 to N=50 (Supplementary Table S15). The chosen N=33 threshold therefore lies within a robust hub regime, although bridge identity remains density-dependent.

### Quality Prediction: Benchmarking and Failure Analysis

Under random cross-validation, AE+Transfer outperformed eight-feature XGBoost (AUC 0.919 vs. 0.763), but the models used different inputs and the AE+Transfer random-CV estimate came from 200 batch windows of the initial production segment. Under chronological evaluation, AE+Transfer achieved 0.525 on full-campaign 12-dimensional batch means, versus 0.754 for XGBoost on the same batch-mean folds and 0.745 for the from-scratch autoencoder (Figure 5; Supplementary Tables S16 and S19). The 0.919→0.525 contrast for AE+Transfer therefore combines validation-protocol, cohort, and input-representation differences and should not be read as a pure temporal effect; the like-for-like temporal comparison is the 0.52–0.75 range across architectures evaluated on identical batch-mean folds, which suggests that temporal instability, rather than model complexity, limits deployment performance. The from-scratch autoencoder exceeded AE+Transfer by 0.220, indicating that simulation pretraining was associated with poorer temporal performance in this task. Likewise, the lower AUCs of reconstruction-based LSTM autoencoders (0.714–0.731) reflect their objective—detecting deviation from normality—rather than a direct test of supervised quality modeling.

The normality–quality gap also appeared in SECOM, where 3σ anomaly detection achieved an AUC of 0.585 for wafer yield, compared with 0.466 in Krka (Supplementary Table S4). These two datasets suggest that anomaly detection is inadequate when process normality is only weakly associated with product quality. Supervised prediction is preferable when reliable quality labels exist, although broader validation is needed.

The MLP autoencoder's single-split AUC of 0.929 requires caution. Because it was trained only on batches below the 0.15% proxy threshold, it learned deviation from the normal sensor distribution rather than impurity failure itself. Its result suggests that below- and above-threshold batches occupy different regions of the 12-dimensional feature space, perhaps because disturbances associated with impurity excursions also alter fill-depth or force profiles. However, reconstruction error is not necessarily a causal or specific quality surrogate: mechanical drift and sensor noise can also increase it. Moreover, temporal stability under batch-mean features was poor (AUC=0.519±0.136; Table S21), and the single random split likely inflates performance. This model is better interpreted as a process-monitoring tool than as a validated quality predictor.

### Domain Gap Characterization

MMD confirmed a simulation-to-Krka domain gap (linear MMD=1.72±0.36; RBF MMD at σ=1.0, 0.31±0.02; Supplementary Table S12; Figure 8). Speed-related sensors were most mismatched (tbl_speed, Cohen's d=0.96; fom, d=0.91; cyl_main, d=0.52), whereas stiffness (d=0.018) and ejection (d=0.055) were well matched. Across 12 sensors, 79.7% of Krka batches fell within the simulated feature ranges, and the mean Bhattacharyya coefficient was 0.93 (Supplementary Table S18). These descriptive discrepancies motivate the testable hypothesis that the encoder learned speed-related representations that transferred poorly, but the present analyses do not identify a causal failure mechanism.

### Temporal Instability and Deployment Considerations

The AE+Transfer cross-protocol contrast was −0.394, but this quantity is not commensurate with the matched random-to-temporal differences for XGBoost (−0.071) and random forest (−0.045) because the AE estimates also differ in cohort and representation. On common temporal folds, training the same autoencoder directly on Krka yielded 0.745, 0.220 above the pretrained model (Supplementary Table S16). Raw sensor means also performed well (XGBoost AUC=0.754), exceeding engineered-feature XGBoost (0.692; Supplementary Table S19). The from-scratch autoencoder outperformed AE+Transfer in four of five temporal folds (fold-level AUCs for from-scratch AE: 0.635–0.826; for a representative AE+Transfer run: 0.550–0.861). The 20-run aggregate mean for AE+Transfer was 0.525±0.060; the from-scratch autoencoder, evaluated in one fivefold run, achieved 0.745±0.089. Periodic supervised retraining should therefore be evaluated prospectively rather than assumed effective. Although both strategies used 70 total epochs, AE+Transfer allocated 40 to simulation pretraining and 30 to Krka fine-tuning, whereas the from-scratch model used all 70 on Krka. Consequently, the comparison supports the practical conclusion that the tested transfer pipeline did not compensate for reduced target-domain training, but it does not separate representation mismatch from optimization-budget effects.

Unfreezing the encoder for 10 additional epochs per temporal split did not resolve this problem: Fold 1 changed little (0.794→0.799), whereas Fold 2 fell from 0.567 to 0.320. Domain randomization during compression pretraining—Gaussian noise (0–15% σ), systematic bias (±10% σ), and temporal stretching (0.8–1.2×)—showed a fragile, inconclusive effect on temporal performance across 20 independent runs (mean AUC=0.557; Δ=+0.032 vs. standard pretraining; t-test p=0.0498, Wilcoxon p=0.076; 95% CI for the mean, 0.00004–0.06484; Supplementary Table S8). Neither limited encoder adaptation nor the tested randomization scheme improved transfer.

Ablation of Gaussian noise (15% and 30% σ), systematic bias (10% and 20% σ), temporal stretching, and their combinations showed that every randomization condition produced mixed results (Supplementary Table S11). The largest observed delta was +0.200 for one DR seed, while the most negative was −0.075. Combining 30% noise with temporal stretching but no bias produced the largest observed unpaired ablation estimate (mean AUC=0.623 vs. 0.525; Δ=+0.098), with substantial uncertainty. Because the ablation conditions and baseline were not run under a paired design, formal paired t-tests are not appropriate. The directional pattern (noise+stretch performing best) is suggestive but requires validation with a paired experimental design. The 20-run aggregate (Δ=+0.032±0.069) is statistically fragile (t-test p=0.0498, Wilcoxon p=0.076), indicating that domain randomization's effect is inconclusive under the tested conditions.

Changing the pretraining source to IndPenSim V3 fermentation data yielded a temporal AUC of 0.632, above compression pretraining (0.525). Randomized fermentation pretraining fell further to 0.552, an absolute gain of 0.027 versus 0.032 for compression randomization (Supplementary Table S13). The stronger observed performance of fermentation pretraining (0.632 vs. 0.525) was unexpected and suggests that the encoder may have learned a generic compression of sensor data rather than transferable, process-specific structure. One practical advantage remains: because AE+Transfer uses raw sensors, it does not depend on the drift-sensitive anomaly_score feature used by the tree models (Supplementary Table S3). Nevertheless, the overall pattern is clear: no pretraining strategy tested here improved temporal generalization beyond training from scratch on the target domain.

## Limitations

This study has ten main limitations. First, Granger analysis at 0.1 Hz was compromised by non-stationarity: produced was ADF-stationary in only 5.5% of batches, and robust alternatives such as Toda–Yamamoto were not tested. Even among largely stationary sensor pairs, the sampling rate may be too low to resolve rapid press dynamics, or bivariate tests may be underpowered against strong autoregression. Second, the MI network used batch-level summaries rather than raw time series and therefore cannot capture within-cycle or sub-second interactions; time-delayed MI or transfer entropy on higher-frequency data may be more informative. Relatedly, the exploratory residualized lagged-MI screen (Table S2) used a 55-batch subset with batch-dependent downsampling strides (lag 1 spanning roughly 10–330 s), linear residualization rather than a genuine conditional-MI estimator, and strongly trending series; first differencing reduced the produced–waste net magnitude by 98.8% (−0.4595 to −0.0054) and changed the net sign for three of six pairs. Equal-batch bootstrap intervals excluded zero for four raw nets but for no first-differenced net; these are therefore trend-sensitive descriptive asymmetries rather than directional reversals and do not support a mechanical or predictive direction claim. Third, labels were based solely on ICH Q3B(R2) total impurities, and the absence of USP dissolution failures precluded validation for dissolution outcomes. Fourth, the dimensional mismatch between SECOM (591 sensors) and Krka (12 sensors) limits direct cross-industry AUC comparisons. Fifth, the large gap between random-split and temporal XGBoost performance (0.954 vs. 0.754) makes single-split estimates unreliable for model selection. Sixth, scikit-learn's `mutual_info_regression` is designed for feature–target estimation rather than symmetric pairwise MI. Although the dominant edge was identical and top-33 edge sets overlapped by 94% (k=5) and 88% (k=10) relative to k=3, a dedicated pairwise estimator may yield more accurate absolute values. Seventh, pretrained and from-scratch autoencoders followed different optimization trajectories; the pretrained encoder may have remained in a loss basin that 30 fine-tuning epochs could not escape. Eighth, the domain-randomization aggregate comparison (baseline vs. full DR) used 20 independent runs, but the S11/S14 ablation conditions are single-run fivefold estimates compared against that 20-run aggregate baseline. The aggregate delta showed fragile significance (t-test p=0.0498, Wilcoxon p=0.076; 95% CI for the mean, 0.00004–0.06484). The result is method-sensitive and should be described as inconclusive rather than definitively null. Ninth, the headline AE+Transfer contrast (0.919 random CV vs. 0.525 temporal) is not strictly like-for-like: the random-CV estimate was computed on 200 batch windows from the initial production segment, whereas the temporal estimate used all 1,005 batches represented by 12-dimensional batch means. The −0.394 difference therefore combines changes in validation protocol, cohort, and input representation; the like-for-like temporal comparison among methods evaluated on identical batch-mean folds is the 0.52–0.75 range reported in the Discussion. Tenth, the pretrained and from-scratch autoencoders did not receive equal target-domain training: 40 of the pretrained model's 70 epochs were allocated to simulation, whereas all 70 epochs of the comparator were allocated to Krka. The comparison therefore evaluates complete training strategies under their stated budgets, not the isolated causal effect of pretraining.

## Industrial Significance

The observed hold-out risk strata are intended for resource prioritization, not batch release. Even the low-risk tier (12.3% of batches) had an 8.1% failure rate, and the low-medium tier had a 41.4% rate; neither supports reduced laboratory testing. With a false-negative:false-positive cost ratio of 10, the optimal validation threshold was 0.109, yielding 0.0% false negatives but 84.9% false positives (Supplementary Table S5). Tier-specific pass proportions (1 − failure rate) are descriptive, not negative predictive values, because the tiers were defined by a single hold-out split rather than a validated classification rule. Such conservative screening may support R&D triage or process-validation monitoring, but not commercial release. The observed pass proportions (1 − failure rate) range from 0.0% to 91.9% and remain below the typically required >99%, and the dataset cannot support dissolution-related conclusions because it contains no USP dissolution failures.

---

## Data Availability

The Krka tablet-manufacturing dataset is available from Figshare (https://doi.org/10.6084/m9.figshare.c.5645578.v1) [1]. IndPenSim is available from its repository [2], and SECOM is available from the UCI Machine Learning Repository [3]. The PharmaMI repository contains the tablet-compression simulator developed for this study and all supporting CSV files.

## Author Contributions

S.D. conceived the study, performed all analyses, wrote the manuscript, and prepared all figures and tables.

## Competing Interests

The author declares no competing interests.

## Acknowledgements

The author thanks the Krka d.d. team for making the tablet-manufacturing dataset publicly available.

## Funding

This work was supported by the Zhejiang Provincial Natural Science Foundation (LQ24H160001).

## Code Availability

The analysis scripts, environment specification, validation utility, and reproduction instructions are included with this submission and are available at https://github.com/duansw/PharmaMI. The package distinguishes analyses that can be rerun from the included Krka data from cross-dataset analyses that require separately obtained IndPenSim or SECOM inputs.

---

## References

1. Žagar, J. & Mihelič, J. Big data collection in pharmaceutical manufacturing and its use for product quality predictions. *Sci. Data* **9**, 99 (2022). https://doi.org/10.1038/s41597-022-01203-x

2. Goldrick, S., Duran-Villalobos, C. A., Jankauskas, K., Lovett, D., Farid, S. S. & Lennox, B. Modern day monitoring and control challenges outlined on an industrial-scale benchmark fermentation process. *Comput. Chem. Eng.* **130**, 106471 (2019). https://doi.org/10.1016/j.compchemeng.2019.05.037

3. McCann, M. & Johnston, A. SECOM dataset. *UCI Machine Learning Repository* (2008). https://doi.org/10.24432/C54305

4. Kraskov, A., Stögbauer, H. & Grassberger, P. Estimating mutual information. *Phys. Rev. E* **69**, 066138 (2004). https://doi.org/10.1103/PhysRevE.69.066138

5. Cover, T. M. & Thomas, J. A. *Elements of Information Theory* 2nd edn (Wiley-Interscience, 2006).

6. Granger, C. W. J. Investigating causal relations by econometric models and cross-spectral methods. *Econometrica* **37**, 424-438 (1969). https://doi.org/10.2307/1912791

7. Page, E. S. Continuous inspection schemes. *Biometrika* **41**, 100-115 (1954). https://doi.org/10.1093/biomet/41.1-2.100

8. Roberts, S. W. Control chart tests based on geometric moving averages. *Technometrics* **1**, 239-250 (1959). https://doi.org/10.1080/00401706.1959.10489860

9. Hotelling, H. Multivariate quality control. In *Techniques of Statistical Analysis* (eds Eisenhart, C., Hastay, M. W. & Wallis, W. A.) 111-184 (McGraw-Hill, 1947).

10. Jackson, J. E. & Mudholkar, G. S. Control procedures for residuals associated with principal component analysis. *Technometrics* **21**, 341-349 (1979). https://doi.org/10.1080/00401706.1979.10489779

11. Schölkopf, B., Platt, J. C., Shawe-Taylor, J., Smola, A. J. & Williamson, R. C. Estimating the support of a high-dimensional distribution. *Neural Comput.* **13**, 1443-1471 (2001). https://doi.org/10.1162/089976601750264965

12. Breunig, M. M., Kriegel, H.-P., Ng, R. T. & Sander, J. LOF: identifying density-based local outliers. In *Proc. 2000 ACM SIGMOD Int. Conf. Management of Data* 93-104 (2000). https://doi.org/10.1145/342009.335388

13. Liu, F. T., Ting, K. M. & Zhou, Z.-H. Isolation forest. In *Proc. 8th IEEE Int. Conf. Data Mining (ICDM)* 413-422 (2008). https://doi.org/10.1109/ICDM.2008.17

14. Antonucci, D., Bonanni, D., Palumberi, D., Consolini, L. & Ferrari, G. Enhancing pharmaceutical batch processes monitoring with predictive LSTM-based framework. In *Proc. 22nd Int. Conf. Informatics in Control, Automation and Robotics (ICINCO)* 15–24 (2025). https://doi.org/10.5220/0013665500003982

15. Aghaee, M., Krau, S., Tamer, M. & Budman, H. Unsupervised fault detection of pharmaceutical processes using long short-term memory autoencoders. *Ind. Eng. Chem. Res.* **62**, 9773–9786 (2023). https://doi.org/10.1021/acs.iecr.3c00995

16. Pan, S. J. & Yang, Q. A survey on transfer learning. *IEEE Trans. Knowl. Data Eng.* **22**, 1345-1359 (2010). https://doi.org/10.1109/TKDE.2009.191

17. ICH Harmonised Guideline. Impurities in new drug products Q3B(R2). International Council for Harmonisation (2006).

18. Schreiber, T. Measuring information transfer. *Phys. Rev. Lett.* **85**, 461-464 (2000). https://doi.org/10.1103/PhysRevLett.85.461

19. Su, Q., Bommireddy, Y., Gonzalez, M., Reklaitis, G. V. & Nagy, Z. K. Variation and risk analysis in tablet press control for continuous manufacturing of solid dosage via direct compaction. In *Computer Aided Chemical Engineering* **44**, 679-684 (2018). https://doi.org/10.1016/B978-0-444-64241-7.50108-7

---

## Tables

**Table 1. Sensor network discovery: method comparison and cross-dataset topology.**

*Panel A: Method comparison using Krka manufacturing data*

| Method | Edges | Criterion |
|------|:---:|:---:|
| Spearman correlation | 66 | All pairs (dense network without clear sparsity pattern) |
| Mutual information | 61 significant; top 33 retained | Bonferroni p<7.58×10⁻⁴; topology fixed at density 0.50 |
| LASSO | 28 | Non-zero coefficient |
| Partial correlation | 34 | Absolute partial r > 0.1 |
| Granger causality | 0 | p<0.05 at the native 0.1 Hz |

*Panel B: MI network topology across datasets (undirected edge counts)*

| Dataset | Edges | Density | Hub Sensor | Hub MI |
|------|:---:|:---:|------|:---:|
| Tablet Compression (sim) | 47 | 0.712 | tbl_fill | 0.990 |
| IndPenSim Fermentation (sim) | 36 | 1.000 | Biomass | 0.343 |
| Krka Real Manufacturing | 33 | 0.500 | tbl_fill† | 0.985 |

*The fermentation network is fully connected among its nine reported sensors; the compression-simulation network is sparser (47/66 edges) despite the mechanical coupling intrinsic to reciprocating presses. In Krka, 61 of 66 MI edges survived Bonferroni correction (α=0.05/66); the 33 top-ranked edges were retained for network analysis as a prespecified rank cutoff consistent with the target density (0.50). Density equals the observed edge count divided by the maximum number of undirected edges (66 for 12 nodes; 36 for nine nodes). Hub MI is the largest MI among edges incident on the hub. In Krka, the bootstrap-stable hub tbl_fill (81.4%–84.4% stability at m/n = 0.8–0.9) has a modest maximum edge MI (tbl_fill–produced, 0.985) relative to the largest single-sample edge (tbl_speed–fom, 2.536), showing that hub status depends on weighted degree rather than a single edge. †tbl_fill was the bootstrap-stable Krka hub (81.4%–84.4% at m/n = 0.8–0.9); at m = n the full dataset was evaluated once as a deterministic reference, giving hub tbl_fill and bridge fom. Full results are in Supplementary Table S10.

*Supplementary Table S10B provides the full bootstrap sensitivity data.*

---

## Figure Legends

**Figure 1. Sensor-relationship discovery and hub centrality in the Krka dataset.** (a) MI network containing the 33 highest-ranked undirected edges; the 10 compression-sensor nodes spanned by these edges are scaled by weighted degree. (b) Spearman-correlation heatmap showing 66 edges and full connectivity. (c) Maximum incident MI by sensor. Bootstrap analysis identifies tbl_fill as the stable hub (81.4%–84.4% at m/n = 0.8–0.9; at m = n the outcome is deterministic—hub tbl_fill, bridge fom; Supplementary Table S10B).

**Figure 2. Quality-prediction performance using the exploratory total-impurities proxy label (secondary comparison; not like-for-like).** AUCs: AE+Transfer using 12 raw features, 0.919±0.026 (fivefold cross-validation; n=10 independent runs); XGBoost using eight features, 0.763±0.032; random forest, 0.737 (single split); reconstruction-based MLP autoencoder, 0.929 (70/30 split; normal-batch training only); LSTM-autoencoder variants, 0.714–0.731; and 3σ anomaly baseline, 0.466. The dashed line denotes chance (AUC=0.5). **Caution:** These methods differ in input dimensionality, training objective (supervised vs. reconstruction), and validation protocol (CV vs. single split). They are presented as descriptive results, not a ranked comparison. Fold-level results are reported in Supplementary Tables S8, S16, and S19.

**Figure 3. Hold-out risk stratification (n=301).** Random-forest probability tiers and impurity-failure rates: low (n=37; 12.3% of batches; 8.1% failure), low-medium (n=181; 60.1%; 41.4%), medium (n=76; 25.2%; 69.7%), and medium-high (n=7; 2.3%; 100.0%). Supplementary Table S5 reports the economic-threshold analysis.

**Figure 4. AE+Transfer architecture and fivefold cross-validation.** (a) Architecture: 12-dimensional input → eight-dimensional encoder → four-dimensional latent layer → eight-dimensional decoder → 12-dimensional output. A sigmoid classifier head is attached to the latent layer. (b) Fold-level AUCs for AE+Transfer (0.919±0.026) and XGBoost (0.763±0.032). The dashed line denotes chance (AUC=0.5).

**Figure 5. Principal Result — Temporal generalization: random cross-validation versus chronological deployment.** (a) Methods ranked by random-split fivefold AUC. (b) Methods reranked by TimeSeriesSplit AUC. Temporal means: XGBoost on 12 raw features, 0.754±0.092; autoencoder trained from scratch, 0.745±0.089; XGBoost on eight features, 0.692±0.098; random forest, 0.692±0.045; and AE+Transfer with a frozen encoder and retrained classifier, 0.525±0.060. Solid bars denote temporal-only results; patterned bars denote methods evaluated under both protocols. **This is the principal model-performance comparison.** All temporal results use fivefold TimeSeriesSplit on batch-level features (12 raw batch means, or the eight engineered features for XGBoost/RF). The AE+Transfer cross-panel contrast (0.919→0.525) additionally spans a cohort and representation change (200 initial-campaign windows vs. full-campaign batch means) and is therefore indicative rather than strictly like-for-like. See Results for the raw-feature XGBoost caveat and Supplementary Tables S8, S16, and S19 for fold-level values.

**Figure 6. Bootstrap stability of hub and bridge identity.** Stability of tbl_fill as hub (blue) and bridge (red) across resample ratios m/n = 0.5–1.0 (500 m-out-of-n bootstrap replicates for m<n, plus a deterministic full-data reference at m = n); the dotted line marks 70% stability. At m = n the single full-data evaluation is deterministic (hub tbl_fill; bridge fom) with no variability (Supplementary Table S10B).

**Figure 7. Density-dependent bridge contestability.** Normalized betweenness entropy (H_norm; blue, left axis) and Gini coefficient (red, right axis) across 13 edge-count thresholds (density 0.50–0.97); the dashed line marks the structural transition at density 0.65. Bridge identity shifts with density: fom at N=33–34, produced at N=35–41, and tbl_fill at N≥42 (Supplementary Table S9A).

**Figure 8. Simulation-to-real domain gap by sensor (Cohen's d).** Speed-related sensors (red) range from 0.52 to 0.96; mechanical sensors (blue), from 0.02 to 0.41. Reference lines mark medium (d=0.5) and large (d=0.8) effects (Supplementary Table S12B).

---

## Supplementary Information

Supplementary Tables S1–S21 are provided in the accompanying Supplementary Information file.
