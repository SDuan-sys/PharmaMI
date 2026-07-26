# Reproduction guide

1. Create a Python 3.11+ environment and install `pip install -r code/requirements.txt`
   (exact pinned versions used for the submitted results are listed there; the pins —
   NumPy 2.4 and pandas 3.0 — require Python ≥3.11, and the submitted results were
   produced and validated on CPython 3.12).
2. Run `python code/verify_reproducibility.py --repository` to validate the submitted
   artifacts and reported values (omit `--repository` inside a cloned repository layout).
   All checks should PASS. The validator confirms artifact presence and re-checks the
   pinned headline values against the shipped JSON/CSV files; it does NOT recompute
   the AE+Transfer / domain-randomization / LSTM-AE / MLP-AE artifacts, which depend
   on the external simulation corpus (see step 5).
3. In-package reruns (Krka data shipped under `data/krka/`):
   - `python code/quality_xgboost.py` — 8-feature XGBoost/RF benchmark
     (features derived directly from `Process.zip` + `Laboratory.csv`).
   - `python code/exp_xgboost_raw.py` — 12 raw batch-mean features, single split +
     TimeSeriesSplit.
   - `python code/exp_ae_scratch.py` — autoencoder trained from scratch,
     5-fold TimeSeriesSplit with per-fold normalization.
   - `python code/sensor_permutation.py` — label-permutation test (200 permutations).
   - `python code/quality_spc.py` — univariate 3-sigma SPC baseline.
   - `python code/sensor_correlation.py` — MI vs partial correlation vs LASSO control
     experiment with true set-based Jaccard overlaps.
   - `python code/exp_network.py` — density sweep, bootstrap sensitivity, multi-centrality
     robustness, and cross-dataset bridge entropy (writes `results/network_analysis.json`;
     cross-dataset graphs are built on each dataset's own node set).
   - `python code/exp_threshold_bootstrap.py` — bridge/hub stability across top-N
     thresholds (writes `results/threshold_bootstrap.json`).
   - `python code/exp_statistics.py` — ADF stationarity, k-sensitivity, and the
     bridge-switch permutation test (writes `results/statistics.json`).
   - `python code/plotting.py` — regenerates the manuscript figures from the shipped
     JSON/CSV results.
   - `python code/regenerate_figure2.py` — reproduces Figure 2 directly from the
     included JSON and CSV files.
4. AE+Transfer artifact provenance (read carefully): the submitted
   `results/ae_transfer_multi_v2.json` artifacts are the output of the ORIGINAL
   external run with the non-redistributed simulation corpus. The random-CV estimate
   (0.919±0.026) used a computational budget of 200 batch windows drawn from the
   INITIAL production segment; the temporal estimate (0.525±0.060) used all 1,005
   batches represented by 12-dimensional batch means under TimeSeriesSplit. The two
   estimates therefore differ in validation protocol, cohort, and input
   representation (see manuscript Limitations). The packaged scripts
   `quality_ae_crossval.py`, `exp_ae_transfer_multi_v2.py`,
   `exp_domain_rand_multi.py`, `quality_lstm.py`, and `quality_mlp_ae_recon.py`
   reproduce the full pipeline once the simulation data are provided (step 5); they
   now sample the real-data window budget evenly spaced across the entire campaign
   for improved coverage, so they do NOT reproduce the submitted artifacts
   bit-for-bit. These scripts raise an explicit error if the simulation inputs are
   absent. The reported values are pinned in `results/authoritative_results.json`
   and validated by `verify_reproducibility.py`. See also the Supplementary
   provenance note (Table S21 footnote).
5. External inputs required for the full pipeline:
   - Tablet-compression simulation (developed for this study; distributed via the
     PharmaMI repository): place the 25 batch CSVs (named `1.csv` … `25.csv`) under
     `data/simulation/`. Required by all AE pretraining / domain-randomization /
     transfer scripts and by `cross_topology.py` for a full compression-side rerun.
   - IndPenSim V3 fermentation data (100 batches; 50 segments analyzed) under
     `data/fermentation/` and the SECOM dataset (UCI ML Repository) under
     `data/secom/` for the remaining cross-dataset stages; then run
     `python code/main.py` (the default pipeline: authoritative-value rerun
     stages, including the corrected network/statistics experiments and figure
     regeneration).
   The cross-dataset edge CSVs shipped in `analysis_output/` are the authoritative
   artifacts backing FigS1 and `D_P2D_cross_dataset_results.csv`.

5b. Non-bitwise legacy stages (AE / transfer / domain-randomization family): the
   scripts listed in step 4 — plus `quality_ae_transfer.py`,
   `exp_domain_randomization.py`, `exp_dr_statistics.py`, `exp_domain_gap.py`,
   `exp_mlp_baseline.py`, and `exp_fermentation_transfer.py` — are EXCLUDED from
   the default `main.py` pipeline because their revised evenly-spaced sampling
   intentionally does not reproduce the pinned submission artifacts, and running
   them overwrites files under `results/` and `analysis_output/` that the
   validator and the manuscript numbers depend on. To rerun them (with the
   external inputs from step 5 in place), either run the individual scripts,
   e.g. `python code/exp_ae_transfer_multi_v2.py`, or run
   `python code/main.py --overwrite-authoritative`, which appends all legacy
   stages after the default pipeline. After such a rerun, restore the pinned
   artifacts from the submission archive before rerunning
   `verify_reproducibility.py`.

The package includes the Krka data needed for the principal real-manufacturing
analyses. Cross-dataset raw inputs are not redistributed, so the validation utility
deliberately distinguishes artifact verification from complete recomputation.
