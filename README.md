# PharmaMI

**Protocol-aware benchmarking of simulation-to-real models for tablet quality prediction**

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## Overview

Pharmaceutical manufacturing generates high-dimensional sensor data, yet few studies benchmark how predictive models generalize from random-split validation to chronological deployment. This repository contains the analysis code, data, and results for a study evaluating sensor-relationship discovery and quality-prediction methods on 1,005 tablet-manufacturing batches from the Krka dataset.

**Principal finding**: An autoencoder with simulation pretraining (AE+Transfer) achieved the highest random-cross-validation AUC (0.919±0.026; 200 batch windows from the initial production segment), but reached only 0.525±0.060 under chronological TimeSeriesSplit on the full campaign represented by batch means (Δ=−0.394; the two estimates differ in protocol, cohort, and input representation and are indicative rather than strictly like-for-like). Training from scratch on Krka data achieved 0.745±0.089 temporally, exceeding the pretrained model by 0.220.

## Repository Structure

```
.
├── code/                    # 38 Python analysis scripts
│   ├── main.py              # Pipeline entry point
│   ├── plotting.py          # Figure regeneration
│   ├── regenerate_figure2.py # Authoritative Fig2 from JSON
│   ├── verify_reproducibility.py  # Validation checker
│   ├── requirements.txt     # Pinned dependencies
│   └── ...                  # Method-specific scripts
├── data/
│   └── krka/
│       ├── Laboratory.csv   # 1,005 batch quality labels
│       └── Process.zip      # 12-sensor time series
├── figures/                 # 10 PNG figures (300 DPI)
├── results/                 # 10 JSON files (authoritative results)
├── tables/                  # 31 CSV tables
├── analysis_output/         # 12 CSVs + validation report
├── manuscript/
│   ├── PharmaMI_manuscript.md
│   └── PharmaMI_manuscript.docx
├── supplementary/
│   ├── supplementary.md
│   └── supplementary.docx
├── README.md
├── LICENSE
└── code/REPRODUCTION_GUIDE.md
```

## Quick Start

### Prerequisites

```bash
pip install -r code/requirements.txt
```

### Verify Package Integrity

```bash
python code/verify_reproducibility.py            # full package
python code/verify_reproducibility.py --repository  # repository layout
```

The validator confirms the presence of all artifacts and re-checks the pinned
headline values against the shipped JSON/CSV results. It does not recompute the
AE+Transfer / domain-randomization artifacts, which depend on the external
simulation corpus (see `code/REPRODUCTION_GUIDE.md`).

### Regenerate Figures

```bash
# Regenerate Figure 2 from authoritative JSON
python code/regenerate_figure2.py

# Regenerate all figures
python code/plotting.py
```

### Run Full Pipeline

```bash
python code/main.py --dry-run  # Inspect stages
python code/main.py            # Default pipeline: authoritative-value rerun stages
                               # (requires the full Krka data plus the external
                               #  compression, fermentation, and SECOM inputs;
                               #  see REPRODUCTION_GUIDE.md, step 5)
python code/main.py --overwrite-authoritative  # also rerun the non-bitwise
                               # legacy AE/DR stages (overwrites pinned artifacts)
```

## Key Results

| Method | Random CV AUC | Temporal AUC | Δ |
|--------|--------------|--------------|---|
| AE+Transfer (this study)¹ | 0.919±0.026 | 0.525±0.060 | −0.394 |
| AE from scratch | — | 0.745±0.089 | — |
| XGBoost (8 features) | 0.763±0.032 | 0.692±0.098 | −0.071 |
| XGBoost (12 raw) | 0.954 (single split) | 0.754±0.092 | −0.200 |
| Random Forest (8 features) | 0.737 (single split) | 0.692±0.045 | −0.045 |

¹ Random CV used 200 initial-segment batch windows; temporal used full-campaign
batch means — the Δ is not strictly like-for-like (see manuscript Limitations).

## Data

The Krka tablet-manufacturing dataset is publicly available from Figshare (DOI:10.6084/m9.figshare.c.5645578.v1). This repository includes a subset sufficient for core analyses. The tablet-compression simulation (25 batches) was developed for this study and is distributed via the PharmaMI repository; full cross-dataset analyses additionally require separately obtained IndPenSim V3 fermentation (100 batches) and SECOM datasets.

## Citation

If you use this code or data, please cite:

> Duan, S. Protocol-aware benchmarking of simulation-to-real models for tablet quality prediction. *Journal of Pharmaceutical Innovation* (submitted).

## License

MIT License. See [LICENSE](LICENSE) for details.

## Contact

Shiwei Duan, School of Medicine, Hangzhou City University (HZCU)
- Email: duansw@hzcu.edu.cn
- ORCID: 0000-0001-7682-2877
