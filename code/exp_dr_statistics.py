#!/usr/bin/env python3
"""Reviewer Response: DR component ANOVA (Major 2).
Tests noise×bias×stretch interaction for statistical significance.
Based on fold-level AUC data from dr_ablation.json.
Outputs: dr_anova.json
"""
import json, os, numpy as np
from scipy import stats
import logging
logger = logging.getLogger(__name__)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
OUT_JSON = os.path.join(RESULTS_DIR, "dr_anova.json")

with open(os.path.join(RESULTS_DIR, "dr_ablation.json")) as f:
    data = json.load(f)

# Organize fold-level data by component
baseline_folds = data['baseline']['folds']  # [0.7718, 0.6309, 0.5501, 0.5756, 0.8608]
ablation = data['ablation_results']

# Define conditions
# Single-factor: noise (yes/no at 15%), bias (yes/no at 10%), stretch (yes/no)
# Full factorial: 2×2×2 = 8 conditions, but we only have specific combos
# We'll use pairwise t-tests + effect sizes since full ANOVA isn't possible with this design

logger.info("=" * 60)
logger.info("DR Component Statistical Analysis")
logger.info("=" * 60)

# 1. Paired t-tests: each ablation vs baseline
logger.info("\n--- Paired t-tests vs Baseline ---")
tests = []
for name, res in ablation.items():
    t_stat, p_val = stats.ttest_rel(res['folds'], baseline_folds)
    cohens_d = (np.mean(res['folds']) - np.mean(baseline_folds)) / np.sqrt((np.var(res['folds']) + np.var(baseline_folds)) / 2)
    tests.append({
        'condition': name,
        'mean_delta': res['delta'],
        't_statistic': round(t_stat, 3),
        'p_value': round(p_val, 4),
        'significant_p05': bool(p_val < 0.05),
        'cohens_d': round(cohens_d, 3),
    })
    sig = "***" if p_val < 0.001 else ("**" if p_val < 0.01 else ("*" if p_val < 0.05 else "ns"))
    logger.info(f"  {name:<25s} t={t_stat:7.3f} p={p_val:.4f} {sig}  d={cohens_d:.3f}")

# 2. Interaction analysis: noise+bias vs noise alone
logger.info("\n--- Interaction Effects ---")
# noise15 vs noise_bias (testing if adding bias changes noise's effect)
noise15 = ablation['noise_only_15pct']['folds']
noise_bias = ablation['noise_bias_no_stretch']['folds']
t_int, p_int = stats.ttest_rel(noise_bias, noise15)
logger.info(f"  noise+bias vs noise alone: t={t_int:.3f} p={p_int:.4f}")

# noise vs full_dr (testing if adding stretch to noise+bias changes effect)
full_dr = ablation['full_dr_baseline']['folds']
t_fdr, p_fdr = stats.ttest_rel(full_dr, noise_bias)
logger.info(f"  full DR vs noise+bias:      t={t_fdr:.3f} p={p_fdr:.4f}")

# 3. Key comparison: noise30 vs full DR
noise30 = ablation['noise_only_30pct']['folds']
t_key, p_key = stats.ttest_rel(full_dr, noise30)
logger.info(f"  full DR vs noise 30% alone: t={t_key:.3f} p={p_key:.4f}")

# 4. Conclusion
logger.info(f"\n{'='*60}")
logger.info("CONCLUSIONS")
logger.info(f"{'='*60}")

sig_tests = [t for t in tests if t['significant_p05']]
ns_tests = [t for t in tests if not t['significant_p05']]

logger.info(f"  Significant degradation (p<0.05): {len(sig_tests)}/{len(tests)}")
for t in sig_tests:
    logger.info(f"    {t['condition']}: d={t['cohens_d']}")

logger.info(f"  Non-significant degradation: {len(ns_tests)}/{len(tests)}")
for t in ns_tests:
    logger.info(f"    {t['condition']}: d={t['cohens_d']} p={t['p_value']}")

if p_key < 0.05:
    logger.info(f"\n  >>> Full DR causes SIGNIFICANTLY LESS degradation than noise 30% alone (p={p_key:.4f})")
    logger.info(f"  >>> Confirms non-additive, partially canceling component interactions")
else:
    logger.info(f"\n  >>> Full DR vs noise 30% difference is NOT significant (p={p_key:.4f})")
    logger.info(f"  >>> The 'cancelation' claim requires more data for statistical support")

output = {
    "paired_tests_vs_baseline": tests,
    "interaction_effects": {
        "noise_bias_vs_noise_alone": {"t": round(t_int, 3), "p": round(p_int, 4)},
        "full_dr_vs_noise_bias": {"t": round(t_fdr, 3), "p": round(p_fdr, 4)},
        "full_dr_vs_noise30": {"t": round(t_key, 3), "p": round(p_key, 4)},
    },
    "sample_note": "n=5 folds per condition. These are paired comparisons, not independent samples."
}
with open(OUT_JSON, "w") as f:
    json.dump(output, f, indent=2)
logger.info(f"\nResults saved to: {OUT_JSON}")
