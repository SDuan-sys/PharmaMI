#!/usr/bin/env python3
"""Regenerate Figure 2 from the authoritative package outputs.

The AE+Transfer error bar is the between-run standard deviation from
``results/ae_transfer_multi_v2.json``. Other cross-validation values are read
from ``tables/table_main_methods_summary.csv``. Single-split results
are visually separated and are not given cross-validation error bars.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / "tables"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"


def _number(value: object) -> float:
    return float(str(value).replace("−", "-").strip())


def main() -> None:
    summary = pd.read_csv(TABLES / "table_main_methods_summary.csv")
    transfer = json.loads((RESULTS / "ae_transfer_multi_v2.json").read_text(encoding="utf-8"))

    ae_mean = float(transfer["means"]["mean"])
    ae_std = float(transfer["means"]["std"])

    def row(method: str) -> pd.Series:
        selected = summary.loc[summary["method"] == method]
        if len(selected) != 1:
            raise ValueError(f"Expected one summary row for {method!r}; found {len(selected)}")
        return selected.iloc[0]

    cv_methods = [
        ("AE+Transfer", ae_mean, ae_std, "#2F6B9A"),
        ("XGBoost (8 features)", _number(row("XGBoost (8 features)")["AUC_CV"]),
         _number(row("XGBoost (8 features)")["AUC_std"]), "#E69F00"),
        ("LSTM-AE (1L)", _number(row("LSTM-AE (1L)")["AUC_CV"]),
         _number(row("LSTM-AE (1L)")["AUC_std"]), "#009E73"),
        ("LSTM-AE (3L)", _number(row("LSTM-AE (3L)")["AUC_CV"]),
         _number(row("LSTM-AE (3L)")["AUC_std"]), "#CC79A7"),
        ("Physics LSTM-AE", _number(row("Physics LSTM-AE")["AUC_CV"]),
         _number(row("Physics LSTM-AE")["AUC_std"]), "#7A9E2F"),
    ]
    single_methods = [
        ("MLP-AE (reconstruction)", _number(row("MLP-AE (reconstruction)")["AUC_single"]), "#7F8C8D"),
        ("Random forest (8 features)", _number(row("RF (with anomaly_score)")["AUC_single"]), "#8C7F7F"),
        ("3σ anomaly score", _number(row("3σ Anomaly Score")["AUC_single"]), "#555555"),
    ]

    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    labels: list[str] = []
    positions: list[float] = []
    y = 0.0
    for label, auc, std, color in cv_methods:
        ax.barh(y, auc, xerr=std, height=0.54, color=color, alpha=0.88,
                error_kw={"ecolor": "#333333", "capsize": 3, "lw": 1})
        ax.text(min(auc + std + 0.012, 0.99), y, f"{auc:.3f} ± {std:.3f}",
                va="center", fontsize=8, fontweight="bold")
        labels.append(label)
        positions.append(y)
        y += 0.85

    y += 0.35
    ax.axhline(y - 0.18, color="#B8B8B8", lw=0.8)
    for label, auc, color in single_methods:
        ax.barh(y, auc, height=0.54, color=color, alpha=0.45, hatch="//")
        ax.text(auc + 0.012, y, f"{auc:.3f}", va="center", fontsize=8)
        labels.append(label + " †")
        positions.append(y)
        y += 0.85

    ax.set_yticks(positions, labels, fontsize=8.5)
    ax.set_ylim(y + 0.85, -0.75)  # inverted axis with room for the footnote
    ax.set_xlim(0.4, 1.03)
    ax.set_xlabel("Area under the ROC curve (AUC)", fontsize=9)
    ax.set_title("Quality-prediction performance (exploratory impurity-proxy labels)", fontsize=11, fontweight="bold")
    ax.axvline(0.5, color="#666666", ls="--", lw=0.8, alpha=0.6)
    ax.text(0.504, y - 0.10, "chance", fontsize=7.5, color="#666666")
    ax.grid(axis="x", color="#E8E8E8", lw=0.7)
    ax.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.text(0.4, y + 0.30, "† Single random split; not directly comparable with cross-validation estimates.",
            fontsize=7.5, color="#555555")
    fig.tight_layout()

    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "Fig2_auc_barchart.png", dpi=600, bbox_inches="tight")
    fig.savefig(FIGURES / "Fig2_auc_barchart.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
