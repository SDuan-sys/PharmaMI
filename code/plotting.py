#!/usr/bin/env python3
"""PharmaMI — All figures regenerated with strict Nature Communications style.
Key fixes vs previous versions:
  1. Annotation boxes moved ABOVE plot areas (no data occlusion)
  2. XY axis ranges tightened to actual data distribution
  3. Proper mathtext: $H_{norm}$, $R^2$, superscripts/subscripts
  4. PNG-only output, 600 DPI for journal submission
  5. Unified NC color palette: #2166AC(blue), #D6604D(red), #4DAF4A(green), #FF7F00(orange), #999999(gray), #984EA3(purple)
  6. Arial 7pt throughout

Output: figures/Fig{1-8}_*.png + FigS1_*.png
"""
import json, numpy as np, matplotlib, io, zipfile, shutil
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import Patch, FancyBboxPatch
import networkx as nx
import pandas as pd
from scipy.stats import binom, spearmanr
from pathlib import Path
import os, warnings
import logging
logger = logging.getLogger(__name__)
warnings.filterwarnings('ignore')

OUT_DIR = os.path.join(os.path.dirname(__file__), "figures_nc")
os.makedirs(OUT_DIR, exist_ok=True)

# ═══════════════════════════════════════════════════
# NC Style Constants
# ═══════════════════════════════════════════════════
FONT = 'Arial'
plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': [FONT, 'Helvetica', 'DejaVu Sans'],
    'font.size': 7, 'axes.titlesize': 8, 'axes.labelsize': 7,
    'xtick.labelsize': 6, 'ytick.labelsize': 6, 'legend.fontsize': 6,
    'mathtext.fontset': 'stix',  # robust subscript on Windows/Arial
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.alpha': 0.15, 'grid.linewidth': 0.3, 'grid.color': '#999999',
    'axes.linewidth': 0.6, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
    'xtick.major.size': 3.0, 'ytick.major.size': 3.0,
    'figure.dpi': 150, 'savefig.dpi': 600, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.05,
})

BLUE   = '#2166AC'
RED    = '#D6604D'
GREEN  = '#4DAF4A'
ORANGE = '#FF7F00'
GRAY   = '#999999'
PURPLE = '#984EA3'
CLR_RISK = [BLUE, '#66CCEE', RED, GRAY]  # risk tier colors

NODE_CMAP = plt.get_cmap("Blues")

BASE = os.path.dirname(__file__)
SRC_BASE = Path(__file__).resolve().parent.parent
DATA_DIR  = SRC_BASE / "analysis_output"
TABLES_DIR = SRC_BASE / "tables"

def _data_file(name):
    """Resolve a data CSV: prefer analysis_output/, fall back to tables/."""
    for d in (DATA_DIR, TABLES_DIR):
        p = d / name
        if p.exists():
            return p
    return DATA_DIR / name  # default; callers use .exists() guards

# ═══════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════

def _panel_label(ax, text, x=-0.06, y=1.02):
    ax.text(x, y, text, transform=ax.transAxes, fontsize=10,
            fontweight='bold', va='bottom', ha='left', fontfamily=FONT)

def _figure_annotation(fig, text, x=0.5, y=0.99, color='#333333', fontsize=6.5, style='italic'):
    """Place annotation text ABOVE all plot areas."""
    fig.text(x, y, text, ha='center', va='top', fontsize=fontsize,
             color=color, fontstyle=style, fontfamily=FONT,
             bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.88,
                       edgecolor=color, lw=0.4))

def _text_color_for_bg(rgba_tuple):
    lum = 0.299*rgba_tuple[0] + 0.587*rgba_tuple[1] + 0.114*rgba_tuple[2]
    return 'white' if lum < 0.45 else '#222222'

def _save_png(fig, stem):
    path = os.path.join(OUT_DIR, f"{stem}.png")
    fig.savefig(path, dpi=600)
    logger.info(f"  + {stem}.png")
    plt.close(fig)

# ═══════════════════════════════════════════════════
# Data Loaders
# ═══════════════════════════════════════════════════

def _load_mi_edges(csv_name):
    df = pd.read_csv(_data_file(csv_name))
    df['pair'] = df.apply(lambda r: tuple(sorted([str(r['source']), str(r['target'])])), axis=1)
    edges = df.groupby('pair')['MI'].mean().reset_index()
    edges['s1'] = edges['pair'].apply(lambda x: x[0])
    edges['s2'] = edges['pair'].apply(lambda x: x[1])
    return edges.sort_values('MI', ascending=False)

def _mi_matrix(edges, sensors):
    n = len(sensors)
    mat = np.zeros((n, n))
    idx = {s: i for i, s in enumerate(sensors)}
    for _, row in edges.iterrows():
        if row['s1'] in idx and row['s2'] in idx:
            i, j = idx[row['s1']], idx[row['s2']]
            mat[i, j] = mat[j, i] = row['MI']
    np.fill_diagonal(mat, np.nan)
    return mat, sensors

def _build_graph(edges, top_n):
    G = nx.Graph()
    for _, r in edges.head(top_n).iterrows():
        G.add_edge(r['s1'], r['s2'], weight=r['MI'])
    return G

# ═══════════════════════════════════════════════════
# Load JSON results for Fig5-8
# ═══════════════════════════════════════════════════

RESULTS_DIR = SRC_BASE / "results"

with open(RESULTS_DIR / "ae_scratch.json") as f:
    ae_no = json.load(f)
ae_pretrain = ae_no['ae_pretrained']['folds']
ae_scratch  = ae_no['ae_nopretrain']['folds']

with open(RESULTS_DIR / "mlp_baseline.json") as f:
    mlp_no = json.load(f)
mlp_scratch = mlp_no['mlp_from_scratch']['folds']

with open(RESULTS_DIR / "xgboost_raw.json") as f:
    xgb_raw_folds = json.load(f)['temporal_folds']

with open(RESULTS_DIR / "network_analysis.json") as f:
    nw = json.load(f)

with open(RESULTS_DIR / "domain_gap.json") as f:
    mmd = json.load(f)

# Hardcoded temporal baselines from DR ablation baseline
# Load from real CSV if available; fall back to hardcoded values only if missing.
temporal_csv = _data_file("table_fig5_temporal_compare.csv")
if temporal_csv.exists():
    _temp_df = pd.read_csv(temporal_csv)
    xgb_8feat_temp = _temp_df['XGBoost_AUC'].round(4).tolist()
    rf_temp        = _temp_df['RF_AUC'].round(4).tolist()
else:
    xgb_8feat_temp = [0.8158, 0.6885, 0.6126, 0.6706, 0.6050]
    rf_temp        = [0.8048, 0.6507, 0.6972, 0.6155, 0.6123]

# ═══════════════════════════════════════════════════
# Figure 1 — MI Network + Spearman Heatmap + Hub Centrality
# ═══════════════════════════════════════════════════

def make_figure1():
    logger.info("[Fig1] MI Network + Spearman Heatmap + Hub Centrality")
    edges = _load_mi_edges("table_main01_mi_edges.csv")
    G_mi = _build_graph(edges, top_n=33)

    # Build Spearman correlation matrix from Krka process data
    spearman_csv = _data_file("D_spearman_matrix.csv")
    if spearman_csv.exists():
        spearman_df = pd.read_csv(spearman_csv, index_col=0)
        sensors_sp = list(spearman_df.columns)
        sp_mat = spearman_df.values.copy()
    else:
        # Fallback: compute from Process.zip batch means
        import zipfile
        sensor_names = ['tbl_speed','fom','main_comp','tbl_fill','SREL','pre_comp','produced','waste','cyl_main','cyl_pre','stiffness','ejection']
        process_zip = SRC_BASE / "data" / "krka" / "Process.zip"
        batch_means = []
        with zipfile.ZipFile(process_zip) as zf:
            for fn in sorted(n for n in zf.namelist() if n.endswith(".csv")):
                df = pd.read_csv(io.BytesIO(zf.read(fn)), sep=";")
                for bid in df["batch"].unique():
                    bdf = df[df["batch"] == bid][sensor_names]
                    if len(bdf) > 0:
                        batch_means.append(bdf.mean().values)
        batch_means = np.array(batch_means)
        sensors_sp = sensor_names
        sp_mat, _ = spearmanr(batch_means)
        sp_mat = np.abs(sp_mat)
    np.fill_diagonal(sp_mat, 1.0)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5),
                             gridspec_kw={'width_ratios': [1.15, 1.0, 0.85]})

    # (a) MI Network
    pos = nx.kamada_kawai_layout(G_mi)
    deg = dict(G_mi.degree(weight='weight'))
    mx = max(deg.values()) if deg else 1
    ns = [220 + 1200*deg[n]/mx for n in G_mi.nodes()]
    mw = max(e['weight'] for _,_,e in G_mi.edges(data=True)) if G_mi.edges() else 1
    ew = [0.4 + 2.0*G_mi[u][v]['weight']/mw for u,v in G_mi.edges()]
    node_rgba = [NODE_CMAP(0.3 + 0.65*deg[n]/mx) for n in G_mi.nodes()]

    nx.draw_networkx_nodes(G_mi, pos, ax=axes[0], node_size=ns,
                           node_color=node_rgba, alpha=0.88,
                           edgecolors='white', linewidths=0.6)
    nx.draw_networkx_edges(G_mi, pos, ax=axes[0], width=ew, alpha=0.45,
                           edge_color='#888888')
    for n in G_mi.nodes():
        x, y = pos[n]
        tc = _text_color_for_bg(NODE_CMAP(0.3 + 0.65*deg[n]/mx))
        axes[0].text(x, y, n, fontsize=7, fontweight='bold', ha='center', va='center', color=tc)
    axes[0].set_title('MI network (33 top-ranked edges)', fontsize=9, fontweight='bold', pad=6)
    axes[0].set_axis_off()
    _panel_label(axes[0], 'a')

    # (b) Spearman heatmap
    axb = axes[1]
    mask = np.isnan(sp_mat)
    cmap_sp = plt.get_cmap('RdBu_r').copy()
    cmap_sp.set_bad('#f0f0f0')
    im = axb.imshow(sp_mat, cmap=cmap_sp, aspect='equal', vmin=0.0, vmax=1.0, interpolation='nearest')
    n = len(sensors_sp)
    axb.set_xticks(range(n)); axb.set_yticks(range(n))
    axb.set_xticklabels(sensors_sp, rotation=45, ha='right', fontsize=6)
    axb.set_yticklabels(sensors_sp, fontsize=6)
    for i in range(n):
        for j in range(n):
            if mask[i,j]: continue
            v = sp_mat[i,j]
            rgba = cmap_sp(v)
            tc = _text_color_for_bg(rgba)
            axb.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=5.5,
                     fontweight='bold', color=tc)
    axb.set_title('Spearman correlation ($\\rho$)', fontsize=9, fontweight='bold', pad=6)
    cbar = plt.colorbar(im, ax=axb, fraction=0.046, pad=0.02, shrink=0.82)
    cbar.ax.tick_params(labelsize=6.5, width=0.5)
    cbar.outline.set_visible(False)
    cbar.set_label('$\\rho$', fontsize=7, labelpad=1)
    _panel_label(axb, 'b')

    # (c) Hub centrality
    axc = axes[2]
    hub_mi_data = {n: max(G_mi[n][nb]['weight'] for nb in G_mi[n]) for n in G_mi.nodes()}
    hubs = sorted(hub_mi_data.items(), key=lambda x: x[1], reverse=True)[:8]
    names, vals = [h[0] for h in hubs], [h[1] for h in hubs]
    bar_colors = [BLUE if v > 0.8 else '#66CCEE' for v in vals]
    ypos = list(range(len(names)))[::-1]
    axc.barh(ypos, vals, height=0.55, color=bar_colors, alpha=0.88,
             edgecolor='white', linewidth=0.5, zorder=3)
    axc.set_yticks(ypos); axc.set_yticklabels(names, fontsize=7.5)
    axc.set_xlabel('Max incident MI', fontsize=8.5, labelpad=3)
    axc.set_title('Max incident MI by sensor', fontsize=9, fontweight='bold', pad=6)
    xlim_r = max(vals)*1.15
    axc.set_xlim(0, xlim_r)
    for yi, v, c_hex in zip(ypos, vals, bar_colors):
        mid_x = v/2
        r = int(c_hex[1:3],16)/255.0; g = int(c_hex[3:5],16)/255.0; b = int(c_hex[5:7],16)/255.0
        tc = _text_color_for_bg((r,g,b,1.0))
        axc.text(mid_x, yi, f'{v:.2f}', va='center', ha='center', fontsize=8, fontweight='bold', color=tc)
    _panel_label(axc, 'c')

    plt.subplots_adjust(wspace=0.32)
    _save_png(fig, 'Fig1_mi_network')

# ═══════════════════════════════════════════════════
# Figure 2 — AUC Ranking
# ═══════════════════════════════════════════════════

def make_figure2():
    logger.info("[Fig2] Quality-prediction performance (impurity-proxy labels)")
    # Canonical layout shared with regenerate_figure2.py.
    # AE+Transfer shows the between-run standard deviation from the 10-seed
    # multi-run experiment (ae_transfer_multi_v2.json), matching the manuscript;
    # the fold-level CSV std (0.073) is a different, superseded error semantics.
    transfer = json.loads((Path(__file__).resolve().parent.parent
                           / "results" / "ae_transfer_multi_v2.json").read_text(encoding="utf-8"))
    ae_mean = float(transfer["means"]["mean"])
    ae_std = float(transfer["means"]["std"])
    summary = pd.read_csv(_data_file("table_main_methods_summary.csv"))

    def _num(value):
        return float(str(value).replace("−", "-").strip())

    def row(method):
        selected = summary.loc[summary["method"] == method]
        if len(selected) != 1:
            raise ValueError(f"Expected one summary row for {method!r}; found {len(selected)}")
        return selected.iloc[0]

    cv_methods = [
        ("AE+Transfer", ae_mean, ae_std, "#2F6B9A"),
        ("XGBoost (8 features)", _num(row("XGBoost (8 features)")["AUC_CV"]),
         _num(row("XGBoost (8 features)")["AUC_std"]), "#E69F00"),
        ("LSTM-AE (1L)", _num(row("LSTM-AE (1L)")["AUC_CV"]),
         _num(row("LSTM-AE (1L)")["AUC_std"]), "#009E73"),
        ("LSTM-AE (3L)", _num(row("LSTM-AE (3L)")["AUC_CV"]),
         _num(row("LSTM-AE (3L)")["AUC_std"]), "#CC79A7"),
        ("Physics LSTM-AE", _num(row("Physics LSTM-AE")["AUC_CV"]),
         _num(row("Physics LSTM-AE")["AUC_std"]), "#7A9E2F"),
    ]
    single_methods = [
        ("MLP-AE (reconstruction)", _num(row("MLP-AE (reconstruction)")["AUC_single"]), "#7F8C8D"),
        ("Random forest (8 features)", _num(row("RF (with anomaly_score)")["AUC_single"]), "#8C7F7F"),
        ("3σ anomaly score", _num(row("3σ Anomaly Score")["AUC_single"]), "#555555"),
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
    _save_png(fig, 'Fig2_auc_barchart')

# ═══════════════════════════════════════════════════
# Figure 3 — Risk Stratification
# ═══════════════════════════════════════════════════

def make_figure3():
    """Single-panel: stacked bars + 95% CI as text annotations."""
    logger.info("[Fig3] Risk Stratification (merged)")
    risk = pd.read_csv(_data_file("table_fig3_risk_holdout.csv"))
    tiers = ['Low', 'Low-Med', 'Medium', 'Med-High']
    labels = ['Low\n(0$-$20)', 'Low-Med\n(20$-$40)', 'Medium\n(40$-$60)', 'Med-High\n(60$-$80)']
    passes, fails = [], []
    for t in tiers:
        row = risk[risk['Risk Level'] == t]
        f = int(row['Failures'].values[0])
        passes.append(int(row['Batches (Hold-out)'].values[0]) - f)
        fails.append(f)

    # 95% CI — exact Clopper–Pearson binomial interval
    from scipy.stats import beta as _beta
    rates = [f/(p+f)*100 for p,f in zip(passes,fails)]
    cis = []
    for p, f in zip(passes, fails):
        n = p+f
        if n > 0:
            lo = 0.0 if f == 0 else _beta.ppf(0.025, f, n - f + 1) * 100
            hi = 100.0 if f == n else _beta.ppf(0.975, f + 1, n - f) * 100
            cis.append((lo, hi))
        else:
            cis.append((0.0, 0.0))

    fig, ax = plt.subplots(1, 1, figsize=(4.8, 3.0))

    x = np.arange(4)
    bar_w = 0.55
    ax.bar(x, passes, bar_w, color=CLR_RISK, alpha=0.55, label='Pass', zorder=3)
    ax.bar(x, fails, bar_w, bottom=passes, color=CLR_RISK, alpha=1.0,
           label='Fail', edgecolor='white', linewidth=0.4, zorder=3)
    ymax = max(p+f for p,f in zip(passes,fails))

    for i, (p, f) in enumerate(zip(passes, fails)):
        total = p+f
        # Total count
        ax.text(i, total + ymax*0.015, str(total), ha='center',
                fontsize=7.5, fontweight='bold', color='#222222')
        # Failure rate + 95% CI
        lo, hi = cis[i]
        ax.text(i, total + ymax*0.085,
                f'{rates[i]:.1f}%  [{lo:.1f}$-${hi:.1f}]',
                ha='center', fontsize=6.5, color=RED, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel('Batches (hold-out, n=301)', fontsize=8.5, labelpad=3)
    ax.set_title('Risk stratification with exact 95% CI (Clopper–Pearson)', fontsize=9, fontweight='bold', pad=6)
    ax.legend(fontsize=6.5, frameon=False, loc='upper left')
    ax.set_ylim(0, ymax*1.25)

    _save_png(fig, 'Fig3_risk_stratification')

# ═══════════════════════════════════════════════════
# Figure 4 — AE Architecture + 5-fold CV
# ═══════════════════════════════════════════════════

def make_figure4():
    """Two-panel: AE architecture (a) + 5-fold CV (b), side by side."""
    logger.info("[Fig4] AE Architecture + 5-fold CV")
    ae_path = _data_file("table_fig2_ae_cv_folds.csv")
    if ae_path.exists():
        ae_all = pd.read_csv(ae_path)['AUC'].tolist()
        ae_aucs = ae_all[:5]  # Use only first 5 folds for display
    else:
        ae_aucs = [0.7345, 0.9332, 0.955, 0.7919, 0.8991]
    xgb_path = _data_file("table_fig2_xgb_cv_folds.csv")
    xgb_aucs = (pd.read_csv(xgb_path)['AUC'].tolist() if xgb_path.exists()
                else [0.8356, 0.7937, 0.8851, 0.7836, 0.7813])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.2),
                                   gridspec_kw={'width_ratios': [1.2, 0.8],
                                                'wspace': 0.35, 'left': 0.05, 'right': 0.97,
                                                'top': 0.88, 'bottom': 0.18})

    # (a) AE architecture diagram
    ax1.set_xlim(0, 10); ax1.set_ylim(0, 7.0); ax1.axis('off')
    L_W, L_H = 1.0, 0.8
    layer_specs = [
        ('Input\n12D', 1.1, 3.0, '#E8E8E8'),
        ('Encoder\n8D', 3.3, 3.0, '#90CAF9'),
        ('Latent\n4D', 5.0, 3.0, '#A5D6A7'),
        ('Decoder\n8D', 6.7, 3.0, '#90CAF9'),
        ('Output\n12D', 8.9, 3.0, '#E8E8E8'),
    ]
    clf_spec = ('Classifier $\\rightarrow$ Sigmoid', 5.0, 5.0, '#EF9A9A', 2.0)

    all_specs = [(l, c, y, col, L_W) for l, c, y, col in layer_specs]
    all_specs.append((clf_spec[0], clf_spec[1], clf_spec[2], clf_spec[3], clf_spec[4]))

    for label, cx, cy, color, bw in all_specs:
        x0, y0 = cx-bw/2, cy-L_H/2
        rect = FancyBboxPatch((x0, y0), bw, L_H, boxstyle='round,pad=0.08',
                              fill=True, facecolor=color, alpha=0.85,
                              edgecolor='#666666', linewidth=0.7, zorder=3)
        ax1.add_patch(rect)
        r = int(color[1:3],16)/255.0; g = int(color[3:5],16)/255.0; b = int(color[5:7],16)/255.0
        tc = _text_color_for_bg((r,g,b,1.0))
        ax1.text(cx, cy, label, ha='center', va='center', fontsize=6.5, fontweight='bold', color=tc, zorder=4)

    arrow_style = '->,head_width=0.10,head_length=0.10'
    for i in [0,1]:
        x_from = layer_specs[i][1] + L_W/2
        x_to   = layer_specs[i+1][1] - L_W/2
        ax1.annotate('', xy=(x_to, 3.0), xytext=(x_from, 3.0),
                     arrowprops=dict(arrowstyle=arrow_style, color='#555555', lw=1.8), zorder=2)
    for i in [2,3]:
        x_from = layer_specs[i][1] + L_W/2
        x_to   = layer_specs[i+1][1] - L_W/2
        ax1.annotate('', xy=(x_to, 3.0), xytext=(x_from, 3.0),
                     arrowprops=dict(arrowstyle=arrow_style, color='#777777', lw=1.8), zorder=2)
    ax1.annotate('', xy=(5.0, clf_spec[2]-L_H/2), xytext=(5.0, 3.0+L_H/2),
                 arrowprops=dict(arrowstyle=arrow_style, color='#888888', lw=1.2, ls='dashed'), zorder=2)
    ax1.text(5.0, 1.2, 'Stage 1: Pretrain on simulation (reconstruction loss)',
             fontsize=6.5, ha='center', fontstyle='italic', color=GRAY)
    ax1.text(5.0, 6.5, 'Stage 2: Freeze encoder $\\rightarrow$ fine-tune classifier on Krka',
             fontsize=6.5, ha='center', fontstyle='italic', color=GRAY)
    ax1.set_title('AE+Transfer architecture', fontsize=9, fontweight='bold', pad=4)
    _panel_label(ax1, 'a', x=-0.03)

    # (b) 5-fold CV
    all_vals = ae_aucs + xgb_aucs
    y_min, y_max = np.min(all_vals), np.max(all_vals)
    y_pad = (y_max-y_min)*0.18
    cv_ylim = (y_min-y_pad, y_max+y_pad)

    offsets = [
            [-0.18 + 0.09*k for k in range(len(ae_aucs))],
            [-0.18 + 0.09*k for k in range(len(xgb_aucs))]
        ]
    for i, folds in enumerate([ae_aucs, xgb_aucs]):
        color = BLUE if i==0 else ORANGE
        for j, auc in enumerate(folds):
            xp = i+1+offsets[i][j]
            ax2.scatter(xp, auc, s=50, c=color, alpha=0.85, zorder=4,
                        edgecolors='white', linewidth=0.4)
            ax2.annotate(f'F{j+1}', (xp, auc), fontsize=5.5, alpha=0.65,
                         xytext=(5,4), textcoords='offset points', zorder=5)
        mean_val = np.mean(folds)
        ax2.hlines(mean_val, i+0.5, i+1.5, colors='#333333', lw=1.3, zorder=3)
        ax2.text(i+1.55, mean_val, f'{mean_val:.3f}',
                 va='center', fontsize=7.5, fontweight='bold', color='#222222')

    ax2.set_xticks([1,2]); ax2.set_xticklabels(['AE+Transfer', 'XGBoost'], fontsize=7.5)
    ax2.set_ylabel('AUC', fontsize=9, labelpad=3)
    ax2.set_ylim(*cv_ylim)
    ax2.set_title('5-fold CV', fontsize=9, fontweight='bold', pad=6)
    _panel_label(ax2, 'b', x=-0.08)

    _save_png(fig, 'Fig4_ae_architecture')

# ═══════════════════════════════════════════════════
# Figure 5 — Temporal Degradation Panorama  [FIXED: annotation above]
# ═══════════════════════════════════════════════════

def make_figure5():
    logger.info("[Fig5] Temporal Degradation Panorama")

    ae_cv = pd.read_csv(_data_file("table_fig2_ae_cv_folds.csv"))['AUC']
    xgb_cv = pd.read_csv(_data_file("table_fig2_xgb_cv_folds.csv"))['AUC']
    lstm = pd.read_csv(_data_file("table_fig2_lstm_benchmark.csv"))

    methods_cv = ['AE+Transfer', 'LSTM-AE 1L', 'LSTM-AE 3L', 'Phys LSTM-AE', 'XGBoost\n8feat']
    aucs_cv     = [ae_cv.mean(),
                   lstm.loc[lstm['method']=='LSTM-AE (1L, Antonucci 2025)','AUC_CV'].values[0],
                   lstm.loc[lstm['method']=='LSTM-AE (3L, Aghaee 2023)','AUC_CV'].values[0],
                   lstm.loc[lstm['method']=='Physics LSTM-AE','AUC_CV'].values[0],
                   xgb_cv.mean()]
    stds_cv     = [ae_cv.std(ddof=1),
                   lstm.loc[lstm['method']=='LSTM-AE (1L, Antonucci 2025)','AUC_std'].values[0],
                   lstm.loc[lstm['method']=='LSTM-AE (3L, Aghaee 2023)','AUC_std'].values[0],
                   lstm.loc[lstm['method']=='Physics LSTM-AE','AUC_std'].values[0],
                   xgb_cv.std(ddof=1)]

    methods_temp = ['XGBoost\nraw12D', 'AE\nscratch', 'MLP\nscratch', 'XGBoost\n8feat', 'RF\n8feat', 'MLP-AE\nbatch', 'AE+Transfer']
    # Load MLP-AE temporal batch-mean results if available
    mlp_temp_path = _data_file("table_mlp_ae_recon_temporal.csv")
    if mlp_temp_path.exists():
        mlp_temp = pd.read_csv(mlp_temp_path)
        mlp_temp_mean = mlp_temp['AUC'].mean()
        mlp_temp_std = mlp_temp['AUC'].std(ddof=1)
    else:
        mlp_temp_mean = 0.519
        mlp_temp_std = 0.136
    # AE+Transfer temporal: 20-run aggregate mean ± SD
    ae_transfer_temp_mean = 0.525
    ae_transfer_temp_std = 0.060
    aucs_temp     = [np.mean(xgb_raw_folds), np.mean(ae_scratch), np.mean(mlp_scratch),
                     np.mean(xgb_8feat_temp), np.mean(rf_temp), mlp_temp_mean,
                     ae_transfer_temp_mean]
    stds_temp     = [np.std(xgb_raw_folds, ddof=1), np.std(ae_scratch, ddof=1),
                     np.std(mlp_scratch, ddof=1), np.std(xgb_8feat_temp, ddof=1),
                     np.std(rf_temp, ddof=1), mlp_temp_std,
                     ae_transfer_temp_std]

    # Tighter layout: more space at top for annotation
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(7.2, 3.4),
                                    gridspec_kw={'wspace': 0.35, 'left': 0.08, 'right': 0.97,
                                                 'top': 0.80, 'bottom': 0.20})

    # Left: Random CV
    colors_cv = [BLUE, GREEN, GREEN, GREEN, ORANGE]
    bars_L = axL.barh(range(len(methods_cv)), aucs_cv, xerr=stds_cv, color=colors_cv, height=0.55,
                      error_kw={'capsize': 2, 'lw': 0.8, 'capthick': 0.8})
    axL.set_yticks(range(len(methods_cv))); axL.set_yticklabels(methods_cv)
    axL.set_xlim(0.45, 1.02)
    axL.axvline(0.5, color=GRAY, ls='--', lw=0.8, alpha=0.5)
    axL.set_xlabel('AUC (5-fold CV)')
    axL.set_title('Random split CV', fontsize=9, pad=6)
    _panel_label(axL, 'a')

    bars_L[0].set_alpha(0.5)

    # Right: Temporal
    colors_temp = [ORANGE, GREEN, PURPLE, ORANGE, GRAY, '#CCBB44', BLUE]
    bars_R = axR.barh(range(len(methods_temp)), aucs_temp, xerr=stds_temp, color=colors_temp, height=0.55,
                      error_kw={'capsize': 2, 'lw': 0.8, 'capthick': 0.8})
    axR.set_yticks(range(len(methods_temp))); axR.set_yticklabels(methods_temp)
    axR.set_xlim(0.45, 1.02)
    axR.axvline(0.5, color=GRAY, ls='--', lw=0.8, alpha=0.5)
    axR.set_xlabel('AUC (TimeSeriesSplit)')
    axR.set_title('Chronological validation', fontsize=9, pad=6)
    _panel_label(axR, 'b')

    # ── ANNOTATION: concise degradation summary ──
    _figure_annotation(fig,
        'Temporal panel: fivefold TimeSeriesSplit on batch-level features. '
        'AE+Transfer: 0.919→0.525 (Δ=−0.394; spans protocol+cohort+representation change, not strictly like-for-like); '
        'from-scratch AE: 0.745; XGBoost raw: 0.754; '
        'XGBoost 8-feat: 0.763→0.692 (Δ=−0.071); RF: 0.737→0.692 (Δ=−0.045).',
        x=0.5, y=0.98, color=RED, fontsize=6.5)

    # ── Degradation arrows between panels ──
    fig.patches.extend([plt.arrow(0.448, 0.72, 0.03, 0, transform=fig.transFigure,
                                    color=RED, lw=1.5, head_width=0.02, head_length=0.008,
                                    length_includes_head=True, clip_on=False)])
    fig.text(0.463, 0.755, 'Δ=−0.394', transform=fig.transFigure, ha='center', fontsize=6,
             color=RED, fontweight='bold')
    fig.text(0.463, 0.68, 'Δ=−0.071', transform=fig.transFigure, ha='center', fontsize=6,
             color=RED, fontweight='bold')
    fig.text(0.463, 0.62, 'Δ=−0.045', transform=fig.transFigure, ha='center', fontsize=6,
             color=RED, fontweight='bold')

    _save_png(fig, 'Fig5_temporal_panorama')

# ═══════════════════════════════════════════════════
# Figure 6 — Bootstrap Hub/Bridge Stability  [FIXED: annotation above]
# ═══════════════════════════════════════════════════

def make_figure6():
    logger.info("[Fig6] Bootstrap Hub/Bridge Stability")
    bs = nw['experiment_3_bootstrap_sensitivity']
    x_pos = [0.5, 0.632, 0.8, 0.9, 1.0]
    hub_vals    = [bs[f'ratio_{r:.3f}']['tbl_fill_hub_stability'] for r in x_pos]
    bridge_vals = [bs[f'ratio_{r:.3f}']['tbl_fill_bridge_stability'] for r in x_pos]

    # Extra top space for annotation
    fig, ax = plt.subplots(1, 1, figsize=(4.0, 3.0),
                           gridspec_kw={'left': 0.14, 'right': 0.95, 'top': 0.82, 'bottom': 0.15})

    ax.plot(x_pos, hub_vals, 'o-', color=BLUE, lw=1.5, ms=5, label='Hub (tbl_fill)', zorder=3)
    ax.plot(x_pos, bridge_vals, 's--', color=RED, lw=1.5, ms=5, label='Bridge (tbl_fill)', zorder=3)
    ax.fill_between(x_pos, bridge_vals, hub_vals, alpha=0.08, color=GRAY)
    # 100% resampling is deterministic (every replicate = full dataset): mark explicitly
    ax.annotate('deterministic:\nhub=tbl_fill', xy=(1.0, hub_vals[-1]), xytext=(0.965, 0.86),
                fontsize=5.5, color=BLUE, ha='right', va='top',
                arrowprops=dict(arrowstyle='-', color=BLUE, lw=0.6, alpha=0.6))
    ax.annotate('deterministic:\nbridge=fom', xy=(1.0, bridge_vals[-1]), xytext=(0.965, 0.16),
                fontsize=5.5, color=RED, ha='right', va='bottom',
                arrowprops=dict(arrowstyle='-', color=RED, lw=0.6, alpha=0.6))

    ax.set_xlabel('Resample ratio m/n (m-out-of-n bootstrap)')
    ax.set_ylabel('Bootstrap stability')
    ax.set_ylim(-0.05, 1.08)
    ax.axhline(0.7, color=GRAY, ls=':', lw=0.8, alpha=0.4)
    ax.set_xticks(x_pos); ax.set_xticklabels([f'{int(r*100)}%' for r in x_pos])

    ax.legend(loc='upper left', frameon=False, fontsize=6)
    ax.set_title('Bootstrap stability: Hub vs Bridge', fontsize=9, pad=6)

    # ── ANNOTATION: moved above plot ──
    _figure_annotation(fig,
        'Hub (tbl_fill): 81.4% (80%) → 84.4% (90%); deterministic at 100% (tbl_fill). '
        'Bridge (tbl_fill): 79.2% (80%) → 84.2% (90%); deterministic at 100% (fom).',
        x=0.5, y=0.99, color='#333333', fontsize=6)

    _save_png(fig, 'Fig6_bootstrap_stability')

# ═══════════════════════════════════════════════════
# Figure 7 — Density Phase Transition  [FIXED: annotation above]
# ═══════════════════════════════════════════════════

def make_figure7():
    logger.info("[Fig7] Density Phase Transition")
    exp2 = nw['experiment_2_density_sweep']
    densities = [v['density'] for v in exp2.values()]
    h_norms   = [v['bridge_entropy_norm'] for v in exp2.values()]
    ginis     = [v['bridge_gini'] for v in exp2.values()]

    # Tighten x-axis to data range [0.45, 1.0]
    fig, ax1 = plt.subplots(1, 1, figsize=(4.0, 3.0),
                            gridspec_kw={'left': 0.14, 'right': 0.86, 'top': 0.82, 'bottom': 0.15})

    ax1.plot(densities, h_norms, 'o-', color=BLUE, lw=1.5, ms=5, label='Bridge entropy ($H_{norm}$)')
    ax1.set_xlabel('Network density')
    ax1.set_ylabel('Normalized entropy ($H_{norm}$)', color=BLUE)
    ax1.tick_params(axis='y', colors=BLUE)
    ax1.set_xlim(0.45, 1.02)

    ax2 = ax1.twinx()
    ax2.plot(densities, ginis, 's--', color=RED, lw=1.5, ms=5, label='Gini coefficient')
    ax2.set_ylabel('Gini coefficient', color=RED)
    ax2.tick_params(axis='y', colors=RED)

    # Phase transition line (kept as visual reference, no text on it)
    ax1.axvline(0.65, color=GRAY, ls='--', lw=1, alpha=0.6)

    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1+lines2, labels1+labels2, loc='lower left', ncol=1, frameon=False, fontsize=6)

    ax1.set_title('Density-dependent bridge contestability', fontsize=9, pad=6)

    # ── ANNOTATION: moved above plot ──
    _figure_annotation(fig,
        'Structural transition at $d \\approx 0.65$: bridge identity stabilizes (entropy drops, Gini rises). '
        'At $d>0.7$, tbl_fill dominates bridge centrality (Gini $\\rightarrow$ 0.76).',
        x=0.5, y=0.99, color='#333333', fontsize=6)

    _save_png(fig, 'Fig7_density_phase')

# ═══════════════════════════════════════════════════
# Figure 8 — Per-Sensor Domain Gap (Cohen's d)
# ═══════════════════════════════════════════════════

def make_figure8():
    logger.info("[Fig8] Per-Sensor Domain Gap")
    sensors = list(mmd['per_sensor_distance'].keys())
    ds = [mmd['per_sensor_distance'][s]['cohens_d'] for s in sensors]

    # Sort by d descending
    order = np.argsort(ds)[::-1]
    sensors_s = [sensors[i] for i in order]
    ds_s      = [ds[i] for i in order]

    # Classify: speed-related = tbl_speed, fom, cyl_main
    speed_set = {'tbl_speed', 'fom', 'cyl_main'}
    colors = [RED if s in speed_set else BLUE for s in sensors_s]

    fig, ax = plt.subplots(1, 1, figsize=(4.2, 3.2),
                           gridspec_kw={'left': 0.22, 'right': 0.94, 'top': 0.94, 'bottom': 0.12})

    ax.barh(range(len(sensors_s)), ds_s, color=colors, height=0.6, alpha=0.85)
    ax.set_yticks(range(len(sensors_s))); ax.set_yticklabels(sensors_s)
    ax.set_xlabel("Cohen's $d$ (simulation vs. real)")

    # Tighten x-axis: d ranges ~0-1.0, add small margin
    ax.set_xlim(-0.02, 1.08)
    ax.axvline(0.5, color=GRAY, ls='--', lw=0.8, alpha=0.4)
    ax.axvline(0.8, color=GRAY, ls=':', lw=0.8, alpha=0.4)

    legend_elements = [Patch(facecolor=RED, alpha=0.85, label='Speed-related sensors'),
                       Patch(facecolor=BLUE, alpha=0.85, label='Mechanical sensors')]
    ax.legend(handles=legend_elements, loc='lower right', frameon=False, fontsize=6)

    ax.set_title('Simulation$-$real domain gap by sensor', fontsize=9, pad=6)

    _save_png(fig, 'Fig8_sensor_mmd')

# ═══════════════════════════════════════════════════
# Figure 678 — Combined Network Analytics (Bootstrap + Density + Domain Gap)
# ═══════════════════════════════════════════════════

def make_figure678():
    """Merge Fig6 (Bootstrap), Fig7 (Density Phase), Fig8 (Domain Gap) into one 3-panel figure."""
    logger.info("[Fig678] Combined Bootstrap + Density Phase + Domain Gap")
    bs = nw['experiment_3_bootstrap_sensitivity']
    exp2 = nw['experiment_2_density_sweep']

    # ── Data preparation for all 3 panels ──
    # Panel (a): Bootstrap
    x_pos = [0.5, 0.632, 0.8, 0.9, 1.0]
    hub_vals    = [bs[f'ratio_{r:.3f}']['tbl_fill_hub_stability'] for r in x_pos]
    bridge_vals = [bs[f'ratio_{r:.3f}']['tbl_fill_bridge_stability'] for r in x_pos]

    # Panel (b): Density phase
    densities = [v['density'] for v in exp2.values()]
    h_norms   = [v['bridge_entropy_norm'] for v in exp2.values()]
    ginis     = [v['bridge_gini'] for v in exp2.values()]

    # Panel (c): Sensor domain gap
    sensors = list(mmd['per_sensor_distance'].keys())
    ds = [mmd['per_sensor_distance'][s]['cohens_d'] for s in sensors]
    order = np.argsort(ds)[::-1]
    sensors_s = [sensors[i] for i in order]
    ds_s      = [ds[i] for i in order]
    speed_set = {'tbl_speed', 'fom', 'cyl_main'}

    # ── Layout: 3-panel horizontal, wide figure ──
    # manual GridSpec to allow asymmetric spacing:
    #   a↔b gap tightened (B slides left); b↔c gap widened (C slides right)
    #   This prevents panel (b)'s right Y-axis (Gini) colliding with panel (c)'s left Y-axis labels
    fig = plt.figure(figsize=(7.2, 3.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.15],
                          left=0.04, right=0.98, top=0.80, bottom=0.15, wspace=0.38)
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[0, 2])

    # Fine-tune: push B closer to A, push C away from B
    posA = axA.get_position()
    posB = axB.get_position()
    posC = axC.get_position()
    # a↔b: shrink gap by ~0.055 (B slides further left toward A)
    axB.set_position([posB.x0 - 0.055, posB.y0, posB.width, posB.height])
    # b↔c: widen gap by ~0.04 (C slides right)
    axC.set_position([posC.x0 + 0.040, posC.y0, posC.width, posC.height])

    # ═══════════════════ Panel (a): Bootstrap Stability ═══════════════════
    axA.plot(x_pos, hub_vals, 'o-', color=BLUE, lw=1.5, ms=4, label='Hub', zorder=3)
    axA.plot(x_pos, bridge_vals, 's--', color=RED, lw=1.5, ms=4, label='Bridge', zorder=3)
    axA.fill_between(x_pos, bridge_vals, hub_vals, alpha=0.08, color=GRAY)
    axA.set_xlabel('Resample ratio m/n')
    axA.set_ylabel('Bootstrap stability')
    axA.set_ylim(-0.05, 1.08)
    axA.axhline(0.7, color=GRAY, ls=':', lw=0.8, alpha=0.4)
    axA.set_xticks(x_pos)
    axA.set_xticklabels([f'{int(r*100)}%' for r in x_pos], fontsize=6)
    axA.legend(loc='lower center', ncol=2, frameon=False, fontsize=5.5,
               bbox_to_anchor=(0.5, 0.08))
    axA.set_title('Bootstrap hub/bridge stability', fontsize=8, pad=7)
    _panel_label(axA, 'a')

    # ═══════════════════ Panel (b): Density-dependent Bridge Contestability ═══════════════════
    axB.plot(densities, h_norms, 'o-', color=BLUE, lw=1.5, ms=4,
             label='Bridge entropy ($H_{norm}$)', zorder=3)
    axB.set_xlabel('Network density')
    axB.set_ylabel('$H_{norm}$', color=BLUE)
    axB.tick_params(axis='y', colors=BLUE)
    axB.set_xlim(0.45, 1.02)
    axB.set_ylim(0.25, 0.85)

    axB.legend(loc='upper right', ncol=1, frameon=False, fontsize=5.5, bbox_to_anchor=(0.98, 0.98))
    axB.set_title('Density-dependent bridge contestability', fontsize=8, pad=7, loc='left')
    _panel_label(axB, 'b', x=-0.10)
    # ═══════════════════ Panel (c): Sensor Domain Gap ═══════════════════
    colors_c = [RED if s in speed_set else BLUE for s in sensors_s]
    axC.barh(range(len(sensors_s)), ds_s, color=colors_c, height=0.55, alpha=0.85)
    axC.set_yticks(range(len(sensors_s)))
    axC.set_yticklabels(sensors_s, fontsize=6.5)
    axC.set_xlabel("Cohen's $d$")
    axC.set_xlim(-0.02, 1.08)
    axC.axvline(0.5, color=GRAY, ls='--', lw=0.8, alpha=0.4)
    axC.axvline(0.8, color=GRAY, ls=':', lw=0.8, alpha=0.4)

    leg_c = [Patch(facecolor=RED, alpha=0.85, label='Speed-related'),
             Patch(facecolor=BLUE, alpha=0.85, label='Mechanical')]
    axC.legend(handles=leg_c, loc='center right', frameon=False, fontsize=5.5,
               bbox_to_anchor=(0.98, 0.50))
    axC.set_title('Simulation$-$real domain gap', fontsize=8, pad=7)
    _panel_label(axC, 'c')

    # ── Shared figure-level annotation at top ──
    _figure_annotation(fig,
        'Network analytics: bootstrap sensitivity (a), density-dependent bridge contestability (b), '
        'per-sensor simulation$-$real domain gap (c)',
        x=0.5, y=0.99, color='#333333', fontsize=6, style='normal')

    _save_png(fig, 'Fig678_network_analytics')
    # Also save with final manuscript numbering
    fig.savefig(os.path.join(OUT_DIR, 'FigS2_network_analytics.png'), dpi=600)

# ═══════════════════════════════════════════════════
# Figure S1 — Cross-dataset MI Heatmaps
# ═══════════════════════════════════════════════════

def make_figure_s1():
    logger.info("[FigS1] Cross-dataset MI Heatmaps")
    comp_edges = _load_mi_edges("D_P0_mi_compression_edges.csv")
    comp_sensors = sorted(set(comp_edges['s1'].tolist() + comp_edges['s2'].tolist()))
    comp_mat, _ = _mi_matrix(comp_edges, comp_sensors)

    ferm_edges = _load_mi_edges("D_P0_mi_fermentation_edges.csv")
    ferm_sensors = sorted(set(ferm_edges['s1'].tolist() + ferm_edges['s2'].tolist()))
    ferm_mat, _ = _mi_matrix(ferm_edges, ferm_sensors)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.0),
                                   gridspec_kw={'width_ratios': [1.3, 1.0]})

    cross_stats = {}
    try:
        cross_df = pd.read_csv(_data_file("D_P2D_cross_dataset_results.csv"))
        for _, r in cross_df.iterrows():
            cross_stats[r["dataset"]] = r
    except Exception:
        pass

    comp_n = int(cross_stats.get("IndPenSim_Compression", {}).get("n_edges", 66))
    comp_d = float(cross_stats.get("IndPenSim_Compression", {}).get("density", 1.000))
    ferm_n = int(cross_stats.get("IndPenSim_Fermentation", {}).get("n_edges", 34))
    ferm_d = float(cross_stats.get("IndPenSim_Fermentation", {}).get("density", 0.756))

    comp_n = int(cross_stats.get("IndPenSim_Compression", {}).get("n_edges", 47))
    comp_d = float(cross_stats.get("IndPenSim_Compression", {}).get("density", 0.712))
    ferm_n = int(cross_stats.get("IndPenSim_Fermentation", {}).get("n_edges", 36))
    ferm_d = float(cross_stats.get("IndPenSim_Fermentation", {}).get("density", 1.000))

    _draw_heatmap(ax1, comp_mat, comp_sensors,
                  f'Compression (simulated)\n{comp_n} edges, density={comp_d:.3f}',
                  cmap_name='YlOrRd', vmin=0, vmax=1.0, fontsize=6)
    _panel_label(ax1, 'a')
    _draw_heatmap(ax2, ferm_mat, ferm_sensors,
                  f'Fermentation (simulated)\n{ferm_n} edges, density={ferm_d:.3f}',
                  cmap_name='YlOrRd', vmin=0, vmax=0.35, fontsize=6.5)
    _panel_label(ax2, 'b')

    plt.subplots_adjust(wspace=0.25)
    _save_png(fig, 'FigS1_mi_heatmaps')

def _draw_heatmap(ax, mat, labels, title, cmap_name='YlOrRd',
                  vmin=None, vmax=None, fontsize=6.5):
    mask = np.isnan(mat)
    cmap = plt.get_cmap(cmap_name).copy()
    cmap.set_bad('#f0f0f0')
    im = ax.imshow(mat, cmap=cmap, aspect='equal', vmin=vmin, vmax=vmax, interpolation='nearest')
    n = len(labels)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=fontsize)
    ax.set_yticklabels(labels, fontsize=fontsize)
    for i in range(n):
        for j in range(n):
            if mask[i,j]: continue
            v = mat[i,j]
            vmin_eff = vmin if vmin is not None else np.nanmin(mat)
            vmax_eff = vmax if vmax is not None else np.nanmax(mat)
            norm_v = 0.0 if vmax_eff==vmin_eff else (v-vmin_eff)/(vmax_eff-vmin_eff)
            rgba = cmap(norm_v)
            tc = _text_color_for_bg(rgba)
            txt = f'{v:.2f}' if abs(v)<10 else f'{v:.1f}'
            ax.text(j, i, txt, ha='center', va='center', fontsize=5.5,
                    fontweight='bold', color=tc)
    ax.set_title(title, fontsize=9, fontweight='bold', pad=6)
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02, shrink=0.82)
    cbar.ax.tick_params(labelsize=6.5, width=0.5)
    cbar.outline.set_visible(False)
    cbar.set_label('MI', fontsize=7, labelpad=1)

# ═══════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════

if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    logger.info("=== PharmaMI — NC-Style Figure Regeneration ===")
    logger.info(f"Output: {OUT_DIR}\n")
    make_figure1()
    make_figure2()
    make_figure3()
    make_figure4()
    make_figure5()
    make_figure6()
    make_figure7()
    make_figure8()
    make_figure678()
    make_figure_s1()
    # Copy final figures to figures/ for manuscript embedding
    fig_dir = Path(__file__).resolve().parent.parent / "figures"
    fig_dir.mkdir(exist_ok=True)
    final_figures = [
        "Fig1_mi_network.png",
        "Fig2_auc_barchart.png",
        "Fig3_risk_stratification.png",
        "Fig4_ae_architecture.png",
        "Fig5_temporal_panorama.png",
        "Fig6_bootstrap_stability.png",
        "Fig7_density_phase.png",
        "Fig8_sensor_mmd.png",
        "FigS1_mi_heatmaps.png",
        "FigS2_network_analytics.png",
    ]
    for name in final_figures:
        src = Path(OUT_DIR) / name
        dst = fig_dir / name
        if src.exists():
            shutil.copy2(src, dst)
            logger.info(f"Copied {name} -> {dst}")
        else:
            logger.warning(f"Missing expected figure: {src}")
    logger.info(f"\nDone. All PNGs saved to: {OUT_DIR}")
