#!/usr/bin/env python
# ============================================================================
# fig4_memory.py - Figure 4: where the predictive memory lives (Drang Drung)
# ============================================================================
# (a) Four information sources on unseen years: more meltwater HISTORY barely
#     helps, but the present pressure STATE (N + head) is far more predictive.
# (b) Random Forest vs LSTM: temporal sequence structure pays off only when the
#     model is anchored by the pressure state.
# Reads results/phase1b_memory_curve.csv and results/phase3_lstm_metrics.csv.
#
# Setup:  pip install pandas
# Run:    python fig4_memory.py   ->  figures/paper/fig4_memory.{pdf,png}
# ============================================================================
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Helvetica', 'Arial', 'DejaVu Sans'],
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
    'font.size': 12, 'axes.labelsize': 12,
    'axes.linewidth': 0.9, 'xtick.direction': 'in', 'ytick.direction': 'in',
    'axes.spines.top': False, 'axes.spines.right': False,
})
INK, MUTED, GRID = '#1b1b1b', '#6f6f6f', '#e3ded2'
FORCE_L, FORCE_D = '#bcbcbc', '#7d7d7d'
STATE_C, BOTH_C = '#E69F00', '#7B3FA0'
RF_C, LSTM_C = '#9c9c9c', '#0072B2'
RES = Path('results')


def tag(ax, letter):
    ax.text(0.025, 0.965, letter, transform=ax.transAxes, fontsize=14,
            fontweight='bold', va='top', ha='left', color='white',
            bbox=dict(boxstyle='round,pad=0.24', fc=INK, ec='none'))


def placeholder(ax, msg):
    ax.text(0.5, 0.5, msg, transform=ax.transAxes, ha='center', va='center',
            color=MUTED, fontsize=11, style='italic'); ax.set_xticks([]); ax.set_yticks([])


def contains(df, col, sub):
    """Literal (non-regex) substring match -> first matching row, else None."""
    m = df[col].astype(str).str.lower().str.contains(sub, regex=False)
    return df[m].iloc[0] if m.any() else None


def forcing_only_curve(df):
    """Forcing-only lag rows (labelled forcing_L=*), sorted by lag depth."""
    s = df['model'].astype(str).str.lower()
    fo = df[s.str.startswith('forcing_l=')]
    if fo.empty:
        fo = df[s.str.contains('l=', regex=False) & df['max_lag_h'].notna()]
    return fo.sort_values('max_lag_h')


def labels(ax, bars):
    for b in bars:
        h = b.get_height()
        if np.isfinite(h):
            ax.text(b.get_x() + b.get_width()/2, h + 0.012, f'{h:.2f}',
                    ha='center', va='bottom', fontsize=11, fontweight='bold')


def panel_sources(ax):
    fp = RES / 'phase1b_memory_curve.csv'
    if not fp.exists():
        return placeholder(ax, 'run 01b_forcing_only_memory.py\n(needs phase1b_memory_curve.csv)')
    df = pd.read_csv(fp); fo = forcing_only_curve(df)
    if fo.empty:
        return placeholder(ax, 'no forcing-only rows found in phase1b_memory_curve.csv')
    st, bo = contains(df, 'model', 'state_only'), contains(df, 'model', 'forcing+state')
    vals = [float(fo['R2_test'].iloc[0]), float(fo['R2_test'].iloc[-1]),
            float(st['R2_test']) if st is not None else np.nan,
            float(bo['R2_test']) if bo is not None else np.nan]
    cols = [FORCE_L, FORCE_D, STATE_C, BOTH_C]
    labs = ['forcing\ninstant', 'forcing\n+72 h history', 'state only\n(N + head)', 'forcing\n+ state']
    labels(ax, ax.bar(np.arange(4), vals, color=cols, width=0.66, zorder=3))
    ax.set_xticks(np.arange(4)); ax.set_xticklabels(labs, fontsize=10.5)
    ax.set_ylabel('Predictive skill on unseen years  (R$^2$)')
    ax.set_ylim(0, max([v for v in vals if np.isfinite(v)] + [0.7]) * 1.18)
    ax.grid(alpha=0.3, color=GRID, axis='y')


def panel_rf_lstm(ax):
    p1b, p3 = RES / 'phase1b_memory_curve.csv', RES / 'phase3_lstm_metrics.csv'
    if not p1b.exists() or not p3.exists():
        return placeholder(ax, 'run 02_lstm_dd.py\n(needs phase1b + phase3 CSVs)')
    d1, d3 = pd.read_csv(p1b), pd.read_csv(p3)
    fo = forcing_only_curve(d1)
    if fo.empty:
        return placeholder(ax, 'no forcing-only rows in phase1b_memory_curve.csv')
    rf_fo = float(fo['R2_test'].iloc[-1])
    bo = contains(d1, 'model', 'forcing+state'); rf_both = float(bo['R2_test']) if bo is not None else np.nan
    lf = contains(d3, 'variant', 'forcing-only'); lb = contains(d3, 'variant', 'forcing+state')
    lstm_fo = float(lf['R2_test']) if lf is not None else np.nan
    lstm_both = float(lb['R2_test']) if lb is not None else np.nan
    x = np.arange(2); w = 0.36
    b1 = ax.bar(x - w/2, [rf_fo, rf_both], w, color=RF_C, label='Random Forest (72 h lags)', zorder=3)
    b2 = ax.bar(x + w/2, [lstm_fo, lstm_both], w, color=LSTM_C, label='LSTM (72 h sequence)', zorder=3)
    labels(ax, b1); labels(ax, b2)
    ax.set_xticks(x); ax.set_xticklabels(['forcing only', 'forcing + state'])
    ax.set_ylabel('Predictive skill on unseen years  (R$^2$)'); ax.set_ylim(0, 1.0)
    ax.legend(frameon=False, fontsize=10.5, loc='upper center')
    ax.grid(alpha=0.3, color=GRID, axis='y')


fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))
fig.subplots_adjust(left=0.08, right=0.97, top=0.97, bottom=0.13, wspace=0.26)
for ax, fn, lt in zip(axes, [panel_sources, panel_rf_lstm], ['a', 'b']):
    try: fn(ax)
    except Exception as e: placeholder(ax, f'panel error:\n{e}')
    tag(ax, lt)

out = Path('figures/paper'); out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / 'fig4_memory.pdf', bbox_inches='tight')
fig.savefig(out / 'fig4_memory.png', dpi=300, bbox_inches='tight')
print('wrote', out / 'fig4_memory.pdf', 'and .png')
