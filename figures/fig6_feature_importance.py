#!/usr/bin/env python
# ============================================================================
# fig6_feature_importance.py - per-site feature importance (one panel per site)
# ============================================================================
# Random-forest Gini importance of the physical predictors for each glacier,
# shown plainly so the reader can see the full ranking. The same numbers feed
# the regime plane (Fig 5); here they are laid out per site without summary.
#
# Reads results/phase4_site_summary_physical.csv (imp_* columns), produced by
# 03b_cross_site_physical.py.
#
# Setup:  pip install pandas
# Run:    python fig6_feature_importance.py
# Out:    figures/paper/fig6_feature_importance.{pdf,png}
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
SITE_COL = {'drang_drung': '#E69F00', 'thwaites': '#D55E00',
            'helheim': '#56B4E9', 'nw_greenland': '#0072B2'}
SHORT = {'drang_drung': 'Drang Drung', 'thwaites': 'Thwaites',
         'helheim': 'Helheim', 'nw_greenland': 'NW Greenland'}
ORDER = ['drang_drung', 'helheim', 'thwaites', 'nw_greenland']  # panel order
# importance column -> readable label
FEAT = {'imp_N_MPa': 'N  (effective pressure)', 'imp_head': 'hydraulic head',
        'imp_H': 'ice thickness  $H$', 'imp_zs': 'surface elev.  $z_s$',
        'imp_zb': 'bed elev.  $z_b$', 'imp_forcing': 'meltwater input'}
RES = Path('results')


def tag(ax, letter):
    ax.text(0.96, 0.94, letter, transform=ax.transAxes, fontsize=13,
            fontweight='bold', va='top', ha='right', color='white',
            bbox=dict(boxstyle='round,pad=0.22', fc=INK, ec='none'))


def site_key(name):
    n = str(name).lower()
    if 'drang' in n: return 'drang_drung'
    if 'helheim' in n: return 'helheim'
    if 'thwaites' in n: return 'thwaites'
    if 'greenland' in n or n.startswith('nw'): return 'nw_greenland'
    return None


fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), sharex=True)
fig.subplots_adjust(left=0.20, right=0.97, top=0.96, bottom=0.10, hspace=0.32, wspace=0.55)
axes = axes.ravel()

fp = RES / 'phase4_site_summary_physical.csv'
if not fp.exists():
    for ax in axes:
        ax.text(0.5, 0.5, 'run 03b_cross_site_physical.py', transform=ax.transAxes,
                ha='center', va='center', color=MUTED, fontsize=11, style='italic')
        ax.set_xticks([]); ax.set_yticks([])
else:
    df = pd.read_csv(fp)
    rows = {site_key(r['site']): r for _, r in df.iterrows() if site_key(r['site'])}
    xmax = max((float(r.get(c, 0)) for r in rows.values() for c in FEAT), default=0.5)
    for ax, site, lt in zip(axes, ORDER, ['a', 'b', 'c', 'd']):
        if site not in rows:
            ax.text(0.5, 0.5, f'{SHORT[site]}: missing', transform=ax.transAxes,
                    ha='center', va='center', color=MUTED, fontsize=10, style='italic')
            tag(ax, lt); continue
        r = rows[site]
        items = sorted(((FEAT[c], float(r.get(c, 0))) for c in FEAT), key=lambda kv: kv[1])
        names = [n for n, _ in items]; vals = [v for _, v in items]
        y = np.arange(len(names))
        ax.barh(y, vals, color=SITE_COL[site], height=0.7, zorder=3)
        ax.set_yticks(y); ax.set_yticklabels(names, fontsize=10.5)
        ax.set_xlim(0, xmax * 1.32)
        for yi, v in zip(y, vals):
            ax.text(v + xmax * 0.015, yi, f'{v:.2f}', va='center', ha='left',
                    fontsize=9, color=MUTED)
        ax.set_title(SHORT[site], color=SITE_COL[site], fontsize=12.5,
                     fontweight='bold', loc='left', pad=4)
        ax.grid(alpha=0.3, color=GRID, axis='x')
        tag(ax, lt)
    for ax in axes[2:]:
        ax.set_xlabel('Feature importance (Gini)')

out = Path('figures/paper'); out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / 'fig6_feature_importance.pdf', bbox_inches='tight')
fig.savefig(out / 'fig6_feature_importance.png', dpi=300, bbox_inches='tight')
print('wrote', out / 'fig6_feature_importance.pdf', 'and .png')
