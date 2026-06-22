#!/usr/bin/env python
# ============================================================================
# fig5_regime_plane.py - Figure 5: the sliding-law fingerprint across sites
# ============================================================================
# For each glacier, how much does the model rely on HYDRAULIC variables
# (effective pressure N + hydraulic head) versus the GEOMETRIC variable
# (bed elevation zb)? Plotting the four sites in this plane separates them
# into two regimes: hydraulically-controlled (Drang Drung, Thwaites) and
# geometrically-controlled (Helheim, NW Greenland).
#
# Reads results/phase4_site_summary_physical.csv (per-feature Gini importances),
# produced by 03b_cross_site_physical.py.
#
# Setup:  pip install pandas
# Run:    python fig5_regime_plane.py
# Out:    figures/paper/fig5_regime_plane.{pdf,png}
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
    'font.size': 12, 'axes.titlesize': 13.5, 'axes.labelsize': 12.5,
    'axes.linewidth': 0.9, 'xtick.direction': 'in', 'ytick.direction': 'in',
    'axes.spines.top': False, 'axes.spines.right': False,
})
INK, MUTED, GRID = '#1b1b1b', '#6f6f6f', '#e3ded2'
HYDRA_TINT, GEO_TINT = '#fbe7c6', '#d8ecf7'
SITE_COL = {'drang_drung': '#E69F00', 'thwaites': '#D55E00',
            'helheim': '#56B4E9', 'nw_greenland': '#0072B2'}
SHORT = {'drang_drung': 'Drang Drung', 'thwaites': 'Thwaites',
         'helheim': 'Helheim', 'nw_greenland': 'NW Greenland'}
# label offsets (points) to keep text off the markers
OFF = {'drang_drung': (12, 8), 'thwaites': (12, -16),
       'helheim': (12, 8), 'nw_greenland': (12, -16)}
RES = Path('results')


def site_key(name):
    n = str(name).lower()
    if 'drang' in n: return 'drang_drung'
    if 'helheim' in n: return 'helheim'
    if 'thwaites' in n: return 'thwaites'
    if 'greenland' in n or n.startswith('nw'): return 'nw_greenland'
    return None


fig, ax = plt.subplots(figsize=(7.4, 6.6))
fig.subplots_adjust(left=0.13, right=0.96, top=0.97, bottom=0.12)

fp = RES / 'phase4_site_summary_physical.csv'
if not fp.exists():
    ax.text(0.5, 0.5, 'run 03b_cross_site_physical.py\n(needs phase4_site_summary_physical.csv)',
            transform=ax.transAxes, ha='center', va='center', color=MUTED,
            fontsize=12, style='italic')
    ax.set_xticks([]); ax.set_yticks([])
else:
    df = pd.read_csv(fp)
    pts = []
    for _, r in df.iterrows():
        k = site_key(r['site'])
        if k is None: continue
        hyd = float(r.get('imp_N_MPa', 0)) + float(r.get('imp_head', 0))
        geo = float(r.get('imp_zb', 0))
        pts.append((k, hyd, geo))
    hi = max([max(h, g) for _, h, g in pts]) * 1.18 if pts else 0.6
    # regime half-planes split by the 1:1 line
    ax.fill_between([0, hi], [0, hi], hi, color=GEO_TINT, zorder=0)      # geometric (upper-left)
    ax.fill_between([0, hi], 0, [0, hi], color=HYDRA_TINT, zorder=0)     # hydraulic (lower-right)
    ax.plot([0, hi], [0, hi], color=MUTED, lw=1.0, ls='--', zorder=1)
    for k, hyd, geo in pts:
        ax.scatter(hyd, geo, s=320, color=SITE_COL[k], edgecolor='white',
                   linewidth=2.0, zorder=4)
        ax.annotate(SHORT[k], (hyd, geo), xytext=OFF[k], textcoords='offset points',
                    fontsize=12.5, fontweight='bold', color=SITE_COL[k], zorder=5)
    ax.set_xlim(0, hi); ax.set_ylim(0, hi); ax.set_aspect('equal')
    ax.set_xlabel('Reliance on HYDRAULIC controls\n(importance of N + head)')
    ax.set_ylabel('Reliance on GEOMETRIC control\n(importance of bed elevation $z_b$)')
    ax.text(0.97, 0.06, 'hydraulically\ncontrolled', transform=ax.transAxes,
            ha='right', va='bottom', fontsize=11.5, color='#9a6a00',
            fontweight='bold')
    ax.text(0.04, 0.95, 'geometrically\ncontrolled', transform=ax.transAxes,
            ha='left', va='top', fontsize=11.5, color='#1f5f86', fontweight='bold')
    ax.grid(alpha=0.25, color=GRID)

out = Path('figures/paper'); out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / 'fig5_regime_plane.pdf', bbox_inches='tight')
fig.savefig(out / 'fig5_regime_plane.png', dpi=300, bbox_inches='tight')
print('wrote', out / 'fig5_regime_plane.pdf', 'and .png')
