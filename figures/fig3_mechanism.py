#!/usr/bin/env python
# ============================================================================
# fig3_mechanism.py - Figure 3: isolating the mechanism (Drang Drung)
# ============================================================================
# (a) Simpson's paradox: on TOTAL velocity the effective-pressure (N) control
#     is masked, because deformation and sliding mix and the within-thickness
#     trends point opposite ways.
# (b) Isolated basal sliding (u_b) recovers the N control: lower effective
#     pressure -> faster sliding (negative correlation).
#
# (a) reads data/DD_modeled.mat ; (b) reads the DD transient files
# data/DD_meltinput_*_fs_Mash.mat. Both correlations are recomputed live.
#
# Setup:  pip install h5py scipy pyarrow
# Run:    python fig3_mechanism.py
# Out:    figures/paper/fig3_mechanism.{pdf,png}
# ============================================================================
import glob
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import scipy.io as sio
from scipy import stats

# ---- shared GlacierJEPA style ---------------------------------------------
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Helvetica', 'Arial', 'DejaVu Sans'],
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
    'font.size': 12, 'axes.titlesize': 13, 'axes.labelsize': 12,
    'axes.linewidth': 0.9, 'xtick.direction': 'in', 'ytick.direction': 'in',
    'axes.spines.top': False, 'axes.spines.right': False,
})
INK, MUTED, GRID = '#1b1b1b', '#6f6f6f', '#e3ded2'
DD = '#E69F00'          # Drang Drung identity color
THIN_C, THICK_C = '#D55E00', '#0072B2'
DATA = Path('data'); VEL_CAP = 11520.0


def tag(ax, letter):
    ax.text(0.025, 0.965, letter, transform=ax.transAxes, fontsize=14,
            fontweight='bold', va='top', ha='left', color='white',
            bbox=dict(boxstyle='round,pad=0.24', fc=INK, ec='none'))


def placeholder(ax, msg):
    ax.text(0.5, 0.5, msg, transform=ax.transAxes, ha='center', va='center',
            color=MUTED, fontsize=11, style='italic')
    ax.set_xticks([]); ax.set_yticks([])


def panel_simpson(ax):
    fp = DATA / 'DD_modeled.mat'
    if not fp.exists():
        return placeholder(ax, 'run 01_steady_state_ml_analysis.py\n(needs DD_modeled.mat)')
    m = {k: np.ravel(v) for k, v in sio.loadmat(fp).items() if not k.startswith('__')}
    N = m['N'] / 1e6; vel = m['vel']; H = m['zs'] - m['zb']
    ok = np.isfinite(N) & np.isfinite(vel) & np.isfinite(H)
    N, vel, H = N[ok], vel[ok], H[ok]
    p33, p67 = np.percentile(H, [33, 67])
    thin, thick = H <= p33, H >= p67
    r_all = stats.pearsonr(N, vel)[0]
    r_thin = stats.pearsonr(N[thin], vel[thin])[0]
    r_thick = stats.pearsonr(N[thick], vel[thick])[0]

    xlo, xhi = np.percentile(N, [1, 99]); ylo, yhi = np.percentile(vel, [1, 99])
    sub = np.random.default_rng(0).choice(len(N), min(5000, len(N)), replace=False)
    sc = ax.scatter(N[sub], vel[sub], c=H[sub], cmap='cividis', s=7, alpha=0.5,
                    linewidths=0, rasterized=True)
    xx = np.linspace(xlo, xhi, 50)
    for mask, col, lab in [(np.ones_like(N, bool), 'k', f'all data   r = {r_all:+.2f}'),
                           (thin, THIN_C, f'thin ice    r = {r_thin:+.2f}'),
                           (thick, THICK_C, f'thick ice   r = {r_thick:+.2f}')]:
        b, a = np.polyfit(N[mask], vel[mask], 1)
        ax.plot(xx, a + b * xx, color=col, lw=2.6,
                ls='--' if col == 'k' else '-', label=lab)
    ax.set_xlim(xlo, xhi); ax.set_ylim(ylo, yhi)
    ax.set_xlabel('Effective pressure  N  (MPa)')
    ax.set_ylabel('Total ice velocity  (m yr$^{-1}$)')
    ax.legend(frameon=False, fontsize=10, loc='best')
    cb = ax.figure.colorbar(sc, ax=ax, pad=0.02, fraction=0.046)
    cb.set_label('Ice thickness  H  (m)', fontsize=10)


def panel_recovered(ax):
    files = sorted(glob.glob(str(DATA / 'DD_meltinput_*_fs_Mash.mat')))
    if not files:
        return placeholder(ax, 'run 01_multiyear_lagged_rf.py\n(needs DD_meltinput_*.mat)')
    import h5py
    rng = np.random.default_rng(42); Ns, Us = [], []
    for fp in files:
        try:
            with h5py.File(fp, 'r') as f:
                u = f['u_b'][:].astype(np.float32); N = (f['N'][:] / 1e6).astype(np.float32)
        except Exception:
            continue
        nt, nv = u.shape
        ti = rng.integers(0, nt, 90000); vi = rng.integers(0, nv, 90000)
        uu, nn = u[ti, vi], N[ti, vi]
        keep = (uu > 0.01) & (uu < VEL_CAP) & np.isfinite(nn)
        Ns.append(nn[keep][:30000]); Us.append(uu[keep][:30000])
    if not Ns:
        return placeholder(ax, 'DD transient files unreadable')
    N = np.concatenate(Ns); U = np.concatenate(Us)
    r = stats.pearsonr(N, U)[0]
    xlo, xhi = np.percentile(N, [1, 99]); yhi = np.percentile(U, 99.5)
    hb = ax.hexbin(N, U, gridsize=40, cmap='Oranges', bins='log', mincnt=1,
                   extent=(xlo, xhi, 0, yhi))
    b, a = np.polyfit(N, U, 1); xx = np.linspace(xlo, xhi, 50)
    ax.plot(xx, a + b * xx, color='#7a3b00', lw=3.0)
    ax.set_xlim(xlo, xhi); ax.set_ylim(0, yhi)
    ax.set_xlabel('Effective pressure  N  (MPa)')
    ax.set_ylabel('Basal sliding speed  $u_b$  (m yr$^{-1}$)')
    ax.text(0.96, 0.95, f'r = {r:+.2f}\nall Drang Drung years', transform=ax.transAxes,
            ha='right', va='top', fontsize=12, color=INK,
            bbox=dict(boxstyle='round,pad=0.32', fc='white', ec=GRID))
    cb = ax.figure.colorbar(hb, ax=ax, pad=0.02, fraction=0.046)
    cb.set_label('point count (log)', fontsize=10)


fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
fig.subplots_adjust(left=0.07, right=0.97, top=0.97, bottom=0.13, wspace=0.32)
for ax, fn, lt in zip(axes, [panel_simpson, panel_recovered], ['a', 'b']):
    try: fn(ax)
    except Exception as e: placeholder(ax, f'panel error:\n{e}')
    tag(ax, lt)

out = Path('figures/paper'); out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / 'fig3_mechanism.pdf', bbox_inches='tight')
fig.savefig(out / 'fig3_mechanism.png', dpi=300, bbox_inches='tight')
print('wrote', out / 'fig3_mechanism.pdf', 'and .png')
