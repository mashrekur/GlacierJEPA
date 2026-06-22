#!/usr/bin/env python
# ============================================================================
# 03b_cross_site_physical.py - PHASE 4b: cross-site physics on the physical subset
# ============================================================================
# Each site is modeled in its NATIVE form. We compare what each model LEARNED:
#   1. N–velocity correlation (raw signal)
#   2. Permutation importance (which variables carry the prediction)
#   3. SHAP dependence on N (the learned functional shape - the key panel)
#
# Patched to the confirmed file census (00b):
#   - All cross-site files: (time, vertices); zs/zb static (1, vertices)
#   - Forcing channel auto-picked per site (moulin for Helheim seasonal &
#     Thwaites-pump; waterinput≈0 elsewhere → dead feature, harmless)
#   - Two files are single-snapshot (time=(1,1)): handled as spatial-only
#   - NW Greenland = 65k verts → sample capped, SHAP subsample modest
#   - Drang Drung uses hourly u_b (sliding); others use daily vel (total)
#
# Registered prediction (A. Sommers): Drang Drung (Reg. Coulomb) → negative
# N–velocity dependence; NW Greenland (Budd) → weakly positive. Independent
# per-site recovery = ML fingerprints the sliding law.
#
# Setup:  pip install shap
# Run:    python 03b_cross_site_physical.py        (~15-45 min)
# ============================================================================
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')   # single-thread BLAS: stability workaround in this env
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np
import h5py
import scipy.io as sio
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score
import shap
import warnings
warnings.filterwarnings('ignore')

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

DATA_DIR = Path('data')
FIG_DIR  = Path('figures/phase4'); FIG_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR  = Path('results');        RES_DIR.mkdir(exist_ok=True)

N_SAMPLE  = 120_000          # reduced
SHAP_N    = 3_000            # reduced
VEL_FLOOR = 0.01             # active-motion threshold (m/yr)
N_MIN_MPA = 0.0              # PHYSICAL FILTER: keep only N > 0 (positive grip)
VEL_CAP   = 5000.0           # PHYSICAL FILTER: drop above this (solver-cap artifacts)

plt.rcParams.update({
    'figure.dpi': 150, 'savefig.dpi': 300, 'font.size': 11,
    'axes.titlesize': 12, 'axes.labelsize': 11, 'axes.linewidth': 0.8,
    'xtick.direction': 'in', 'ytick.direction': 'in',
    'font.family': 'sans-serif', 'savefig.bbox': 'tight',
})

FEATS = ['N_MPa', 'head', 'H', 'zs', 'zb', 'forcing']

# ----------------------------------------------------------------------------
# Site registry
# ----------------------------------------------------------------------------
SITES = {
    'Drang Drung (Coulomb, hourly u_b)': {
        'file': 'DD_meltinput_2018_fs_Mash.mat', 'kind': 'dd', 'color': '#C62828'},
    'Helheim bigmelt (Budd, daily total)': {
        'file': 'Helheim_big_seasonal_bigmelt_for_Mash.mat', 'kind': 'daily',
        'color': '#1565C0'},
    'Thwaites (daily total)': {
        'file': 'Thwaites_11points_for_Mash.mat', 'kind': 'daily',
        'color': '#6A1B9A'},
    'NW Greenland (Budd, daily total)': {
        'file': 'NW_IS_MERRA2_for_Mash.mat', 'kind': 'daily', 'color': '#2E7D32'},
}


def pick_forcing(W, moulin):
    """Return whichever water channel actually carries signal (else zeros)."""
    wmax, mmax = np.abs(W).max(), np.abs(moulin).max()
    if mmax > 1e-6 and mmax >= wmax:
        return moulin, 'moulin'
    if wmax > 1e-6:
        return W, 'waterinput'
    return np.zeros_like(W), 'none'


def sample_active(vel, n_t, n_v):
    """Pick up to N_SAMPLE (t, v) indices with active motion."""
    rng = np.random.default_rng(RANDOM_STATE)
    over = N_SAMPLE * 3
    t_idx = rng.integers(0, n_t, over)
    v_idx = rng.integers(0, n_v, over)
    keep = vel[t_idx, v_idx] > VEL_FLOOR
    return t_idx[keep][:N_SAMPLE], v_idx[keep][:N_SAMPLE]


def load_dd(fp):
    with h5py.File(DATA_DIR / fp, 'r') as f:
        u_b  = f['u_b'][:].astype(np.float32)
        N    = (f['N'][:] / 1e6).astype(np.float32)
        head = f['head'][:].astype(np.float32)
        W    = f['waterinput'][:].astype(np.float32)
    g = sio.loadmat(DATA_DIR / 'DD_modeled.mat')              # static geometry
    zs = g['zs'].flatten().astype(np.float32)
    zb = g['zb'].flatten().astype(np.float32)
    H = zs - zb
    n_t, n_v = u_b.shape
    t, v = sample_active(u_b, n_t, n_v)
    Nv, yv = N[t, v], u_b[t, v]
    keep = (Nv > N_MIN_MPA) & (yv < VEL_CAP)          # physical subset
    t, v = t[keep], v[keep]
    X = pd.DataFrame({'N_MPa': N[t, v], 'head': head[t, v], 'H': H[v],
                      'zs': zs[v], 'zb': zb[v], 'forcing': W[t, v]})
    return X, u_b[t, v].astype(np.float32), 'waterinput'


def load_daily(fp):
    with h5py.File(DATA_DIR / fp, 'r') as f:
        vel  = f['vel'][:].astype(np.float32)
        N    = (f['N'][:] / 1e6).astype(np.float32)
        head = f['head'][:].astype(np.float32)
        zs   = f['zs'][:].flatten().astype(np.float32)
        zb   = f['zb'][:].flatten().astype(np.float32)
        W      = f['waterinput'][:].astype(np.float32)
        moulin = f['moulin'][:].astype(np.float32)
    H = zs - zb
    forcing, fname = pick_forcing(W, moulin)
    n_t, n_v = vel.shape
    t, v = sample_active(vel, n_t, n_v)
    Nv, yv = N[t, v], vel[t, v]
    keep = (Nv > N_MIN_MPA) & (yv < VEL_CAP)          # physical subset
    t, v = t[keep], v[keep]
    X = pd.DataFrame({'N_MPa': N[t, v], 'head': head[t, v], 'H': H[v],
                      'zs': zs[v], 'zb': zb[v], 'forcing': forcing[t, v]})
    return X, vel[t, v].astype(np.float32), fname


# ----------------------------------------------------------------------------
# Per-site analysis
# ----------------------------------------------------------------------------
results, shap_store, perm_store = [], {}, {}
print("=" * 78)
print("PHASE 4b: CROSS-SITE PHYSICS - PHYSICAL SUBSET (N>0, vel<5000)")
print("=" * 78)

for site, cfg in SITES.items():
    fp = DATA_DIR / cfg['file']
    if not fp.exists():
        print(f"\n⚠ {site}: file missing ({cfg['file']}) - skipped"); continue
    print(f"\n--- {site} ---")
    X, y, fname = (load_dd(cfg['file']) if cfg['kind'] == 'dd'
                   else load_daily(cfg['file']))
    print(f"  {len(y):,} samples | vel median={np.median(y):.1f} "
          f"max={y.max():.0f} m/yr | forcing channel: {fname}")

    r_NV = float(np.corrcoef(X['N_MPa'], y)[0, 1])
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2,
                                          random_state=RANDOM_STATE)
    rf = RandomForestRegressor(n_estimators=120, min_samples_leaf=20,
                               max_features='sqrt', n_jobs=1,
                               random_state=RANDOM_STATE)
    rf.fit(Xtr, ytr)
    r2 = r2_score(yte, rf.predict(Xte))
    print(f"  N–vel r = {r_NV:+.3f} | RF test R² = {r2:.3f}")

    # Built-in (Gini) importances - instant, no worker processes (WSL-safe)
    perm_store[site] = rf.feature_importances_

    sub2 = np.random.default_rng(1).choice(len(Xte), min(SHAP_N, len(Xte)),
                                           replace=False)
    sv = shap.TreeExplainer(rf).shap_values(Xte.iloc[sub2].values,
                                            check_additivity=False)
    shap_store[site] = {'N': Xte.iloc[sub2]['N_MPa'].values,
                        'shap_N': sv[:, FEATS.index('N_MPa')],
                        'H': Xte.iloc[sub2]['H'].values, 'color': cfg['color']}

    results.append({'site': site, 'n': len(y), 'forcing': fname,
                    'r_N_vel': r_NV, 'RF_R2': r2,
                    **{f'imp_{f}': v for f, v in zip(FEATS, rf.feature_importances_)}})

summary = pd.DataFrame(results)
summary.to_csv(RES_DIR / 'phase4_site_summary_physical.csv', index=False)
print(f"\n✓ Saved: {RES_DIR/'phase4_site_summary_physical.csv'}")
print(summary[['site', 'r_N_vel', 'RF_R2', 'forcing']].to_string(index=False))

# ----------------------------------------------------------------------------
# Figure 1: per-site rows (SHAP N-dependence + importance)
# ----------------------------------------------------------------------------
n = len(shap_store)
fig, axes = plt.subplots(n, 2, figsize=(11, 3.1 * n))
if n == 1:
    axes = axes[None, :]
for i, (site, d) in enumerate(shap_store.items()):
    ax = axes[i, 0]
    sc = ax.scatter(d['N'], d['shap_N'], c=d['H'], cmap='viridis', s=4, alpha=0.4)
    ax.axhline(0, color='k', lw=0.8)
    ax.set_ylabel('SHAP value of N\n(effect on velocity)')
    ax.set_title(site, loc='left', fontsize=10)
    ax.set_xlim(np.percentile(d['N'], [0.5, 99.5]))
    if i == n - 1:
        ax.set_xlabel('Effective pressure N (MPa)')
    cb = fig.colorbar(sc, ax=ax, pad=0.01); cb.set_label('H (m)', fontsize=9)

    ax = axes[i, 1]
    imp = perm_store[site]; order = np.argsort(imp)[::-1]
    ax.barh(np.arange(len(FEATS)), imp[order], color=d['color'], alpha=0.85)
    ax.set_yticks(np.arange(len(FEATS)))
    ax.set_yticklabels([FEATS[j] for j in order]); ax.invert_yaxis()
    if i == n - 1:
        ax.set_xlabel('Feature importance (Gini)')
fig.suptitle('Does the learned physics track across sites?  (physical subset: N > 0, vel < 5000 m/yr)', y=1.005, fontsize=13)
fig.tight_layout()
fig.savefig(FIG_DIR / 'cross_site_physics_physical.png'); plt.close(fig)
print(f"✓ Saved: {FIG_DIR/'cross_site_physics_physical.png'}")

# ----------------------------------------------------------------------------
# Figure 2: overlaid learned N-dependence (binned means) - the money plot
# ----------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.5, 4.5))
for site, d in shap_store.items():
    bins = np.linspace(*np.percentile(d['N'], [1, 99]), 25)
    ctr = 0.5 * (bins[1:] + bins[:-1])
    idx = np.digitize(d['N'], bins)
    means = [d['shap_N'][idx == k].mean() if (idx == k).sum() > 20 else np.nan
             for k in range(1, len(bins))]
    ax.plot(ctr, means, 'o-', ms=4, lw=1.8, color=d['color'],
            label=site.split(' (')[0])
ax.axhline(0, color='k', lw=0.8)
ax.set_xlabel('Effective pressure N (MPa)')
ax.set_ylabel('Learned effect of N on velocity\n(mean SHAP value)')
ax.set_title('Sliding-law fingerprint (physical subset: N > 0, vel < 5000 m/yr)')
ax.legend(frameon=False, fontsize=9); ax.grid(alpha=0.25)
fig.savefig(FIG_DIR / 'cross_site_N_dependence_physical.png'); plt.close(fig)
print(f"✓ Saved: {FIG_DIR/'cross_site_N_dependence_physical.png'}")
print("\n✓ Done.")
