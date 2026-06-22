#!/usr/bin/env python
# ============================================================================
# 01_multiyear_lagged_rf.py - PHASE 2: Memory timescale of meltwater→sliding
# ============================================================================
# RQ1: How much temporal memory does the meltwater→sliding response carry?
#
# Design:
#   - Data: DD_meltinput_{2018,2019,2020,2022,2023}_fs_Mash.mat (hourly, 2408 verts)
#   - Target: u_b (basal sliding velocity, m/yr)
#   - Year-based holdout: train {2018, 2019, 2020}  →  test {2022, 2023}
#   - For each max-lag L in {0,1,2,3,6,12,24,48,72} hours, train an RF using
#     waterinput lags/rolling means up to L. Test R² vs L = the system's
#     memory timescale (where the curve plateaus, history stops mattering).
#
# Outputs:
#   results/phase2_memory_curve.csv        - R² per lag depth per test year
#   results/phase2_diagnostics.txt         - data quality + correlation table
#   figures/phase2/memory_timescale.png    - talk centerpiece figure
#   figures/phase2/feature_importance.png  - permutation importance, best model
#   figures/phase2/pred_vs_obs.png         - instantaneous vs best lag model
#
# Run from project root (expect ~20-60 min depending on machine):
#   python 01_multiyear_lagged_rf.py
# ============================================================================
import numpy as np                              # numerical operations
import h5py                                     # HDF5 / MATLAB v7.3 reading
import pandas as pd                             # results tables
import matplotlib.pyplot as plt                 # plotting
from pathlib import Path                        # path handling
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score, mean_squared_error
import time as walltime                         # runtime tracking
import warnings
warnings.filterwarnings('ignore')

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

DATA_DIR    = Path('data')
FIG_DIR     = Path('figures/phase2');  FIG_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR     = Path('results');         RES_DIR.mkdir(exist_ok=True)

TRAIN_YEARS = [2018, 2019, 2020]                # training years
TEST_YEARS  = [2022, 2023]                      # held-out years (unseen climates)
ALL_YEARS   = TRAIN_YEARS + TEST_YEARS

LAG_DEPTHS  = [0, 1, 2, 3, 6, 12, 24, 48, 72]   # max lag (hours) per experiment
MAX_LAG     = max(LAG_DEPTHS)                   # global buffer for valid samples
MELT_MONTHS = {5, 6, 7, 8, 9}                   # May–Sep: active melt season
N_PER_YEAR  = 150_000                           # sampled observations per year
VEL_FLOOR   = 0.01                              # m/yr: active-sliding threshold

# Publication-quality plot defaults
plt.rcParams.update({
    'figure.dpi': 150, 'savefig.dpi': 300, 'font.size': 11,
    'axes.titlesize': 12, 'axes.labelsize': 11, 'axes.linewidth': 0.8,
    'xtick.direction': 'in', 'ytick.direction': 'in',
    'font.family': 'sans-serif', 'savefig.bbox': 'tight',
})

diag_lines = []                                 # diagnostics report accumulator
def diag(s=''):
    print(s)
    diag_lines.append(s)

# ----------------------------------------------------------------------------
# Step 1: Per-year loading + feature engineering
# ----------------------------------------------------------------------------
# Strategy (memory-safe): load full (8760, 2408) arrays as float32, choose
# sampled (t, v) indices once, then GATHER lagged/rolling features at those
# indices instead of materializing full lagged arrays.
# ----------------------------------------------------------------------------

ROLL_WINDOWS = [6, 24, 72]                      # rolling-mean windows (hours)
LAG_HOURS    = [1, 2, 3, 6, 12, 24, 48, 72]     # individual lag features

def build_year(year):
    """Load one year, engineer features, return (X_df, y, t_idx) sample."""
    fp = DATA_DIR / f'DD_meltinput_{year}_fs_Mash.mat'
    t0 = walltime.time()
    with h5py.File(fp, 'r') as f:
        u_b  = f['u_b'][:].astype(np.float32)           # target (8760, 2408)
        N    = (f['N'][:] / 1e6).astype(np.float32)     # Pa → MPa
        head = f['head'][:].astype(np.float32)
        W    = f['waterinput'][:].astype(np.float32)
        # tau_b is MATLAB-complex (compound dtype): read parts for diagnostics
        tb   = f['tau_b']
        tb_imag_frac = float(np.mean(np.abs(tb['imag'][::40]) > 0))  # subsampled

    n_t, n_v = u_b.shape
    hours = np.arange(n_t)
    months = ((hours // 730) + 1).clip(1, 12)           # approx month from hour
    # exact month from day-of-year (non-leap 2018/19/22/23; 2020 off by ≤1 day -
    # negligible for a 5-month season mask)
    doy = hours // 24
    month_edges = np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
    months = np.searchsorted(month_edges, doy, side='right')

    # Rolling means via cumulative sum along time (cheap, exact)
    CS = np.vstack([np.zeros((1, n_v), np.float32), np.cumsum(W, axis=0)])
    cum_melt = CS[1:] / 8760.0                          # season-to-date melt (m)

    # ---- choose sample indices: melt season, t ≥ MAX_LAG, active sliding ----
    valid_t = np.where(np.isin(months, list(MELT_MONTHS)) & (hours >= MAX_LAG))[0]
    rng = np.random.default_rng(RANDOM_STATE + year)
    # oversample candidates, then filter by sliding floor, then trim
    cand_t = rng.choice(valid_t, size=N_PER_YEAR * 3)
    cand_v = rng.integers(0, n_v, size=N_PER_YEAR * 3)
    active = u_b[cand_t, cand_v] > VEL_FLOOR
    t_idx, v_idx = cand_t[active][:N_PER_YEAR], cand_v[active][:N_PER_YEAR]

    # ---- gather features at sampled indices ----
    feats = {
        'N_MPa':  N[t_idx, v_idx],
        'head':   head[t_idx, v_idx],
        'W_t0':   W[t_idx, v_idx],
        'sin_hr': np.sin(2 * np.pi * (t_idx % 24) / 24).astype(np.float32),
        'cos_hr': np.cos(2 * np.pi * (t_idx % 24) / 24).astype(np.float32),
        'sin_doy': np.sin(2 * np.pi * (t_idx / 24) / 365).astype(np.float32),
        'cos_doy': np.cos(2 * np.pi * (t_idx / 24) / 365).astype(np.float32),
    }
    for L in LAG_HOURS:                                  # individual lags
        feats[f'W_lag{L}'] = W[t_idx - L, v_idx]
    for wdw in ROLL_WINDOWS:                             # rolling means
        feats[f'W_roll{wdw}'] = ((CS[t_idx + 1, v_idx] - CS[t_idx + 1 - wdw, v_idx])
                                 / wdw)
    feats['cum_melt'] = cum_melt[t_idx, v_idx]

    y = u_b[t_idx, v_idx].astype(np.float32)
    X = pd.DataFrame(feats)

    # ---- per-year diagnostics ----
    r_NV = np.corrcoef(feats['N_MPa'], y)[0, 1]
    diag(f"  {year}: {len(y):,} samples | u_b median={np.median(y):.1f} "
         f"max={y.max():.0f} m/yr | N–u_b r={r_NV:+.3f} | "
         f"tau_b imag-fraction={tb_imag_frac:.1%} | "
         f"load+features {walltime.time()-t0:.0f}s")
    return X, y


diag("=" * 78)
diag("PHASE 2: MULTI-YEAR LAGGED RF - DATA BUILD")
diag("=" * 78)
X_parts, y_parts, year_tags = [], [], []
for yr in ALL_YEARS:
    Xy, yy = build_year(yr)
    X_parts.append(Xy); y_parts.append(yy)
    year_tags.append(np.full(len(yy), yr))

X_all = pd.concat(X_parts, ignore_index=True)
y_all = np.concatenate(y_parts)
years = np.concatenate(year_tags)

train_m = np.isin(years, TRAIN_YEARS)
test_m  = np.isin(years, TEST_YEARS)
diag(f"\nTrain: {train_m.sum():,} obs ({TRAIN_YEARS}) | "
     f"Test: {test_m.sum():,} obs ({TEST_YEARS})")

# ----------------------------------------------------------------------------
# Step 2: Lag-depth experiment (the memory-timescale curve)
# ----------------------------------------------------------------------------
BASE_COLS = ['N_MPa', 'head', 'W_t0', 'sin_hr', 'cos_hr', 'sin_doy', 'cos_doy']

def cols_for_depth(L):
    """Feature columns available to a model with memory horizon L hours."""
    cols = list(BASE_COLS)
    cols += [f'W_lag{l}' for l in LAG_HOURS if l <= L]
    cols += [f'W_roll{w}' for w in ROLL_WINDOWS if w <= L]
    return cols

def fit_eval(cols, label):
    """Train RF on train years, evaluate on each test year."""
    rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=10,
                               max_features='sqrt', n_jobs=-1,
                               random_state=RANDOM_STATE)
    rf.fit(X_all.loc[train_m, cols], y_all[train_m])
    row = {'model': label, 'n_features': len(cols)}
    for yr in TEST_YEARS:
        m = years == yr
        pred = rf.predict(X_all.loc[m, cols])
        row[f'R2_{yr}'] = r2_score(y_all[m], pred)
        row[f'RMSE_{yr}'] = float(np.sqrt(mean_squared_error(y_all[m], pred)))
    pred_all = rf.predict(X_all.loc[test_m, cols])
    row['R2_test'] = r2_score(y_all[test_m], pred_all)
    return rf, row, pred_all

diag("\n" + "=" * 78)
diag("LAG-DEPTH EXPERIMENT  (train 2018–20 → test 2022–23)")
diag("=" * 78)
rows, models, preds = [], {}, {}
for L in LAG_DEPTHS:
    cols = cols_for_depth(L)
    rf, row, pred = fit_eval(cols, f'L={L}h')
    row['max_lag_h'] = L
    rows.append(row); models[L] = (rf, cols); preds[L] = pred
    diag(f"  L={L:>3d}h ({row['n_features']:2d} feats): "
         f"R²(2022)={row['R2_2022']:.3f}  R²(2023)={row['R2_2023']:.3f}  "
         f"R²(all test)={row['R2_test']:.3f}")

# one extra model: full lags + cumulative seasonal melt (long memory)
rf_c, row_c, pred_c = fit_eval(cols_for_depth(MAX_LAG) + ['cum_melt'],
                               'L=72h + cumulative melt')
row_c['max_lag_h'] = MAX_LAG
rows.append(row_c)
diag(f"  +cum_melt        : R²(all test)={row_c['R2_test']:.3f}")

curve = pd.DataFrame(rows)
curve.to_csv(RES_DIR / 'phase2_memory_curve.csv', index=False)
diag(f"\n✓ Saved: {RES_DIR/'phase2_memory_curve.csv'}")

# ----------------------------------------------------------------------------
# Step 3: Figures
# ----------------------------------------------------------------------------
lagged = curve[curve['model'].str.startswith('L=') &
               ~curve['model'].str.contains('cum')]

# --- Figure 1: memory timescale curve (talk centerpiece) ---
fig, ax = plt.subplots(figsize=(6.5, 4.5))
xpos = np.arange(len(LAG_DEPTHS))                       # categorical spacing
ax.plot(xpos, lagged['R2_2022'], 'o-',  color='#1565C0', lw=2, ms=6,
        label='Test 2022')
ax.plot(xpos, lagged['R2_2023'], 's-',  color='#C62828', lw=2, ms=6,
        label='Test 2023')
ax.plot(xpos, lagged['R2_test'], 'k^--', lw=1.5, ms=6, alpha=0.7,
        label='Combined')
ax.axhline(lagged['R2_test'].iloc[0], color='gray', ls=':', lw=1)
ax.text(0.05, lagged['R2_test'].iloc[0] + 0.01, 'instantaneous baseline',
        fontsize=9, color='gray', transform=ax.get_yaxis_transform())
ax.set_xticks(xpos); ax.set_xticklabels(LAG_DEPTHS)
ax.set_xlabel('Forcing history available to model (hours)')
ax.set_ylabel('Test R² (unseen years)')
ax.set_title('Memory timescale of the meltwater → sliding response\n'
             'Drang Drung Glacier, train 2018–2020 → test 2022–2023',
             fontsize=11)
ax.legend(frameon=False)
ax.grid(alpha=0.25)
fig.savefig(FIG_DIR / 'memory_timescale.png')
plt.close(fig)
diag(f"✓ Saved: {FIG_DIR/'memory_timescale.png'}")

# --- Figure 2: permutation importance at the best lag depth ---
best_L = int(lagged.loc[lagged['R2_test'].idxmax(), 'max_lag_h'])
rf_best, cols_best = models[best_L]
sub = np.random.default_rng(0).choice(np.where(test_m)[0], 40_000, replace=False)
perm = permutation_importance(rf_best, X_all.loc[sub, cols_best],
                              y_all[sub], n_repeats=8,
                              random_state=RANDOM_STATE, n_jobs=-1)
order = np.argsort(perm.importances_mean)[::-1][:12]
fig, ax = plt.subplots(figsize=(6, 4.5))
ax.barh(np.arange(len(order)), perm.importances_mean[order],
        xerr=perm.importances_std[order], color='#1565C0', alpha=0.85,
        capsize=3)
ax.set_yticks(np.arange(len(order)))
ax.set_yticklabels([cols_best[i] for i in order])
ax.invert_yaxis()
ax.set_xlabel('Permutation importance (R² decrease)')
ax.set_title(f'Feature importance - best model (L = {best_L} h)')
fig.savefig(FIG_DIR / 'feature_importance.png')
plt.close(fig)
diag(f"✓ Saved: {FIG_DIR/'feature_importance.png'}  (best L = {best_L} h)")

# --- Figure 3: predicted vs observed, instantaneous vs best ---
fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharex=True, sharey=True)
for ax, L in zip(axes, [0, best_L]):
    hb = ax.hexbin(y_all[test_m], preds[L], gridsize=60, bins='log',
                   cmap='Blues', mincnt=1)
    lim = np.percentile(y_all[test_m], 99.5)
    ax.plot([0, lim], [0, lim], 'r--', lw=1.5)
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    r2 = r2_score(y_all[test_m], preds[L])
    ax.set_title(f'{"Instantaneous" if L == 0 else f"L = {L} h history"}'
                 f'  (R² = {r2:.3f})')
    ax.set_xlabel('Observed u$_b$ (m yr$^{-1}$)')
axes[0].set_ylabel('Predicted u$_b$ (m yr$^{-1}$)')
fig.colorbar(hb, ax=axes, label='log$_{10}$ count', shrink=0.9)
fig.suptitle('Unseen-year prediction: value of forcing history', y=1.02)
fig.savefig(FIG_DIR / 'pred_vs_obs.png')
plt.close(fig)
diag(f"✓ Saved: {FIG_DIR/'pred_vs_obs.png'}")

# ----------------------------------------------------------------------------
# Step 4: Write diagnostics report
# ----------------------------------------------------------------------------
(RES_DIR / 'phase2_diagnostics.txt').write_text('\n'.join(diag_lines))
print(f"\n✓ All done. Diagnostics: {RES_DIR/'phase2_diagnostics.txt'}")
