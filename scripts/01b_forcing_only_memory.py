#!/usr/bin/env python
# ============================================================================
# 01b_forcing_only_memory.py - RQ1 (corrected): TRUE memory timescale
# ============================================================================
# Why this exists:
#   01_multiyear_lagged_rf.py gave the model present-moment N and head, which
#   ARE the subglacial system's stored state - so past meltwater looked useless.
#   This version removes N and head and predicts u_b from MELTWATER FORCING
#   HISTORY ALONE. Now the model must reconstruct sliding from the inputs that
#   drive it, so the R²-vs-history curve reveals the system's real fast memory
#   (how long meltwater takes to travel + pressurize the bed).
#
# Two model families, same year-holdout (train 2018-20 → test 2022-23):
#   A) FORCING-ONLY : waterinput lags/rolls + diurnal/seasonal phase. No N/head.
#   B) STATE-ONLY   : present N + head only (no forcing history) - reference bar
#                     showing how much the "river-gauge" state already explains.
#
# Outputs:
#   results/phase1b_memory_curve.csv
#   results/phase1b_diagnostics.txt
#   figures/phase1b/forcing_memory_timescale.png   (the corrected RQ1 figure)
#   figures/phase1b/information_sources.png        (forcing vs state vs both)
#
# Run from project root (~15-40 min):
#   python 01b_forcing_only_memory.py
# ============================================================================
import numpy as np
import h5py
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
import time as walltime
import warnings
warnings.filterwarnings('ignore')

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

DATA_DIR    = Path('data')
FIG_DIR     = Path('figures/phase1b'); FIG_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR     = Path('results');         RES_DIR.mkdir(exist_ok=True)

TRAIN_YEARS = [2018, 2019, 2020]
TEST_YEARS  = [2022, 2023]
ALL_YEARS   = TRAIN_YEARS + TEST_YEARS

LAG_DEPTHS  = [0, 1, 2, 3, 6, 12, 24, 48, 72]
MAX_LAG     = max(LAG_DEPTHS)
LAG_HOURS   = [1, 2, 3, 6, 12, 24, 48, 72]
ROLL_WINDOWS = [6, 24, 72]
MELT_MONTHS = {5, 6, 7, 8, 9}
N_PER_YEAR  = 150_000
VEL_FLOOR   = 0.01

plt.rcParams.update({
    'figure.dpi': 150, 'savefig.dpi': 300, 'font.size': 11,
    'axes.titlesize': 12, 'axes.labelsize': 11, 'axes.linewidth': 0.8,
    'xtick.direction': 'in', 'ytick.direction': 'in',
    'font.family': 'sans-serif', 'savefig.bbox': 'tight',
})

diag_lines = []
def diag(s=''):
    print(s); diag_lines.append(s)


def build_year(year):
    """Engineer forcing-history + state features at sampled (t, vertex) points."""
    fp = DATA_DIR / f'DD_meltinput_{year}_fs_Mash.mat'
    t0 = walltime.time()
    with h5py.File(fp, 'r') as f:
        u_b  = f['u_b'][:].astype(np.float32)
        N    = (f['N'][:] / 1e6).astype(np.float32)
        head = f['head'][:].astype(np.float32)
        W    = f['waterinput'][:].astype(np.float32)

    n_t, n_v = u_b.shape
    hours = np.arange(n_t)
    doy = hours // 24
    month_edges = np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
    months = np.searchsorted(month_edges, doy, side='right')

    CS = np.vstack([np.zeros((1, n_v), np.float32), np.cumsum(W, axis=0)])

    valid_t = np.where(np.isin(months, list(MELT_MONTHS)) & (hours >= MAX_LAG))[0]
    rng = np.random.default_rng(RANDOM_STATE + year)
    cand_t = rng.choice(valid_t, size=N_PER_YEAR * 3)
    cand_v = rng.integers(0, n_v, size=N_PER_YEAR * 3)
    active = u_b[cand_t, cand_v] > VEL_FLOOR
    t_idx, v_idx = cand_t[active][:N_PER_YEAR], cand_v[active][:N_PER_YEAR]

    feats = {
        'W_t0':    W[t_idx, v_idx],
        'sin_hr':  np.sin(2 * np.pi * (t_idx % 24) / 24).astype(np.float32),
        'cos_hr':  np.cos(2 * np.pi * (t_idx % 24) / 24).astype(np.float32),
        'sin_doy': np.sin(2 * np.pi * (t_idx / 24) / 365).astype(np.float32),
        'cos_doy': np.cos(2 * np.pi * (t_idx / 24) / 365).astype(np.float32),
        # state features (used only by the STATE-ONLY and BOTH models)
        'N_MPa':   N[t_idx, v_idx],
        'head':    head[t_idx, v_idx],
    }
    for L in LAG_HOURS:
        feats[f'W_lag{L}'] = W[t_idx - L, v_idx]
    for wdw in ROLL_WINDOWS:
        feats[f'W_roll{wdw}'] = ((CS[t_idx + 1, v_idx] - CS[t_idx + 1 - wdw, v_idx])
                                 / wdw)

    y = u_b[t_idx, v_idx].astype(np.float32)
    diag(f"  {year}: {len(y):,} samples | u_b median={np.median(y):.1f} "
         f"max={y.max():.0f} | {walltime.time()-t0:.0f}s")
    return pd.DataFrame(feats), y


diag("=" * 78)
diag("RQ1 (CORRECTED): FORCING-ONLY MEMORY TIMESCALE")
diag("=" * 78)
X_parts, y_parts, tags = [], [], []
for yr in ALL_YEARS:
    Xy, yy = build_year(yr)
    X_parts.append(Xy); y_parts.append(yy); tags.append(np.full(len(yy), yr))

X_all = pd.concat(X_parts, ignore_index=True)
y_all = np.concatenate(y_parts)
years = np.concatenate(tags)
train_m = np.isin(years, TRAIN_YEARS)
test_m  = np.isin(years, TEST_YEARS)
diag(f"\nTrain {train_m.sum():,} | Test {test_m.sum():,}")

PHASE_PHASE = ['sin_hr', 'cos_hr', 'sin_doy', 'cos_doy']

def forcing_cols(L):
    """Forcing history available up to horizon L (NO N, NO head)."""
    cols = ['W_t0'] + PHASE_PHASE
    cols += [f'W_lag{l}' for l in LAG_HOURS if l <= L]
    cols += [f'W_roll{w}' for w in ROLL_WINDOWS if w <= L]
    return cols

def fit_eval(cols, label):
    rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=10,
                               max_features='sqrt', n_jobs=-1,
                               random_state=RANDOM_STATE)
    rf.fit(X_all.loc[train_m, cols], y_all[train_m])
    row = {'model': label, 'n_features': len(cols)}
    for yr in TEST_YEARS:
        m = years == yr
        row[f'R2_{yr}'] = r2_score(y_all[m], rf.predict(X_all.loc[m, cols]))
    p = rf.predict(X_all.loc[test_m, cols])
    row['R2_test'] = r2_score(y_all[test_m], p)
    row['RMSE_test'] = float(np.sqrt(mean_squared_error(y_all[test_m], p)))
    return row

# ---- Experiment A: forcing-only, sweep memory horizon ----
diag("\nFORCING-ONLY (no N, no head) - sweep history horizon:")
rows = []
for L in LAG_DEPTHS:
    r = fit_eval(forcing_cols(L), f'forcing_L={L}h')
    r['max_lag_h'] = L
    rows.append(r)
    diag(f"  L={L:>3d}h: R²(test)={r['R2_test']:.3f}  "
         f"(2022={r['R2_2022']:.3f}, 2023={r['R2_2023']:.3f})")

# ---- Reference bars: state-only and both ----
diag("\nREFERENCE models:")
r_state = fit_eval(['N_MPa', 'head'] + PHASE_PHASE, 'state_only')
diag(f"  state-only (N+head, no forcing):     R²(test)={r_state['R2_test']:.3f}")
r_both = fit_eval(forcing_cols(MAX_LAG) + ['N_MPa', 'head'], 'forcing+state')
diag(f"  forcing(72h)+state:                  R²(test)={r_both['R2_test']:.3f}")
rows += [r_state, r_both]

curve = pd.DataFrame(rows)
curve.to_csv(RES_DIR / 'phase1b_memory_curve.csv', index=False)
diag(f"\n✓ Saved: {RES_DIR/'phase1b_memory_curve.csv'}")

# ----------------------------------------------------------------------------
# Figure 1: the corrected memory-timescale curve (forcing-only)
# ----------------------------------------------------------------------------
fr = curve[curve['model'].str.startswith('forcing_L=')]
xpos = np.arange(len(LAG_DEPTHS))
fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.plot(xpos, fr['R2_test'], 'o-', color='#1565C0', lw=2.2, ms=7,
        label='Forcing-only (no state)')
ax.axhline(r_state['R2_test'], color='#C62828', ls='--', lw=1.5,
           label=f"State-only (N+head) = {r_state['R2_test']:.2f}")
ax.axhline(r_both['R2_test'], color='gray', ls=':', lw=1.5,
           label=f"Forcing+state = {r_both['R2_test']:.2f}")
ax.set_xticks(xpos); ax.set_xticklabels(LAG_DEPTHS)
ax.set_xlabel('Meltwater forcing history available (hours)')
ax.set_ylabel('Test R² (unseen years 2022–23)')
ax.set_title('Fast memory of the meltwater → sliding response\n'
             'Forcing-only model: how much history is needed?', fontsize=11)
ax.legend(frameon=False, fontsize=9, loc='lower right')
ax.grid(alpha=0.25)
fig.savefig(FIG_DIR / 'forcing_memory_timescale.png')
plt.close(fig)
diag(f"✓ Saved: {FIG_DIR/'forcing_memory_timescale.png'}")

# ----------------------------------------------------------------------------
# Figure 2: information sources - what carries the signal?
# ----------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6, 4))
labels = ['Forcing\ninstant\n(0 h)', 'Forcing\n+72 h\nhistory',
          'State\nonly\n(N+head)', 'Forcing\n+ state']
vals = [fr['R2_test'].iloc[0], fr['R2_test'].iloc[-1],
        r_state['R2_test'], r_both['R2_test']]
colors = ['#90CAF9', '#1565C0', '#C62828', '#6A1B9A']
bars = ax.bar(labels, vals, color=colors, alpha=0.9, width=0.65)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f'{v:.3f}',
            ha='center', fontweight='bold', fontsize=10)
ax.set_ylabel('Test R² (unseen years)')
ax.set_title('Where does the predictive information live?')
ax.set_ylim(0, max(vals) + 0.1)
ax.grid(alpha=0.25, axis='y')
fig.savefig(FIG_DIR / 'information_sources.png')
plt.close(fig)
diag(f"✓ Saved: {FIG_DIR/'information_sources.png'}")

(RES_DIR / 'phase1b_diagnostics.txt').write_text('\n'.join(diag_lines))
print(f"\n✓ Done. Diagnostics: {RES_DIR/'phase1b_diagnostics.txt'}")
