#!/usr/bin/env python
# ============================================================================
# fig_model_performance.py - 10-panel model-performance benchmark (Plan A)
# ============================================================================
# Self-contained. Recomputes predictions (none were saved by the analysis
# scripts) and plots predicted-vs-observed for every model, plus metric bars.
#
#   Row 1  Drang Drung, one test set, four models (identical samples):
#          Linear | Random Forest | LSTM forcing-only | LSTM forcing+state
#          + bar of their test R^2
#   Row 2  Cross-site Random Forest (physical subset N>0, vel<5000):
#          Drang Drung | Helheim | Thwaites | NW Greenland
#          + bar of RF R^2 by site
#
# Faithfulness: Row-1 data build mirrors 01b_forcing_only_memory.py (tabular
# forcing+state features) AND 02_lstm_dd.py (72 h sequences) at the SAME
# sampled (t, vertex) points -- same seed/window/filters -- so the four models
# share one test set. Row-2 mirrors 03b_cross_site_physical.py exactly.
# SHAP is skipped (not needed here), so Row 2 is fast.
#
# Setup:  pip install torch --index-url https://download.pytorch.org/whl/cu128
#         pip install scikit-learn h5py scipy pandas
# Run from project root (~15-35 min on the 5090; LSTMs dominate):
#   python fig_model_performance.py
# Outputs:
#   figures/paper/fig_model_performance.{pdf,png}
#   results/benchmark_metrics.csv
#   results/benchmark_predictions.npz
# ============================================================================
from pathlib import Path
import time as walltime
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error

# ------------------------------------------------------------------ config --
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
DATA_DIR = Path('data')
RES_DIR  = Path('results'); RES_DIR.mkdir(exist_ok=True)
OUT_DIR  = Path('figures/paper'); OUT_DIR.mkdir(parents=True, exist_ok=True)

# Row-1 (Drang Drung transient) -- shared with 01b / 02_lstm_dd
TRAIN_YEARS = [2018, 2019, 2020]
TEST_YEARS  = [2022, 2023]
ALL_YEARS   = TRAIN_YEARS + TEST_YEARS
SEQ_LEN     = 72
LAG_HOURS    = [1, 2, 3, 6, 12, 24, 48, 72]
ROLL_WINDOWS = [6, 24, 72]
MAX_LAG     = SEQ_LEN
MELT_MONTHS = {5, 6, 7, 8, 9}
N_PER_YEAR  = 150_000
VEL_FLOOR   = 0.01
PHASE_PHASE = ['sin_hr', 'cos_hr', 'sin_doy', 'cos_doy']
# LSTM hyper-params (exactly 02_lstm_dd.py)
BATCH, EPOCHS, LR, HIDDEN, LAYERS, VAL_FRAC = 4096, 25, 1e-3, 64, 2, 0.1

# Row-2 (cross-site) -- exactly 03b_cross_site_physical.py
N_SAMPLE  = 120_000
N_MIN_MPA = 0.0
VEL_CAP   = 5000.0
FEATS     = ['N_MPa', 'head', 'H', 'zs', 'zb', 'forcing']
SITES = {  # display short, file, kind, our locked palette colour
    'drang_drung':  ('Drang Drung',  'DD_meltinput_2018_fs_Mash.mat',            'dd',    '#E69F00'),
    'helheim':      ('Helheim',      'Helheim_big_seasonal_bigmelt_for_Mash.mat','daily', '#56B4E9'),
    'thwaites':     ('Thwaites',     'Thwaites_11points_for_Mash.mat',           'daily', '#D55E00'),
    'nw_greenland': ('NW Greenland', 'NW_IS_MERRA2_for_Mash.mat',                'daily', '#0072B2'),
}

# ----------------------------------------------------------------- styling --
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Helvetica', 'Arial', 'DejaVu Sans'],
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
    'font.size': 11, 'axes.linewidth': 0.9,
    'xtick.direction': 'in', 'ytick.direction': 'in',
    'axes.spines.top': False, 'axes.spines.right': False,
})
INK, MUTED, GRID = '#1b1b1b', '#6f6f6f', '#e3ded2'
LIN_C, RF_C, LSTM_C = '#cbcbcb', '#8f8f8f', '#0072B2'


# ============================================================================
# ROW 1 -- Drang Drung: build tabular (01b) + sequence (02) at SAME points
# ============================================================================
def build_year_dd(year):
    import h5py
    fp = DATA_DIR / f'DD_meltinput_{year}_fs_Mash.mat'
    t0 = walltime.time()
    with h5py.File(fp, 'r') as f:
        u_b  = f['u_b'][:].astype(np.float32)
        N    = (f['N'][:] / 1e6).astype(np.float32)      # Pa -> MPa
        head = f['head'][:].astype(np.float32)           # metres (01b convention)
        W    = f['waterinput'][:].astype(np.float32)
    n_t, n_v = u_b.shape
    hours = np.arange(n_t)
    doy = hours // 24
    month_edges = np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
    months = np.searchsorted(month_edges, doy, side='right')
    CS = np.vstack([np.zeros((1, n_v), np.float32), np.cumsum(W, axis=0)])

    # ---- identical sampling to 01b AND 02_lstm (same seed/window/filters) ----
    valid_t = np.where(np.isin(months, list(MELT_MONTHS)) & (hours >= MAX_LAG))[0]
    rng = np.random.default_rng(RANDOM_STATE + year)
    cand_t = rng.choice(valid_t, size=N_PER_YEAR * 3)
    cand_v = rng.integers(0, n_v, size=N_PER_YEAR * 3)
    active = u_b[cand_t, cand_v] > VEL_FLOOR
    t_idx, v_idx = cand_t[active][:N_PER_YEAR], cand_v[active][:N_PER_YEAR]

    # ---- tabular features (01b) ----
    feats = {
        'W_t0':   W[t_idx, v_idx],
        'sin_hr': np.sin(2*np.pi*(t_idx % 24)/24).astype(np.float32),
        'cos_hr': np.cos(2*np.pi*(t_idx % 24)/24).astype(np.float32),
        'sin_doy': np.sin(2*np.pi*(t_idx/24)/365).astype(np.float32),
        'cos_doy': np.cos(2*np.pi*(t_idx/24)/365).astype(np.float32),
        'N_MPa':  N[t_idx, v_idx],
        'head':   head[t_idx, v_idx],
    }
    for L in LAG_HOURS:
        feats[f'W_lag{L}'] = W[t_idx - L, v_idx]
    for w in ROLL_WINDOWS:
        feats[f'W_roll{w}'] = (CS[t_idx + 1, v_idx] - CS[t_idx + 1 - w, v_idx]) / w

    # ---- 72 h sequences (02_lstm): channels [W, N(MPa), head(km)] ----
    offs = np.arange(-SEQ_LEN + 1, 1)
    T = t_idx[:, None] + offs[None, :]
    V = np.repeat(v_idx[:, None], SEQ_LEN, axis=1)
    seq = np.stack([W[T, V], N[T, V], (head / 1e3)[T, V]], axis=-1).astype(np.float32)
    static = np.stack([feats['sin_hr'], feats['cos_hr'],
                       feats['sin_doy'], feats['cos_doy']], axis=-1).astype(np.float32)
    y = u_b[t_idx, v_idx].astype(np.float32)
    print(f"  {year}: {len(y):,} samples | {walltime.time()-t0:.0f}s")
    return pd.DataFrame(feats), seq, static, y


def forcing_cols(L=MAX_LAG):
    cols = ['W_t0'] + PHASE_PHASE
    cols += [f'W_lag{l}' for l in LAG_HOURS if l <= L]
    cols += [f'W_roll{w}' for w in ROLL_WINDOWS if w <= L]
    return cols


def run_dd_models():
    """Return list of 4 panel dicts (Linear, RF, LSTM-fo, LSTM-fs)."""
    print("=" * 70 + "\nROW 1 -- Drang Drung data build\n" + "=" * 70)
    Xs, seqs, stats, ys, tags = [], [], [], [], []
    for yr in ALL_YEARS:
        X, s, st, y = build_year_dd(yr)
        Xs.append(X); seqs.append(s); stats.append(st); ys.append(y)
        tags.append(np.full(len(y), yr))
    X_all = pd.concat(Xs, ignore_index=True)
    seq_all  = np.concatenate(seqs);  del seqs
    stat_all = np.concatenate(stats); del stats
    y_all = np.concatenate(ys)
    years = np.concatenate(tags)
    train_m = np.isin(years, TRAIN_YEARS)
    test_m  = np.isin(years, TEST_YEARS)
    y_log = np.log1p(y_all).astype(np.float32)
    obs = y_all[test_m]
    cols = forcing_cols() + ['N_MPa', 'head']

    panels = []

    # --- Linear (forcing+state) ---
    print("\n[Linear] fitting...")
    lr = LinearRegression().fit(X_all.loc[train_m, cols], y_all[train_m])
    p = lr.predict(X_all.loc[test_m, cols]).astype(np.float32)
    panels.append(dict(name='Linear', kind='lin', obs=obs, pred=p,
                       r2=r2_score(obs, p),
                       rmse=float(np.sqrt(mean_squared_error(obs, p)))))
    print(f"  Linear  R2={panels[-1]['r2']:.3f}")

    # --- Random Forest (forcing+state) -- exactly 01b ---
    print("[Random Forest] fitting...")
    rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=10,
                               max_features='sqrt', n_jobs=-1,
                               random_state=RANDOM_STATE)
    rf.fit(X_all.loc[train_m, cols], y_all[train_m])
    p = rf.predict(X_all.loc[test_m, cols]).astype(np.float32)
    panels.append(dict(name='Random Forest', kind='rf', obs=obs, pred=p,
                       r2=r2_score(obs, p),
                       rmse=float(np.sqrt(mean_squared_error(obs, p)))))
    print(f"  RF      R2={panels[-1]['r2']:.3f}")

    # --- LSTMs -- exactly 02_lstm_dd ---
    import torch
    import torch.nn as nn
    from torch.utils.data import TensorDataset, DataLoader
    torch.manual_seed(RANDOM_STATE)
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"[LSTM] device: {DEVICE}")

    rng = np.random.default_rng(RANDOM_STATE)
    tr_idx = np.where(train_m)[0]; rng.shuffle(tr_idx)
    n_val = int(len(tr_idx) * VAL_FRAC)
    val_idx, fit_idx = tr_idx[:n_val], tr_idx[n_val:]

    class SlidingLSTM(nn.Module):
        def __init__(self, n_ch, n_static=4, hidden=HIDDEN, layers=LAYERS):
            super().__init__()
            self.lstm = nn.LSTM(n_ch, hidden, layers, batch_first=True, dropout=0.1)
            self.head = nn.Sequential(
                nn.Linear(hidden + n_static, 64), nn.ReLU(),
                nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

        def forward(self, seq, static):
            out, _ = self.lstm(seq)
            return self.head(torch.cat([out[:, -1, :], static], dim=1)).squeeze(-1)

    def run_variant(name, channels):
        print(f"  variant {name} (channels {channels})")
        ch = np.array(channels)
        seq_v = seq_all[:, :, ch]
        mean = seq_v[train_m].reshape(-1, len(ch)).mean(0)
        std  = seq_v[train_m].reshape(-1, len(ch)).std(0) + 1e-6
        seq_v = (seq_v - mean) / std

        def loader(idx, shuffle):
            ds = TensorDataset(torch.from_numpy(seq_v[idx]),
                               torch.from_numpy(stat_all[idx]),
                               torch.from_numpy(y_log[idx]))
            return DataLoader(ds, batch_size=BATCH, shuffle=shuffle,
                              num_workers=2, pin_memory=(DEVICE == 'cuda'))

        model = SlidingLSTM(n_ch=len(ch)).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
        loss_fn = nn.HuberLoss()

        def epoch(dl, train):
            model.train(train); tot = nobs = 0
            with torch.set_grad_enabled(train):
                for sq, st, yy in dl:
                    sq, st, yy = sq.to(DEVICE), st.to(DEVICE), yy.to(DEVICE)
                    pred = model(sq, st); loss = loss_fn(pred, yy)
                    if train:
                        opt.zero_grad(); loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
                    tot += loss.item() * len(yy); nobs += len(yy)
            return tot / nobs

        dl_fit, dl_val = loader(fit_idx, True), loader(val_idx, False)
        best, best_state, patience = np.inf, None, 0
        for ep in range(1, EPOCHS + 1):
            tr, va = epoch(dl_fit, True), epoch(dl_val, False)
            sched.step(va)
            if va < best - 1e-5:
                best, patience = va, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                patience += 1
            if patience >= 5:
                break
        model.load_state_dict(best_state)

        @torch.no_grad()
        def predict(idx):
            model.eval(); out = []
            for sq, st, _ in loader(idx, False):
                out.append(model(sq.to(DEVICE), st.to(DEVICE)).cpu().numpy())
            return np.expm1(np.concatenate(out))

        return predict(np.where(test_m)[0]).astype(np.float32)

    p_fo = run_variant('LSTM forcing-only', [0])
    panels.append(dict(name='LSTM (forcing-only)', kind='lstm', obs=obs, pred=p_fo,
                       r2=r2_score(obs, p_fo),
                       rmse=float(np.sqrt(mean_squared_error(obs, p_fo)))))
    print(f"  LSTM fo R2={panels[-1]['r2']:.3f}")
    p_fs = run_variant('LSTM forcing+state', [0, 1, 2])
    panels.append(dict(name='LSTM (forcing+state)', kind='lstm', obs=obs, pred=p_fs,
                       r2=r2_score(obs, p_fs),
                       rmse=float(np.sqrt(mean_squared_error(obs, p_fs)))))
    print(f"  LSTM fs R2={panels[-1]['r2']:.3f}")
    return panels


# ============================================================================
# ROW 2 -- cross-site Random Forest (exactly 03b, no SHAP)
# ============================================================================
def pick_forcing(W, moulin):
    wmax, mmax = np.abs(W).max(), np.abs(moulin).max()
    if mmax > 1e-6 and mmax >= wmax: return moulin
    if wmax > 1e-6: return W
    return np.zeros_like(W)


def sample_active(vel, n_t, n_v):
    rng = np.random.default_rng(RANDOM_STATE)
    over = N_SAMPLE * 3
    t_idx = rng.integers(0, n_t, over)
    v_idx = rng.integers(0, n_v, over)
    keep = vel[t_idx, v_idx] > VEL_FLOOR
    return t_idx[keep][:N_SAMPLE], v_idx[keep][:N_SAMPLE]


def load_dd(fname):
    import h5py, scipy.io as sio
    with h5py.File(DATA_DIR / fname, 'r') as f:
        u_b  = f['u_b'][:].astype(np.float32)
        N    = (f['N'][:] / 1e6).astype(np.float32)
        head = f['head'][:].astype(np.float32)
        W    = f['waterinput'][:].astype(np.float32)
    g = sio.loadmat(DATA_DIR / 'DD_modeled.mat')
    zs = g['zs'].flatten().astype(np.float32); zb = g['zb'].flatten().astype(np.float32)
    H = zs - zb
    n_t, n_v = u_b.shape
    t, v = sample_active(u_b, n_t, n_v)
    keep = (N[t, v] > N_MIN_MPA) & (u_b[t, v] < VEL_CAP)
    t, v = t[keep], v[keep]
    X = pd.DataFrame({'N_MPa': N[t, v], 'head': head[t, v], 'H': H[v],
                      'zs': zs[v], 'zb': zb[v], 'forcing': W[t, v]})
    return X, u_b[t, v].astype(np.float32)


def load_daily(fname):
    import h5py
    with h5py.File(DATA_DIR / fname, 'r') as f:
        vel  = f['vel'][:].astype(np.float32)
        N    = (f['N'][:] / 1e6).astype(np.float32)
        head = f['head'][:].astype(np.float32)
        zs   = f['zs'][:].flatten().astype(np.float32)
        zb   = f['zb'][:].flatten().astype(np.float32)
        W      = f['waterinput'][:].astype(np.float32)
        moulin = f['moulin'][:].astype(np.float32)
    H = zs - zb
    forcing = pick_forcing(W, moulin)
    n_t, n_v = vel.shape
    t, v = sample_active(vel, n_t, n_v)
    keep = (N[t, v] > N_MIN_MPA) & (vel[t, v] < VEL_CAP)
    t, v = t[keep], v[keep]
    X = pd.DataFrame({'N_MPa': N[t, v], 'head': head[t, v], 'H': H[v],
                      'zs': zs[v], 'zb': zb[v], 'forcing': forcing[t, v]})
    return X, vel[t, v].astype(np.float32)


def run_cross_site():
    print("=" * 70 + "\nROW 2 -- cross-site Random Forest (physical subset)\n" + "=" * 70)
    panels = []
    for key, (short, fname, kind, color) in SITES.items():
        fp = DATA_DIR / fname
        if not fp.exists():
            print(f"  {short}: MISSING {fname} -- placeholder")
            panels.append(dict(name=short, short=short, color=color, missing=True))
            continue
        X, y = (load_dd(fname) if kind == 'dd' else load_daily(fname))
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2,
                                              random_state=RANDOM_STATE)
        rf = RandomForestRegressor(n_estimators=120, min_samples_leaf=20,
                                   max_features='sqrt', n_jobs=1,
                                   random_state=RANDOM_STATE)
        rf.fit(Xtr, ytr)
        p = rf.predict(Xte).astype(np.float32)
        panels.append(dict(name=short, short=short, color=color, obs=yte.astype(np.float32),
                           pred=p, r2=r2_score(yte, p),
                           rmse=float(np.sqrt(mean_squared_error(yte, p))), missing=False))
        print(f"  {short:14s} n={len(y):,}  RF R2={panels[-1]['r2']:.3f}")
    return panels


# ============================================================================
# PLOTTING
# ============================================================================
def _tint(hexc):
    return LinearSegmentedColormap.from_list('t', ['#ffffff', hexc])


def _scatter(ax, obs, pred, r2, rmse, name, cmap):
    hi = float(np.percentile(obs, 99.5))
    ax.hexbin(obs, pred, gridsize=42, bins='log', cmap=cmap, mincnt=1, linewidths=0)
    ax.plot([0, hi], [0, hi], ls='--', color=INK, lw=1.3, zorder=4)
    ax.set_xlim(0, hi); ax.set_ylim(0, hi); ax.set_aspect('equal')
    ax.text(0.05, 0.95, f'R$^2$ = {r2:.2f}\nRMSE = {rmse:.0f}', transform=ax.transAxes,
            va='top', ha='left', fontsize=9.5, color=INK,
            bbox=dict(boxstyle='round,pad=0.3', fc='white', ec=GRID, alpha=0.92))
    ax.set_title(name, fontsize=11, fontweight='bold', pad=4)


def _bar(ax, labels, vals, cols, rot=0):
    bars = ax.bar(np.arange(len(vals)), vals, color=cols, width=0.7, zorder=3)
    for b in bars:
        h = b.get_height()
        if np.isfinite(h):
            ax.text(b.get_x() + b.get_width()/2, h + 0.015, f'{h:.2f}',
                    ha='center', va='bottom', fontsize=9.5, fontweight='bold')
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, fontsize=9 if rot else 9.5,
                       rotation=rot, ha='right' if rot else 'center')
    ax.set_ylim(0, 1.0); ax.set_ylabel('test R$^2$')
    ax.grid(alpha=0.3, color=GRID, axis='y')


def _tag(ax, L):
    ax.text(0.93, 0.07, L, transform=ax.transAxes, fontsize=12, fontweight='bold',
            va='bottom', ha='right', color='white',
            bbox=dict(boxstyle='round,pad=0.2', fc=INK, ec='none'))


def _placeholder(ax, msg):
    ax.text(0.5, 0.5, msg, transform=ax.transAxes, ha='center', va='center',
            color=MUTED, fontsize=10, style='italic')
    ax.set_xticks([]); ax.set_yticks([])


def plot_panels(dd, cross):
    fig, axes = plt.subplots(2, 5, figsize=(19, 7.8))
    fig.subplots_adjust(left=0.07, right=0.99, top=0.93, bottom=0.10,
                        hspace=0.30, wspace=0.30)
    letters = 'abcdefghij'; li = 0
    for j, d in enumerate(dd):
        ax = axes[0, j]
        cmap = _tint(LSTM_C if 'LSTM' in d['name'] else '#7d7d7d')
        _scatter(ax, d['obs'], d['pred'], d['r2'], d['rmse'], d['name'], cmap)
        if j == 0: ax.set_ylabel('predicted  u$_b$ (m yr$^{-1}$)')
        ax.set_xlabel('observed'); _tag(ax, letters[li]); li += 1
    _bar(axes[0, 4], ['Lin', 'RF', 'LSTM\nf', 'LSTM\nf+s'],
         [d['r2'] for d in dd], [LIN_C, RF_C, LSTM_C, LSTM_C])
    _tag(axes[0, 4], letters[li]); li += 1
    for j, d in enumerate(cross):
        ax = axes[1, j]
        if d.get('missing'):
            _placeholder(ax, f"{d['short']}\nfile missing")
        else:
            _scatter(ax, d['obs'], d['pred'], d['r2'], d['rmse'], d['name'], _tint(d['color']))
            if j == 0: ax.set_ylabel('predicted velocity (m yr$^{-1}$)')
            ax.set_xlabel('observed')
        _tag(ax, letters[li]); li += 1
    ok = [d for d in cross if not d.get('missing')]
    _bar(axes[1, 4], [d['short'] for d in ok], [d['r2'] for d in ok],
         [d['color'] for d in ok], rot=20)
    _tag(axes[1, 4], letters[li])
    fig.text(0.013, 0.71, 'Drang Drung  \u00b7  model comparison', rotation=90,
             va='center', ha='center', fontsize=11, color=MUTED, style='italic')
    fig.text(0.013, 0.30, 'Cross-site  \u00b7  Random Forest', rotation=90,
             va='center', ha='center', fontsize=11, color=MUTED, style='italic')
    fig.savefig(OUT_DIR / 'fig_model_performance.pdf', bbox_inches='tight')
    fig.savefig(OUT_DIR / 'fig_model_performance.png', dpi=300, bbox_inches='tight')
    print('wrote', OUT_DIR / 'fig_model_performance.pdf', 'and .png')


# ============================================================================
def main():
    dd = run_dd_models()
    cross = run_cross_site()

    rows = [{'group': 'drang_drung', 'model': d['name'], 'R2': d['r2'],
             'RMSE': d['rmse'], 'n_test': len(d['obs'])} for d in dd]
    rows += [{'group': 'cross_site', 'model': d['short'], 'R2': d.get('r2', np.nan),
              'RMSE': d.get('rmse', np.nan),
              'n_test': len(d['obs']) if not d.get('missing') else 0} for d in cross]
    pd.DataFrame(rows).to_csv(RES_DIR / 'benchmark_metrics.csv', index=False)
    print('wrote', RES_DIR / 'benchmark_metrics.csv')

    arrs = {}
    for d in dd:
        k = d['name'].replace(' ', '_').replace('(', '').replace(')', '').replace('+', 'p')
        arrs[f'dd_{k}_obs'] = d['obs']; arrs[f'dd_{k}_pred'] = d['pred']
    for d in cross:
        if not d.get('missing'):
            k = d['short'].replace(' ', '_')
            arrs[f'cross_{k}_obs'] = d['obs']; arrs[f'cross_{k}_pred'] = d['pred']
    np.savez_compressed(RES_DIR / 'benchmark_predictions.npz', **arrs)
    print('wrote', RES_DIR / 'benchmark_predictions.npz')

    plot_panels(dd, cross)
    print('\nDONE.')


if __name__ == '__main__':
    main()
